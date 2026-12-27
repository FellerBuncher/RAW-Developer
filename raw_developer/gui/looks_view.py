"""The filters, LUTs and artistic styles, each shown on your own photo."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QComboBox, QGridLayout, QMenu, QPushButton, QToolButton, QVBoxLayout, QWidget

from .. import art, looks, pipeline
from .jobs import to_qimage

COLUMNS = 3
THUMB = QSize(88, 58)


class Gallery(QWidget):
    """A grid of buttons of which one is chosen; the first one is "None"."""

    picked = Signal(object)                    # name or None

    def __init__(self):
        super().__init__()
        self.current: str | None = None
        self.sample: np.ndarray | None = None
        self.buttons: dict[str | None, QToolButton] = {}
        self.grid = QGridLayout()
        self.grid.setSpacing(5)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.addLayout(self.grid)

    def fill(self, names: Iterable[str]) -> None:
        for b in self.buttons.values():
            self.grid.removeWidget(b)
            b.deleteLater()
        self.buttons = {}
        for i, name in enumerate((None, *names)):
            b = self.buttons[name] = QToolButton()
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setIconSize(THUMB)
            b.setFixedSize(THUMB.width() + 10, THUMB.height() + 28)
            b.setStyleSheet("QToolButton { padding: 2px; font-size: 8pt; }")
            label = "None" if name is None else looks.title(name)
            b.setText(b.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, THUMB.width() + 4).replace("&", "&&"))
            b.setToolTip(label)
            b.setAccessibleName(f"Look {label}")
            b.clicked.connect(lambda _=False, x=name: self.picked.emit(x))
            self.grid.addWidget(b, i // COLUMNS, i % COLUMNS)
        self.show_choice(self.current)
        self.show_sample(self.sample)

    def show_choice(self, name: str | None) -> None:
        self.current = name
        for key, b in self.buttons.items():
            b.setChecked(key == name)

    def show_sample(self, rgb: np.ndarray | None) -> None:
        """Draw every choice on a small version of the photo (8-bit RGB, without a look or style)."""
        self.sample = rgb
        if rgb is None:
            return
        base = rgb.astype(np.float32) / 255
        for name, b in self.buttons.items():
            b.setIcon(QIcon(QPixmap.fromImage(to_qimage((np.clip(self.draw(base, name), 0, 1) * 255).astype(np.uint8)))))

    def draw(self, base: np.ndarray, name: str | None) -> np.ndarray:
        raise NotImplementedError


class ArtView(Gallery):
    def __init__(self):
        super().__init__()
        self.fill(art.STYLES)

    def draw(self, base: np.ndarray, name: str | None) -> np.ndarray:
        return art.style(base, name, 100, 50, pipeline.Frame((base.shape[1], base.shape[0])))


class LooksView(Gallery):
    import_wanted = Signal()
    remove_wanted = Signal(str)

    def __init__(self):
        super().__init__()
        self.kind = QComboBox()
        self.kind.setAccessibleName("Kind of look")
        self.kind.currentIndexChanged.connect(lambda _: self.fill(self.kind.currentData() or []))
        self.box.insertWidget(0, self.kind)
        add = QPushButton("Import LUT…")
        add.setToolTip("Add .cube files or HaldCLUT pictures (film simulations)")
        add.clicked.connect(self.import_wanted)
        self.box.addWidget(add, alignment=Qt.AlignmentFlag.AlignLeft)
        self.reload()

    def reload(self) -> None:
        """After a LUT was added or removed."""
        kind = max(0, self.kind.currentIndex())
        self.kind.blockSignals(True)
        self.kind.clear()
        for name, members in looks.groups().items():
            self.kind.addItem(f"{name}  ({len(members)})", members)
        self.kind.setCurrentIndex(kind)
        self.kind.blockSignals(False)
        self.fill(self.kind.currentData())

    def fill(self, names: Iterable[str]) -> None:
        super().fill(names)
        for look, b in self.buttons.items():
            if look and look.startswith("lut:"):
                b.setToolTip(f"{b.toolTip()}\nMade for {looks.made_for(look[4:]) or 'ordinary pictures'}; right-click to change")
                b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                b.customContextMenuRequested.connect(lambda at, x=look, b=b: self._menu(x, b.mapToGlobal(at)))

    def show_choice(self, name: str | None) -> None:
        """Also opens the group the look is in, when the photo gets another look."""
        if name and name != self.current and name not in self.buttons:
            at = next((i for i in range(self.kind.count()) if name in self.kind.itemData(i)), -1)
            if at >= 0:
                self.current = name
                return self.kind.setCurrentIndex(at)
        super().show_choice(name)

    def draw(self, base: np.ndarray, name: str | None) -> np.ndarray:
        return looks.apply(base, name, 100)

    def _menu(self, look: str, at) -> None:
        menu = QMenu(self)
        made = menu.addMenu("Made for")
        for log in ("", *looks.LOGS):
            action = made.addAction(f"{log} video" if log else "Ordinary pictures", lambda x=log: self._set_made_for(look, x))
            action.setCheckable(True)
            action.setChecked(log == looks.made_for(look[4:]))
        menu.addAction("Remove this LUT…", lambda: self.remove_wanted.emit(look))
        menu.exec(at)

    def _set_made_for(self, look: str, log: str) -> None:
        looks.set_made_for(look[4:], log)
        self.reload()
        self.picked.emit(look)
