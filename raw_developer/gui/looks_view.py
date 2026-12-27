"""The filters and LUTs, each shown on your own photo."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QMenu, QPushButton, QToolButton, QVBoxLayout, QWidget

from .. import looks
from .jobs import to_qimage

COLUMNS = 3
THUMB = QSize(88, 58)


class LooksView(QWidget):
    picked = Signal(object)                    # look id or None
    import_wanted = Signal()
    remove_wanted = Signal(str)

    def __init__(self):
        super().__init__()
        self.current: str | None = None
        self.sample: np.ndarray | None = None
        self.buttons: dict[str | None, QToolButton] = {}
        self.grid = QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(5)
        add = QPushButton("Import LUT…")
        add.setToolTip("Add .cube files or HaldCLUT pictures (film simulations)")
        add.clicked.connect(self.import_wanted)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addStretch()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addLayout(self.grid)
        box.addLayout(row)
        self.reload()

    def reload(self) -> None:
        """Rebuild the grid, after a LUT was added or removed."""
        for b in self.buttons.values():
            self.grid.removeWidget(b)
            b.deleteLater()
        self.buttons = {}
        names = [None, *looks.FILTERS, *(f"lut:{n}" for n in looks.imported())]
        for i, look in enumerate(names):
            b = QToolButton()
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setIconSize(THUMB)
            b.setFixedSize(THUMB.width() + 10, THUMB.height() + 28)
            b.setStyleSheet("QToolButton { padding: 2px; font-size: 8pt; }")
            label = "None" if look is None else looks.title(look)
            b.setText(b.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, THUMB.width() + 4).replace("&", "&&"))
            b.setToolTip(label)
            b.setAccessibleName(f"Look {label}")
            b.clicked.connect(lambda _=False, x=look: self.picked.emit(x))
            if look and look.startswith("lut:"):
                b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                b.customContextMenuRequested.connect(lambda at, x=look, b=b: self._menu(x, b.mapToGlobal(at)))
            self.grid.addWidget(b, i // COLUMNS, i % COLUMNS)
            self.buttons[look] = b
        self.show_look(self.current)
        self.show_sample(self.sample)

    def _menu(self, look: str, at) -> None:
        menu = QMenu(self)
        menu.addAction("Remove this LUT…", lambda: self.remove_wanted.emit(look))
        menu.exec(at)

    def show_look(self, look: str | None) -> None:
        self.current = look
        for key, b in self.buttons.items():
            b.setChecked(key == look)

    def show_sample(self, rgb: np.ndarray | None) -> None:
        """Draw every look on a small version of the photo (8-bit RGB, without a look)."""
        self.sample = rgb
        if rgb is None:
            return
        base = rgb.astype(np.float32) / 255
        for look, b in self.buttons.items():
            image: QImage = to_qimage((np.clip(looks.apply(base, look, 100), 0, 1) * 255).astype(np.uint8))
            b.setIcon(QIcon(QPixmap.fromImage(image)))
