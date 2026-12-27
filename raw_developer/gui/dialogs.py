"""Export and preferences windows."""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, vision
from ..colour import SPACES
from ..params import PANELS, PARAMS, in_panel
from ..store import ExportOptions, Preferences, Store
from .theme import ACCENTS, BACKGROUNDS

ON, OFF = Qt.CheckState.Checked, Qt.CheckState.Unchecked


def _muted(text: str) -> QLabel:
    label = QLabel(text, objectName="Muted")
    label.setWordWrap(True)
    return label


def _slider(value: int, lo: int, hi: int, suffix: str = "") -> tuple[QSlider, QWidget]:
    slider, shown = QSlider(Qt.Orientation.Horizontal), QLabel()
    slider.valueChanged.connect(lambda v: shown.setText(f"{v}{suffix}"))
    slider.setRange(lo, hi)
    slider.setValue(value)
    shown.setText(f"{value}{suffix}")
    shown.setFixedWidth(44)
    row = QWidget()
    box = QHBoxLayout(row)
    box.setContentsMargins(0, 0, 0, 0)
    box.addWidget(slider)
    box.addWidget(shown)
    return slider, row


class ExportDialog(QDialog):
    SIZES = {"Full size": 0, "4K (3840 px)": 3840, "Large (2560 px)": 2560, "Full HD (1920 px)": 1920,
             "Instagram (1350 px)": 1350, "Web (1200 px)": 1200}

    def __init__(self, parent: QWidget, o: ExportOptions, count: int):
        super().__init__(parent)
        self.setWindowTitle("Export to JPEG")
        self.setMinimumWidth(520)
        self.options = o
        self.folder = QLineEdit(o.folder)
        self.folder.setPlaceholderText('A folder "JPEG" next to each photo')
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        where = QHBoxLayout()
        where.addWidget(self.folder, 1)
        where.addWidget(browse)
        self.name = QLineEdit(o.name)
        self.name.setToolTip("You can use {name}, {date} and {camera}")
        self.quality, quality_row = _slider(o.quality, 50, 100)
        self.size = QComboBox()
        self.size.addItems([*self.SIZES, "Custom…"])
        self.custom = QSpinBox()
        self.custom.setRange(200, 20000)
        self.custom.setSuffix(" px long edge")
        self.custom.setValue(o.long_edge or 3000)
        known = o.long_edge in self.SIZES.values()
        self.size.setCurrentIndex(list(self.SIZES.values()).index(o.long_edge) if known else len(self.SIZES))
        self.custom.setVisible(not known)
        self.size.currentIndexChanged.connect(lambda i: self.custom.setVisible(i == len(self.SIZES)))
        size_row = QHBoxLayout()
        size_row.addWidget(self.size, 1)
        size_row.addWidget(self.custom)
        self.space = QComboBox()
        self.space.addItems(SPACES)
        self.space.setCurrentText(o.space)
        self.space.setToolTip("sRGB is right for the web, social media and most print shops")
        self.sharpen = QComboBox()
        for label in ("Off", "Standard", "Strong"):
            self.sharpen.addItem(label, label.lower())
        self.sharpen.setCurrentIndex(max(0, self.sharpen.findData(o.sharpen)))
        self.metadata = QCheckBox("Keep camera data, stars and keywords")
        self.metadata.setChecked(o.metadata)
        self.location = QCheckBox("Include the GPS location")
        self.location.setChecked(o.location)
        self.location.setEnabled(o.metadata)
        self.metadata.toggled.connect(self.location.setEnabled)
        self.watermark = QLineEdit(o.watermark)
        self.watermark.setPlaceholderText("None, or for example © Your Name")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        go = buttons.addButton(f"Export {count} photo{'s' * (count != 1)}", QDialogButtonBox.ButtonRole.AcceptRole)
        go.setObjectName("Primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form = QFormLayout()
        form.setVerticalSpacing(10)
        for label, field in (("Folder", where), ("File name", self.name), ("Quality", quality_row), ("Size", size_row),
                             ("Colour space", self.space), ("Output sharpening", self.sharpen), ("Watermark", self.watermark),
                             ("", self.metadata), ("", self.location)):
            form.addRow(label, field)
        box = QVBoxLayout(self)
        box.setSpacing(14)
        box.addLayout(form)
        box.addWidget(_muted("Existing files are never overwritten. Your RAW files are never changed."))
        box.addWidget(buttons)

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export to", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def result_options(self) -> ExportOptions:
        i = self.size.currentIndex()
        edge = self.custom.value() if i == len(self.SIZES) else list(self.SIZES.values())[i]
        return replace(self.options, folder=self.folder.text().strip(), quality=self.quality.value(), long_edge=edge,
                       space=self.space.currentText(), sharpen=self.sharpen.currentData(), name=self.name.text().strip() or "{name}",
                       metadata=self.metadata.isChecked(), location=self.location.isChecked(), watermark=self.watermark.text())


class PreferencesDialog(QDialog):
    def __init__(self, parent: QWidget, prefs: Preferences, store: Store):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.resize(620, 600)
        self.prefs, self.store = prefs, store
        self.check_updates = QPushButton("Check for updates now")
        tabs = QTabWidget()
        for title, page in (("General", self._general()), ("AI", self._ai()), ("Your taste", self._taste()),
                            ("Panels", self._panels()), ("Appearance", self._appearance())):
            tabs.addTab(page, title)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box = QVBoxLayout(self)
        box.addWidget(tabs)
        box.addWidget(buttons)

    @staticmethod
    def _page(*widgets) -> QWidget:
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(16, 16, 16, 16)
        box.setSpacing(10)
        for w in widgets:
            box.addWidget(w, 1 if isinstance(w, QAbstractItemView) else 0)
        if not any(isinstance(w, QAbstractItemView) for w in widgets):
            box.addStretch()
        return page

    @staticmethod
    def _tick(text: str, on: bool) -> QCheckBox:
        box = QCheckBox(text)
        box.setChecked(on)
        return box

    def _general(self) -> QWidget:
        p = self.prefs
        self.auto_update = self._tick("Update automatically", p.auto_update)
        self.write_xmp = self._tick("Also save the sliders in XMP sidecars, for Lightroom and Camera Raw", p.write_xmp)
        return self._page(
            self.auto_update, _muted("New versions are downloaded from GitHub in the background and installed when you close "
                                     "or restart the app."),
            self.check_updates, self.write_xmp,
            _muted("Filters, LUTs, crop, tone curve and colour grading stay in RAW Developer. Your RAW files are never changed."),
            _muted(f"RAW Developer {__version__} · your edits are kept in {self.store.folder}"))

    def _ai(self) -> QWidget:
        p = self.prefs
        self.on_open = self._tick("Suggest by itself when I open a photo without edits", p.ai_on_open)
        self.strength, row = _slider(p.ai_strength, 0, 150, "%")
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setAccessibleName("Sliders the AI may set")
        for key, title in PANELS.items():
            sliders = [q for q in in_panel(key) if q.key != "look_amount"]
            if not sliders:
                continue
            top = QTreeWidgetItem([title])
            top.setFlags(top.flags() | Qt.ItemFlag.ItemIsAutoTristate | Qt.ItemFlag.ItemIsUserCheckable)
            self.tree.addTopLevelItem(top)
            for q in sliders:
                item = QTreeWidgetItem(top, [f"{q.group}: {q.label}" if q.group and q.group != q.label else q.label])
                item.setData(0, Qt.ItemDataRole.UserRole, q.key)
                item.setCheckState(0, OFF if q.key in p.ai_off else ON)
        return self._page(self.on_open, QLabel("How strong the suggestions are"), row,
                          QLabel("What “Suggest all” may set"), self.tree,
                          _muted("Sliders you untick keep their own ✦ button."))

    def _taste(self) -> QWidget:
        p, taste = self.prefs, self.store.taste()
        self.learn = self._tick("Learn from my edits", p.learn)
        rows = taste.summary()
        table = QTableWidget(len(rows), 4)
        table.setHorizontalHeaderLabels(["Kind of photo", "Slider", "You change it by", "Photos"])
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setShowGrid(False)
        for i, (scene, key, change, n) in enumerate(rows):
            q = PARAMS[key]
            name = f"{q.group}: {q.label}" if q.group and q.group != q.label else q.label
            for c, text in enumerate((vision.SCENE_LABELS.get(scene, scene), name, f"{change:+.{q.decimals}f}", str(n))):
                table.setItem(i, c, QTableWidgetItem(text))
        forget = QPushButton("Forget what it learned…")
        forget.setEnabled(bool(len(taste)))
        forget.clicked.connect(lambda: self._forget(table, forget))
        self.taste_note = _muted(f"Learned from {len(taste)} photo{'s' * (len(taste) != 1)}. After you change or export a photo, "
                                 "the difference with the AI's suggestion is remembered and added to the next ones. Photos that "
                                 "look alike count most. All of it stays on this PC.")
        return self._page(self.learn, self.taste_note, table, forget)

    def _forget(self, table: QTableWidget, button: QPushButton) -> None:
        if QMessageBox.question(self, "Your taste", "Forget everything it learned from your edits? Your edits themselves stay. "
                                "This cannot be undone.") == QMessageBox.StandardButton.Yes:
            self.store.forget_taste()
            table.setRowCount(0)
            button.setEnabled(False)
            self.taste_note.setText("Nothing learned yet.")

    def _panels(self) -> QWidget:
        self.panels = QListWidget()
        self.panels.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        for key in panel_order(self.prefs):
            item = QListWidgetItem(PANELS[key])
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags((item.flags() | Qt.ItemFlag.ItemIsUserCheckable) & ~Qt.ItemFlag.ItemIsDropEnabled)
            item.setCheckState(OFF if key in self.prefs.hidden_panels else ON)
            self.panels.addItem(item)
        return self._page(_muted("Drag to change the order, untick what you do not use."), self.panels)

    def _appearance(self) -> QWidget:
        self.accent = QComboBox()
        for name, value in ACCENTS.items():
            self.accent.addItem(name, value)
        self.accent.setCurrentIndex(max(0, self.accent.findData(self.prefs.accent)))
        self.background = QComboBox()
        for name in BACKGROUNDS:
            self.background.addItem(name.capitalize(), name)
        self.background.setCurrentIndex(max(0, self.background.findData(self.prefs.background)))
        return self._page(QLabel("Accent colour"), self.accent, QLabel("Background"), self.background)

    def result_preferences(self) -> Preferences:
        off = []
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            off += [top.child(j).data(0, Qt.ItemDataRole.UserRole) for j in range(top.childCount())
                    if top.child(j).checkState(0) == OFF]
        items = [self.panels.item(i) for i in range(self.panels.count())]
        return replace(self.prefs, auto_update=self.auto_update.isChecked(), write_xmp=self.write_xmp.isChecked(),
                       ai_on_open=self.on_open.isChecked(), ai_strength=self.strength.value(), ai_off=off,
                       learn=self.learn.isChecked(), panels=[i.data(Qt.ItemDataRole.UserRole) for i in items],
                       hidden_panels=[i.data(Qt.ItemDataRole.UserRole) for i in items if i.checkState() == OFF],
                       accent=self.accent.currentData(), background=self.background.currentData())


def panel_order(prefs: Preferences) -> list[str]:
    known = [k for k in prefs.panels if k in PANELS]
    return known + [k for k in PANELS if k not in known]
