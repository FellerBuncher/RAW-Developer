"""Export and preferences windows."""
from __future__ import annotations

from dataclasses import asdict, replace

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
    QInputDialog,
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
from .sliders import SPARK
from .theme import ACCENTS, BACKGROUNDS

ON, OFF = Qt.CheckState.Checked, Qt.CheckState.Unchecked
EXISTING = {"number": "Keep both: the new one gets a number", "replace": "Replace it", "skip": "Leave it, do not export again"}


def muted(text: str) -> QLabel:
    label = QLabel(text, objectName="Muted")
    label.setWordWrap(True)
    return label


def row(*widgets) -> QHBoxLayout:
    row = QHBoxLayout()
    for i, w in enumerate(widgets):
        row.addWidget(w, 1 if i == 0 else 0)
    return row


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
    SIZES = {"Full size": 0, "4K (3840 px)": 3840, "Large (2560 px)": 2560, "Web (2048 px)": 2048, "Full HD (1920 px)": 1920,
             "Instagram (1350 px)": 1350, "Small (1200 px)": 1200}

    def __init__(self, parent: QWidget, prefs: Preferences, count: int):
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.setMinimumWidth(520)
        self.prefs, self.presets = prefs, dict(prefs.export_presets)
        self.preset = QComboBox()
        self.preset.setAccessibleName("Preset")
        self.preset.activated.connect(self._use_preset)
        save, self.delete = QPushButton("Save as…"), QPushButton("Delete")
        save.clicked.connect(self._save_preset)
        self.delete.clicked.connect(self._delete_preset)
        self.folder = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        self.name = QLineEdit()
        self.name.setToolTip("You can use {name}, {date} and {camera}")
        self.format = QComboBox()
        self.format.addItem("JPEG", "JPEG")
        self.format.addItem("TIFF, 16-bit (for printing and other programs)", "TIFF")
        self.quality, self.quality_row = _slider(92, 50, 100)
        self.size = QComboBox()
        self.size.addItems([*self.SIZES, "Custom…"])
        self.custom = QSpinBox()
        self.custom.setRange(200, 20000)
        self.custom.setSuffix(" px long edge")
        self.enlarge = QCheckBox(f"Twice as large with AI {SPARK}")
        self.enlarge.setToolTip("For hard crops: sharper than ordinary enlarging. It makes up fine detail, so check small text.\n"
                                "Takes a second or more per megapixel; skipped when the photo is larger than the chosen size")
        self.space = QComboBox()
        self.space.addItems(SPACES)
        self.space.setToolTip("sRGB is right for the web, social media and most print shops")
        self.sharpen = QComboBox()
        for label in ("Off", "Standard", "Strong"):
            self.sharpen.addItem(label, label.lower())
        self.metadata, self.location = QCheckBox("Keep camera data, stars and keywords"), QCheckBox("Include the GPS location")
        self.metadata.toggled.connect(self.location.setEnabled)
        self.versions = QCheckBox("Every version of the photo")
        self.tree = QCheckBox("Keep the sub-folders")
        self.tree.setToolTip("The export folder gets the same sub-folders as the folder you opened")
        self.existing = QComboBox()
        for key, text in EXISTING.items():
            self.existing.addItem(text, key)
        self.watermark = QLineEdit()
        self.watermark.setPlaceholderText("None, or for example © Your Name")
        self.format.currentIndexChanged.connect(self._formatted)
        self.size.currentIndexChanged.connect(lambda i: self.custom.setVisible(i == len(self.SIZES)))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        go = buttons.addButton(f"Export {count} photo{'s' * (count != 1)}", QDialogButtonBox.ButtonRole.AcceptRole)
        go.setObjectName("Primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form = QFormLayout()
        form.setVerticalSpacing(10)
        for label, field in (("Preset", row(self.preset, save, self.delete)), ("Folder", row(self.folder, browse)),
                             ("", self.tree), ("File name", self.name), ("If a file exists", self.existing),
                             ("Format", self.format), ("Quality", self.quality_row),
                             ("Size", row(self.size, self.custom)), ("", self.enlarge), ("Colour space", self.space),
                             ("Output sharpening", self.sharpen), ("Watermark", self.watermark), ("", self.metadata), ("", self.location),
                             ("", self.versions)):
            form.addRow(label, field)
        box = QVBoxLayout(self)
        box.setSpacing(14)
        box.addLayout(form)
        box.addWidget(muted("Your RAW files are never changed."))
        box.addWidget(buttons)
        self._list_presets()
        self.show_options(prefs.export)

    def _formatted(self) -> None:
        kind = self.format.currentData()
        self.quality_row.setEnabled(kind == "JPEG")
        self.folder.setPlaceholderText(f'A folder "{kind}" in the folder you opened')

    def show_options(self, o: ExportOptions) -> None:
        self.folder.setText(o.folder)
        self.name.setText(o.name)
        self.format.setCurrentIndex(max(0, self.format.findData(o.format)))
        self._formatted()
        self.quality.setValue(o.quality)
        known = o.long_edge in self.SIZES.values()
        self.custom.setValue(o.long_edge or 3000)
        self.size.setCurrentIndex(list(self.SIZES.values()).index(o.long_edge) if known else len(self.SIZES))
        self.custom.setVisible(not known)
        self.enlarge.setChecked(o.enlarge)
        self.space.setCurrentText(o.space)
        self.sharpen.setCurrentIndex(max(0, self.sharpen.findData(o.sharpen)))
        self.metadata.setChecked(o.metadata)
        self.location.setChecked(o.location)
        self.location.setEnabled(o.metadata)
        self.versions.setChecked(o.versions)
        self.tree.setChecked(o.tree)
        self.existing.setCurrentIndex(max(0, self.existing.findData(o.existing)))
        self.watermark.setText(o.watermark)

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export to", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def result_options(self) -> ExportOptions:
        i = self.size.currentIndex()
        edge = self.custom.value() if i == len(self.SIZES) else list(self.SIZES.values())[i]
        return ExportOptions(folder=self.folder.text().strip(), format=self.format.currentData(), quality=self.quality.value(),
                             long_edge=edge, space=self.space.currentText(), sharpen=self.sharpen.currentData(),
                             name=self.name.text().strip() or "{name}", metadata=self.metadata.isChecked(),
                             location=self.location.isChecked(), watermark=self.watermark.text(), enlarge=self.enlarge.isChecked(),
                             versions=self.versions.isChecked(), tree=self.tree.isChecked(), existing=self.existing.currentData())

    # ------------------------------------------------------------------ presets
    def _list_presets(self, current: str = "") -> None:
        self.preset.clear()
        self.preset.addItems(["Choose…", *self.presets])
        self.preset.setCurrentText(current or "Choose…")
        self.delete.setEnabled(bool(current))

    def _use_preset(self, i: int) -> None:
        self.delete.setEnabled(i > 0)
        if i:
            now = replace(self.prefs, export=self.result_options(), export_presets=self.presets)
            self.show_options(now.preset(self.preset.currentText()))

    def _save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save preset", "Name:", text=self.preset.currentText() if self.preset.currentIndex() else "")
        if ok and name.strip():
            self.presets[name.strip()] = asdict(self.result_options())
            self._list_presets(name.strip())

    def _delete_preset(self) -> None:
        self.presets.pop(self.preset.currentText(), None)
        self._list_presets()

    def reject(self) -> None:
        """Presets you saved stay, also without exporting."""
        self.prefs.export_presets = self.presets
        super().reject()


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
            self.auto_update, muted("New versions are downloaded from GitHub in the background and installed when you close "
                                     "or restart the app."),
            self.check_updates, self.write_xmp,
            muted("Filters, LUTs, crop, tone curve and colour grading stay in RAW Developer. Your RAW files are never changed."),
            muted(f"RAW Developer {__version__} · your edits are kept in {self.store.folder}"))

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
                          muted("Sliders you untick keep their own ✦ button."))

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
        self.taste_note = muted(f"Learned from {len(taste)} photo{'s' * (len(taste) != 1)}. After you change or export a photo, "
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
        return self._page(muted("Drag to change the order, untick what you do not use."), self.panels)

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
