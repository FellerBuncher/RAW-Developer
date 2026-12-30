"""The automatic export: what to do with the folder, and looking through the result."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..export import base_folder
from ..loader import find_photos
from ..store import AutoOptions, ExportOptions, Preferences
from .dialogs import EXISTING, muted, row
from .jobs import Jobs


class AutoDialog(QDialog):
    def __init__(self, parent: QWidget, prefs: Preferences, folder: Path, jobs: Jobs, images: bool):
        super().__init__(parent)
        self.setWindowTitle("Automatic export")
        self.setMinimumWidth(560)
        self.prefs, self.source, self.jobs, self.images = prefs, folder, jobs, images
        self._look = 0                                       # which count is the newest
        o = prefs.auto
        where = QLabel(str(folder))
        where.setWordWrap(True)
        self.subfolders = QCheckBox("Include the sub-folders")
        self.subfolders.setChecked(o.subfolders)
        self.found = muted("")
        self.filter = QCheckBox("The filter you usually choose for such photos")
        self.filter.setToolTip("Learned from your edits. Until you chose the same filter for a few similar photos, none is applied")
        self.sky = QCheckBox("Better sky, if there is one in the photo")
        self.vapour = QCheckBox("Bring out the vapour around aircraft")
        self.crop = QCheckBox("Crop around a small subject")
        for box, on in ((self.filter, o.filter), (self.sky, o.sky), (self.vapour, o.vapour), (self.crop, o.crop)):
            box.setChecked(on)
        self.preset = QComboBox()
        self.preset.addItem("Like the last export", "")
        for name in prefs.export_presets:
            self.preset.addItem(name, name)
        self.preset.setCurrentIndex(max(0, self.preset.findData(o.preset)))
        self.folder = QLineEdit(o.folder)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        self.existing = QComboBox()
        for key, text in EXISTING.items():
            self.existing.addItem(text, key)
        self.existing.setCurrentIndex(max(0, self.existing.findData(o.existing)))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.go = buttons.addButton("Start", QDialogButtonBox.ButtonRole.AcceptRole)
        self.go.setObjectName("Primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form = QFormLayout()
        form.setVerticalSpacing(10)
        what = QCheckBox("Every slider, as “Suggest all” would set it")
        what.setChecked(True)
        what.setEnabled(False)
        for label, field in (("Photos in", where), ("", self.subfolders), ("", self.found), ("The AI does", what), ("", self.filter),
                             ("", self.sky), ("", self.vapour), ("", self.crop), ("Export as", self.preset),
                             ("To folder", row(self.folder, browse)), ("If a file exists", self.existing)):
            form.addRow(label, field)
        box = QVBoxLayout(self)
        box.setSpacing(14)
        box.addLayout(form)
        box.addWidget(muted("The exported photos keep their file names and their sub-folders. Photos you edited yourself keep your edit. "
                            "When it is ready you see the exported photos, to delete what you do not like."))
        box.addWidget(buttons)
        self.preset.currentIndexChanged.connect(self._hint)
        self.subfolders.toggled.connect(self._count)
        self._hint()
        self._count()

    def _hint(self) -> None:
        self.folder.setPlaceholderText(str(base_folder(replace(self._export(), folder=""), self.source)))

    def _count(self) -> None:
        self._look += 1
        look, deep = self._look, self.subfolders.isChecked()
        self.found.setText("Counting…")

        def done(photos: list[Path]) -> None:
            if look == self._look:
                self.found.setText(f"{len(photos)} photo{'s' * (len(photos) != 1)}")
                self.go.setEnabled(bool(photos))

        self.jobs.run(lambda: find_photos(self.source, deep, self.images, lambda: look == self._look), done, self.found.setText, priority=5)

    def done(self, result: int) -> None:
        self._look += 1                                      # stop counting
        super().done(result)

    def _browse(self) -> None:
        if folder := QFileDialog.getExistingDirectory(self, "Export to", self.folder.text() or str(self.source)):
            self.folder.setText(folder)

    def _export(self) -> ExportOptions:
        name = self.preset.currentData()
        return self.prefs.preset(name) if name else self.prefs.export

    def options(self) -> tuple[AutoOptions, ExportOptions]:
        """What was chosen, to remember and to export with. The names and sub-folders always stay as they are."""
        auto = AutoOptions(self.subfolders.isChecked(), self.filter.isChecked(), self.sky.isChecked(), self.vapour.isChecked(),
                           self.crop.isChecked(), self.preset.currentData(), self.folder.text().strip(), self.existing.currentData(),
                           str(self.source))
        export = replace(self._export(), folder=auto.folder, existing=auto.existing, name="{name}", tree=True, versions=False)
        auto.output = str(base_folder(export, self.source))
        return auto, export


class ReviewBar(QWidget):
    """Above the exported photos."""

    delete = Signal()
    explorer = Signal()
    leave = Signal()

    def __init__(self):
        super().__init__(objectName="InfoBar")
        self.text = QLabel("Exported photos. Select what you do not like and delete it; the RAW files stay.")
        self.text.setMinimumWidth(80)
        box = QHBoxLayout(self)
        box.setContentsMargins(12, 6, 12, 6)
        box.addWidget(self.text, 1)
        for text, tip, signal in (("Delete", "Move the selected photos to the Recycle Bin (Del)", self.delete),
                                  ("Show in Explorer", "Open this folder in Windows", self.explorer),
                                  ("Back to the RAW files", "Close the exported photos", self.leave)):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(lambda _=False, s=signal: s.emit())
            box.addWidget(button)
