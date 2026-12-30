"""The bar at the top: folder, search, view and export."""
from __future__ import annotations

from PySide6.QtCore import QStringListModel, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QCheckBox, QComboBox, QCompleter, QHBoxLayout, QLabel, QLineEdit, QMenu, QToolButton, QWidget


class TopBar(QWidget):
    open_folder = Signal()
    browse = Signal(bool)                        # show the folders and thumbnails
    scope_changed = Signal()                     # sub-folders or JPEGs ticked
    searched = Signal()
    compare = Signal(str)                        # after, before, split
    undo = Signal()
    redo = Signal()
    zoom = Signal()
    export = Signal()
    export_menu = Signal(QMenu)                  # fill it, it is about to open
    tools_menu = Signal(QMenu)
    paper_menu = Signal(QMenu)
    paper = Signal(bool)                         # print preview
    preferences = Signal()
    automatic = Signal()

    def __init__(self, subfolders: bool, images_too: bool):
        super().__init__(objectName="TopBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)       # otherwise the style sheet's colour is not painted
        folder = QToolButton(text="Open folder…")
        folder.setToolTip("Open a folder with photos (Ctrl+O)")
        folder.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        folder.clicked.connect(lambda: self.open_folder.emit())
        menu = QMenu(folder)
        folder.setMenu(menu)
        self.subfolders = self._option(menu, "Include sub-folders", subfolders)
        self.images = self._option(menu, "Show JPEG, TIFF and PNG too", images_too)

        self.browsing = self._toggle("Browse", "Folders and thumbnails (G)")
        self.browsing.toggled.connect(self.browse)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search people, aircraft, kinds, names…")
        self.search.setToolTip('Uses the names and kinds from RAW Sorter, and file and folder names.\n'
                               'Several words narrow it down; "quotes" keep a name together. (Ctrl+F)')
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(170)
        self.words = QStringListModel(self)
        completer = QCompleter(self.words, self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setMaxVisibleItems(14)
        self.search.setCompleter(completer)
        self._wait = QTimer(self, singleShot=True, interval=180)
        self._wait.timeout.connect(self.searched)
        self.search.textChanged.connect(lambda _: self._wait.start())
        self.stars = QComboBox()
        self.stars.setAccessibleName("Minimum number of stars")
        self.stars.addItem("All stars", 0)
        for n in range(1, 6):
            self.stars.addItem("★" * n + ("" if n == 5 else " +"), n)
        self.stars.currentIndexChanged.connect(lambda _: self.searched.emit())
        self.everywhere = QCheckBox("Everywhere")
        self.everywhere.setToolTip("Also find photos in other folders that you named in RAW Sorter")
        self.everywhere.toggled.connect(self.searched)
        self.count = QLabel("", objectName="Muted")

        self.before = self._toggle("Before", "Show the undeveloped photo (\\)")
        self.split = self._toggle("Split", "Before and after side by side (Y)")
        self.before.clicked.connect(lambda on: self._compare("before" if on else "after"))
        self.split.clicked.connect(lambda on: self._compare("split" if on else "after"))
        self.undo_button = self._button("↶", "Undo (Ctrl+Z)", self.undo)
        self.redo_button = self._button("↷", "Redo (Ctrl+Y)", self.redo)
        zoom = self._button("100%", "Zoom to 100% and back (Z, or double-click)", self.zoom)
        prefs = self._button("⚙", "Preferences (Ctrl+,)", self.preferences)
        self.proof = self._toggle("Paper", "How it will look printed (S). The arrow has the kinds of paper")
        self.proof.toggled.connect(self.paper)
        self._menu(self.proof, self.paper_menu)
        tools = QToolButton(text="Photos ▾")
        tools.setToolTip("For the selected photos: match a series, heal dust, HDR and panorama")
        self._menu(tools, self.tools_menu, QToolButton.ToolButtonPopupMode.InstantPopup)
        export = QToolButton(text="Export…", objectName="Primary")
        export.setToolTip("Export the selected photos (Ctrl+E). The arrow exports at once with a preset")
        export.clicked.connect(self.export)
        self._menu(export, self.export_menu)
        auto = self._button("✦ Auto", "Export the whole folder automatically, with what the AI suggests (Ctrl+Shift+E)", self.automatic)
        auto.setObjectName("Auto")

        box = QHBoxLayout(self)
        box.setContentsMargins(12, 8, 12, 8)
        box.setSpacing(8)
        box.addWidget(folder)
        box.addWidget(self.browsing)
        box.addSpacing(6)
        box.addWidget(self.search, 1)
        for w in (self.stars, self.everywhere, self.count):
            box.addWidget(w)
        box.addSpacing(6)
        for w in (tools, self.undo_button, self.redo_button, self.before, self.split, self.proof, zoom, prefs, auto, export):
            box.addWidget(w)

    def _option(self, menu: QMenu, text: str, on: bool) -> QAction:
        action = menu.addAction(text)
        action.setCheckable(True)
        action.setChecked(on)
        action.toggled.connect(lambda _: self.scope_changed.emit())
        return action

    @staticmethod
    def _button(text: str, tip: str, signal) -> QToolButton:
        b = QToolButton(text=text)
        b.setToolTip(tip)
        b.setAccessibleName(tip.split(" (")[0])
        b.clicked.connect(lambda: signal.emit())
        return b

    @staticmethod
    def _toggle(text: str, tip: str) -> QToolButton:
        b = QToolButton(text=text)
        b.setCheckable(True)
        b.setToolTip(tip)
        return b

    @staticmethod
    def _menu(button: QToolButton, signal, mode=QToolButton.ToolButtonPopupMode.MenuButtonPopup) -> None:
        menu = QMenu(button)
        menu.aboutToShow.connect(lambda: signal.emit(menu))
        button.setMenu(menu)
        button.setPopupMode(mode)

    def _compare(self, mode: str) -> None:
        self.before.setChecked(mode == "before")
        self.split.setChecked(mode == "split")
        self.compare.emit(mode)

    def query(self) -> tuple[str, int]:
        return self.search.text().strip(), self.stars.currentData()

    def set_tags(self, tags: list[tuple[str, int]]) -> None:
        self.words.setStringList([f'"{t}"' if " " in t else t for t, _ in tags])
