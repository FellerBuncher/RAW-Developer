"""Browse folders inside the app: a tree of folders, tiles of the sub-folders and thumbnails of the photos."""
from __future__ import annotations

import os
import stat
from collections.abc import Callable
from itertools import islice
from pathlib import Path

import numpy as np
from PySide6.QtCore import QDir, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileSystemModel,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QSlider,
    QSplitter,
    QToolButton,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from ..loader import RAW_EXTENSIONS, load_preview
from .auto import ReviewBar
from .filmstrip import PATH, Filmstrip, Tile
from .jobs import Jobs, to_qimage
from .theme import MUTED, Colours

COVER = QSize(132, 88)
MOST_FOLDERS = 500


def sub_folders(folder: Path) -> list[Path]:
    """The folders in a folder, without hidden and system ones."""
    hidden = stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM
    found = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    attributes = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
                    if entry.is_dir() and not entry.name.startswith((".", "$")) and not attributes & hidden:
                        found.append(Path(entry.path))
                except OSError:
                    continue
    except OSError:                                    # no access, or the disk is gone
        return []
    return sorted(found, key=lambda p: p.name.lower())[:MOST_FOLDERS]


def photos_in(folder: Path) -> list[Path]:
    try:
        with os.scandir(folder) as entries:
            return sorted(Path(e.path) for e in entries if os.path.splitext(e.name)[1].lower() in RAW_EXTENSIONS)
    except OSError:
        return []


def peek(folder: Path) -> tuple[int, QImage | None]:
    """How many RAW photos are in a folder, and one of them; when it has none, one from a folder in it."""
    photos = photos_in(folder)
    inside = photos or next((p for sub in islice(sub_folders(folder), 12) if (p := photos_in(sub))), [])
    for photo in inside[:2]:                           # the first one may be damaged
        try:
            return len(photos), to_qimage(np.asarray(load_preview(photo, 2 * COVER.width())))
        except Exception:                              # any reason: it is only a picture on a tile
            continue
    return len(photos), None


class _Grid(QListView):
    """The photos of the folder. It shares its photos and its selection with the strip."""

    chosen = Signal()                                  # double-click or Enter
    menu_wanted = Signal(object)

    def __init__(self, strip: Filmstrip):
        super().__init__(objectName="Grid")
        self.message = ""
        self.setModel(strip.model())
        self.setSelectionModel(strip.selectionModel())
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setAccessibleName("Photos in this folder")
        self.activated.connect(lambda _: self.chosen.emit())

    def set_width(self, width: int) -> None:
        self.setItemDelegate(Tile(self, QSize(width, width * 2 // 3 + 44), named=True))

    def contextMenuEvent(self, e) -> None:
        self.menu_wanted.emit(e.globalPos())

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if not self.model().rowCount():
            q = QPainter(self.viewport())
            q.setPen(QColor(MUTED))
            q.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)


class Browser(QWidget):
    folder_wanted = Signal(object)                     # a Path
    develop = Signal()                                 # go on with the chosen photo
    menu_wanted = Signal(object)
    resized = Signal(int)                              # width of the thumbnails

    def __init__(self, strip: Filmstrip, jobs: Jobs, width: int):
        super().__init__()
        self.jobs, self.folder = jobs, None
        self._visit = 0                                # results for an earlier visit to a folder are ignored
        self.files = QFileSystemModel(self)
        self.files.setOption(QFileSystemModel.Option.DontUseCustomDirectoryIcons)
        self.files.setFilter(QDir.Filter.AllDirs | QDir.Filter.Drives | QDir.Filter.NoDotAndDotDot)
        self.files.setRootPath("")
        self.tree = QTreeView(objectName="Folders")
        self.tree.setModel(self.files)
        self.tree.setHeaderHidden(True)
        for column in range(1, self.files.columnCount()):
            self.tree.hideColumn(column)
        self.tree.setAccessibleName("Folders")
        self.tree.selectionModel().currentChanged.connect(lambda now, _: now.isValid() and self._want(self.files.filePath(now)))
        self.up = QToolButton(text="↑")
        self.up.setToolTip("To the folder this one is in")
        self.up.setAccessibleName("Up one folder")
        self.up.clicked.connect(lambda: self.folder and self._want(self.folder.parent))
        self.where = QLabel("", objectName="Muted")
        self.where.setMinimumWidth(60)
        self.size = QSlider(Qt.Orientation.Horizontal)
        self.size.setRange(120, 280)
        self.size.setFixedWidth(110)
        self.size.setToolTip("Size of the thumbnails")
        self.size.setAccessibleName("Size of the thumbnails")
        self.folders = QListWidget(objectName="Grid")
        self.folders.setViewMode(QListView.ViewMode.IconMode)
        self.folders.setMovement(QListView.Movement.Static)
        self.folders.setWrapping(False)
        self.folders.setIconSize(COVER)
        self.folders.setGridSize(COVER + QSize(16, 46))
        self.folders.setFixedHeight(COVER.height() + 60)
        self.folders.setAccessibleName("Folders in this folder")
        self.folders.itemClicked.connect(lambda item: self._want(item.data(PATH)))
        self.folders.itemActivated.connect(lambda item: self._want(item.data(PATH)))
        self.grid = _Grid(strip)
        self.grid.chosen.connect(self.develop)
        self.grid.menu_wanted.connect(self.menu_wanted)
        self.size.valueChanged.connect(self.grid.set_width)
        self.size.valueChanged.connect(self.resized)
        self.size.setValue(width)
        self.grid.set_width(self.size.value())
        head = QHBoxLayout()
        head.setContentsMargins(12, 8, 12, 4)
        head.setSpacing(10)
        head.addWidget(self.up)
        head.addWidget(self.where, 1)
        head.addWidget(self.size)
        right = QWidget()
        box = QVBoxLayout(right)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        self.review = ReviewBar()
        self.review.hide()
        box.addWidget(self.review)
        box.addLayout(head)
        box.addWidget(self.folders)
        box.addWidget(self.grid, 1)
        split = QSplitter()
        split.setHandleWidth(1)
        split.addWidget(self.tree)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([230, 800])
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(split)

    def _want(self, folder: str | Path) -> None:
        if Path(folder) != self.folder:
            self.folder_wanted.emit(Path(folder))

    def show_folder(self, folder: Path) -> None:
        """Follow the app to a folder."""
        self.folder = folder
        self._visit += 1
        visit = self._visit
        self.where.setText(str(folder))
        self.where.setToolTip(str(folder))
        self.up.setEnabled(folder.parent != folder)
        with QSignalBlocker(self.tree.selectionModel()):
            index = self.files.index(str(folder))
            self.tree.setCurrentIndex(index)
            self.tree.scrollTo(index)
        self.tree.viewport().update()
        self.folders.clear()
        self.folders.hide()
        self.jobs.run(lambda: sub_folders(folder), lambda found: visit == self._visit and self._show_tiles(found))

    def _show_tiles(self, found: list[Path]) -> None:
        visit = self._visit
        self.folders.setVisible(bool(found))
        empty = QPixmap(COVER)
        empty.fill(QColor(Colours.panel))
        for sub in found:
            item = QListWidgetItem(QIcon(empty), sub.name)
            item.setData(PATH, sub)
            item.setToolTip(str(sub))
            self.folders.addItem(item)
            self.jobs.run(lambda sub=sub: peek(sub) if visit == self._visit else (0, None), self._cover(visit, item, sub.name))

    def _cover(self, visit: int, item: QListWidgetItem, name: str) -> Callable:
        def show(result: tuple[int, QImage | None]) -> None:
            if visit != self._visit:                   # the tile is gone
                return
            count, image = result
            if count:
                item.setText(f"{name}\n{count} photo{'s' * (count != 1)}")
            if image is not None:
                size = COVER * self.devicePixelRatioF()
                cover = QPixmap.fromImage(image.scaled(size, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                                       Qt.TransformationMode.SmoothTransformation).copy(0, 0, size.width(), size.height()))
                item.setIcon(QIcon(cover))
        return show

    def show_current(self) -> None:
        if (now := self.grid.currentIndex()).isValid():
            self.grid.scrollTo(now, QAbstractItemView.ScrollHint.PositionAtCenter)
        self.grid.setFocus()
