"""The strip of thumbnails below the photo."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
from PySide6.QtCore import QAbstractListModel, QModelIndex, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QAbstractItemView, QListView, QStyle, QStyledItemDelegate

from ..loader import load_preview
from .jobs import Jobs, to_qimage
from .theme import MUTED, OK, REJECT, TEXT, Colours

CELL = QSize(132, 104)
THUMB_EDGE = 240
KEEP = 1500
PATH = Qt.ItemDataRole.UserRole


class PhotoModel(QAbstractListModel):
    def __init__(self, jobs: Jobs, parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self.photos: list[Path] = []
        self.rows: dict[Path, int] = {}
        self.thumbs: OrderedDict[Path, QImage] = OrderedDict()
        self.loading: set[Path] = set()
        self.ratings: dict[Path, int | None] = {}
        self.tips: dict[Path, str] = {}
        self.state: dict[Path, str] = {}               # "edited" or "exported"

    def show(self, photos: list[Path]) -> None:
        self.beginResetModel()
        self.photos, self.rows = photos, {p: i for i, p in enumerate(photos)}
        self.jobs.pool.clear()                         # thumbnails of what is no longer shown
        self.loading.clear()
        self.endResetModel()

    def rowCount(self, _parent: QModelIndex | None = None) -> int:
        return len(self.photos)

    def data(self, index: QModelIndex, role: int):
        if not index.isValid():
            return None
        path = self.photos[index.row()]
        if role == PATH:
            return path
        if role == Qt.ItemDataRole.AccessibleTextRole:
            return path.name
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{path.name}\n{self.tips.get(path, '')}".strip()
        if role == Qt.ItemDataRole.DecorationRole:
            if path in self.thumbs:
                self.thumbs.move_to_end(path)
                return self.thumbs[path]
            self._load(path)
        return None

    def _load(self, path: Path) -> None:
        if path in self.loading:
            return
        self.loading.add(path)

        def work() -> QImage:
            return to_qimage(np.asarray(load_preview(path, THUMB_EDGE)))

        def failed(_message: str) -> None:             # unreadable: an empty tile, and do not try again
            self.set_thumb(path, QImage())

        self.jobs.run(work, lambda image: self.set_thumb(path, image, replace=False), failed)

    def set_thumb(self, path: Path, image: QImage, replace: bool = True) -> None:
        self.loading.discard(path)
        if replace or path not in self.thumbs:
            self.thumbs[path] = image
        while len(self.thumbs) > KEEP:
            self.thumbs.popitem(last=False)
        self.refresh(path)

    def refresh(self, path: Path) -> None:
        if path in self.rows:
            index = self.index(self.rows[path])
            self.dataChanged.emit(index, index)


class Tile(QStyledItemDelegate):
    """A thumbnail with its stars; in the folder browser larger and with the file name."""

    def __init__(self, parent, size: QSize = CELL, named: bool = False):
        super().__init__(parent)
        self.size, self.named = size, named

    def sizeHint(self, _option, _index) -> QSize:
        return self.size

    def paint(self, q: QPainter, option, index) -> None:
        model: PhotoModel = index.model()
        path = index.data(PATH)
        cell = option.rect.adjusted(3, 3, -3, -3)
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        q.save()
        q.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        q.setPen(QPen(QColor(Colours.accent), 2) if chosen else Qt.PenStyle.NoPen)
        q.setBrush(QColor(Colours.hover if chosen else Colours.panel))
        q.drawRoundedRect(cell, 5, 5)
        image = index.data(Qt.ItemDataRole.DecorationRole)
        area = cell.adjusted(5, 5, -5, -36 if self.named else -19)
        if image is not None and not image.isNull():
            size = image.size().scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
            place = QRect(0, 0, size.width(), size.height())
            place.moveCenter(area.center())
            q.drawImage(place, image)
        stars = model.ratings.get(path)
        foot = QRect(cell.left() + 7, cell.bottom() - 18, cell.width() - 14, 16)
        if self.named:
            q.setPen(QColor(TEXT))
            name = q.fontMetrics().elidedText(path.name, Qt.TextElideMode.ElideMiddle, foot.width())
            q.drawText(foot.translated(0, -17), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
        q.setPen(QColor(REJECT if stars == -1 else Colours.accent))
        q.drawText(foot, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "✕" if stars == -1 else "★" * (stars or 0))
        state = model.state.get(path)
        if state:
            q.setPen(QColor(OK if state == "exported" else MUTED))
            q.drawText(foot, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "exported" if state == "exported" else "edited")
        q.restore()


class Filmstrip(QListView):
    opened = Signal(object)
    menu_wanted = Signal(object)                       # where on the screen

    def __init__(self, model: PhotoModel):
        super().__init__(objectName="Filmstrip")
        self.setModel(model)
        self.setItemDelegate(Tile(self))
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedHeight(CELL.height() + 14)
        self.setAccessibleName("Photos")
        self.selectionModel().currentChanged.connect(lambda now, _: now.isValid() and self.opened.emit(now.data(PATH)))

    def selected(self) -> list[Path]:
        return [i.data(PATH) for i in sorted(self.selectedIndexes(), key=lambda i: i.row())]

    def go(self, path: Path) -> None:
        row = self.model().rows.get(path)
        if row is not None:
            self.setCurrentIndex(self.model().index(row))
            self.scrollTo(self.currentIndex(), QAbstractItemView.ScrollHint.PositionAtCenter)

    def step(self, by: int) -> None:
        row = self.currentIndex().row() + by
        if 0 <= row < self.model().rowCount():
            self.go(self.model().photos[row])

    def contextMenuEvent(self, e) -> None:
        self.menu_wanted.emit(e.globalPos())

    def wheelEvent(self, e) -> None:
        bar = self.horizontalScrollBar()
        bar.setValue(bar.value() - (e.angleDelta().y() or e.angleDelta().x()))
