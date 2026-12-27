"""The histogram and the tone curve editor."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QToolButton, QVBoxLayout, QWidget

from ..pipeline import curve_values
from .theme import MUTED, Colours

CHANNELS = {"curve": ("RGB", "#d5d8de"), "curve_r": ("R", "#ff5f5f"), "curve_g": ("G", "#54c96a"), "curve_b": ("B", "#5b9dff")}


class Histogram(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(92)
        self.data: np.ndarray | None = None
        self.setToolTip("Distribution of the tones. A triangle lights up when shadows (left) or highlights (right) are cut off.")

    def show_data(self, data: np.ndarray | None) -> None:
        self.data = data
        self.update()

    def paintEvent(self, _event) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        q.fillRect(self.rect(), QColor(Colours.window))
        if self.data is None or not self.data.sum():
            return
        w, h = self.width(), self.height()
        height = np.sqrt(self.data)                    # small peaks stay visible
        top = np.percentile(height[:, 2:-2], 99.5) or 1
        q.setPen(Qt.PenStyle.NoPen)
        q.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
        for channel, colour in zip(height, ("#b03a3a", "#3a9a4a", "#3a62c0")):
            line = [QPointF(i / 255 * w, h - min(1.0, v / top) * (h - 14)) for i, v in enumerate(channel)]
            q.setBrush(QColor(colour))
            q.drawPolygon(QPolygonF([QPointF(0, h), *line, QPointF(w, h)]))
        q.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        share = self.data / self.data.sum(axis=1, keepdims=True)
        for cut, x, way in ((share[:, 0].max(), 5, 1), (share[:, 255].max(), w - 5, -1)):
            q.setBrush(QColor(Colours.accent if cut > 0.002 else Colours.border))
            q.drawPolygon(QPolygonF([QPointF(x, 4), QPointF(x + way * 9, 4), QPointF(x, 13)]))


class CurveGraph(QWidget):
    changed = Signal(bool)                              # finished?

    def __init__(self):
        super().__init__()
        self.setFixedHeight(210)
        self.points: list[list[float]] = [[0, 0], [1, 1]]
        self.colour = "#d5d8de"
        self.held: int | None = None
        self.setToolTip("Click to add a point, drag to move it, double-click to remove it")

    def _area(self) -> QRectF:
        return QRectF(8, 8, self.width() - 16, self.height() - 16)

    def _place(self, p) -> QPointF:
        a = self._area()
        return QPointF(a.left() + p[0] * a.width(), a.bottom() - p[1] * a.height())

    def _point(self, pos: QPointF) -> list[float]:
        a = self._area()
        x, y = (pos.x() - a.left()) / a.width(), (a.bottom() - pos.y()) / a.height()
        return [round(min(1.0, max(0.0, x)), 4), round(min(1.0, max(0.0, y)), 4)]

    def _hit(self, pos: QPointF) -> int | None:
        near = [((self._place(p) - pos).manhattanLength(), i) for i, p in enumerate(self.points)]
        distance, i = min(near)
        return i if distance < 14 else None

    def paintEvent(self, _event) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        a = self._area()
        q.fillRect(a, QColor(Colours.window))
        q.setPen(QPen(QColor(Colours.border), 1))
        for i in range(5):
            q.drawLine(QPointF(a.left() + a.width() * i / 4, a.top()), QPointF(a.left() + a.width() * i / 4, a.bottom()))
            q.drawLine(QPointF(a.left(), a.top() + a.height() * i / 4), QPointF(a.right(), a.top() + a.height() * i / 4))
        q.setPen(QPen(QColor(MUTED), 1, Qt.PenStyle.DotLine))
        q.drawLine(a.bottomLeft(), a.topRight())
        x = np.linspace(0, 1, 120)
        path = QPainterPath()
        for i, (px, py) in enumerate(zip(x, np.clip(curve_values(self.points, x), 0, 1))):
            at = self._place((px, py))
            path.moveTo(at) if i == 0 else path.lineTo(at)
        q.setPen(QPen(QColor(self.colour), 1.8))
        q.drawPath(path)
        q.setBrush(QColor(Colours.panel))
        for p in self.points:
            q.drawEllipse(self._place(p), 4.5, 4.5)

    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        self.held = self._hit(e.position())
        if self.held is None and len(self.points) < 12:
            new = self._point(e.position())
            self.points = sorted([*self.points, new])
            self.held = self.points.index(new)
            self.changed.emit(False)
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if self.held is None:
            return
        x, y = self._point(e.position())
        lo = self.points[self.held - 1][0] + 0.01 if self.held else 0.0
        hi = self.points[self.held + 1][0] - 0.01 if self.held < len(self.points) - 1 else 1.0
        self.points[self.held] = [min(hi, max(lo, x)), y]
        self.update()
        self.changed.emit(False)

    def mouseReleaseEvent(self, _e) -> None:
        if self.held is not None:
            self.held = None
            self.changed.emit(True)

    def mouseDoubleClickEvent(self, e) -> None:
        i = self._hit(e.position())
        self.held = None
        if i not in (None, 0, len(self.points) - 1):
            del self.points[i]
            self.update()
            self.changed.emit(True)


class CurveEditor(QWidget):
    changed = Signal(str, object, bool)                 # channel, points or None, finished?

    def __init__(self):
        super().__init__()
        self.values: dict[str, list | None] = dict.fromkeys(CHANNELS)
        self.channel = "curve"
        self.graph = CurveGraph()
        self.graph.changed.connect(self._edited)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.buttons = {}
        for key, (name, _) in CHANNELS.items():
            b = QToolButton(text=name)
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setChecked(key == "curve")
            b.clicked.connect(lambda _=False, k=key: self._pick(k))
            row.addWidget(b)
            self.buttons[key] = b
        row.addStretch()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addLayout(row)
        box.addWidget(self.graph)

    def _pick(self, channel: str) -> None:
        self.channel = channel
        self._refresh()

    def _refresh(self) -> None:
        points = self.values[self.channel] or [[0, 0], [1, 1]]
        self.graph.points = [list(p) for p in points]
        self.graph.colour = CHANNELS[self.channel][1]
        self.graph.update()

    def _edited(self, finished: bool) -> None:
        points = [list(p) for p in self.graph.points]
        value = None if points == [[0, 0], [1, 1]] else points
        self.values[self.channel] = value
        self.changed.emit(self.channel, value, finished)

    def show_settings(self, s: dict) -> None:
        self.values = {k: s[k] for k in CHANNELS}
        if self.graph.held is None:
            self._refresh()
