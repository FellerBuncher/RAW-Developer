"""The big picture: zooming, panning, before/after and the crop tool."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from .jobs import Rect, Rendered, clipped
from .theme import MUTED, Colours, app_pixmap

MAX_ZOOM = 4.0
WHOLE: Rect = (0.0, 0.0, 1.0, 1.0)


WELCOME = "Open a folder with RAW photos, or drop one here"


class Welcome(QWidget):
    """What you see before the first folder is open."""

    open_folder = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        icon = QLabel()
        icon.setPixmap(app_pixmap(96))
        text = QLabel("Open or drop a folder of RAW files (Canon, Nikon, Sony, Fujifilm, Olympus, Panasonic, Pentax, Leica, DNG…).\n"
                      "Press “Suggest all” and the AI sets the sliders. Change what you like: it learns your taste.\n"
                      "Your RAW files are never changed.", objectName="Muted")
        text.setWordWrap(True)
        button = QPushButton("Open folder…", objectName="Primary")
        button.setFixedWidth(200)
        button.clicked.connect(lambda: self.open_folder.emit())
        box = QVBoxLayout(self)
        box.addStretch(1)
        for w in (icon, QLabel("Develop your photos", objectName="Welcome"), text):
            w.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box.addWidget(w)
        box.addSpacing(12)
        box.addWidget(button, alignment=Qt.AlignmentFlag.AlignCenter)
        box.addStretch(2)


class Canvas(QWidget):
    view_changed = Signal()                      # another part or size of the photo is needed
    crop_changed = Signal(object, bool)          # [x0, y0, x1, y1], finished?
    dropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.message = ""
        self.compare = "after"                   # after, before, split
        self.split = 0.5
        self.tool = None                         # the LocalView: draws and takes clicks while it is active
        self.show_clipping = self.show_focus = False
        self._clipped: dict[int, QImage] = {}    # per picture on screen
        self.placement = np.eye(3)               # fractions of the untouched photo -> of what is shown
        self._settle = QTimer(self, singleShot=True, interval=90)
        self._settle.timeout.connect(self.view_changed)
        self.welcome = Welcome(self)
        box = QVBoxLayout(self)
        box.setContentsMargins(24, 0, 24, 0)
        box.addWidget(self.welcome)
        self.clear()

    def clear(self, message: str = "") -> None:
        self.message = message
        self.welcome.setVisible(message == WELCOME)
        self.full = (0, 0)                       # size of the finished photo in pixels
        self.zoom: float | None = None           # screen pixels per photo pixel; None = fit the window
        self.centre = QPointF(0.5, 0.5)
        self.whole: dict[str, QImage | None] = {}
        self.detail: dict[str, QImage | None] = {}
        self.detail_area: Rect = WHOLE
        self.focus: list[list[float]] = []       # in fractions of the untouched photo
        self.crop: list[float] | None = None     # set while the crop tool is open
        self.ratio: float | None = None          # width / height the crop must keep, in photo pixels
        self._grab: tuple | None = None
        self.update()

    # ------------------------------------------------------------------ where things are
    def _dpr(self) -> float:
        return self.devicePixelRatioF()

    def fit_scale(self) -> float:
        margin = 24 if self.crop is not None else 0
        w, h = max(1, self.full[0]), max(1, self.full[1])
        return min((self.width() - margin) * self._dpr() / w, (self.height() - margin) * self._dpr() / h)

    def scale(self) -> float:
        return self.zoom or min(self.fit_scale(), MAX_ZOOM)

    def picture_rect(self) -> QRectF:
        """The whole photo in widget coordinates; may be larger than the widget."""
        k = self.scale() / self._dpr()
        w, h = self.full[0] * k, self.full[1] * k
        x = self.width() / 2 - self.centre.x() * w if w > self.width() else (self.width() - w) / 2
        y = self.height() / 2 - self.centre.y() * h if h > self.height() else (self.height() - h) / 2
        return QRectF(x, y, w, h)

    def visible(self) -> Rect:
        """The part of the photo on screen, with a small margin."""
        r = self.picture_rect()
        if self.zoom is None or r.isEmpty():
            return WHOLE
        pad = 30
        return (max(0.0, (-pad - r.x()) / r.width()), max(0.0, (-pad - r.y()) / r.height()),
                min(1.0, (self.width() + pad - r.x()) / r.width()), min(1.0, (self.height() + pad - r.y()) / r.height()))

    def _to_photo(self, pos: QPointF) -> QPointF:
        r = self.picture_rect()
        return QPointF((pos.x() - r.x()) / max(1.0, r.width()), (pos.y() - r.y()) / max(1.0, r.height()))

    def place_tool(self) -> None:
        r, m = self.picture_rect(), self.placement
        photo = QTransform(*(float(v) for v in (m / m[2, 2]).T.ravel()))
        self.tool.place(photo * QTransform(r.width(), 0, 0, r.height(), r.x(), r.y()), r)

    def _tool(self):
        """The tool for masks and healing, when it is in use."""
        if not self.tool or not self.tool.active or not self.full[0]:
            return None
        self.place_tool()
        return self.tool

    # ------------------------------------------------------------------ content
    def show_render(self, result: Rendered) -> None:
        target = {"after": result.after, "before": result.before}
        if result.request.area == WHOLE:
            self.whole = target
            if self.zoom is None:
                self.detail = {}
        else:
            self.detail, self.detail_area = target, result.request.area
        self.message = ""
        self.update()

    def show_preview(self, image: QImage, size: tuple[int, int]) -> None:
        """The camera's own picture, until the RAW is ready."""
        self.whole, self.detail, self.full, self.message = {"after": image, "before": image}, {}, size, ""
        self.update()

    def set_full(self, size: tuple[int, int]) -> None:
        if size != self.full:
            self.full, self.detail = size, {}
            self.update()

    def set_zoom(self, zoom: float | None, at: QPointF | None = None) -> None:
        if zoom is not None:
            zoom = min(MAX_ZOOM, zoom)
            if zoom <= self.fit_scale() * 1.02:
                zoom = None
        at = at or QPointF(self.width() / 2, self.height() / 2)
        under = self._to_photo(at)
        self.zoom = zoom
        if zoom is None:
            self.centre, self.detail = QPointF(0.5, 0.5), {}
        else:                                    # keep what is under the pointer under the pointer
            k = zoom / self._dpr()
            self.centre = QPointF(under.x() + (self.width() / 2 - at.x()) / (self.full[0] * k),
                                  under.y() + (self.height() / 2 - at.y()) / (self.full[1] * k))
            self._keep_inside()
        self.update()
        self._settle.start()

    def toggle_zoom(self, at: QPointF | None = None) -> None:
        self.set_zoom(1.0 if self.zoom is None else None, at)

    def _keep_inside(self) -> None:
        k = self.scale() / self._dpr()
        half_w = min(0.5, self.width() / 2 / max(1.0, self.full[0] * k))
        half_h = min(0.5, self.height() / 2 / max(1.0, self.full[1] * k))
        self.centre = QPointF(min(1 - half_w, max(half_w, self.centre.x())), min(1 - half_h, max(half_h, self.centre.y())))

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _event) -> None:
        q = QPainter(self)
        q.fillRect(self.rect(), QColor(Colours.window))
        q.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.whole.get("after") and not self.whole.get("before"):
            q.setPen(QColor(MUTED))
            if self.message != WELCOME:
                q.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        r = self.picture_rect()
        if self.compare == "split" and self.crop is None:
            line = self._split_x()
            for side, area in (("before", QRectF(0, 0, line, self.height())),
                               ("after", QRectF(line, 0, self.width() - line, self.height()))):
                q.save()
                q.setClipRect(area)
                self._draw(q, r, side)
                q.restore()
            q.setPen(QPen(QColor("white"), 1.5))
            q.drawLine(QPointF(line, max(0.0, r.top())), QPointF(line, min(float(self.height()), r.bottom())))
            self._label(q, "Before", QPointF(line - 10, max(0.0, r.top()) + 12), right=True)
            self._label(q, "After", QPointF(line + 10, max(0.0, r.top()) + 12))
        else:
            side = "before" if self.compare == "before" else "after"
            self._draw(q, r, side)
            if side == "before":
                self._label(q, "Before", QPointF(max(0.0, r.left()) + 12, max(0.0, r.top()) + 12))
        if self.show_focus and self.focus:
            self._draw_focus(q)
        if self.crop is not None:
            self._draw_crop(q, r)
        elif tool := self._tool():
            tool.paint(q)

    def _draw(self, q: QPainter, r: QRectF, side: str) -> None:
        image = self.whole.get(side) or self.whole.get("after") or self.whole.get("before")
        if image:
            self._picture(q, r, image)
        sharp = self.detail.get(side)
        if sharp and self.zoom:
            x0, y0, x1, y1 = self.detail_area
            area = QRectF(r.x() + x0 * r.width(), r.y() + y0 * r.height(), (x1 - x0) * r.width(), (y1 - y0) * r.height())
            self._picture(q, area, sharp)

    def _picture(self, q: QPainter, area: QRectF, image: QImage) -> None:
        q.drawImage(area, image)
        if self.show_clipping:
            shown = {i.cacheKey(): i for i in (*self.whole.values(), *self.detail.values()) if i}
            self._clipped = {k: v for k, v in self._clipped.items() if k in shown}
            key = image.cacheKey()
            if key not in self._clipped:
                self._clipped[key] = clipped(image)
            q.drawImage(area, self._clipped[key])

    def _draw_focus(self, q: QPainter) -> None:
        self.place_tool()
        q.setBrush(Qt.BrushStyle.NoBrush)
        for x, y, w, h in self.focus:
            box = self.tool.view.map(QPolygonF(QRectF(x - w / 2, y - h / 2, w, h)))
            for colour, width in (("#000000", 3.5), ("#ff3b30", 1.8)):              # visible on any picture
                q.setPen(QPen(QColor(colour), width))
                q.drawPolygon(box)

    def _split_x(self) -> float:
        r = self.picture_rect()
        left, right = max(0.0, r.left()), min(float(self.width()), r.right())
        return left + self.split * (right - left)

    def _label(self, q: QPainter, text: str, at: QPointF, right: bool = False) -> None:
        width = q.fontMetrics().horizontalAdvance(text) + 14
        box = QRectF(at.x() - (width if right else 0), at.y(), width, 22)
        q.setPen(Qt.PenStyle.NoPen)
        q.setBrush(QColor(0, 0, 0, 150))
        q.drawRoundedRect(box, 5, 5)
        q.setPen(QColor("white"))
        q.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    # ------------------------------------------------------------------ crop tool
    def _crop_rect(self, r: QRectF) -> QRectF:
        x0, y0, x1, y1 = self.crop
        return QRectF(r.x() + x0 * r.width(), r.y() + y0 * r.height(), (x1 - x0) * r.width(), (y1 - y0) * r.height())

    def _draw_crop(self, q: QPainter, r: QRectF) -> None:
        c = self._crop_rect(r)
        outside = QPainterPath()
        outside.addRect(r)
        inside = QPainterPath()
        inside.addRect(c)
        q.fillPath(outside.subtracted(inside), QColor(0, 0, 0, 150))
        q.setPen(QPen(QColor(255, 255, 255, 90), 1))
        for i in (1, 2):
            q.drawLine(QPointF(c.left() + c.width() * i / 3, c.top()), QPointF(c.left() + c.width() * i / 3, c.bottom()))
            q.drawLine(QPointF(c.left(), c.top() + c.height() * i / 3), QPointF(c.right(), c.top() + c.height() * i / 3))
        q.setBrush(Qt.BrushStyle.NoBrush)
        q.setPen(QPen(QColor("white"), 1.5))
        q.drawRect(c)
        q.setPen(Qt.PenStyle.NoPen)
        q.setBrush(QColor("white"))
        for x in (c.left(), c.center().x(), c.right()):
            for y in (c.top(), c.center().y(), c.bottom()):
                if QPointF(x, y) != c.center():
                    q.drawRect(QRectF(x - 4, y - 4, 8, 8))

    def _crop_handle(self, pos: QPointF) -> tuple[int, int] | None:
        """(-1, 0, 1) per axis: which edge or corner is under the pointer; (0, 0) = inside."""
        c = self._crop_rect(self.picture_rect())
        if not c.adjusted(-12, -12, 12, 12).contains(pos):
            return None
        near = min(12.0, c.width() / 4, c.height() / 4)
        x = -1 if abs(pos.x() - c.left()) <= near else 1 if abs(pos.x() - c.right()) <= near else 0
        y = -1 if abs(pos.y() - c.top()) <= near else 1 if abs(pos.y() - c.bottom()) <= near else 0
        return x, y

    def _drag_crop(self, pos: QPointF) -> None:
        (hx, hy), start, (x0, y0, x1, y1) = self._grab
        now = self._to_photo(pos)
        dx, dy = now.x() - start.x(), now.y() - start.y()
        if not hx and not hy:
            dx, dy = min(1 - x1, max(-x0, dx)), min(1 - y1, max(-y0, dy))
            self.crop = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
        else:
            least = 0.05
            if hx < 0: x0 = min(x1 - least, max(0.0, x0 + dx))
            if hx > 0: x1 = max(x0 + least, min(1.0, x1 + dx))
            if hy < 0: y0 = min(y1 - least, max(0.0, y0 + dy))
            if hy > 0: y1 = max(y0 + least, min(1.0, y1 + dy))
            self.crop = [x0, y0, x1, y1]
            if self.ratio:
                self.crop = keep_ratio(self.crop, self.ratio * self.full[1] / self.full[0], hx, hy)
        self.update()
        self.crop_changed.emit(self.crop, False)

    # ------------------------------------------------------------------ mouse and window
    def mousePressEvent(self, e) -> None:
        left, pos = e.button() == Qt.MouseButton.LeftButton, e.position()
        if (left or e.button() == Qt.MouseButton.RightButton) and (tool := self._tool()) and tool.press(pos, not left):
            self._grab = ("tool",)
            return
        if not self.full[0] or not (left or e.button() == Qt.MouseButton.MiddleButton):
            return
        if self.crop is not None:
            handle = self._crop_handle(pos)
            self._grab = (handle, self._to_photo(pos), tuple(self.crop)) if handle else None
        elif self.compare == "split" and abs(pos.x() - self._split_x()) < 10:
            self._grab = ("split",)
        elif self.zoom:
            self._grab = ("pan", pos, QPointF(self.centre))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        if (tool := self._tool()) and (self._grab is None or self._grab[0] == "tool"):
            tool.move(pos)
        if self._grab is None:
            self._show_cursor(pos)
        elif self._grab[0] == "tool":
            pass
        elif self.crop is not None:
            self._drag_crop(pos)
        elif self._grab[0] == "split":
            r = self.picture_rect()
            left, right = max(0.0, r.left()), min(float(self.width()), r.right())
            self.split = min(1.0, max(0.0, (pos.x() - left) / max(1.0, right - left)))
            self.update()
        else:
            _, start, centre = self._grab
            r = self.picture_rect()
            self.centre = QPointF(centre.x() - (pos.x() - start.x()) / r.width(), centre.y() - (pos.y() - start.y()) / r.height())
            self._keep_inside()
            self.update()
            self._settle.start()

    def _show_cursor(self, pos: QPointF) -> None:
        shape = Qt.CursorShape.ArrowCursor
        if self._tool():
            shape = Qt.CursorShape.CrossCursor
        elif self.crop is not None:
            shape = {(-1, -1): Qt.CursorShape.SizeFDiagCursor, (1, 1): Qt.CursorShape.SizeFDiagCursor,
                     (1, -1): Qt.CursorShape.SizeBDiagCursor, (-1, 1): Qt.CursorShape.SizeBDiagCursor,
                     (0, 0): Qt.CursorShape.SizeAllCursor, (-1, 0): Qt.CursorShape.SizeHorCursor,
                     (1, 0): Qt.CursorShape.SizeHorCursor, (0, -1): Qt.CursorShape.SizeVerCursor,
                     (0, 1): Qt.CursorShape.SizeVerCursor}.get(self._crop_handle(pos), shape)
        elif self.compare == "split" and abs(pos.x() - self._split_x()) < 10:
            shape = Qt.CursorShape.SplitHCursor
        elif self.zoom:
            shape = Qt.CursorShape.OpenHandCursor
        self.setCursor(shape)

    def mouseReleaseEvent(self, e) -> None:
        if self._grab == ("tool",):
            self.tool.release(e.position())
        elif self._grab is not None and self.crop is not None:
            self.crop_changed.emit(self.crop, True)
        self._grab = None
        self._show_cursor(e.position())

    def mouseDoubleClickEvent(self, e) -> None:
        if self.full[0] and self.crop is None and not self._tool() and e.button() == Qt.MouseButton.LeftButton:
            self.toggle_zoom(e.position())

    def wheelEvent(self, e) -> None:
        if self.full[0] and self.crop is None and e.angleDelta().y():
            self.set_zoom(self.scale() * 1.25 ** (e.angleDelta().y() / 120), e.position())

    def resizeEvent(self, _event) -> None:
        if self.zoom:
            self._keep_inside()
        self._settle.start()

    def dragEnterEvent(self, e) -> None:
        if any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        self.dropped.emit(next(u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()))


def keep_ratio(crop: list[float], ratio: float, hx: int = 0, hy: int = 0) -> list[float]:
    """Shrink a crop to width / height = ratio (in fractions of the photo), from the side that is not being dragged."""
    x0, y0, x1, y1 = crop
    w, h = x1 - x0, y1 - y0
    if w / h > ratio:
        w = h * ratio
    else:
        h = w / ratio
    if hx < 0: x0 = x1 - w
    elif hx > 0: x1 = x0 + w
    else: x0, x1 = (x0 + x1 - w) / 2, (x0 + x1 + w) / 2
    if hy < 0: y0 = y1 - h
    elif hy > 0: y1 = y0 + h
    else: y0, y1 = (y0 + y1 - h) / 2, (y0 + y1 + h) / 2
    return [x0, y0, x1, y1]
