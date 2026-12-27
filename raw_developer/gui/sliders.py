"""The adjustment sliders and the collapsible panels they live in."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout, QWidget

from .. import colour
from ..params import Param
from ..pipeline import HUES
from .theme import AI, Colours

SPARK = "✦"


def _gradient_for(p: Param) -> list[QColor] | None:
    """Sliders about colour show where they lead."""
    def hsv(h: float, s: float = 0.65, v: float = 0.85) -> QColor:
        return QColor.fromHsvF((h % 360) / 360, s, v)

    if p.key == "temp":
        return [QColor("#4a86e8"), QColor("#8d8d8d"), QColor("#f0b13c")]
    if p.key == "tint":
        return [QColor("#4fae5a"), QColor("#8d8d8d"), QColor("#c05cc0")]
    if p.key.endswith("_hue") and p.key.startswith("grade_"):
        return [hsv(h) for h in range(0, 361, 60)]
    part, _, name = p.key.partition("_")
    if name in HUES:
        h = HUES[name]
        return {"hue": [hsv(h - 30), hsv(h), hsv(h + 30)], "sat": [hsv(h, 0.05, 0.55), hsv(h, 0.85)],
                "lum": [hsv(h, 0.65, 0.25), hsv(h, 0.45, 1.0)]}.get(part)
    return None


class Track(QWidget):
    """The slider itself, with a mark where the AI would put it."""

    moved = Signal(float)
    released = Signal()
    reset = Signal()

    def __init__(self, p: Param):
        super().__init__()
        self.p, self.value, self.suggestion = p, p.default, None
        self.colours = _gradient_for(p)
        self.setFixedHeight(16)
        self.setMinimumWidth(80)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus | Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(p.label)

    def _x(self, value: float) -> float:
        return 7 + (value - self.p.lo) / self.p.span * (self.width() - 14)

    def _value_at(self, x: float) -> float:
        raw = self.p.lo + (x - 7) / max(1, self.width() - 14) * self.p.span
        return self.p.clamp(round(raw / self.p.step) * self.p.step)

    def paintEvent(self, _event) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.RenderHint.Antialiasing)
        q.setPen(Qt.PenStyle.NoPen)
        mid, x, on = self.height() / 2, self._x(self.value), self.isEnabled()
        line = QRectF(7, mid - 1.5, self.width() - 14, 3)
        if self.colours:
            gradient = QLinearGradient(line.topLeft(), line.topRight())
            for i, c in enumerate(self.colours):
                gradient.setColorAt(i / (len(self.colours) - 1), c)
            q.setBrush(gradient)
        else:
            q.setBrush(QColor(Colours.border))
        q.setOpacity(1.0 if on else 0.4)
        q.drawRoundedRect(line, 1.5, 1.5)
        origin = self._x(self.p.default)
        if not self.colours and self.value != self.p.default:
            q.setBrush(QColor(Colours.accent))
            q.drawRect(QRectF(min(origin, x), mid - 1.5, abs(x - origin), 3))
        if self.suggestion is not None and on:
            at = self._x(self.suggestion)
            q.setBrush(QColor(AI))
            q.drawPolygon(QPolygonF([QPointF(at - 4, 0), QPointF(at + 4, 0), QPointF(at, 5)]))
        q.setBrush(QColor(Colours.accent if self.hasFocus() else "#d5d8de"))
        q.drawEllipse(QPointF(x, mid), 5.5, 5.5)
        q.end()

    def _move(self, value: float) -> None:
        if value != self.value:
            self.value = value
            self.update()
            self.moved.emit(value)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self._move(self._value_at(e.position().x()))

    def mouseMoveEvent(self, e) -> None:
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._move(self._value_at(e.position().x()))

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self.released.emit()

    def mouseDoubleClickEvent(self, _e) -> None:
        self.reset.emit()

    def keyPressEvent(self, e) -> None:
        way = {Qt.Key.Key_Left: -1, Qt.Key.Key_Down: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_Up: 1}.get(e.key())
        if way is None:
            return super().keyPressEvent(e)
        step = self.p.step * (10 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1)
        self._move(self.p.clamp(self.value + way * step))
        self.released.emit()

    def wheelEvent(self, e) -> None:
        e.ignore()                                    # the wheel scrolls the panel, never changes a photo


class SliderRow(QWidget):
    """Name, value and slider, with a button that asks the AI for just this one."""

    changed = Signal(str, float, bool)                # key, value, finished moving
    ask_ai = Signal(str)

    def __init__(self, p: Param):
        super().__init__()
        self.p, self.kelvin = p, None
        self.name = QLabel(p.label)
        self.name.setToolTip(p.tip)
        self.edit = QLineEdit(objectName="Value")
        self.edit.setFixedWidth(62)
        self.edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.edit.setAccessibleName(f"{p.label} value")
        self.track = Track(p)
        self.spark = QToolButton(text=SPARK, objectName="Spark")
        self.spark.setFixedSize(QSize(20, 20))
        self.spark.setAccessibleName(f"Suggest {p.label}")
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        top.addWidget(self.name, 1)
        top.addWidget(self.edit)
        top.addWidget(self.spark)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 1, 0, 3)
        box.setSpacing(0)
        box.addLayout(top)
        box.addWidget(self.track)
        self.track.moved.connect(lambda v: self._emit(v, False))
        self.track.released.connect(lambda: self._emit(self.track.value, True))
        self.track.reset.connect(self.reset)
        self.edit.editingFinished.connect(self._typed)
        self.spark.clicked.connect(lambda: self.ask_ai.emit(p.key))
        self.set_suggestion(None, "")
        self._show(p.default)

    def _emit(self, value: float, finished: bool) -> None:
        self._show(value)
        self.changed.emit(self.p.key, value, finished)

    def reset(self) -> None:
        self.set_value(self.p.default)
        self._emit(self.p.default, True)

    def _show(self, value: float) -> None:
        if self.p.key == "temp" and self.kelvin:
            text = f"{round(colour.temp_to_kelvin(value, self.kelvin), -1):.0f} K"
        elif self.p.lo < 0 and value:
            text = f"{value:+.{self.p.decimals}f}"
        else:
            text = f"{value:.{self.p.decimals}f}"
        if not self.edit.hasFocus() or not self.edit.isModified():
            self.edit.setText(text)

    def _typed(self) -> None:
        if not self.edit.isModified():
            return
        self.edit.setModified(False)
        try:
            value = float(self.edit.text().replace(",", ".").rstrip("Kk ").strip())
        except ValueError:
            return self._show(self.track.value)
        if self.p.key == "temp" and self.kelvin and value > 1000:
            value = colour.kelvin_to_temp(value, self.kelvin)
        value = self.p.clamp(value)
        self.set_value(value)
        self._emit(value, True)

    def set_value(self, value: float) -> None:
        self.track.value = value
        self.track.update()
        self._show(value)

    def set_kelvin(self, as_shot: float | None) -> None:
        self.kelvin = as_shot
        self._show(self.track.value)

    def set_suggestion(self, value: float | None, reason: str) -> None:
        self.track.suggestion = value
        self.track.update()
        if value is None:
            tip = f"Let the AI set {self.p.label.lower()}"
        else:
            tip = f"AI: {value:+.{self.p.decimals}f}\n{reason}"
        self.spark.setToolTip(tip)
        self.track.setToolTip(tip if value is not None else self.p.tip)


class Panel(QFrame):
    """A titled group of controls that folds open and closed."""

    toggled = Signal(str, bool)
    ask_ai = Signal(str)
    reset = Signal(str)

    def __init__(self, key: str, title: str, open_: bool, with_ai: bool):
        super().__init__(objectName="Panel")
        self.key, self.title = key, title
        self.head = QPushButton(objectName="PanelTitle")
        self.head.setCheckable(True)
        self.head.setChecked(open_)
        self.undo = QToolButton(text="↺", objectName="Spark")
        self.undo.setToolTip(f"Reset {title.lower()}")
        self.undo.setAccessibleName(f"Reset {title}")
        self.undo.setFixedSize(QSize(22, 22))
        self.undo.clicked.connect(lambda: self.reset.emit(key))
        top = QHBoxLayout()
        top.setContentsMargins(8, 0, 12, 0)
        top.setSpacing(2)
        top.addWidget(self.head, 1)
        top.addWidget(self.undo)
        if with_ai:
            spark = QToolButton(text=SPARK, objectName="Spark")
            spark.setToolTip(f"Let the AI set everything in {title}")
            spark.setAccessibleName(f"Suggest {title}")
            spark.setFixedSize(QSize(22, 22))
            spark.clicked.connect(lambda: self.ask_ai.emit(key))
            top.addWidget(spark)
        self.body = QWidget()
        self.content = QVBoxLayout(self.body)
        self.content.setContentsMargins(14, 0, 12, 10)
        self.content.setSpacing(2)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addLayout(top)
        box.addWidget(self.body)
        self.head.toggled.connect(self._toggle)
        self._toggle(open_, tell=False)

    def _toggle(self, open_: bool, tell: bool = True) -> None:
        self.head.setText(("▾  " if open_ else "▸  ") + self.title.replace("&", "&&"))
        self.body.setVisible(open_)
        if tell:
            self.toggled.emit(self.key, open_)

    def add(self, widget: QWidget) -> None:
        self.content.addWidget(widget)
