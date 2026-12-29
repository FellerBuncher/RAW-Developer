"""Masks and healing: the panel with their controls, which is also the tool you use on the photo itself."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QLabel, QMenu, QPushButton, QToolButton, QVBoxLayout, QWidget

from .. import local
from ..params import LOCAL, Param, Settings
from .sliders import SPARK, SliderRow

NAMES = {"linear": "Gradient", "radial": "Circle", "brush": "Brush", "light": "Brightness", "colour": "Colour",
         "subject": f"Subject {SPARK}", "sky": f"Sky {SPARK}", "vapour": f"Vapour {SPARK}"}
SIZE = Param("size", "Size", "", 0.2, 20, 3, 0.1, 1, tip="Of the brush or the healing spot, as a percentage of the photo")
FEATHER = Param("feather", "Soft edge", "", 0, 100, 60)
RANGE = {"light": [Param("from", "From", "", 0, 100, 70, tip="The darkest part that takes part"), Param("to", "To", "", 0, 100, 100),
                   Param("soft", "Soft edge", "", 1, 60, 15)],
         "colour": [Param("mask_hue", "Colour", "", 0, 360, 215), Param("width", "Range", "", 4, 90, 30)]}
GRAB = 11                                         # pixels around a handle


class LocalView(QWidget):
    changed = Signal(dict, bool)                  # new values, finished?
    started = Signal()                            # a tool is in use: the crop tool must go
    redraw = Signal()
    find_wanted = Signal(str)                     # "subject", "sky" or "vapour"
    removal_wanted = Signal(dict, bool)           # mask of the object, find the rest of it too?
    spot_wanted = Signal(float, float, float)     # x, y, radius

    def __init__(self):
        super().__init__()
        self.masks: list[Settings] = []
        self.spots: list[list[float]] = []
        self.removed: list[Settings] = []
        self.photo = (0, 0)
        self.view = QTransform()                  # fractions of the photo -> widget, set by the canvas
        self.area = QRectF()                      # where the picture is in the widget
        self.locate = lambda: None                # asks the canvas to set these two
        self.look = lambda: None                  # the photo as shot, for masks by brightness and colour
        self._held: tuple | None = None
        self._overlay: tuple | None = None
        self.pointer: QPointF | None = None

        add = QPushButton("Add mask")
        menu = QMenu(add)
        for kind, name in NAMES.items():
            menu.addAction(name, lambda k=kind: self.find_wanted.emit(k) if k in ("subject", "sky", "vapour") else self.add(k))
        add.setMenu(menu)
        self.heal = QPushButton("Heal")
        self.heal.setCheckable(True)
        self.heal.setToolTip("Click a spot to remove it (H). Drag its source elsewhere, right-click to undo it.")
        better = QPushButton(f"Better sky {SPARK}")
        better.setToolTip("The AI finds the sky and gives it a mask with better colours, which you can change")
        better.clicked.connect(lambda: self.find_wanted.emit("sky"))
        vapour = QPushButton(f"Vapour {SPARK}")
        vapour.setToolTip("Brings out the condensation over the wings: the AI finds the aircraft and works only around it")
        vapour.clicked.connect(lambda: self.find_wanted.emit("vapour"))
        self.remover = QPushButton(f"Remove {SPARK}")
        self.remover.setCheckable(True)
        self.remover.setToolTip("Paint over something and the AI removes it (E). Right-click the place to bring it back.")
        self.whole = QCheckBox("Find the whole object")
        self.whole.setChecked(True)
        self.whole.setToolTip("Painting a part of an object is enough. Turn it off to remove exactly what you paint.")
        inside = QPushButton(f"Remove what is inside {SPARK}")
        inside.setToolTip("Removes the object under this mask from the photo")
        inside.clicked.connect(lambda: self.mask and self.removal_wanted.emit(self.mask, False))
        for tool in (self.heal, self.remover):
            tool.toggled.connect(lambda on, tool=tool: self._use(tool, on))
        self.list = QComboBox()
        self.list.setAccessibleName("Masks")
        self.list.currentIndexChanged.connect(lambda _: self._selected())
        self.edit = QPushButton("Edit")
        self.edit.setCheckable(True)
        self.edit.setToolTip("Change the mask on the photo; red shows where it works")
        self.edit.toggled.connect(lambda on: self._use(self.edit, on))
        self.erase, self.invert = QCheckBox("Erase"), QCheckBox("Invert")
        self.invert.toggled.connect(lambda on: self._change(invert=on))
        remove = QToolButton(text="✕")
        remove.setToolTip("Remove this mask")
        remove.setAccessibleName("Remove this mask")
        remove.clicked.connect(lambda: self._set_masks([m for i, m in enumerate(self.masks) if i != self.index]))
        self.size, self.feather = SliderRow(SIZE), SliderRow(FEATHER)
        self.feather.changed.connect(lambda _k, v, done: self.kind == "radial" and self._change(done, feather=v))
        self.rows = {k: SliderRow(p) for k, p in LOCAL.items()}
        for row in self.rows.values():
            row.changed.connect(self._slid)
        self.ranges = {kind: [SliderRow(p) for p in params] for kind, params in RANGE.items()}
        ranges = [row for rows in self.ranges.values() for row in rows]
        for row in ranges:
            row.changed.connect(self._ranged)
        self.hint = QLabel("Click the photo to pick from it", objectName="Muted")
        self.inside = inside
        for row in (self.size, self.feather, *ranges, *self.rows.values()):
            row.spark.hide()

        grid = QGridLayout()
        grid.setSpacing(5)
        for w, *at in ((self.remover, 0, 0, 1, 2), (self.heal, 0, 2, 1, 2), (better, 1, 0, 1, 2), (vapour, 1, 2, 1, 2),
                       (self.whole, 2, 0, 1, 4), (add, 3, 0, 1, 4), (self.list, 4, 0, 1, 2), (self.edit, 4, 2), (remove, 4, 3),
                       (self.invert, 5, 0), (self.erase, 5, 1), (inside, 6, 0, 1, 4)):
            grid.addWidget(w, *at)
        self.of_mask = [self.list, self.edit, remove, self.invert, inside, *self.rows.values()]
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addLayout(grid)
        title = QLabel("Inside this mask", objectName="Group")
        for w in (self.size, self.feather, self.hint, *ranges, title, *self.rows.values()):
            box.addWidget(w)
        self.of_mask.append(title)
        self._show()

    # ------------------------------------------------------------------ state
    @property
    def index(self) -> int:
        return self.list.currentIndex()

    @property
    def mask(self) -> Settings | None:
        return self.masks[self.index] if 0 <= self.index < len(self.masks) else None

    @property
    def kind(self) -> str:
        return self.mask["kind"] if self.mask else ""

    @property
    def active(self) -> bool:
        return any(t.isChecked() for t in self._tools())

    def _tools(self) -> tuple[QPushButton, ...]:
        return self.heal, self.remover, self.edit

    def stop(self) -> None:
        for tool in self._tools():
            tool.setChecked(False)

    def show_settings(self, s: Settings) -> None:
        self.masks, self.spots, self.removed = (s[k] or [] for k in ("masks", "spots", "removed"))
        names = [f"{i}  {NAMES[m['kind']]}" for i, m in enumerate(self.masks, 1)]
        if names != [self.list.itemText(i) for i in range(self.list.count())]:
            keep = self.index
            self.list.blockSignals(True)
            self.list.clear()
            self.list.addItems(names)
            self.list.setCurrentIndex(min(max(0, keep), len(names) - 1))
            self.list.blockSignals(False)
        if not self.masks:
            self.edit.setChecked(False)
        self._show()

    def _show(self) -> None:
        mask, kind = self.mask, self.kind
        for w in self.of_mask:
            w.setVisible(mask is not None)
        self.whole.setVisible(self.remover.isChecked())
        self.size.setVisible(self.heal.isChecked() or self.remover.isChecked() or (kind == "brush" and self.edit.isChecked()))
        self.feather.setVisible(kind == "radial" or (kind == "brush" and self.edit.isChecked()))
        self.erase.setVisible(kind == "brush" and self.edit.isChecked())
        self.inside.setVisible(mask is not None and kind not in RANGE)
        self.hint.setVisible(kind in RANGE and self.edit.isChecked())
        for k, rows in self.ranges.items():
            values = [100 * mask["range"][0], 100 * mask["range"][1], 100 * mask["soft"]] if kind == k == "light" else \
                [mask["hue"], mask["width"]] if kind == k else [0] * len(rows)
            for row, value in zip(rows, values):
                row.setVisible(kind == k)
                if kind == k and row.track.value != round(value):
                    row.set_value(round(value))
        if mask:
            for k, row in self.rows.items():
                if row.track.value != mask["values"].get(k, 0):
                    row.set_value(mask["values"].get(k, 0))
            if kind == "radial":
                self.feather.set_value(mask["feather"])
            self.invert.blockSignals(True)
            self.invert.setChecked(bool(mask.get("invert")))
            self.invert.blockSignals(False)
        self.redraw.emit()

    def _selected(self) -> None:
        self._show()

    def _use(self, tool: QPushButton, on: bool) -> None:
        """One tool at a time."""
        if on:
            for other in self._tools():
                if other is not tool:
                    other.setChecked(False)
            self.started.emit()
        self._show()

    # ------------------------------------------------------------------ changing masks
    def _set_masks(self, masks: list[Settings], finished: bool = True) -> None:
        self.changed.emit({"masks": masks or None}, finished)

    def _change(self, finished: bool = True, **values) -> None:
        if self.mask:
            self._set_masks([m | values if i == self.index else m for i, m in enumerate(self.masks)], finished)

    def _slid(self, key: str, value: float, finished: bool) -> None:
        self.edit.setChecked(False)               # see the photo instead of the red mask
        self._change(finished, values={**self.mask["values"], key: value})

    def _ranged(self, key: str, value: float, finished: bool) -> None:
        m = self.mask
        if self.kind == "colour":
            return self._change(finished, **{"hue" if key == "mask_hue" else key: value})
        lo, hi = m["range"]
        self.edit.setChecked(True)                # the red shows what takes part
        change = {"from": {"range": [value / 100, max(hi, value / 100)]}, "to": {"range": [min(lo, value / 100), value / 100]},
                  "soft": {"soft": value / 100}}[key]
        self._change(finished, **change)

    def _pick(self, at: list[float]) -> None:
        """Take the brightness or colour of this place."""
        seen = self.look()
        if seen is None or not (0 <= at[0] < 1 and 0 <= at[1] < 1):
            return
        h, w = seen.shape[:2]
        x, y = int(at[0] * w), int(at[1] * h)
        hue, light = local.at(seen[max(0, y - 2):y + 3, max(0, x - 2):x + 3])
        self._change(**({"hue": round(hue)} if self.kind == "colour" else
                        {"range": [round(max(0, light - 0.12), 2), round(min(1, light + 0.12), 2)]}))

    def add(self, kind: str, shape: Settings | None = None) -> None:
        if not self.photo[0]:
            return
        if shape is None:
            seen = self._seen()
            w, h = self.photo
            shape = {"linear": {"a": seen(0.5, 0.25), "b": seen(0.5, 0.6)}, "brush": {"strokes": []},
                     "light": {"range": [0.7, 1.0], "soft": 0.15}, "colour": {"hue": 215, "width": 30},
                     "radial": {"at": seen(0.5, 0.5), "size": [0.2 * min(1, h / w), 0.2 * min(1, w / h)], "feather": 60}}[kind]
        self._set_masks([*self.masks, {"kind": kind, "invert": False, "values": {}} | shape])
        self.list.setCurrentIndex(len(self.masks) - 1)
        self.edit.setChecked(True)

    def _seen(self):
        """Fractions of what is on screen -> fractions of the photo."""
        self.locate()
        back, area = self.view.inverted()[0], self.area
        return lambda x, y: _xy(back.map(QPointF(area.x() + x * area.width(), area.y() + y * area.height())))

    # ------------------------------------------------------------------ on the photo
    def place(self, view: QTransform, area: QRectF) -> None:
        self.view, self.area = view, area

    def _reach(self) -> float:
        """Widget pixels per long edge of the photo."""
        w, h = self.photo
        a, b, c = (self.view.map(p) for p in (QPointF(0.5, 0.5), QPointF(0.51, 0.5), QPointF(0.5, 0.51)))
        area = abs((b - a).x() * (c - a).y() - (b - a).y() * (c - a).x()) * 1e4
        return (area / max(1, w * h)) ** 0.5 * max(w, h)

    def _handles(self) -> dict[str, QPointF]:
        """The points of the current mask that can be dragged."""
        m = self.mask
        if not m or not self.edit.isChecked():
            return {}
        if m["kind"] == "linear":
            a, b = QPointF(*m["a"]), QPointF(*m["b"])
            return {"a": a, "b": b, "all": (a + b) / 2}
        if m["kind"] == "radial":
            at, (rx, ry) = QPointF(*m["at"]), m["size"]
            return {"all": at, "wide": at + QPointF(rx, 0), "high": at + QPointF(0, ry)}
        return {}

    def press(self, pos: QPointF, right: bool) -> bool:
        """True: this click was for the tool."""
        near = lambda p, reach=GRAB: (self.view.map(p) - pos).manhattanLength() <= reach * 1.4
        at = _xy(self.view.inverted()[0].map(pos))
        if self.heal.isChecked():
            for i, (x, y, r, sx, sy) in enumerate(self.spots):
                reach = max(GRAB, r * self._reach())
                if right and near(QPointF(x, y), reach):
                    self.changed.emit({"spots": self.spots[:i] + self.spots[i + 1:] or None}, True)
                    return True
                if not right and near(QPointF(sx, sy), reach):
                    self._held = ("source", i)
                    return True
            if not right and 0 <= at[0] <= 1 and 0 <= at[1] <= 1:
                self.spot_wanted.emit(*at, self.size.track.value / 200)
            return True
        stroke = {"size": self.size.track.value / 200, "feather": self.feather.track.value, "erase": self.erase.isChecked(),
                  "points": [at]}
        if self.remover.isChecked():
            if right:
                keep = [r for r in self.removed if not (r["box"][0] <= at[0] <= r["box"][2] and r["box"][1] <= at[1] <= r["box"][3])]
                if len(keep) < len(self.removed):
                    self.changed.emit({"removed": keep or None}, True)
            else:
                self._held = ("hole", stroke | {"feather": 0, "erase": False})
                self.redraw.emit()
            return True
        if right:
            return False
        if self.kind in RANGE:
            self._pick(at)
            return True
        if self.kind == "brush":
            self._held = ("stroke", stroke)
            self._change(False, strokes=[*self.mask["strokes"], stroke])
            return True
        self._held = next((("handle", name, self.mask, at) for name, p in self._handles().items() if near(p)), None)
        return self._held is not None

    def move(self, pos: QPointF, finished: bool = False) -> None:
        self.pointer = pos
        if not self._held:
            return self.redraw.emit()
        at = _xy(self.view.inverted()[0].map(pos))
        what, thing, *rest = self._held
        if what == "source":
            spot = [*self.spots[thing][:3], *(min(1.0, max(0.0, v)) for v in at)]
            self.changed.emit({"spots": [spot if i == thing else s for i, s in enumerate(self.spots)]}, finished)
        elif what in ("stroke", "hole"):
            points = thing["points"] if at == thing["points"][-1] else [*thing["points"], at]
            self._held = (what, stroke := thing | {"points": points})
            if what == "stroke":
                self._change(finished, strokes=[*self.mask["strokes"][:-1], stroke])
            elif finished:
                self.removal_wanted.emit(self._hole(), self.whole.isChecked())
            self.redraw.emit()
        else:
            old, start = rest
            by = [at[0] - start[0], at[1] - start[1]]
            moved = lambda key: {key: [round(old[key][0] + by[0], 5), round(old[key][1] + by[1], 5)]}
            if thing in ("wide", "high"):
                i = ("wide", "high").index(thing)
                size = [max(0.005, v + by[i]) if i == j else v for j, v in enumerate(old["size"])]
                self._change(finished, size=size)
            elif thing == "all":
                self._change(finished, **(moved("at") if self.kind == "radial" else moved("a") | moved("b")))
            else:
                self._change(finished, **moved(thing))

    def release(self, pos: QPointF) -> None:
        if self._held:
            self.move(pos, finished=True)
            self._held = None

    def _hole(self) -> Settings | None:
        """What is being painted over to remove it."""
        return {"kind": "brush", "strokes": [self._held[1]]} if self._held and self._held[0] == "hole" else None

    def paint(self, q: QPainter) -> None:
        q.setPen(QPen(QColor("white"), 1.5))
        q.setBrush(Qt.BrushStyle.NoBrush)
        reach = self._reach()
        if self.heal.isChecked():
            for x, y, r, sx, sy in self.spots:
                here, there = self.view.map(QPointF(x, y)), self.view.map(QPointF(sx, sy))
                q.setPen(QPen(QColor("white"), 1.5))
                q.drawEllipse(here, r * reach, r * reach)
                q.drawLine(here, there)
                q.setPen(QPen(QColor("white"), 1.5, Qt.PenStyle.DashLine))
                q.drawEllipse(there, r * reach, r * reach)
        elif self.remover.isChecked():
            for r in self.removed:
                x0, y0, x1, y1 = r["box"]
                q.setPen(QPen(QColor(255, 255, 255, 120), 1, Qt.PenStyle.DashLine))
                q.drawPolygon(self.view.map(QPolygonF(QRectF(x0, y0, x1 - x0, y1 - y0))))
            if self._hole():
                self._paint_red(q, self._hole())
        elif self.mask:
            self._paint_red(q, self.mask)
            points = {k: self.view.map(p) for k, p in self._handles().items()}
            if self.kind == "linear":
                q.drawLine(points["a"], points["b"])
            for name, p in points.items():
                q.setBrush(QColor("white") if name != "b" else QColor(0, 0, 0, 120))
                q.drawEllipse(p, 5, 5)
        if self.pointer and (self.heal.isChecked() or self.remover.isChecked() or self.kind == "brush"):
            q.setBrush(Qt.BrushStyle.NoBrush)
            q.setPen(QPen(QColor("white"), 1))
            q.drawEllipse(self.pointer, self.size.track.value / 200 * reach, self.size.track.value / 200 * reach)

    def _paint_red(self, q: QPainter, mask: Settings) -> None:
        q.save()
        q.setClipRect(self.area)
        q.setTransform(self.view, True)
        q.drawImage(QRectF(0, 0, 1, 1), self._red(mask))
        q.restore()

    def _red(self, mask: Settings) -> QImage:
        if self._overlay is None or self._overlay[0] != mask:
            seen = self.look() if mask["kind"] in RANGE else None
            strength = (local.draw(mask, self.photo, seen) * 120).astype(np.uint8)
            pixels = np.zeros((*strength.shape, 4), np.uint8)                          # blue, green, red, alpha: premultiplied
            pixels[..., 2] = pixels[..., 3] = strength
            h, w = strength.shape
            self._overlay = mask, QImage(pixels.data, w, h, 4 * w, QImage.Format.Format_ARGB32_Premultiplied).copy()
        return self._overlay[1]


def _xy(p: QPointF) -> list[float]:
    return [round(p.x(), 5), round(p.y(), 5)]
