"""The photo being edited: its settings, undo history and what the AI said about it."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..learning import Example
from ..loader import Photo
from ..params import NO_AI, PARAMS, SHAPE, Settings, complete
from ..suggest import Advice, Advisor


@dataclass(eq=False)
class Session:
    path: Path
    settings: Settings
    touched: set[str] = field(default_factory=set)       # sliders set by you or by the AI
    photo: Photo | None = None
    full: Photo | None = None                            # full resolution, loaded when you zoom in
    advisor: Advisor | None = None
    advice: Advice = field(default_factory=Advice)
    by_hand: bool = False                                # changed by you since it was last learned from
    changed: bool = False                                # differs from what is saved
    _undo: list[tuple[Settings, set[str]]] = field(default_factory=list)
    _redo: list[tuple[Settings, set[str]]] = field(default_factory=list)
    _moving: bool = False

    def change(self, values: Settings, finished: bool = True, by_hand: bool = True) -> None:
        """Apply new values. A whole drag of a slider becomes one undo step."""
        if not self._moving:
            if all(self.settings.get(k) == v for k, v in values.items()):
                return
            self._undo.append((dict(self.settings), set(self.touched)))
            self._redo.clear()
        self._moving = not finished
        self.settings = {**self.settings, **values}
        self.touched |= values.keys() & PARAMS.keys()
        self.by_hand |= by_hand and bool(values.keys() & (PARAMS.keys() | {"look"}))
        self.changed = True

    def _swap(self, source: list, target: list) -> bool:
        if not source:
            return False
        target.append((dict(self.settings), set(self.touched)))
        self.settings, self.touched = source.pop()
        self.changed, self._moving = True, False
        return True

    def undo(self) -> bool:
        return self._swap(self._undo, self._redo)

    def redo(self) -> bool:
        return self._swap(self._redo, self._undo)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def picture_size(self, cropped: bool = True) -> tuple[int, int]:
        """Size of the finished photo at full resolution."""
        w, h = self.photo.full_size
        if self.settings["rotate"] % 180:
            w, h = h, w
        if cropped and self.settings["crop"]:
            x0, y0, x1, y1 = self.settings["crop"]
            w, h = round((x1 - x0) * w), round((y1 - y0) * h)
        return max(1, w), max(1, h)

    def turned(self, clockwise: bool) -> Settings:
        """A quarter turn as you see it, taking the crop along."""
        s = self.settings
        step = 90 if clockwise != s["flip"] else -90
        crop = s["crop"]
        if crop:
            x0, y0, x1, y1 = crop
            crop = [1 - y1, x0, 1 - y0, x1] if clockwise else [y0, 1 - x1, y1, 1 - x0]
        tilt = (s["horizontal"], -s["vertical"]) if clockwise else (-s["horizontal"], s["vertical"])
        return {"rotate": (s["rotate"] + step) % 360, "crop": crop, "vertical": tilt[0] or 0, "horizontal": tilt[1] or 0}

    def mirrored(self) -> Settings:
        s, crop = self.settings, self.settings["crop"]
        return {"flip": not s["flip"], "angle": -s["angle"] or 0, "horizontal": -s["horizontal"] or 0,
                "crop": crop and [1 - crop[2], crop[1], 1 - crop[0], crop[3]]}


def make_example(photo: Photo, advisor: Advisor | None, settings: Settings, touched: set[str], strength: float) -> Example:
    """What there is to learn from a finished photo: what the AI would have done, and what you kept."""
    advisor = advisor or Advisor(photo, complete({k: settings[k] for k in SHAPE}))
    neutral = advisor.advise(strength=strength).neutral
    final = {k: settings[k] for k in touched if k in PARAMS and k not in NO_AI} | {k: settings[k] for k in ("look", "look_amount")}
    return Example(advisor.scene, advisor.seen.embedding, neutral, final)
