"""Background work: one-off jobs, and the renderer that always works on the newest request."""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtGui import QImage

from .. import lens, paper, pipeline
from ..loader import Photo
from ..params import SHAPE, Settings, defaults

log = logging.getLogger(__name__)
Rect = tuple[float, float, float, float]              # x0, y0, x1, y1 as fractions of the picture


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(int, int)


class _Job(QRunnable):
    def __init__(self, work: Callable[..., Any], signals: _Signals, with_progress: bool):
        super().__init__()
        self.work, self.signals, self.with_progress = work, signals, with_progress

    def run(self) -> None:
        try:
            result = self.work(self.signals.progress.emit) if self.with_progress else self.work()
        except Exception as exc:
            log.warning("background job failed", exc_info=True)
            outcome, value = self.signals.failed, str(exc)
        else:
            outcome, value = self.signals.done, result
        try:
            outcome.emit(value)
        except RuntimeError:                          # the window closed in the meantime
            pass


class Jobs(QObject):
    """Runs functions in the background and delivers their results in the GUI thread."""

    def __init__(self, parent: QObject, threads: int = 2):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(threads)
        self._alive: set[_Signals] = set()

    def run(self, work: Callable[..., Any], done: Callable[[Any], None] | None = None,
            failed: Callable[[str], None] | None = None, progress: Callable[[int, int], None] | None = None,
            priority: int = 0) -> None:
        signals = _Signals(self)
        self._alive.add(signals)

        def finish(callback, value) -> None:
            self._alive.discard(signals)
            signals.deleteLater()
            if callback:
                callback(value)

        signals.done.connect(lambda v: finish(done, v))
        signals.failed.connect(lambda e: finish(failed, e))
        if progress:
            signals.progress.connect(progress)
        self.pool.start(_Job(work, signals, progress is not None), priority)

    def stop(self) -> None:
        self.pool.clear()
        self.pool.waitForDone(8000)


def to_qimage(rgb: np.ndarray) -> QImage:
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def clipped(image: QImage) -> QImage:
    """A transparent layer with red where the picture is burnt out and blue where the shadows are solid black."""
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h = image.width(), image.height()
    rgb = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())[:, :3 * w].reshape(h, w, 3)
    layer = np.zeros((h, w, 4), np.uint8)                                          # blue, green, red, alpha
    layer[(rgb <= 1).all(axis=2)] = (255, 90, 30, 255)
    layer[(rgb >= 254).any(axis=2)] = (40, 30, 255, 255)
    return QImage(layer.data, w, h, 4 * w, QImage.Format.Format_ARGB32).copy()


@dataclass
class RenderRequest:
    photo: Photo
    settings: Settings
    size: tuple[int, int]              # pixels available on screen for `area`
    area: Rect = (0, 0, 1, 1)
    cropped: bool = True               # False while the crop tool shows the whole photo
    before: bool = False               # also (or only, see `after`) the undeveloped picture
    after: bool = True
    draft: bool = False                # a slider is moving: half the resolution
    paper: str = ""                    # show it as printed on this


@dataclass
class Rendered:
    request: RenderRequest
    after: QImage | None
    before: QImage | None
    histogram: np.ndarray | None


def before_settings(s: Settings) -> Settings:
    return defaults() | {k: s[k] for k in SHAPE - {"noise_ai"}}


class Renderer(QObject):
    """One thread; requests that are overtaken by a newer one are skipped."""

    rendered = Signal(object)

    def __init__(self, parent: QObject):
        super().__init__(parent)
        self._next: RenderRequest | None = None
        self._wake = threading.Condition()
        self._stop = False
        self._cache: dict[tuple, np.ndarray] = {}                  # the photo after cropping and straightening
        self._thread = threading.Thread(target=self._loop, name="renderer", daemon=True)
        self._thread.start()

    def request(self, request: RenderRequest) -> None:
        with self._wake:
            self._next = request
            self._wake.notify()

    def stop(self) -> None:
        with self._wake:
            self._stop, self._next = True, None
            self._wake.notify()
        self._thread.join(8)

    def _loop(self) -> None:
        while True:
            with self._wake:
                while self._next is None and not self._stop:
                    self._wake.wait()
                if self._stop:
                    return
                request, self._next = self._next, None
            try:
                result = self.render(request)
            except Exception:
                log.exception("rendering failed")
                continue
            if not self._stop:
                self.rendered.emit(result)

    def _shaped(self, r: RenderRequest) -> np.ndarray:
        s, optics = r.settings, r.photo.optics
        key = (id(r.photo), r.photo.quiet is None, r.cropped, optics and s["lens"] and lens.profile(optics),
               *(repr(s[k]) for k in sorted(SHAPE)))
        if key not in self._cache:
            noisy = [k for k in self._cache if r.before and k[0] == key[0]]              # with and without AI noise reduction
            self._cache = {k: self._cache[k] for k in noisy[-1:]}
            self._cache[key] = pipeline.geometry(r.photo, s, r.cropped)
        return self._cache[key]

    def render(self, r: RenderRequest) -> Rendered:
        after = self._developed(r, r.settings) if r.after else None
        before = self._developed(r, before_settings(r.settings)) if r.before else None
        shown = after if after is not None else before
        histogram = np.stack([cv2.calcHist([shown], [c], None, [256], [0, 256])[:, 0] for c in range(3)])
        if after is not None and r.paper:
            after = paper.preview(after, r.paper)
        return Rendered(r, None if after is None else to_qimage(after), None if before is None else to_qimage(before), histogram)

    def _developed(self, r: RenderRequest, s: Settings) -> np.ndarray:
        whole = self._shaped(replace(r, settings=s))
        h, w = whole.shape[:2]
        x0, y0, x1, y1 = pipeline.crop_box((w, h), r.area)
        part = whole[y0:y1, x0:x1]
        k = min(1.0, r.size[0] / part.shape[1], r.size[1] / part.shape[0]) * (0.5 if r.draft else 1)
        if k < 0.98:
            size = (max(1, round(part.shape[1] * k)), max(1, round(part.shape[0] * k)))
            part = cv2.resize(part, size, interpolation=cv2.INTER_AREA)
        else:
            k, part = 1.0, np.ascontiguousarray(part)
        frame = pipeline.Frame((round(w * k), round(h * k)), (round(x0 * k), round(y0 * k)), r.photo.scale * k,
                               r.photo.full_size, r.cropped)
        return pipeline.render(part, s, r.photo.kelvin, r.photo.base_ev, frame)
