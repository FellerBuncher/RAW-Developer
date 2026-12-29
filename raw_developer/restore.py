"""The two heavy AI models: NAFNet takes noise out of the whole photo, Real-ESRGAN makes a finished picture twice as large.

They work on tiles, on the graphics card when there is one that can (DirectML), otherwise on the processor.
NAFNet is only downloaded when you first use it.
"""
from __future__ import annotations

import logging
import threading
import zipfile
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from . import vision
from .loader import Photo

log = logging.getLogger(__name__)
Progress = Callable[[int, int], None]
DENOISER = "nafnet-sidd-width32.zip"
DENOISER_URL = ("https://huggingface.co/strangelab/NAFNet-Compact-Darktable/resolve/"
                "834ae4bcbc709e655494758aa69af0f7f354a87b/denoise-nafnet-compact.dtmodel")
DENOISER_SHA256 = "8e6b3e05cb4e99b48aae465b8d0039dd7a769c57483df23a209ee7c50e3af206"
GRAPHICS = ("DmlExecutionProvider", {"performance_preference": "high_performance", "device_filter": "gpu"})
_lock = threading.Lock()


def denoiser_path() -> Path:
    from .store import data_dir
    return data_dir() / "models" / DENOISER


def ready() -> bool:
    return denoiser_path().exists()


def download(progress: Progress | None = None) -> Path:
    return vision.download(denoiser_path(), progress, DENOISER_URL, DENOISER_SHA256)


@cache
def _network(name: str):
    import onnxruntime as ort
    if name == DENOISER:
        with zipfile.ZipFile(denoiser_path()) as z:
            model = z.read(next(n for n in z.namelist() if n.endswith("model.onnx")))
    else:
        model = str(vision.MODELS / name)
    if GRAPHICS[0] in ort.get_available_providers():
        try:
            return ort.InferenceSession(model, providers=[GRAPHICS, "CPUExecutionProvider"])
        except Exception:                                    # no usable graphics card
            log.info("no graphics card for %s", name, exc_info=True)
    return ort.InferenceSession(model, providers=["CPUExecutionProvider"])


def _tiles(h: int, w: int, size: int, margin: int) -> Iterator[tuple[int, int]]:
    """Top left corners of overlapping squares that cover a picture."""
    starts = [sorted({min(v, max(0, n - size)) for v in range(0, max(1, n - 2 * margin), size - 2 * margin)}) for n in (h, w)]
    return ((y, x) for y in starts[0] for x in starts[1])


def _run(name: str, img: np.ndarray, size: int, margin: int, grow: int = 1, progress: Progress | None = None) -> np.ndarray:
    """A 0..1 picture through a network, tile by tile. The margin of a tile only counts where there is nothing beside it."""
    with _lock:
        net = _network(name)
        h, w = img.shape[:2]
        if min(h, w) < size:
            img = cv2.copyMakeBorder(img, 0, max(0, size - h), 0, max(0, size - w), cv2.BORDER_REFLECT_101 if min(h, w) > size // 2
                                     else cv2.BORDER_REPLICATE)
        full_h, full_w = img.shape[:2]
        out = np.empty((full_h * grow, full_w * grow, 3), np.float32)
        tiles = list(_tiles(full_h, full_w, size, margin))
        for n, (y, x) in enumerate(tiles, 1):
            part = np.ascontiguousarray(img[y:y + size, x:x + size].transpose(2, 0, 1)[None], np.float32)
            new = net.run(None, {"input": part})[0][0].transpose(1, 2, 0)
            if new.shape[0] != size * grow:                  # the network makes it larger than we need
                new = cv2.resize(new, (size * grow, size * grow), interpolation=cv2.INTER_AREA)
            top, left = (margin if y else 0), (margin if x else 0)
            out[(y + top) * grow:(y + size) * grow, (x + left) * grow:(x + size) * grow] = new[top * grow:, left * grow:]
            if progress:
                progress(n, len(tiles))
    return out[:h * grow, :w * grow]


def prepare(photo: Photo, progress: Progress | None = None) -> None:
    """Work out the photo without noise (`Photo.quiet`); how much of it is used is up to the slider."""
    if photo.quiet is not None:
        return
    if not ready():
        download(progress)
    bright = 2.0 ** photo.base_ev                           # the network knows pictures, not RAW light
    light = np.maximum(photo.pixels * bright, 0)
    # A curve without an end, so highlights beyond white survive it: like a picture up to white, slowly on from there.
    out = _run(DENOISER, _curve(light), 768, 32, progress=progress)
    photo.quiet = np.maximum(_uncurve(np.clip(out, 0, 0.9999)) / bright, 0).astype(np.float32)


def _curve(light: np.ndarray) -> np.ndarray:
    return (light / (light + 0.5)) ** (1 / 2)


def _uncurve(v: np.ndarray) -> np.ndarray:
    v = v * v
    return 0.5 * v / (1 - v)


def enlarge(rgb: np.ndarray, progress: Progress | None = None) -> np.ndarray:
    """A finished picture (8 or 16-bit) twice as large."""
    top = np.iinfo(rgb.dtype).max
    out = _run("realesr-general-x4v3.onnx", rgb.astype(np.float32) / top, 512, 16, 2, progress)
    return (np.clip(out, 0, 1) * top + 0.5).astype(rgb.dtype)
