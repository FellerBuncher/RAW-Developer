"""Artistic work on the finished picture: painting and drawing styles, blur, glow and other finishing touches.

Every size is a share of the whole picture and every pattern is tied to its place in it, so zooming in and exporting
show the same strokes as the preview.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import cv2
import numpy as np

from .local import step
from .params import Settings

GREY = np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32)


class Place:
    """Where the pixels are in the whole picture, and how big a brush stroke is there."""

    def __init__(self, img: np.ndarray, frame, detail: float):
        self.edge, (x0, y0) = max(frame.size), frame.origin
        h, w = img.shape[:2]
        self.x = np.arange(x0, x0 + w, dtype=np.float32)[None]
        self.y = np.arange(y0, y0 + h, dtype=np.float32)[:, None]
        self.stroke = self.edge * (0.0015 + 0.005 * (1 - detail / 100))

    def texture(self, grain: float, length: float = 1) -> np.ndarray:
        """Paper: smooth noise around 0 with grains `grain` pixels wide, or slanting pencil strokes when they have a length."""
        k, x, y = _paper().shape[0], self.x, self.y
        if length > 1:
            x, y = (x * 0.8 - y * 0.6) / length, x * 0.6 + y * 0.8
        x, y = np.broadcast_arrays((x / grain % k).astype(np.float32), (y / grain % k).astype(np.float32))
        return cv2.remap(_paper(), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


@lru_cache(maxsize=1)
def _paper() -> np.ndarray:
    n = np.random.default_rng(7).standard_normal((512, 512)).astype(np.float32)
    n = np.pad(n, 8, mode="wrap")
    n = n * 0.5 + cv2.GaussianBlur(n, (0, 0), 1.5) * 2.5
    return n[8:-8, 8:-8] / n.std()


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; large ones run on a smaller copy, which looks the same and is far faster."""
    if sigma < 0.2:
        return img
    if sigma <= 6:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    k = sigma / 3
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (w, h), interpolation=cv2.INTER_LINEAR)


def _grey(img: np.ndarray) -> np.ndarray:
    return cv2.transform(img, GREY)


# ------------------------------------------------------------------ building blocks
def _paint(img: np.ndarray, radius: float) -> np.ndarray:
    """Flat dabs with crisp edges (Kuwahara): every pixel takes the calmest of the areas around it."""
    if radius > 12:                                         # broad strokes need no fine pixels, and this is far quicker
        h, w = img.shape[:2]
        k = 8 / radius
        small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
        return cv2.resize(_paint(small, 8), (w, h), interpolation=cv2.INTER_CUBIC)
    r = max(1, round(radius))
    y = _grey(img)
    pad = 2 * r
    big = cv2.copyMakeBorder(cv2.merge([*cv2.split(img), y, y * y]), pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    means = cv2.blur(big[..., :3], (r + 1, r + 1))
    first, second = cv2.blur(big[..., 3], (r + 1, r + 1)), cv2.blur(big[..., 4], (r + 1, r + 1))
    unrest = np.maximum(second - first * first, 0) + 1e-5
    h, w = y.shape
    total, out = np.zeros((h, w), np.float32), np.zeros_like(img)
    d, e = r / 2 + 0.5, r * 0.7 + 0.5
    for dy, dx in ((-d, -d), (-d, d), (d, -d), (d, d), (0, e), (0, -e), (e, 0), (-e, 0)):
        at = np.s_[pad + int(dy):pad + int(dy) + h, pad + int(dx):pad + int(dx) + w]
        weight = unrest[at] ** -4
        total += weight
        out += means[at] * weight[..., None]
    return out / total[..., None]


def _lines(y: np.ndarray, width: float) -> np.ndarray:
    """Ink along the dark side of every edge: 1 = paper, 0 = ink."""
    width = max(0.6, width)
    return 1 - step(blur(y, width * 2) - blur(y, width), 0.006, 0.03)


def _levels(y: np.ndarray, n: int) -> np.ndarray:
    """A few flat steps of brightness with slightly soft transitions."""
    v = y * n
    return (np.floor(v) + step(v - np.floor(v), 0.4, 0.6)) / n


def _richer(img: np.ndarray, factor: float) -> np.ndarray:
    grey = _grey(img)[..., None]
    return grey + (img - grey) * factor


# ------------------------------------------------------------------ styles
def _oil(img, p):
    out = _paint(_paint(img, p.stroke * 1.2), p.stroke * 0.8)
    y = _grey(out) + p.texture(p.stroke * 0.5) * 0.012
    relief = cv2.Sobel(blur(y, p.stroke * 0.25), cv2.CV_32F, 1, 1, ksize=3) * max(1, p.stroke) * 0.8       # light on thick paint
    return _richer(out, 1.15) + np.clip(relief, -0.08, 0.08)[..., None]


def _watercolour(img, p):
    out = _paint(img, p.stroke * 1.8)
    out = blur(out, p.stroke * 0.3)
    y = _grey(out)
    rim = np.clip((blur(y, p.stroke * 1.5) - y) * 1.5, 0, 0.18)                  # pigment gathers at the edges
    wash = 1 + p.texture(p.stroke * 6) * 0.035 + p.texture(p.stroke * 0.5) * 0.025
    light = 1 - (1 - np.clip(out, 0, 1)) * 0.82
    return _richer(light, 1.2) * (wash - rim)[..., None]


def _sketch(img, p):
    y = np.clip(_grey(_paint(img, p.stroke * 0.5)), 0, 1)
    outline = np.clip(y / np.maximum(blur(y, p.stroke * 1.5), 0.02), 0, 1) ** 3
    dark = 1 - step(y, 0, 0.8)
    strokes = p.texture(max(0.8, p.stroke * 0.22), 14)
    return np.clip(outline * (1 - dark * np.clip(0.55 + strokes * 0.22, 0.1, 1)), 0, 1)


def _pencil(img, p):
    return np.repeat(_sketch(img, p)[..., None], 3, axis=2)


def _colour_pencil(img, p):
    soft = _paint(img, p.stroke)
    tone = _richer(soft / np.maximum(_grey(soft), 0.05)[..., None] * 0.85, 1.1)
    return np.clip(1 - (1 - _sketch(img, p)[..., None]) * 0.8, 0, 1) * np.clip(tone * 0.6 + 0.4, 0, 1)


def _ink(img, p):
    y = np.clip(_grey(_paint(img, p.stroke * 0.6)), 0, 1)
    hatch = np.sin((p.x + p.y) * 2 * np.pi / max(3.0, p.stroke * 0.9))
    shade = 1 - step(0.30 - y, 0, 0.05) * step(hatch, -0.3, 0.3)                 # hatching in the shadows, black in the darkest
    return np.repeat((_lines(y, p.stroke * 0.3) * shade * step(y, 0.09, 0.13))[..., None], 3, axis=2) * (0.98, 0.97, 0.94)


def _comic(img, p):
    flat = _paint(img, p.stroke * 1.5)
    y = np.clip(_grey(flat), 0.01, 1)
    flat = flat * (_levels(y ** 0.8, 5) / y)[..., None]
    return _richer(flat, 1.5) * _lines(np.clip(_grey(_paint(img, p.stroke * 0.6)), 0, 1), p.stroke * 0.4)[..., None]


def _poster(img, p):
    y = np.clip(_grey(_paint(img, p.stroke * 2)), 0, 1)
    inks = np.array([[0.05, 0.16, 0.27], [0.72, 0.13, 0.16], [0.42, 0.62, 0.66], [0.96, 0.90, 0.74]], np.float32)
    out = np.full_like(img, inks[0])
    for at, ink in zip((0.24, 0.42, 0.62), inks[1:]):
        out += (ink - out) * step(y, at - 0.012, at + 0.012)[..., None]
    return out


def _dots(img, p):
    """Comic print: coloured dots that grow where the picture is darker."""
    size = max(3.0, p.stroke * 1.6)
    out = []
    for plane, angle in zip(cv2.split(blur(np.clip(_richer(img, 1.3), 0, 1), size * 0.3) ** 0.6), (15, 75, 45)):
        a = np.radians(angle)
        u, v = (p.x * np.cos(a) + p.y * np.sin(a)) / size, (p.y * np.cos(a) - p.x * np.sin(a)) / size
        screen = 0.5 + (np.cos(2 * np.pi * u) + np.cos(2 * np.pi * v)) / 4
        soft = min(0.5, 1.2 / size)
        out.append(1 - step(1 - plane - (1 - screen) * 0.98 - 0.01, -soft / 2, soft / 2) * 0.9)
    return cv2.merge([o.astype(np.float32) for o in out])


def _engraving(img, p):
    y = np.clip(_grey(img), 0, 1)
    size = max(3.0, p.stroke * 1.1)
    bend = blur(y, p.stroke * 2) * 5                                            # lines follow the shapes
    wave = 0.5 + 0.5 * np.sin(2 * np.pi * ((p.y + p.x * 0.25) / size + bend))
    soft = min(0.6, 1.6 / size)
    ink = step(y * 1.1 - wave * 0.95, -soft / 2, soft / 2) * _lines(y, p.stroke * 0.3)
    return ink[..., None] * (np.array([0.97, 0.94, 0.86]) - (0.1, 0.09, 0.13)) + (0.1, 0.09, 0.13)


def _mosaic(img, p):
    """Tiles with a joint, in staggered rows."""
    size = max(4.0, p.stroke * 4)
    row = np.floor(p.y / size)
    shift = (row % 2) * size / 2
    col = np.floor((p.x + shift) / size)
    cx = np.broadcast_to((col + 0.5) * size - shift - p.x[0, 0], img.shape[:2]).astype(np.float32)
    cy = np.broadcast_to((row + 0.5) * size - p.y[0, 0], img.shape[:2]).astype(np.float32)
    out = cv2.remap(blur(img, size * 0.3), cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    x, y = np.abs((p.x + shift) / size - col - 0.5), np.abs(p.y / size - row - 0.5)
    joint = step(np.maximum(x, y), 0.42, 0.49)
    light = ((p.x + shift) / size - col + p.y / size - row - 1) * -0.10
    return (out * (1 + light)[..., None]) * (1 - 0.55 * joint)[..., None]


STYLES: dict[str, Callable] = {
    "Oil paint": _oil, "Watercolour": _watercolour, "Pencil": _pencil, "Coloured pencil": _colour_pencil, "Ink": _ink,
    "Comic": _comic, "Print dots": _dots, "Poster": _poster, "Engraving": _engraving, "Mosaic": _mosaic,
}


def style(img: np.ndarray, name: str | None, amount: float, detail: float, frame) -> np.ndarray:
    if name not in STYLES or not amount:
        return img
    done = STYLES[name](np.clip(img, 0, 1).astype(np.float32), Place(img, frame, detail))
    return img + (done.astype(np.float32) - img) * (amount / 100)


# ------------------------------------------------------------------ finishing touches
def lens_blur(img: np.ndarray, amount: float, frame, weight: np.ndarray | None = None) -> np.ndarray:
    """Out of focus, with round highlights. With a weight (a mask) nothing from outside it bleeds in."""
    radius = amount / 100 * 0.014 * max(frame.size)
    if radius < 0.4:
        return img
    h, w = img.shape[:2]
    k = max(1.0, radius / 8)
    size = (max(1, round(w / k)), max(1, round(h / k)))
    weight = np.ones((h, w), np.float32) if weight is None else np.maximum(weight, 0.002)
    light = np.clip(img, 0, None) ** 3                      # bright points stay bright, as in a lens
    layers = cv2.resize(cv2.merge([*cv2.split(light * weight[..., None]), weight]), size, interpolation=cv2.INTER_AREA)
    r = radius / k
    n = int(np.ceil(r))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    disc = np.clip(r + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    layers = cv2.filter2D(layers, -1, disc / disc.sum(), borderType=cv2.BORDER_REFLECT)
    layers = cv2.resize(layers, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.cbrt(np.maximum(layers[..., :3] / layers[..., 3:], 0))


def glow(img: np.ndarray, s: Settings, frame) -> np.ndarray:
    edge = max(frame.size)
    if s["glow"]:                                           # Orton: a bright, soft copy laid over the picture
        soft = np.clip(blur(np.clip(img, 0, 1), edge * 0.012), 0, 1)
        img = img + (1 - (1 - np.clip(img, 0, 1)) * (1 - soft * 0.8) - img) * soft * (s["glow"] / 100 * 0.8)
    if s["halation"]:                                       # light that bounces back through film: a red edge around lights
        bright = step(_grey(np.clip(img, 0, 1)), 0.72, 0.98)
        halo = np.maximum(blur(bright, edge * 0.008) - bright * 0.5, 0) * (s["halation"] / 100)
        img = img + halo[..., None] * np.array([0.75, 0.20, 0.06], np.float32)
    return img


def finish(img: np.ndarray, s: Settings, frame) -> np.ndarray:
    (fw, fh), (x0, y0), (h, w) = frame.size, frame.origin, img.shape[:2]
    if s["fade"]:                                           # an old print: no real black or white any more
        k = s["fade"] / 100
        img = img * (1 - 0.30 * k) + np.array([0.17, 0.15, 0.14], np.float32) * k
    x = ((np.arange(w, dtype=np.float32) + x0 + 0.5) / fw)[None]
    y = ((np.arange(h, dtype=np.float32) + y0 + 0.5) / fh)[:, None]
    if s["leak"]:                                           # light that got into the camera from the side
        a = np.exp(-(((x - 1.02) / 0.22) ** 2 + ((y - 0.35) / 0.55) ** 2)) + 0.6 * np.exp(-((x / 0.10) ** 2 + ((y - 0.8) / 0.4) ** 2))
        colour = np.array([1.0, 0.42, 0.12], np.float32)
        img = 1 - (1 - np.clip(img, 0, 1)) * (1 - (a * s["leak"] / 100 * 0.85)[..., None] * colour)
    if s["border"]:
        size = abs(s["border"]) / 100 * 0.08 * min(fw, fh)
        inside = np.minimum(np.minimum(x * fw, fw - x * fw), np.minimum(y * fh, fh - y * fh))
        edge = np.clip(inside - size + 0.5, 0, 1)[..., None]
        img = img * edge + (0.97 if s["border"] > 0 else 0.03) * (1 - edge)
    return img
