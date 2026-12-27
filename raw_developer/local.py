"""Local work: masks that carry their own sliders, removed objects and healing spots.

Everything is stored in fractions of the uncropped, unturned photo, so it stays in place whatever you do to the framing.
A mask is {"kind", "invert", "values": {slider: change}} plus its shape:
  linear   "a": full effect here, "b": none from here on
  radial   "at": centre, "size": [half width, half height], "feather": 0..100
  brush    "strokes": [{"size", "feather", "erase", "points"}]; sizes are fractions of the long edge
  subject, sky, vapour  "map": what the AI outlined, as a PNG in base64
A spot is [x, y, radius, source x, source y]. A removed object is {"box": where, "white": brightest value, "patch": what the
AI painted there, as a WebP with transparency in base64}, so an export shows exactly what you saw.
"""
from __future__ import annotations

import base64

import cv2
import numpy as np

from . import vision
from .params import Settings

EDGE = 1024                      # masks are drawn at this size and scaled along with the picture


def step(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ masks
def draw(mask: Settings, size: tuple[int, int]) -> np.ndarray:
    """How strongly the mask works, 0..1, for a photo of this size (or proportions)."""
    w, h = (max(1, round(v * EDGE / max(size))) for v in size)
    kind = mask["kind"]
    if kind == "brush":
        out = np.zeros((h, w), np.float32)
        for s in mask["strokes"]:
            _stroke(out, s)
    elif "map" in mask:
        png = np.frombuffer(base64.b64decode(mask["map"]), np.uint8)
        out = cv2.resize(cv2.imdecode(png, cv2.IMREAD_GRAYSCALE), (w, h)).astype(np.float32) / 255
    else:
        x, y = (np.arange(w, dtype=np.float32) + 0.5)[None], (np.arange(h, dtype=np.float32) + 0.5)[:, None]
        if kind == "linear":
            (ax, ay), (bx, by) = ((p[0] * w, p[1] * h) for p in (mask["a"], mask["b"]))
            dx, dy = bx - ax, by - ay
            out = 1 - step(((x - ax) * dx + (y - ay) * dy) / max(1e-6, dx * dx + dy * dy), 0, 1)
        else:
            (cx, cy), (rx, ry) = mask["at"], mask["size"]
            away = np.hypot((x / w - cx) / max(rx, 1e-4), (y / h - cy) / max(ry, 1e-4))
            out = 1 - step(away, 1 - max(1, mask["feather"]) / 100, 1)
    return 1 - out if mask.get("invert") else out


def _stroke(out: np.ndarray, s: Settings) -> None:
    h, w = out.shape
    points = np.array([[p[0] * w, p[1] * h] for p in s["points"]], np.float32)
    points = np.vstack([points, points[-1:] + 0.1])                        # a single click is a dot
    radius = max(0.5, s["size"] * max(w, h))
    soft = radius * s["feather"] / 100
    line = np.zeros((h, w), np.float32)
    thick = max(1, round(2 * (radius - soft / 2)))
    cv2.polylines(line, [np.round(points * 16).astype(np.int32)], False, 1.0, thick, cv2.LINE_AA, 4)       # 1/16 pixel precise
    if soft > 1:
        line = cv2.GaussianBlur(line, (0, 0), soft / 2.5)
    out[:] = out * (1 - line) if s["erase"] else np.maximum(out, line)


def found_mask(strength: np.ndarray) -> Settings:
    _, png = cv2.imencode(".png", (np.clip(strength, 0, 1) * 255).astype(np.uint8))
    return {"map": base64.b64encode(png.tobytes()).decode()}


# ------------------------------------------------------------------ removing objects
def _box(inside: np.ndarray, margin: float, least: int = 0) -> tuple[slice, slice]:
    """The part of a picture around whatever is True, with room around it."""
    out = []
    for axis in (1, 0):
        at = np.flatnonzero(inside.any(axis=axis))
        room = max(least, round(margin * (at[-1] - at[0] + 1)))
        out.append(slice(max(0, at[0] - room), min(inside.shape[1 - axis], at[-1] + 1 + room)))
    return tuple(out)


def _whole_object(rgb: np.ndarray, painted: np.ndarray) -> np.ndarray:
    """The painted part plus the rest of the object it is on, if the AI sees one there: in the whole photo or close by."""
    best, out = 0.3 * painted.sum(), painted
    for part in (np.s_[:, :], _box(painted, 1.5, max(rgb.shape) // 12)):
        seen = (vision.outline(rgb[part]) > 0.4).astype(np.uint8)
        seen = cv2.resize(seen, painted[part].shape[::-1], interpolation=cv2.INTER_NEAREST)
        _, labels = cv2.connectedComponents(seen)
        touched = np.bincount(labels[painted[part]], minlength=labels.max() + 1)
        touched[0] = 0
        thing = labels == touched.argmax()
        rim = np.concatenate([thing[0], thing[-1], thing[:, 0], thing[:, -1]])
        if touched.max() > best and thing.sum() < 30 * painted.sum() and rim.mean() < 0.1:      # not the whole background
            best, out = touched.max(), painted.copy()
            out[part] |= thing
    return out


def remove(pixels: np.ndarray, mask: Settings, whole: bool = True) -> Settings | None:
    """Let the AI paint what could be behind the masked object."""
    h, w = pixels.shape[:2]
    hole = cv2.resize(draw(mask, (w, h)), (w, h)) > 0.3
    if not hole.any() or hole.mean() > 0.6:
        return None
    white = max(1e-6, float(np.percentile(pixels[::4, ::4], 99.8)))
    k = min(1.0, 1600 / max(h, w))                                    # the network itself works at 512 pixels
    small = cv2.resize(pixels, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    rgb = (np.clip(small / white, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
    hole = cv2.resize(hole.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    if whole:
        hole = _whole_object(rgb, hole)
    grow = max(3, round(max(rgb.shape) * 0.004)) * 2 + 1              # shadows and soft edges go too
    hole = cv2.dilate(hole.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))) > 0
    around = _box(hole, 1.0, 128)
    new = rgb.copy()
    new[around] = vision.fill(rgb[around], hole[around])
    soft = grow / 4
    alpha = np.clip(cv2.GaussianBlur(cv2.dilate(hole.astype(np.float32), np.ones((grow, grow))), (0, 0), soft), 0, 1)
    rows, cols = _box(alpha > 0.01, 0)
    patch = np.dstack([new[..., ::-1], (alpha * 255).astype(np.uint8)])[rows, cols]
    _, webp = cv2.imencode(".webp", patch, [cv2.IMWRITE_WEBP_QUALITY, 95])
    sh, sw = hole.shape
    return {"box": [cols.start / sw, rows.start / sh, cols.stop / sw, rows.stop / sh], "white": white,
            "patch": base64.b64encode(webp.tobytes()).decode()}


def without(pixels: np.ndarray, removed: list[Settings] | None) -> np.ndarray:
    """The photo with the painted pieces in place of the removed objects."""
    if not removed:
        return pixels
    pixels = pixels.copy()
    h, w = pixels.shape[:2]
    for r in removed:
        x0, y0, x1, y1 = (round(v * n) for v, n in zip(r["box"], (w, h, w, h)))
        patch = cv2.imdecode(np.frombuffer(base64.b64decode(r["patch"]), np.uint8), cv2.IMREAD_UNCHANGED)
        patch = cv2.resize(patch.astype(np.float32) / 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        alpha, new = patch[..., 3:], np.clip(patch[..., 2::-1], 0, 1) ** 2.2 * r["white"]
        old = pixels[y0:y1, x0:x1]
        rest = (old - cv2.GaussianBlur(old, (0, 0), 1.2))[alpha[..., 0] < 0.05]
        if len(rest) > 50:                                            # the same grain as the photo around it
            grain = np.random.default_rng(1).standard_normal(new.shape, np.float32)
            new += cv2.GaussianBlur(grain, (0, 0), 0.6) * 2.1 * 1.3 * np.median(np.abs(rest), axis=0)
        pixels[y0:y1, x0:x1] = old + (np.maximum(new, 0) - old) * alpha
    return pixels


# ------------------------------------------------------------------ healing
def _span(at: float, n: int, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """The rows (or columns) around a place, and which of them exist."""
    i = round(at * n - 0.5) + np.arange(-reach, reach + 1)
    return np.clip(i, 0, n - 1), (i >= 0) & (i < n)


def _patch(pixels: np.ndarray, x: float, y: float, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """The square around a place, and which part of it lies inside the photo."""
    (rows, ok_r), (cols, ok_c) = _span(y, pixels.shape[0], reach), _span(x, pixels.shape[1], reach)
    return pixels[rows[:, None], cols], ok_r[:, None] & ok_c


def _ring(radius: float) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Half the patch size, distance to the centre, and a plane (1, x, y) with the points just around the spot."""
    reach = int(np.ceil(radius * 1.35)) + 1
    y, x = np.mgrid[-reach:reach + 1, -reach:reach + 1].astype(np.float32)
    away = np.hypot(x, y) / max(radius, 0.5)
    return reach, away, np.stack([np.ones_like(x), x / reach, y / reach], axis=-1), (away > 1.0) & (away < 1.35)


def _fitted(target: np.ndarray, source: np.ndarray, plane: np.ndarray, ring: np.ndarray) -> tuple[np.ndarray, float]:
    """The source with the brightness, colour and gradient of the surroundings of the spot, and how badly the edges fit."""
    gap = target[ring] - source[ring]
    slope = np.linalg.lstsq(plane[ring], gap, rcond=None)[0]
    return np.maximum(source + plane @ slope, 0), float(np.abs(gap - plane[ring] @ slope).mean())


def find_source(pixels: np.ndarray, x: float, y: float, radius: float) -> list[float]:
    """The clean place nearby that fits best around a spot."""
    h, w = pixels.shape[:2]
    r = max(1.5, radius * max(w, h))
    reach, away, plane, ring = _ring(r)
    (target, there), best = _patch(pixels, x, y, reach), (np.inf, x, y)
    ring, hole = ring & there, (away <= 1) & there
    for far in (2.4, 3.2, 4.5, 6.5):
        for angle in np.arange(16) * np.pi / 8:
            sx, sy = x + np.cos(angle) * far * r / w, y + np.sin(angle) * far * r / h
            if not (reach / w < sx < 1 - reach / w and reach / h < sy < 1 - reach / h):
                continue
            source, _ = _patch(pixels, sx, sy, reach)
            fitted, misfit = _fitted(target, source, plane, ring)
            level = target[ring].mean(axis=0)
            inside = np.abs(fitted[hole] - level).mean()                 # another spot or an edge in there
            shift = np.abs(source[ring].mean(axis=0) - level).mean()
            best = min(best, (misfit + 0.5 * inside + 0.3 * shift + 0.02 * far * level.mean(), sx, sy))
    return [round(float(v), 5) for v in best[1:]]


def heal(pixels: np.ndarray, spots: list | None) -> np.ndarray:
    if not spots:
        return pixels
    pixels = pixels.copy()
    h, w = pixels.shape[:2]
    for x, y, radius, sx, sy in spots:
        r = radius * max(w, h)
        reach, away, plane, ring = _ring(r)
        target, there = _patch(pixels, x, y, reach)
        new, _ = _fitted(target, _patch(pixels, sx, sy, reach)[0], plane, ring & there)
        blend = (1 - step(away, 0.8, 1.15))[..., None].astype(np.float32)
        (rows, ok_r), (cols, ok_c) = _span(y, h, reach), _span(x, w, reach)
        pixels[np.ix_(rows[ok_r], cols[ok_c])] = (target + (new - target) * blend)[np.ix_(ok_r, ok_c)]
    return pixels
