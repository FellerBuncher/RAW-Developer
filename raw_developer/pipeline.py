"""The developing pipeline: linear light + settings -> a finished picture.

The same code renders the screen preview, a zoomed-in region and the exported file. Everything that has a size
(sharpening, clarity, vignette) is expressed relative to the full photo, so the preview matches the export.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from . import art, colour, looks
from .art import blur as _blur
from .loader import Photo
from .local import RANGES, draw, in_range
from .local import step as _step
from .params import COLOURS, PARAMS, Settings

LUT_MAX = 8.0                    # brightest linear value the tone curve distinguishes
LUT_SIZE = 1 << 14
CAMERA_COLOUR = 1.18             # cameras render colours a little richer than plain RAW data
TILT = 0.4                       # how much nearer one edge comes at full perspective correction
HUES = dict(zip(COLOURS, (0, 30, 60, 120, 180, 225, 270, 315)))


@dataclass(frozen=True)
class Frame:
    """Where the pixels being rendered sit in the whole (cropped) picture."""
    size: tuple[int, int]             # width, height of the whole picture at this rendering scale
    origin: tuple[int, int] = (0, 0)
    scale: float = 1.0                # rendered pixels per pixel of the full-resolution photo
    photo: tuple[int, int] = (0, 0)   # width, height of the untouched photo, to place masks; without it they are left out
    cropped: bool = True


# ------------------------------------------------------------------ geometry
def orient(pixels: np.ndarray, s: Settings) -> np.ndarray:
    if s["rotate"] % 360:
        pixels = np.rot90(pixels, -(s["rotate"] // 90))
    if s["flip"]:
        pixels = pixels[:, ::-1]
    return np.ascontiguousarray(pixels)


def _turn(w: int, h: int, angle: float, vertical: float = 0, horizontal: float = 0) -> np.ndarray:
    """3 x 3 matrix that corrects perspective and turns the picture, zooming in just enough that no empty corners show."""
    half = max(w, h) / 2
    m = np.eye(3)
    m[2, :2] = horizontal / 100 * TILT, vertical / 100 * TILT
    a = np.radians(angle)
    m = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ m
    x, y = w / 2 / half, h / 2 / half
    corners, back = np.array([[-x, x, x, -x], [-y, -y, y, y], [1, 1, 1, 1]]), np.linalg.inv(m)
    lo, hi = 1.0, 8.0
    for _ in range(40):                                    # every corner must come from inside the photo
        zoom = (lo + hi) / 2
        at = back @ (corners / [[zoom], [zoom], [1]])
        inside = (at[2] > 0).all() and (np.abs(at[:2] / at[2]) <= [[x], [y]]).all()
        lo, hi = (lo, zoom) if inside else (zoom, hi)
    to_pixels = np.array([[half, 0, w / 2], [0, half, h / 2], [0, 0, 1]])
    return to_pixels @ np.diag([hi, hi, 1]) @ m @ np.linalg.inv(to_pixels)


def warp(pixels: np.ndarray, m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Move pixels by a 3 x 3 matrix. OpenCV counts from the middle of the first pixel, we from its corner."""
    shift = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    return cv2.warpPerspective(pixels, np.linalg.inv(shift) @ m @ shift, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def straighten(pixels: np.ndarray, angle: float, vertical: float = 0, horizontal: float = 0) -> np.ndarray:
    if not (angle or vertical or horizontal):
        return pixels
    h, w = pixels.shape[:2]
    return warp(pixels, _turn(w, h, angle, vertical, horizontal), (w, h))


def crop_box(size: tuple[int, int], crop) -> tuple[int, int, int, int]:
    w, h = size
    x0, y0, x1, y1 = crop or (0, 0, 1, 1)
    left, top = min(w - 1, round(x0 * w)), min(h - 1, round(y0 * h))
    return left, top, max(left + 1, round(x1 * w)), max(top + 1, round(y1 * h))


def geometry(photo: Photo, s: Settings, cropped: bool = True) -> np.ndarray:
    """The photo with everything done that comes before developing: lens, healing, turning, straightening, cropping."""
    pixels = straighten(orient(photo.clean(s), s), s["angle"], s["vertical"], s["horizontal"])
    if cropped and s["crop"]:
        x0, y0, x1, y1 = crop_box((pixels.shape[1], pixels.shape[0]), s["crop"])
        pixels = np.ascontiguousarray(pixels[y0:y1, x0:x1])
    return pixels


def placement(size: tuple[int, int], s: Settings, cropped: bool = True) -> np.ndarray:
    """3 x 3 matrix from fractions of the untouched photo to fractions of the picture that `geometry` makes."""
    m = np.eye(3)
    w, h = size
    for _ in range(s["rotate"] % 360 // 90):
        m, w, h = np.array([[0, -1, 1], [1, 0, 0], [0, 0, 1]]) @ m, h, w
    if s["flip"]:
        m = np.diag([-1, 1, 1]) @ m
        m[0, 2] += 1
    if s["angle"] or s["vertical"] or s["horizontal"]:
        m = np.diag([1 / w, 1 / h, 1]) @ _turn(w, h, s["angle"], s["vertical"], s["horizontal"]) @ np.diag([w, h, 1]) @ m
    if cropped and s["crop"]:
        x0, y0, x1, y1 = s["crop"]
        m = np.diag([1 / (x1 - x0), 1 / (y1 - y0), 1]) @ np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ m
    return m


# ------------------------------------------------------------------ helpers
def _smooth_keep_edges(img: np.ndarray, radius: float, eps: float) -> np.ndarray:
    """Fast guided filter: smooths texture but not edges, so local adjustments leave no halos."""
    h, w = img.shape
    k = max(1.0, radius / 6)
    size = (max(1, round(w / k)), max(1, round(h / k)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA) if k > 1 else img
    r = 2 * max(1, round(radius / k)) + 1
    mean = cv2.blur(small, (r, r))
    var = cv2.blur(small * small, (r, r)) - mean * mean
    a = var / (var + eps)
    b = mean * (1 - a)
    a, b = cv2.blur(a, (r, r)), cv2.blur(b, (r, r))
    if k > 1:
        a, b = cv2.resize(a, (w, h)), cv2.resize(b, (w, h))
    return a * img + b


def _darkest(img: np.ndarray) -> np.ndarray:
    r, g, b = cv2.split(img)
    return cv2.min(cv2.min(r, g), b)


def _luma(img: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return cv2.transform(img, weights.reshape(1, 3))


# ------------------------------------------------------------------ tone
def curve_values(points, x: np.ndarray) -> np.ndarray:
    """Smooth monotone curve (PCHIP) through the points of the tone curve."""
    if not points or len(points) < 2:
        return x
    px, py = np.array(sorted(points), dtype=float).T
    px, keep = np.unique(px, return_index=True)
    py = py[keep]
    if len(px) < 2:
        return np.full_like(x, py[0])
    h, d = np.diff(px), np.diff(py) / np.diff(px)
    m = np.empty_like(px)
    m[0], m[-1] = d[0], d[-1]
    if len(px) > 2:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        same = d[:-1] * d[1:] > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            m[1:-1] = np.where(same, (w1 + w2) / (w1 / d[:-1] + w2 / d[1:]), 0)
    i = np.clip(np.searchsorted(px, x) - 1, 0, len(h) - 1)
    t = np.clip((x - px[i]) / h[i], 0, 1)
    return ((1 + 2 * t) * (1 - t) ** 2 * py[i] + t * (1 - t) ** 2 * h[i] * m[i]
            + t * t * (3 - 2 * t) * py[i + 1] + t * t * (t - 1) * h[i] * m[i + 1])


def _shoulder(x: np.ndarray, white: float) -> np.ndarray:
    """Roll highlights off smoothly so that `white` (sensor clipping) lands exactly on 1."""
    knee = 0.35
    span, room = white - knee, 1 - knee
    if span <= room * 1.02:
        return x
    lo, hi = 1e-4, 50.0
    for _ in range(50):                              # slope 1 at the knee
        k = (lo + hi) / 2
        lo, hi = (k, hi) if room * k / (1 - np.exp(-k * span)) < 1 else (lo, k)
    over = room * (1 - np.exp(-k * np.maximum(x - knee, 0))) / (1 - np.exp(-k * span))
    return np.where(x > knee, knee + over, x)


def _hashable(points):
    return tuple(map(tuple, points)) if points else None


@lru_cache(maxsize=32)
def _tone_tables(space, white, contrast, whites, blacks, curves) -> np.ndarray:
    """Linear light -> display value, one table per channel, indexed by the square root of the light."""
    x = np.linspace(0, 1, LUT_SIZE) ** 2 * LUT_MAX
    y = np.clip(colour.encode(np.clip(_shoulder(x, white), 0, 1), space), 0, 1)
    c = contrast / 100
    y = y + (0.12 + 0.42 * c) * (y - 0.46) * 4 * y * (1 - y)      # 0.12: the gentle contrast of a camera JPEG
    y = y + whites / 100 * 0.16 * y**3 + blacks / 100 * 0.12 * (1 - np.clip(y, 0, 1)) ** 4
    y = np.maximum.accumulate(np.clip(y, 0, 1))
    y = curve_values(curves[0], y)
    return np.clip(np.stack([curve_values(p, y) for p in curves[1:]]), 0, 1).astype(np.float32)


def _apply_tables(rgb: np.ndarray, tables: np.ndarray) -> np.ndarray:
    index = cv2.sqrt(np.clip(rgb, 0, LUT_MAX)) * ((LUT_SIZE - 1) / LUT_MAX**0.5) + 0.5
    index = index.astype(np.uint16)
    return cv2.merge([np.take(tables[c], index[..., c]) for c in range(3)])


def _recover(rgb: np.ndarray, s: Settings, luma: np.ndarray, frame: Frame) -> np.ndarray:
    """Highlights and shadows: brighten or darken whole areas, keeping the detail inside them."""
    ev = cv2.log(np.maximum(_luma(rgb, luma), 1e-5)) * float(1 / np.log(2))
    area = _smooth_keep_edges(ev, max(frame.size) * 0.02, 0.4) - float(np.log2(0.18))
    gain = np.zeros_like(area)
    if s["shadows"]:
        gain += s["shadows"] / 100 * 1.8 * (1 - _step(area, -4.0, 0.3))
    if s["highlights"]:
        gain += s["highlights"] / 100 * 1.6 * _step(area, -0.4, 2.6)
    return rgb * cv2.exp(gain * float(np.log(2)))[..., None]


def _dehaze(rgb: np.ndarray, amount: float, frame: Frame) -> np.ndarray:
    dark = _darkest(rgb)
    haze = float(np.clip(np.percentile(rgb[::8, ::8].max(axis=2), 95), 0.1, 1.5))      # colour of the mist
    if amount < 0:
        return rgb + (haze * 0.8 - rgb) * (-amount / 100 * 0.5)
    veil = np.clip(_smooth_keep_edges(dark, max(frame.size) * 0.02, 0.002) / haze, 0, 1)
    through = np.maximum(1 - amount / 100 * 0.75 * veil, 0.2)
    return np.maximum((rgb - haze) / through[..., None] + haze, 0)


# ------------------------------------------------------------------ detail
def _denoise(img: np.ndarray, s: Settings, frame: Frame) -> np.ndarray:
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycc)
    if s["noise"]:
        strength = (s["noise"] / 100 * 0.09 * min(1.0, frame.scale * 1.2)) ** 2
        y = _smooth_keep_edges(y, 2 + 2 * frame.scale, strength)
    if s["noise_colour"]:
        sigma = s["noise_colour"] / 100 * 9 * frame.scale
        edge = np.exp(-((y - _blur(y, sigma)) / 0.12) ** 2)           # leave colour edges alone
        cr, cb = (c + (_blur(c, sigma) - c) * edge for c in (cr, cb))
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2RGB)


def _detail(img: np.ndarray, s: Settings, luma: np.ndarray, frame: Frame) -> np.ndarray:
    y = _luma(img, luma)
    edge = max(frame.size)
    add = np.zeros_like(y)
    if s["clarity"]:
        local = y - _smooth_keep_edges(y, edge * 0.025, 0.02)
        local += 0.5 * (y - _blur(y, edge * 0.012))
        add += s["clarity"] / 100 * 0.75 * local * (4 * y * (1 - y))
    if s["texture"]:
        fine = _blur(y, edge * 0.0006) - _blur(y, edge * 0.0025)
        add += s["texture"] / 100 * 1.1 * fine
    radius = s["sharpen_radius"] * frame.scale
    if s["sharpen"] and radius > 0.25:
        fine = y - _blur(y, radius)
        if s["sharpen_mask"]:
            busy = _blur(np.abs(fine), max(1.0, 2 * radius))
            limit = 0.0004 + (s["sharpen_mask"] / 100) ** 2 * 0.03
            fine = fine * _step(busy, limit * 0.4, limit * 1.6)
        add += np.clip(s["sharpen"] / 100 * 1.6 * fine, -0.12, 0.12)
    return img + add[..., None]


def _vapour(img: np.ndarray, amount: float, luma: np.ndarray, frame: Frame) -> np.ndarray:
    """Condensation is a soft, nearly white veil, brighter than what is around it. That is what becomes denser here;
    grain (too fine) and the lines and edges of the aircraft (too sharp) stay as they are."""
    edge = max(frame.size)
    y = _blur(_luma(img, luma), edge * 0.0012)
    sizes = [edge * v for v in (0.08, 0.05, 0.05, 0.03, 0.03, 0.03, 0.015, 0.015, 0.015)]
    air = y                                                          # the air as it would be without anything in it:
    for size in sizes:                                               # first fill in what is dark (or the sky beside an
        air = np.maximum(y, _blur(air, size))                        # aircraft would count as a veil), then cut off what is bright
    full = air
    for size in sizes[:6]:
        air = np.minimum(full, _blur(air, size))
    veil = np.maximum(y - _blur(air, edge * 0.01) - 0.012, 0) + np.maximum(y - _blur(full, edge * 0.006), 0)
    sharp = _blur(np.abs(y - _blur(y, edge * 0.0025)), edge * 0.0025)
    soft = _blur(img, edge * 0.0012)
    top = soft.max(axis=2)
    white = 1 - _step((top - soft.min(axis=2)) / np.maximum(top, 0.02), 0.35, 0.75)
    more = veil * (1 - _step(sharp, 0.02, 0.07)) * white * amount * 3
    grey = _luma(img, luma)
    room = np.maximum(0.98 - grey, 0.02)
    lift = (room * (1 - np.exp(-more / room)))[..., None]             # denser in proportion, but never burnt out
    return img + (grey[..., None] - img) * np.minimum(4 * lift, 0.9) + lift


# ------------------------------------------------------------------ colour
@lru_cache(maxsize=32)
def _hue_table(values: tuple[float, ...]) -> np.ndarray:
    """One value per degree of hue, blending smoothly between neighbouring colours."""
    centres = np.array([*HUES.values(), 360], dtype=float)
    x = np.arange(361, dtype=float)
    i = np.clip(np.searchsorted(centres, x, side="right") - 1, 0, 7)
    t = (x - centres[i]) / (centres[i + 1] - centres[i])
    t = t * t * (3 - 2 * t)
    v = np.array([*values, values[0]], dtype=float) / 100
    return (v[i] * (1 - t) + v[i + 1] * t).astype(np.float32)


def _mixer(img: np.ndarray, s: Settings, luma: np.ndarray) -> np.ndarray:
    tables = {part: tuple(s[f"{part}_{c}"] for c in COLOURS) for part in ("hue", "sat", "lum")}
    if not s["bw"] and not any(any(t) for t in tables.values()):
        return img
    hsv = cv2.cvtColor(np.clip(img, 0, 1), cv2.COLOR_RGB2HSV)
    hue, sat = hsv[..., 0], hsv[..., 1]
    index = hue.astype(np.uint16)
    if any(tables["lum"]):
        strength = _step(sat, 0.03, 0.35)
        img = img * (1 + 0.6 * np.take(_hue_table(tables["lum"]), index) * strength)[..., None]
    if s["bw"]:
        return cv2.merge([_luma(img, luma)] * 3)
    if any(tables["hue"]):
        hsv = cv2.cvtColor(np.clip(img, 0, 1), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hue + 30 * np.take(_hue_table(tables["hue"]), index)) % 360
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if any(tables["sat"]):
        grey = _luma(img, luma)[..., None]
        img = grey + (img - grey) * (1 + np.take(_hue_table(tables["sat"]), index))[..., None]
    return img


def _saturate(img: np.ndarray, s: Settings, luma: np.ndarray, base: float) -> np.ndarray:
    grey = _luma(img, luma)
    factor = np.full_like(grey, base * (1 + s["saturation"] / 100))
    if s["vibrance"]:
        r, g, b = cv2.split(img)
        strong = np.clip(cv2.max(cv2.max(r, g), b) - _darkest(img), 0, 1)
        skin = _step(r - b, 0.05, 0.3) * _step(r - g, 0.0, 0.15)
        factor *= 1 + s["vibrance"] / 100 * 0.9 * (1 - strong) ** 2 * (1 - 0.5 * skin)
    return grey[..., None] + (img - grey[..., None]) * factor[..., None]


def adjust_colour(img: np.ndarray, s: Settings, luma: np.ndarray, base: float = 1.0) -> np.ndarray:
    """Every purely colour-based step: mixer, saturation and grading. `base` is saturation that is always added."""
    img = _mixer(img, s, luma)
    if not s["bw"] and (s["vibrance"] or s["saturation"] or base != 1):
        img = _saturate(img, s, luma, base)
    return _grade(img, s, luma)


def tint_colour(hue: float) -> np.ndarray:
    """Pure colour of a hue, without brightness."""
    rgb = cv2.cvtColor(np.array([[[hue % 360, 1, 1]]], dtype=np.float32), cv2.COLOR_HSV2RGB)[0, 0]
    return rgb - rgb @ colour.LUMA["sRGB"]


def _grade(img: np.ndarray, s: Settings, luma: np.ndarray) -> np.ndarray:
    if not any(s[f"grade_{z}_sat"] for z in ("shadows", "midtones", "highlights")):
        return img
    y = np.clip(_luma(img, luma), 0, 1) - s["grade_balance"] / 400
    dark, bright = 1 - _step(y, 0.1, 0.55), _step(y, 0.45, 0.9)
    for zone, weight in (("shadows", dark), ("midtones", 1 - np.maximum(dark, bright)), ("highlights", bright)):
        amount = s[f"grade_{zone}_sat"] / 100 * 0.25
        if amount:
            img = img + weight[..., None] * (tint_colour(s[f"grade_{zone}_hue"]) * amount).astype(np.float32)
    return img


def _effects(img: np.ndarray, s: Settings, frame: Frame) -> np.ndarray:
    h, w = img.shape[:2]
    if s["vignette"]:
        fw, fh = frame.size
        x = ((np.arange(w, dtype=np.float32) + frame.origin[0]) / fw * 2 - 1) ** 2
        y = ((np.arange(h, dtype=np.float32) + frame.origin[1]) / fh * 2 - 1) ** 2
        falloff = _step((x[None, :] + y[:, None]) / 2, 0.15, 1.1)
        img = img * (1 + s["vignette"] / 100 * 0.8 * falloff)[..., None]
    if s["grain"]:
        rng = np.random.default_rng(frame.origin[0] * 7919 + frame.origin[1])
        noise = rng.standard_normal((h, w), dtype=np.float32)
        noise = _blur(noise, max(0.0, 1.1 * frame.scale)) * (1 + 2 * min(1.0, frame.scale))
        img = img + (noise * (s["grain"] / 100 * 0.05))[..., None]
    return img


# ------------------------------------------------------------------ all together
def render(pixels: np.ndarray, s: Settings, kelvin: float, base_ev: float, frame: Frame | None = None,
           space: str = "sRGB", deep: bool = False) -> np.ndarray:
    """Develop linear Rec.2020 pixels (geometry already applied) into RGB, masks included: 8-bit, or 16-bit when `deep`."""
    frame, top = frame or Frame((pixels.shape[1], pixels.shape[0])), 65535 if deep else 255
    plain = out = _whole_numbers(_develop(pixels, s, kelvin, base_ev, frame, space), top)
    seen = None
    for mask in s["masks"] or [] if frame.photo[0] else []:
        changes = {k: PARAMS[k].clamp(s[k] + v) for k, v in mask["values"].items() if v}
        if not changes:
            continue
        # Developed once more with the mask's sliders; the difference counts as far as the mask says.
        if mask["kind"] in RANGES:
            seen = as_shot(pixels, base_ev, frame) if seen is None else seen
            strength = in_range(mask, seen)
        else:
            strength = _placed(draw(mask, frame.photo), s, frame, out.shape)
        other = _whole_numbers(_develop(pixels, s | changes, kelvin, base_ev, frame, space, strength), top)
        out = out.copy() if out is plain else out
        for y in range(0, len(out), 512):                  # in strips: a full photo would take gigabytes
            part = np.s_[y:y + 512]
            change = (other[part].astype(np.float32) - plain[part]) * strength[part][..., None]
            out[part] = np.clip(out[part] + change + 0.5, 0, top)
    if any(s[k] for k in ("art", "fade", "leak", "border")):
        img = art.style(out.astype(np.float32) / top, s["art"], s["art_amount"], s["art_detail"], frame)
        out = _whole_numbers(art.finish(img, s, frame), top)
    return out


def _whole_numbers(img: np.ndarray, top: int) -> np.ndarray:
    img = np.clip(img, 0, 1)
    return cv2.convertScaleAbs(img, alpha=255) if top == 255 else (img * top + 0.5).astype(np.uint16)


def as_shot(pixels: np.ndarray, base_ev: float, frame: Frame) -> np.ndarray:
    """What the masks by brightness and colour go by: the photo without your changes, so they stay put while you edit."""
    rgb = cv2.transform(pixels, (colour.FROM_REC2020["sRGB"] * 2.0 ** base_ev).astype(np.float32))
    return _blur(colour.encode(np.clip(rgb, 0, 1)).astype(np.float32), max(frame.size) * 0.0008)


def _placed(mask: np.ndarray, s: Settings, frame: Frame, shape: tuple) -> np.ndarray:
    """The mask moved to where the photo is in the rendered part."""
    h, w = mask.shape
    m = np.diag([*frame.size, 1]) @ placement(frame.photo, s, frame.cropped) @ np.diag([1 / w, 1 / h, 1])
    x, y = frame.origin
    return warp(mask.astype(np.float32), np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]]) @ m, (shape[1], shape[0]))


def _develop(pixels: np.ndarray, s: Settings, kelvin: float, base_ev: float, frame: Frame, space: str,
             weight: np.ndarray | None = None) -> np.ndarray:
    luma = colour.LUMA[space]
    gain = 2.0 ** (base_ev + s["exposure"])
    matrix = colour.FROM_REC2020[space] @ colour.white_balance(s["temp"], s["tint"], kelvin) * gain
    rgb = _into_gamut(cv2.transform(pixels, matrix.astype(np.float32)), luma)
    if s["dehaze"]:
        rgb = _dehaze(rgb, s["dehaze"], frame)
    if s["highlights"] or s["shadows"]:
        rgb = _recover(rgb, s, luma, frame)
    curves = tuple(_hashable(s[k]) for k in ("curve", "curve_r", "curve_g", "curve_b"))
    white = round(float(np.clip(gain, 1, 6)), 3)
    img = _apply_tables(rgb, _tone_tables(space, white, s["contrast"], s["whites"], s["blacks"], curves))
    del rgb
    if s["noise"] or (s["noise_colour"] and frame.scale > 0.15):
        img = _denoise(img, s, frame)
    if s["clarity"] or s["texture"] or s["sharpen"]:
        img = _detail(img, s, luma, frame)
    if s["vapour"]:
        img = _vapour(img, s["vapour"] / 100, luma, frame)
    if s["blur"]:
        img = art.lens_blur(img, s["blur"], frame, weight)
    img = adjust_colour(img, s, luma, CAMERA_COLOUR)
    img = art.glow(img, s, frame)
    img = looks.apply(img, s["look"], s["look_amount"])
    return _effects(img, s, frame)


def _into_gamut(rgb: np.ndarray, luma: np.ndarray) -> np.ndarray:
    """Colours outside the target space lose saturation instead of being cut off."""
    low = _darkest(rgb)
    if low.min() >= 0:
        return rgb
    grey = np.maximum(_luma(rgb, luma), 0)
    keep = np.where(low < 0, grey / np.maximum(grey - low, 1e-9), 1).astype(np.float32)[..., None]
    return np.maximum(grey[..., None] * (1 - keep) + rgb * keep, 0)
