"""Lens corrections (distortion, colour fringes, dark corners) with the measurements of the LensFun project."""
from __future__ import annotations

import gzip
import json
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import lensfunpy
import numpy as np

from . import safe

PROFILES = Path(__file__).parent / "models" / "lenses.xml.gz"
GRID = 400                       # long edge of the correction map; it is smooth, so it scales to any size
SAME = {                         # words that mean the same, and words that never tell two lenses apart
    "contemporary": "c", "sports": "s", "mkii": "ii",
    **dict.fromkeys("a art canon sigma nikon nikkor zoom ed if apo macro asp aspherical mm".split(), ""),
}
TWINS = {                        # the same glass under another name
    "ef 70-200 2.8 l is iii usm": "ef 70-200 2.8 l is ii usm", "ef 135 2 l usm": "ef 135 2 l",
    "18-300 3.5-6.3 dc os hsm c": "18-300 3.5-6.3 dc os hsm", "18-200 3.5-6.3 dc os hs c": "18-200 3.5-6.3 dc os hsm",
    "17-70 2.8-4.5 dc hsm": "17-70 2.8-4.5 dc", "50-500 4-6.3 ex rf hsm": "50-500 4-6.3 ex dg hsm",
    "15-30 3.5-4.5 ex dg df": "15-30 3.5-4.5 ex dg", "20 1.8 ex dg rf": "20 1.8 ex dg", "100-300 4 ex hsm": "100-300 4 ex dg hsm",
    "8 3.5 ex dg circular fisheye": "8 3.5 ex dg circular", "17-35 2.8-4 ex": "17-35 2.8-4 ex dg",
    **{f"af {name}": f"af {name} d" for name in (               # Nikon only added a chip that tells the distance
        "20 2.8", "24 2.8", "35 2", "50 1.4", "50 1.8", "85 1.8", "180 2.8", "135 2 dc", "60 2.8 micro", "105 2.8 micro",
        "28-70 3.5-4.5")},
    "af 50 1.8 n": "af 50 1.8 d", "af 70-210 4-5.6 d": "af 70-210 4-5.6", "af 35-70 2.8 d n": "af 35-70 2.8 d",
    "af-s dx 18-55 3.5-5.6 g ii": "af-s dx 18-55 3.5-5.6 g", "af-s 200-400 4 g vr ii": "af-s vr 200-400 4 g",
}
_lock = threading.Lock()


@dataclass(frozen=True)
class Optics:
    """What the camera wrote down about the lens."""
    maker: str
    camera: str
    lens: str
    focal: float
    aperture: float


@lru_cache(maxsize=1)
def _db() -> tuple[lensfunpy.Database, dict[frozenset[str], list]]:
    xml = gzip.decompress(PROFILES.read_bytes()).decode()
    db, index = lensfunpy.Database(xml=xml, load_common=False, load_bundled=False), defaultdict(list)
    for lens in db.lenses:
        index[_words(lens.model)].append(lens)
    return db, index


def _words(name: str) -> frozenset[str]:
    """What identifies a lens, however it is written: EF70-200mm f/4L USM = Canon EF 70-200mm f/4L USM."""
    name = re.sub(r"\bf/?(?=\d)|1:(?=\d)|\(.*?\)|\.0\b|(?<= )0\d\d$", " ", name.lower().strip())     # 015: Sigma's year
    if "nikkor" in name:                                     # some profiles end with Nikon's number for the lens
        name = re.sub(r"(?<!mm) \d\d\d?$", "", name)
    return frozenset(w for w in (SAME.get(w, w) for w in re.findall(r"\d+(?:\.\d+)?|[a-z]+", name)) if w)


def _twin(name: str) -> str:
    return next((new for old, new in TWINS.items() if _words(old) == _words(name)), name)


# ------------------------------------------------------------------ which profile
def _choices() -> Path:
    from .store import data_dir
    return data_dir() / "lenses.json"


def chosen(optics: Optics) -> str | None:
    """The profile you picked for this lens; "" = none, None = nothing picked."""
    try:
        return json.loads(_choices().read_text("utf-8")).get(optics.lens)
    except (OSError, ValueError, AttributeError):
        return None


def choose(optics: Optics, model: str | None) -> None:
    """Remember a profile for every photo made with this lens."""
    try:
        known = json.loads(_choices().read_text("utf-8"))
    except (OSError, ValueError):
        known = {}
    known[optics.lens] = model
    safe.write_text(_choices(), json.dumps({k: v for k, v in known.items() if v is not None}, indent=1))


def profile(optics: Optics) -> str:
    """The profile that is used: your choice, or else the one of exactly this lens."""
    choice = chosen(optics)
    return exact(optics) if choice is None else choice


def exact(optics: Optics) -> str:
    if not optics.lens:
        return ""
    found = _db()[1].get(_words(_twin(optics.lens)))
    return found[0].model if found else ""


def similar(optics: Optics) -> list[str]:
    """Profiles of other lenses with nearly the same focal lengths, to pick from."""
    size = re.search(r"([\d.]+)(?:-([\d.]+))?\s*mm", optics.lens)
    lo, hi = (float(size[1]), float(size[2] or size[1])) if size else (optics.focal, optics.focal)
    if not lo:
        return []
    apart = {x.model: abs(x.min_focal / lo - 1) + abs(x.max_focal / hi - 1) for x in _db()[0].lenses if x.min_focal}
    return sorted((m for m, v in apart.items() if v < 0.15), key=lambda m: (round(apart[m], 2), m))[:20]


# ------------------------------------------------------------------ correcting
@lru_cache(maxsize=16)
def _measured(optics: Optics, model: str, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Where every colour of a w x h picture has to come from (relative, in pixels), and how much light it lacks."""
    move, light = np.zeros((h, w, 3, 2), np.float32), np.ones((h, w, 3), np.float32)
    flags = lensfunpy.ModifyFlags
    with _lock:
        db, index = _db()
        cameras = db.find_cameras(optics.maker, optics.camera, loose_search=True)
        if not cameras or not optics.focal:
            return move, light
        crop = cameras[0].crop_factor
        lenses = [x for x in index[_words(model)] if x.min_focal * 0.95 <= optics.focal <= x.max_focal * 1.05
                  and x.crop_factor <= crop * 1.05]                       # measured on a sensor at least this big
        lenses.sort(key=lambda x: -x.crop_factor)
        for part, flag in (("calib_distortion", flags.DISTORTION | flags.SCALE), ("calib_tca", flags.TCA),
                           ("calib_vignetting", flags.VIGNETTING)):
            source = next((x for x in lenses if getattr(x, part)), None)
            if source is None or (flag == flags.VIGNETTING and not optics.aperture):
                continue
            tool = lensfunpy.Modifier(source, crop, w, h)
            tool.initialize(optics.focal, optics.aperture or 8, 1000, 0.0, pixel_format=np.float32, flags=int(flag))
            if flag == flags.VIGNETTING:
                tool.apply_color_modification(light)
            else:
                at = tool.apply_subpixel_geometry_distortion()
                if at is not None:
                    move += at - np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1)[:, :, None]
    return move, light


def _by_hand(move: np.ndarray, light: np.ndarray, distortion: float, corners: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = light.shape[:2]
    half = np.hypot(w, h) / 2
    at = np.stack(np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2), axis=-1) / half
    r2 = (at ** 2).sum(axis=-1, keepdims=True)
    k = distortion / 100 * 0.15
    zoom = 1 + k * (1 if k > 0 else (min(w, h) / 2 / half) ** 2)          # just enough to show no empty edges
    return (move + (at * ((1 + k * r2) / zoom - 1) * half)[:, :, None]).astype(np.float32), \
        (light * (1 + corners / 100 * 1.5 * r2 ** 1.5)).astype(np.float32)


def correct(pixels: np.ndarray, optics: Optics | None, model: str, distortion: float = 0, corners: float = 0) -> np.ndarray:
    """Straight lines, no fringes and even light. Works at any size of the same photo."""
    h, w = pixels.shape[:2]
    k = max(w, h) / GRID
    size = (round(w / k), round(h / k))
    move, light = _measured(optics, model, *size) if optics and model else \
        (np.zeros((*size[::-1], 3, 2), np.float32), np.ones((*size[::-1], 3), np.float32))
    if distortion or corners:
        move, light = _by_hand(move, light, distortion, corners)
    if (light != 1).any():
        pixels = pixels * cv2.resize(light, (w, h))
    if not move.any():
        return pixels
    x, y = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)[:, None]
    planes = []
    for c, plane in enumerate(cv2.split(pixels)):
        shift = cv2.resize(move[:, :, c], (w, h)) * k
        planes.append(cv2.remap(plane, shift[..., 0] + x, shift[..., 1] + y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return np.maximum(cv2.merge(planes), 0)
