"""Several photos into one: more range of light (HDR) or a wider view (panorama).

Both work in linear light and write a DNG, so the result can be developed like any RAW photo, here or in another program.
"""
from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from . import colour, metadata, safe, tiff
from .loader import Photo, load_photo
from .local import step as _step
from .params import complete

MATCH_EDGE = 1200                # overlaps are looked for at this size
LARGEST = 60_000_000             # pixels in a panorama; more does not fit in the memory of an ordinary PC
Progress = Callable[[int, int], None]


class MergeError(Exception):
    pass


# ------------------------------------------------------------------ the file
def write_dng(path: Path, pixels: np.ndarray, base_ev: float, kelvin: float, source: Path, lens: bool = True) -> Path:
    """Linear Rec.2020 light as a DNG that already has its colours (LinearRaw), 16 bits per channel."""
    white = max(1e-6, float(pixels.max()))
    info = metadata.for_export(source, location=True)
    if not lens:
        for tag in range(0xA432, 0xA436):
            info.get_ifd(metadata.EXIF_IFD).pop(tag, None)
    ones = (tiff.RATIO, struct.pack("<6I", 1, 1, 1, 1, 1, 1))
    tags = tiff.camera_data(info) | {
        262: tiff.short(34892), 305: tiff.text(f"{metadata.MERGED} {kelvin:.0f}"),
        50706: (tiff.BYTE, bytes((1, 4, 0, 0))), 50707: (tiff.BYTE, bytes((1, 1, 0, 0))), 50708: tiff.text("Linear Rec.2020"),
        50714: tiff.short(0, 0, 0), 50717: tiff.short(65535, 65535, 65535), 50728: ones, 50778: tiff.short(21),
        50721: tiff.ratio(*np.linalg.inv(colour.rgb_to_xyz("Rec2020")).ravel()), 50730: tiff.ratio(base_ev + float(np.log2(white)))}
    part = tiff.write(path.with_suffix(".part"), np.clip(pixels / white * 65535 + 0.5, 0, 65535), tags)
    safe.replace(part, path)
    return path


def _save(photos: list[Path], pixels: np.ndarray, base_ev: float, kelvin: float, kind: str) -> Path:
    n, target = 2, photos[0].with_name(f"{photos[0].stem}-{kind}.dng")
    while target.exists():
        target, n = photos[0].with_name(f"{photos[0].stem}-{kind}-{n}.dng"), n + 1
    return write_dng(target, pixels, base_ev, kelvin, photos[0], kind == "HDR")      # a panorama no longer has the shape of the lens


# ------------------------------------------------------------------ finding out how photos lie over each other
def _picture(photo: Photo, light: float) -> tuple[np.ndarray, float]:
    """A small grey version with the brightness evened out, and its scale."""
    k = min(1.0, MATCH_EDGE / max(photo.pixels.shape[:2]))
    small = cv2.resize(photo.pixels, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor((colour.encode(np.clip(small * light, 0, 1)) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.createCLAHE(3, (8, 8)).apply(grey), k


def _features(grey: np.ndarray):
    return cv2.SIFT_create(4000, contrastThreshold=0.015).detectAndCompute(grey, None)


def _matches(a, b) -> tuple[np.ndarray, np.ndarray]:
    """Places in one picture and the same places in the other."""
    if a[1] is None or b[1] is None or len(a[0]) < 8 or len(b[0]) < 8:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    pairs = cv2.BFMatcher().knnMatch(a[1], b[1], k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.72 * p[1].distance]
    return (np.float32([a[0][m.queryIdx].pt for m in good]).reshape(-1, 2),
            np.float32([b[0][m.trainIdx].pt for m in good]).reshape(-1, 2))


# ------------------------------------------------------------------ HDR
def hdr(photos: list[Path], progress: Progress | None = None) -> Path:
    """Photos of the same view with different exposures: every part from the photo that recorded it best."""
    if len(photos) < 2:
        raise MergeError("Select at least two photos with different exposures")
    loaded = sorted((load_photo(p, full=True) for p in photos), key=lambda p: float(np.median(p.pixels)))
    if len({p.pixels.shape for p in loaded}) > 1:
        raise MergeError("The photos do not have the same size")
    at = len(loaded) // 2
    middle, clip = loaded[at], 0.9
    known = middle.pixels.copy()                                # what is where: the middle photo, and darker ones where it is burnt out
    total = np.zeros_like(known)
    weights = np.zeros(known.shape[:2], np.float32)
    evs = []
    guide, k = _picture(middle, 2 ** middle.base_ev)
    guide_features = _features(guide)
    for n, photo in enumerate([middle, *loaded[:at][::-1], *loaded[at + 1:]], 1):
        pixels, gain = photo.pixels, 1.0
        if photo is not middle:
            pixels = _aligned(photo, guide_features, k)
            fine = np.minimum(middle.pixels, pixels).min(axis=2) > 0.004
            both = fine & (np.maximum(middle.pixels, pixels).max(axis=2) < clip * 0.8)
            if both.mean() < 0.005:
                raise MergeError(f"{photo.path.name} does not fit the others")
            gain = float(np.median(middle.pixels[both][::50] / pixels[both][::50]))
        evs.append(np.log2(gain))
        weight = (1 - _step(pixels.max(axis=2), clip * 0.8, clip)) / gain + 1e-6                 # more light is less noise
        if photo is not middle:
            burnt = _step(_soft(known.max(axis=2)), clip * 0.7, clip * 0.95) if gain > 1 else 0
            level = _soft(known.mean(axis=2))
            gap = np.abs(_soft(pixels.mean(axis=2)) * gain - level) / (level + 0.003)
            weight *= 1 - (1 - burnt) * _step(gap, 0.15, 0.4)                                    # something moved there
            if gain > 1:
                known += (pixels * gain - known) * burnt[..., None]
        total += pixels * (weight * gain)[..., None]
        weights += weight
        if progress:
            progress(n, len(loaded))
    if max(evs) - min(evs) < 0.5:
        raise MergeError("These photos have the same exposure; for HDR take one darker and one brighter")
    return _save(photos, total / weights[..., None], middle.base_ev, middle.kelvin, "HDR")


def _soft(v: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(v, (0, 0), 3)


def _aligned(photo: Photo, guide_features, k: float) -> np.ndarray:
    grey, _ = _picture(photo, 0.25 / max(1e-4, float(np.median(photo.pixels))))
    here, there = _matches(_features(grey), guide_features)
    if len(here) < 12:
        return photo.pixels                                  # nothing to hold on to: trust the tripod
    m, inside = cv2.findHomography(here / k, there / k, cv2.RANSAC, 3 / k)
    h, w = photo.pixels.shape[:2]
    if m is None or inside.sum() < 12 or np.abs(m / m[2, 2] - np.eye(3))[:2, 2].max() > 0.2 * max(w, h):
        return photo.pixels
    return np.maximum(cv2.warpPerspective(photo.pixels, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0)


# ------------------------------------------------------------------ panorama
def panorama(photos: list[Path], progress: Progress | None = None) -> Path:
    """Photos that overlap, side by side or in rows, on the inside of a cylinder or sphere."""
    if len(photos) < 2:
        raise MergeError("Select at least two photos that overlap")
    steps = 2 * len(photos) + 1
    tell = progress or (lambda *_: None)
    loaded = []
    for n, p in enumerate(photos, 1):
        photo = load_photo(p, full=True)
        photo.pixels, photo._clean = photo.clean(complete({})), None                 # without the distortion of the lens
        loaded.append(photo)
        tell(n, steps)
    cameras, k = _cameras(loaded)
    focal = float(np.median([c.focal for c in cameras]))
    sizes = [(p.pixels.shape[1], p.pixels.shape[0]) for p in loaded]
    views = [(_scaled(c, 1 / k), c.R.astype(np.float32)) for c in cameras]

    def placed(shrink: float) -> tuple[cv2.PyRotationWarper, list[np.ndarray], list[tuple[int, int, int, int]]]:
        warper = cv2.PyRotationWarper("spherical", focal / k * shrink)
        lenses = [_smaller(m, shrink) for m, _ in views]
        rois = [warper.warpRoi((round(w * shrink), round(h * shrink)), m, r) for (w, h), m, (_, r) in zip(sizes, lenses, views)]
        return warper, lenses, rois

    def extent(rois) -> tuple[int, int, int, int]:
        x0, y0 = min(r[0] for r in rois), min(r[1] for r in rois)
        return x0, y0, max(r[0] + r[2] for r in rois) - x0, max(r[1] + r[3] for r in rois) - y0

    warper, lenses, rois = placed(1.0)
    *_, wide, high = extent(rois)
    if wide * high > LARGEST:
        shrink = (LARGEST / (wide * high)) ** 0.5
        warper, lenses, rois = placed(shrink)
    else:
        shrink = 1.0
    left, top, wide, high = extent(rois)
    if max(wide, high) > 32000:
        raise MergeError("This panorama is too large")
    out, weights = np.zeros((high, wide, 3), np.float32), np.zeros((high, wide), np.float32)
    for n, (photo, lens, (_, turn)) in enumerate(zip(loaded, lenses, views), 1):
        pixels = photo.pixels if shrink == 1 else cv2.resize(photo.pixels, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        h, w = pixels.shape[:2]
        x, y = np.abs(np.linspace(-1, 1, w, dtype=np.float32)), np.abs(np.linspace(-1, 1, h, dtype=np.float32))
        inside = np.minimum(1 - x[None], 1 - y[:, None]) + 1e-4                       # most weight in the middle of each photo
        corner, new = warper.warp(pixels, lens, turn, cv2.INTER_CUBIC, cv2.BORDER_REFLECT)
        _, near = warper.warp(inside, lens, turn, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)
        place = np.s_[corner[1] - top:corner[1] - top + new.shape[0], corner[0] - left:corner[0] - left + new.shape[1]]
        old, have = out[place], weights[place]
        both = (have > 0) & (near > 0.02) & (old.max(axis=2) < 0.9) & (new.max(axis=2) < 0.9) & (new.min(axis=2) > 0.002)
        if both.sum() > 200:
            new = new * float(np.median(old[both][::20].mean(axis=1) / new[both][::20].mean(axis=1)))        # another exposure
        # A narrow seam halfway the overlap: wide blending would show everything that moved twice.
        share = _step(near - have, -0.04, 0.04) * (near > 0)
        share[have == 0] = near[have == 0] > 0
        out[place] = old + (np.maximum(new, 0) - old) * share[..., None]
        weights[place] = np.maximum(have, near)
        photo.pixels = photo.pixels[:1]                                             # hundreds of megabytes
        tell(len(photos) + n, steps)
    x0, y0, x1, y1 = _largest_box(weights > 0)
    tell(steps, steps)
    return _save(photos, out[y0:y1, x0:x1], loaded[0].base_ev, loaded[0].kelvin, "Pano")


def _smaller(lens: np.ndarray, k: float) -> np.ndarray:
    return (np.diag([k, k, 1]) @ lens).astype(np.float32)


def _scaled(camera, k: float) -> np.ndarray:
    return _smaller(camera.K(), k)


def _cameras(loaded: list[Photo]):
    """Where every photo was pointing, from the things that are in more than one of them."""
    d = cv2.detail
    k = min(1.0, MATCH_EDGE / max(max(p.pixels.shape[:2]) for p in loaded))
    pictures = []
    for p in loaded:
        small = cv2.resize(p.pixels, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        pictures.append((colour.encode(np.clip(small * 2 ** p.base_ev, 0, 1)) * 255).astype(np.uint8))
    finder = cv2.SIFT_create(3000, contrastThreshold=0.015)
    features = [d.computeImageFeatures2(finder, p) for p in pictures]
    matcher = d.BestOf2NearestMatcher_create(False, 0.6)
    pairs = matcher.apply2(features)
    matcher.collectGarbage()
    for m in pairs:                                          # OpenCV takes a perfect match for the same photo twice
        if not m.confidence and m.num_inliers > 50:
            m.confidence = 3.0
    if len(d.leaveBiggestComponent(features, pairs, 0.8)) < len(loaded):
        raise MergeError("Not all of these photos overlap enough")
    ok, cameras = d.HomographyBasedEstimator().apply(features, pairs, None)
    if not ok:
        raise MergeError("It is not clear how these photos fit together")
    for c in cameras:
        c.R = c.R.astype(np.float32)
    adjuster = d.BundleAdjusterRay()
    adjuster.setConfThresh(0.8)
    ok, cameras = adjuster.apply(features, pairs, cameras)
    if not ok:
        raise MergeError("It is not clear how these photos fit together")
    turns = d.waveCorrect([c.R for c in cameras], d.WAVE_CORRECT_AUTO)
    for c, r in zip(cameras, turns):
        c.R = r
    return cameras, k


def _largest_box(filled: np.ndarray) -> tuple[int, int, int, int]:
    """The largest upright rectangle without empty corners."""
    k = max(1, max(filled.shape) // 400)
    h, w = filled.shape[0] // k, filled.shape[1] // k
    small = filled[:h * k, :w * k].reshape(h, k, w, k).all(axis=(1, 3))
    best, box, heights = 0, (0, 0, w, h), np.zeros(w + 1, int)
    for y in range(h):
        heights[:w] = np.where(small[y], heights[:w] + 1, 0)
        stack: list[int] = []
        for x in range(w + 1):
            while stack and heights[stack[-1]] >= heights[x]:
                high = heights[stack.pop()]
                left = stack[-1] + 1 if stack else 0
                if high * (x - left) > best:
                    best, box = high * (x - left), (left, y - high + 1, x, y + 1)
            stack.append(x)
    return tuple(int(v) * k for v in box)
