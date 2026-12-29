"""Finding photos and reading them: the camera's own preview, and linear light from the RAW data."""
from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import rawpy
from PIL import Image, ImageOps

from . import colour, lens, local, metadata
from .params import Settings

RAW_EXTENSIONS = {
    ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf", ".orf", ".ori",
    ".rw2", ".rwl", ".pef", ".dng", ".srw", ".3fr", ".fff", ".iiq", ".x3f", ".erf", ".mef",
    ".mos", ".kdc", ".dcr",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
PROXY_EDGE = 1600         # long edge of the version used for editing on screen
LUMA = np.array([0.2627, 0.6780, 0.0593], dtype=np.float32)       # Rec.2020


class LoadError(Exception):
    pass


@dataclass(eq=False)
class Photo:
    """Linear Rec.2020 light, with 1.0 = the level at which the sensor clips."""
    path: Path
    pixels: np.ndarray                      # float32, H x W x 3
    full_size: tuple[int, int]              # width, height of the full-resolution photo
    kelvin: float = 5200.0                  # white balance the camera chose
    base_ev: float = 0.0                    # brings the RAW to the brightness the camera showed
    is_raw: bool = True
    iso: float = 0.0                        # 0 = unknown
    noise: float = 0.0                      # measured at full resolution, relative to mid-grey
    optics: lens.Optics | None = None       # None: nothing known, or not a RAW file
    focus: list = field(default_factory=list)      # focus points, see metadata.focus_points
    quiet: np.ndarray | None = None         # the same pixels without noise, once restore.prepare has made them
    _clean: tuple | None = None

    @property
    def scale(self) -> float:
        """Pixels here per pixel of the full photo."""
        return max(self.pixels.shape[:2]) / max(self.full_size)

    def clean(self, s: Settings) -> np.ndarray:
        """The pixels with lens errors corrected, objects removed and spots healed; the last result is kept."""
        model = lens.profile(self.optics) if s["lens"] and self.optics else ""
        by_hand, quiet = (s["distortion"], s["lens_light"]), s["noise_ai"] / 100 if self.quiet is not None else 0
        if not (model or any(by_hand) or quiet or s["spots"] or s["removed"]):
            return self.pixels
        key, repairs, kept = (model, by_hand, quiet), (s["removed"], s["spots"]), self._clean
        if kept and kept[0] == key:
            straight = kept[1]
        else:
            pixels = cv2.addWeighted(self.pixels, 1 - quiet, self.quiet, quiet, 0) if quiet else self.pixels
            straight = lens.correct(pixels, self.optics, model, *by_hand) if model or any(by_hand) else pixels
        if kept and kept[0] == key and kept[2] == repairs:
            return kept[3]
        healed = local.heal(local.without(straight, s["removed"]), s["spots"])
        self._clean = key, straight, repairs, healed
        return healed


def find_photos(folder: Path, recursive: bool = False, include_images: bool = False,
                wanted: Callable[[], bool] = lambda: True) -> list[Path]:
    """The photos in a folder. It gives up as soon as they are no longer ``wanted``: a whole disk takes long."""
    exts = RAW_EXTENSIONS | (IMAGE_EXTENSIONS if include_images else set())
    files = []
    for p in folder.rglob("*") if recursive else folder.glob("*"):
        if not wanted():
            return []
        if p.suffix.lower() in exts and p.is_file():
            files.append(p)
    raws = {(p.parent, p.stem.lower()) for p in files if p.suffix.lower() in RAW_EXTENSIONS}
    return sorted(p for p in files if p.suffix.lower() in RAW_EXTENSIONS or (p.parent, p.stem.lower()) not in raws)


def _open_image(source, edge: int | None) -> Image.Image:
    img = Image.open(source)
    if edge:
        img.draft("RGB", (edge, edge))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if edge:
        img.thumbnail((edge, edge), Image.Resampling.BILINEAR, reducing_gap=2)
    return img


FLIPS = {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90, 6: Image.Transpose.ROTATE_270}


def _embedded(raw: rawpy.RawPy, edge: int) -> Image.Image | None:
    try:
        thumb = raw.extract_thumb()
    except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
        return None
    if thumb.format != rawpy.ThumbFormat.JPEG:
        return Image.fromarray(thumb.data).convert("RGB")
    source = Image.open(io.BytesIO(thumb.data))
    has_orientation = source.getexif().get(0x0112, 1) != 1
    img = _open_image(io.BytesIO(thumb.data), edge)
    if not has_orientation and raw.sizes.flip in FLIPS and img.width > img.height:
        img = img.transpose(FLIPS[raw.sizes.flip])      # e.g. Canon CR2: the preview does not say it is rotated
    return img


def load_preview(path: Path, edge: int = 1600) -> Image.Image:
    """The picture as the camera rendered it (fast; for thumbnails and the first look)."""
    try:
        if path.suffix.lower() not in RAW_EXTENSIONS:
            return _open_image(path, edge)
        with rawpy.imread(str(path)) as raw:
            img = _embedded(raw, edge)
            if img is None:
                img = Image.fromarray(raw.postprocess(half_size=True, use_camera_wb=True))
                img.thumbnail((edge, edge))
            return img
    except Exception as exc:
        raise LoadError(f"{path.name}: {exc}") from exc


def load_photo(path: Path, full: bool = False) -> Photo:
    """Decode to linear light; at editing size, or at full resolution."""
    try:
        return _load_raw(path, full) if path.suffix.lower() in RAW_EXTENSIONS else _load_image(path, full)
    except Exception as exc:
        raise LoadError(f"{path.name}: {exc}") from exc


def _shrink(pixels: np.ndarray, full: bool) -> np.ndarray:
    ratio = PROXY_EDGE / max(pixels.shape[:2])
    if full or ratio >= 1:
        return pixels
    size = (round(pixels.shape[1] * ratio), round(pixels.shape[0] * ratio))
    return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)


def _load_image(path: Path, full: bool) -> Photo:
    img = _open_image(path, None)
    size = img.size
    encoded = _shrink(np.asarray(img, dtype=np.float32) / 255, full)
    pixels = cv2.transform(colour.decode_srgb(encoded), colour.SRGB_TO_REC2020)
    return Photo(path, pixels, size, is_raw=False)


def _load_raw(path: Path, full: bool) -> Photo:
    with rawpy.imread(str(path)) as raw:
        width, height = raw.sizes.width, raw.sizes.height            # before decoding: half_size changes them
        full_size = (height, width) if raw.sizes.flip in (5, 6) else (width, height)
        rgb = raw.postprocess(gamma=(1, 1), no_auto_bright=True, output_bps=16, use_camera_wb=True, half_size=not full,
                              output_color=rawpy.ColorSpace.Rec2020, highlight_mode=rawpy.HighlightMode.Blend)
        gains = [g for g in raw.camera_whitebalance[:3] if g > 0] or [1.0]
        kelvin = colour.kelvin_from_camera(raw.camera_whitebalance, raw.rgb_xyz_matrix)
        preview = _embedded(raw, 400)
        iso = float(raw.other.iso_speed or 0)
        optics, focus = metadata.optics(path, raw), metadata.focus_points(path, raw.sizes.flip)
    if full:
        full_size = (rgb.shape[1], rgb.shape[0])
    noise = _noise(rgb)
    # Highlight blending makes LibRaw scale to the strongest white-balance gain; undo that so 1.0 = clipping.
    pixels = _shrink(rgb, full).astype(np.float32)
    pixels *= max(gains) / min(gains) / 65535
    if path.suffix.lower() == ".dng" and (ours := metadata.merged(path)):
        base_ev, kelvin = ours
    else:
        base_ev = _match_brightness(pixels, preview)
    return Photo(path, pixels, full_size, kelvin, base_ev, True, iso, noise, optics, focus)


def _match_brightness(pixels: np.ndarray, preview: Image.Image | None) -> float:
    """Stops between the plain RAW and the camera's own JPEG, so every camera starts at a familiar brightness."""
    if preview is None:
        return 0.7
    shown = colour.decode_srgb(np.asarray(preview.resize((96, 96)), dtype=np.float32) / 255)
    shown = shown @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    linear = cv2.resize(pixels, (96, 96), interpolation=cv2.INTER_AREA) @ LUMA
    usable = (shown > 0.01) & (shown < 0.6) & (linear > 1e-4)
    if usable.sum() < 200:
        return 0.7
    return float(np.clip(np.median(np.log2(shown[usable] / linear[usable])), -0.5, 2.5))


def _noise(rgb: np.ndarray) -> float:
    """Noise as a share of the local brightness: the quietest blocks of the green channel."""
    h, w = rgb.shape[:2]
    y, x = max(0, h // 2 - 512), max(0, w // 2 - 512)
    green = rgb[y:y + 1024, x:x + 1024, 1].astype(np.float32)
    detail = cv2.Laplacian(green, cv2.CV_32F)[1:-1, 1:-1]
    bh, bw = detail.shape[0] // 32, detail.shape[1] // 32
    if not bh or not bw:
        return 0.0
    blocks = np.abs(detail[:bh * 32, :bw * 32]).reshape(bh, 32, bw, 32).mean(axis=(1, 3))
    level = cv2.resize(green, (bw, bh), interpolation=cv2.INTER_AREA)
    return float(np.percentile(blocks / np.maximum(level, 60), 20) / 3.6)      # 3.6: Laplacian of unit noise
