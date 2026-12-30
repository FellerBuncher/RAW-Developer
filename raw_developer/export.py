"""Developing at full resolution and writing the JPEG or the 16-bit TIFF."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import colour, metadata, pipeline, restore, safe, sidecar, tiff
from .loader import load_photo
from .params import Settings
from .store import ExportOptions

SHARPEN = {"off": 0.0, "standard": 0.35, "strong": 0.7}


def develop(path: Path, s: Settings, space: str = "sRGB", deep: bool = False) -> np.ndarray:
    """The finished picture at full resolution, 8 or 16-bit RGB."""
    photo = load_photo(path, full=True)
    if s["noise_ai"]:
        restore.prepare(photo)
    pixels = pipeline.geometry(photo, s)
    kelvin, base_ev = photo.kelvin, photo.base_ev
    frame = pipeline.Frame((pixels.shape[1], pixels.shape[0]), photo=photo.full_size)
    del photo                                   # hundreds of megabytes
    return pipeline.render(pixels, s, kelvin, base_ev, frame, space, deep)


def _finish(rgb: np.ndarray, o: ExportOptions) -> np.ndarray:
    if o.enlarge and not 0 < o.long_edge <= max(rgb.shape):
        rgb = restore.enlarge(rgb)
    h, w = rgb.shape[:2]
    if o.long_edge and o.long_edge < max(h, w):
        k = o.long_edge / max(h, w)
        rgb = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    amount = SHARPEN.get(o.sharpen, 0)
    if amount:
        rgb = cv2.addWeighted(rgb, 1 + amount, cv2.GaussianBlur(rgb, (0, 0), 0.7), -amount, 0)
    if o.watermark.strip():
        h, w = rgb.shape[:2]
        size = max(14, max(h, w) // 60)
        layer = Image.new("RGBA", (w, min(h, 3 * size)))              # along the bottom
        ImageDraw.Draw(layer).text((w - size, layer.height - size), o.watermark.strip(), font=_font(size), anchor="rs",
                                   fill=(255, 255, 255, 200), stroke_width=max(1, size // 14), stroke_fill=(0, 0, 0, 90))
        ink, top = np.asarray(layer, np.float32) / 255, np.iinfo(rgb.dtype).max
        old = rgb[-layer.height:]
        rgb[-layer.height:] = old + (ink[..., :3] * top - old) * ink[..., 3:]
    return rgb


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def file_name(path: Path, pattern: str) -> str:
    """{name}, {date} (2026-06-28) and {camera} can be used in the pattern."""
    info = metadata.summary(path) if "{date}" in pattern or "{camera}" in pattern else {}
    name = (pattern.replace("{name}", path.stem).replace("{date}", info.get("date", "")[:10].replace(":", "-"))
            .replace("{camera}", info.get("camera", "")))
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or path.stem


def base_folder(o: ExportOptions, root: Path) -> Path:
    """Where the photos of the opened folder ``root`` go."""
    return Path(o.folder) if o.folder else root / o.format


def _folder(path: Path, o: ExportOptions, root: Path | None) -> Path:
    """The folder for this photo: the sub-folders of ``root`` return in the export folder."""
    if o.tree and root and path.is_relative_to(root):
        return base_folder(o, root) / path.parent.relative_to(root)
    return base_folder(o, path.parent)


def _target(path: Path, o: ExportOptions, version: str, root: Path | None, taken: set[Path]) -> Path | None:
    """The file to write; None if it exists and has to stay. Photos of one export (``taken``) never replace each other."""
    name = file_name(path, o.name + (f"-{version}" if version else ""))
    folder, suffix, n = _folder(path, o, root), ".tif" if o.format == "TIFF" else ".jpg", 1
    while True:
        target = folder / f"{name}{f'-{n}' if n > 1 else ''}{suffix}"
        if target not in taken and not (o.existing == "number" and target.exists()):
            break
        n += 1
    return None if o.existing == "skip" and target.exists() else target


def export(path: Path, s: Settings | Callable[[], Settings], o: ExportOptions, version: str = "", root: Path | None = None,
           taken: set[Path] | None = None) -> Path | None:
    """Write the finished photo. ``s`` can also be a function, which is only called if there is something to write.
    ``taken`` remembers what this export wrote. None: the file was there already and had to stay."""
    taken = set() if taken is None else taken
    target = _target(path, o, version, root, taken)
    if target is None:
        taken.add(_target(path, replace(o, existing="replace"), version, root, taken))
        return None
    deep = o.format == "TIFF"
    rgb = _finish(develop(path, s() if callable(s) else s, o.space, deep), o)
    target.parent.mkdir(parents=True, exist_ok=True)
    exif = metadata.for_export(path, o.location) if o.metadata else Image.Exif()
    xmp = sidecar.packet(sidecar.read(path)) if o.metadata else b""
    part = target.with_suffix(".part")
    try:
        _write(part, rgb, o, exif, xmp)
    except OSError:                                            # a full disk
        part.unlink(missing_ok=True)
        raise
    safe.replace(part, target)
    taken.add(target)
    return target


def _write(part: Path, rgb: np.ndarray, o: ExportOptions, exif: Image.Exif, xmp: bytes) -> None:
    icc = colour.icc_profile(o.space)
    if o.format == "TIFF":
        tiff.write(part, rgb, tiff.camera_data(exif) | {34675: (tiff.RAW, icc)} | ({700: (tiff.BYTE, xmp)} if xmp else {}))
    else:
        Image.fromarray(rgb).save(part, "JPEG", quality=o.quality, subsampling=0 if o.quality >= 90 else 2, optimize=True,
                                  icc_profile=icc, **({"exif": exif, "xmp": xmp} if o.metadata else {}))
