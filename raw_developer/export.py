"""Developing at full resolution and writing the JPEG."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import colour, metadata, pipeline, sidecar
from .loader import load_photo
from .params import Settings
from .store import ExportOptions

SHARPEN = {"off": 0.0, "standard": 0.35, "strong": 0.7}


def develop(path: Path, s: Settings, space: str = "sRGB") -> np.ndarray:
    """The finished picture at full resolution, 8-bit RGB."""
    photo = load_photo(path, full=True)
    pixels = pipeline.geometry(photo, s)
    kelvin, base_ev = photo.kelvin, photo.base_ev
    frame = pipeline.Frame((pixels.shape[1], pixels.shape[0]), photo=photo.full_size)
    del photo                                   # hundreds of megabytes
    return pipeline.render(pixels, s, kelvin, base_ev, frame, space)


def _finish(rgb: np.ndarray, o: ExportOptions) -> Image.Image:
    h, w = rgb.shape[:2]
    if o.long_edge and o.long_edge < max(h, w):
        k = o.long_edge / max(h, w)
        rgb = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    amount = SHARPEN.get(o.sharpen, 0)
    if amount:
        rgb = cv2.addWeighted(rgb, 1 + amount, cv2.GaussianBlur(rgb, (0, 0), 0.7), -amount, 0)
    img = Image.fromarray(rgb)
    if o.watermark.strip():
        size = max(14, max(img.size) // 60)
        draw, at = ImageDraw.Draw(img, "RGBA"), (img.width - size, img.height - size)
        draw.text(at, o.watermark.strip(), font=_font(size), anchor="rs", fill=(255, 255, 255, 200),
                  stroke_width=max(1, size // 14), stroke_fill=(0, 0, 0, 90))
    return img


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


def _free(target: Path) -> Path:
    """Never overwrite: photo.jpg, photo-2.jpg, photo-3.jpg..."""
    n, candidate = 2, target
    while candidate.exists():
        candidate, n = target.with_name(f"{target.stem}-{n}{target.suffix}"), n + 1
    return candidate


def export(path: Path, s: Settings, o: ExportOptions) -> Path:
    img = _finish(develop(path, s, o.space), o)
    folder = Path(o.folder) if o.folder else path.parent / "JPEG"
    folder.mkdir(parents=True, exist_ok=True)
    extra = {}
    if o.metadata:
        extra = {"exif": metadata.for_export(path, o.location), "xmp": sidecar.packet(sidecar.read(path))}
    target = _free(folder / f"{file_name(path, o.name)}.jpg")
    part = target.with_suffix(".part")
    img.save(part, "JPEG", quality=o.quality, subsampling=0 if o.quality >= 90 else 2, optimize=True,
             icc_profile=colour.icc_profile(o.space), **extra)
    part.rename(target)
    return target
