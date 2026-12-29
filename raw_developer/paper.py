"""Print preview: how the colours of a photo come out on paper, with the ICC profile of a print shop or a typical paper."""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

from . import colour

# lightness of the paper and of the deepest black on it (CIE Lab), tint of the paper, how much colour it can hold
PAPERS = {"Glossy photo paper": (96, 4, (0, -1), 72), "Matte paper": (95, 17, (0, 1), 54), "Canvas": (93, 14, (0, 4), 58),
          "Newspaper": (82, 32, (0, 6), 34)}


def preview(rgb: np.ndarray, paper: str) -> np.ndarray:
    """An sRGB picture as it looks printed: a name from PAPERS, or the path of an ICC profile."""
    if paper not in PAPERS:
        image = Image.fromarray(rgb)
        return np.asarray(ImageCms.applyTransform(image, _transform(paper, Path(paper).stat().st_mtime)))
    white, black, tint, most = PAPERS[paper]
    lab = colour.to_lab(rgb.astype(np.float32) / 255)
    light, a, b = cv2.split(lab)
    chroma = np.hypot(a, b)
    keep = most * np.tanh(chroma / most) / np.maximum(chroma, 1e-3)              # strong colours give way, soft ones stay
    share = light / 100
    out = cv2.merge([black + share * (white - black), a * keep + tint[0], b * keep + tint[1] * share])
    return (np.clip(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_Lab2RGB), 0, 1) * 255 + 0.5).astype(np.uint8)


@lru_cache(maxsize=4)
def _transform(path: str, _changed: float):
    screen = ImageCms.ImageCmsProfile(io.BytesIO(colour.icc_profile("sRGB")))
    return ImageCms.buildProofTransform(screen, screen, ImageCms.getOpenProfile(path), "RGB", "RGB",
                                        ImageCms.Intent.ABSOLUTE_COLORIMETRIC, ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                        ImageCms.Flags.SOFTPROOFING)


def check(path: str) -> str:
    """The name of a profile; an error if it is not one we can use for a print preview."""
    try:
        _transform(path, Path(path).stat().st_mtime)
        return ImageCms.getProfileDescription(ImageCms.getOpenProfile(path)).strip() or Path(path).stem
    except (ImageCms.PyCMSError, OSError) as exc:
        raise ValueError(f"{Path(path).name} is not a printer profile this app can read") from exc
