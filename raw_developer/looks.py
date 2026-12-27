"""Looks: the built-in filters and the LUTs you import. Both are 3D colour tables with an adjustable strength."""
from __future__ import annotations

import json
import lzma
import re
import shutil
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import colour, pipeline
from .params import Settings, complete

GRID = 33
MAX_GRID = 64
FILM_GRID = 21
FILMS = Path(__file__).parent / "models" / "films.xz"
LUT_FILES = {".cube", ".png", ".tif", ".tiff"}         # .cube, or a HaldCLUT picture

# A filter is an ordinary set of colour adjustments, baked into a table.
FILTERS: dict[str, Settings] = {
    "Vivid": {"vibrance": 35, "saturation": 6, "curve": [[0, 0], [0.25, 0.21], [0.75, 0.80], [1, 1]]},
    "Clear sky": {"sat_blue": 22, "lum_blue": -22, "hue_blue": -6, "sat_aqua": 12, "vibrance": 10},
    "Warm film": {"grade_shadows_hue": 200, "grade_shadows_sat": 10, "grade_highlights_hue": 42, "grade_highlights_sat": 20,
                  "saturation": -8, "curve": [[0, 0.045], [0.25, 0.25], [0.75, 0.78], [1, 0.97]]},
    "Cool film": {"grade_shadows_hue": 215, "grade_shadows_sat": 20, "grade_highlights_hue": 190, "grade_highlights_sat": 8,
                  "saturation": -12, "curve": [[0, 0.04], [0.25, 0.24], [0.75, 0.77], [1, 0.98]]},
    "Teal & orange": {"grade_shadows_hue": 190, "grade_shadows_sat": 28, "grade_highlights_hue": 32, "grade_highlights_sat": 24,
                      "sat_green": -25, "sat_magenta": -20, "curve": [[0, 0], [0.25, 0.22], [0.75, 0.78], [1, 1]]},
    "Golden hour": {"grade_midtones_hue": 38, "grade_midtones_sat": 16, "grade_highlights_hue": 45,
                    "grade_highlights_sat": 26, "vibrance": 12},
    "Matte": {"saturation": -14, "curve": [[0, 0.09], [0.2, 0.22], [0.75, 0.75], [1, 0.95]]},
    "Bleach bypass": {"saturation": -48, "curve": [[0, 0], [0.25, 0.17], [0.7, 0.78], [1, 1]]},
    "Mono": {"bw": True, "curve": [[0, 0], [0.25, 0.22], [0.75, 0.79], [1, 1]]},
    "Mono dramatic": {"bw": True, "lum_blue": -65, "lum_aqua": -35, "lum_red": 15, "lum_orange": 15,
                      "curve": [[0, 0], [0.25, 0.15], [0.7, 0.8], [1, 1]]},
    "Sepia": {"bw": True, "grade_shadows_hue": 28, "grade_shadows_sat": 26, "grade_midtones_hue": 34,
              "grade_midtones_sat": 30, "grade_highlights_hue": 42, "grade_highlights_sat": 22,
              "curve": [[0, 0.03], [0.5, 0.51], [1, 0.97]]},
}


# Log video: colour space, light above which the logarithm starts, a, b, c, d of  c * log10(a * light + b) + d,
# and slope and offset of the straight part below it. All as published by the makers.
LOGS = {
    "S-Log3": ("S-Gamut3.Cine", 0.01125, 1 / 0.19, 0.01 / 0.19, 261.5 / 1023, 420 / 1023, 76.2102946929 / 0.01125 / 1023, 95 / 1023),
    "V-Log": ("V-Gamut", 0.01, 1, 0.00873, 0.241514, 0.598206, 5.6, 0.125),
    "C-Log3": ("Cinema Gamut", 0.0126, 14.98325 / 0.9, 1, 0.36726845, 0.12240537, 1.9754798 / 0.9, 0.12512219),
    "LogC3": ("ARRI Wide Gamut 3", 0.010591, 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809),
    "F-Log": ("Rec2020", 0.00089, 0.555556, 0.009468, 0.344676, 0.790453, 8.735631, 0.092864),
    "F-Log2": ("Rec2020", 0.000889, 5.555556, 0.064829, 0.245281, 0.384316, 8.799461, 0.092864),
    "D-Log": ("D-Gamut", 0.0078, 0.9892, 0.0108, 0.256663, 0.584555, 6.025, 0.0929),
}
LOG_NAMES = {"S-Log3": r"s-?log-?3|sgamut3", "V-Log": r"\bv-?log\b|v-?gamut", "C-Log3": r"c-?log-?3|canon-?log-?3", "F-Log2": r"f-?log-?2",
             "F-Log": r"\bf-?log\b", "D-Log": r"d-?log(?!-?m)|d-?gamut", "LogC3": r"log-?c|arri|alexa"}


class LutError(Exception):
    pass


def lut_dir() -> Path:
    from .store import data_dir
    folder = data_dir() / "luts"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def imported() -> list[str]:
    return sorted((p.name for p in lut_dir().iterdir() if p.suffix.lower() in LUT_FILES), key=str.lower)


def _made_for() -> dict[str, str]:
    try:
        return dict(json.loads((lut_dir() / "made-for.json").read_text("utf-8")))
    except (OSError, ValueError):
        return {}


def made_for(name: str) -> str:
    """The kind of log video an imported LUT expects; "" = ordinary pictures."""
    return _made_for().get(name, "")


def set_made_for(name: str, log: str) -> None:
    (lut_dir() / "made-for.json").write_text(json.dumps(_made_for() | {name: log}, indent=1), "utf-8")
    table.cache_clear()


def _guess(source: Path) -> str:
    """From the file name, or else the title in the file. "Rec709 to S-Log3" is the other way round."""
    texts = [source.stem]
    if source.suffix.lower() == ".cube":
        with open(source, encoding="utf-8", errors="replace") as f:
            texts += re.findall(r'(?m)^(?:TITLE|#)(.*)', f.read(2000))
    for text in texts:
        words = re.sub(r"[\s_.]+", "-", text.lower())
        for log, pattern in LOG_NAMES.items():
            if re.search(pattern, words) and not re.search(rf"to-?({pattern})", words):
                return log
    return ""


def add_lut(source: Path) -> str:
    """Check a LUT file and copy it into the app's own folder."""
    read_lut(source)
    target, n = lut_dir() / source.name, 2
    while target.exists() and target.read_bytes() != source.read_bytes():
        target, n = target.with_name(f"{source.stem} {n}{source.suffix}"), n + 1
    if not target.exists():
        shutil.copyfile(source, target)
        set_made_for(target.name, _guess(source))
    return target.name


def remove_lut(name: str) -> None:
    (lut_dir() / Path(name).name).unlink(missing_ok=True)
    table.cache_clear()


def title(look: str) -> str:
    return Path(look[4:]).stem if look.startswith("lut:") else look.removeprefix("film:")


@lru_cache(maxsize=1)
def _films() -> tuple[dict[str, list[str]], dict[str, np.ndarray]]:
    """The film simulations that come with the app: names per group, and their tables (see tools/build_film_looks.py)."""
    head, data = lzma.decompress(FILMS.read_bytes()).split(b"\n", 1)
    groups = json.loads(head)
    steps = np.frombuffer(data, np.uint8).reshape(-1, 3, FILM_GRID, FILM_GRID, FILM_GRID)
    tables = np.cumsum(steps, axis=4, dtype=np.uint8).transpose(0, 2, 3, 4, 1)
    return groups, dict(zip((n for names in groups.values() for n in names), tables))


def groups() -> dict[str, list[str]]:
    """Every look there is, by kind."""
    films = {group: [f"film:{n}" for n in names] for group, names in _films()[0].items()}
    return {"Basic": list(FILTERS), **films, "Your LUTs": [f"lut:{n}" for n in imported()]}


@lru_cache(maxsize=24)
def table(look: str) -> np.ndarray | None:
    """Colour table [red, green, blue] -> rgb of "Vivid" or "lut:Film.cube"; None when it no longer exists."""
    if look in FILTERS:
        return _bake(FILTERS[look])
    if look.startswith("film:"):
        film = _films()[1].get(look[5:])
        return None if film is None else film.astype(np.float32) / 255
    if look.startswith("lut:"):
        try:
            name = Path(look[4:]).name
            lut, log = read_lut(lut_dir() / name), made_for(name)
            return _for_pictures(lut, log) if log in LOGS else lut
        except (LutError, OSError):
            return None
    return None


def _for_pictures(lut: np.ndarray, log: str) -> np.ndarray:
    """Turn a table for log video into one for finished pictures, by making log video of every colour first."""
    space, start, a, b, c, d, slope, offset = LOGS[log]
    seen = colour.decode_srgb(_identity(MAX_GRID))
    light = seen / (1 - 0.83 * seen ** 2)                 # white becomes five stops above grey again, as in the scene
    light = light @ (np.linalg.inv(colour.rgb_to_xyz(space)) @ colour.rgb_to_xyz("sRGB")).T
    video = np.where(light > start, c * np.log10(np.maximum(a * light + b, 1e-6)) + d, slope * light + offset)
    return sample(lut, video).astype(np.float32)


def lattice(axis: np.ndarray) -> np.ndarray:
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)


def _identity(n: int) -> np.ndarray:
    return lattice(np.linspace(0, 1, n, dtype=np.float32))


def _bake(partial: Settings) -> np.ndarray:
    lattice = _identity(GRID).reshape(GRID, GRID * GRID, 3)
    curve = pipeline.curve_values(partial.get("curve"), lattice.astype(float)).astype(np.float32)
    out = pipeline.adjust_colour(np.ascontiguousarray(curve), complete(partial), colour.LUMA["sRGB"])
    return np.clip(out, 0, 1).reshape(GRID, GRID, GRID, 3).astype(np.float32)


# ------------------------------------------------------------------ reading files
def read_lut(path: Path, full: bool = False) -> np.ndarray:
    try:
        lut = _read_cube(path) if path.suffix.lower() == ".cube" else _read_hald(path)
    except (ValueError, IndexError, OSError) as exc:
        raise LutError(f"{path.name} is not a LUT this app can read ({exc})") from exc
    if not np.isfinite(lut).all():
        raise LutError(f"{path.name} contains invalid numbers")
    if len(lut) > MAX_GRID and not full:
        lut = sample(lut, _identity(MAX_GRID))
    return np.clip(lut, 0, 1).astype(np.float32)


def _read_cube(path: Path) -> np.ndarray:
    size, is_3d, rows = 0, True, []
    lo, hi = np.zeros(3), np.ones(3)
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        words = line.split("#")[0].split()
        if not words:
            continue
        key = words[0].upper()
        if key in ("LUT_3D_SIZE", "LUT_1D_SIZE"):
            size, is_3d = int(words[1]), key == "LUT_3D_SIZE"
            if not 2 <= size <= (256 if is_3d else 65536):
                raise ValueError(f"unsupported size {size}")
        elif key == "DOMAIN_MIN":
            lo = np.array(words[1:4], dtype=float)
        elif key == "DOMAIN_MAX":
            hi = np.array(words[1:4], dtype=float)
        elif key[0] in "0123456789+-.":
            rows.append([float(w) for w in words[:3]])
    if not size or len(rows) != (size**3 if is_3d else size):
        raise ValueError(f"expected size {size}, found {len(rows)} colours")
    data = np.array(rows, dtype=np.float32)
    grid = np.clip((_identity(GRID) - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    if not is_3d:
        axis = np.linspace(0, 1, size)
        return np.stack([np.interp(grid[..., c], axis, data[:, c]) for c in range(3)], axis=-1)
    lut = data.reshape(size, size, size, 3).transpose(2, 1, 0, 3)          # in the file red changes fastest
    return lut if (lo == 0).all() and (hi == 1).all() else sample(lut, grid)


def _read_hald(path: Path) -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    level = round(img.shape[0] ** (1 / 3))
    if img.shape[0] != img.shape[1] or level**3 != img.shape[0] or level < 2:
        raise ValueError("not a HaldCLUT picture")
    n = level * level
    return img.reshape(n, n, n, 3).transpose(2, 1, 0, 3)


# ------------------------------------------------------------------ applying
def sample(lut: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Trilinear lookup for a handful of colours."""
    n = len(lut)
    p = np.clip(rgb, 0, 1) * (n - 1)
    i = np.minimum(p.astype(int), n - 2)
    f = p - i
    out = 0
    for corner in range(8):
        d = np.array([corner >> 2 & 1, corner >> 1 & 1, corner & 1])
        weight = np.prod(np.where(d, f, 1 - f), axis=-1, keepdims=True)
        out = out + weight * lut[i[..., 0] + d[0], i[..., 1] + d[1], i[..., 2] + d[2]]
    return out


def apply(img: np.ndarray, look: str | None, amount: float) -> np.ndarray:
    """Trilinear lookup for a picture: OpenCV interpolates red and green, the two nearest blue slices are blended."""
    lut = table(look) if look and amount else None
    if lut is None:
        return img
    n = len(lut)
    sheet = lut.transpose(0, 2, 1, 3).reshape(n, n * n, 3)            # rows: red, columns: blue slices of green
    p = np.clip(img, 0, 1) * (n - 1)
    r, g, b = cv2.split(p)
    low = np.minimum(np.floor(b), n - 2)
    part = (b - low)[..., None]
    out = cv2.remap(sheet, low * n + g, r, cv2.INTER_LINEAR) * (1 - part)
    out += cv2.remap(sheet, (low + 1) * n + g, r, cv2.INTER_LINEAR) * part
    return img + (out - img) * (amount / 100)
