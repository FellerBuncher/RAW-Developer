"""Copying camera data (EXIF) from the RAW file into the JPEG."""
from __future__ import annotations

import io
import struct
from pathlib import Path

import rawpy
from PIL import Image

from . import nikon
from .lens import Optics

EXIF_IFD, GPS_IFD = 0x8769, 0x8825
MAIN = {0x010E, 0x010F, 0x0110, 0x0132, 0x013B, 0x8298}      # description, make, model, date, artist, copyright
MERGED = "RAW Developer merge"      # in the Software tag of the files merge.py makes
SKIP = {0x927C, 0xA005, 0xA002, 0xA003, 0xA001, 0x9286}      # maker note, interoperability, size, colour space, comment


def _tiff(data: bytes) -> Image.Exif:
    exif = Image.Exif()
    # Olympus and Panasonic use their own magic number for what is otherwise plain TIFF.
    header = {b"II": b"II*\0", b"MM": b"MM\0*"}.get(data[:2])
    exif.load(b"Exif\0\0" + (header + data[4:] if header else data))
    return exif


def _cr3(data: bytes) -> tuple[Image.Exif, dict, dict]:
    """Canon CR3 keeps separate small TIFF blocks: CMT1 = main, CMT2 = exposure, CMT4 = GPS."""
    blocks = {}
    for name in (b"CMT1", b"CMT2", b"CMT4"):
        at = data.find(name)
        if at >= 4:
            size = struct.unpack(">I", data[at - 4:at])[0]
            blocks[name] = dict(_tiff(data[at + 4:at - 4 + size]))
    main = Image.Exif()
    main.update(blocks.get(b"CMT1", {}))
    return main, blocks.get(b"CMT2", {}), blocks.get(b"CMT4", {})


def _source(path: Path) -> tuple[Image.Exif, dict, dict]:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
        with Image.open(path) as img:
            exif = img.getexif()
            return exif, dict(exif.get_ifd(EXIF_IFD)), dict(exif.get_ifd(GPS_IFD))
    with open(path, "rb") as f:
        data = f.read(4 << 20)                      # the headers are at the front
    if data[4:8] == b"ftyp":
        return _cr3(data)
    if data[:2] in (b"II", b"MM"):
        exif = _tiff(data)
    else:                                           # Fujifilm and others: the embedded JPEG has it
        with rawpy.imread(str(path)) as raw:
            exif = Image.open(io.BytesIO(raw.extract_thumb().data)).getexif()
    return exif, dict(exif.get_ifd(EXIF_IFD)), dict(exif.get_ifd(GPS_IFD))


def read(path: Path) -> tuple[Image.Exif, dict, dict]:
    """Main, exposure and GPS tags; empty when the file has none we can read."""
    try:
        return _source(path)
    except Exception:
        return Image.Exif(), {}, {}


def _lens(main, d: dict) -> str:
    """Name of the lens. Nikon SLRs only write the likes of "24.0-70.0 mm f/2.8" where the name belongs."""
    name = str(d.get(0xA434) or "").strip("\0 ")
    if str(main.get(0x010F, "")).lower().startswith("nikon") and (not name or name[0].isdigit()):
        name = nikon.lens_name(d.get(0x927C) or b"", str(main.get(0x0110, "")).strip("\0 ")) or name
    return name


def optics(path: Path, raw: rawpy.RawPy) -> Optics:
    """Camera and lens for the lens correction; LibRaw fills in what the EXIF does not say."""
    main, d, _ = read(path)
    maker, camera = (str(main.get(tag) or "").strip("\0 ") for tag in (0x010F, 0x0110))
    return Optics(maker, camera, _lens(main, d) or raw.lens.model.strip("\0 "),
                  float(d.get(0x920A) or raw.other.focal_length or 0), float(d.get(0x829D) or raw.other.aperture or 0))


def _canon_af(path: Path) -> tuple[int, ...] | None:
    """Canon's own block about the autofocus, as 16-bit numbers."""
    with open(path, "rb") as f:
        data = f.read(4 << 20)
    cr3 = data[4:8] == b"ftyp"
    if cr3:                                         # there the maker note is a small TIFF of its own
        data = data[data.index(b"CMT3") + 4:]
    end = "<" if data[:2] == b"II" else ">"
    number = lambda at: struct.unpack_from(end + "I", data, at)[0]

    def table(at: int) -> dict[int, int]:
        """Where the value of each tag is."""
        count = struct.unpack_from(end + "H", data, at)[0]
        return {struct.unpack_from(end + "H", data, at + 2 + 12 * i)[0]: at + 10 + 12 * i for i in range(count)}
    note = table(number(4))
    if not cr3:
        note = table(number(table(number(note[EXIF_IFD]))[0x927C]))
    at = note.get(0x26)
    return struct.unpack_from(f"{end}{number(at - 4)}h", data, number(at)) if at else None


def _canon_points(path: Path) -> list[list[float]]:
    d = _canon_af(path)
    n, wide, high = d[2], d[6] & 0xFFFF, d[7] & 0xFFFF
    sizes_x, sizes_y, xs, ys = (d[8 + i * n:8 + (i + 1) * n] for i in range(4))
    bits = d[8 + 4 * n:8 + 4 * n + (n + 15) // 16]
    return [[0.5 + xs[i] / wide, 0.5 - ys[i] / high, sizes_x[i] / wide, sizes_y[i] / high]
            for i in range(n) if bits[i // 16] >> (i % 16) & 1]


def focus_points(path: Path, flip: int = 0) -> list[list[float]]:
    """Where the camera focused: centre, width and height in fractions of the photo. Canon and Nikon only, otherwise empty."""
    try:
        points = nikon.focus_points(read(path)[1][0x927C]) if path.suffix.lower() in (".nef", ".nrw") else _canon_points(path)
    except Exception:
        return []
    turned = {3: lambda x, y, w, h: [1 - x, 1 - y, w, h], 5: lambda x, y, w, h: [y, 1 - x, h, w],
              6: lambda x, y, w, h: [1 - y, x, h, w]}.get(flip)
    return [turned(*p) for p in points] if turned else points


def merged(path: Path) -> tuple[float, float] | None:
    """Brightness and colour temperature that belong to a photo we merged ourselves; None for any other."""
    main, _, _ = read(path)
    software = str(main.get(0x0131, "")).strip("\0 ")
    return (float(main.get(0xC62A) or 0), float(software.split()[-1])) if software.startswith(MERGED) else None


def for_export(path: Path, location: bool = False) -> Image.Exif:
    """EXIF for the exported picture; empty when the file has none we can read."""
    out = Image.Exif()
    main, details, gps = read(path)
    for tag in MAIN:
        if main.get(tag) not in (None, ""):
            out[tag] = main[tag]
    out[0x0131] = "RAW Developer"
    out.get_ifd(EXIF_IFD).update({k: v for k, v in details.items() if k not in SKIP and v not in (None, "", b"")})
    if location and gps:
        out.get_ifd(GPS_IFD).update(gps)
    return out


def summary(path: Path) -> dict[str, str]:
    """Camera, lens and exposure in words, for the info line."""
    main, d, _ = read(path)
    shutter = float(d.get(0x829A) or 0)
    return {k: v for k, v in {
        "camera": str(main.get(0x0110, "")).strip("\0 "),
        "lens": _lens(main, d),
        "focal": f"{float(d[0x920A]):.0f} mm" if d.get(0x920A) else "",
        "aperture": f"f/{float(d[0x829D]):.1f}" if d.get(0x829D) else "",
        "shutter": (f"1/{1 / shutter:.0f} s" if shutter < 0.4 else f"{shutter:g} s") if shutter else "",
        "iso": f"ISO {d[0x8827][0] if isinstance(d.get(0x8827), tuple) else d[0x8827]}" if d.get(0x8827) else "",
        "date": str(d.get(0x9003) or main.get(0x0132, "")).strip("\0 "),
    }.items() if v}
