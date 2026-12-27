"""Copying camera data (EXIF) from the RAW file into the JPEG."""
from __future__ import annotations

import io
import struct
from pathlib import Path

import rawpy
from PIL import Image

EXIF_IFD, GPS_IFD = 0x8769, 0x8825
MAIN = {0x010E, 0x010F, 0x0110, 0x0132, 0x013B, 0x8298}      # description, make, model, date, artist, copyright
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


def for_export(path: Path, location: bool = False) -> Image.Exif:
    """EXIF for the exported JPEG; empty when the file has none we can read."""
    out = Image.Exif()
    try:
        main, details, gps = _source(path)
    except Exception:  # noqa: BLE001 - missing camera data must never stop an export
        main, details, gps = Image.Exif(), {}, {}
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
    try:
        main, d, _ = _source(path)
    except Exception:  # noqa: BLE001
        return {}
    shutter = float(d.get(0x829A) or 0)
    return {k: v for k, v in {
        "camera": str(main.get(0x0110, "")).strip("\0 "),
        "lens": str(d.get(0xA434, "")).strip("\0 "),
        "focal": f"{float(d[0x920A]):.0f} mm" if d.get(0x920A) else "",
        "aperture": f"f/{float(d[0x829D]):.1f}" if d.get(0x829D) else "",
        "shutter": (f"1/{1 / shutter:.0f} s" if shutter < 0.4 else f"{shutter:g} s") if shutter else "",
        "iso": f"ISO {d[0x8827][0] if isinstance(d.get(0x8827), tuple) else d[0x8827]}" if d.get(0x8827) else "",
        "date": str(d.get(0x9003) or main.get(0x0132, "")).strip("\0 "),
    }.items() if v}
