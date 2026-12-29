"""Writing 16-bit RGB in a TIFF, or in a DNG, which is a TIFF with a few more tags."""
from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, TiffImagePlugin

from .metadata import EXIF_IFD, GPS_IFD

BYTE, ASCII, SHORT, LONG, RATIO, RAW, SIGNED = 1, 2, 3, 4, 5, 7, 10
SIZES = {BYTE: 1, ASCII: 1, SHORT: 2, LONG: 4, RATIO: 8, RAW: 1, SIGNED: 8}
STRIP = 273
Value = tuple[int, bytes | Callable[[int], bytes]]          # a function makes a table of its own for a given place in the file


def text(v) -> Value:
    return ASCII, str(v or "").strip("\0 ").encode("ascii", "replace") + b"\0"


def short(*v: int) -> Value:
    return SHORT, struct.pack(f"<{len(v)}H", *v)


def long(*v: int) -> Value:
    return LONG, struct.pack(f"<{len(v)}I", *v)


def ratio(*v: float) -> Value:
    return SIGNED, b"".join(struct.pack("<ii", round(x * 10000), 10000) for x in v)


def camera_data(exif: Image.Exif) -> dict[int, Value]:
    """EXIF as tags for `write`."""
    out = {tag: text(value) for tag, value in exif.items() if tag not in (EXIF_IFD, GPS_IFD)}
    for group in (EXIF_IFD, GPS_IFD):
        if values := exif.get_ifd(group):
            table = TiffImagePlugin.ImageFileDirectory_v2(b"II*\0\x08\0\0\0", group=group)
            for tag, value in values.items():
                table[tag] = value
            out[group] = LONG, table.tobytes
    return out


def write(path: Path, data: np.ndarray, tags: dict[int, Value]) -> Path:
    """The tags come first, so a program finds them without reading the picture."""
    data = np.ascontiguousarray(data, "<u2")
    h, w = data.shape[:2]
    tags = {254: long(0), 256: long(w), 257: long(h), 258: short(16, 16, 16), 259: short(1), 262: short(2), STRIP: long(0),
            274: short(1), 277: short(3), 278: long(h), 279: long(data.nbytes), 284: short(1)} | tags
    first = 8 + 2 + 12 * len(tags) + 4                        # behind the table: the values that do not fit in it
    for _ in range(2):                                       # the second time we know where the pixels start
        table, extra = b"", b""
        for tag, (kind, value) in sorted(tags.items()):
            if callable(value):
                value, count = value(first + len(extra)), 1
                place, extra = struct.pack("<I", first + len(extra)), extra + value
            else:
                count = len(value) // SIZES[kind]
                place = value.ljust(4, b"\0") if len(value) <= 4 else struct.pack("<I", first + len(extra))
                extra += value if len(value) > 4 else b""
            extra += b"\0" * (len(extra) % 2)
            table += struct.pack("<HHI", tag, kind, count) + place
        tags[STRIP] = long(first + len(extra))
    with open(path, "wb") as f:
        f.write(b"II*\0" + struct.pack("<IH", 8, len(tags)) + table + b"\0" * 4 + extra)
        data.tofile(f)
    return path
