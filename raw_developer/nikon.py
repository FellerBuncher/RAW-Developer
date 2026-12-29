"""What Nikon cameras write in their own part of the file: which lens it was, and where they focused.

An SLR gives the lens as eight numbers, scrambled with the serial number and the shutter count. The list that says which
lens they mean comes from ExifTool (tools/build_nikon_lenses.py).
"""
from __future__ import annotations

import gzip
import json
import re
import struct
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "models" / "nikon.json.gz"
SERIAL, LENS_TYPE, LENS_DATA, SHUTTER_COUNT, FOCUS = 0x1D, 0x83, 0x98, 0xA7, 0xB7
WHERE = {"0100": 6, "0101": 11, "0201": 11, "0202": 11, "0203": 11, "0204": 12, "0800": 13, "0801": 13, "0802": 13}


@lru_cache(maxsize=1)
def _known() -> tuple[bytes, dict[str, list[str]]]:
    data = json.loads(gzip.decompress(DATA.read_bytes()))
    return bytes.fromhex(data["key"]), data["lenses"]


def tags(note: bytes) -> tuple[str, dict[int, bytes]]:
    """Byte order and the raw value of every tag in a maker note."""
    if note[:6] != b"Nikon\0" or note[10:12] not in (b"II", b"MM"):
        return "<", {}
    data = note[10:]                                         # a small TIFF of its own
    end = "<" if data[:2] == b"II" else ">"
    at = struct.unpack_from(end + "I", data, 4)[0]
    out = {}
    for i in range(struct.unpack_from(end + "H", data, at)[0]):
        tag, kind, count = struct.unpack_from(end + "HHI", data, at + 2 + 12 * i)
        size = count * {3: 2, 4: 4, 5: 8, 8: 2, 9: 4, 10: 8}.get(kind, 1)
        start = at + 10 + 12 * i if size <= 4 else struct.unpack_from(end + "I", data, at + 10 + 12 * i)[0]
        out[tag] = data[start:start + size]
    return end, out


def unscramble(data: bytes, serial: int, count: int) -> bytes:
    """The same step scrambles and unscrambles."""
    key, _ = _known()
    a, b, c = key[serial & 0xFF], key[256 + (count & 0xFF ^ count >> 8 & 0xFF ^ count >> 16 & 0xFF ^ count >> 24)], 0x60
    out = bytearray()
    for value in data:
        b = (b + a * c) & 0xFF
        c = (c + 1) & 0xFF
        out.append(value ^ b)
    return bytes(out)


def lens_name(note: bytes, camera: str) -> str:
    """The full name of an F-mount lens; "" when the camera does not say, or when it could be one of several."""
    try:
        end, found = tags(note)
        data = found[LENS_DATA][:32]
        version = data[:4].decode("ascii", "replace")
        if version >= "0201":
            serial = found[SERIAL].strip(b"\0 ").decode("ascii", "replace")
            number = int(serial) if serial.isdigit() else 0x22 if camera.endswith("D50") else 0x60
            data = data[:4] + unscramble(data[4:], number, struct.unpack(end + "I", found[SHUTTER_COUNT][:4])[0])
        at = WHERE[version]
        return _lookup(data[at:at + 7] + found[LENS_TYPE][:1])
    except (KeyError, IndexError, ValueError, struct.error):
        return ""


def _lookup(number: bytes) -> str:
    lenses, wanted = _known()[1], number.hex().upper()
    if len(number) < 8 or not any(number[1:7]):
        return ""
    # Sigma gave the same lens other numbers over the years, and old cameras leave out half of the last one.
    for pattern in (wanted, f"{wanted[:2]}..{wanted[4:]}", f"..{wanted[2:]}", f"{wanted[:14]}.{wanted[15]}"):
        names = {n for k, v in lenses.items() if re.fullmatch(pattern, k) for n in v}
        if names:
            return names.pop() if len(names) == 1 else ""
    return ""


def focus_points(note: bytes) -> list[list[float]]:
    """Centre, width and height of the focus area in fractions of the photo as the sensor saw it. Mirrorless cameras and live
    view give it; what an SLR says about the points in its viewfinder is not a place in the photo."""
    end, found = tags(note)
    data = found.get(FOCUS, b"")
    version = data[:4].decode("ascii", "replace")
    at = {"03": 0x2A, "04": 0x3E}.get(version[:2])
    if at is None or len(data) < at + 12 or data[7] != 1:
        return []
    wide, high, x, y, w, h = struct.unpack_from(end + "6H", data, at)
    return [[x / wide, y / high, w / wide, h / high]] if wide and high and x and y else []
