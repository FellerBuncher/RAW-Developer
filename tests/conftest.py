"""Synthetic photos: a jet against a sky as a picture, and as a real (tiny) RAW file in DNG format."""
import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image, ImageDraw

from raw_developer import vision


def picture(size=(900, 600), light: float = 1.0, seed: int = 0, sky=(105, 150, 215)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, sky)
    d = ImageDraw.Draw(img)
    cx, cy, s = w * 0.55, h * 0.5, w * 0.16
    d.polygon([(cx - s, cy - 8), (cx + s, cy - 5), (cx + s * 1.15, cy), (cx + s, cy + 6), (cx - s, cy + 9)], fill=(120, 124, 128))
    d.polygon([(cx - s * 0.2, cy), (cx + s * 0.3, cy), (cx - s * 0.2, cy + s * 0.6), (cx - s * 0.5, cy + s * 0.6)], fill=(88, 92, 96))
    d.polygon([(cx - s, cy), (cx - s * 0.75, cy), (cx - s, cy - s * 0.4), (cx - s * 1.1, cy - s * 0.4)], fill=(150, 40, 40))
    a = np.asarray(img, np.float32) * light + np.random.default_rng(seed).normal(0, 1.5, (h, w, 1))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def write_dng(path: Path, img: Image.Image) -> Path:
    """A minimal uncompressed DNG with an RGGB sensor pattern."""
    rgb = (np.asarray(img, np.float64) / 255) ** 2.2 * 14000 + 800
    h, w = rgb.shape[0] // 2 * 2, rgb.shape[1] // 2 * 2
    raw = np.empty((h, w), "<u2")
    raw[0::2, 0::2], raw[1::2, 1::2] = rgb[0:h:2, 0:w:2, 0], rgb[1:h:2, 1:w:2, 2]
    raw[0::2, 1::2], raw[1::2, 0::2] = rgb[0:h:2, 1:w:2, 1], rgb[1:h:2, 0:w:2, 1]
    matrix = [3.2406, -1.5372, -0.4986, -0.9689, 1.8758, 0.0415, 0.0557, -0.2040, 1.0570]          # XYZ -> sRGB
    S, L, R, SR, B, A = 3, 4, 5, 10, 1, 2
    data = raw.tobytes()
    tags = [(254, L, [0]), (256, L, [w]), (257, L, [h]), (258, S, [16]), (259, S, [1]), (262, S, [32803]),
            (271, A, b"Test\0"), (272, A, b"Synthetic\0"), (273, L, [8]), (274, S, [1]), (277, S, [1]), (278, L, [h]),
            (279, L, [len(data)]), (306, A, b"2026:06:28 10:00:00\0"), (33421, S, [2, 2]), (33422, B, bytes([0, 1, 1, 2])),
            (50706, B, bytes([1, 4, 0, 0])), (50708, A, b"Test Synthetic\0"), (50714, S, [800]), (50717, L, [14800]),
            (50721, SR, matrix), (50728, R, [1.0, 1.0, 1.0]), (50778, S, [21])]
    start = 8 + len(data)
    after, extra, ifd = start + 2 + 12 * len(tags) + 4, b"", b""
    for tag, kind, values in tags:
        if kind in (A, B):
            body, count = bytes(values), len(values)
        elif kind in (R, SR):
            body, count = b"".join(struct.pack("<iI", round(v * 10000), 10000) for v in values), len(values)
        else:
            body, count = struct.pack(f"<{len(values)}{'H' if kind == S else 'I'}", *values), len(values)
        if len(body) > 4:
            place, body = struct.pack("<I", after + len(extra)), body + b"\0" * (len(body) % 2)
            extra += body
        else:
            place = body.ljust(4, b"\0")
        ifd += struct.pack("<HHI", tag, kind, count) + place
    path.write_bytes(b"II*\0" + struct.pack("<I", start) + data + struct.pack("<H", len(tags)) + ifd + b"\0" * 4 + extra)
    return path


XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="RAW Sorter"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about=""
 xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/" xmp:Rating="{stars}"{more}>
<dc:subject><rdf:Bag>{words}</rdf:Bag></dc:subject></rdf:Description></rdf:RDF></x:xmpmeta>"""


def write_xmp(photo: Path, stars: int, *words: str, more: str = "") -> None:
    photo.with_suffix(".xmp").write_text(XMP.format(stars=stars, more=more, words="".join(f"<rdf:li>{w}</rdf:li>" for w in words)), "utf-8")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Never touch the real settings, and do not need the big AI model: a fake fingerprint stands in for it."""
    folder = tmp_path / "home"
    monkeypatch.setenv("RAW_DEVELOPER_HOME", str(folder))
    monkeypatch.setenv("RAW_SORTER_HOME", str(tmp_path / "sorter"))
    names, vectors = vision._scenes()
    monkeypatch.setattr(vision, "ready", lambda: True)
    monkeypatch.setattr(vision, "embed", lambda rgb: vectors[list(names).index("aviation")])
    return folder


@pytest.fixture
def shoot(tmp_path) -> Path:
    """A folder with three RAW files: two tagged by RAW Sorter, one with its exposure correction."""
    folder = tmp_path / "shoot"
    folder.mkdir()
    for i, light in enumerate((1.0, 0.45, 0.8)):
        write_dng(folder / f"IMG_{i}.dng", picture((640, 428), light, i))
    write_xmp(folder / "IMG_0.dng", 5, "Airshow &amp; aviation", "F-4 Phantom")
    write_xmp(folder / "IMG_1.dng", 3, "Airshow &amp; aviation", "Anna",
              more=' xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+1.30"')
    return folder


@pytest.fixture(autouse=True)
def no_hidden_errors(monkeypatch):
    """An error in a button, timer or thread does not stop a test by itself; this makes it fail."""
    import sys
    import threading
    found = []
    monkeypatch.setattr(sys, "excepthook", lambda kind, exc, trace: found.append(exc))
    monkeypatch.setattr(threading, "excepthook", lambda a: found.append(a.exc_value))
    yield
    if found:
        raise found[0]
