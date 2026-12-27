"""Colour science: white balance, colour spaces and the ICC profiles that go into exported files."""
from __future__ import annotations

import struct

import cv2
import numpy as np

D65 = (0.3127, 0.3290)
PRIMARIES = {
    "Rec2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
    "sRGB": ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
    "Display P3": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
    "Adobe RGB": ((0.640, 0.330), (0.210, 0.710), (0.150, 0.060)),
    # what video cameras record log in
    "S-Gamut3.Cine": ((0.766, 0.275), (0.225, 0.800), (0.089, -0.087)),
    "V-Gamut": ((0.730, 0.280), (0.165, 0.840), (0.100, -0.030)),
    "Cinema Gamut": ((0.740, 0.270), (0.170, 1.140), (0.080, -0.100)),
    "ARRI Wide Gamut 3": ((0.684, 0.313), (0.221, 0.848), (0.0861, -0.102)),
    "D-Gamut": ((0.710, 0.310), (0.210, 0.880), (0.090, -0.080)),
}
SPACES = ("sRGB", "Display P3", "Adobe RGB")         # what a JPEG can be exported in
ADOBE_GAMMA = 563 / 256
BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def _xyz(xy) -> np.ndarray:
    x, y = xy
    return np.array([x / y, 1.0, (1 - x - y) / y])


def rgb_to_xyz(space: str) -> np.ndarray:
    m = np.stack([_xyz(p) for p in PRIMARIES[space]], axis=1)
    return m * np.linalg.solve(m, _xyz(D65))


def adapt(source_xyz: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
    """Bradford chromatic adaptation between two whites."""
    gains = (BRADFORD @ target_xyz) / (BRADFORD @ source_xyz)
    return np.linalg.inv(BRADFORD) @ np.diag(gains) @ BRADFORD


FROM_REC2020 = {s: np.linalg.inv(rgb_to_xyz(s)) @ rgb_to_xyz("Rec2020") for s in SPACES}
SRGB_TO_REC2020 = np.linalg.inv(FROM_REC2020["sRGB"]).astype(np.float32)
LUMA = {s: rgb_to_xyz(s)[1].astype(np.float32) for s in SPACES}


def decode_srgb(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def encode(v: np.ndarray, space: str = "sRGB") -> np.ndarray:
    if space == "Adobe RGB":
        return np.power(v, 1 / ADOBE_GAMMA)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(np.maximum(v, 1e-9), 1 / 2.4) - 0.055)


# ------------------------------------------------------------------ white balance
def _planck_xy(kelvin: float) -> tuple[float, float]:
    """Chromaticity of a glowing body (Kim et al. approximation, 1667-25000 K)."""
    t = min(25000.0, max(1667.0, kelvin))
    if t <= 4000:
        x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    return x, y


def temp_to_kelvin(temp: float, as_shot: float) -> float:
    """The slider works in mireds, so a step looks equally big at every colour temperature."""
    return 1e6 / min(600.0, max(40.0, 1e6 / as_shot - temp))


def kelvin_to_temp(kelvin: float, as_shot: float) -> float:
    return 1e6 / as_shot - 1e6 / kelvin


def white_balance(temp: float, tint: float, as_shot: float) -> np.ndarray:
    """Rec.2020 matrix that moves the white balance away from what the camera chose."""
    if not temp and not tint:
        return np.eye(3)
    m = rgb_to_xyz("Rec2020")
    shift = adapt(_xyz(_planck_xy(temp_to_kelvin(temp, as_shot))), _xyz(_planck_xy(as_shot)))
    green = 2 ** (-tint / 250)
    balance = np.diag([1.0, green, 1.0])
    out = balance @ np.linalg.inv(m) @ shift @ m
    return out / (m[1] @ out @ np.ones(3))          # keep the brightness of white


def kelvin_from_camera(gains, xyz_to_camera) -> float:
    """Colour temperature of the light, from the camera's white-balance gains and colour matrix."""
    try:
        neutral = 1 / np.array(gains[:3], dtype=float)
        xyz = np.linalg.solve(np.array(xyz_to_camera, dtype=float)[:3], neutral)
        x, y = xyz[0] / xyz.sum(), xyz[1] / xyz.sum()
        n = (x - 0.3320) / (0.1858 - y)               # McCamy
        kelvin = 449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33
    except (np.linalg.LinAlgError, ZeroDivisionError, FloatingPointError):
        return 5200.0
    return float(min(12000, max(2000, kelvin))) if np.isfinite(kelvin) else 5200.0


# ------------------------------------------------------------------ ICC profiles
def icc_profile(space: str) -> bytes:
    """A small matrix/TRC ICC v2 profile."""
    d50 = np.array([0.9642, 1.0, 0.8249])
    matrix = adapt(_xyz(D65), d50) @ rgb_to_xyz(space)

    def s15(v: float) -> bytes:
        return struct.pack(">i", round(v * 65536))

    def xyz_tag(v) -> bytes:
        return b"XYZ \0\0\0\0" + b"".join(s15(c) for c in v)

    if space == "Adobe RGB":
        curve = b"curv\0\0\0\0" + struct.pack(">IH", 1, round(ADOBE_GAMMA * 256)) + b"\0\0"
    else:
        table = np.round(decode_srgb(np.linspace(0, 1, 1024)) * 65535).astype(">u2")
        curve = b"curv\0\0\0\0" + struct.pack(">I", 1024) + table.tobytes()
    name = space.encode() + b"\0"
    desc = b"desc\0\0\0\0" + struct.pack(">I", len(name)) + name + b"\0" * 78
    tags = {b"desc": desc, b"cprt": b"text\0\0\0\0Public domain\0", b"wtpt": xyz_tag(d50),
            b"rXYZ": xyz_tag(matrix[:, 0]), b"gXYZ": xyz_tag(matrix[:, 1]), b"bXYZ": xyz_tag(matrix[:, 2]),
            b"rTRC": curve, b"gTRC": curve, b"bTRC": curve}
    offset, table_bytes, body, seen = 128 + 4 + 12 * len(tags), b"", b"", {}
    for sig, data in tags.items():
        if data not in seen:
            seen[data] = offset + len(body)
            body += data + b"\0" * (-len(data) % 4)
        table_bytes += sig + struct.pack(">II", seen[data], len(data))
    size = offset + len(body)
    header = (struct.pack(">I4sI", size, b"\0\0\0\0", 0x02100000) + b"mntrRGB XYZ " +
              struct.pack(">6H", 2026, 1, 1, 0, 0, 0) + b"acsp" + b"\0" * 28 +
              b"".join(s15(v) for v in d50) + b"\0" * 48)
    return header + struct.pack(">I", len(tags)) + table_bytes + body


def to_lab(srgb: np.ndarray) -> np.ndarray:
    """CIE Lab of display-encoded sRGB (float 0..1)."""
    return cv2.cvtColor(np.clip(srgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
