"""Nikon files: the lens hidden in the maker note, and the focus area."""
import struct

import pytest
from PIL import Image

from raw_developer import lens, metadata, nikon
from raw_developer.lens import Optics

SERIAL, COUNT = b"6012345\0", 48213


def note(lens_id="", version=b"0204", focus=b"", serial=SERIAL, end="<"):
    """A maker note with a lens block scrambled as the camera does it."""
    number = bytes.fromhex(lens_id)
    values = {0x1D: (2, serial), 0xA7: (4, struct.pack(end + "I", COUNT)), 0xB7: (7, focus)}
    if number:
        at = nikon.WHERE[version.decode()]
        block = bytes(at) + number[:7] + bytes(30)
        key = int(serial.strip(b"\0")) if serial.strip(b"\0").isdigit() else 0x60
        values |= {0x83: (1, number[7:]), 0x98: (7, version + (nikon.unscramble(block[4:], key, COUNT) if version >= b"02" else block[4:]))}
    table, extra, start = b"", b"", 8 + 2 + 12 * len(values) + 4
    for tag, (kind, data) in sorted(values.items()):
        count = len(data) // 4 if kind == 4 else len(data)
        place = data.ljust(4, b"\0") if len(data) <= 4 else struct.pack(end + "I", start + len(extra))
        extra += data if len(data) > 4 else b""
        table += struct.pack(end + "HHI", tag, kind, count) + place
    mark = b"II*\0" if end == "<" else b"MM\0*"
    return b"Nikon\0\x02\x10\0\0" + mark + struct.pack(end + "IH", 8, len(values)) + table + b"\0" * 4 + extra


def nef(path, maker_note, model="NIKON D850", name="24.0-70.0 mm f/2.8"):
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = "NIKON CORPORATION", model
    exif.get_ifd(metadata.EXIF_IFD).update({0xA434: name, 0x920A: 50.0, 0x829D: 4.0, 0x927C: maker_note})
    path.write_bytes(exif.tobytes()[6:])
    return path


@pytest.mark.parametrize("number,name,profile", [
    ("9348375C24249506", "AF-S Zoom-Nikkor 24-70mm f/2.8G ED", "Nikkor 24-70mm f/2.8G"),
    ("A2485C802424A40E", "AF-S Nikkor 70-200mm f/2.8G ED VR II", "VR II"),
])
@pytest.mark.parametrize("version", [b"0101", b"0203", b"0204", b"0800"])
@pytest.mark.parametrize("end", "<>")
def test_slr_lens_is_found_in_the_scrambled_block(tmp_path, number, name, profile, version, end):
    file = nef(tmp_path / "a.nef", note(number, version, end=end))
    assert metadata.summary(file)["lens"] == name
    assert profile in lens.exact(Optics("NIKON CORPORATION", "NIKON D850", name, 50, 4))


def test_unknown_lens_keeps_what_the_camera_wrote(tmp_path):
    assert metadata.summary(nef(tmp_path / "a.nef", note("FF11223344556677")))["lens"] == "24.0-70.0 mm f/2.8"
    assert metadata.summary(nef(tmp_path / "b.nef", b"rubbish"))["lens"] == "24.0-70.0 mm f/2.8"
    mirrorless = nef(tmp_path / "c.nef", note("A2483C5C24244B0E", b"0800"), "NIKON Z 6_2", "NIKKOR Z 24-70mm f/4 S")
    assert metadata.summary(mirrorless)["lens"] == "NIKKOR Z 24-70mm f/4 S"


@pytest.mark.parametrize("name", [
    "AF-S DX Nikkor 35mm f/1.8G", "AF-S DX VR Zoom-Nikkor 18-105mm f/3.5-5.6G ED", "AF-S DX Nikkor 18-140mm f/3.5-5.6G ED VR",
    "AF-P DX Nikkor 70-300mm f/4.5-6.3G ED VR", "AF-S Nikkor 200-500mm f/5.6E ED VR", "AF-S Nikkor 500mm f/5.6E PF ED VR",
    "AF-S Nikkor 24-120mm f/4G ED VR", "AF-S Nikkor 80-400mm f/4.5-5.6G ED VR", "AF Nikkor 50mm f/1.8",
    "NIKKOR Z 24-120mm f/4 S", "NIKKOR Z 180-600mm f/5.6-6.3 VR", "NIKKOR Z DX 16-50mm f/3.5-6.3 VR",
    "Sigma 150-600mm F5-6.3 DG OS HSM | C", "Sigma 18-35mm F1.8 DC HSM", "Sigma 35mm F1.4 DG HSM", "Sigma 17-50mm F2.8 EX DC OS HSM"])
def test_popular_nikon_and_sigma_lenses_have_a_profile(name):
    assert lens.exact(Optics("NIKON CORPORATION", "NIKON D500", name, 0, 0))


def test_nikon_and_sigma_are_not_mixed_up():
    nikkor = lens.exact(Optics("NIKON CORPORATION", "NIKON D850", "AF-S Nikkor 70-200mm f/2.8G ED VR II", 70, 2.8))
    assert "Nikkor" in nikkor
    assert lens.exact(Optics("NIKON CORPORATION", "NIKON D850", "Sigma 150-600mm F5-6.3 DG OS HSM | S", 600, 6.3)) == ""


@pytest.mark.parametrize("version,at", [(b"0300", 0x2A), (b"0400", 0x3E)])
def test_focus_area_of_mirrorless_cameras(tmp_path, version, at):
    data = bytearray(version + bytes(100))
    data[7] = 1
    struct.pack_into("<6H", data, at, 6000, 4000, 4500, 1000, 300, 400)
    file = nef(tmp_path / "a.nef", note(focus=bytes(data)), "NIKON Z 6")
    assert metadata.focus_points(file) == [pytest.approx([0.75, 0.25, 0.05, 0.1])]
    assert metadata.focus_points(file, 6) == [pytest.approx([0.75, 0.75, 0.1, 0.05])]
    data[7] = 0
    assert metadata.focus_points(nef(tmp_path / "b.nef", note(focus=bytes(data)))) == []
    assert metadata.focus_points(nef(tmp_path / "c.nef", b"")) == []
