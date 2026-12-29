import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

from raw_developer import colour, looks, pipeline
from raw_developer.loader import Photo, find_photos, load_photo, load_preview
from raw_developer.params import PARAMS, changed, complete, defaults

from .conftest import picture, write_dng


def develop(photo, **settings):
    return pipeline.render(photo.pixels, complete(settings), photo.kelvin, photo.base_ev).astype(float)


@pytest.fixture(scope="module")
def photo(tmp_path_factory):
    path = tmp_path_factory.mktemp("p") / "a.png"
    picture().save(path)
    return load_photo(path)


def test_raw_file_is_decoded_like_the_scene(tmp_path):
    path = write_dng(tmp_path / "a.dng", picture((640, 428)))
    half, full = load_photo(path), load_photo(path, full=True)
    assert half.is_raw and full.pixels.shape[:2] == (428, 640) and half.full_size == (640, 428)
    sky = develop(full)[30:60, 30:60].mean((0, 1))
    assert sky[2] > sky[1] > sky[0]                     # a blue sky stays blue
    assert abs(develop(half).mean() - develop(full).mean()) < 3
    assert load_preview(path).size[0] >= 300


def test_neutral_grey_stays_neutral():
    grey = np.full((20, 20, 3), 0.18, np.float32)
    out = pipeline.render(grey, defaults(), 5200, 0)
    assert np.ptp(out[10, 10].astype(int)) <= 1


@pytest.mark.parametrize("key,up", [("exposure", 1), ("shadows", 60), ("whites", 60), ("blacks", 60), ("highlights", 60)])
def test_light_sliders_brighten(photo, key, up):
    assert develop(photo, **{key: up}).mean() > develop(photo).mean() > develop(photo, **{key: -up}).mean()


def test_colour_sliders(photo):
    warm, base, cool = (develop(photo, temp=t).mean((0, 1)) for t in (40, 0, -40))
    assert warm[0] - warm[2] > base[0] - base[2] > cool[0] - cool[2]
    magenta = develop(photo, tint=60).mean((0, 1))
    assert magenta[1] - magenta[0] < base[1] - base[0]
    spread = lambda a: np.ptp(a, axis=2).mean()
    assert spread(develop(photo, saturation=50)) > spread(develop(photo)) > spread(develop(photo, saturation=-50))
    assert spread(develop(photo, vibrance=60)) > spread(develop(photo))
    assert spread(develop(photo, bw=True)) == 0
    sky = (slice(5, 60), slice(5, 60))
    assert develop(photo, lum_blue=-60)[sky].mean() < develop(photo)[sky].mean()
    assert spread(develop(photo, sat_red=80)[sky]) == pytest.approx(spread(develop(photo)[sky]), abs=0.6)       # leaves blue alone


def test_every_slider_does_something_and_stays_valid(photo):
    base = develop(photo)
    needs = {"grade_shadows_hue": {"grade_shadows_sat": 50}, "grade_midtones_hue": {"grade_midtones_sat": 50},
             "grade_highlights_hue": {"grade_highlights_sat": 50}, "grade_balance": {"grade_shadows_sat": 80, "grade_highlights_sat": 80},
             "sharpen_mask": {"sharpen": 100}, "look_amount": {"look": "Vivid"},
             "art_amount": {"art": "Oil paint"}, "art_detail": {"art": "Oil paint"},
             "halation": {"exposure": 3}}
    colourful = {f"{part}_{c}" for part in ("hue", "sat", "lum") for c in ("orange", "yellow", "green", "purple", "magenta", "aqua")}
    for key, p in PARAMS.items():
        if key in ("angle", "vertical", "horizontal", "distortion", "lens_light", "noise_ai") or key in colourful:
            continue
        extra = needs.get(key, {})
        reference = develop(photo, **extra) if extra else base
        effect = max(np.abs(develop(photo, **{**extra, key: v}) - reference).max() for v in (p.lo, (p.lo + p.hi) / 2, p.hi))
        assert effect >= 1, key


def test_tone_curve_is_monotone_and_hits_its_points():
    points = [[0, 0], [0.3, 0.1], [0.6, 0.8], [1, 1]]
    y = pipeline.curve_values(points, np.linspace(0, 1, 500))
    assert (np.diff(y) >= -1e-9).all()
    assert pipeline.curve_values(points, np.array([0.3, 0.6])) == pytest.approx([0.1, 0.8])


def test_zoomed_region_matches_the_whole(photo):
    s = complete({"contrast": 20, "vignette": -40, "saturation": 20, "sharpen": 60, "sharpen_mask": 0})
    h, w = photo.pixels.shape[:2]
    whole = pipeline.render(photo.pixels, s, 5200, 0)
    region = pipeline.render(photo.pixels[100:400, 200:600].copy(), s, 5200, 0, pipeline.Frame((w, h), (200, 100)))
    assert np.abs(whole[120:380, 220:580].astype(int) - region[20:280, 20:380]).max() <= 2


def test_geometry():
    img = np.zeros((40, 60, 3), np.float32)
    img[0, 0] = 1
    photo = Photo(Path("x.jpg"), img, (60, 40), is_raw=False)
    right = pipeline.geometry(photo, complete({"rotate": 90}))
    assert right.shape == (60, 40, 3) and right[0, -1, 0] == 1
    assert pipeline.geometry(photo, complete({"flip": True}))[0, -1, 0] == 1
    assert pipeline.geometry(photo, complete({"crop": [0, 0, 0.5, 0.5]})).shape == (20, 30, 3)
    white = pipeline.straighten(np.ones((200, 300, 3), np.float32), 8)
    assert white.min() > 0.99                             # no empty corners


# ------------------------------------------------------------------ filters and LUTs
def cube(path, size, colour_of, header=""):
    axis = np.linspace(0, 1, size)
    rows = [" ".join(f"{v:.6f}" for v in colour_of(r, g, b)) for b in axis for g in axis for r in axis]
    path.write_text(f'TITLE "x"\n# comment\n{header}LUT_3D_SIZE {size}\n' + "\n".join(rows), "utf-8")
    return path


def test_identity_lut_changes_nothing(tmp_path):
    rgb = np.random.default_rng(1).random((50, 60, 3), dtype=np.float32)
    name = looks.add_lut(cube(tmp_path / "id.cube", 17, lambda r, g, b: (r, g, b)))
    assert np.abs(looks.apply(rgb, f"lut:{name}", 100) - rgb).max() < 0.002


def test_lut_keeps_channels_apart_and_respects_strength(tmp_path):
    name = looks.add_lut(cube(tmp_path / "swap.cube", 9, lambda r, g, b: (g, b, r)))
    rgb = np.tile(np.array([[[0.9, 0.5, 0.1]]], np.float32), (4, 4, 1))
    assert looks.apply(rgb, f"lut:{name}", 100)[0, 0] == pytest.approx([0.5, 0.1, 0.9], abs=0.004)
    assert looks.apply(rgb, f"lut:{name}", 50)[0, 0] == pytest.approx([0.7, 0.3, 0.5], abs=0.004)


def test_haldclut_and_1d_lut(tmp_path):
    n = 16
    axis = np.linspace(0, 255, n)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    Image.fromarray(np.stack([255 - r, g, b], -1).round().astype(np.uint8).reshape(64, 64, 3)).save(tmp_path / "hald.png")
    rgb = np.full((2, 2, 3), 0.25, np.float32)
    assert looks.apply(rgb, f"lut:{looks.add_lut(tmp_path / 'hald.png')}", 100)[0, 0] == pytest.approx([0.75, 0.25, 0.25], abs=0.01)
    (tmp_path / "one.cube").write_text("LUT_1D_SIZE 3\n0 0 0\n0.8 0.5 0.2\n1 1 1\n")
    assert looks.apply(rgb * 2, f"lut:{looks.add_lut(tmp_path / 'one.cube')}", 100)[0, 0] == pytest.approx([0.8, 0.5, 0.2], abs=0.02)


@pytest.mark.parametrize("text", ["", "LUT_3D_SIZE 4\n0 0 0", "LUT_3D_SIZE 9999", "hello world"])
def test_broken_lut_is_refused(tmp_path, text):
    (tmp_path / "bad.cube").write_text(text)
    with pytest.raises(looks.LutError):
        looks.add_lut(tmp_path / "bad.cube")
    assert looks.imported() == []


def test_missing_lut_is_ignored_and_filters_differ(photo):
    base = develop(photo)
    assert (develop(photo, look="lut:gone.cube") == base).all()
    results = [develop(photo, look=name) for name in looks.FILTERS]
    assert all(np.abs(r - base).mean() > 0.8 for r in results)
    assert np.ptp(develop(photo, look="Mono"), axis=2).max() <= 1


# ------------------------------------------------------------------ colour
def test_icc_profiles_are_valid_and_right():
    grey = Image.new("RGB", (4, 4), (128, 128, 128))
    red = Image.new("RGB", (4, 4), (255, 0, 0))
    for space in colour.SPACES:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(colour.icc_profile(space)))
        assert ImageCms.getProfileDescription(profile).strip() == space
        out = ImageCms.profileToProfile(grey, profile, ImageCms.createProfile("sRGB")).getpixel((0, 0))
        assert max(out) - min(out) <= 1 and abs(out[0] - 128) <= 2
    p3 = ImageCms.ImageCmsProfile(io.BytesIO(colour.icc_profile("sRGB")))
    assert ImageCms.profileToProfile(red, p3, ImageCms.createProfile("sRGB")).getpixel((0, 0))[0] >= 253


def test_kelvin_round_trip():
    for k in (2800, 5200, 9000):
        assert colour.temp_to_kelvin(colour.kelvin_to_temp(k, 5000), 5000) == pytest.approx(k)
    assert colour.temp_to_kelvin(30, 5000) > 5000


def test_settings_survive_other_versions():
    assert complete({"exposure": 1, "from_the_future": 3})["exposure"] == 1
    assert "from_the_future" not in complete({"from_the_future": 3})
    assert changed(complete({"exposure": 1})) == {"exposure": 1}


def test_find_photos_prefers_raw_over_its_jpeg(shoot):
    picture((60, 40)).save(shoot / "IMG_0.jpg")
    picture((60, 40)).save(shoot / "other.jpg")
    assert [p.name for p in find_photos(shoot)] == ["IMG_0.dng", "IMG_1.dng", "IMG_2.dng"]
    assert [p.name for p in find_photos(shoot, include_images=True)][-1] == "other.jpg"
