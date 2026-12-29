"""What came with 1.4: AI noise reduction and enlarging, series, dust, versions, TIFF, range masks, perspective, merging, paper."""
import numpy as np
import pytest
from PIL import Image

from raw_developer import cli, local, merge, metadata, paper, pipeline, restore
from raw_developer.export import export
from raw_developer.loader import Photo, load_photo
from raw_developer.params import complete
from raw_developer.store import ExportOptions, Preferences, Store
from raw_developer.suggest import Advisor, upright

from .conftest import picture, write_dng, write_xmp


def flat(value=0.2, size=(400, 600)):
    grain = np.random.default_rng(3).normal(0, 0.002, (*size, 1))
    return (np.full((*size, 3), value) + grain).astype(np.float32)


def photo(pixels, **more):
    return Photo(None, pixels, pixels.shape[1::-1], **more)


# ------------------------------------------------------------------ the heavy models
def test_tiles_cover_everything_without_seams(monkeypatch):
    class Same:
        def run(self, _, feed):
            return [feed["input"]]
    monkeypatch.setattr(restore, "_network", lambda name: Same())
    for size in ((40, 90), (300, 500), (1000, 700)):
        img = np.random.default_rng(1).random((*size, 3)).astype(np.float32)
        assert np.array_equal(restore._run("x", img, 256, 16), img)


def test_noise_reduction_keeps_light_and_highlights(monkeypatch):
    monkeypatch.setattr(restore, "ready", lambda: True)
    monkeypatch.setattr(restore, "_run", lambda name, img, *a, **k: img)
    pixels = np.linspace(0, 3, 300 * 300 * 3, dtype=np.float32).reshape(300, 300, 3)      # far beyond white
    p = photo(pixels, base_ev=0.7)
    restore.prepare(p)
    assert np.allclose(p.quiet, pixels, rtol=1e-3, atol=1e-4)
    p.quiet = pixels * 0
    s = complete({"lens": False})
    assert p.clean(s) is pixels
    assert np.allclose(p.clean(s | {"noise_ai": 25}), pixels * 0.75)


def test_enlarging_keeps_the_picture():
    small = np.asarray(picture((300, 200)))
    large = restore.enlarge(small)
    assert large.shape == (400, 600, 3) and large.dtype == np.uint8
    back = np.asarray(Image.fromarray(large).resize((300, 200), Image.Resampling.BOX), float)
    assert np.abs(back - small).mean() < 3
    assert restore.enlarge(small.astype(np.uint16) * 257).dtype == np.uint16


# ------------------------------------------------------------------ export
def test_sixteen_bit_tiff(shoot, tmp_path):
    path, s = shoot / "IMG_0.dng", complete({"exposure": 0.4})
    options = ExportOptions(str(tmp_path / "out"), format="TIFF", space="Adobe RGB", sharpen="off")
    out = export(path, s, options)
    import cv2
    deep = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)[..., ::-1]
    assert out.suffix == ".tif" and deep.dtype == np.uint16
    assert len(np.unique(deep)) > 2000                                                    # really more than 8 bits
    options.format, options.quality = "JPEG", 100
    plain = np.asarray(Image.open(export(path, s, options)), float)
    assert np.abs(deep / 257 - plain).mean() < 1.5
    with Image.open(out) as img:
        assert b"Adobe RGB" in img.info["icc_profile"]
        assert img.getexif()[0x0110].strip("\0") == "Synthetic"
        assert b"F-4 Phantom" in img.tag_v2[700]


def test_watermark_and_enlarging_in_an_export(shoot, tmp_path):
    options, s = ExportOptions(str(tmp_path / "out"), quality=95, enlarge=True, watermark="© me"), complete({"crop": [0.3, 0.3, 0.7, 0.7]})
    big = Image.open(export(shoot / "IMG_0.dng", s, options))
    assert big.size == (512, 344)
    options.watermark = ""
    bare = Image.open(export(shoot / "IMG_0.dng", s, options))
    change = np.abs(np.asarray(big, float) - np.asarray(bare, float)).max(axis=2)
    assert change[-40:, -120:].max() > 60 > change[:200].max()


def test_export_presets_and_command_line(shoot, tmp_path):
    prefs = Preferences(export=ExportOptions("D:/x", watermark="me", long_edge=99, enlarge=True))
    insta = prefs.preset("Instagram")
    assert (insta.folder, insta.watermark, insta.long_edge, insta.enlarge) == ("D:/x", "me", 1350, False)
    assert Preferences.from_dict({"export_presets": {"Mine": {"quality": 70, "nonsense": 1}}}).preset("Mine").quality == 70
    assert cli.main(["export", str(shoot / "IMG_0.dng"), "--no-ai", "--for", "Print", "-o", str(tmp_path / "p")]) == 0
    assert (tmp_path / "p" / "IMG_0.tif").exists()
    assert cli.main(["export", str(shoot / "IMG_0.dng"), "--for", "Nope"]) == 2


# ------------------------------------------------------------------ masks, perspective
def test_masks_by_brightness_and_colour():
    img = np.zeros((60, 90, 3), np.float32)
    img[:, :30], img[:, 30:60], img[:, 60:] = 0.02, 0.5, (0.02, 0.1, 0.5)
    frame = pipeline.Frame((90, 60), photo=(90, 60))
    for mask, where in (({"kind": "light", "range": [0.6, 1], "soft": 0.05}, 45), ({"kind": "colour", "hue": 225, "width": 40}, 75)):
        for invert in (False, True):
            s = complete({"masks": [mask | {"invert": invert, "values": {"exposure": 1}}], "sharpen": 0, "noise_colour": 0})
            change = pipeline.render(img, s, 5200, 0, frame).astype(int) - pipeline.render(img, s | {"masks": None}, 5200, 0, frame)
            moved = [bool(np.abs(change[30, x]).max() > 4) for x in (15, 45, 75)]
            assert moved == [(x == where) != invert for x in (15, 45, 75)]
    hue, light = local.at(np.full((3, 3, 3), (0, 0, 1), np.float32))
    assert round(hue) == 240 and 0.05 < light < 0.2


@pytest.mark.parametrize("settings", [{"vertical": 60}, {"horizontal": -80, "angle": 6},
                                      {"vertical": -100, "horizontal": 100, "rotate": 90}])
def test_perspective_leaves_no_corners_and_masks_follow(settings):
    s = complete(settings | {"lens": False})
    white = pipeline.geometry(photo(np.ones((200, 300, 3), np.float32)), s)
    assert white.min() > 0.999
    dot = np.zeros((200, 300, 3), np.float32)
    dot[96:104, 126:134] = 1                                                             # around (130, 100)
    out = pipeline.geometry(photo(dot), s)[..., 0]
    y, x = (np.average(np.arange(n) + 0.5, weights=out.sum(axis=a)) for a, n in ((1, out.shape[0]), (0, out.shape[1])))
    at = pipeline.placement((300, 200), s) @ (130 / 300, 100 / 200, 1)
    assert np.allclose(at[:2] / at[2] * out.shape[::-1], (x, y), atol=1.0)


def test_leaning_walls_are_put_upright():
    img = np.full((600, 900, 3), 200, np.uint8)
    for x in (80, 230, 400, 560, 720):
        img[120:560, x:x + 90] = 60
    assert upright(img) == 0
    for v in (-40, 30):
        leaning = pipeline.warp(img.astype(np.float32), pipeline._turn(900, 600, 0, v), (900, 600)).astype(np.uint8)
        assert abs(upright(leaning) + v) < 10
    assert upright(np.asarray(picture())) == 0                                          # an aircraft in the sky has no walls


# ------------------------------------------------------------------ series and dust
def test_a_series_gets_the_same_brightness(tmp_path):
    shots = [load_photo(write_dng(tmp_path / f"{i}.dng", picture((640, 428), light, i))) for i, light in enumerate((1.0, 0.5, 0.75))]
    for p in shots:
        p.base_ev = 0.0                                                                # as if the camera had not evened it out
    model, wanted = Advisor(shots[0]), complete({"exposure": 0.3, "contrast": 10, "crop": [0, 0, 0.5, 0.5]})
    level = lambda a, s: float(np.median(a._lab(s)[..., 0]))
    want = level(model, {"exposure": 0.3, "contrast": 10})
    for p in shots[1:]:
        s = Advisor(p).match(complete({"angle": 2}), model, wanted)
        assert abs(level(Advisor(p), {k: s[k] for k in ("exposure", "contrast", "temp")}) - want) < 2
        assert s["exposure"] > 0.5 and s["contrast"] == 10 and s["angle"] == 2 and s["crop"] is None


def spotted(places, seed=0):
    px = flat() + np.random.default_rng(seed).normal(0, 0.0005, (400, 600, 1)).astype(np.float32)
    y, x = np.mgrid[0:400, 0:600]
    for cx, cy in places:
        px *= (1 - 0.12 * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / 25) ** 2))[..., None].astype(np.float32)
    return px


def test_dust_is_found_and_healed():
    px = spotted([(100, 80), (450, 300)])
    spots = local.find_dust(px)
    assert np.allclose(sorted((s[0] * 600, s[1] * 400) for s in spots), [(100, 80), (450, 300)], atol=1.5)
    healed = local.heal(px, spots)
    assert abs(healed[78:83, 98:103].mean() - 0.2) < 0.003 and not local.find_dust(healed)
    assert not local.find_dust(flat())


def test_dust_in_a_series_returns_in_the_same_place():
    found = [local.find_dust(spotted([(100, 80), other], n)) for n, other in enumerate(((300, 50), (500, 200), (200, 350)))]
    same = local.returning(found)
    assert len(same) == 1 and round(same[0][0] * 600) == 100
    assert len(local.find_dust(spotted([(100, 80), (300, 300)]), same)) == 1


# ------------------------------------------------------------------ versions
def test_versions_keep_their_own_settings(shoot, home):
    home.mkdir()
    store, path = Store(home), shoot / "IMG_0.dng"
    assert store.versions(path) == (["Version 1"], "Version 1")
    store.save_edit(path, complete({"exposure": 1}), {"exposure"})
    store.new_version(path, "Mono")
    store.save_edit(path, complete({"exposure": 1, "bw": True}), {"exposure"})
    with pytest.raises(ValueError):
        store.new_version(path, "Mono")
    store.show_version(path, "Version 1")
    assert not store.edit(path)[0]["bw"] and store.other_versions(path)["Mono"]["bw"]
    store.delete_version(path, "Version 1")                                             # the one you see cannot go
    assert store.versions(path) == (["Version 1", "Mono"], "Version 1")
    store.show_version(path, "Mono")
    store.delete_version(path, "Version 1")
    assert store.edit(path)[0]["bw"] and store.versions(path) == (["Mono"], "Mono")
    store.close()


# ------------------------------------------------------------------ merging
def scene(w=1400, h=500):
    import cv2
    rng = np.random.default_rng(4)
    layers = ((50, 0.5), (14, 0.3), (5, 0.2))
    out = sum(cv2.resize(rng.random((h // s, w // s, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * a for s, a in layers)
    return np.clip(out * 0.4, 0.01, 1)


def test_dng_keeps_every_value(tmp_path):
    source = write_dng(tmp_path / "s.dng", picture((300, 200)))
    pixels = scene(320, 200) * 2.5
    p = load_photo(merge.write_dng(tmp_path / "m.dng", pixels, -0.4, 4300, source), full=True)
    assert np.allclose(p.pixels * 2 ** p.base_ev, pixels * 2 ** -0.4, atol=2e-4)
    assert p.kelvin == 4300 and metadata.summary(p.path)["camera"] == "Synthetic"


def test_hdr(tmp_path):
    source, real = write_dng(tmp_path / "s.dng", picture((300, 200))), scene(700, 500)
    real = real * np.linspace(3, 0.1, 700, dtype=np.float32)[None, :, None]
    files = []
    for i, gain in enumerate((0.25, 1, 4)):
        shot = np.minimum(real * gain, 1)
        shot[-1, -1] = 1                                                                # the same white in every file
        if i == 2:
            shot[200:240, 400:440] = 0.02                                               # a bird in one of them
        files.append(merge.write_dng(tmp_path / f"{i}.dng", shot, 0, 5000, source))
    out = load_photo(merge.hdr(files), full=True)
    light = out.pixels * 2 ** out.base_ev
    assert np.median(np.abs(light / real - 1)) < 0.02 and light.max() > 1.1
    assert np.abs(light[210:230, 410:430] / real[210:230, 410:430] - 1).mean() < 0.05
    with pytest.raises(merge.MergeError):
        merge.hdr([files[1], files[1]])


def test_panorama(tmp_path):
    source, wide = write_dng(tmp_path / "s.dng", picture((300, 200))), scene()
    f, files = 700, []
    import cv2
    for i, yaw in enumerate((-20, 0, 20)):
        x, y = np.meshgrid(np.arange(700) - 350, np.arange(420) - 210)
        a, v = np.arctan2(x, f) + np.radians(yaw), y / np.hypot(x, f)
        shot = cv2.remap(wide, (a * f + 700).astype(np.float32), (v * f + 250).astype(np.float32), cv2.INTER_LINEAR)
        files.append(merge.write_dng(tmp_path / f"{i}.dng", shot * (1, 0.8, 1)[i], 0, 5000, source))
    out = load_photo(merge.panorama(files), full=True)
    h, w = out.pixels.shape[:2]
    assert w > 1000 and h > 330 and out.pixels.max(axis=2).min() > 0
    left, right = (out.pixels[:, part].mean() for part in (np.s_[:w // 2], np.s_[w // 2:]))
    assert 0.8 < left / right < 1.25
    with pytest.raises(merge.MergeError):
        merge.panorama([files[0], write_dng(tmp_path / "x.dng", picture((700, 420)))])


# ------------------------------------------------------------------ paper
def test_print_preview(tmp_path):
    from raw_developer.colour import icc_profile
    ramp = np.zeros((10, 256, 3), np.uint8)
    ramp[:] = np.arange(256)[None, :, None]
    vivid = np.full((4, 4, 3), (0, 40, 255), np.uint8)
    for name in paper.PAPERS:
        out = paper.preview(ramp, name)
        assert out[0, 0].min() > 5 and out[0, 255].max() < 255 and (np.diff(out[0, :, 1].astype(int)) >= 0).all()
        assert np.ptp(paper.preview(vivid, name)[0, 0].astype(int)) < 255
    profile = tmp_path / "p.icc"
    profile.write_bytes(icc_profile("sRGB"))
    assert paper.check(str(profile)) and np.abs(paper.preview(ramp, str(profile)).astype(int) - ramp).max() <= 2
    profile.write_bytes(b"nothing")
    with pytest.raises(ValueError):
        paper.check(str(profile))


def test_everything_together(shoot, tmp_path):
    """Export and preview agree with all of the new settings at once."""
    write_xmp(shoot / "IMG_0.dng", 4)
    s = complete({"vertical": 30, "horizontal": 10, "crop": [0.1, 0.1, 0.9, 0.8],
                  "masks": [{"kind": "light", "range": [0, 0.5], "soft": 0.1, "invert": False, "values": {"exposure": 0.8}}]})
    out = np.asarray(Image.open(export(shoot / "IMG_0.dng", s, ExportOptions(str(tmp_path / "o"), quality=100, sharpen="off"))), float)
    p = load_photo(shoot / "IMG_0.dng")
    pixels = pipeline.geometry(p, s)
    seen = pipeline.render(pixels, s, p.kelvin, p.base_ev, pipeline.Frame(pixels.shape[1::-1], scale=p.scale, photo=p.full_size))
    small = np.asarray(Image.fromarray(out.astype(np.uint8)).resize(seen.shape[1::-1], Image.Resampling.BOX), float)
    assert np.abs(small - seen).mean() < 2.5
