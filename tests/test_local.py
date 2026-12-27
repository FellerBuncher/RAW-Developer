"""Lens corrections, masks, healing and LUTs for log video."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from raw_developer import art, export, lens, local, looks, metadata, pipeline, suggest, vision
from raw_developer.lens import Optics
from raw_developer.loader import Photo, load_photo
from raw_developer.params import LOCAL, complete
from raw_developer.store import Store

from .conftest import picture

WIDE = Optics("Canon", "Canon EOS 7D Mark II", "EF-S15-85mm f/3.5-5.6 IS USM", 15, 3.5)
SPORTS = Optics("Canon", "Canon EOS 7D Mark II", "150-600mm F5-6.3 DG OS HSM | Sports 014", 600, 6.3)


def photo(pixels, optics=None):
    return Photo(Path("x.cr2"), pixels.astype(np.float32), (pixels.shape[1], pixels.shape[0]), optics=optics)


# ------------------------------------------------------------------ lenses
@pytest.mark.parametrize("name", [
    "EF24-70mm f/2.8L II USM", "EF24-105mm f/4L IS USM", "EF70-200mm f/2.8L IS III USM", "EF70-300mm f/4-5.6 IS II USM",
    "EF100-400mm f/4.5-5.6L IS II USM", "EF16-35mm f/4L IS USM", "EF50mm f/1.8 II", "EF50mm f/1.8 STM", "EF135mm f/2L USM",
    "EF-S10-18mm f/4.5-5.6 IS STM", "EF-S17-55mm f/2.8 IS USM", "EF-S18-55mm f/3.5-5.6 IS STM", "EF-S55-250mm f/4-5.6 IS STM",
    "18-35mm F1.8 DC HSM | Art 013", "35mm F1.4 DG HSM | Art 012", "85mm F1.4 DG HSM | Art 016", "17-50mm F2.8 EX DC OS HSM",
    "150-600mm F5-6.3 DG OS HSM | Contemporary 015", "18-300mm F3.5-6.3 DC MACRO OS HSM | Contemporary 014"])
def test_popular_lenses_are_recognised(name):
    assert lens.exact(Optics("Canon", "Canon EOS 80D", name, 0, 0))


def test_other_glass_is_never_used_without_asking():
    assert lens.exact(SPORTS) == ""                                     # not the Contemporary, however similar
    assert "Sigma 150-600mm f/5-6.3 DG OS HSM | C" == lens.similar(SPORTS)[0]
    assert "II" not in lens.exact(Optics("Canon", "Canon EOS 6D", "EF70-200mm f/2.8L IS USM", 70, 2.8))
    lens.choose(SPORTS, "Sigma 150-600mm f/5-6.3 DG OS HSM | C")
    assert lens.profile(SPORTS).endswith("| C")
    lens.choose(SPORTS, "")
    assert lens.profile(SPORTS) == ""
    lens.choose(SPORTS, None)
    assert lens.chosen(SPORTS) is None


def test_lens_correction():
    grey = np.full((800, 1200, 3), 0.2, np.float32)
    out = photo(grey, WIDE).clean(complete({}))
    assert out[0, 0].min() > 0.3 and np.allclose(out[400, 600], 0.2, atol=0.002)          # brighter corners only
    assert photo(grey, WIDE).clean(complete({"lens": False})) is not None
    assert (photo(grey, WIDE).clean(complete({"lens": False})) == grey).all()
    lines = grey.copy()
    lines[20:24] = 1
    bent = lens.correct(lines, WIDE, lens.profile(WIDE))
    rows = bent[:200, :, 1].argmax(axis=0)
    assert abs(int(rows[600]) - int(rows[60])) >= 4                      # a straight line moves differently at the edge
    turned = lens.correct(np.rot90(lines).copy(), WIDE, lens.profile(WIDE))
    assert np.abs(np.rot90(turned, -1) - bent).mean() < 0.001              # portrait photos get the same correction


def test_lens_correction_is_the_same_at_every_size():
    img = np.asarray(picture((1800, 1200)), np.float32) / 255
    small = cv2.resize(img, (900, 600), interpolation=cv2.INTER_AREA)
    a = cv2.resize(lens.correct(img, WIDE, lens.profile(WIDE)), (900, 600), interpolation=cv2.INTER_AREA)
    assert np.abs(a - lens.correct(small, WIDE, lens.profile(WIDE))).mean() < 0.004


def test_lens_by_hand():
    img = np.full((400, 600, 3), 0.2, np.float32)
    img[30:33] = 1
    for amount in (-100, 100):
        out = lens.correct(img, None, "", amount)
        rows = out[:200, :, 0].argmax(axis=0)
        assert (int(rows[300]) - int(rows[20])) * amount != 0
        assert out.min() > 0.1
    assert lens.correct(np.full_like(img, 0.2), None, "", 0, 100)[0, 0, 0] > 0.4


def test_optics_are_read_from_the_file(shoot):
    p = load_photo(shoot / "IMG_0.dng")
    assert (p.optics.maker, p.optics.camera, p.optics.lens) == ("Test", "Synthetic", "")
    assert p.clean(complete({})) is p.pixels                              # nothing known: nothing changed
    assert metadata.summary(shoot / "IMG_0.dng")["camera"] == "Synthetic"


# ------------------------------------------------------------------ masks
GEOMETRIES = [{}, {"rotate": 90}, {"flip": True, "rotate": 270}, {"angle": 7.5}, {"crop": [0.1, 0.2, 0.9, 0.7]},
              {"rotate": 180, "flip": True, "angle": -4, "crop": [0.2, 0.1, 0.95, 0.8]}]


@pytest.mark.parametrize("shape", GEOMETRIES)
def test_masks_stay_on_their_place(shape):
    """A dot in the photo and a round mask on top of it end up at the same place."""
    img = np.full((400, 600, 3), 0.18, np.float32)
    cv2.circle(img, (330, 180), 12, (1, 1, 1), -1)
    s = complete(shape | {"masks": [{"kind": "radial", "at": [330.5 / 600, 180.5 / 400], "size": [20 / 600, 20 / 400], "feather": 5,
                                     "invert": False, "values": {"exposure": -5}}]})
    pixels = pipeline.geometry(photo(img), s)
    frame = pipeline.Frame((pixels.shape[1], pixels.shape[0]), photo=(600, 400))
    without = pipeline.render(pixels, s | {"masks": None}, 5200, 0, frame)[..., 1].astype(int)
    masked = pipeline.render(pixels, s, 5200, 0, frame)[..., 1].astype(int)
    assert without.max() > 200 and masked.max() < without.max() - 60
    ys, xs = np.nonzero(np.abs(without - masked) > 40)
    yd, xd = np.nonzero(without > 200)
    assert abs(ys.mean() - yd.mean()) < 0.7 and abs(xs.mean() - xd.mean()) < 0.7


def test_masks_look_the_same_in_a_part_of_the_photo():
    img = np.asarray(picture((900, 600)), np.float32) / 255
    s = complete({"masks": [{"kind": "linear", "a": [0.3, 0.1], "b": [0.7, 0.8], "invert": False, "values": {"exposure": 1, "temp": 40}}]})
    whole = pipeline.render(img, s, 5200, 0, pipeline.Frame((900, 600), photo=(900, 600))).astype(int)
    part = pipeline.render(img[100:400, 200:600].copy(), s, 5200, 0, pipeline.Frame((900, 600), (200, 100), photo=(900, 600))).astype(int)
    assert np.abs(whole[120:380, 220:580] - part[20:280, 20:380]).max() <= 2


def test_brush_erase_and_invert():
    line = {"size": 0.05, "feather": 0, "erase": False, "points": [[0.2, 0.5], [0.8, 0.5]]}
    mask = {"kind": "brush", "strokes": [line], "values": {}}
    drawn = local.draw(mask, (6000, 4000))
    assert drawn[341, 512] == 1 and drawn[100, 512] == 0
    assert abs((drawn[:, 512] > 0.5).sum() - 0.1 * 1024) < 3
    gone = local.draw(mask | {"strokes": [line, line | {"erase": True, "points": [[0.5, 0.5]]}]}, (6000, 4000))
    assert gone[341, 512] == 0 and gone[341, 300] == 1
    assert local.draw(mask | {"invert": True}, (6000, 4000))[341, 512] == 0


def test_subject_mask():
    rgb = np.asarray(picture())
    found = vision.outline(rgb)
    mask = local.draw({"kind": "subject"} | local.found_mask(found), (900, 600))
    h, w = mask.shape
    assert mask[int(h * 0.5), int(w * 0.55)] > 0.8 and mask[: h // 6].max() < 0.2


def test_masks_in_the_export_and_store(shoot):
    path = shoot / "IMG_0.dng"
    dark = complete({"masks": [{"kind": "linear", "a": [0.0, 0.5], "b": [1.0, 0.5], "invert": False, "values": {"exposure": -4}}],
                     "spots": [[0.2, 0.2, 0.02, 0.3, 0.2]]})
    out, plain = export.develop(path, dark).astype(int), export.develop(path, complete({})).astype(int)
    assert out[:, :20].mean() < plain[:, :20].mean() - 60 and abs(out[:, -20:].mean() - plain[:, -20:].mean()) < 2
    store = Store()
    store.save_edit(path, dark, set())
    assert json.dumps(store.edit(path)[0]) == json.dumps(dark)
    store.save_preset("mine", dark)
    assert store.presets()["mine"] == {}                                  # masks belong to one photo
    store.close()


# ------------------------------------------------------------------ healing
def test_healing_on_a_gradient():
    y, x = np.mgrid[0:600, 0:900].astype(np.float32)
    sky = np.stack([0.2 + x / 3000, 0.3 + y / 2000, 0.5 + x / 4000], axis=-1)
    dusty = sky.copy()
    for at in ((300, 200), (360, 200), (5, 5)):                           # two close together, one in the corner
        cv2.circle(dusty, at, 8, (0.05, 0.05, 0.05), -1)
    spots = []
    for at in ((300, 200), (360, 200), (5, 5)):
        place = (at[0] + 0.5) / 900, (at[1] + 0.5) / 600, 12 / 900
        spots.append([*place, *local.find_source(local.heal(dusty, spots), *place)])
    healed = local.heal(dusty, spots)
    assert np.abs(healed - sky).max() < 0.01
    assert (healed[400:] == sky[400:]).all() and dusty[200, 300, 0] < 0.1                  # the original stays


def test_healing_is_kept_with_the_photo():
    p = photo(np.random.default_rng(1).random((300, 400, 3)))
    s = complete({"spots": [[0.5, 0.5, 0.03, 0.7, 0.5]]})
    assert p.clean(s) is p.clean(s) and p.clean(complete({})) is p.pixels


# ------------------------------------------------------------------ removing objects, better skies
def _sky_with_plane() -> np.ndarray:
    """Linear pixels: a blue gradient with a little grain, and a dark aircraft."""
    y = np.linspace(0, 1, 600, dtype=np.float32)[:, None, None]
    img = np.array([0.10, 0.20, 0.42], np.float32) * (0.7 + 0.5 * y) * np.ones((600, 900, 3), np.float32)
    img += np.random.default_rng(2).normal(0, 0.004, img.shape).astype(np.float32)
    cv2.fillPoly(img, [np.array([[380, 300], [520, 290], [560, 300], [520, 310], [470, 380], [440, 380], [460, 312]])], (0.02, 0.02, 0.02))
    return img


@pytest.mark.parametrize("whole", (False, True))
def test_removing_an_object(whole):
    img = _sky_with_plane()
    points = [[0.5, 0.5], [0.58, 0.5]] if whole else [[0.41, 0.5], [0.63, 0.5], [0.5, 0.63]]
    stroke = {"size": 0.02 if whole else 0.04, "feather": 0, "erase": False, "points": points}
    piece = local.remove(img, {"kind": "brush", "strokes": [stroke]}, whole)
    out = local.without(img, [piece])
    clean = img[0:600, 100:101]
    assert np.abs(out[285:390, 370:570] - clean[285:390]).mean() < 0.02                     # sky where the aircraft was
    assert (out[:200] == img[:200]).all() and (out[:, :250] == img[:, :250]).all()          # nothing else changed
    grain = lambda a: (a - cv2.GaussianBlur(a, (0, 0), 1.2)).std()
    assert 0.5 < grain(out[300:308, 470:520]) / grain(img[300:308, 700:750]) < 2
    double = local.without(cv2.resize(img, None, fx=2, fy=2), [piece])                       # an export has more pixels
    assert np.abs(cv2.resize(double, (900, 600), interpolation=cv2.INTER_AREA) - out).mean() < 0.003
    assert len(json.dumps(piece)) < 400_000


def test_removing_nothing_or_nearly_everything():
    img = _sky_with_plane()
    stroke = {"size": 0.9, "feather": 0, "erase": False, "points": [[0.5, 0.5]]}
    assert local.remove(img, {"kind": "brush", "strokes": []}) is None
    assert local.remove(img, {"kind": "brush", "strokes": [stroke]}) is None
    edge = local.remove(img, {"kind": "brush", "strokes": [stroke | {"size": 0.02, "points": [[0.0, 0.0], [0.05, 0.0]]}]}, False)
    assert np.isfinite(local.without(img, [edge])).all()


@pytest.mark.parametrize("colour_, kind, slider", [((105, 150, 200), "blue", "saturation"), ((170, 172, 175), "grey", "contrast"),
                                                   ((240, 160, 90), "warm", "vibrance")])
def test_better_sky(colour_, kind, slider):
    rgb = np.full((600, 900, 3), colour_, np.uint8)
    rgb[:300] = np.clip(rgb[:300] * np.linspace(0.9, 1, 300)[:, None, None], 0, 255).astype(np.uint8)
    cv2.fillPoly(rgb, [np.array([[380, 300], [520, 290], [560, 300], [520, 310], [470, 380], [440, 380], [460, 312]])], (30, 30, 30))
    found = vision.sky(rgb)
    at = cv2.resize(found, (900, 600))
    assert at[100:250, 100:800].mean() > 0.8 and at[300:304, 480:520].mean() < 0.4
    values, why = suggest.better_sky(rgb, found)
    assert why.startswith(kind) and values[slider] > 0 and set(values) <= set(LOCAL)


def test_vapour_brings_out_soft_white_veils_only():
    y, x = np.mgrid[0:600, 0:900].astype(np.float32)
    img = np.full((600, 900, 3), (0.12, 0.22, 0.42), np.float32)
    img += np.random.default_rng(1).normal(0, 0.004, (600, 900, 1)).astype(np.float32)
    cv2.rectangle(img, (400, 280), (560, 330), (0.05, 0.05, 0.05), -1)                     # the wing
    cv2.rectangle(img, (430, 300), (520, 303), (0.7, 0.7, 0.7), -1)                        # a white line on it
    cloud = 0.25 * np.exp(-((x - 480) / 60) ** 2 - ((y - 255) / 18) ** 2)[..., None]       # condensation above it
    img = (img * (1 - cloud) + cloud).astype(np.float32)
    look = lambda **s: pipeline.render(img, complete({"sharpen": 0, "noise_colour": 0} | s), 5200, 0).astype(float)
    plain, more = look(), look(vapour=80)
    gain = more - plain
    assert gain[250:260, 470:490].mean() > 12 and more[250:260, 470:490].max() < 253
    assert abs(gain[450:, :300].mean()) < 1.5 and gain[310:325, 410:550].mean() < 3        # neither plain sky nor wing
    assert more[450:, :300].std(axis=(0, 1)).max() < plain[450:, :300].std(axis=(0, 1)).max() * 1.5
    assert gain[335:350, 410:550].mean() < 2 and gain[290:320, 370:396].mean() < 2         # no glow beside the dark wing
    around = vision.around(plain.astype(np.uint8))
    assert around[around.shape[0] * 255 // 600, around.shape[1] * 480 // 900] > 0.6 and around[-5:, :5].max() < 0.1


def test_no_sky_indoors():
    rng = np.random.default_rng(3)
    room = np.full((600, 900, 3), (70, 45, 30), np.uint8)
    for _ in range(300):
        x, y = rng.integers(0, 850), rng.integers(0, 550)
        cv2.rectangle(room, (int(x), int(y)), (int(x) + 60, int(y) + 50), rng.integers(0, 160, 3).tolist(), -1)
    found = vision.sky(room)
    assert found is None or found.mean() < 0.15


# ------------------------------------------------------------------ looks and art
def test_every_look_that_comes_with_the_app():
    kinds = looks.groups()
    assert sum(map(len, kinds.values())) > 130 and len(kinds["Colour film"]) > 30
    grey = np.stack([np.linspace(0, 1, 32, dtype=np.float32)] * 3, axis=-1)[None]
    colour = np.random.default_rng(1).random((20, 20, 3)).astype(np.float32)
    for name in (n for names in kinds.values() for n in names):
        out = looks.apply(grey, name, 100)[0].mean(axis=1)
        assert np.isfinite(out).all() and np.abs(looks.apply(colour, name, 100) - colour).max() > 0.02, name
        assert out[-4] > out[2] or "olarization" in name, name
    for name in kinds["Black & white film"]:
        assert np.ptp(looks.apply(colour, name, 100), axis=2).mean() < 0.06, name
    assert (looks.apply(colour, "film:Gone", 100) == colour).all()


ART = [{"art": n} for n in art.STYLES] + [{"blur": 60}, {"glow": 80}, {"halation": 100}, {"fade": 80}, {"leak": 80}, {"border": -50}]


@pytest.mark.parametrize("settings", ART, ids=str)
def test_art_is_the_same_in_a_part_of_the_photo(settings):
    img = np.asarray(picture((900, 600)), np.float32) / 255
    cv2.circle(img, (450, 200), 9, (3, 3, 3), -1)
    s = complete(settings)
    whole = pipeline.render(img, s, 5200, 0).astype(int)
    assert np.abs(whole - pipeline.render(img, complete({}), 5200, 0)).max() > 15
    part = pipeline.render(img[100:500, 150:750].copy(), s, 5200, 0, pipeline.Frame((900, 600), (150, 100))).astype(int)
    assert np.abs(whole[180:420, 230:670] - part[80:320, 80:520]).mean() < 0.5


def test_background_blur_leaves_no_halo():
    """Blur everything but a bright subject: its light must not leak into the background."""
    img = np.full((400, 600, 3), 0.1, np.float32)
    cv2.circle(img, (300, 200), 60, (0.9, 0.9, 0.9), -1)
    mask = {"kind": "radial", "at": [0.5, 0.5], "size": [64 / 600, 64 / 400], "feather": 1, "invert": True, "values": {"blur": 100}}
    s = complete({"masks": [mask], "sharpen": 0})
    out = pipeline.render(img, s, 5200, 0, pipeline.Frame((600, 400), photo=(600, 400))).astype(int)
    assert abs(out[200, 368, 0] - out[200, 590, 0]) < 6 and out[200, 300, 0] > 200


# ------------------------------------------------------------------ LUTs for log video
def _write_cube(path, transform, n=33):
    axis = np.linspace(0, 1, n)
    rows = [transform(np.array([r, g, b])) for b in axis for g in axis for r in axis]
    path.write_text(f"LUT_3D_SIZE {n}\n" + "\n".join(" ".join(f"{v:.6f}" for v in row) for row in rows))
    return path


def test_log_lut_is_not_too_strong(tmp_path):
    """A standard S-Log3 to normal contrast LUT keeps a normal picture normal."""
    def to_normal(v):
        light = np.where(v >= 171.2102946929 / 1023, 10 ** ((v * 1023 - 420) / 261.5) * 0.19 - 0.01, 0)
        return np.clip(light / (light + 0.35) * 1.06, 0, 1) ** (1 / 2.2)

    name = looks.add_lut(_write_cube(tmp_path / "Sony SLog3 Film.cube", to_normal))
    assert looks.made_for(name) == "S-Log3"
    grey = np.stack([np.linspace(0, 1, 64, dtype=np.float32)] * 3, axis=-1)[None]
    good = looks.apply(grey, f"lut:{name}", 100)
    looks.set_made_for(name, "")
    wrong = looks.apply(grey, f"lut:{name}", 100)
    assert np.abs(good - grey).mean() < 0.12 < np.abs(wrong - grey).mean()
    assert good[0, -1].min() > 0.9 and good[0, 0].max() < 0.1                             # white and black stay


@pytest.mark.parametrize("name,log", [("ARRI_LogC3_to_Rec709", "LogC3"), ("VLog-Vivid", "V-Log"), ("Canon Log 3 Neutral", "C-Log3"),
                                      ("F-Log2 Eterna", "F-Log2"), ("FLog_Classic", "F-Log"), ("DJI D-Log Rec709", "D-Log"),
                                      ("Rec709 to S-Log3", ""), ("Vlogger summer catalog", ""), ("Kodak 2383", "")])
def test_guessing_what_a_lut_is_for(name, log):
    assert looks._guess(Path(f"{name}.png")) == log
