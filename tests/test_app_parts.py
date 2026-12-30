"""Suggestions, learning, storage, tags, sidecars, export, updates and the command line."""
import hashlib
import io
import json
import sqlite3
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from raw_developer import automatic, cli, metadata, pipeline, sidecar, updater, vision
from raw_developer.export import export
from raw_developer.learning import Example, Taste
from raw_developer.loader import load_photo
from raw_developer.params import PARAMS, complete, defaults
from raw_developer.store import ExportOptions, Preferences, Store, photo_key
from raw_developer.suggest import Advisor, horizon_angle
from raw_developer.tags import TagIndex, raw_sorter_names, split_query
from raw_developer.vision import Seen

from .conftest import picture, write_dng


@pytest.fixture
def photo_of(tmp_path):
    def make(light=1.0, **kw):
        path = tmp_path / f"{light}{kw}.png".replace(" ", "")
        picture(light=light, **kw).save(path)
        return load_photo(path)
    return make


# ------------------------------------------------------------------ the AI
def test_dark_photo_is_brightened_and_good_one_left_alone(photo_of):
    dark, good = Advisor(photo_of(0.3)).advise(), Advisor(photo_of(1.0)).advise()
    assert dark.values["exposure"] > 0.5 and "dark" in dark.reasons["exposure"]
    assert abs(good.values["exposure"]) < 0.3


def test_suggestion_for_one_slider_uses_the_others(photo_of):
    advisor = Advisor(photo_of(0.3))
    alone = advisor.advise(["shadows"]).values
    assert set(alone) == {"shadows"}
    assert advisor.advise(["shadows"], complete({"exposure": 2.5})).values["shadows"] < alone["shadows"]


def test_strength_scales_and_values_stay_in_range(photo_of):
    advisor = Advisor(photo_of(0.2))
    half, full = advisor.advise(strength=0.5).values, advisor.advise(strength=1).values
    assert 0 < half["exposure"] < full["exposure"]
    assert all(PARAMS[k].lo <= v <= PARAMS[k].hi for k, v in advisor.advise(strength=1.5).values.items())
    assert advisor.advise(strength=0).values["exposure"] == 0


def test_colour_cast_is_reduced(tmp_path):
    a = np.asarray(picture(sky=(150, 150, 150)), np.float32) * np.array([1.12, 1.0, 0.8])
    path = tmp_path / "warm.png"
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path)
    assert Advisor(load_photo(path)).advise(["temp"]).values["temp"] < 0


def test_crop_keeps_the_subject(photo_of):
    x0, y0, x1, y1 = Advisor(photo_of()).crop((900, 600))
    assert x0 < 0.38 and x1 > 0.72 and y0 < 0.4 and y1 > 0.6 and x1 - x0 == pytest.approx(y1 - y0, abs=0.001)
    json.dumps([x0, y0, x1, y1])


def test_horizon():
    y, x = np.mgrid[0:600, 0:900]
    for tilt in (3.0, -2.0, 0.0):
        sea = y > 330 + np.tan(np.radians(tilt)) * (x - 450)
        rgb = np.where(sea[..., None], (30, 60, 90), (190, 210, 235)).astype(np.uint8)
        angle = horizon_angle(rgb)
        assert angle == pytest.approx(-tilt, abs=0.3)
        level = pipeline.straighten(rgb.astype(np.float32), angle)
        edge = [int(np.argmax(level[:, c, 0] < 100)) for c in (150, 750)]
        assert abs(edge[0] - edge[1]) <= 5


# ------------------------------------------------------------------ learning
def seen(scene="aviation", direction=0):
    v = np.zeros(512, np.float32)
    v[direction] = 1
    return Seen(scene, 1.0, v)


def example(delta, scene="aviation", direction=0):
    s = seen(scene, direction)
    return Example(s.scene, s.embedding, {"contrast": 10}, {"contrast": 10 + delta})


def test_taste_grows_with_examples_and_follows_you():
    few = Taste([example(20)]).corrections(seen(), ["contrast"])["contrast"][0]
    many, n = Taste([example(20)] * 10).corrections(seen(), ["contrast"])["contrast"]
    assert 0 < few < many <= 20 and many > 16 and n == 10
    assert Taste([example(0)] * 5).corrections(seen(), ["contrast"]) == {}          # you agreed
    assert Taste([]).corrections(seen(), ["contrast"]) == {}


def test_taste_is_per_kind_of_photo():
    taste = Taste([example(30, "portrait", 5)] * 6 + [example(-30)] * 6)
    assert taste.corrections(seen("portrait", 5), ["contrast"])["contrast"][0] > 15
    assert taste.corrections(seen(), ["contrast"])["contrast"][0] < -15


def test_taste_learns_colour_grading(photo_of):
    keys = {"grade_shadows_hue": 350.0, "grade_shadows_sat": 40.0}
    others = {"grade_shadows_hue": 10.0, "grade_shadows_sat": 40.0}
    s = Advisor(photo_of()).seen
    taste = Taste([Example(s.scene, s.embedding, {}, v) for v in [keys, others] * 6])
    values = Advisor(photo_of()).advise(taste=taste).values
    assert min(values["grade_shadows_hue"], 360 - values["grade_shadows_hue"]) < 10 and values["grade_shadows_sat"] > 25


def test_advice_includes_taste(photo_of):
    advisor = Advisor(photo_of())
    neutral = advisor.advise().values["clarity"]
    taste = Taste([Example("aviation", advisor.seen.embedding, {"clarity": neutral}, {"clarity": neutral + 30})] * 8)
    advice = advisor.advise(taste=taste)
    assert advice.values["clarity"] > neutral + 20 and advice.neutral["clarity"] == neutral
    assert "your taste" in advice.reasons["clarity"]


# ------------------------------------------------------------------ storage
def test_edit_survives_moving_the_photo(shoot, tmp_path):
    store, photo = Store(), shoot / "IMG_0.dng"
    store.save_edit(photo, complete({"exposure": 0.5, "curve": [[0, 0], [0.5, 0.6], [1, 1]]}), {"exposure"})
    moved = photo.rename(tmp_path / photo.name)
    settings, touched = Store().edit(moved)
    assert settings["exposure"] == 0.5 and settings["curve"][1] == [0.5, 0.6] and touched == {"exposure"}
    store.mark_exported(moved)
    assert store.edited() == {photo_key(moved): True}
    store.save_edit(moved, settings, touched)
    assert store.edited() == {photo_key(moved): False}


def test_preferences_and_presets():
    store = Store()
    p = Preferences(ai_strength=70, export=ExportOptions(quality=80))
    store.save_preferences(p)
    assert Store().load_preferences() == p
    (store.folder / "settings.json").write_text('{"ai_strength": "x", "new": 1, "export": {"quality": 77, "zz": 2}}')
    loaded = store.load_preferences()
    assert loaded.ai_strength == 100 and loaded.export.quality == 77
    (store.folder / "settings.json").write_text("[broken")
    assert store.load_preferences() == Preferences()
    store.save_preset("Jets", complete({"clarity": 20, "crop": [0, 0, 0.5, 0.5]}))
    assert store.presets() == {"Jets": {"clarity": 20}}


def test_learned_examples_are_stored(shoot):
    store = Store()
    store.learn(shoot / "IMG_0.dng", example(20))
    store.learn(shoot / "IMG_0.dng", example(30))                    # the same photo again replaces it
    taste = Store().taste()
    assert len(taste) == 1 and taste.examples[0].final == {"contrast": 40}
    assert taste.summary() == [("aviation", "contrast", 30.0, 1)]
    store.forget_taste()
    assert not len(store.taste())


# ------------------------------------------------------------------ RAW Sorter's tags and sidecars
def test_search(shoot):
    index = TagIndex({})
    photos = sorted(shoot.glob("*.dng"))
    index.add(photos)
    find = lambda q, stars=0: [p.stem for p in photos if index.matches(p, q, stars)]
    assert find("phantom") == ["IMG_0"] and find("ANNA") == ["IMG_1"]
    assert find('"f-4 phantom" airshow') == ["IMG_0"] and find("aviation") == ["IMG_0", "IMG_1"]
    assert find("phantom anna") == [] and find("img_2") == ["IMG_2"]
    assert find("", 4) == ["IMG_0"]
    assert index.counts()[0] == ("Airshow & aviation", 2)
    assert split_query('a "b c", d') == ["a", "b c", "d"]


def test_names_from_raw_sorter_database(shoot, tmp_path):
    folder = tmp_path / "sorter"
    folder.mkdir()
    con = sqlite3.connect(folder / "store.db")
    con.executescript("CREATE TABLE names (path TEXT, name TEXT, type TEXT, vec TEXT, kind TEXT, updated REAL);"
                      "CREATE TABLE placements (path TEXT, dest TEXT);")
    now, before = str(shoot / "IMG_2.dng"), "X:/card/IMG_2.dng"
    con.execute("INSERT INTO names VALUES (?, 'Merlin', 'type', '', '', 1)", (before,))
    con.execute("INSERT INTO placements VALUES (?, ?)", (before, now))
    con.commit()
    con.close()
    index = TagIndex()
    index.add([shoot / "IMG_2.dng"])
    assert index.photos[shoot / "IMG_2.dng"].tags == ["Merlin"]
    assert index.elsewhere("merlin", []) == [Path(now)]               # only where it still exists
    assert index.elsewhere("merlin", [Path(now)]) == []
    (folder / "store.db").write_bytes(b"not a database, but long enough to look at")
    assert raw_sorter_names() == {}


def test_edits_follow_a_renamed_photo(shoot, tmp_path):
    """RAW Sorter names photos after their date, and again when their stars change."""
    folder, store = tmp_path / "sorter", Store(tmp_path)
    folder.mkdir()
    first, second, now, other = (shoot / n for n in ("IMG_2.dng", "date_00.dng", "date_01.dng", "IMG_1.dng"))
    con = sqlite3.connect(folder / "store.db")
    con.execute("CREATE TABLE placements (path TEXT, dest TEXT)")
    con.execute("INSERT INTO placements VALUES (?, ?)", (str(first), str(now)))
    con.commit()
    first.rename(second)
    store.save_edit(second, complete({"exposure": 0.7}), {"exposure"})
    store.new_version(second, "Dark")
    second.rename(now)
    store.follow([now, other])                                              # an older RAW Sorter: no trail, no error
    assert store.edit(now) is None
    con.execute("CREATE TABLE trail (path TEXT, dest TEXT)")
    con.execute("INSERT INTO trail VALUES (?, ?)", (str(first), str(second)))
    con.commit()
    con.close()
    store.follow([now, other])
    assert store.edit(now)[0]["exposure"] == 0.7 and store.versions(now) == (["Version 1", "Dark"], "Dark")
    assert store.edit(other) is None
    store.save_edit(now, complete({"exposure": -1}), {"exposure"})
    store.follow([now])                                                     # what you did since stays
    assert store.edit(now)[0]["exposure"] == -1
    store.close()


def test_sidecar_is_extended_not_replaced(shoot):
    photo = shoot / "IMG_1.dng"
    assert sidecar.read(photo) == sidecar.Info(3, ["Airshow & aviation", "Anna"], 1.3)
    for _ in range(2):
        sidecar.write_settings(photo, complete({"exposure": 0.4, "temp": 20, "sat_blue": -5}), 5200)
    text = photo.with_suffix(".xmp").read_text("utf-8")
    assert sidecar.read(photo) == sidecar.Info(3, ["Airshow & aviation", "Anna"], 0.4)
    assert text.count("Exposure2012") == 1 and 'SaturationAdjustmentBlue="-5"' in text and "Temperature" in text
    import xml.dom.minidom
    xml.dom.minidom.parseString(text)
    sidecar.write_settings(shoot / "IMG_2.dng", defaults(), 5200)
    assert sidecar.read(shoot / "IMG_2.dng").exposure == 0


# ------------------------------------------------------------------ export
def test_export(shoot, tmp_path):
    options = ExportOptions(folder=str(tmp_path / "out"), long_edge=300, space="Display P3", name="{date} {name}", watermark="© Me")
    first = export(shoot / "IMG_0.dng", complete({"exposure": 0.3}), options)
    second = export(shoot / "IMG_0.dng", complete({}), options)
    assert first.name == "2026-06-28 IMG_0.jpg" and second.name == "2026-06-28 IMG_0-2.jpg"
    img = Image.open(first)
    assert img.size == (300, 201) and img.info["icc_profile"]
    assert img.getexif()[0x0110] == "Synthetic" and b"F-4 Phantom" in img.info["xmp"]
    assert not list(first.parent.glob("*.part"))


def test_export_never_overwrites_a_jpeg_source(tmp_path):
    source = tmp_path / "a.jpg"
    picture((200, 120)).save(source)
    before = source.read_bytes()
    target = export(source, defaults(), ExportOptions(folder=str(tmp_path)))
    assert target != source and source.read_bytes() == before


def test_canon_cr3_metadata(tmp_path):
    main, details = Image.Exif(), Image.Exif()
    main[0x0110], details[0x8827] = "Canon EOS R7", 800
    box = lambda name, exif: (lambda t: (len(t) + 8).to_bytes(4, "big") + name + t)(exif.tobytes()[6:])
    path = tmp_path / "a.cr3"
    path.write_bytes(b"\0\0\0\x18ftypcrx " + b"\0" * 12 + box(b"CMT1", main) + box(b"CMT2", details))
    assert metadata.summary(path) == {"camera": "Canon EOS R7", "iso": "ISO 800"}
    assert metadata.for_export(path)[0x0110] == "Canon EOS R7"


# ------------------------------------------------------------------ updates
def fake_github(monkeypatch, setup=b"installer", digest=None, version="v9.1.0"):
    digest = digest or "sha256:" + hashlib.sha256(setup).hexdigest()
    release = {"tag_name": version, "body": "notes", "html_url": "page",
               "assets": [{"name": updater.ASSET, "browser_download_url": "https://example.test/setup", "digest": digest}]}

    class Reply(io.BytesIO):
        headers = {"Content-Length": str(len(setup))}

    monkeypatch.setattr(updater, "_get", lambda url, timeout: Reply(json.dumps(release).encode() if url == updater.API else setup))


def canon_file(path, points, on):
    """The part of a CR2 that says where the camera focused."""
    n = len(points)
    bits = [sum(1 << (i % 16) for i in on if i // 16 == k) for k in range((n + 15) // 16)]
    columns = [v for i in (2, 3, 0, 1) for v in (p[i] for p in points)]
    af = struct.pack(f"<{8 + 4 * n + len(bits)}h", 0, 0, n, n, 5000, 4000, 5000, 4000, *columns, *bits)
    table = lambda *tag: struct.pack("<HHHII", 1, *tag) + b"\0" * 4                          # one tag: 18 bytes
    path.write_bytes(b"II*\0" + struct.pack("<I", 8) + table(0x8769, 4, 1, 26) + table(0x927C, 7, 1, 44)
                     + table(0x26, 3, len(af) // 2, 62) + af)
    return path


def test_focus_points(tmp_path):
    file = canon_file(tmp_path / "a.cr2", [(0, 0, 200, 300), (1000, 800, 200, 300), (-500, 0, 200, 300)], [1])
    assert metadata.focus_points(file) == [pytest.approx([0.7, 0.3, 0.04, 0.075])]            # right of the centre and above it
    assert metadata.focus_points(file, 6) == [pytest.approx([0.7, 0.7, 0.075, 0.04])]         # camera turned: top right -> bottom right
    assert metadata.focus_points(file, 5) == [pytest.approx([0.3, 0.3, 0.075, 0.04])]
    assert metadata.focus_points(file, 3) == [pytest.approx([0.3, 0.7, 0.04, 0.075])]
    (tmp_path / "b.cr2").write_bytes(file.read_bytes()[:70])
    assert metadata.focus_points(tmp_path / "b.cr2") == [] == metadata.focus_points(tmp_path / "missing.cr2")


def test_update_is_found_and_verified(monkeypatch):
    fake_github(monkeypatch)
    release = updater.check("9.0.12")
    assert release.version == "v9.1.0" and updater.check("9.1.0") is None and updater.check("10.0") is None
    steps = []
    setup = updater.download(release, lambda *a: steps.append(a))
    assert setup.read_bytes() == b"installer" and steps[-1] == (9, 9)
    assert not updater.installed()


@pytest.mark.parametrize("digest", ["sha256:" + "0" * 64, "md5:1"])
def test_wrong_or_missing_checksum_is_refused(monkeypatch, digest):
    fake_github(monkeypatch, digest=digest)
    with pytest.raises(OSError):
        updater.download(updater.check("1.0"))


# ------------------------------------------------------------------ command line
def test_command_line(shoot, tmp_path, capsys):
    assert cli.main(["export", str(shoot), "-o", str(tmp_path / "out"), "--long-edge", "200"]) == 0
    assert len(list((tmp_path / "out").glob("*.jpg"))) == 3
    assert cli.main(["export", str(shoot), "--preset", "nope"]) == 2
    (shoot / "broken.dng").write_bytes(b"II*\0rubbish")
    assert cli.main(["export", str(shoot / "broken.dng")]) == 1
    assert cli.main(["check"]) == 0


def test_export_keeps_names_and_sub_folders(shoot, tmp_path):
    inner, out = shoot / "Day 2" / "Best", tmp_path / "out"
    inner.mkdir(parents=True)
    other = write_dng(inner / "IMG_0.dng", picture((320, 214), 0.7, 5))
    options, s, taken = ExportOptions(folder=str(out)), defaults(), set()
    assert export(shoot / "IMG_0.dng", s, options, root=shoot, taken=taken) == out / "IMG_0.jpg"
    assert export(other, s, options, root=shoot, taken=taken) == out / "Day 2" / "Best" / "IMG_0.jpg"
    assert export(other, s, replace(options, folder="", format="TIFF"), root=shoot) == shoot / "TIFF" / "Day 2" / "Best" / "IMG_0.tif"
    assert export(other, s, replace(options, folder=""), root=tmp_path / "elsewhere") == inner / "JPEG" / "IMG_0.jpg"
    # a file that exists: a number, replaced, or left alone (and then nothing is developed)
    assert export(other, s, options, root=shoot).name == "IMG_0-2.jpg"
    before = (out / "IMG_0.jpg").read_bytes()
    assert export(shoot / "IMG_0.dng", lambda: pytest.fail("not needed"), replace(options, existing="skip"), root=shoot) is None
    assert (out / "IMG_0.jpg").read_bytes() == before
    assert export(shoot / "IMG_0.dng", complete({"exposure": 2}), replace(options, existing="replace"), root=shoot) == out / "IMG_0.jpg"
    assert (out / "IMG_0.jpg").read_bytes() != before
    # all in one folder: two photos with one name never replace each other, also not the second time
    flat, taken = replace(options, folder=str(tmp_path / "flat"), tree=False, existing="replace"), set()
    assert [export(p, s, flat, root=shoot, taken=taken).name for p in (shoot / "IMG_0.dng", other)] == ["IMG_0.jpg", "IMG_0-2.jpg"]
    flat, taken = replace(flat, existing="skip"), set()
    assert [export(p, s, flat, root=shoot, taken=taken) for p in (shoot / "IMG_0.dng", other)] == [None, None]


def test_automatic_settings(shoot, tmp_path):
    store, prefs = Store(tmp_path), Preferences()
    path = shoot / "IMG_1.dng"
    first = automatic.develop(path, store, prefs, prefs.auto)
    assert store.is_automatic(path) and first["exposure"] != 0 and store.edit(path)[0] == first
    assert len(store.taste()) == 0                                         # nobody looked at it: nothing to learn
    # the taste learned since then is used for what the AI made, not for what you made
    seen = Seen("aviation", 1.0, vision.embed(None))
    for i in range(4):
        store.learn(shoot / f"IMG_{i % 3}.dng", Example("aviation", seen.embedding, {"contrast": 0},
                                                        {"contrast": 60, "look": "Kodak" if i else None, "look_amount": 80}))
    assert automatic.develop(path, store, prefs, prefs.auto)["contrast"] > first["contrast"] + 20
    store.save_edit(path, complete({"contrast": -7}), {"contrast"})
    assert not store.is_automatic(path)
    assert automatic.develop(path, store, prefs, prefs.auto) == complete({"contrast": -7})
    store.close()


def test_learns_the_usual_filter():
    seen = Seen("aviation", 1.0, None)
    chose = lambda look, amount=100: Example("aviation", None, {}, {"look": look, "look_amount": amount})
    old = Example("aviation", None, {}, {"contrast": 5})
    assert Taste([]).look(seen) is None and Taste([old, chose("A")]).look(seen) is None
    assert Taste([old, chose("A", 60), chose("A", 80)]).look(seen) == ("A", 70)
    assert Taste([chose("A"), chose("A"), chose(None), chose(None), chose(None)]).look(seen) is None
    assert Taste([chose("A"), chose("A")]).summary() == [] and Taste([chose("A")] * 3).corrections(seen, ["contrast"]) == {}
