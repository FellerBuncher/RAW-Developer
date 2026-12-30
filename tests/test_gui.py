"""The window, driven the way a person would, with real (synthetic) RAW files."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEventLoop, QPointF, Qt, QTimer
from PySide6.QtGui import QShortcut
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QMenu, QMessageBox, QPushButton

from raw_developer import lens, looks, restore, safe, sidecar, updater, vision
from raw_developer.gui import app as gui
from raw_developer.gui import theme
from raw_developer.gui.auto import AutoDialog
from raw_developer.gui.canvas import keep_ratio
from raw_developer.gui.dialogs import ExportDialog, PreferencesDialog
from raw_developer.gui.session import Session
from raw_developer.lens import Optics
from raw_developer.params import PARAMS, complete, defaults
from raw_developer.store import ExportOptions, Preferences, Store

from .conftest import picture, write_dng


def until(condition, seconds=20):
    """Let the app run until something is true. Uses Qt's own loop: QTest.qWait starves the worker threads."""
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "timed out"
        loop = QEventLoop()
        QTimer.singleShot(15, loop.quit)
        loop.exec()


@pytest.fixture(scope="session")
def qt():
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, "#f5a623", "dark")
    return app


@pytest.fixture
def window(qt, shoot, monkeypatch):
    monkeypatch.setattr(updater, "check", lambda current: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(str(a[2:])))
    w = gui.MainWindow(Store())
    w.show()
    w.open_path(shoot)
    until(lambda: w.session and w.session.photo and w.tags.photos and w.canvas.whole.get("after"))
    yield w
    w.close()


def go(w, row):
    w.strip.step(row - w.strip.currentIndex().row())
    until(lambda: w.session.photo)


def names(w):
    return [p.stem for p in w.model.photos]


def test_opens_folder_and_reads_raw_sorter(window):
    assert names(window) == ["IMG_0", "IMG_1", "IMG_2"]
    assert window.model.ratings[window.photos[0]] == 5
    go(window, 1)
    assert window.session.settings["exposure"] == 1.3             # RAW Sorter's correction of the dark photo


def test_search_and_stars(window):
    window.top.search.setText("phantom")
    until(lambda: names(window) == ["IMG_0"])
    assert '"F-4 Phantom"' in window.top.words.stringList()
    window.top.search.setText("nothing like this")
    until(lambda: names(window) == [])
    assert window.session is None and "No photo matches" in window.canvas.message
    window.top.search.clear()
    until(lambda: len(names(window)) == 3)
    window.top.stars.setCurrentIndex(3)
    until(lambda: names(window) == ["IMG_0", "IMG_1"])


def test_slider_by_mouse_is_one_undo_step(window):
    track = window.side.rows["exposure"].track
    QTest.mousePress(track, Qt.MouseButton.LeftButton, pos=track.rect().center())
    for x in (10, 20, 40):
        QTest.mouseMove(track, track.rect().center() + QPointF(x, 0).toPoint())
    QTest.mouseRelease(track, Qt.MouseButton.LeftButton, pos=track.rect().center() + QPointF(40, 0).toPoint())
    assert window.session.settings["exposure"] > 0.5
    window.undo()
    assert window.session.settings["exposure"] == 0 and track.value == 0 and not window.session.can_undo
    window.redo()
    assert window.session.settings["exposure"] > 0.5
    QTest.mouseDClick(track, Qt.MouseButton.LeftButton, pos=track.rect().center())
    assert window.session.settings["exposure"] == 0


def test_typing_values(window):
    row = window.side.rows["temp"]
    assert row.edit.text().endswith("K")
    row.edit.selectAll()
    QTest.keyClicks(row.edit, "8000")
    QTest.keyClick(row.edit, Qt.Key.Key_Return)
    assert window.session.settings["temp"] > 20 and abs(int(row.edit.text().split()[0]) - 8000) < 60
    row = window.side.rows["contrast"]
    row.edit.selectAll()
    QTest.keyClicks(row.edit, "999")
    QTest.keyClick(row.edit, Qt.Key.Key_Return)
    assert window.session.settings["contrast"] == 100


def test_suggest_all_one_and_panel(window):
    window.side.rows["clarity"].spark.click()
    until(lambda: window.session.settings["clarity"] != 0)
    assert window.session.touched == {"clarity"}
    window.side.ai.click()
    until(lambda: len(window.session.touched) > 10)
    assert "Aviation" in window.side.scene.text()
    assert window.side.rows["texture"].track.suggestion == window.session.advice.values["texture"]
    assert not window.session.by_hand and "grain" not in window.session.touched
    window.undo()
    assert window.session.touched == {"clarity"}


def test_suggest_all_leaves_locked_sliders_alone(window):
    window.prefs.ai_off = ["texture"]
    window.side.ai.click()
    until(lambda: "clarity" in window.session.touched)
    assert window.session.settings["texture"] == 0


def test_corrections_are_learned_and_come_back(window):
    window.side.ai.click()
    until(lambda: window.session.touched)
    suggested = window.session.settings["clarity"]
    window.change({"clarity": suggested + 40})
    go(window, 2)
    until(lambda: len(window.store.taste()) == 1)
    window.side.ai.click()
    until(lambda: window.session.touched)
    assert window.session.settings["clarity"] >= suggested + 10
    assert "Your taste from 1" in window.side.why.text()


def test_suggest_for_selected_photos(window):
    window.strip.selectAll()
    assert "3 photos" in window.side.ai.text()
    window.side.ai.click()
    until(lambda: len(window.store.edited()) >= 2 and window.session.touched and not window._exporting)
    settings, touched = window.store.edit(window.photos[2])
    assert settings["clarity"] != 0 and "clarity" in touched


def test_edits_are_saved_and_xmp_on_request(window):
    window.prefs.write_xmp = True
    window.change({"exposure": 0.7})
    first = window.session.path
    go(window, 2)
    assert Store().edit(first)[0]["exposure"] == 0.7
    assert sidecar.read(first).exposure == 0.7 and sidecar.read(first).rating == 5
    go(window, 0)
    assert window.side.rows["exposure"].track.value == 0.7


def test_zoom_loads_full_resolution(window):
    window.canvas.set_zoom(3.0)
    until(lambda: window.canvas.detail.get("after") is not None and window.session.full)
    assert window.session.full.pixels.shape[1] == 640
    window.canvas.toggle_zoom()
    assert window.canvas.zoom is None


def test_before_and_split(window):
    window.change({"exposure": 2})
    window.top.split.click()

    def grey(side):
        image = window.canvas.whole.get(side)
        return image.pixelColor(20, 20).lightness() if image else None

    until(lambda: grey("before") and grey("after") and grey("after") > grey("before") + 20)
    window.top.before.click()
    assert window.canvas.compare == "before" and not window.top.split.isChecked()


def test_crop_turn_and_mirror(window):
    window.side.crop.crop.click()
    window.side.crop.ratio.setCurrentText("1 : 1")
    x0, y0, x1, y1 = window.session.settings["crop"]
    assert (x1 - x0) * 640 == pytest.approx((y1 - y0) * 428, abs=1)
    window.side.crop.crop.click()
    until(lambda: window.canvas.crop is None and abs(window.canvas.full[0] - window.canvas.full[1]) <= 1)
    window.reset(["*"])
    window.side.crop.suggest.emit()
    until(lambda: window.session.settings["crop"])
    window.side.crop.turn.emit(True)
    assert window.session.settings["rotate"] == 90


def test_looks_and_curve(window):
    window.side.looks.buttons["Vivid"].click()
    assert window.session.settings["look"] == "Vivid" and window.side.looks.buttons["Vivid"].isChecked()
    window.side.curve.changed.emit("curve", [[0, 0], [0.5, 0.7], [1, 1]], True)
    assert window.session.settings["curve"][1] == [0.5, 0.7]
    window.reset(["curve", "look"])
    assert window.session.settings["look"] is None and window.side.curve.graph.points == [[0, 0], [1, 1]]


def test_copy_paste_and_presets(window):
    window.change({"contrast": 33, "crop": [0, 0, 0.5, 0.5]})
    window.copy_settings()
    window.store.save_preset("Mine", window.session.settings)
    window.strip.selectAll()
    window.paste_settings()
    other = window.store.edit(window.photos[2])[0]
    assert other["contrast"] == 33 and other["crop"] is None and window.session.settings["crop"]


def test_export(window, tmp_path):
    window.change({"exposure": 1.0})
    window.save()
    window.prefs.export = ExportOptions(folder=str(tmp_path / "jpg"), quality=80)
    window.export_photos(list(window.photos), window.prefs.export)
    until(lambda: not window._exporting)
    files = sorted((tmp_path / "jpg").iterdir())
    assert [f.name for f in files] == ["IMG_0.jpg", "IMG_1.jpg", "IMG_2.jpg"]
    shown = window.canvas.whole["after"]
    saved = np.asarray(Image.open(files[0]).resize((shown.width(), shown.height())))
    colour = shown.pixelColor(30, 30)
    assert np.abs(saved[28:33, 28:33].mean((0, 1)) - [colour.red(), colour.green(), colour.blue()]).max() < 6      # as on screen
    until(lambda: window.model.state[window.photos[0]] == "exported")
    until(lambda: len(window.store.taste()) == 1)


def test_dialogs(window):
    d = ExportDialog(window, Preferences(export=ExportOptions(long_edge=1234, space="Adobe RGB")), 2)
    assert d.result_options() == ExportOptions(long_edge=1234, space="Adobe RGB", watermark="")
    p = PreferencesDialog(window, window.prefs, window.store)
    before = p.result_preferences()
    assert before.ai_off == [] and before.hidden_panels == []
    p.panels.item(0).setCheckState(Qt.CheckState.Unchecked)
    p.strength.setValue(60)
    after = p.result_preferences()
    assert after.hidden_panels == ["light"] and after.ai_strength == 60
    window.side.build(after)
    assert set(window.side.rows) == set(PARAMS)


def test_unreadable_photo_is_reported(window, shoot):
    (shoot / "IMG_3.dng").write_bytes(b"II*\0nothing useful")
    window.open_path(shoot, shoot / "IMG_3.dng")
    until(lambda: "cannot be opened" in window.canvas.message)
    window.side.ai.click()
    go(window, 0)


def test_update_button(window, monkeypatch, tmp_path):
    release = updater.Release("v99.0", "https://example.test", "0" * 64)
    setup = tmp_path / updater.ASSET
    setup.write_bytes(b"x")
    started = []
    monkeypatch.setattr(updater, "check", lambda current: release)
    monkeypatch.setattr(updater, "installed", lambda: True)
    monkeypatch.setattr(updater, "download", lambda r, p: setup)
    monkeypatch.setattr(updater, "install", lambda path, relaunch: started.append((path, relaunch)))
    window.updates.check(quiet=True)
    until(lambda: window.update_button.isVisible())
    assert window.update_button.text() == "Restart to update to v99.0"
    window.update_button.click()
    assert started == [(setup, True)] and not window.isVisible()


def test_without_the_scene_model_it_still_suggests(window, monkeypatch):
    def offline(**_):
        raise OSError("offline")
    monkeypatch.setattr(vision, "ready", lambda: False)
    monkeypatch.setattr(vision, "download", offline)
    window.side.ai.click()
    until(lambda: window.session.touched)


def test_second_start_hands_its_folder_to_the_first(qt, monkeypatch):
    user = f"test-{time.time_ns()}"
    monkeypatch.setattr(gui.getpass, "getuser", lambda: user)
    first = gui.SingleInstance()
    assert not first.hand_over([])
    first.listen()
    got = []
    first.received.connect(got.append)
    program = ("import sys, getpass; getpass.getuser = lambda: sys.argv[1]\n"
               "from PySide6.QtCore import QCoreApplication; app = QCoreApplication([])\n"
               "from raw_developer.gui.app import SingleInstance\n"
               "sys.exit(0 if SingleInstance().hand_over(sys.argv[2:]) else 3)")
    second = subprocess.Popen([sys.executable, "-c", program, user, "D:/Photos", "--select", "a.cr2"])
    until(lambda: got and second.poll() is not None)
    assert got == [["D:/Photos", "--select", "a.cr2"]] and second.returncode == 0


def test_long_names_do_not_widen_the_window(window):
    before = window.minimumSizeHint().width()
    window.info.setText("a very long lens name " * 40)
    assert window.minimumSizeHint().width() == before and window.minimumSizeHint().height() <= 700


def test_quarter_turns_return_home(shoot):
    s = Session(shoot / "IMG_0.dng", complete({"crop": [0.1, 0.2, 0.5, 0.9], "flip": True, "angle": 2}))
    for _ in range(4):
        s.change(s.turned(True))
    assert s.settings["crop"] == pytest.approx([0.1, 0.2, 0.5, 0.9]) and s.settings["rotate"] == 0
    s.change(s.mirrored())
    s.change(s.mirrored())
    assert s.settings["flip"] and s.settings["angle"] == 2 and s.settings["crop"] == pytest.approx([0.1, 0.2, 0.5, 0.9])
    assert not Session(shoot, defaults()).can_undo


def test_keep_ratio():
    x0, y0, x1, y1 = keep_ratio([0.1, 0.1, 0.9, 0.5], 1.0, 1, 1)
    assert (x0, y0) == (0.1, 0.1) and x1 - x0 == pytest.approx(y1 - y0)


def test_a_jpeg_that_was_handed_over_is_shown(window, shoot):
    picture().save(shoot / "phone.jpg")
    window.open_path(shoot, shoot / "phone.jpg")
    until(lambda: window.session and window.session.path.name == "phone.jpg" and window.session.photo)
    assert len(window.photos) == 4


def on_photo(w, x, y):
    """Where a place of the untouched photo is in the canvas."""
    return w.canvas._tool().view.map(QPointF(x, y)).toPoint()


def drag(w, start, *stops, button=Qt.MouseButton.LeftButton):
    QTest.mousePress(w.canvas, button, pos=start)
    for p in stops:
        QTest.mouseMove(w.canvas, p)
    QTest.mouseRelease(w.canvas, button, pos=stops[-1] if stops else start)


def test_gradient_mask_by_mouse(window):
    side = window.side.local
    window.change({"crop": [0.1, 0.1, 0.9, 0.9], "rotate": 90})
    side.add("linear")
    assert side.active and len(window.session.settings["masks"]) == 1
    a = side.mask["a"]
    drag(window, on_photo(window, *a), on_photo(window, 0.3, 0.5), on_photo(window, 0.4, 0.6))
    assert np.allclose(side.mask["a"], (0.4, 0.6), atol=0.01)
    before = window.canvas.whole["after"]
    side.rows["exposure"].reset()
    side.rows["exposure"].track._move(-4)
    side.rows["exposure"].track.released.emit()
    assert not side.active and window.session.settings["masks"][0]["values"]["exposure"] == -4
    until(lambda: window.canvas.whole["after"] is not before)
    window.undo()
    window.undo()
    assert side.mask["a"] == a or side.mask["values"].get("exposure", 0) == 0
    while window.session.can_undo:
        window.undo()
    assert side.mask is None and not side.rows["exposure"].isVisibleTo(side)


def test_brush_stroke_is_one_step_and_circle_can_be_resized(window):
    side = window.side.local
    side.add("brush")
    points = [on_photo(window, x, 0.4) for x in (0.2, 0.3, 0.4, 0.5)]
    drag(window, *points)
    assert len(side.mask["strokes"]) == 1 and len(side.mask["strokes"][0]["points"]) == 4
    window.undo()
    assert side.mask["strokes"] == []
    side.add("radial")
    wide = side._handles()["wide"]
    drag(window, on_photo(window, wide.x(), wide.y()), on_photo(window, 0.9, 0.5))
    assert abs(side.mask["size"][0] - 0.4) < 0.01
    assert side.list.count() == 2
    window.side.crop.crop.click()
    assert not side.active and window.canvas.crop is not None


def test_healing_by_mouse(window):
    side = window.side.local
    window.side.crop.crop.click()
    side.heal.click()
    assert window.canvas.crop is None
    drag(window, on_photo(window, 0.2, 0.2))
    (x, y, r, sx, sy), = window.session.settings["spots"]
    assert np.allclose((x, y), 0.2, atol=0.01) and (sx, sy) != (x, y)
    drag(window, on_photo(window, sx, sy), on_photo(window, 0.4, 0.3))
    assert np.allclose(window.session.settings["spots"][0][3:], (0.4, 0.3), atol=0.01)
    drag(window, on_photo(window, x, y), button=Qt.MouseButton.RightButton)
    assert window.session.settings["spots"] is None
    QTest.keyClick(window, Qt.Key.Key_Escape)
    until(lambda: not side.active)


def test_subject_mask(window):
    window.find("subject")
    until(lambda: window.session.settings["masks"])
    assert window.session.settings["masks"][0]["kind"] == "subject" and window.side.local.active


def test_masks_are_not_copied_but_lens_is(window):
    window.side.local.add("radial")
    window.change({"lens": False, "contrast": 20})
    window.copy_settings()
    go(window, 1)
    window.paste_settings()
    s = window.session.settings
    assert s["masks"] is None and s["lens"] is False and s["contrast"] == 20


def test_choosing_a_lens_profile(window):
    tools, photo = window.side.lens, window.session.photo
    photo.optics = Optics("Canon", "Canon EOS 7D Mark II", "150-600mm F5-6.3 DG OS HSM | Sports 014", 600, 6.3)
    window.side.show_photo(photo)
    assert not tools.isHidden() and tools.list.currentText().startswith("No profile for")
    before = window.canvas.whole["after"]
    tools.list.setCurrentIndex(2)
    tools.list.activated.emit(2)
    assert lens.profile(photo.optics) == "Sigma 150-600mm f/5-6.3 DG OS HSM | C"
    until(lambda: window.canvas.whole["after"] is not before)
    assert not np.array_equal(photo.clean(window.session.settings), photo.pixels)


def test_overexposure_and_focus_overlays(window):
    canvas, side = window.canvas, window.side
    canvas.focus = [[0.5, 0.5, 0.1, 0.1]]
    red = lambda: sum((c := shot.pixelColor(x, y)).red() > 200 and c.green() < 90 and c.blue() < 90
                      for x in range(0, shot.width(), 3) for y in range(0, shot.height(), 3))
    window.change({"exposure": 3})
    until(lambda: window.side.histogram.data is not None and window.side.histogram.data[:, 255].max() > 100)
    shot = canvas.grab().toImage()
    before = red()
    side.clipping.click()
    shot = canvas.grab().toImage()
    assert red() > before + 100 and window.store.load_preferences().show_clipping
    side.clipping.click()
    side.focus.click()
    middle = canvas.picture_rect().center()
    left = canvas.picture_rect().width() * 0.05
    shot = canvas.grab().toImage()
    line = [shot.pixelColor(round(middle.x() - left) + i, round(middle.y())) for i in range(-2, 3)]
    assert any(c.red() > 180 and c.green() < 120 for c in line)
    side.focus.click()


def test_keys_shared_with_raw_sorter(window):
    keys = {s.key().toString(): s for s in window.findChildren(QShortcut)}
    first = window.strip.currentIndex().row()
    keys["Right"].activated.emit()
    assert window.strip.currentIndex().row() == first + 1
    keys["Left"].activated.emit()
    assert window.strip.currentIndex().row() == first
    window.side.rows["contrast"].edit.setFocus()
    assert not keys["Return"].isEnabled() and not keys["Left"].isEnabled() and not keys["F"].isEnabled()
    window.canvas.setFocus()
    assert keys["Return"].isEnabled() and keys["Left"].isEnabled()
    keys["F"].activated.emit()
    assert window.isFullScreen()
    keys["Esc"].activated.emit()
    assert not window.isFullScreen()
    for key, check in (("O", window.side.clipping), ("P", window.side.focus), ("E", window.side.local.remover)):
        keys[key].activated.emit()
        assert check.isChecked()
        keys[key].activated.emit()
    assert "X" not in keys                                  # marks a photo as unsharp in RAW Sorter


def test_better_sky_and_removal(window):
    window.find("sky")
    until(lambda: window.session.settings["masks"] or "no sky" in window.status.text())
    masks = window.session.settings["masks"]
    assert masks and masks[-1]["kind"] == "sky" and masks[-1]["values"] and not window.side.local.active
    tool = window.side.local
    tool.whole.setChecked(False)
    tool.remover.click()
    tool.locate()
    where = lambda x, y: tool.view.map(QPointF(x, y))
    tool.press(where(0.4, 0.4), False)
    tool.move(where(0.45, 0.4))
    window.canvas.grab()
    tool.release(where(0.45, 0.42))
    until(lambda: window.session.settings["removed"])
    after = window.session.settings["masks"]
    assert [m["values"] for m in after] == [m["values"] for m in masks]
    tool.press(where(0.43, 0.41), True)
    assert window.session.settings["removed"] is None


def test_looks_by_kind_and_styles(window):
    view = window.side.looks
    window.change({"look": "film:Kodak Portra 400"})
    assert view.kind.currentText().startswith("Colour film") and view.buttons["film:Kodak Portra 400"].isChecked()
    until(lambda: view.sample is not None)
    assert not view.buttons["film:Kodak Portra 400"].icon().isNull()
    window.side.art.buttons["Oil paint"].click()
    assert window.session.settings["art"] == "Oil paint"
    window.reset(["art"])
    assert window.side.art.buttons[None].isChecked()


def test_what_a_lut_was_made_for_can_be_changed(window, tmp_path):
    file = tmp_path / "Film VLog.cube"
    file.write_text("LUT_3D_SIZE 2\n" + "\n".join(f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    look = f"lut:{looks.add_lut(file)}"
    window.side.looks.reload()
    window.side.looks.show_choice(look)
    assert "V-Log" in window.side.looks.buttons[look].toolTip()
    window.change({"look": look})
    window.side.looks._set_made_for(look, "")
    assert looks.made_for(file.name) == "" and "ordinary" in window.side.looks.buttons[look].toolTip()


# ------------------------------------------------------------------ new in 1.4
def entries(menu):
    return {a.text(): a for a in menu.actions() if a.text()}


def select_all(w):
    w.strip.selectAll()
    until(lambda: len(w.strip.selected()) == 3)


def test_photos_menu_and_matching_a_series(window):
    menu = QMenu()
    window.tools.fill(menu)
    assert not entries(menu)["Merge to HDR"].isEnabled() and entries(menu)["Find and heal dust"].isEnabled()
    window.change({"contrast": 25, "angle": 3})
    select_all(window)
    window.tools.fill(menu)
    entries(menu)["Match 2 others to this photo"].trigger()
    until(lambda: not window._exporting)
    saved = [window.store.edit(p)[0] for p in window.photos[1:]]
    assert all(s["contrast"] == 25 and s["angle"] == 0 for s in saved)


def test_dust_in_one_photo(window):
    px = window.session.photo.pixels
    y, x = np.mgrid[0:px.shape[0], 0:px.shape[1]]
    px *= (1 - 0.25 * np.exp(-(((x - 60) ** 2 + (y - 60) ** 2) / 30) ** 2))[..., None].astype(np.float32)
    window.tools.dust()
    until(lambda: window.session.settings["spots"])
    spot = window.session.settings["spots"][0]
    assert abs(spot[0] * px.shape[1] - 60) < 2 and window.side.local.heal.isChecked()


def test_versions_in_the_window(window, monkeypatch):
    window.change({"exposure": 1.0})
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Mono", True))
    window.tools.new_version()
    window.change({"bw": True})
    assert window.side.versions.text().startswith("Mono")
    window.tools.show_version("Version 1")
    until(lambda: window.session and window.session.photo)
    assert not window.session.settings["bw"] and window.session.settings["exposure"] == 1.0
    menu = QMenu()
    window.tools.fill_versions(menu)
    assert entries(menu)["Version 1"].isChecked() and not entries(menu)["Mono"].isChecked()
    window.export_photos([window.session.path], ExportOptions(str(window.store.folder / "out"), versions=True))
    until(lambda: not window._exporting)
    assert sorted(p.name for p in (window.store.folder / "out").iterdir()) == ["IMG_0-Mono.jpg", "IMG_0-Version 1.jpg"]


def test_masks_by_brightness_and_colour_by_mouse(window):
    tool = window.side.local
    tool.add("colour")
    until(lambda: window.session.settings["masks"])
    on = on_photo(window, 0.1, 0.1)
    QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=on.toPoint() if hasattr(on, "toPoint") else on)
    assert 195 < window.session.settings["masks"][0]["hue"] < 235                         # the blue sky
    window.canvas.grab()                                                                 # paints the red layer
    assert tool._overlay[1].width() and tool.ranges["colour"][0].isVisibleTo(tool) and not tool.inside.isVisibleTo(tool)
    tool.add("light")
    tool.ranges["light"][0].changed.emit("from", 40.0, True)
    assert window.session.settings["masks"][1]["range"] == [0.4, 1.0]


def test_ai_noise_reduction(window, monkeypatch):
    asked = []
    monkeypatch.setattr(restore, "ready", lambda: bool(asked))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(1) or QMessageBox.StandardButton.No)
    window.change({"noise_ai": 80})
    assert asked and window.session.settings["noise_ai"] == 0                              # "No" leaves everything as it was
    monkeypatch.setattr(restore, "prepare", lambda photo, progress: setattr(photo, "quiet", photo.pixels * 0.5))
    until(lambda: window.canvas.whole.get("after"))
    window.change({"noise_ai": 80})
    until(lambda: window.session.photo.quiet is not None and "Noise removed" in window.status.text())
    window.top.split.click()
    until(lambda: window.canvas.whole.get("before") and window.canvas.whole.get("after"))
    grey = lambda side: image.pixelColor(20, 20).lightness() if (image := window.canvas.whole[side]) else 0
    until(lambda: grey("before") > grey("after") + 10)                                     # before is without it
    until(lambda: window.tools._quieting is None)
    monkeypatch.setattr(restore, "prepare", lambda photo, progress: 1 / 0)
    for photo in filter(None, (window.session.photo, window.session.full)):                # the small and the full-size one
        photo.quiet = None
    window.refresh()
    until(lambda: window.session.settings["noise_ai"] == 0)


def test_print_preview(window):
    sky = lambda: image.pixelColor(20, 20).getRgb()[:3] if (image := window.canvas.whole["after"]) else (0, 0, 0)
    before = sky()
    menu = QMenu()
    window._fill_papers(menu)
    entries(menu)["Newspaper"].trigger()
    until(lambda: max(before) - max(sky()) > 15)
    assert window.top.proof.isChecked() and window.prefs.paper == "Newspaper"
    window.top.proof.click()
    until(lambda: abs(max(before) - max(sky())) < 6)


def test_export_with_a_preset(window, tmp_path):
    window.prefs.export.folder = str(tmp_path / "out")
    menu = QMenu()
    window._fill_exports(menu)
    entries(menu)["Print"].trigger()
    until(lambda: not window._exporting)
    assert (tmp_path / "out" / "IMG_0.tif").exists()
    d = ExportDialog(window, window.prefs, 1)
    d.preset.setCurrentText("Instagram")
    d._use_preset(d.preset.currentIndex())
    assert d.result_options().long_edge == 1350 and d.result_options().format == "JPEG"


def test_merging_opens_the_result(window, monkeypatch):
    def fake(paths, tell):
        tell(1, 1)
        return write_dng(paths[0].with_name("IMG_0-HDR.dng"), picture((640, 428)))
    select_all(window)
    window.tools.merge(fake)
    until(lambda: window.session and window.session.path.name == "IMG_0-HDR.dng")


def test_perspective_moves_the_masks_along(window):
    window.change({"vertical": 70, "horizontal": 20})
    window.side.local.add("radial")
    window.canvas.place_tool()
    view, r = window.side.local.view, window.canvas.picture_rect()
    m = window.canvas.placement @ (0.3, 0.7, 1)
    at = view.map(QPointF(0.3, 0.7))
    assert abs(at.x() - r.x() - m[0] / m[2] * r.width()) < 0.5 and abs(at.y() - r.y() - m[1] / m[2] * r.height()) < 0.5
    window.canvas.grab()


def test_start_screen(qt):
    from raw_developer.gui.canvas import WELCOME, Canvas
    canvas, asked = Canvas(), []
    canvas.welcome.open_folder.connect(lambda: asked.append(1))
    canvas.clear(WELCOME)
    assert canvas.welcome.isVisibleTo(canvas)
    canvas.welcome.findChild(QPushButton).click()
    assert asked
    canvas.clear("Loading…")
    assert not canvas.welcome.isVisibleTo(canvas)


def test_folder_browser(window, shoot):
    inner = shoot / "Best"
    inner.mkdir()
    write_dng(inner / "TOP.dng", picture((320, 214), 0.7, 5))
    (shoot / ".hidden").mkdir()
    window.top.browsing.click()
    browser = window.browser
    assert window.view.currentWidget() is browser and window.strip.isHidden() and window.prefs.browsing
    browser.show_folder(shoot)
    browser.show_folder(shoot)                                                 # twice: still one tile for each folder
    until(lambda: browser.folders.count() == 1 and "1 photo" in browser.folders.item(0).text())
    browser.grid.selectAll()                                                   # the selection is that of the strip
    assert len(window.strip.selected()) == 3 and window.side.ai.text().endswith("3 photos")
    browser.folders.itemClicked.emit(browser.folders.item(0))
    until(lambda: names(window) == ["TOP"])
    assert Path(browser.files.filePath(browser.tree.currentIndex())) == inner
    browser.up.click()
    until(lambda: len(names(window)) == 4)                                     # those in the folder inside it too
    row = window.model.index(names(window).index("IMG_2"))
    browser.grid.setCurrentIndex(row)
    browser.grid.activated.emit(row)                         # double-click: develop it
    assert window.view.currentWidget() is window.canvas and not window.strip.isHidden() and not window.prefs.browsing
    until(lambda: window.session.photo)
    assert window.session.path.stem == "IMG_2"


def test_photos_or_folder_from_raw_sorter(window, shoot, tmp_path):
    chosen = tmp_path / "develop.txt"
    chosen.write_text(f"{shoot / 'IMG_2.dng'}\n{shoot / 'IMG_0.dng'}\n{shoot / 'gone.dng'}", "utf-8")
    window.top.browsing.setChecked(True)
    gui._open(window, gui._arguments([str(shoot), "--select", str(shoot / "IMG_0.dng"), "--only", str(chosen), "--from-the-future"]))
    until(lambda: names(window) == ["IMG_2", "IMG_0"])
    assert window.session.path.stem == "IMG_0" and not window.top.browsing.isChecked()
    gui._open(window, gui._arguments([str(shoot), "--select", str(shoot / "IMG_1.dng"), "--browse"]))
    until(lambda: len(names(window)) == 3)
    assert window.session.path.stem == "IMG_1" and window.top.browsing.isChecked()
    gui._open(window, gui._arguments([str(shoot), "--only", str(tmp_path / "missing.txt")]))
    until(lambda: len(names(window)) == 3 and window.session.photo)


def test_looking_for_photos_can_be_stopped(shoot):
    from raw_developer.loader import find_photos
    assert len(find_photos(shoot)) == 3 and find_photos(shoot, wanted=lambda: False) == []


def test_automatic_export_review_and_learn(window, shoot, tmp_path, monkeypatch):
    """The whole route: export everything, delete what you do not like, adjust that photo, and the AI learns from it."""
    inner, out = shoot / "Day 2", tmp_path / "out"
    inner.mkdir()
    write_dng(inner / "IMG_0.dng", picture((320, 214), 0.7, 5))
    window.prefs.images_too = False

    def fill_in(dialog):
        until(lambda: dialog.found.text() == "4 photos")
        dialog.subfolders.setChecked(False)
        until(lambda: dialog.found.text() == "3 photos")
        dialog.subfolders.setChecked(True)
        assert dialog.folder.placeholderText() == str(shoot / "JPEG")
        dialog.folder.setText(str(out))
        dialog.sky.setChecked(False)
        return True

    monkeypatch.setattr(AutoDialog, "exec", fill_in)
    window.export_automatically()
    until(lambda: window._review and len(names(window)) == 4)
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.*"))
    assert files == ["Day 2/IMG_0.jpg", "IMG_0.jpg", "IMG_1.jpg", "IMG_2.jpg"]
    assert window.folder == out and window.top.browsing.isChecked() and window.browser.review.isVisibleTo(window)
    assert window.prefs.last_folder == str(shoot) and not window.top.images.isChecked()            # only for this look
    assert (window.prefs.auto.source, window.prefs.auto.output) == (str(shoot), str(out))
    assert len(window.store.taste()) == 0

    thrown = []

    def trash(name):
        try:
            Path(name).unlink()
        except PermissionError:                             # still being read, like Windows says it
            return False
        thrown.append(Path(name).name)
        return True

    monkeypatch.setattr(gui.QFile, "moveToTrash", trash)
    reading = (out / "IMG_1.jpg").open("rb")
    threading.Timer(0.4, reading.close).start()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: pytest.fail("no need to ask for an exported photo"))
    window.strip.go(out / "IMG_1.jpg")
    window.delete_selected()
    assert thrown == ["IMG_1.jpg"] and (shoot / "IMG_1.dng").exists()
    until(lambda: len(names(window)) == 3 and window.session and window.session.path == out / "IMG_2.jpg")

    window.browser.review.leave.emit()
    until(lambda: window.folder == shoot and len(names(window)) == 4)
    assert not window.browser.review.isVisibleTo(window)
    window.strip.go(shoot / "IMG_1.dng")
    until(lambda: window.session.path == shoot / "IMG_1.dng" and window.session.photo)
    start = window.session.settings                                               # it starts from what the AI made
    assert window.store.is_automatic(window.session.path) and window.session.touched
    window.change({"contrast": start["contrast"] + 40})
    window.strip.go(shoot / "IMG_2.dng")
    until(lambda: len(window.store.taste()) == 1)
    assert not window.store.is_automatic(shoot / "IMG_1.dng")
    example = window.store.taste().examples[0]
    assert example.final["contrast"] - example.neutral["contrast"] > 25


def test_own_files_are_not_deleted_without_asking(window, monkeypatch):
    asked = []
    monkeypatch.setattr(gui.QFile, "moveToTrash", lambda p: pytest.fail("not allowed"))
    monkeypatch.setattr(QMessageBox, "question", lambda *a: (asked.append(a[2]), QMessageBox.StandardButton.No)[1])
    window.delete_selected()
    assert len(asked) == 1 and "your own files" in asked[0] and len(names(window)) == 3


def test_stop_an_export(window, tmp_path):
    window.export_photos(list(window.photos), ExportOptions(folder=str(tmp_path / "jpg")))
    window.stop_button.click()
    until(lambda: not window._exporting)
    assert len(list((tmp_path / "jpg").glob("*.jpg"))) < 3 and window.stop_button.isHidden() and not window._stopping
    window.export_photos(list(window.photos), ExportOptions(folder=str(tmp_path / "again")))
    until(lambda: not window._exporting)
    assert len(list((tmp_path / "again").glob("*.jpg"))) == 3


def test_photos_that_disappear(window, tmp_path, monkeypatch):
    """Thrown away in Explorer, or a card pulled out, while the app is open."""
    window.change({"contrast": 30})
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[2]))
    safe.patiently(os.unlink, window.session.path)
    window.strip.step(1)
    until(lambda: window.session.path.name == "IMG_1.dng" and window.session.photo)
    for photo in list(window.photos):
        if photo.exists():
            safe.patiently(os.unlink, photo)
    window.strip.step(1)
    window.ask_ai(None)
    window.top.browsing.click()
    window.export_photos(list(window.photos), ExportOptions(folder=str(tmp_path / "jpg")))
    until(lambda: not window._exporting)
    assert warned[-1].count("the file is no longer there") == 3
    window._rescan()
    until(lambda: not window.photos)
    window.top.browsing.click()
