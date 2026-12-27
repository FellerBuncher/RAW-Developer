"""The window, driven the way a person would, with real (synthetic) RAW files."""
import subprocess
import sys
import time

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEventLoop, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from raw_developer import sidecar, updater, vision
from raw_developer.gui import app as gui
from raw_developer.gui import theme
from raw_developer.gui.canvas import keep_ratio
from raw_developer.gui.dialogs import ExportDialog, PreferencesDialog
from raw_developer.gui.session import Session
from raw_developer.params import PARAMS, complete, defaults
from raw_developer.store import ExportOptions, Store

from .conftest import picture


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
    window.export_photos(list(window.photos))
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
    d = ExportDialog(window, ExportOptions(long_edge=1234, space="Adobe RGB"), 2)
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
