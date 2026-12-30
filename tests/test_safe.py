"""Files in use, full disks, damaged databases: nothing gets lost, nothing gets overwritten, nothing stops the app."""
import errno
import logging
import os
import sys
import threading

import pytest

from raw_developer import safe
from raw_developer.export import export
from raw_developer.params import defaults
from raw_developer.store import ExportOptions, Preferences, Store


def files(folder):
    return {p.name: p.read_text() for p in folder.iterdir()}


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows keeps open files locked")
def test_a_file_in_use(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text("mine")
    reading = a.open()
    threading.Timer(0.3, reading.close).start()
    safe.move(a, b)                                                     # waits until the file is free
    assert files(tmp_path) == {"b": "mine"}
    with b.open(), pytest.raises(PermissionError):
        safe.patiently(os.rename, b, a, seconds=0.2)
    assert files(tmp_path) == {"b": "mine"}


def test_never_over_another_file(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text("mine")
    b.write_text("yours")
    for action in (safe.move, safe.copy):
        with pytest.raises(FileExistsError):
            action(a, b)
        assert files(tmp_path) == {"a": "mine", "b": "yours"}


def test_to_another_disk(tmp_path, monkeypatch):
    a, b, rename = tmp_path / "a", tmp_path / "b", os.rename

    def other_disk(source, target):
        if not str(source).endswith(".part"):
            raise OSError(errno.EXDEV, "another disk")
        rename(source, target)

    monkeypatch.setattr(os, "rename", other_disk)
    a.write_text("mine")
    a.chmod(0o444)                                                      # locked on the camera
    safe.move(a, b)
    assert files(tmp_path) == {"b": "mine"}
    monkeypatch.setattr(safe.shutil, "copy2", lambda s, t: (t.write_text("ha"), (_ for _ in ()).throw(OSError(errno.ENOSPC, "full"))))
    with pytest.raises(OSError, match="full"):
        safe.move(b, a)
    assert files(tmp_path) == {"b": "mine"}                             # no half files


def test_the_old_file_stays_until_the_new_one_is_complete(tmp_path, monkeypatch):
    store = Store(tmp_path)
    store.save_preferences(Preferences(ai_strength=70))
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    with pytest.raises(OSError):
        store.save_preferences(Preferences(ai_strength=10))
    assert store.load_preferences().ai_strength == 70 and not list(tmp_path.glob("*.part"))
    store.close()


def test_export_over_an_open_photo(shoot, tmp_path):
    options = ExportOptions(folder=str(tmp_path / "out"), existing="replace")
    target = export(shoot / "IMG_0.dng", defaults(), options)
    reading = target.open("rb")
    threading.Timer(0.2, reading.close).start()
    assert export(shoot / "IMG_0.dng", defaults(), options) == target
    assert [p.name for p in target.parent.iterdir()] == ["IMG_0.jpg"]


def test_damaged_database(tmp_path):
    (tmp_path / "developer.db").write_bytes(b"this is not a database" * 100)
    store = Store(tmp_path)
    assert store.presets() == {} and len(list(tmp_path.glob("developer.db.damaged-*"))) == 1
    store.close()


def test_unexpected_errors_are_told_and_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    before, told = list(logging.getLogger().handlers), []
    safe.watch(tmp_path, told.append)
    try:
        worker = threading.Thread(target=lambda: 1 / 0)
        worker.start()
        worker.join()
        sys.excepthook(ValueError, ValueError("odd"), None)
    finally:
        for handler in set(logging.getLogger().handlers) - set(before):
            logging.getLogger().removeHandler(handler)
            handler.close()
    assert len(told) == 2 and "division" in told[0] and "odd" in told[1]
    log = (tmp_path / "errors.log").read_text("utf-8")
    assert "ZeroDivisionError" in log and "ValueError: odd" in log
