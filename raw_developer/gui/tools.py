"""What works on several photos at once (series, dust, HDR, panorama), versions of a photo, and the AI noise reduction."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QInputDialog, QMenu, QMessageBox

from .. import local, merge, pipeline, restore
from ..loader import Photo, load_photo
from ..suggest import Advisor
from .jobs import Jobs
from .session import Session


class _Overtaken(Exception):
    pass


class Tools(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.heavy = Jobs(self, 1)
        self._quieting: Photo | None = None

    def fill(self, menu: QMenu) -> None:
        """The actions for the selected photos."""
        menu.clear()
        menu.setToolTipsVisible(True)
        n = len(self.w.strip.selected())
        ready = bool(self.w.session and self.w.session.photo)
        for text, tip, least, action in (
                (f"Match {n - 1} other{'s' * (n != 2)} to this photo" if n > 1 else "Match the others to this photo",
                 "Your sliders, with brightness and colour adjusted for every photo until they look the same", 2, self.match),
                (f"Find and heal dust in {n} photos" if n > 1 else "Find and heal dust",
                 "Dark spots of dust on the sensor. With several photos only spots that return in the same place count", 1, self.dust),
                (None, "", 0, None),
                ("Merge to HDR", "The same view with different exposures: detail in the sky as well as in the shadows", 2,
                 lambda: self.merge(merge.hdr)),
                ("Merge to panorama", "Photos that overlap, about a third or more", 2, lambda: self.merge(merge.panorama))):
            if not text:
                menu.addSeparator()
                continue
            item = menu.addAction(text, action)
            item.setEnabled(ready and n >= least)
            item.setToolTip(tip if n >= least else f"{tip}.\nSelect several photos first: Ctrl-click or Shift-click in the strip")

    # ------------------------------------------------------------------ a series
    def match(self) -> None:
        w, s = self.w, self.w.session
        others = [p for p in w.strip.selected() if p != s.path]
        photo, wanted, model = s.photo, dict(s.settings), []

        def one(path: Path) -> None:
            if not model:
                model.append(Advisor(photo, wanted))
            settings, touched, _ = w._starting_point(path)
            matched = Advisor(load_photo(path), settings).match(settings, model[0], wanted)
            w.store.save_edit(path, matched, touched | s.touched | {"exposure", "temp"})

        w._batch(others, one, "Matching", w._edited_elsewhere)

    def dust(self) -> None:
        w, s = self.w, self.w.session
        others = [p for p in w.strip.selected() if p != s.path]
        w.save()
        photo, settings = s.photo, dict(s.settings)

        def one(path: Path, known: list | None = None) -> tuple[tuple, list]:
            its, now = (photo, settings) if path == s.path else (load_photo(path), w._starting_point(path)[0])
            return (its.full_size, its.optics and its.optics.camera), local.find_dust(its.clean(now), known)

        def work(tell) -> dict[Path, list]:
            paths = [s.path, *others]
            seen = {}
            for n, path in enumerate(paths, 1):
                seen[path] = one(path)
                tell(n, 2 * len(paths))
            if not others:
                return {s.path: seen[s.path][1]}
            series = defaultdict(list)                       # dust is on the sensor: only one camera, held one way, can agree
            for kind, spots in seen.values():
                series[kind].append(spots)
            out = {}
            for n, (path, (kind, _)) in enumerate(seen.items(), 1):
                known = local.returning(series[kind])
                out[path] = one(path, known)[1] if known else []
                tell(len(paths) + n, 2 * len(paths))
            return out

        def done(found: dict[Path, list]) -> None:
            for path, spots in found.items():
                if not spots:
                    continue
                if w.session and path == w.session.path:
                    w.change({"spots": [*(w.session.settings["spots"] or []), *spots]})
                else:
                    now, touched, _ = w._starting_point(path)
                    w.store.save_edit(path, now | {"spots": [*(now["spots"] or []), *spots]}, touched)
                    w._edited_elsewhere(path)
            total, photos = sum(map(len, found.values())), sum(map(bool, found.values()))
            if not total:
                return w.say("No dust found")
            if w.session is s and found.get(s.path):
                w.side.local.heal.setChecked(True)               # shows where
            spots = f"{total} dust spot{'s' * (total != 1)} healed"
            w.say(spots + (f" in {photos} photos" if others else ". Right-click a circle to undo one"), 15)

        w.say("Looking for dust…", 60)
        w.jobs.run(work, done, w.say, lambda n, of: w.say(f"Looking for dust… {100 * n // of}%", 60), priority=3)

    def merge(self, how) -> None:
        w = self.w
        paths = w.strip.selected()
        w.say("Merging…", 600)

        def done(result: Path) -> None:
            w.say(f"Saved as {result.name}", 15)
            w.open_path(w.folder if w.folder in result.parents else result.parent, result)

        def failed(why: str) -> None:
            w.status.clear()
            QMessageBox.warning(w, "Merge", why or "There is not enough memory for so many photos")

        self.heavy.run(lambda tell: how(paths, tell), done, failed, lambda n, of: w.say(f"Merging… {100 * n // of}%", 600))

    # ------------------------------------------------------------------ versions
    def fill_versions(self, menu: QMenu) -> None:
        menu.clear()
        s = self.w.session
        if not s:
            return
        names, now = self.w.store.versions(s.path)
        for name in names:
            item = menu.addAction(name, lambda n=name: self.show_version(n))
            item.setCheckable(True)
            item.setChecked(name == now)
        menu.addSeparator()
        menu.addAction("New version…", self.new_version)
        if len(names) > 1:
            remove = menu.addMenu("Delete")
            for name in names:
                if name != now:
                    remove.addAction(name, lambda n=name: self.delete_version(n))

    def new_version(self) -> None:
        w, path = self.w, self.w.session.path
        names, _ = w.store.versions(path)
        n = len(names) + 1
        while f"Version {n}" in names:
            n += 1
        name, ok = QInputDialog.getText(w, "New version", "It starts as a copy of what you see now. Name:", text=f"Version {n}")
        name = name.strip()
        if not ok or not name:
            return
        w.save()
        if not w.store.edit(path):
            w.store.save_edit(path, w.session.settings, w.session.touched)
        try:
            w.store.new_version(path, name)
        except ValueError as exc:
            return w.say(str(exc))
        self.show_name()
        w.say(f"You now work on “{name}”")

    def show_version(self, name: str) -> None:
        w, path = self.w, self.w.session.path
        if name == w.store.versions(path)[1]:
            return self.show_name()
        w._leave()
        w.store.show_version(path, name)
        w.session = None
        w.open_photo(path)
        w._edited_elsewhere(path)

    def delete_version(self, name: str) -> None:
        if QMessageBox.question(self.w, "Delete version", f"Delete the version “{name}” of this photo? The photo itself stays.") == \
                QMessageBox.StandardButton.Yes:
            self.w.store.delete_version(self.w.session.path, name)
            self.show_name()

    def show_name(self) -> None:
        names, now = self.w.store.versions(self.w.session.path)
        self.w.side.versions.setText(f"{now if len(now) < 16 else now[:14] + '…'} ▾" if len(names) > 1 else "Versions ▾")

    # ------------------------------------------------------------------ AI noise reduction
    def quieten(self, s: Session, photo: Photo) -> None:
        """Work out the photo without noise when its settings ask for it; the picture follows when it is ready."""
        if not s.settings["noise_ai"] or photo.quiet is not None or self._quieting is photo:
            return
        w = self.w
        question = ("AI noise reduction needs a model of 54 MB. It is downloaded once, from Hugging Face; your photos stay on this PC.\n\n"
                    "Download it now?")
        if not restore.ready() and QMessageBox.question(w, "AI noise reduction", question) != QMessageBox.StandardButton.Yes:
            return w.change({"noise_ai": 0})
        self._quieting = photo
        what = "Removing noise" if restore.ready() else "Downloading the model"

        def work(tell) -> None:
            def step(n: int, of: int) -> None:
                if w.session is not s or not s.settings["noise_ai"]:
                    raise _Overtaken
                tell(n, of)
            restore.prepare(photo, step)

        def over() -> bool:
            """Ready for the next one; is this still the photo you look at?"""
            if self._quieting is photo:
                self._quieting = None
            return w.session is s

        def done(_) -> None:
            if over():
                if photo is s.full:                            # the small picture then shows exactly the same
                    size = s.photo.pixels.shape[1::-1]
                    s.photo.quiet, s.photo._clean = cv2.resize(photo.quiet, size, interpolation=cv2.INTER_AREA), None
                w.say("Noise removed", 4)
                w.refresh()

        def failed(why: str) -> None:
            if over() and s.settings["noise_ai"]:
                w.change({"noise_ai": 0})
                w.say(f"AI noise reduction did not work: {why}")

        w.say(f"{what}…", 600)
        self.heavy.run(work, done, failed, lambda n, of: w.say(f"{what}… {100 * n // max(1, of)}%", 600), priority=5)


def as_shot(photo: Photo, settings) -> np.ndarray:
    """A small picture of the uncropped photo without edits: what masks by brightness and colour look at."""
    pixels = photo.clean(settings)
    k = local.EDGE / max(pixels.shape[:2])
    small = cv2.resize(pixels, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else pixels
    return pipeline.as_shot(small, photo.base_ev, pipeline.Frame(small.shape[1::-1]))
