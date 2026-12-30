"""The main window: ties the photo, the sliders, the AI and the export together."""
from __future__ import annotations

import argparse
import getpass
import json
import sys
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QFile, QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import automatic, local, looks, metadata, paper, pipeline, safe, sidecar, vision
from ..automatic import ART, small_render, starting_point, useful
from ..export import export
from ..loader import IMAGE_EXTENSIONS, RAW_EXTENSIONS, Photo, find_photos, load_photo, load_preview
from ..params import LENS, ONE_PHOTO, PARAMS, Settings, complete, defaults
from ..store import ExportOptions, Store, photo_key
from ..suggest import Advice, Advisor
from ..tags import TagIndex
from . import theme
from .auto import AutoDialog
from .browser import Browser
from .canvas import WELCOME, WHOLE, Canvas, keep_ratio
from .dialogs import ExportDialog, PreferencesDialog
from .filmstrip import Filmstrip, PhotoModel
from .jobs import Jobs, Rendered, Renderer, RenderRequest, to_qimage
from .session import Session, make_example
from .side import SidePanel
from .sliders import Track
from .tools import Tools, as_shot
from .topbar import TopBar
from .updates import Updates

KEEP_PHOTOS = 4


class MainWindow(QMainWindow):
    trouble = Signal(str)                                    # something unexpected, from any thread

    def __init__(self, store: Store | None = None):
        super().__init__()
        self.setWindowTitle("RAW Developer")
        self.resize(1500, 920)
        self.store = store or Store()
        self.prefs = self.store.load_preferences()
        self.jobs, self.thumb_jobs, self.export_jobs, self.folder_jobs = Jobs(self, 2), Jobs(self, 2), Jobs(self, 1), Jobs(self, 1)
        self.renderer = Renderer(self)
        self.renderer.rendered.connect(self._rendered)
        self.folder: Path | None = None
        self.photos: list[Path] = []
        self.tags = TagIndex({})
        self.session: Session | None = None
        self.loaded: OrderedDict[Path, Photo] = OrderedDict()
        self.clipboard: Settings | None = None
        self._as_shot: tuple[Photo, np.ndarray] | None = None
        self._whole_is_old = False
        self._exporting = 0
        self._stopping = False                                # the photos still waiting are left out
        self._review: Path | None = None                      # the export folder you are looking through
        self._raw_folder: Path | None = None                  # and where its photos came from
        self._scan = 0
        self._sample_timer = QTimer(self, singleShot=True, interval=350)
        self._sample_timer.timeout.connect(self._draw_samples)
        self._save_timer = QTimer(self, singleShot=True, interval=800)
        self._save_timer.timeout.connect(self.save)
        self._build()
        self.tools = Tools(self)
        self._shortcuts()
        self.top.browsing.setChecked(self.prefs.browsing)
        self.updates = Updates(self.jobs, self.prefs.auto_update, self)
        self.updates.available.connect(self._offer_update)
        self.updates.message.connect(self.say)
        self.updates.restart.connect(self._restart_for_update)
        self._relaunch = False
        self._show_buttons()

    # ------------------------------------------------------------------ building the window
    def _build(self) -> None:
        self.top = TopBar(self.prefs.subfolders, self.prefs.images_too)
        self.canvas = Canvas()
        self.canvas.clear(WELCOME)
        self.model = PhotoModel(self.thumb_jobs, self)
        self.strip = Filmstrip(self.model)
        self.browser = Browser(self.strip, self.folder_jobs, self.prefs.thumb_width)
        self.view = QStackedWidget()
        self.view.addWidget(self.canvas)
        self.view.addWidget(self.browser)
        self.side = SidePanel(self.prefs)
        self.info = QLabel("", objectName="Muted")
        self.info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)     # long names must not widen the window
        self.status = QLabel("", objectName="Muted")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(140)
        self.progress.hide()
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("Finish this photo and leave the rest")
        self.stop_button.clicked.connect(self._stop_batch)
        self.stop_button.hide()
        self.update_button = QPushButton()
        self.update_button.hide()
        bar = QWidget(objectName="InfoBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(12, 5, 12, 5)
        row.addWidget(self.info, 1)
        for w in (self.status, self.progress, self.stop_button, self.update_button):
            row.addWidget(w)
        left = QVBoxLayout()
        left.setSpacing(0)
        left.addWidget(self.view, 1)
        left.addWidget(bar)
        left.addWidget(self.strip)
        middle = QHBoxLayout()
        middle.setSpacing(0)
        middle.addLayout(left, 1)
        middle.addWidget(self.side)
        centre = QWidget()
        box = QVBoxLayout(centre)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self.top)
        box.addLayout(middle, 1)
        self.setCentralWidget(centre)

        self.top.open_folder.connect(self.choose_folder)
        self.top.browse.connect(self._browse)
        self.browser.folder_wanted.connect(self.open_path)
        self.browser.develop.connect(lambda: self.top.browsing.setChecked(False))
        self.browser.menu_wanted.connect(self._strip_menu)
        self.browser.resized.connect(lambda width: setattr(self.prefs, "thumb_width", width))
        self.top.scope_changed.connect(self._rescan)
        self.top.searched.connect(self.apply_search)
        self.top.compare.connect(self._compare)
        self.top.undo.connect(self.undo)
        self.top.redo.connect(self.redo)
        self.top.zoom.connect(self.canvas.toggle_zoom)
        self.top.export.connect(self.export_selected)
        self.top.export_menu.connect(self._fill_exports)
        self.top.automatic.connect(self.export_automatically)
        self.browser.review.delete.connect(self.delete_selected)
        self.browser.review.explorer.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder))))
        self.browser.review.leave.connect(self._leave_review)
        self.top.tools_menu.connect(lambda menu: self.tools.fill(menu))
        self.top.paper_menu.connect(self._fill_papers)
        self.top.paper.connect(lambda _: self.refresh())
        self.top.preferences.connect(self.edit_preferences)
        self.canvas.view_changed.connect(self.refresh)
        self.canvas.crop_changed.connect(lambda crop, done: self.change({"crop": self._tidy(crop)}, done))
        self.canvas.welcome.open_folder.connect(self.choose_folder)
        self.canvas.dropped.connect(lambda p: self.open_path(Path(p)))
        self.strip.opened.connect(self.open_photo)
        self.strip.menu_wanted.connect(self._strip_menu)
        self.strip.selectionModel().selectionChanged.connect(lambda *_: self.side.set_count(len(self.strip.selectedIndexes())))
        self.update_button.clicked.connect(lambda: self.updates.clicked())
        self.side.changed.connect(self.change)
        self.side.ask_ai.connect(self.ask_ai)
        self.side.reset.connect(self.reset)
        self.side.folded.connect(self._folded)
        self.side.preset_menu.connect(self._fill_presets)
        self.side.version_menu.connect(lambda menu: self.tools.fill_versions(menu))
        self.side.copy.connect(self.copy_settings)
        self.side.paste.connect(self.paste_settings)
        self._connect_panels()

    def _connect_panels(self) -> None:
        """The parts of the side panel that are new after every rebuild."""
        self.side.looks.import_wanted.connect(self.import_luts)
        self.side.looks.remove_wanted.connect(self.remove_lut)
        self.side.lens.chosen.connect(self.refresh)
        tool = self.canvas.tool = self.side.local
        tool.locate, tool.look = self.canvas.place_tool, self._seen
        tool.redraw.connect(self.canvas.update)
        tool.started.connect(lambda: self.side.crop.crop.setChecked(False))
        tool.find_wanted.connect(self.find)
        tool.removal_wanted.connect(self.remove_object)
        tool.spot_wanted.connect(self.heal_spot)
        self.side.overlays.connect(self._overlays)
        self.canvas.show_clipping, self.canvas.show_focus = self.prefs.show_clipping, self.prefs.show_focus
        crop = self.side.crop
        crop.toggled.connect(self._crop_mode)
        crop.ratio_changed.connect(self._crop_ratio)
        crop.turn.connect(lambda clockwise: self.session and self.change(self.session.turned(clockwise)))
        crop.mirror.connect(lambda: self.session and self.change(self.session.mirrored()))
        crop.suggest.connect(self.suggest_crop)

    def _overlays(self, clipping: bool, focus: bool) -> None:
        self.prefs.show_clipping, self.prefs.show_focus = self.canvas.show_clipping, self.canvas.show_focus = clipping, focus
        self.store.save_preferences(self.prefs)
        self.canvas.update()

    def _shortcuts(self) -> None:
        def add(keys: str, action, while_typing: bool = False) -> None:
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.activated.connect(action)
            if not while_typing:
                plain.append(shortcut)

        def give_way() -> None:
            """Letters belong to a text box while it has the focus, the arrows also to a slider or list;
            Enter is only ours on the photo or the strip."""
            focus = QApplication.focusWidget()
            for shortcut in plain:
                arrow = shortcut.key().toString() in ("Left", "Right")
                shortcut.setEnabled(not isinstance(focus, (QLineEdit, Track, QComboBox) if arrow else QLineEdit))
            enter.setEnabled(isinstance(focus, (Canvas, Filmstrip)))

        def full_screen() -> None:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()

        def escape() -> None:
            if self.isFullScreen() and not self.side.local.active:
                self.showNormal()
            self.side.local.stop()

        plain: list[QShortcut] = []                 # the keys both tools have do the same in RAW Sorter
        add("Ctrl+O", self.choose_folder, True)
        add("Ctrl+E", self.export_selected, True)
        add("Ctrl+Shift+E", self.export_automatically, True)
        add("Ctrl+F", lambda: (self.top.search.setFocus(), self.top.search.selectAll()), True)
        add("Ctrl+,", self.edit_preferences, True)
        add("F11", full_screen, True)
        for keys, action in (("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo), ("Ctrl+Shift+Z", self.redo),
                             ("Ctrl+C", self.copy_settings), ("Ctrl+V", self.paste_settings), ("A", lambda: self.ask_ai(None)),
                             ("\\", self.top.before.click), ("Y", self.top.split.click), ("S", self.top.proof.click),
                             ("G", self.top.browsing.click),
                             ("Z", self.canvas.toggle_zoom),
                             ("R", lambda: self.side.crop.crop.click()),
                             ("O", lambda: self.side.clipping.click()), ("P", lambda: self.side.focus.click()),
                             ("F", full_screen),
                             ("H", lambda: self.side.local.heal.click()),
                             ("E", lambda: self.side.local.remover.click()), ("Esc", escape),
                             ("Del", self.delete_selected),
                             ("PgUp", lambda: self.strip.step(-1)), ("Left", lambda: self.strip.step(-1)),
                             ("PgDown", lambda: self.strip.step(1)), ("Right", lambda: self.strip.step(1))):
            add(keys, action)
        enter = QShortcut(QKeySequence("Return"), self, full_screen)
        give_way()
        QApplication.instance().focusChanged.connect(give_way)

    def say(self, text: str, seconds: int = 8) -> None:
        self.status.setText(text)
        QTimer.singleShot(seconds * 1000, lambda: self.status.text() == text and self.status.clear())

    def _show_buttons(self) -> None:
        s = self.session
        self.top.undo_button.setEnabled(bool(s and s.can_undo))
        self.top.redo_button.setEnabled(bool(s and s.can_redo))
        self.side.setEnabled(bool(s and s.photo))

    # ------------------------------------------------------------------ folders and search
    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open folder", self.prefs.last_folder)
        if folder:
            self.open_path(Path(folder))

    def _browse(self, on: bool) -> None:
        """Between the folder browser and the photo you develop."""
        self.view.setCurrentWidget(self.browser if on else self.canvas)
        self.strip.setHidden(on)
        self.prefs.browsing = on
        self.store.save_preferences(self.prefs)
        if on:
            self.browser.show_current()
        elif self.session:
            self.strip.go(self.session.path)
            self.canvas.setFocus()

    def open_path(self, path: Path, select: Path | None = None, only: list[Path] | None = None) -> None:
        """Open a folder; with ``only`` just those photos."""
        if path.is_file():
            path, select = path.parent, path
        if not path.is_dir():
            return self.say(f"{path} does not exist")
        self.folder = path
        if self._review and not path.is_relative_to(self._review):
            self._review = None
        self.browser.review.setVisible(self._review is not None)
        if not self._review:
            self.prefs.last_folder = str(path)
            self.store.save_preferences(self.prefs)
        self.setWindowTitle(f"{f'{len(only)} from ' if only else ''}{path.name or path} - RAW Developer")
        self.browser.show_folder(path)
        if not only and select and select.suffix.lower() in IMAGE_EXTENSIONS:
            self.top.images.setChecked(True)                                   # otherwise it would not be in the list
        self._scan += 1
        scan, wanted = self._scan, select
        deep = (self.top.subfolders.isChecked() or self._review is not None) and path.parent != path         # not a whole disk
        images = self.top.images.isChecked() or self._review is not None
        self.say("Looking for photos…", 60)

        def read_tags(photos: list[Path]) -> TagIndex:
            index = TagIndex()
            index.add(photos)
            return index

        def found(photos: list[Path]) -> None:
            if scan != self._scan:
                return
            self.photos, self.tags = photos, TagIndex({})
            self._mark_edited()
            self.browser.grid.message = "No photo matches your search" if photos else "No photos in this folder"
            self.say(f"{len(photos)} photos" if photos else "No photos in this folder", 5)
            self.apply_search(wanted)
            self.jobs.run(lambda: read_tags(photos), tagged)

        def tagged(index: TagIndex) -> None:
            if scan != self._scan:
                return
            self.tags = index
            self._show_tags()
            if self.top.query() != ("", 0):
                self.apply_search(self.session.path if self.session else wanted)

        def look() -> list[Path]:
            return [p for p in only if p.is_file()] if only else find_photos(path, deep, images, lambda: scan == self._scan)

        self.jobs.run(look, found, self.say, priority=5)

    def _show_tags(self) -> None:
        self.model.ratings = {p: t.rating for p, t in self.tags.photos.items()}
        self.model.tips = {p: ", ".join(t.tags) for p, t in self.tags.photos.items()}
        self.top.set_tags(self.tags.counts())
        self.strip.viewport().update()
        if self.session:
            self._show_info()

    def _rescan(self) -> None:
        self.prefs.subfolders, self.prefs.images_too = self.top.subfolders.isChecked(), self.top.images.isChecked()
        self.store.save_preferences(self.prefs)
        if self.folder:
            self.open_path(self.folder, self.session.path if self.session else None)

    def apply_search(self, select: Path | None = None) -> None:
        query, stars = self.top.query()
        found = [p for p in self.photos if self.tags.matches(p, query, stars)] if query or stars else list(self.photos)
        if self.top.everywhere.isChecked():
            others = [p for p in self.tags.elsewhere(query, self.photos)]
            self.tags.add(p for p in others if p not in self.tags.photos)
            self.model.ratings |= {p: self.tags.photos[p].rating for p in others}
            found += [p for p in others if self.tags.matches(p, query, stars)]
        total = len(self.photos)
        self.top.count.setText(f"{len(found)} of {total}" if query or stars else f"{total}" if total else "")
        select = select or (self.session.path if self.session else None)
        if found == self.model.photos and select in self.model.rows:
            return self.strip.go(select)
        self.model.show(found)
        if found:
            self.strip.go(select if select in self.model.rows else found[0])
        else:
            self._leave()
            self.session = None
            self.canvas.clear("No photo matches your search" if self.photos else WELCOME)
            self._show_buttons()

    def _mark_edited(self) -> None:
        self.store.follow(self.photos)
        edited = self.store.edited()
        if not edited:
            return
        names = {key.split("|")[0] for key in edited}
        for p in self.photos:                              # only look at the size of files whose name is known
            if p.name.lower() in names and (key := photo_key(p)) in edited:
                self.model.state[p] = "exported" if edited[key] else "edited"

    # ------------------------------------------------------------------ opening a photo
    def _starting_point(self, path: Path) -> tuple[Settings, set[str], bool]:
        return starting_point(self.store, path)

    def open_photo(self, path: Path) -> None:
        if self.session and self.session.path == path:
            return
        self._leave()
        try:
            settings, touched, edited = self._starting_point(path)
        except OSError as exc:
            return self.say(str(exc))
        session = self.session = Session(path, settings, touched)
        self.side.local.stop()
        if self.side.crop.crop.isChecked():
            self.side.crop.crop.setChecked(False)
        self.canvas.clear("Loading…")
        self.side.show_settings(settings)
        self.tools.show_name()
        self.side.show_advice(Advice())
        self.side.scene.setText(" ")
        self.side.why.setText("")
        self._show_info()
        self._show_buttons()
        if path in self.loaded:
            return self._photo_ready(session, self.loaded[path], edited)

        def preview(image: np.ndarray) -> None:
            if self.session is session and session.photo is None:
                self.canvas.show_preview(to_qimage(image), (image.shape[1], image.shape[0]))

        def failed(reason: str) -> None:
            if self.session is session:
                self.canvas.clear(f"This photo cannot be opened\n{reason}")

        self.jobs.run(lambda: np.asarray(load_preview(path)), preview, priority=3)
        self.jobs.run(lambda: load_photo(path), lambda photo: self._photo_ready(session, photo, edited), failed, priority=2)

    def _photo_ready(self, session: Session, photo: Photo, edited: bool) -> None:
        self._remember(photo)
        if self.session is not session:
            return
        session.photo = photo
        self.side.show_photo(photo)
        self.canvas.focus = photo.focus
        self._show_buttons()
        self.refresh()
        self._sample_timer.start()
        if self.prefs.ai_on_open and not edited and not self._review:
            self.ask_ai(None, only_this=True)
        self._prefetch()

    def _remember(self, photo: Photo) -> None:
        self.loaded[photo.path] = photo
        self.loaded.move_to_end(photo.path)
        while len(self.loaded) > KEEP_PHOTOS:
            self.loaded.popitem(last=False)

    def _prefetch(self) -> None:
        """Have the next photo ready."""
        row = self.model.rows.get(self.session.path, -1) + 1
        if 0 < row < len(self.model.photos) and (following := self.model.photos[row]) not in self.loaded:
            self.jobs.run(lambda: load_photo(following), self._remember, priority=-1)

    def _show_info(self) -> None:
        path = self.session.path
        tags = self.tags.photos[path].tags if path in self.tags.photos else []

        def show(info: dict[str, str]) -> None:
            if self.session and self.session.path == path:
                parts = [path.name, *(info[k] for k in ("camera", "lens", "focal", "aperture", "shutter", "iso") if k in info), *tags]
                self.info.setText("   ·   ".join(parts))

        self.jobs.run(lambda: metadata.summary(path), show)

    # ------------------------------------------------------------------ rendering
    def refresh(self, draft: bool = False) -> None:
        s = self.session
        if not s or not s.photo:
            return
        c = self.canvas
        cropping = c.crop is not None
        c.set_full(s.picture_size(cropped=not cropping))
        c.placement = pipeline.placement(s.photo.full_size, s.settings, not cropping)
        area, scale = c.visible(), c.scale()
        photo = s.photo
        if scale > photo.scale * 1.05:
            if s.full:
                photo = s.full
            else:
                self._load_full(s)
        size = (max(1, round((area[2] - area[0]) * c.full[0] * scale)), max(1, round((area[3] - area[1]) * c.full[1] * scale)))
        self._whole_is_old = area != WHOLE
        self.renderer.request(RenderRequest(photo, s.settings, size, area, not cropping, before=c.compare != "after",
                                            after=c.compare != "before", draft=draft, paper=self._paper()))
        if not draft:
            self.tools.quieten(s, photo)

    def _load_full(self, session: Session) -> None:
        if getattr(session, "_loading_full", False) or not session.photo:
            return
        session._loading_full = True
        self.say("Loading full resolution…", 20)

        def ready(photo: Photo) -> None:
            if self.session is session:
                photo.base_ev, photo.noise = session.photo.base_ev, session.photo.noise     # exactly the same look
                session.full = photo
                self.status.clear()
                self.refresh()

        self.jobs.run(lambda: load_photo(session.path, full=True), ready, self.say, priority=4)

    def _rendered(self, result: Rendered) -> None:
        s, r = self.session, result.request
        if not s or r.photo not in (s.photo, s.full):
            return
        self.canvas.show_render(result)
        if r.area == WHOLE:
            self.side.histogram.show_data(result.histogram)
            if not r.draft and r.cropped and not r.paper and result.after and r.settings == s.settings and s.changed:
                self.model.set_thumb(s.path, result.after.scaled(240, 240, Qt.AspectRatioMode.KeepAspectRatio,
                                                                Qt.TransformationMode.SmoothTransformation))
        elif self._whole_is_old and not r.draft:            # update what shows around the zoomed part while panning
            self._whole_is_old = False
            c = self.canvas
            self.renderer.request(RenderRequest(s.photo, s.settings, (1000, 1000), before=c.compare != "after",
                                                after=c.compare != "before", paper=self._paper()))

    # ------------------------------------------------------------------ print preview
    def _paper(self) -> str:
        return self.prefs.paper if self.top.proof.isChecked() else ""

    def _fill_papers(self, menu: QMenu) -> None:
        menu.clear()
        own = self.prefs.paper
        for name in [*paper.PAPERS, *([] if own in paper.PAPERS else [own])]:
            item = menu.addAction(name if name in paper.PAPERS else Path(name).stem, lambda n=name: self._use_paper(n))
            item.setCheckable(True)
            item.setChecked(name == own)
        menu.addSeparator()
        menu.addAction("Profile of a printer or print shop (ICC)…", self._choose_profile)

    def _choose_profile(self) -> None:
        file, _ = QFileDialog.getOpenFileName(self, "Printer profile", "", "ICC profiles (*.icc *.icm)")
        if not file:
            return
        try:
            self.say(f"Shows the colours of {paper.check(file)}")
        except ValueError as exc:
            return QMessageBox.warning(self, "Printer profile", str(exc))
        self._use_paper(file)

    def _use_paper(self, name: str) -> None:
        self.prefs.paper = name
        self.store.save_preferences(self.prefs)
        self.top.proof.setChecked(True)
        self.refresh()

    def _compare(self, mode: str) -> None:
        self.canvas.compare = mode
        self.canvas.update()
        self.refresh()

    def _draw_samples(self) -> None:
        """A small version of the photo for the looks and styles."""
        s = self.session
        if not s or not s.photo or {"looks", "art"} <= {*self.prefs.collapsed, *self.prefs.hidden_panels}:
            return
        photo, settings = s.photo, s.settings | {k: v for k, v in defaults().items() if k in ("look", "vignette", "grain") or k in ART}
        self.jobs.run(lambda: small_render(photo, settings, 132), lambda rgb: self.session is s and self.side.show_sample(rgb))

    # ------------------------------------------------------------------ changing settings
    def change(self, values: Settings, finished: bool = True, by_hand: bool = True) -> None:
        s = self.session
        if not s or not s.photo:
            return
        s.change(values, finished, by_hand)
        self._after_change(finished)

    def _after_change(self, finished: bool = True) -> None:
        s = self.session
        self.side.show_settings(s.settings)
        self.refresh(draft=not finished)
        if finished:
            self.model.state[s.path] = "edited"
            self.model.refresh(s.path)
            self._show_buttons()
            self._sample_timer.start()
            self._save_timer.start()

    def undo(self) -> None:
        if self.session and self.session.undo():
            self._show_crop()
            self._after_change()

    def redo(self) -> None:
        if self.session and self.session.redo():
            self._show_crop()
            self._after_change()

    def reset(self, keys: list[str]) -> None:
        base = defaults()
        self.change(base if keys == ["*"] else {k: base[k] for k in keys})
        self._show_crop()

    def save(self) -> None:
        s = self.session
        if not s or not s.changed or not s.photo:
            return
        s.changed = False
        try:
            self.store.save_edit(s.path, s.settings, s.touched)
            if self.prefs.write_xmp:
                sidecar.write_settings(s.path, s.settings, s.photo.kelvin)
        except (OSError, ValueError) as exc:
            self.say(f"Could not save: {exc}")

    def _leave(self) -> None:
        """Before going to another photo: save this one, and learn from what you changed."""
        self._save_timer.stop()
        self.save()
        if self.session and self.session.by_hand:
            self._learn(self.session)

    def _learn(self, s: Session) -> None:
        if not self.prefs.learn or not s.photo or not (s.touched or s.settings["look"]):
            return
        s.by_hand = False
        settings, touched, strength = s.settings, set(s.touched), self.prefs.ai_strength / 100
        self.jobs.run(lambda: self.store.learn(s.path, make_example(s.photo, s.advisor, settings, touched, strength)), failed=self.say)

    # ------------------------------------------------------------------ the AI
    def _allowed(self) -> list[str]:
        return automatic.allowed(self.prefs)

    def _with_model(self, then) -> None:
        """Run from source, the scene model may still have to be downloaded; the installed app contains it."""
        if vision.ready():
            return then()
        self.say("Downloading the AI model from Hugging Face…", 120)
        self.jobs.run(lambda progress: vision.download(progress=progress), lambda _: then(),
                      lambda why: (self.say(f"No scene recognition ({why}); suggesting without it"), then()),
                      lambda done, total: self.say(f"Downloading the AI model… {100 * done // max(1, total)}%", 120))

    def ask_ai(self, keys: list[str] | None, only_this: bool = False) -> None:
        """Suggest these sliders (None: everything the AI may set) for the current photo or, for all, the selected ones."""
        s = self.session
        if not s or not s.photo:
            return
        others = [p for p in self.strip.selected() if p != s.path] if keys is None and not only_this else []
        self._with_model(lambda: self._advise(s, keys))
        if others:
            self._with_model(lambda: self._advise_others(others))

    def _advise(self, s: Session, keys: list[str] | None) -> None:
        taste, strength = self.store.taste(), self.prefs.ai_strength / 100
        wanted = keys if keys is not None else self._allowed()
        settings, photo, advisor = s.settings, s.photo, s.advisor
        self.side.scene.setText("Looking at the photo…")

        def work() -> tuple[Advisor, Advice]:
            who = advisor or Advisor(photo, settings)
            return who, who.advise(wanted, settings, strength, taste)

        def done(answer: tuple[Advisor, Advice]) -> None:
            s.advisor, advice = answer
            if self.session is not s:
                return
            s.advice = Advice({**s.advice.values, **advice.values}, {**s.advice.reasons, **advice.reasons},
                              {**s.advice.neutral, **advice.neutral}, {**s.advice.learned, **advice.learned})
            self._show_scene(s, advice, keys)
            self.side.show_advice(s.advice)
            values = useful(advice)
            if keys is None:
                values |= automatic.usual_filter(taste, s.advisor, s.settings)
            if values:
                self.change(values, by_hand=False)
            elif keys and len(keys) == 1:
                self.say(f"The AI has no opinion on {PARAMS[keys[0]].label.lower()} yet. Set it yourself and it learns.")

        self.jobs.run(work, done, lambda why: (self.side.scene.setText(" "), self.say(f"The AI could not judge this photo: {why}")),
                      priority=3)

    def _show_scene(self, s: Session, advice: Advice, keys: list[str] | None) -> None:
        seen = s.advisor.seen
        sure = f" {seen.confidence:.0%}" if seen.confidence else ""
        self.side.scene.setText(f"{vision.SCENE_LABELS[seen.scene]}{sure}")
        n = max(advice.learned.values(), default=0)
        taste = f"Your taste from {n} similar photo{'s' * (n != 1)} is included." if n else "Correct a slider and it learns your taste."
        self.side.why.setText(f"{PARAMS[keys[0]].label}: {advice.reasons[keys[0]]}" if keys and len(keys) == 1 else taste)

    def _advise_others(self, paths: list[Path]) -> None:
        taste, strength, allowed = self.store.taste(), self.prefs.ai_strength / 100, self._allowed()

        def one(path: Path) -> None:
            photo = load_photo(path)
            settings, touched, _ = self._starting_point(path)
            advisor = Advisor(photo, settings)
            values = useful(advisor.advise(allowed, settings, strength, taste))
            self.store.save_edit(path, settings | values | automatic.usual_filter(taste, advisor, settings), touched | values.keys())

        self._batch(paths, one, "Suggesting", self._edited_elsewhere)

    def _edited_elsewhere(self, path: Path) -> None:
        """Another photo than the open one got new settings: refresh its thumbnail."""
        self.model.state[path] = "edited"

        def thumb():
            return to_qimage(small_render(load_photo(path), self._starting_point(path)[0], 240))

        self.jobs.run(thumb, lambda image: self.model.set_thumb(path, image), priority=-2)

    def _stop_batch(self) -> None:
        self._stopping = True
        self.stop_button.setEnabled(False)

    def _batch(self, paths: list[Path], one, verb: str, each, after=None) -> None:
        """Do something to several photos, one after another, with a progress bar; ``after`` hears how many were done."""
        skipped = object()
        if not self._exporting:
            self.progress.setRange(0, 0)
            self.progress.setValue(0)
        self.progress.setRange(0, self.progress.maximum() + len(paths))
        self.progress.show()
        self.stop_button.setEnabled(True)
        self.stop_button.show()
        self._exporting += len(paths)
        failures: list[str] = []
        left_out: list[Path] = []

        def finished(path: Path, result, error: str = "") -> None:
            self._exporting -= 1
            self.progress.setValue(self.progress.value() + 1)
            if error:
                failures.append(f"{path.name}: {error if path.exists() else 'the file is no longer there'}")
            elif result is skipped:
                left_out.append(path)
            else:
                each(path) if result is None else each(path, result)
            self.status.setText(f"{verb}… {self.progress.value()} of {self.progress.maximum()}")
            if not self._exporting:
                self._stopping = False
                self.stop_button.hide()
                self.progress.hide()
                self.progress.setRange(0, 0)
            done = len(paths) - len(failures) - len(left_out)
            if path == paths[-1]:
                self.say(f"{verb}: {done} done" + (f", {len(failures)} failed" if failures else "")
                         + (f", {len(left_out)} left out" if left_out else ""))
                if after:
                    after(done)
                if failures:
                    QMessageBox.warning(self, verb, "These photos failed:\n\n" + "\n".join(failures[:15]))

        for path in paths:
            self.export_jobs.run(lambda p=path: skipped if self._stopping else one(p),
                                 lambda r, p=path: finished(p, r), lambda e, p=path: finished(p, None, e))

    # ------------------------------------------------------------------ crop
    def _tidy(self, crop: list[float]) -> list[float] | None:
        crop = [round(min(1.0, max(0.0, float(v))), 4) for v in crop]
        return None if crop == [0, 0, 1, 1] else crop

    def _crop_mode(self, on: bool) -> None:
        if on and (not self.session or not self.session.photo):
            return self.side.crop.crop.setChecked(False)
        if on:
            self.side.local.stop()
        self.canvas.set_zoom(None)
        self.canvas.crop = list(self.session.settings["crop"] or WHOLE) if on else None
        if on:
            self._set_ratio(self.side.crop.ratio.currentData())
        self.refresh()

    def _show_crop(self) -> None:
        if self.canvas.crop is not None and self.session:
            self.canvas.crop = list(self.session.settings["crop"] or WHOLE)

    def _set_ratio(self, ratio) -> None:
        w, h = self.session.picture_size(cropped=False)
        self.canvas.ratio = w / h if ratio == "original" else ratio

    def _crop_ratio(self, ratio) -> None:
        if not self.session or not self.session.photo:
            return
        self._set_ratio(ratio)
        if self.canvas.ratio:
            w, h = self.session.picture_size(cropped=False)
            crop = keep_ratio(list(self.session.settings["crop"] or WHOLE), self.canvas.ratio * h / w)
            self.change({"crop": self._tidy(crop)})
            self._show_crop()

    def suggest_crop(self) -> None:
        s = self.session
        if not s or not s.photo:
            return
        photo, uncropped = s.photo, s.settings | {"crop": None}

        def done(crop: list[float] | None) -> None:
            if self.session is s:
                if crop:
                    self.change({"crop": crop})
                    self._show_crop()
                else:
                    self.say("The AI would leave the framing as it is")

        self._with_model(lambda: self.jobs.run(lambda: Advisor(photo, uncropped).crop(s.picture_size(False)), done, self.say, priority=3))

    # ------------------------------------------------------------------ masks and healing
    def find(self, kind: str) -> None:
        """Let the AI outline the subject, the sky or the vapour around an aircraft; the last two also get slider values."""
        s = self.session
        if not s or not s.photo:
            return
        now = dict(s.settings)
        self.say(f"Looking for the {'aircraft' if kind == 'vapour' else kind}…", 30)

        def done(found: tuple[Settings, str] | None) -> None:
            if self.session is not s:
                return
            if not found:
                return self.say(f"There is no {kind} in this photo that the AI can find")
            self.side.local.add(kind, found[0])
            if found[0]["values"]:
                self.side.local.stop()                                        # show the result, not the mask
            self.say(found[1][:1].upper() + found[1][1:]) if found[1] else self.status.clear()

        self.jobs.run(lambda: automatic.find_area(s.photo, now, kind), done, self.say, priority=3)

    def _seen(self) -> np.ndarray | None:
        s = self.session
        if not s or not s.photo:
            return None
        if self._as_shot is None or self._as_shot[0] is not s.photo:
            self._as_shot = s.photo, as_shot(s.photo, s.settings)
        return self._as_shot[1]

    def remove_object(self, mask: Settings, whole: bool) -> None:
        s = self.session
        if not s or not s.photo:
            return
        now = dict(s.settings)
        self.say("Removing it…", 60)

        def work() -> tuple[Settings, Settings] | None:
            piece = local.remove(s.photo.clean(now), mask, whole)
            if not piece:
                return None
            after = now | {k: v for k, v in defaults().items() if k in ONE_PHOTO or k in ART}
            after["removed"] = [*(now["removed"] or []), piece]
            sky = any(m["kind"] == "sky" for m in now["masks"] or []) and vision.sky(small_render(s.photo, after, 1200))
            return piece, local.found_mask(sky) if isinstance(sky, np.ndarray) else {}         # there is sky behind it now

        def done(answer: tuple[Settings, Settings] | None) -> None:
            if self.session is not s:
                return
            if not answer:
                return self.say("That is too much of the photo to replace")
            piece, sky = answer
            masks = [m | sky if m["kind"] == "sky" else m for m in s.settings["masks"] or [] if m != mask or m["values"]]
            self.change({"removed": [*(s.settings["removed"] or []), piece], "masks": masks or None})
            self.say("Removed. Right-click the place with the Remove tool to bring it back")

        self.jobs.run(work, done, self.say, priority=3)

    def heal_spot(self, x: float, y: float, radius: float) -> None:
        s = self.session
        source = local.find_source(s.photo.clean(s.settings), x, y, radius)
        self.change({"spots": [*(s.settings["spots"] or []), [x, y, radius, *source]]})

    # ------------------------------------------------------------------ presets, copy and paste
    def copy_settings(self) -> None:
        if self.session:
            self.clipboard = {k: v for k, v in self.session.settings.items() if k not in ONE_PHOTO}
            self.say("Settings copied")

    def paste_settings(self) -> None:
        if self.clipboard:
            self.apply_to_selected(self.clipboard)

    def apply_to_selected(self, values: Settings) -> None:
        self.change(values)
        others = [p for p in self.strip.selected() if self.session and p != self.session.path]
        for path in others:
            settings, touched, _ = self._starting_point(path)
            self.store.save_edit(path, settings | values, touched | (values.keys() & PARAMS.keys()))
            self._edited_elsewhere(path)
        if others:
            self.say(f"Applied to {len(others) + 1} photos")

    def _fill_presets(self, menu: QMenu) -> None:
        menu.clear()
        presets = self.store.presets()
        for name, values in presets.items():
            clean = {k: v for k, v in complete(values).items() if k not in ONE_PHOTO | LENS}
            menu.addAction(name, lambda v=clean: self.apply_to_selected(v))
        if not presets:
            menu.addAction("No presets yet").setEnabled(False)
        menu.addSeparator()
        menu.addAction("Save as preset…", self._save_preset)
        if presets:
            remove = menu.addMenu("Delete")
            for name in presets:
                remove.addAction(name, lambda n=name: self._delete_preset(n))
        menu.addSeparator()
        menu.addAction("Import presets…", self._import_presets)
        menu.addAction("Export presets…", self._export_presets).setEnabled(bool(presets))

    def _save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save preset", "Name:")
        name = name.strip()
        if ok and name and self.session:
            if name in self.store.presets() and QMessageBox.question(self, "Save preset", f"Replace the preset “{name}”?") != \
                    QMessageBox.StandardButton.Yes:
                return
            self.store.save_preset(name, self.session.settings)
            self.say(f"Preset “{name}” saved")

    def _delete_preset(self, name: str) -> None:
        if QMessageBox.question(self, "Delete preset", f"Delete the preset “{name}”?") == QMessageBox.StandardButton.Yes:
            self.store.delete_preset(name)

    def _export_presets(self) -> None:
        target, _ = QFileDialog.getSaveFileName(self, "Export presets", "RAW Developer presets.json", "Presets (*.json)")
        if target:
            safe.write_text(Path(target), json.dumps(self.store.presets(), indent=1))

    def _import_presets(self) -> None:
        source, _ = QFileDialog.getOpenFileName(self, "Import presets", "", "Presets (*.json)")
        if not source:
            return
        try:
            for name, values in json.loads(Path(source).read_text("utf-8")).items():
                self.store.save_preset(str(name), complete(values))
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            QMessageBox.warning(self, "Import presets", f"This file has no presets in it: {exc}")

    # ------------------------------------------------------------------ LUTs
    def import_luts(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Import LUTs", "", "LUTs (*.cube *.png *.tif *.tiff)")
        problems, last = [], None
        for f in files:
            try:
                last = f"lut:{looks.add_lut(Path(f))}"
            except (looks.LutError, OSError) as exc:
                problems.append(str(exc))
        if last:
            self.side.looks.reload()
            self.change({"look": last})
        if problems:
            QMessageBox.warning(self, "Import LUTs", "\n".join(problems))

    def remove_lut(self, look: str) -> None:
        if QMessageBox.question(self, "Remove LUT", f"Remove “{looks.title(look)}”? Photos that use it lose this look. "
                                "The file you imported it from stays.") == QMessageBox.StandardButton.Yes:
            looks.remove_lut(look[4:])
            if self.session and self.session.settings["look"] == look:
                self.change({"look": None})
            self.side.looks.reload()

    # ------------------------------------------------------------------ export
    def export_selected(self) -> None:
        paths = self.strip.selected()
        if not paths:
            return self.say("Select a photo first")
        self.save()
        dialog = ExportDialog(self, self.prefs, len(paths))
        if dialog.exec():
            self.prefs.export, self.prefs.export_presets = dialog.result_options(), dialog.presets
            self.store.save_preferences(self.prefs)
            self.export_photos(paths, self.prefs.export)
        else:
            self.store.save_preferences(self.prefs)

    def _fill_exports(self, menu: QMenu) -> None:
        menu.clear()
        for name in self.prefs.export_presets:
            menu.addAction(name, lambda n=name: self._export_as(n))
        menu.addSeparator()
        menu.addAction("Export…", self.export_selected)
        menu.addAction("The whole folder automatically…", self.export_automatically)

    def _export_as(self, preset: str) -> None:
        paths = self.strip.selected()
        if not paths:
            return self.say("Select a photo first")
        self.save()
        self.export_photos(paths, self.prefs.preset(preset))

    def _strip_menu(self, where) -> None:
        menu = QMenu(self)
        self.tools.fill(menu)
        menu.addSeparator()
        menu.addAction("Export…", self.export_selected).setEnabled(bool(self.strip.selected()))
        menu.exec(where)
        menu.deleteLater()

    def export_photos(self, paths: list[Path], options: ExportOptions) -> None:
        options = replace(options)
        if self.session and self.session.path in paths:       # what you export is what you meant
            self._learn(self.session)

        root, taken = self.folder, set()

        def done(path: Path, _target: Path | None = None) -> None:
            self.store.mark_exported(path)
            self.model.state[path] = "exported"
            self.model.refresh(path)

        def one(path: Path) -> Path | None:
            others = self.store.other_versions(path) if options.versions else {}
            for name, settings in others.items():
                export(path, settings, options, name, root, taken)
            return export(path, self._starting_point(path)[0], options, self.store.versions(path)[1] if others else "", root, taken)

        self._batch(paths, one, "Exporting", done)

    # ------------------------------------------------------------------ everything automatically
    def export_automatically(self) -> None:
        """Every photo of the folder with what the AI suggests, and then a look at the result."""
        folder = self._raw_folder if self._review else self.folder
        if not folder:
            return self.say("Open a folder first")
        images = self.top.images.isChecked()
        dialog = AutoDialog(self, self.prefs, folder, self.jobs, images)
        if not dialog.exec():
            return
        auto, options = dialog.options()
        self.prefs.auto = auto
        self.store.save_preferences(self.prefs)
        self._save_timer.stop()
        self.save()
        output = Path(auto.output)

        def look() -> list[Path]:
            photos = find_photos(folder, auto.subfolders, images)
            return [p for p in photos if p.suffix.lower() in RAW_EXTENSIONS or not p.is_relative_to(output)]

        self._with_model(lambda: self.jobs.run(look, lambda photos: self._export_all(photos, folder, auto, options, output), self.say))

    def _export_all(self, photos: list[Path], folder: Path, auto, options: ExportOptions, output: Path) -> None:
        if not photos:
            return self.say("No photos in this folder")
        taken, prefs, before = set(), replace(self.prefs), self.folder

        def one(path: Path) -> Path | None:
            return export(path, lambda: automatic.develop(path, self.store, prefs, auto), options, root=folder, taken=taken)

        def done(path: Path, target: Path | None = None) -> None:
            if target:
                self.store.mark_exported(path)
            self.model.state[path] = "exported"
            self.model.refresh(path)
            if target and self.session and self.session.path == path and not self.session.changed:
                self.session = None                          # show what the AI made of the photo that is open
                self.open_photo(path)

        def after(_count: int) -> None:
            if output.is_dir() and self.folder in (before, folder):               # not if you went on somewhere else
                self.review(output, folder)
            elif output.is_dir():
                self.say(f"The automatic export is ready: {output}", 30)

        self._batch(photos, one, "Developing", done, after)

    def review(self, output: Path, raw_folder: Path) -> None:
        """Look through exported photos, to delete what you do not like."""
        self._review, self._raw_folder = output, raw_folder
        self.top.browsing.setChecked(True)
        self.open_path(output)

    def _leave_review(self) -> None:
        self._review = None
        if self._raw_folder:
            self.open_path(self._raw_folder)

    def delete_selected(self) -> None:
        """To the Recycle Bin. Exported photos at once; it asks first for anything else."""
        paths = self.strip.selected()
        if not paths:
            return
        many = f"{len(paths)} photos" if len(paths) > 1 else paths[0].name
        exports = self._review and all(p.suffix.lower() not in RAW_EXTENSIONS and p.is_relative_to(self._review) for p in paths)
        if not exports and QMessageBox.question(
                self, "Delete", f"Move {many} to the Recycle Bin? "
                "These are not exported copies but your own files.") != QMessageBox.StandardButton.Yes:
            return
        rows = [self.model.rows[p] for p in paths]
        if self.session and self.session.path in paths:
            self._leave()
            self.session = None
        gone, until = set(), time.monotonic() + 3

        def trash(path: Path) -> bool:
            """Windows refuses while a photo is still being read, for its thumbnail for instance: try a little longer."""
            while not QFile.moveToTrash(str(path)):
                if time.monotonic() > until or not path.exists():
                    return False
                time.sleep(0.05)
            return True

        for path in paths:
            extra = sidecar.find(path) if path.suffix.lower() in RAW_EXTENSIONS else None
            if trash(path):
                gone.add(path)
                self.loaded.pop(path, None)
                if extra:
                    trash(extra)
        self.photos = [p for p in self.photos if p not in gone]
        rest = [p for p in self.model.photos if p not in gone]
        following = rest[min(rows[0], len(rest) - 1)] if rest else None
        self.apply_search(following)
        if self.top.browsing.isChecked():
            self.browser.show_current()
        failed = len(paths) - len(gone)
        self.say(f"{len(gone)} photo{'s' * (len(gone) != 1)} moved to the Recycle Bin"
                 + (f", {failed} could not be moved (open in another program?)" if failed else ""))

    # ------------------------------------------------------------------ preferences and updates
    def _folded(self, panel: str, open_: bool) -> None:
        folded = set(self.prefs.collapsed)
        folded.discard(panel) if open_ else folded.add(panel)
        self.prefs.collapsed = sorted(folded)
        self.store.save_preferences(self.prefs)
        if panel in ("looks", "art") and open_:
            self._sample_timer.start()

    def edit_preferences(self) -> None:
        dialog = PreferencesDialog(self, self.prefs, self.store)
        dialog.check_updates.clicked.connect(lambda: self.updates.check())
        if not dialog.exec():
            return
        self.prefs = dialog.result_preferences()
        self.store.save_preferences(self.prefs)
        self.updates.automatic = self.prefs.auto_update
        if self.side.crop.crop.isChecked():
            self.side.crop.crop.setChecked(False)
        theme.apply_theme(QApplication.instance(), self.prefs.accent, self.prefs.background)
        self.side.build(self.prefs)
        self._connect_panels()
        if self.session:
            self.side.show_settings(self.session.settings)
            self.side.show_advice(self.session.advice)
            if self.session.photo:
                self.side.show_photo(self.session.photo)
            self._sample_timer.start()

    def _offer_update(self, text: str) -> None:
        self.update_button.setText(text)
        self.update_button.show()

    def _restart_for_update(self) -> None:
        self._relaunch = True
        self.close()

    def closeEvent(self, event) -> None:
        question = f"{self._exporting} photos are still being processed. Stop and close?"
        if self._exporting and QMessageBox.question(self, "Still busy", question) != QMessageBox.StandardButton.Yes:
            self._relaunch = False
            return event.ignore()
        self._leave()
        self._scan += 1                                       # stop looking for photos
        self.store.save_preferences(self.prefs)
        self.renderer.stop()
        self.session = None                                   # stops the AI noise reduction
        for jobs in (self.export_jobs, self.thumb_jobs, self.folder_jobs, self.tools.heavy):
            jobs.stop()
        self.jobs.pool.waitForDone(8000)                      # learning from the last photo
        self.updates.install(self._relaunch)
        self.store.close()
        event.accept()


# ------------------------------------------------------------------ starting
class SingleInstance(QObject):
    """Opening a folder from RAW Sorter while the app already runs shows it in that window."""

    received = Signal(list)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.name = f"RAWDeveloper-{getpass.getuser()}"
        self.server = QLocalServer(self)
        self.server.newConnection.connect(self._read)

    def hand_over(self, args: list[str]) -> bool:
        """Give the arguments to the window that is already open. False: there is none, or it does not answer."""
        socket = QLocalSocket()
        socket.connectToServer(self.name)
        if not socket.waitForConnected(300):
            return False
        socket.write(json.dumps(args).encode() + b"\n")
        return socket.waitForReadyRead(3000)                # it confirms that it got them

    def listen(self) -> None:
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        QLocalServer.removeServer(self.name)
        self.server.listen(self.name)

    def _read(self) -> None:
        socket = self.server.nextPendingConnection()
        socket.disconnected.connect(socket.deleteLater)

        def collect() -> None:
            if not socket.canReadLine():
                return
            try:
                args = json.loads(bytes(socket.readLine()).decode())
            except ValueError:
                args = []
            socket.write(b"ok\n")
            socket.flush()
            self.received.emit([str(a) for a in args])

        socket.readyRead.connect(collect)
        collect()


def _arguments(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="RAWDeveloper")
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--select", type=Path, help="the photo to open")
    parser.add_argument("--only", type=Path, help="a text file with the photos to show, one on each line")
    parser.add_argument("--browse", action="store_true", help="show the thumbnails of the folder")
    known, _ = parser.parse_known_args(args)                 # RAW Sorter may be newer and know more options
    return known


def _open(window: MainWindow, args: argparse.Namespace) -> None:
    try:
        only = [Path(line) for line in args.only.read_text("utf-8").splitlines() if line] if args.only else None
    except (OSError, ValueError):                            # then the whole folder
        only = None
    if only or args.browse:
        window.top.browsing.setChecked(not only)
    window.open_path(args.path, args.select, only)


def run(args: list[str]) -> int:
    app = QApplication(sys.argv[:1])
    app.setApplicationName("RAW Developer")
    wanted = _arguments(args)
    for name in ("path", "select", "only"):                # the window that is already open may be in another folder
        if getattr(wanted, name):
            setattr(wanted, name, getattr(wanted, name).resolve())
    pass_on = [str(wanted.path)] if wanted.path else []
    for name in ("select", "only"):
        if wanted.path and getattr(wanted, name):
            pass_on += [f"--{name}", str(getattr(wanted, name))]
    instance = SingleInstance(app)
    if instance.hand_over(pass_on + ["--browse"] * wanted.browse):
        return 0
    instance.listen()
    store = Store()
    prefs = store.load_preferences()
    theme.apply_theme(app, prefs.accent, prefs.background)
    app.setWindowIcon(theme.app_icon())
    window = MainWindow(store)

    def open_from_outside(args: list[str]) -> None:
        if (asked := _arguments(args)).path:
            _open(window, asked)
        window.setWindowState(window.windowState() & ~Qt.WindowState.WindowMinimized)
        window.raise_()
        window.activateWindow()

    instance.received.connect(open_from_outside)
    window.trouble.connect(lambda text: window.say(text, 30))
    safe.watch(store.folder, window.trouble.emit)
    window.show()
    wanted.path = wanted.path or (Path(prefs.last_folder) if prefs.last_folder else None)
    if wanted.path and wanted.path.exists():
        _open(window, wanted)
    return app.exec()
