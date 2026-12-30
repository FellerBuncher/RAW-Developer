"""Everything the app remembers, in one local folder: your edits, presets, settings and what it learned.

Windows: %LOCALAPPDATA%\\RAWDeveloper, elsewhere ~/.raw_developer, or $RAW_DEVELOPER_HOME.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from .learning import Example, Taste
from .params import LENS, ONE_PHOTO, Settings, changed, complete
from .tags import earlier_names

SCHEMA = """
CREATE TABLE IF NOT EXISTS edits (photo TEXT PRIMARY KEY, path TEXT, settings TEXT, touched TEXT, updated REAL, exported REAL);
CREATE TABLE IF NOT EXISTS automatic (photo TEXT PRIMARY KEY, mark TEXT);
CREATE TABLE IF NOT EXISTS examples (photo TEXT PRIMARY KEY, scene TEXT, embedding BLOB, neutral TEXT, final TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS presets (name TEXT PRIMARY KEY, settings TEXT);
CREATE TABLE IF NOT EXISTS versions (photo TEXT, name TEXT, settings TEXT, touched TEXT, made REAL, PRIMARY KEY (photo, name));
"""


def data_dir() -> Path:
    if os.environ.get("RAW_DEVELOPER_HOME"):
        path = Path(os.environ["RAW_DEVELOPER_HOME"])
    elif os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        path = Path(os.environ["LOCALAPPDATA"]) / "RAWDeveloper"
    else:
        path = Path.home() / ".raw_developer"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class ExportOptions:
    folder: str = ""                       # "" = a folder "JPEG" (or "TIFF") next to the photo
    format: str = "JPEG"                   # or TIFF, 16 bits per colour
    quality: int = 92
    long_edge: int = 0                     # 0 = full size
    space: str = "sRGB"
    sharpen: str = "standard"              # off, standard, strong (after resizing)
    name: str = "{name}"
    metadata: bool = True
    location: bool = False                 # include GPS
    watermark: str = ""
    enlarge: bool = False                  # twice as large, by the AI
    versions: bool = False                 # every version of a photo, not just the one you see
    tree: bool = True                      # the sub-folders of the opened folder return in the export folder
    existing: str = "number"               # if the file is there already: number (name-2), replace, skip


@dataclass
class AutoOptions:
    """The automatic export of a whole folder: what the AI does besides the sliders, and what was chosen last."""
    subfolders: bool = True
    filter: bool = True                    # the filter you usually choose for such photos
    sky: bool = True
    vapour: bool = False
    crop: bool = False
    preset: str = ""                       # an export preset; "" = the settings of the last export
    folder: str = ""
    existing: str = "skip"
    source: str = ""                       # the last folder and where its photos went; RAW Sorter reads these
    output: str = ""


EXPORT_PRESETS = {
    "Full size": {"quality": 95},
    "Instagram": {"long_edge": 1350},
    "Print": {"format": "TIFF", "space": "Adobe RGB", "sharpen": "strong"},
    "Web": {"long_edge": 2048, "quality": 85},
}


@dataclass
class Preferences:
    ai_strength: int = 100
    ai_on_open: bool = False               # suggest by itself for photos without edits
    ai_off: list[str] = field(default_factory=list)          # sliders "Suggest all" must leave alone
    learn: bool = True
    panels: list[str] = field(default_factory=list)          # order; empty = standard
    hidden_panels: list[str] = field(default_factory=list)
    collapsed: list[str] = field(default_factory=lambda: ["curve", "mixer", "grading", "detail", "effects", "geometry"])
    accent: str = "#f5a623"
    background: str = "dark"
    show_clipping: bool = False
    show_focus: bool = False
    write_xmp: bool = False
    subfolders: bool = True
    images_too: bool = False
    last_folder: str = ""
    browsing: bool = False                 # the folder browser is open
    thumb_width: int = 180
    auto_update: bool = True
    export: ExportOptions = field(default_factory=ExportOptions)
    auto: AutoOptions = field(default_factory=AutoOptions)
    export_presets: dict[str, dict] = field(default_factory=lambda: dict(EXPORT_PRESETS))
    paper: str = "Glossy photo paper"      # what the print preview shows, or an ICC profile

    @classmethod
    def from_dict(cls, data: dict) -> Preferences:
        parts = {"export": ExportOptions, "auto": AutoOptions}
        return cls(**{k: v for k, v in _known(cls, data).items() if k not in parts},
                   **{name: kind(**_known(kind, data.get(name) or {})) for name, kind in parts.items()})

    def preset(self, name: str) -> ExportOptions:
        """An export preset. Folder, file name and watermark stay as they are, unless the preset has its own."""
        now = self.export
        return replace(ExportOptions(now.folder, name=now.name, watermark=now.watermark, metadata=now.metadata, location=now.location,
                                     tree=now.tree, existing=now.existing),
                       **_known(ExportOptions, self.export_presets[name]))


def _known(kind, values: dict) -> dict:
    """What we can use of settings that another version may have written."""
    standard = kind()
    return {f.name: values[f.name] for f in fields(kind)
            if f.name in values and isinstance(values[f.name], type(getattr(standard, f.name)))}


def photo_key(path: Path) -> str:
    """Name and size: an edit survives when RAW Sorter (or you) moves the photo to another folder."""
    return f"{path.name.lower()}|{path.stat().st_size}"


class Store:
    def __init__(self, folder: Path | None = None):
        self.folder = folder or data_dir()
        self._db = sqlite3.connect(self.folder / "developer.db", check_same_thread=False)
        self._lock = threading.RLock()
        self._db.executescript(SCHEMA)
        self._taste: Taste | None = None

    def _q(self, sql: str, *args) -> list:
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
            self._db.commit()
            return rows

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ edits
    def edit(self, path: Path) -> tuple[Settings, set[str]] | None:
        """The saved settings of a photo and which sliders were touched."""
        rows = self._q("SELECT settings, touched FROM edits WHERE photo = ?", photo_key(path))
        return (complete(json.loads(rows[0][0])), set(json.loads(rows[0][1]))) if rows else None

    def save_edit(self, path: Path, settings: Settings, touched: set[str]) -> None:
        self._q("INSERT INTO edits VALUES (?, ?, ?, ?, ?, NULL) ON CONFLICT(photo) DO UPDATE SET path = excluded.path, "
                "settings = excluded.settings, touched = excluded.touched, updated = excluded.updated",
                photo_key(path), str(path), json.dumps(changed(settings)), json.dumps(sorted(touched)), time.time())

    def save_automatic(self, path: Path, settings: Settings, touched: set[str]) -> None:
        """An edit made by the AI alone. It counts as yours as soon as you change it."""
        self.save_edit(path, settings, touched)
        self._q("INSERT OR REPLACE INTO automatic VALUES (?, ?)", photo_key(path), self._mark(path))

    def is_automatic(self, path: Path) -> bool:
        return bool(self._q("SELECT 1 FROM automatic WHERE photo = ? AND mark = ?", photo_key(path), self._mark(path)))

    def _mark(self, path: Path) -> str:
        """A fingerprint of the saved edit."""
        rows = self._q("SELECT settings FROM edits WHERE photo = ?", photo_key(path))
        return hashlib.sha256(rows[0][0].encode()).hexdigest() if rows else ""

    def mark_exported(self, path: Path) -> None:
        self._q("UPDATE edits SET exported = ? WHERE photo = ?", time.time(), photo_key(path))

    def edited(self) -> dict[str, bool]:
        """photo key -> has it been exported since the last change?"""
        return {k: bool(e and e >= u) for k, u, e in self._q("SELECT photo, updated, exported FROM edits")}

    def follow(self, photos: Iterable[Path]) -> None:
        """RAW Sorter can rename photos: give the edits and versions made under an earlier name to the new one."""
        edited = self.edited()
        for path, names in (earlier_names(photos) if edited else {}).items():
            if not path.exists() or (key := photo_key(path)) in edited:
                continue
            size = key.rsplit("|", 1)[1]
            if old := next((k for n in names if (k := f"{n}|{size}") in edited), None):
                self._q("INSERT OR IGNORE INTO versions SELECT ?, name, settings, touched, made FROM versions WHERE photo = ?", key, old)
                self._q("INSERT OR IGNORE INTO edits SELECT ?, ?, settings, touched, updated, exported FROM edits WHERE photo = ?",
                        key, str(path), old)
                self._q("INSERT OR IGNORE INTO automatic SELECT ?, mark FROM automatic WHERE photo = ?", key, old)

    # ------------------------------------------------------------------ versions
    # The version you see is in `edits`; its row here has no settings. A photo without rows has one version.
    def versions(self, path: Path) -> tuple[list[str], str]:
        """The names of all versions, oldest first, and the one you see."""
        rows = self._q("SELECT name, settings FROM versions WHERE photo = ? ORDER BY made", photo_key(path))
        return ([n for n, _ in rows], next(n for n, s in rows if s is None)) if rows else (["Version 1"], "Version 1")

    def _put_away(self, path: Path) -> None:
        """Keep the version you see in its own row."""
        key, (_, name) = photo_key(path), self.versions(path)
        settings, touched = self.edit(path) or ({}, set())
        self._q("INSERT INTO versions VALUES (?, ?, ?, ?, ?) ON CONFLICT(photo, name) DO UPDATE SET settings = excluded.settings, "
                "touched = excluded.touched", key, name, json.dumps(changed(settings)), json.dumps(sorted(touched)), time.time())

    def new_version(self, path: Path, name: str) -> None:
        """Start another version, as a copy of the one you see."""
        if name in self.versions(path)[0]:
            raise ValueError(f"There already is a version “{name}”")
        self._put_away(path)
        self._q("INSERT INTO versions VALUES (?, ?, NULL, NULL, ?)", photo_key(path), name, time.time())

    def show_version(self, path: Path, name: str) -> None:
        if name == self.versions(path)[1]:
            return
        self._put_away(path)
        settings, touched = self._q("SELECT settings, touched FROM versions WHERE photo = ? AND name = ?", photo_key(path), name)[0]
        self.save_edit(path, complete(json.loads(settings)), set(json.loads(touched)))
        self._q("UPDATE versions SET settings = NULL, touched = NULL WHERE photo = ? AND name = ?", photo_key(path), name)

    def delete_version(self, path: Path, name: str) -> None:
        """Not the one you see."""
        self._q("DELETE FROM versions WHERE photo = ? AND name = ? AND settings IS NOT NULL", photo_key(path), name)

    def other_versions(self, path: Path) -> dict[str, Settings]:
        rows = self._q("SELECT name, settings FROM versions WHERE photo = ? AND settings IS NOT NULL ORDER BY made", photo_key(path))
        return {n: complete(json.loads(s)) for n, s in rows}

    # ------------------------------------------------------------------ learning
    def learn(self, path: Path, example: Example) -> None:
        vector = None if example.embedding is None else example.embedding.astype(np.float32).tobytes()
        self._q("INSERT OR REPLACE INTO examples VALUES (?, ?, ?, ?, ?, ?)", photo_key(path), example.scene, vector,
                json.dumps(example.neutral), json.dumps(example.final), time.time())
        self._taste = None

    def taste(self) -> Taste:
        if self._taste is None:
            rows = self._q("SELECT scene, embedding, neutral, final FROM examples ORDER BY updated")
            self._taste = Taste([Example(s, None if v is None else np.frombuffer(v, np.float32), json.loads(n), json.loads(f))
                                 for s, v, n, f in rows])
        return self._taste

    def forget_taste(self) -> None:
        self._q("DELETE FROM examples")
        self._taste = None

    # ------------------------------------------------------------------ presets
    def presets(self) -> dict[str, Settings]:
        return {n: json.loads(s) for n, s in self._q("SELECT name, settings FROM presets ORDER BY name COLLATE NOCASE")}

    def save_preset(self, name: str, settings: Settings) -> None:
        kept = {k: v for k, v in changed(settings).items() if k not in ONE_PHOTO | LENS}
        self._q("INSERT OR REPLACE INTO presets VALUES (?, ?)", name, json.dumps(kept))

    def delete_preset(self, name: str) -> None:
        self._q("DELETE FROM presets WHERE name = ?", name)

    # ------------------------------------------------------------------ preferences
    def load_preferences(self) -> Preferences:
        try:
            return Preferences.from_dict(json.loads((self.folder / "settings.json").read_text("utf-8")))
        except (OSError, ValueError, TypeError, AttributeError):
            return Preferences()

    def save_preferences(self, p: Preferences) -> None:
        temporary = self.folder / "settings.json.new"
        temporary.write_text(json.dumps(asdict(p), indent=1), "utf-8")
        os.replace(temporary, self.folder / "settings.json")
