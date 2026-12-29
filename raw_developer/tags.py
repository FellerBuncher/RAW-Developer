"""Search by what RAW Sorter knows: people, aircraft and other types, kind of photo and stars.

Tags come from the XMP keywords, plus RAW Sorter's own database (opened read-only) for names that were given but
not written to a sidecar yet.
"""
from __future__ import annotations

import os
import sqlite3
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import sidecar


@dataclass
class Tagged:
    rating: int | None = None
    tags: list[str] = field(default_factory=list)


def raw_sorter_db() -> Path:
    home = os.environ.get("RAW_SORTER_HOME")
    if home:
        return Path(home) / "store.db"
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "RAWSorter" / "store.db"
    return Path.home() / ".raw_sorter" / "store.db"


def _norm(path: str | Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def raw_sorter_names(db: Path | None = None) -> dict[str, tuple[Path, list[str]]]:
    """Where a photo is now -> its names, following every move RAW Sorter made."""
    db = db or raw_sorter_db()
    if not db.exists():
        return {}
    try:
        con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
        try:
            names = con.execute("SELECT path, name FROM names ORDER BY updated").fetchall()
            moved = dict(con.execute("SELECT path, dest FROM placements").fetchall())
        finally:
            con.close()
    except sqlite3.Error:                       # another version of RAW Sorter, or busy
        return {}
    out: dict[str, tuple[Path, list[str]]] = {}
    for path, name in names:
        places = [path]
        while (dest := moved.get(places[-1])) and dest not in places:
            places.append(dest)
        for place in places:                    # copied photos keep their names in both places
            tags = out.setdefault(_norm(place), (Path(place), []))[1]
            if name not in tags:
                tags.append(name)
    return out


def earlier_names(photos: Iterable[Path], db: Path | None = None) -> dict[Path, list[str]]:
    """The other file names these photos had, for those RAW Sorter moved or renamed."""
    db = db or raw_sorter_db()
    if not db.exists():
        return {}
    came_from: dict[str, str] = {}
    places: dict[str, list[str]] = {}
    try:
        con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
        try:
            for path, dest in con.execute("SELECT path, dest FROM placements"):
                came_from[_norm(dest)] = path
            if con.execute("SELECT 1 FROM sqlite_master WHERE name = 'trail'").fetchone():
                for path, dest in con.execute("SELECT path, dest FROM trail ORDER BY rowid DESC"):
                    places.setdefault(path, []).append(dest)
        finally:
            con.close()
    except sqlite3.Error:                       # another version of RAW Sorter, or busy
        return {}
    out: dict[Path, list[str]] = {}
    for photo in photos:
        names, here, seen = [], _norm(photo), set()
        while here not in seen and (path := came_from.get(here)):
            seen.add(here)
            names += [Path(p).name.lower() for p in (*places.get(path, ()), path)]
            here = _norm(path)
        if names := [n for n in dict.fromkeys(names) if n != photo.name.lower()]:
            out[photo] = names
    return out


class TagIndex:
    def __init__(self, names: dict[str, tuple[Path, list[str]]] | None = None):
        self.names = raw_sorter_names() if names is None else names
        self.photos: dict[Path, Tagged] = {}

    def add(self, photos: Iterable[Path]) -> None:
        for photo in photos:
            info = sidecar.read(photo)
            extra = self.names.get(_norm(photo), (photo, []))[1]
            self.photos[photo] = Tagged(info.rating, list(dict.fromkeys(info.keywords + extra)))

    def counts(self, photos: Iterable[Path] | None = None) -> list[tuple[str, int]]:
        """Every tag with its number of photos, most used first."""
        chosen = self.photos if photos is None else photos
        found = Counter(t for p in chosen for t in (self.photos[p].tags if p in self.photos else ()))
        return sorted(found.items(), key=lambda t: (-t[1], t[0].lower()))

    def matches(self, photo: Path, query: str, stars: int = 0) -> bool:
        """All words must occur in the tags, the file name or the folder; "quotes" keep a name together."""
        info = self.photos.get(photo, Tagged())
        if stars and (info.rating or 0) < stars:
            return False
        text = " | ".join([*info.tags, photo.stem, photo.parent.name]).lower()
        return all(word in text for word in split_query(query))

    def elsewhere(self, query: str, known: Iterable[Path]) -> list[Path]:
        """Photos outside the opened folder that RAW Sorter has names for and that match."""
        here = {_norm(p) for p in known}
        words = split_query(query)
        return sorted(path for key, (path, tags) in self.names.items()
                      if words and key not in here and all(w in " | ".join(tags).lower() for w in words) and path.exists())


def split_query(query: str) -> list[str]:
    parts = query.lower().split('"')
    words = [w for i, part in enumerate(parts) for w in ([part.strip()] if i % 2 else part.replace(",", " ").split())]
    return [w for w in words if w]
