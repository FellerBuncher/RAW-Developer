"""Updates straight from this project's GitHub releases.

The app looks for a newer release, downloads RAWDeveloper-Setup.exe in the background, checks it against the SHA-256
that GitHub publishes, and installs it when you restart or close the app.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

REPO = "FellerBuncher/RAW-Developer"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
PAGE = f"https://github.com/{REPO}/releases/latest"
ASSET = "RAWDeveloper-Setup.exe"


@dataclass(frozen=True)
class Release:
    version: str
    url: str                 # the installer
    sha256: str
    notes: str = ""
    page: str = PAGE


def parse(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3]) or (0,)


def _get(url: str, timeout: float):
    request = urllib.request.Request(url, headers={"User-Agent": "RAW-Developer-updater",
                                                   "Accept": "application/vnd.github+json"})
    return urllib.request.urlopen(request, timeout=timeout)


def latest(timeout: float = 8) -> Release | None:
    """The latest release; raises OSError when GitHub cannot be reached."""
    with _get(API, timeout) as r:
        data = json.load(r)
    asset = next((a for a in data.get("assets", []) if a.get("name") == ASSET), None)
    if not asset:
        return None
    digest = asset.get("digest") or ""
    return Release(data.get("tag_name", "0"), asset["browser_download_url"],
                   digest.removeprefix("sha256:") if digest.startswith("sha256:") else "",
                   data.get("body") or "", data.get("html_url") or PAGE)


def check(current: str) -> Release | None:
    """The latest release if it is newer than `current`."""
    release = latest()
    return release if release and parse(release.version) > parse(current) else None


def installed() -> bool:
    """Running as the installed program? Only then can it replace itself."""
    return bool(getattr(sys, "frozen", False)) and sys.platform == "win32"


def download(release: Release, progress: Callable[[int, int], None] | None = None) -> Path:
    if not release.sha256:
        raise OSError("GitHub published no checksum for this release")
    for old in Path(tempfile.gettempdir()).glob("rawdeveloper-update-*"):
        shutil.rmtree(old, ignore_errors=True)
    target = Path(tempfile.mkdtemp(prefix="rawdeveloper-update-")) / ASSET
    digest = hashlib.sha256()
    with _get(release.url, 30) as r, open(target, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 18):
            f.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    if digest.hexdigest() != release.sha256:
        target.unlink()
        raise OSError("the download did not match GitHub's checksum")
    return target


def install(setup: Path, relaunch: bool) -> None:
    """Start the installer on its own; the caller quits so its files can be replaced."""
    log = Path(tempfile.gettempdir()) / "RAWDeveloper-update.log"
    subprocess.Popen([str(setup), "/SILENT" if relaunch else "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
                      "/CLOSEAPPLICATIONS", f"/LOG={log}", "/UPDATE=1", f"/RELAUNCH={int(relaunch)}"],
                     creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
                     close_fds=True, cwd=setup.parent)
