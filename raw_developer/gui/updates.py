"""Keeps the app up to date without getting in the way."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices

from .. import __version__, updater
from .jobs import Jobs

EVERY = 4 * 60 * 60 * 1000


class Updates(QObject):
    """Checks at start and every few hours; downloads in the background; installs at restart or on closing."""

    available = Signal(str)                    # text for the update button
    message = Signal(str)
    restart = Signal()                         # close the app, the installer takes over

    def __init__(self, jobs: Jobs, automatic: bool, parent: QObject):
        super().__init__(parent)
        self.jobs, self.automatic = jobs, automatic
        self.release: updater.Release | None = None
        self.setup: Path | None = None
        self._busy = False
        timer = QTimer(self, interval=EVERY)
        timer.timeout.connect(self._regular)
        timer.start()
        QTimer.singleShot(2500, self._regular)

    def _regular(self) -> None:
        if self.automatic and self.setup is None:
            self.check(quiet=True)

    def check(self, quiet: bool = False) -> None:
        if self._busy:
            return
        self._busy = True

        def found(release: updater.Release | None) -> None:
            self._busy = False
            if release is None:
                if not quiet:
                    self.message.emit(f"You have the latest version ({__version__})")
                return
            self.release = release
            if updater.installed() and self.automatic:
                self._download(then_restart=False)
            else:
                self.available.emit(f"Update to {release.version}")

        def failed(reason: str) -> None:
            self._busy = False
            if not quiet:
                self.message.emit(f"Could not check for updates: {reason}")

        self.jobs.run(lambda: updater.check(__version__), found, failed)

    def _download(self, then_restart: bool) -> None:
        release, self._busy = self.release, True

        def ready(setup: Path) -> None:
            self._busy, self.setup = False, setup
            self.available.emit(f"Restart to update to {release.version}")
            if then_restart:
                self.restart.emit()

        def failed(reason: str) -> None:
            self._busy = False
            self.available.emit(f"Update to {release.version}")
            self.message.emit(f"The update could not be downloaded: {reason}")

        self.jobs.run(lambda progress: updater.download(release, progress), ready, failed,
                      lambda done, total: self.message.emit(f"Downloading update… {100 * done // max(1, total)}%"))

    def clicked(self) -> None:
        """The update button in the info bar."""
        if self.setup:
            self.restart.emit()
        elif self.release and updater.installed():
            if not self._busy:
                self._download(then_restart=True)
        elif self.release:
            QDesktopServices.openUrl(QUrl(self.release.page))

    def install(self, relaunch: bool) -> None:
        if self.setup and self.setup.exists():
            updater.install(self.setup, relaunch)
