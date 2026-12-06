"""Lo que MeetIA recuerda entre usos: la última carpeta de destino elegida."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QSettings

_DESTINATION = "destino"


def _settings() -> QSettings:
    """``MEETIA_SETTINGS`` (un archivo .ini) o el registro de Windows del usuario."""
    ini = os.environ.get("MEETIA_SETTINGS")
    if ini:
        return QSettings(ini, QSettings.Format.IniFormat)
    return QSettings("MeetIA", "MeetIA")


def last_destination() -> Path | None:
    """La última carpeta de destino, si todavía existe."""
    value = _settings().value(_DESTINATION)
    if not value:
        return None
    folder = Path(str(value))
    return folder if folder.is_dir() else None


def remember_destination(folder: Path) -> None:
    settings = _settings()
    settings.setValue(_DESTINATION, str(folder))
    settings.sync()
