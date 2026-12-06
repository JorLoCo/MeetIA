"""Lo que MeetIA recuerda entre usos: la última carpeta de destino elegida y desde qué
confianza de Whisper se subrayan las palabras dudosas."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QSettings

_DESTINATION = "destino"
_DOUBT = "umbral_dudosas"
# Por debajo de esta confianza (en %), una palabra se subraya como dudosa.
DEFAULT_DOUBT_PERCENT = 50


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


def doubt_percent() -> int:
    """Confianza (0 a 100) por debajo de la cual una palabra se subraya como dudosa."""
    try:
        value = int(_settings().value(_DOUBT, DEFAULT_DOUBT_PERCENT))
    except (TypeError, ValueError):
        return DEFAULT_DOUBT_PERCENT
    return min(max(value, 0), 100)


def remember_doubt_percent(percent: int) -> None:
    settings = _settings()
    settings.setValue(_DOUBT, min(max(int(percent), 0), 100))
    settings.sync()
