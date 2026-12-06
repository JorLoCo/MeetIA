"""Lo que MeetIA recuerda entre usos: la última carpeta de destino elegida y el glosario.

Se guarda solo en este equipo (registro de Windows del usuario), nunca junto a las reuniones.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from PySide6.QtCore import QSettings

_DESTINATION = "destino"
_GLOSSARY = "glosario"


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


def clean_glossary(terms: Iterable[str]) -> list[str]:
    """Sin espacios de más, vacíos ni repetidos (sin distinguir mayúsculas), en su orden."""
    seen: set[str] = set()
    result: list[str] = []
    for term in terms:
        term = " ".join(term.split())
        if term and term.casefold() not in seen:
            seen.add(term.casefold())
            result.append(term)
    return result


def glossary() -> list[str]:
    """Nombres propios que Whisper y el modelo deben escribir así (personas, empresas…)."""
    value = _settings().value(_GLOSSARY)
    return clean_glossary(str(value).splitlines()) if value else []


def save_glossary(terms: Iterable[str]) -> list[str]:
    cleaned = clean_glossary(terms)
    settings = _settings()
    settings.setValue(_GLOSSARY, "\n".join(cleaned))
    settings.sync()
    return cleaned
