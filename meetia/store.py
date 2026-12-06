"""Reuniones guardadas: la transcripción de cada grabación y, si se extrajeron, sus puntos.

Cada reunión es un JSON en ``Documentos\\MeetIA\\reuniones`` con el nombre de la
grabación delante, para saber de cuál es. La clave incluye la ruta, el tamaño y la
fecha de la grabación, el modelo de Whisper y el idioma: si la grabación cambia, se
transcribe otra vez. No caducan: una reunión se puede volver a abrir semanas
después sin transcribirla ni extraer sus puntos otra vez.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from meetia.ai.extract import Point
from meetia.core.transcript import Transcript

log = logging.getLogger(__name__)

STORE_VERSION = 1


def data_dir() -> Path:
    """Carpeta de datos de MeetIA (``MEETIA_DATA`` o ``Documentos\\MeetIA``)."""
    override = os.environ.get("MEETIA_DATA")
    return Path(override) if override else Path.home() / "Documents" / "MeetIA"


def meetings_dir() -> Path:
    return data_dir() / "reuniones"


def meeting_file(path: Path, model: str, language: str) -> Path:
    stat = path.stat()
    raw = (f"{STORE_VERSION}|{os.path.normcase(str(path.resolve()))}|{stat.st_size}"
           f"|{stat.st_mtime_ns}|{model}|{language}")
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    stem = re.sub(r"[^\w\- ]+", "", path.stem).strip()[:60] or "grabacion"
    return meetings_dir() / f"{stem}-{digest}.json"


def _read(file: Path) -> dict | None:
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        log.warning("Reunión guardada ilegible: %s", file)
        return None
    return data if isinstance(data, dict) else None


def _write(file: Path, data: dict) -> bool:
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, file)
    except OSError:
        log.warning("No se pudo guardar la reunión %s", file, exc_info=True)
        return False
    return True


def load_transcript(path: Path, models: Sequence[str], language: str) -> Transcript | None:
    """La transcripción guardada con el primero de ``models`` que la tenga."""
    for model in models:
        file = meeting_file(path, model, language)
        data = _read(file)
        if data is None:
            continue
        try:
            return Transcript.from_dict(data)
        except (KeyError, TypeError, ValueError):
            log.warning("Transcripción guardada ilegible: %s", file)
    return None


def save_transcript(path: Path, transcript: Transcript, language: str) -> None:
    """Guarda la transcripción; los puntos que ya hubiera se pierden (son de otra)."""
    _write(meeting_file(path, transcript.model, language),
           {"source": str(path.resolve()), **transcript.to_dict()})


def load_points(path: Path, model: str, language: str) -> list[Point] | None:
    """Los puntos guardados, o None si todavía no se extrajeron."""
    data = _read(meeting_file(path, model, language))
    if data is None or not isinstance(data.get("points"), list):
        return None
    try:
        return [Point(str(p["c"]), str(p["t"]), int(p["s"])) for p in data["points"]]
    except (KeyError, TypeError, ValueError):
        log.warning("Puntos guardados ilegibles de %s", path)
        return None


def save_points(path: Path, transcript: Transcript, language: str, points: Sequence[Point],
                llm_model: str) -> bool:
    """Añade los puntos a la reunión guardada (y la transcripción, si faltaba)."""
    file = meeting_file(path, transcript.model, language)
    data = _read(file) or {"source": str(path.resolve()), **transcript.to_dict()}
    data["points"] = [{"c": p.category, "t": p.text, "s": p.start_us} for p in points]
    data["points_model"] = llm_model
    data["points_saved"] = datetime.now().isoformat(timespec="seconds")
    return _write(file, data)
