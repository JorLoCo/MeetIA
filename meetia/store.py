"""Reunión guardada en su carpeta de destino: la transcripción y, si se extrajeron, sus puntos.

Cada reunión es ``<nombre de la grabación>.meetia`` (JSON) en la carpeta que se eligió al
abrirla. Guarda el tamaño y la fecha de la grabación, el modelo de Whisper y el idioma
pedido: si la grabación cambia o se pide otro idioma, se transcribe otra vez. Con ese
archivo, la reunión se vuelve a abrir sin transcribirla ni extraer sus puntos otra vez.
La grabación no se mueve, no se copia y no se borra.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from meetia.ai.extract import Point
from meetia.core.transcript import Transcript
from meetia.export import meeting_info, to_html, to_markdown, transcript_text

log = logging.getLogger(__name__)

STORE_VERSION = 2
MEETING_SUFFIX = ".meetia"


def base_name(path: Path) -> str:
    """Nombre de la grabación apto para archivos (lo comparten todos sus resultados)."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", path.stem).strip(" .")[:80] or "grabacion"


def meeting_file(folder: Path, path: Path) -> Path:
    return folder / f"{base_name(path)}{MEETING_SUFFIX}"


def _recording_key(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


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


def _matching(folder: Path, path: Path, models: Sequence[str], language: str) -> dict | None:
    """Los datos guardados, si son de esta misma grabación, idioma y uno de ``models``."""
    data = _read(meeting_file(folder, path))
    if data is None or data.get("version") != STORE_VERSION:
        return None
    if data.get("recording") != _recording_key(path) or data.get("requested_language") != language:
        return None
    return data if data.get("model") in models else None


def meeting_source(file: Path) -> tuple[Path, str] | None:
    """De un archivo ``.meetia``: la grabación y el idioma con que se transcribió."""
    data = _read(file)
    if data is None or data.get("version") != STORE_VERSION or not data.get("source"):
        return None
    return Path(str(data["source"])), str(data.get("requested_language", "es"))


def load_transcript(folder: Path, path: Path, models: Sequence[str], language: str) -> Transcript | None:
    """La transcripción guardada en ``folder``, si se hizo con uno de ``models``."""
    data = _matching(folder, path, models, language)
    if data is None:
        return None
    try:
        return Transcript.from_dict(data)
    except (KeyError, TypeError, ValueError):
        log.warning("Transcripción guardada ilegible: %s", meeting_file(folder, path))
        return None


def transcript_file(folder: Path, path: Path) -> Path:
    return folder / f"{base_name(path)} - transcripción.txt"


def _write_text(file: Path, text: str) -> bool:
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    except OSError:
        log.warning("No se pudo guardar %s", file, exc_info=True)
        return False
    return True


def save_transcript(folder: Path, path: Path, transcript: Transcript, language: str) -> bool:
    """Guarda la reunión y la transcripción en texto; los puntos que ya hubiera se pierden."""
    saved = _write(meeting_file(folder, path), _new_meeting(path, transcript, language))
    text = transcript_text(meeting_info(path, transcript), transcript)
    return _write_text(transcript_file(folder, path), text) and saved


def _new_meeting(path: Path, transcript: Transcript, language: str) -> dict:
    return {"version": STORE_VERSION, "source": str(path.resolve()),
            "recording": _recording_key(path), "requested_language": language,
            **transcript.to_dict()}


def load_points(folder: Path, path: Path, model: str, language: str) -> list[Point] | None:
    """Los puntos guardados, o None si todavía no se extrajeron."""
    data = _matching(folder, path, [model], language)
    if data is None or not isinstance(data.get("points"), list):
        return None
    try:
        return [Point(str(p["c"]), str(p["t"]), int(p["s"])) for p in data["points"]]
    except (KeyError, TypeError, ValueError):
        log.warning("Puntos guardados ilegibles de %s", path)
        return None


def save_points(folder: Path, path: Path, transcript: Transcript, language: str,
                points: Sequence[Point], llm_model: str) -> bool:
    """Añade los puntos a la reunión guardada (y la transcripción, si faltaba)."""
    data = _matching(folder, path, [transcript.model], language)
    if data is None:
        save_transcript(folder, path, transcript, language)
        data = _new_meeting(path, transcript, language)
    data["points"] = [{"c": p.category, "t": p.text, "s": p.start_us} for p in points]
    data["points_model"] = llm_model
    data["points_saved"] = datetime.now().isoformat(timespec="seconds")
    saved = _write(meeting_file(folder, path), data)
    info = meeting_info(path, transcript)
    markdown, page = points_files(folder, path)
    saved = _write_text(markdown, to_markdown(info, points)) and saved
    return _write_text(page, to_html(info, points)) and saved


def points_files(folder: Path, path: Path) -> tuple[Path, Path]:
    """Los puntos en los dos formatos de «Exportar…»: Markdown y la página con colores."""
    stem = f"{base_name(path)} - puntos"
    return folder / f"{stem}.md", folder / f"{stem}.html"
