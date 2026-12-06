"""Reunión guardada en su carpeta de destino: la transcripción y, si se extrajeron, sus puntos.

Todos los archivos de una reunión comparten un nombre (al principio, el de la grabación) en
la carpeta que se eligió al abrirla: ``<nombre>.meetia`` (JSON), ``<nombre> - transcripción.txt``
y ``<nombre> - puntos.md``/``.html``. El ``.meetia`` guarda el tamaño y la fecha de la
grabación (de cada parte, si se grabó en varias), el modelo de Whisper y el idioma pedido: si
la grabación cambia o se pide otro idioma, se transcribe otra vez. Con ese archivo, la reunión se vuelve a abrir sin
transcribirla ni extraer sus puntos otra vez. La grabación no se mueve, no se copia y no se borra.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from meetia.ai.extract import Point
from meetia.core.transcript import Transcript
from meetia.export import meeting_info, to_html, to_markdown, transcript_text
from meetia.recycle import send_to_recycle_bin

log = logging.getLogger(__name__)

Recording = Path | Sequence[Path]

STORE_VERSION = 3  # 3: varias partes por reunión
MEETING_SUFFIX = ".meetia"


def clean_name(text: str) -> str:
    """``text`` apto como nombre de archivo de Windows."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", text).strip(" .")[:80] or "grabacion"


@dataclass(frozen=True, slots=True)
class MeetingPlace:
    """Dónde quedan los archivos de una reunión: su carpeta y el nombre que comparten."""

    folder: Path
    name: str

    @classmethod
    def for_recording(cls, folder: Path, parts: Recording) -> MeetingPlace:
        """Con el nombre de la (primera) parte de la grabación."""
        return cls(folder, clean_name(as_parts(parts)[0].stem))

    @classmethod
    def of_meeting_file(cls, file: Path) -> MeetingPlace:
        return cls(file.parent, file.stem)

    @property
    def meeting_file(self) -> Path:
        return self.folder / f"{self.name}{MEETING_SUFFIX}"

    @property
    def transcript_file(self) -> Path:
        return self.folder / f"{self.name} - transcripción.txt"

    @property
    def points_files(self) -> tuple[Path, Path]:
        """Los puntos en los dos formatos de «Exportar…»: Markdown y la página con colores."""
        return self.folder / f"{self.name} - puntos.md", self.folder / f"{self.name} - puntos.html"

    @property
    def files(self) -> tuple[Path, ...]:
        return (self.meeting_file, self.transcript_file, *self.points_files)


def as_parts(parts: Recording) -> list[Path]:
    """Una grabación es un archivo o la lista de sus partes, en orden."""
    return [parts] if isinstance(parts, Path) else list(parts)


def _recording_key(parts: Recording) -> list[dict]:
    key = []
    for part in as_parts(parts):
        stat = part.stat()
        key.append({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return key


def _read(file: Path) -> dict | None:
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        log.warning("Reunión guardada ilegible: %s", file)
        return None
    return _upgraded(data) if isinstance(data, dict) else None


def _upgraded(data: dict) -> dict:
    """Una reunión de la versión 2 (de una sola parte) leída como de la versión actual."""
    if data.get("version") == 2 and isinstance(data.get("source"), str):
        data = {**data, "version": STORE_VERSION, "sources": [data["source"]],
                "recording": [data.get("recording")]}
        data.pop("source")
    return data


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


def _write_text(file: Path, text: str) -> bool:
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    except OSError:
        log.warning("No se pudo guardar %s", file, exc_info=True)
        return False
    return True


def _matching(place: MeetingPlace, parts: Recording, models: Sequence[str], language: str) -> dict | None:
    """Los datos guardados, si son de esta misma grabación, idioma y uno de ``models``."""
    data = _read(place.meeting_file)
    if data is None or data.get("version") != STORE_VERSION:
        return None
    if data.get("recording") != _recording_key(parts) or data.get("requested_language") != language:
        return None
    return data if data.get("model") in models else None


def _new_meeting(parts: Recording, transcript: Transcript, language: str) -> dict:
    return {"version": STORE_VERSION, "sources": [str(p.resolve()) for p in as_parts(parts)],
            "recording": _recording_key(parts), "requested_language": language,
            **transcript.to_dict()}


def is_taken(place: MeetingPlace, parts: Recording) -> bool:
    """Si en la carpeta ya hay archivos con ese nombre que no son de esta grabación."""
    if not any(f.exists() for f in place.files):
        return False
    data = _read(place.meeting_file)
    return data is None or data.get("recording") != _recording_key(parts)


def free_place(place: MeetingPlace, parts: Recording) -> MeetingPlace:
    """El primer «<nombre> (2)», «(3)»… libre (o ya de esta grabación) en la misma carpeta."""
    n = 2
    while is_taken(candidate := MeetingPlace(place.folder, f"{place.name} ({n})"), parts):
        n += 1
    return candidate


def recycle_files(place: MeetingPlace) -> None:
    """Manda a la Papelera los archivos de la reunión con ese nombre (para reemplazarla).

    Lanza ``RecycleError`` si no se pudo; entonces no se reemplaza nada."""
    send_to_recycle_bin(f for f in place.files if f.exists())


def meeting_source(file: Path) -> tuple[list[Path], str] | None:
    """De un archivo ``.meetia``: las partes de la grabación y el idioma con que se transcribió."""
    data = _read(file)
    if data is None or data.get("version") != STORE_VERSION or not data.get("sources"):
        return None
    return [Path(str(p)) for p in data["sources"]], str(data.get("requested_language", "es"))


def load_transcript(place: MeetingPlace, parts: Recording, models: Sequence[str],
                    language: str) -> Transcript | None:
    """La transcripción guardada, si se hizo con uno de ``models``."""
    data = _matching(place, parts, models, language)
    if data is None:
        return None
    try:
        return Transcript.from_dict(data)
    except (KeyError, TypeError, ValueError):
        log.warning("Transcripción guardada ilegible: %s", place.meeting_file)
        return None


def save_transcript(place: MeetingPlace, parts: Recording, transcript: Transcript, language: str) -> bool:
    """Guarda la reunión y la transcripción en texto; los puntos que ya hubiera se pierden."""
    saved = _write(place.meeting_file, _new_meeting(parts, transcript, language))
    text = transcript_text(meeting_info(as_parts(parts)[0], transcript), transcript)
    return _write_text(place.transcript_file, text) and saved


def save_corrected_transcript(place: MeetingPlace, parts: Recording, transcript: Transcript,
                              language: str) -> bool:
    """Guarda la transcripción corregida a mano sin perder los puntos ya extraídos."""
    data = _matching(place, parts, [transcript.model], language)
    if data is None:
        return save_transcript(place, parts, transcript, language)
    data.update(transcript.to_dict())
    data["transcript_edited"] = datetime.now().isoformat(timespec="seconds")
    saved = _write(place.meeting_file, data)
    text = transcript_text(meeting_info(as_parts(parts)[0], transcript), transcript)
    return _write_text(place.transcript_file, text) and saved


def load_points(place: MeetingPlace, parts: Recording, model: str, language: str) -> list[Point] | None:
    """Los puntos guardados, o None si todavía no se extrajeron."""
    data = _matching(place, parts, [model], language)
    if data is None or not isinstance(data.get("points"), list):
        return None
    try:
        return [Point(str(p["c"]), str(p["t"]), int(p["s"]), p.get("p") is True)
                for p in data["points"]]
    except (KeyError, TypeError, ValueError):
        log.warning("Puntos guardados ilegibles en %s", place.meeting_file)
        return None


def save_points(place: MeetingPlace, parts: Recording, transcript: Transcript, language: str,
                points: Sequence[Point], llm_model: str | None) -> bool:
    """Añade los puntos a la reunión guardada (y la transcripción, si faltaba).

    Sin ``llm_model``, los puntos son los de antes corregidos a mano: se conserva el modelo
    con que se extrajeron y se anota cuándo se corrigieron."""
    data = _matching(place, parts, [transcript.model], language)
    if data is None:
        save_transcript(place, parts, transcript, language)
        data = _new_meeting(parts, transcript, language)
    data["points"] = [{"c": p.category, "t": p.text, "s": p.start_us} | ({"p": True} if p.main else {})
                      for p in points]
    now = datetime.now().isoformat(timespec="seconds")
    if llm_model is None:
        data["points_edited"] = now
    else:
        data["points_model"] = llm_model
        data["points_saved"] = now
        data.pop("points_edited", None)
    saved = _write(place.meeting_file, data)
    info = meeting_info(as_parts(parts)[0], transcript)
    markdown, page = place.points_files
    saved = _write_text(markdown, to_markdown(info, points)) and saved
    return _write_text(page, to_html(info, points)) and saved
