"""Reuniones guardadas: transcripción y puntos en el mismo archivo."""

import json
from pathlib import Path

from meetia.ai.extract import Point
from meetia.core.transcript import Transcript, Word
from meetia.store import (
    load_points,
    load_transcript,
    meeting_file,
    save_points,
    save_transcript,
)

TRANSCRIPT = Transcript("es", "large-v3-turbo", (Word("Hola", 0, 500_000),))
POINTS = [Point("tareas", "Enviar el presupuesto", 0),
          Point("dudas", "¿Envíos internacionales?", 3 * 3600 * 1_000_000)]


def recording(tmp_path: Path) -> Path:
    path = tmp_path / "reunión.mp4"
    path.write_bytes(b"audio")
    return path


def test_points_are_saved_with_the_transcript(tmp_path: Path, data_dir: Path) -> None:
    path = recording(tmp_path)
    save_transcript(path, TRANSCRIPT, "es")
    assert load_points(path, "large-v3-turbo", "es") is None  # aún sin extraer
    assert save_points(path, TRANSCRIPT, "es", POINTS, "qwen2.5-7b-instruct")
    assert load_points(path, "large-v3-turbo", "es") == POINTS
    assert load_transcript(path, ["large-v3-turbo"], "es") == TRANSCRIPT
    (file,) = (data_dir / "reuniones").glob("*.json")
    data = json.loads(file.read_text(encoding="utf-8"))
    assert data["points_model"] == "qwen2.5-7b-instruct" and data["source"] == str(path.resolve())


def test_no_points_found_is_remembered(tmp_path: Path, data_dir: Path) -> None:
    path = recording(tmp_path)
    save_transcript(path, TRANSCRIPT, "es")
    save_points(path, TRANSCRIPT, "es", [], "m")
    assert load_points(path, "large-v3-turbo", "es") == []


def test_points_without_stored_transcript_save_both(tmp_path: Path, data_dir: Path) -> None:
    path = recording(tmp_path)
    save_points(path, TRANSCRIPT, "es", POINTS, "m")
    assert load_transcript(path, ["large-v3-turbo"], "es") == TRANSCRIPT


def test_new_transcription_drops_old_points(tmp_path: Path, data_dir: Path) -> None:
    path = recording(tmp_path)
    save_points(path, TRANSCRIPT, "es", POINTS, "m")
    save_transcript(path, TRANSCRIPT, "es")
    assert load_points(path, "large-v3-turbo", "es") is None


def test_changed_recording_or_other_language_is_another_meeting(tmp_path: Path, data_dir: Path) -> None:
    path = recording(tmp_path)
    save_points(path, TRANSCRIPT, "es", POINTS, "m")
    assert load_points(path, "large-v3-turbo", "en") is None
    before = meeting_file(path, "large-v3-turbo", "es")
    path.write_bytes(b"otro audio")
    assert meeting_file(path, "large-v3-turbo", "es") != before
    assert load_points(path, "large-v3-turbo", "es") is None


def test_unreadable_file_is_ignored(tmp_path: Path, data_dir: Path) -> None:
    path = recording(tmp_path)
    file = meeting_file(path, "large-v3-turbo", "es")
    file.parent.mkdir(parents=True)
    file.write_text("{roto", encoding="utf-8")
    assert load_transcript(path, ["large-v3-turbo"], "es") is None
    assert load_points(path, "large-v3-turbo", "es") is None
    file.write_text(json.dumps({"points": [{"c": "tareas"}]}), encoding="utf-8")
    assert load_points(path, "large-v3-turbo", "es") is None
