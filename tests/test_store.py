"""Reunión guardada en su carpeta de destino: transcripción y puntos en el mismo archivo."""

import json
from pathlib import Path

import pytest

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


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    folder = tmp_path / "videos"
    folder.mkdir()
    path = folder / "reunión del lunes.mp4"
    path.write_bytes(b"audio")
    return path


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return tmp_path / "resultados"


def test_meeting_is_saved_in_the_destination_folder(recording: Path, folder: Path) -> None:
    assert save_transcript(folder, recording, TRANSCRIPT, "es")
    assert load_points(folder, recording, "large-v3-turbo", "es") is None  # aún sin extraer
    assert save_points(folder, recording, TRANSCRIPT, "es", POINTS, "qwen2.5-7b-instruct")
    assert load_points(folder, recording, "large-v3-turbo", "es") == POINTS
    assert load_transcript(folder, recording, ["large-v3-turbo"], "es") == TRANSCRIPT
    assert [f.name for f in folder.iterdir()] == ["reunión del lunes.meetia"]
    data = json.loads(meeting_file(folder, recording).read_text(encoding="utf-8"))
    assert data["points_model"] == "qwen2.5-7b-instruct" and data["source"] == str(recording.resolve())
    # La grabación sigue donde estaba, sin copias.
    assert [f.name for f in recording.parent.iterdir()] == [recording.name]


def test_no_points_found_is_remembered(recording: Path, folder: Path) -> None:
    save_transcript(folder, recording, TRANSCRIPT, "es")
    save_points(folder, recording, TRANSCRIPT, "es", [], "m")
    assert load_points(folder, recording, "large-v3-turbo", "es") == []


def test_points_without_stored_transcript_save_both(recording: Path, folder: Path) -> None:
    save_points(folder, recording, TRANSCRIPT, "es", POINTS, "m")
    assert load_transcript(folder, recording, ["large-v3-turbo"], "es") == TRANSCRIPT


def test_new_transcription_drops_old_points(recording: Path, folder: Path) -> None:
    save_points(folder, recording, TRANSCRIPT, "es", POINTS, "m")
    save_transcript(folder, recording, TRANSCRIPT, "es")
    assert load_points(folder, recording, "large-v3-turbo", "es") is None


def test_changed_recording_other_language_or_model_is_not_reused(recording: Path, folder: Path) -> None:
    save_points(folder, recording, TRANSCRIPT, "es", POINTS, "m")
    assert load_points(folder, recording, "large-v3-turbo", "en") is None
    assert load_transcript(folder, recording, ["small"], "es") is None
    recording.write_bytes(b"otro audio")
    assert load_transcript(folder, recording, ["large-v3-turbo"], "es") is None
    assert load_points(folder, recording, "large-v3-turbo", "es") is None


def test_other_folder_has_nothing(recording: Path, folder: Path, tmp_path: Path) -> None:
    save_points(folder, recording, TRANSCRIPT, "es", POINTS, "m")
    assert load_transcript(tmp_path / "otra", recording, ["large-v3-turbo"], "es") is None


def test_unreadable_file_is_ignored(recording: Path, folder: Path) -> None:
    file = meeting_file(folder, recording)
    folder.mkdir()
    file.write_text("{roto", encoding="utf-8")
    assert load_transcript(folder, recording, ["large-v3-turbo"], "es") is None
    assert load_points(folder, recording, "large-v3-turbo", "es") is None
    save_transcript(folder, recording, TRANSCRIPT, "es")
    data = json.loads(file.read_text(encoding="utf-8"))
    data["points"] = [{"c": "tareas"}]
    file.write_text(json.dumps(data), encoding="utf-8")
    assert load_points(folder, recording, "large-v3-turbo", "es") is None
