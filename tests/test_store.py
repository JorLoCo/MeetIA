"""Reunión guardada en su carpeta de destino: transcripción y puntos en el mismo archivo."""

import json
from pathlib import Path

import pytest

from meetia.ai.extract import Point
from meetia.core.transcript import Transcript, Word
from meetia.store import (
    MeetingPlace,
    free_place,
    is_taken,
    load_points,
    load_transcript,
    meeting_source,
    recycle_files,
    save_corrected_transcript,
    save_points,
    save_transcript,
)

TRANSCRIPT = Transcript("es", "large-v3-turbo", (Word("Hola", 0, 500_000),))
POINTS = [Point("tareas", "Enviar el presupuesto", 0, main=True),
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


@pytest.fixture
def place(folder: Path, recording: Path) -> MeetingPlace:
    return MeetingPlace.for_recording(folder, recording)


def test_meeting_is_saved_in_the_destination_folder(recording: Path, folder: Path, place: MeetingPlace) -> None:
    assert save_transcript(place, recording, TRANSCRIPT, "es")
    assert load_points(place, recording, "large-v3-turbo", "es") is None  # aún sin extraer
    assert save_points(place, recording, TRANSCRIPT, "es", POINTS, "qwen2.5-7b-instruct")
    assert load_points(place, recording, "large-v3-turbo", "es") == POINTS
    assert load_transcript(place, recording, ["large-v3-turbo"], "es") == TRANSCRIPT
    assert sorted(f.name for f in folder.iterdir()) == [
        "reunión del lunes - puntos.html", "reunión del lunes - puntos.md",
        "reunión del lunes - transcripción.txt", "reunión del lunes.meetia"]
    data = json.loads(place.meeting_file.read_text(encoding="utf-8"))
    assert data["points_model"] == "qwen2.5-7b-instruct" and data["sources"] == [str(recording.resolve())]
    # La grabación sigue donde estaba, sin copias.
    assert [f.name for f in recording.parent.iterdir()] == [recording.name]


def test_transcript_text_file(recording: Path, folder: Path, place: MeetingPlace) -> None:
    transcript = Transcript("es", "small", (Word("Hola.", 0, 400_000), Word("Necesitamos", 62_000_000, 62_500_000),
                                            Word("el", 62_550_000, 62_600_000),
                                            Word("reporte", 62_650_000, 63_000_000)))
    save_transcript(place, recording, transcript, "es")
    lines = place.transcript_file.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "reunión del lunes" and lines[1].endswith(" · 1:03")
    assert lines[3:] == ["0:00    Hola.", "1:02    Necesitamos el reporte"]


def test_points_without_transcript_also_write_the_text_file(recording: Path, folder: Path, place: MeetingPlace) -> None:
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "m")
    assert place.transcript_file.read_text(encoding="utf-8").endswith("0:00    Hola\n")


def test_points_are_saved_in_the_export_formats(recording: Path, folder: Path, place: MeetingPlace) -> None:
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "m")
    markdown, page = place.points_files
    text = markdown.read_text(encoding="utf-8")
    assert text.startswith("# reunión del lunes\n")
    assert "- [0:00] Enviar el presupuesto" in text and "- [3:00:00] ¿Envíos internacionales?" in text
    html = page.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "Enviar el presupuesto" in html
    # Extraer de nuevo los reemplaza.
    save_points(place, recording, TRANSCRIPT, "es", [], "m")
    assert "No se encontraron puntos importantes" in markdown.read_text(encoding="utf-8")


def test_edited_points_keep_the_model_that_found_them(recording: Path, place: MeetingPlace) -> None:
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "qwen")
    edited = [Point("decisiones", "Enviar el presupuesto corregido", 0, main=True)]
    save_points(place, recording, TRANSCRIPT, "es", edited, None)
    data = json.loads(place.meeting_file.read_text(encoding="utf-8"))
    assert data["points_model"] == "qwen" and "points_edited" in data
    assert load_points(place, recording, "large-v3-turbo", "es") == edited
    markdown, page = place.points_files
    assert "## Decisiones\n\n- [0:00] Enviar el presupuesto corregido" in markdown.read_text(encoding="utf-8")
    assert "Enviar el presupuesto corregido" in page.read_text(encoding="utf-8")
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "otro")  # extraer de nuevo
    data = json.loads(place.meeting_file.read_text(encoding="utf-8"))
    assert data["points_model"] == "otro" and "points_edited" not in data


def test_corrected_transcript_keeps_the_points(recording: Path, place: MeetingPlace) -> None:
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "qwen")
    fixed = Transcript("es", "large-v3-turbo", (Word("Hola,", 0, 250_000), Word("Ana", 250_000, 500_000)))
    assert save_corrected_transcript(place, recording, fixed, "es")
    assert load_transcript(place, recording, ["large-v3-turbo"], "es") == fixed
    assert load_points(place, recording, "large-v3-turbo", "es") == POINTS
    assert "0:00    Hola, Ana" in place.transcript_file.read_text(encoding="utf-8")


def test_no_points_found_is_remembered(recording: Path, folder: Path, place: MeetingPlace) -> None:
    save_transcript(place, recording, TRANSCRIPT, "es")
    save_points(place, recording, TRANSCRIPT, "es", [], "m")
    assert load_points(place, recording, "large-v3-turbo", "es") == []


def test_points_without_stored_transcript_save_both(recording: Path, folder: Path, place: MeetingPlace) -> None:
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "m")
    assert load_transcript(place, recording, ["large-v3-turbo"], "es") == TRANSCRIPT


def test_new_transcription_drops_old_points(recording: Path, folder: Path, place: MeetingPlace) -> None:
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "m")
    save_transcript(place, recording, TRANSCRIPT, "es")
    assert load_points(place, recording, "large-v3-turbo", "es") is None


def test_changed_recording_other_language_or_model_is_not_reused(recording: Path, folder: Path, place: MeetingPlace) -> None:
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "m")
    assert load_points(place, recording, "large-v3-turbo", "en") is None
    assert load_transcript(place, recording, ["small"], "es") is None
    recording.write_bytes(b"otro audio")
    assert load_transcript(place, recording, ["large-v3-turbo"], "es") is None
    assert load_points(place, recording, "large-v3-turbo", "es") is None


def test_other_folder_has_nothing(recording: Path, folder: Path, place: MeetingPlace, tmp_path: Path) -> None:
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "m")
    assert load_transcript(MeetingPlace(tmp_path / "otra", place.name), recording, ["large-v3-turbo"], "es") is None


def test_unreadable_file_is_ignored(recording: Path, folder: Path, place: MeetingPlace) -> None:
    file = place.meeting_file
    folder.mkdir()
    file.write_text("{roto", encoding="utf-8")
    assert load_transcript(place, recording, ["large-v3-turbo"], "es") is None
    assert load_points(place, recording, "large-v3-turbo", "es") is None
    save_transcript(place, recording, TRANSCRIPT, "es")
    data = json.loads(file.read_text(encoding="utf-8"))
    data["points"] = [{"c": "tareas"}]
    file.write_text(json.dumps(data), encoding="utf-8")
    assert load_points(place, recording, "large-v3-turbo", "es") is None


def test_meeting_with_another_name_keeps_its_own_files(recording: Path, folder: Path) -> None:
    other = MeetingPlace(folder, "lunes (2)")
    save_points(other, recording, TRANSCRIPT, "es", POINTS, "m")
    assert sorted(f.name for f in folder.iterdir()) == [
        "lunes (2) - puntos.html", "lunes (2) - puntos.md", "lunes (2) - transcripción.txt",
        "lunes (2).meetia"]
    assert MeetingPlace.of_meeting_file(other.meeting_file) == other
    assert load_points(other, recording, "large-v3-turbo", "es") == POINTS


def test_name_taken_by_another_recording(recording: Path, folder: Path, place: MeetingPlace,
                                         tmp_path: Path, recycled: list[Path]) -> None:
    assert not is_taken(place, recording)  # carpeta vacía
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "m")
    assert not is_taken(place, recording)  # es la misma reunión: se reabre
    other = tmp_path / "otra" / recording.name
    other.parent.mkdir()
    other.write_bytes(b"otra grabacion")
    assert is_taken(place, other)
    assert free_place(place, other) == MeetingPlace(folder, "reunión del lunes (2)")
    save_transcript(free_place(place, other), other, TRANSCRIPT, "es")
    # «(2)» ya es de la otra grabación: se le vuelve a proponer, y a la primera se le da «(3)».
    assert free_place(place, other).name == "reunión del lunes (2)"
    assert free_place(place, recording).name == "reunión del lunes (3)"
    recycle_files(place)
    assert sorted(f.name for f in recycled) == [
        "reunión del lunes - puntos.html", "reunión del lunes - puntos.md",
        "reunión del lunes - transcripción.txt", "reunión del lunes.meetia"]
    assert not is_taken(place, other)
    assert sorted(f.name for f in folder.iterdir())[0].startswith("reunión del lunes (2)")


def test_leftover_files_without_meetia_count_as_taken(recording: Path, folder: Path,
                                                      place: MeetingPlace) -> None:
    folder.mkdir()
    place.transcript_file.write_text("de otra reunión", encoding="utf-8")
    assert is_taken(place, recording)


def test_meeting_recorded_in_several_parts(recording: Path, folder: Path, tmp_path: Path) -> None:
    second = recording.with_name("reunión del lunes (parte 2).mp4")
    second.write_bytes(b"segunda parte")
    parts = [recording, second]
    place = MeetingPlace.for_recording(folder, parts)
    assert place.name == "reunión del lunes"  # el nombre de la primera parte
    save_points(place, parts, TRANSCRIPT, "es", POINTS, "m")
    assert load_points(place, parts, "large-v3-turbo", "es") == POINTS
    assert meeting_source(place.meeting_file) == ([recording.resolve(), second.resolve()], "es")
    # Solo la primera parte, u otra segunda parte, es otra grabación.
    assert load_points(place, [recording], "large-v3-turbo", "es") is None
    assert is_taken(place, recording) and not is_taken(place, parts)
    second.write_bytes(b"segunda parte cambiada")
    assert load_transcript(place, parts, ["large-v3-turbo"], "es") is None


def test_meeting_saved_by_the_previous_version_still_opens(recording: Path, place: MeetingPlace) -> None:
    """Versión 2: una sola grabación, con ``source`` y ``recording`` sueltos."""
    stat = recording.stat()
    transcript = TRANSCRIPT.to_dict()
    del transcript["parts_us"]  # la versión 2 no lo tenía
    place.folder.mkdir()
    place.meeting_file.write_text(json.dumps({
        "version": 2, "source": str(recording.resolve()),
        "recording": {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns},
        "requested_language": "es", **transcript,
        "points": [{"c": "tareas", "t": "Enviar el presupuesto", "s": 0}], "points_model": "m",
    }), encoding="utf-8")

    assert meeting_source(place.meeting_file) == ([recording.resolve()], "es")
    assert load_transcript(place, [recording], ["large-v3-turbo"], "es") == TRANSCRIPT
    assert load_points(place, recording, "large-v3-turbo", "es") == [
        Point("tareas", "Enviar el presupuesto", 0)]  # sin «Lo principal»
    assert not is_taken(place, recording)
    # Al extraer otra vez se guarda ya con el formato nuevo.
    save_points(place, recording, TRANSCRIPT, "es", POINTS, "m")
    data = json.loads(place.meeting_file.read_text(encoding="utf-8"))
    assert data["version"] == 3 and data["sources"] == [str(recording.resolve())] and "source" not in data
