"""Orden de las partes de una grabación y cuáles siguen a otra."""

import os
from datetime import datetime
from pathlib import Path

from meetia.media.parts import (
    end_time,
    following_parts,
    meeting_parts,
    name_time,
    previous_parts,
    sort_parts,
    start_time,
)

EXTENSIONS = (".mp4", ".mkv")


def obs(folder: Path, name: str, end: datetime) -> Path:
    """Una grabación de OBS que terminó (se escribió por última vez) a la hora ``end``."""
    path = folder / name
    path.write_bytes(b"video")
    os.utime(path, (end.timestamp(), end.timestamp()))
    return path


def test_time_in_the_obs_name() -> None:
    assert name_time(Path("Llamada - 2026-02-03 09-15-30.mp4")) == datetime(2026, 2, 3, 9, 15, 30)
    assert name_time(Path("2026-01-05_09.30.00 reunión.mkv")) == datetime(2026, 1, 5, 9, 30)
    assert name_time(Path("reunión del lunes.mp4")) is None
    assert name_time(Path("grabación 2026-13-40 99-99-99.mp4")) is None  # no es una fecha


def test_without_time_in_the_name_uses_the_file_date(tmp_path: Path) -> None:
    path = tmp_path / "sin hora.mp4"
    path.write_bytes(b"video")
    assert abs((start_time(path) - datetime.now()).total_seconds()) < 60
    os.utime(path, (1_700_000_000, 1_700_000_000))
    assert end_time(path) == datetime.fromtimestamp(1_700_000_000)


def test_parts_are_sorted_by_start_time(tmp_path: Path) -> None:
    second = obs(tmp_path, "Llamada 2026-03-09 10-21-00.mp4", datetime(2026, 3, 9, 10, 28, 0))
    first = obs(tmp_path, "Llamada 2026-03-09 10-00-00.mp4", datetime(2026, 3, 9, 10, 20, 47))
    no_time = obs(tmp_path, "aaa sin hora.mp4", datetime(2026, 3, 9, 11, 40))  # creada ahora
    assert sort_parts([no_time, second, first]) == [first, second, no_time]


def test_following_parts_chain(tmp_path: Path) -> None:
    # Tres partes con unos segundos entre una y otra.
    first = obs(tmp_path, "Llamada 2026-03-09 10-00-00.mp4", datetime(2026, 3, 9, 10, 20, 47))
    second = obs(tmp_path, "Llamada 2026-03-09 10-21-00.mp4", datetime(2026, 3, 9, 10, 28, 0))
    third = obs(tmp_path, "Llamada 2026-03-09 10-28-09.mp4", datetime(2026, 3, 9, 10, 50, 0))
    # Otra reunión ese día, 30 minutos después: no es continuación.
    obs(tmp_path, "Llamada 2026-03-09 11-20-00.mp4", datetime(2026, 3, 9, 11, 40))
    # Lo que no es audio ni video no cuenta.
    (tmp_path / "notas 2026-03-09 10-21-30.txt").write_text("x", encoding="utf-8")
    assert following_parts(first, EXTENSIONS) == [second, third]
    assert following_parts(second, EXTENSIONS) == [third]
    assert following_parts(third, EXTENSIONS) == []


def test_gap_limit_is_fifteen_minutes(tmp_path: Path) -> None:
    first = obs(tmp_path, "Llamada 2026-03-09 10-00-00.mp4", datetime(2026, 3, 9, 10, 30))
    later = obs(tmp_path, "Llamada 2026-03-09 10-44-59.mp4", datetime(2026, 3, 9, 11, 0))
    assert following_parts(first, EXTENSIONS) == [later]
    os.rename(later, tmp_path / "Llamada 2026-03-09 10-45-01.mp4")
    assert following_parts(first, EXTENSIONS) == []


def test_the_whole_meeting_from_any_part(tmp_path: Path) -> None:
    first = obs(tmp_path, "Llamada 2026-03-09 10-00-00.mp4", datetime(2026, 3, 9, 10, 20, 47))
    second = obs(tmp_path, "Llamada 2026-03-09 10-21-00.mp4", datetime(2026, 3, 9, 10, 28, 0))
    third = obs(tmp_path, "Llamada 2026-03-09 10-28-09.mp4", datetime(2026, 3, 9, 10, 50, 0))
    # Otra reunión 30 minutos antes de la primera parte: no es de esta.
    obs(tmp_path, "Llamada 2026-03-09 09-00-00.mp4", datetime(2026, 3, 9, 9, 30))
    assert following_parts(second, EXTENSIONS) == [third]
    assert previous_parts(second, EXTENSIONS) == [first]
    assert previous_parts(third, EXTENSIONS) == [first, second]
    assert previous_parts(first, EXTENSIONS) == []
    for part in (first, second, third):
        assert meeting_parts(part, EXTENSIONS) == [first, second, third]


def test_a_lone_recording_is_its_whole_meeting(tmp_path: Path) -> None:
    alone = obs(tmp_path, "Llamada 2026-03-09 10-00-00.mp4", datetime(2026, 3, 9, 10, 20))
    assert meeting_parts(alone, EXTENSIONS) == [alone]
