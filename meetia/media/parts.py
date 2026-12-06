"""Grabaciones partidas: cuándo empezó y terminó cada parte, en qué orden van y cuáles siguen a otra.

OBS pone la fecha y hora de inicio en el nombre («… 2026-02-03 09-15-30.mp4»); si un nombre no
la tiene, se usa la fecha de creación del archivo. El final es la fecha de modificación: la
última vez que se escribió la grabación.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from pathlib import Path

# Año-mes-día y hora-minuto-segundo, con espacio, «_» o «T» entre ambos.
_NAME_TIME = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ _T](\d{2})[-.](\d{2})[-.](\d{2})")
# Hasta cuánto después de terminar una parte puede empezar la siguiente para sugerir unirlas.
JOIN_GAP = timedelta(minutes=15)
# La hora del nombre y las del archivo pueden diferir unos segundos.
CLOCK_SLACK = timedelta(minutes=1)


def name_time(path: Path) -> datetime | None:
    """La fecha y hora escrita en el nombre (la última, si hay varias)."""
    for match in reversed(list(_NAME_TIME.finditer(path.stem))):
        try:
            return datetime(*(int(n) for n in match.groups()))
        except ValueError:
            continue
    return None


def start_time(path: Path) -> datetime:
    found = name_time(path)
    if found is not None:
        return found
    stat = path.stat()
    created = getattr(stat, "st_birthtime", None)
    if created is None:
        created = stat.st_ctime if os.name == "nt" else stat.st_mtime
    return datetime.fromtimestamp(created)


def end_time(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime)


def sort_parts(paths: Iterable[Path]) -> list[Path]:
    """Las partes por hora de inicio (y por nombre, si empiezan a la vez)."""
    return sorted(paths, key=lambda p: (start_time(p), p.name.lower()))


def _continues(earlier_end: datetime, later_start: datetime) -> bool:
    """Si una grabación que empezó a ``later_start`` sigue a otra que terminó a ``earlier_end``."""
    return -CLOCK_SLACK <= later_start - earlier_end <= JOIN_GAP


def _neighbours(path: Path, extensions: Sequence[str]) -> list[Path]:
    return [p for p in path.parent.iterdir()
            if p.is_file() and p.suffix.lower() in extensions and p != path]


def following_parts(path: Path, extensions: Sequence[str]) -> list[Path]:
    """Las grabaciones de la misma carpeta que continúan a ``path``, una tras otra: cada una
    empezó menos de JOIN_GAP después de que terminara la anterior."""
    candidates = _neighbours(path, extensions)
    starts = {p: start_time(p) for p in candidates}
    chain: list[Path] = []
    current, current_start = path, start_time(path)
    while True:
        end = end_time(current)
        options = [p for p in candidates if p not in chain and starts[p] > current_start
                   and _continues(end, starts[p])]
        if not options:
            return chain
        current = min(options, key=lambda p: (starts[p], p.name.lower()))
        current_start = starts[current]
        chain.append(current)


def previous_parts(path: Path, extensions: Sequence[str]) -> list[Path]:
    """Las grabaciones de la misma carpeta a las que ``path`` continúa, en orden."""
    candidates = _neighbours(path, extensions)
    starts = {p: start_time(p) for p in candidates}
    ends = {p: end_time(p) for p in candidates}
    chain: list[Path] = []
    current_start = start_time(path)
    while True:
        options = [p for p in candidates if p not in chain and starts[p] < current_start
                   and _continues(ends[p], current_start)]
        if not options:
            return chain[::-1]
        current = max(options, key=lambda p: (starts[p], p.name.lower()))
        current_start = starts[current]
        chain.append(current)


def meeting_parts(path: Path, extensions: Sequence[str]) -> list[Path]:
    """La reunión completa a la que pertenece ``path``: las partes de antes, ella y las de después."""
    return [*previous_parts(path, extensions), path, *following_parts(path, extensions)]
