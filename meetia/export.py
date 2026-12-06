"""Exportar los puntos de una reunión (Markdown)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from meetia.ai.extract import CATEGORIES, Category, Point
from meetia.core.transcript import Transcript, format_time

EXPORT_FILTERS = "Markdown (*.md)"
NO_POINTS = "No se encontraron puntos importantes en la reunión."


@dataclass(frozen=True, slots=True)
class MeetingInfo:
    title: str  # nombre de la grabación
    day: date  # de la grabación (fecha del archivo)
    duration_us: int


def meeting_info(path: Path, transcript: Transcript) -> MeetingInfo:
    return MeetingInfo(path.stem, date.fromtimestamp(path.stat().st_mtime), transcript.duration_us)


def grouped(points: Sequence[Point]) -> list[tuple[Category, list[Point]]]:
    """Apartados con puntos, en el orden de CATEGORIES, y sus puntos por minuto."""
    groups = []
    for category in CATEGORIES:
        items = sorted((p for p in points if p.category == category.key), key=lambda p: p.start_us)
        if items:
            groups.append((category, items))
    return groups


def summary(info: MeetingInfo, points: Sequence[Point]) -> str:
    count = f"{len(points)} punto" + ("" if len(points) == 1 else "s")
    return f"{info.day.isoformat()} · {format_time(info.duration_us)} · {count}"


def to_markdown(info: MeetingInfo, points: Sequence[Point]) -> str:
    out = [f"# {info.title}", "", summary(info, points), ""]
    for category, items in grouped(points):
        out += [f"## {category.label}", ""]
        out += [f"- [{format_time(p.start_us)}] {p.text}" for p in items]
        out.append("")
    if not points:
        out += [NO_POINTS, ""]
    return "\n".join(out)


def export_target(name: str, chosen_filter: str) -> Path:
    """Ruta elegida en el diálogo, con la extensión del formato si no la tiene."""
    target = Path(name)
    if target.suffix.lower() not in (".md", ".html", ".htm"):
        suffix = ".html" if "html" in chosen_filter.lower() else ".md"
        target = target.with_name(target.name + suffix)
    return target


def export_points(target: Path, info: MeetingInfo, points: Sequence[Point]) -> None:
    target.write_text(to_markdown(info, points), encoding="utf-8")
