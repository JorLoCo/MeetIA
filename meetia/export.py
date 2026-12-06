"""Exportar los puntos de una reunión: Markdown o una página HTML con las tarjetas de colores."""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from meetia.ai.extract import CATEGORIES, Category, Point
from meetia.core.colors import COLORS, TEXT_COLOR
from meetia.core.transcript import Transcript, format_time, group_lines

MARKDOWN_FILTER = "Markdown (*.md)"
HTML_FILTER = "Página web con colores (*.html)"
EXPORT_FILTERS = f"{MARKDOWN_FILTER};;{HTML_FILTER}"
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


_HTML_STYLE = f"""
body {{ font-family: "Segoe UI", system-ui, sans-serif; background: #f6f7fb; color: {TEXT_COLOR};
       margin: 0; padding: 32px; }}
main {{ max-width: 1000px; margin: 0 auto; }}
h1 {{ font-size: 24px; margin: 0 0 4px; }}
.meta {{ color: #6c7086; margin: 0 0 24px; }}
.cards {{ columns: 2 360px; column-gap: 16px; }}
.card {{ break-inside: avoid; background: var(--bg); border-left: 5px solid var(--accent);
        border-radius: 3px 10px 10px 3px; padding: 12px 14px; margin: 0 0 16px; }}
.card h2 {{ color: var(--accent); font-size: 16px; margin: 0 0 6px; }}
.card ul {{ list-style: none; margin: 0; padding: 0; }}
.card li {{ display: flex; gap: 12px; padding: 3px 0; line-height: 1.4; }}
.time {{ color: var(--accent); font-weight: 600; min-width: 3.4em; font-variant-numeric: tabular-nums; }}
@media print {{
  body {{ background: white; padding: 0; }}
  .card {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
}}
"""


def to_html(info: MeetingInfo, points: Sequence[Point]) -> str:
    esc = html.escape
    out = ["<!DOCTYPE html>", '<html lang="es">', "<head>", '<meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>{esc(info.title)} · puntos</title>", f"<style>{_HTML_STYLE}</style>",
           "</head>", "<body>", "<main>", f"<h1>{esc(info.title)}</h1>",
           f'<p class="meta">{esc(summary(info, points))}</p>']
    if points:
        out.append('<div class="cards">')
        for category, items in grouped(points):
            accent, background = COLORS[category.key]
            out.append(f'<section class="card" style="--accent: {accent}; --bg: {background}">')
            out.append(f"<h2>{esc(category.label)} ({len(items)})</h2>")
            out.append("<ul>")
            out += [f'<li><span class="time">{format_time(p.start_us)}</span>'
                    f"<span>{esc(p.text)}</span></li>" for p in items]
            out += ["</ul>", "</section>"]
        out.append("</div>")
    else:
        out.append(f"<p>{esc(NO_POINTS)}</p>")
    out += ["</main>", "</body>", "</html>", ""]
    return "\n".join(out)


def transcript_text(info: MeetingInfo, transcript: Transcript) -> str:
    """La transcripción en texto plano: una frase por línea con su minuto."""
    out = [info.title, f"{info.day.isoformat()} · {format_time(info.duration_us)}", ""]
    out += [f"{format_time(line.start_us)}    {line.text}" for line in group_lines(transcript.words)]
    if transcript.is_empty:
        out.append("No se oyó nada que transcribir.")
    out.append("")
    return "\n".join(out)


def export_target(name: str, chosen_filter: str) -> Path:
    """Ruta elegida en el diálogo, con la extensión del formato si no la tiene."""
    target = Path(name)
    if target.suffix.lower() not in (".md", ".html", ".htm"):
        suffix = ".html" if "html" in chosen_filter.lower() else ".md"
        target = target.with_name(target.name + suffix)
    return target


def export_points(target: Path, info: MeetingInfo, points: Sequence[Point]) -> None:
    """El formato sale de la extensión: .html/.htm o, si no, Markdown."""
    is_html = target.suffix.lower() in (".html", ".htm")
    text = to_html(info, points) if is_html else to_markdown(info, points)
    target.write_text(text, encoding="utf-8")
