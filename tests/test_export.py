"""Exportar los puntos de una reunión."""

import dataclasses
from datetime import date
from pathlib import Path

from meetia.ai.extract import Point
from meetia.export import MeetingInfo, export_points, export_target, to_html, to_markdown

S = 1_000_000
INFO = MeetingInfo("Reunión tienda online", date(2026, 3, 17), 754 * S)
POINTS = [Point("decisiones", "Usar Stripe como proveedor de pagos.", 121 * S),
          Point("requerimientos", "La web debe verse bien en móviles.", 31 * S),
          Point("requerimientos", "Pagar con tarjeta y transferencia.", 14 * S)]


def test_markdown_groups_by_category_in_order() -> None:
    assert to_markdown(INFO, POINTS) == (
        "# Reunión tienda online\n"
        "\n"
        "2026-03-17 · 12:34 · 3 puntos\n"
        "\n"
        "## Requerimientos\n"
        "\n"
        "- [0:14] Pagar con tarjeta y transferencia.\n"
        "- [0:31] La web debe verse bien en móviles.\n"
        "\n"
        "## Decisiones\n"
        "\n"
        "- [2:01] Usar Stripe como proveedor de pagos.\n"
    )


def test_markdown_without_points() -> None:
    text = to_markdown(INFO, [])
    assert "0 puntos" in text and "No se encontraron puntos importantes" in text
    assert "1 punto\n" in to_markdown(INFO, POINTS[:1])


def test_target_gets_the_extension_of_the_chosen_format() -> None:
    assert export_target("C:/x/reunión", "Markdown (*.md)") == Path("C:/x/reunión.md")
    assert export_target("C:/x/reunión.v2", "Markdown (*.md)") == Path("C:/x/reunión.v2.md")
    assert export_target("C:/x/reunión", "Página web (*.html)") == Path("C:/x/reunión.html")
    assert export_target("C:/x/notas.MD", "Página web (*.html)") == Path("C:/x/notas.MD")


def test_export_writes_utf8(tmp_path: Path) -> None:
    target = tmp_path / "puntos.md"
    export_points(target, INFO, POINTS)
    assert target.read_text(encoding="utf-8").startswith("# Reunión tienda online")


def test_html_has_colored_cards_and_escapes_text() -> None:
    points = [*POINTS, Point("dudas", "¿<script> o & ?", 200 * S)]
    page = to_html(INFO, points)
    assert page.startswith("<!DOCTYPE html>") and '<html lang="es">' in page
    assert "<h1>Reunión tienda online</h1>" in page and "2026-03-17 · 12:34 · 4 puntos" in page
    assert page.index("Requerimientos (2)") < page.index("Decisiones (1)") < page.index("Dudas sin resolver (1)")
    assert '--accent: #2b8a3e; --bg: #ebf8ee' in page  # decisiones, como en la app
    assert '<span class="time">0:14</span><span>Pagar con tarjeta y transferencia.</span>' in page
    assert "¿&lt;script&gt; o &amp; ?" in page and "<script>" not in page


def test_main_points_go_first_and_stay_in_their_category() -> None:
    points = [POINTS[0], dataclasses.replace(POINTS[1], main=True), POINTS[2]]
    text = to_markdown(INFO, points)
    assert text.index("## Lo principal\n\n- [0:31] La web debe verse bien en móviles.\n") \
        < text.index("## Requerimientos\n\n- [0:14] Pagar con tarjeta y transferencia.\n"
                     "- [0:31] La web debe verse bien en móviles.\n")
    assert "3 puntos" in text
    page = to_html(INFO, points)
    assert page.index('<section class="card main"') < page.index("Requerimientos (2)")
    assert page.count('class="card main"') == 1 and "Lo principal (1)" in page


def test_html_without_points() -> None:
    page = to_html(INFO, [])
    assert "No se encontraron puntos importantes" in page and 'class="cards"' not in page


def test_export_format_follows_the_extension(tmp_path: Path) -> None:
    export_points(tmp_path / "p.html", INFO, POINTS)
    export_points(tmp_path / "p.md", INFO, POINTS)
    assert (tmp_path / "p.html").read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert (tmp_path / "p.md").read_text(encoding="utf-8").startswith("# ")
