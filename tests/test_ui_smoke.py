"""La ventana real (offscreen) con Whisper simulado."""

import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QPushButton

from meetia.ai.extract import Point
from meetia.ai.lmstudio import LLMCancelled, LLMError
from meetia.core.transcript import Word
from meetia.media import transcribe
from meetia.media.tools import FFmpegTools, ToolCancelled
from meetia.recycle import RecycleError
from meetia.store import MeetingPlace, load_points, load_transcript, save_transcript
from meetia.ui.cards import AI_NOTICE, DELETE, EDIT_TEXT, MOVE_TO, PointsView
from meetia.ui.editors import DELETE as EDITOR_DELETE
from meetia.ui.editors import NEXT, LineEditor, PointEditor
from meetia.ui.main_window import CANCEL, OPEN_HINT, OTHER_NAME, REPLACE, MainWindow
from meetia.ui.player import PlayerBar
from meetia.ui.transcript_view import DOUBTS_ROLE


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def folder_asks() -> list[str]:
    """Carpeta inicial de cada vez que la ventana preguntó dónde guardar."""
    return []


@pytest.fixture(autouse=True)
def destination(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, folder_asks: list[str]) -> Path:
    """Carpeta que se «elige» cada vez que la ventana pregunta dónde guardar."""
    folder = tmp_path / "resultados"
    folder.mkdir()
    monkeypatch.setattr("meetia.ui.main_window.QFileDialog.getExistingDirectory",
                        lambda parent, title, start: folder_asks.append(start) or str(folder))
    return folder


def wait_until(app, condition, timeout=10.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("tiempo agotado")


def test_open_transcribes_and_lists_lines(app, tools: FFmpegTools, beeps: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(ffmpeg, path, config, cancel, on_progress, on_status, place):
        on_status("Transcribiendo…")
        on_progress(0.5)
        return transcribe.Transcript("es", "large-v3-turbo", (
            Word("Hola.", 0, 400_000), Word("Necesitamos", 2_000_000, 2_500_000),
            Word("el", 2_550_000, 2_600_000), Word("reporte", 2_650_000, 3_000_000)))

    monkeypatch.setattr("meetia.ui.main_window.transcribe_file", fake)
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    texts = [window.lines.item(i).text() for i in range(window.lines.count())]
    assert texts == ["0:00    Hola.", "0:02    Necesitamos el reporte"]
    assert "2 frases" in window.status.text() and not window.cancel_button.isEnabled()
    window.close()


def test_opening_asks_for_the_destination_and_remembers_it(
        app, tools: FFmpegTools, beeps: Path, destination: Path, folder_asks: list[str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (Word("Hola.", 0, 1),)))
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert window.destination == destination
    assert folder_asks == [str(beeps.parent)]  # la primera vez empieza junto a la grabación
    window.close()

    window = MainWindow(tools)
    window.open_path(beeps)
    assert folder_asks[-1] == str(destination)  # luego, en la última que se usó
    window.close()


def test_cancelling_the_destination_does_not_open(app, tools: FFmpegTools, beeps: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.QFileDialog.getExistingDirectory", lambda *a: "")
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: pytest.fail("no debía transcribir"))
    window = MainWindow(tools)
    window.open_path(beeps)
    assert window.destination is None and window.windowTitle() == "MeetIA"
    window.close()


def test_click_on_a_line_plays_from_there(app, tools: FFmpegTools, beeps: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (
                            Word("Hola.", 0, 400_000), Word("Adiós", 2_000_000, 2_500_000))))
    window = MainWindow(tools)
    window.player.audio.setMuted(True)
    assert not window.player.play_button.isEnabled()
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert window.player.play_button.isEnabled()
    window.lines.itemClicked.emit(window.lines.item(1))
    # Empieza un segundo antes de la frase (2 s) para oír su principio.
    wait_until(app, lambda: window.player.playing and window.player.player.position() >= 1000)
    assert window.player.play_button.text() == "Pausa"
    window.player.toggle()
    wait_until(app, lambda: not window.player.playing)
    window.close()


def test_player_goes_through_the_parts(app, tools: FFmpegTools, beeps: Path, tmp_path: Path) -> None:
    second = tmp_path / "parte 2.wav"
    shutil.copy(beeps, second)
    bar = PlayerBar()
    bar.audio.setMuted(True)
    bar.set_parts([beeps, second])
    bar.set_part_durations((3_000_000, 3_000_000))
    # 4,5 s del tiempo corrido (3,5 s con el segundo de antes) caen en la segunda parte.
    bar.play_from(4_500_000)
    wait_until(app, lambda: bar.index == 1 and bar.playing and bar.player.position() >= 400)
    assert 3_400_000 <= bar.position_us < 6_000_000
    assert bar.position_label.text().endswith(" / 0:06") and bar.slider.maximum() == 6000
    # Desde la primera parte, al acabarse sigue sola con la segunda.
    bar.play_from(2_800_000)
    wait_until(app, lambda: bar.index == 0 and bar.playing)
    wait_until(app, lambda: bar.index == 1 and bar.playing and bar.player.position() >= 200)
    bar.pause()


def test_extract_points_lists_them_by_category(app, tools: FFmpegTools, beeps: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (
                            Word("Hay", 0, 300_000), Word("que", 350_000, 500_000),
                            Word("entregarlo.", 550_000, 900_000))))
    seen = {}

    def fake(lines, config, cancel, on_progress, on_status):
        seen["lines"] = lines
        on_status("Buscando puntos importantes (parte 1 de 1)…")
        return [Point("decisiones", "Se entrega el viernes", 0),
                Point("tareas", "Preparar la entrega", 0),
                Point("tareas", "Revisar los textos", 65_000_000)]

    monkeypatch.setattr("meetia.ui.main_window.extract_points", fake)
    window = MainWindow(tools)
    assert not window.extract_button.isEnabled()
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert window.extract_button.isEnabled()
    window.start_extraction()
    assert not window.extract_button.isEnabled()
    wait_until(app, lambda: window.points_found is not None)
    assert [card.title.text() for card in window.points.cards] == ["Decisiones (1)", "Tareas (2)"]
    assert [(r.time_label.text(), r.text_label.text()) for r in window.points.rows] == [
        ("0:00", "Se entrega el viernes"), ("0:00", "Preparar la entrega"),
        ("1:05", "Revisar los textos")]
    assert [l.text for l in seen["lines"]] == ["Hay que entregarlo."]
    assert window.tabs.currentWidget() is window.points
    assert window.status.text().startswith("3 puntos importantes")
    assert window.extract_button.isEnabled()

    played: list[int] = []
    monkeypatch.setattr(window.player, "play_from", played.append)
    window.show()
    app.processEvents()
    QTest.mouseClick(window.points.rows[2], Qt.MouseButton.LeftButton)
    assert played == [65_000_000]
    window.close()


def test_clicking_a_point_says_where_it_is_in_the_transcript(app, tools: FFmpegTools, beeps: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (
                            Word("Hola.", 0, 400_000),
                            Word("Hay", 62_000_000, 62_300_000), Word("que", 62_350_000, 62_500_000),
                            Word("revisar", 62_550_000, 62_900_000), Word("<los>", 62_950_000, 63_000_000),
                            Word("textos.", 63_050_000, 63_400_000),
                            Word("Gracias.", 70_000_000, 70_500_000))))
    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: [Point("tareas", "Revisar los textos", 63_000_000)])
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)
    played: list[int] = []
    monkeypatch.setattr(window.player, "play_from", played.append)

    (row,) = window.points.rows
    tip = row.toolTip()
    assert "Clic para escuchar desde 1:03" in tip
    assert "1:02</b>&nbsp;&nbsp;Hay que revisar &lt;los&gt; textos." in tip and "Gracias." in tip
    assert "Hola." not in tip

    row.clicked.emit(63_000_000)
    assert played == [63_000_000]
    assert window.status.text() == ("Reproduciendo desde 1:03 · en la transcripción, 1:02: "
                                    "«Hay que revisar <los> textos.»")
    assert window.lines.currentRow() == 1  # la frase queda marcada en «Transcripción»
    window.close()


def test_points_can_be_corrected_moved_and_deleted(app, tools: FFmpegTools, beeps: Path,
                                                  destination: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (Word("Hola.", 0, 1),)))
    monkeypatch.setattr("meetia.ui.main_window.extract_points", lambda *a, **k: [
        Point("tareas", "Enviar el presupuesto", 0, main=True),
        Point("tareas", "Revisar los textos", 60_000_000),
        Point("ideas", "Pagos con tarjeta", 120_000_000)])
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)

    menus = []  # que no se libere el menú mientras se usa

    def action(row, text: str):
        menus.append(row.menu())
        return next(a for a in menus[-1].actions() if a.text() == text)

    def choose(row, text: str) -> None:
        """Elige una opción del menú de clic derecho y deja que la ventana la atienda."""
        action(row, text).trigger()
        app.processEvents()

    # Corregir desde «Lo principal» con doble clic: cambia también en su apartado.
    main_row = window.points.rows[0]
    assert "Doble clic para corregirlo" in main_row.toolTip()
    seen = []

    def edit_text(dialog) -> int:
        seen.append((dialog.text.toPlainText(), dialog.category.currentData(), dialog.main.isChecked()))
        dialog.text.setPlainText("  Enviar el  presupuesto final ")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(PointEditor, "exec", edit_text)
    window.show()
    app.processEvents()
    QTest.mouseDClick(main_row, Qt.MouseButton.LeftButton)
    app.processEvents()
    assert seen == [("Enviar el presupuesto", "tareas", True)]
    assert window.status.text() == "Punto corregido · Ctrl+Z lo deshace"
    assert [r.text_label.text() for r in window.points.rows] == [
        "Enviar el presupuesto final", "Pagos con tarjeta",
        "Enviar el presupuesto final", "Revisar los textos"]

    # Cancelar o guardar sin cambios no cambia nada.
    monkeypatch.setattr(PointEditor, "exec", lambda dialog: QDialog.DialogCode.Rejected)
    choose(window.points.rows[1], EDIT_TEXT)
    monkeypatch.setattr(PointEditor, "exec", lambda dialog: QDialog.DialogCode.Accepted)
    choose(window.points.rows[1], EDIT_TEXT)
    assert len(window._undo) == 1  # solo la corrección de antes
    assert window.points_found[2] == Point("ideas", "Pagos con tarjeta", 120_000_000)

    # Desde el editor: otro apartado y fuera de «Lo principal».
    def move_out(dialog) -> int:
        dialog.category.setCurrentIndex(dialog.category.findData("decisiones"))
        dialog.main.setChecked(False)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(PointEditor, "exec", move_out)
    choose(window.points.rows[0], EDIT_TEXT)
    assert [c.title.text() for c in window.points.cards] == [
        "Ideas (1)", "Decisiones (1)", "Tareas (1)"]
    monkeypatch.setattr(PointEditor, "exec", lambda dialog: dialog.main.setChecked(True)
                        or QDialog.DialogCode.Accepted)
    choose(window.points.cards[1].rows[0], EDIT_TEXT)
    assert window.points.cards[0].title.text() == "Lo principal (1)"

    # Borrar desde el editor.
    monkeypatch.setattr(PointEditor, "exec", lambda dialog: EDITOR_DELETE)
    window.points_found.append(Point("dudas", "Punto de sobra", 5_000_000))
    window.show_points(window.points_found)
    choose(next(r for r in window.points.rows if r.point.text == "Punto de sobra"), EDIT_TEXT)
    assert window.status.text() == "Punto borrado · Ctrl+Z lo deshace"
    assert "Punto de sobra" not in [p.text for p in window.points_found]

    def back_to_tasks(dialog) -> int:
        dialog.category.setCurrentIndex(dialog.category.findData("tareas"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(PointEditor, "exec", back_to_tasks)
    choose(next(r for r in window.points.rows if r.point.category == "decisiones"), EDIT_TEXT)

    # Cambiar de apartado: el actual no se puede elegir.
    ideas_row = window.points.rows[1]
    move = action(ideas_row, MOVE_TO).menu()
    assert not next(a for a in move.actions() if a.text() == "Ideas").isEnabled()
    next(a for a in move.actions() if a.text() == "Requerimientos").trigger()
    app.processEvents()
    assert window.status.text() == "Punto pasado a «Requerimientos» · Ctrl+Z lo deshace"
    assert [c.title.text() for c in window.points.cards] == [
        "Lo principal (1)", "Requerimientos (1)", "Tareas (2)"]

    # Borrar no pregunta: se deshace con Ctrl+Z o con el botón.
    choose(window.points.rows[-1], DELETE)
    assert len(window.points_found) == 2
    assert window.undo_button.toolTip() == "Deshacer: punto borrado (Ctrl+Z)"
    QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert window.status.text() == "Deshecho: punto borrado"
    assert [p.text for p in window.points_found] == [
        "Enviar el presupuesto final", "Revisar los textos", "Pagos con tarjeta"]
    assert "Revisar los textos" in (destination / "reunión del lunes - puntos.md").read_text(encoding="utf-8")
    window.undo_button.click()  # el cambio de apartado de antes
    assert window.status.text() == "Deshecho: punto pasado a «Requerimientos»"
    assert window.points_found[2].category == "ideas"
    QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert window.points_found[0].category == "decisiones"  # antes de volver a Tareas
    move = action(window.points.rows[1], MOVE_TO).menu()
    next(a for a in move.actions() if a.text() == "Requerimientos").trigger()
    app.processEvents()
    choose(next(r for r in window.points.rows if r.point.category == "decisiones"), EDIT_TEXT)
    choose(window.points.rows[-1], DELETE)
    assert window.status.text() == "Punto borrado · Ctrl+Z lo deshace"
    assert [p.text for p in window.points_found] == ["Enviar el presupuesto final", "Pagos con tarjeta"]
    markdown = (destination / "reunión del lunes - puntos.md").read_text(encoding="utf-8")
    assert "Revisar los textos" not in markdown and "## Requerimientos\n\n- [2:00] Pagos con tarjeta" in markdown
    assert "Enviar el presupuesto final" in (destination / "reunión del lunes - puntos.html").read_text(
        encoding="utf-8")
    window.close()

    # Al volver a abrir la reunión, siguen corregidos.
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.points_found is not None)
    assert [p.text for p in window.points_found] == ["Enviar el presupuesto final", "Pagos con tarjeta"]
    window.close()


def test_a_line_of_the_transcript_can_be_corrected(app, tools: FFmpegTools, beeps: Path,
                                                  destination: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (
                            Word("Hola.", 0, 400_000), Word("Hay", 2_000_000, 2_300_000),
                            Word("que", 2_350_000, 2_500_000), Word("ver", 2_550_000, 2_900_000),
                            Word("lo.", 2_950_000, 3_000_000))))
    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: [Point("tareas", "Revisarlo", 2_000_000)])
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)
    asked = []

    def dialog(editor) -> int:
        asked.append((editor.info.text(), editor.original))
        editor.editor.setPlainText("Hay que  revisarlo.\n")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(LineEditor, "exec", dialog)
    window.show()
    app.processEvents()
    # Doble clic en la frase: se escucha y se abre el editor.
    rect = window.lines.visualItemRect(window.lines.item(1))
    # Como con el ratón: el primer clic y después el doble clic.
    QTest.mouseClick(window.lines.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    QTest.mouseDClick(window.lines.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    wait_until(app, lambda: asked)
    assert asked == [("Frase de 0:02", "Hay que ver lo.")]
    assert [window.lines.item(i).text() for i in range(window.lines.count())] == [
        "0:00    Hola.", "0:02    Hay que revisarlo."]
    assert window.lines.currentRow() == 1 and window.status.text() == "Frase corregida · Ctrl+Z lo deshace"
    assert "Hay que revisarlo." in window.points.rows[0].toolTip()
    text_file = destination / "reunión del lunes - transcripción.txt"
    assert "0:02    Hay que revisarlo." in text_file.read_text(encoding="utf-8")
    window.close()

    # En el .meetia quedan la frase corregida y los puntos.
    place = MeetingPlace.for_recording(destination, beeps)
    saved = load_transcript(place, beeps, ["small"], "es")
    assert saved == window.transcript
    assert [p.text for p in load_points(place, beeps, "small", "es")] == ["Revisarlo"]


def test_review_the_doubtful_lines_one_after_another(app, tools: FFmpegTools, beeps: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (
                            Word("Hola.", 0, 400_000, 0.99),
                            Word("Habla", 2_000_000, 2_300_000, 0.9), Word("Sorsal.", 2_350_000, 2_500_000, 0.2),
                            Word("Todo", 4_000_000, 4_300_000, 0.9), Word("bien.", 4_350_000, 4_500_000, 0.95),
                            Word("Nos", 6_000_000, 6_300_000, 0.3), Word("bemos.", 6_350_000, 6_500_000, 0.4))))
    window = MainWindow(tools)
    played: list[int] = []
    monkeypatch.setattr(window.player, "play_from", played.append)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert window.review_button.text() == "Revisar dudosas (2)" and window.review_button.isEnabled()
    opened = []

    def fix_and_go_on(editor) -> int:
        opened.append((editor.original, editor.underlined(), editor.next_button.isVisibleTo(editor)))
        button = next(b for b in editor.findChildren(QPushButton) if b.text().startswith("▶"))
        button.click()  # escuchar la frase
        editor.editor.setPlainText({"Habla Sorsal.": "Habla Zorzal.", "Nos bemos.": "Nos vemos."}[editor.original])
        return NEXT

    monkeypatch.setattr(LineEditor, "exec", fix_and_go_on)
    window.review_doubts()
    assert opened == [("Habla Sorsal.", ["Sorsal."], True), ("Nos bemos.", ["bemos."], False)]
    assert played == [2_000_000, 6_000_000]
    assert window.status.text() == "No quedan frases con palabras dudosas"
    assert [window.lines.item(i).text()[8:] for i in range(4)] == [
        "Hola.", "Habla Zorzal.", "Todo bien.", "Nos vemos."]
    # Lo corregido a mano ya no es dudoso.
    assert window.review_button.text() == "Revisar dudosas (0)" and not window.review_button.isEnabled()
    window.review_doubts()
    assert window.status.text() == "No hay palabras dudosas con la confianza elegida"
    # Deshacer las dos correcciones devuelve las frases y sus palabras dudosas.
    original = window._undo[0][0]
    window.undo()
    window.undo()
    assert window.transcript == original and window.status.text() == "Deshecho: frase corregida"
    assert window.lines.item(1).text().endswith("Habla Sorsal.")
    assert window.review_button.text() == "Revisar dudosas (2)" and not window.undo_button.isEnabled()
    window.close()


def test_doubtful_words_are_underlined_in_red(app, tools: FFmpegTools, beeps: Path,
                                              settings_file: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (
                            Word("Hola.", 0, 400_000, 0.99), Word("Habla", 2_000_000, 2_300_000, 0.9),
                            Word("Sorsal", 2_350_000, 2_500_000, 0.31),
                            Word("ahora.", 2_550_000, 2_900_000, 0.62))))
    window = MainWindow(tools)
    window.resize(700, 400)
    window.show()
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert window.doubt.value() == 50
    first, second = window.lines.item(0), window.lines.item(1)
    assert first.data(DOUBTS_ROLE) == [] and first.toolTip() == ""
    assert second.data(DOUBTS_ROLE) == [(14, 20)] and second.text()[14:20] == "Sorsal"
    assert "Dudosas: «Sorsal»" in second.toolTip()

    def red_pixels() -> int:
        app.processEvents()
        image = window.lines.viewport().grab().toImage()
        return sum(1 for x in range(0, image.width(), 2) for y in range(image.height())
                   if (c := image.pixelColor(x, y)).red() > 180 and c.green() < 120 and c.blue() < 120)

    assert red_pixels() > 0
    window.doubt.setValue(70)  # «ahora.» también
    assert second.data(DOUBTS_ROLE) == [(14, 20), (21, 27)]
    window.doubt.setValue(0)
    assert second.data(DOUBTS_ROLE) == [] and red_pixels() == 0
    window.doubt.setValue(65)
    window.close()
    assert MainWindow(tools).doubt.value() == 65  # se recuerda

    # Una transcripción sin confianza (de antes) se ve igual, sin subrayar.
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (
                            Word("Habla", 0, 300_000), Word("Sorsal.", 350_000, 500_000))))
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert window.lines.item(0).text() == "0:00    Habla Sorsal."
    assert window.lines.item(0).data(DOUBTS_ROLE) == []
    window.close()


def test_reopened_meeting_shows_its_saved_points(app, tools: FFmpegTools, beeps: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (Word("Hola.", 0, 1),)))
    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: [Point("decisiones", "Usar Stripe", 0)])
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert window.extract_button.text() == "Extraer puntos"
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)
    assert window.extract_button.text() == "Extraer de nuevo"
    window.close()

    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: pytest.fail("no debía extraer otra vez"))
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert window.points_found == [Point("decisiones", "Usar Stripe", 0)]
    assert [r.text_label.text() for r in window.points.rows] == ["Usar Stripe"]
    assert "(guardados)" in window.status.text()
    assert window.extract_button.text() == "Extraer de nuevo" and window.extract_button.isEnabled()
    window.close()


def test_opening_the_meetia_file_reopens_the_meeting(
        app, tools: FFmpegTools, beeps: Path, destination: Path, folder_asks: list[str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (Word("Hola.", 0, 1),)))
    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: [Point("decisiones", "Usar Stripe", 0)])
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)
    window.close()

    seen = {}

    def transcribe_again(ffmpeg, path, config, cancel, on_progress, on_status, place):
        seen.update(path=path, language=config.language, place=place)
        return transcribe.Transcript("es", "small", (Word("Hola.", 0, 1),))

    monkeypatch.setattr("meetia.ui.main_window.transcribe_file", transcribe_again)
    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: pytest.fail("no debía extraer otra vez"))
    asks_before = len(folder_asks)
    window = MainWindow(tools)
    window.language.setCurrentIndex(window.language.findData("en"))
    window.open_path(destination / "reunión del lunes.meetia")
    wait_until(app, lambda: window.transcript is not None)
    assert len(folder_asks) == asks_before  # no pregunta la carpeta: es la del archivo
    assert seen == {"path": [beeps], "language": "es",
                    "place": MeetingPlace(destination, "reunión del lunes")}
    assert window.destination == destination and window.language.currentData() == "es"
    assert [r.text_label.text() for r in window.points.rows] == ["Usar Stripe"]
    window.close()


@pytest.fixture
def same_name_elsewhere(app, tools: FFmpegTools, beeps: Path, destination: Path, tmp_path: Path,
                        monkeypatch: pytest.MonkeyPatch) -> Path:
    """Deja en ``destination`` la reunión de ``beeps`` con puntos y devuelve otra grabación
    distinta con el mismo nombre."""
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (Word("Hola.", 0, 1),)))
    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: [Point("decisiones", "Usar Stripe", 0)])
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)
    window.close()
    other = tmp_path / "otra carpeta" / beeps.name
    other.parent.mkdir()
    shutil.copy(beeps, other)  # mismo contenido, pero otra fecha: otra grabación
    os.utime(other, ns=(1_000_000_000, 1_000_000_000))
    return other


def files_in(folder: Path) -> list[str]:
    return sorted(f.name for f in folder.iterdir())


ORIGINAL = ["reunión del lunes - puntos.html", "reunión del lunes - puntos.md",
            "reunión del lunes - transcripción.txt", "reunión del lunes.meetia"]


def test_same_recording_reopens_without_asking(app, tools: FFmpegTools, beeps: Path,
                                               same_name_elsewhere: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MainWindow, "ask_replace", lambda self, place: pytest.fail("no debía preguntar"))
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert window.points_found == [Point("decisiones", "Usar Stripe", 0)]
    window.close()


def test_same_name_cancel_keeps_everything(app, tools: FFmpegTools, destination: Path,
                                           same_name_elsewhere: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[MeetingPlace] = []
    monkeypatch.setattr(MainWindow, "ask_replace", lambda self, place: asked.append(place) or CANCEL)
    window = MainWindow(tools)
    window.open_path(same_name_elsewhere)
    assert asked == [MeetingPlace(destination, "reunión del lunes")]
    assert window.place is None and files_in(destination) == ORIGINAL
    window.close()


def test_same_name_replace_sends_the_old_files_to_the_recycle_bin(
        app, tools: FFmpegTools, destination: Path, same_name_elsewhere: Path, recycled: list[Path],
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MainWindow, "ask_replace", lambda self, place: REPLACE)
    window = MainWindow(tools)
    window.open_path(same_name_elsewhere)
    assert sorted(f.name for f in recycled) == ORIGINAL and files_in(destination) == []
    assert window.place == MeetingPlace(destination, "reunión del lunes")
    wait_until(app, lambda: window.transcript is not None)
    assert window.points_found is None  # los puntos eran de la otra
    window.close()


def test_same_name_save_with_another_name(app, tools: FFmpegTools, destination: Path,
                                          same_name_elsewhere: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MainWindow, "ask_replace", lambda self, place: OTHER_NAME)
    suggested: list[str] = []
    monkeypatch.setattr("meetia.ui.main_window.QInputDialog.getText",
                        lambda parent, title, label, text: (suggested.append(text), (text, True))[1])
    window = MainWindow(tools)
    window.open_path(same_name_elsewhere)
    assert suggested == ["reunión del lunes (2)"]
    assert window.place == MeetingPlace(destination, "reunión del lunes (2)")
    wait_until(app, lambda: window.transcript is not None)
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)
    assert files_in(destination) == sorted(ORIGINAL + [
        "reunión del lunes (2) - puntos.html", "reunión del lunes (2) - puntos.md",
        "reunión del lunes (2) - transcripción.txt", "reunión del lunes (2).meetia"])
    window.close()


def test_recycle_bin_failure_changes_nothing(app, tools: FFmpegTools, destination: Path,
                                             same_name_elsewhere: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(paths) -> None:
        raise RecycleError("Se canceló el envío a la Papelera")

    monkeypatch.setattr("meetia.store.send_to_recycle_bin", refuse)
    monkeypatch.setattr(MainWindow, "ask_replace", lambda self, place: REPLACE)
    warnings: list[str] = []
    monkeypatch.setattr("meetia.ui.main_window.QMessageBox.warning",
                        lambda parent, title, text: warnings.append(title))
    window = MainWindow(tools)
    window.open_path(same_name_elsewhere)
    assert warnings == ["No se reemplazó la reunión"]
    assert window.place is None and files_in(destination) == ORIGINAL
    window.close()


def test_replace_question_buttons(app, tools: FFmpegTools, destination: Path) -> None:
    window = MainWindow(tools)
    place = MeetingPlace(destination, "reunión del lunes")
    texts: list[str] = []
    for label, expected in [("Reemplazar", REPLACE), ("Guardar con otro nombre", OTHER_NAME),
                            ("Cancelar", CANCEL)]:
        def click(label=label) -> None:
            box = QApplication.activeModalWidget()
            texts.append(box.informativeText())
            (button,) = [b for b in box.buttons() if b.text() == label]
            button.click()
        QTimer.singleShot(0, click)
        assert window.ask_replace(place) == expected
    assert "Papelera de reciclaje" in texts[0]
    window.close()


def test_meetia_file_whose_recording_is_gone(app, tools: FFmpegTools, beeps: Path, destination: Path,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    place = MeetingPlace.for_recording(destination, beeps)
    save_transcript(place, beeps, transcribe.Transcript("es", "small", ()), "es")
    beeps.unlink()
    warnings: list[str] = []
    monkeypatch.setattr("meetia.ui.main_window.QMessageBox.warning",
                        lambda parent, title, text: warnings.append(title))
    window = MainWindow(tools)
    window.open_path(place.meeting_file)
    assert warnings == ["No se encontró la grabación"] and window.destination is None
    (destination / "otra.meetia").write_text("{roto", encoding="utf-8")
    window.open_path(destination / "otra.meetia")
    assert warnings[-1] == "No se pudo abrir"
    window.close()


def test_export_points(app, tools: FFmpegTools, beeps: Path, tmp_path: Path, destination: Path,
                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (Word("Hola.", 0, 1),)))
    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: [Point("tareas", "Revisar los textos", 65_000_000)])
    target = tmp_path / "exportado"
    asked = {}

    def save_dialog(parent, title, suggested, filters):
        asked["suggested"] = suggested
        return str(target), "Markdown (*.md)"

    monkeypatch.setattr("meetia.ui.main_window.QFileDialog.getSaveFileName", save_dialog)
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    assert not window.export_button.isEnabled()
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)
    assert window.export_button.isEnabled()
    # Lo de la reunión ya quedó en la carpeta de destino, junto a nada más.
    assert sorted(f.name for f in destination.iterdir()) == [
        "reunión del lunes - puntos.html", "reunión del lunes - puntos.md",
        "reunión del lunes - transcripción.txt", "reunión del lunes.meetia"]
    window.export()
    assert asked["suggested"] == str(destination / "reunión del lunes - puntos.md")
    text = (tmp_path / "exportado.md").read_text(encoding="utf-8")
    assert text.startswith("# reunión del lunes\n") and "- [1:05] Revisar los textos" in text
    assert window.status.text() == "Puntos exportados a exportado.md"
    window.close()


def test_points_view_without_points(app) -> None:
    view = PointsView()
    view.show_points([Point("ideas", "Una idea", 0)])
    assert len(view.cards) == 1
    assert view.widget().findChild(QLabel, "hintSmall").text() == AI_NOTICE
    view.show_points([], "Nada por aquí")
    assert view.cards == [] and view.rows == []
    assert view.widget().findChild(QLabel).text() == "Nada por aquí"


def test_main_points_card_goes_first_across_both_columns(app) -> None:
    view = PointsView()
    view.show_points([Point("ideas", "Una idea", 0), Point("tareas", "Enviar el plano", 5, main=True)])
    assert [card.title.text() for card in view.cards] == ["Lo principal (1)", "Ideas (1)", "Tareas (1)"]
    outer = view.widget().layout()
    assert outer.itemAt(0).widget() is view.cards[0]  # fuera de las columnas
    assert [r.text_label.text() for r in view.rows] == ["Enviar el plano", "Una idea", "Enviar el plano"]


def test_long_meeting_times_survive_the_click_signal(app) -> None:
    view = PointsView()
    three_hours = 3 * 3600 * 1_000_000
    view.show_points([Point("tareas", "Cerrar la reunión", three_hours)])
    received: list[int] = []
    view.play_requested.connect(received.append)
    view.rows[0].clicked.emit(three_hours)
    assert received == [three_hours]


@pytest.mark.parametrize("new", [[Point("ideas", "Otro punto", 0)], []])
def test_extracting_again_can_be_undone(app, tools: FFmpegTools, beeps: Path, destination: Path,
                                        monkeypatch: pytest.MonkeyPatch, new: list[Point]) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (Word("Hola.", 0, 1),)))
    results = [[Point("tareas", "Enviar el presupuesto", 0)], new]
    monkeypatch.setattr("meetia.ui.main_window.extract_points", lambda *a, **k: results.pop(0))
    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)
    assert not window.undo_button.isEnabled()  # la primera vez no hay puntos a los que volver
    original = window.points_found
    window._change_point(0, Point("tareas", "Enviar el presupuesto final", 0), "Punto corregido")
    corrected = window.points_found

    window.start_extraction()
    wait_until(app, lambda: window.points_found == new)
    assert window.status.text().endswith("Ctrl+Z recupera los de antes")
    window.undo()
    assert window.points_found == corrected
    assert [r.text_label.text() for r in window.points.rows] == ["Enviar el presupuesto final"]
    assert "Enviar el presupuesto final" in (destination / "reunión del lunes - puntos.md").read_text(
        encoding="utf-8")
    window.undo()  # y también la corrección de antes
    assert window.points_found == original
    window.close()


def test_extraction_error_and_cancel(app, tools: FFmpegTools, beeps: Path,
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file",
                        lambda *a, **k: transcribe.Transcript("es", "small", (Word("Hola.", 0, 1),)))
    monkeypatch.setattr("meetia.ui.main_window.QMessageBox.warning", lambda *a: None)

    def fails(lines, config, cancel, on_progress, on_status):
        raise LLMError("No se pudo conectar con LM Studio")

    def slow(lines, config, cancel, on_progress, on_status):
        while not cancel.is_set():
            time.sleep(0.01)
        raise LLMCancelled("Cancelado")

    window = MainWindow(tools)
    window.open_path(beeps)
    wait_until(app, lambda: window.transcript is not None)
    monkeypatch.setattr("meetia.ui.main_window.extract_points", fails)
    window.start_extraction()
    wait_until(app, lambda: window.status.text() == "No se pudieron extraer los puntos")
    assert window.extract_button.isEnabled()
    monkeypatch.setattr("meetia.ui.main_window.extract_points", slow)
    window.start_extraction()
    window.cancel()
    assert window.status.text() == "Extracción cancelada" and window.points_found is None
    window.close()


def test_cancel(app, tools: FFmpegTools, beeps: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(ffmpeg, path, config, cancel, on_progress, on_status, place):
        while not cancel.is_set():
            time.sleep(0.01)
        raise ToolCancelled("cancelada")

    monkeypatch.setattr("meetia.ui.main_window.transcribe_file", slow)
    window = MainWindow(tools)
    window.open_path(beeps)
    assert window.cancel_button.isEnabled()
    window.cancel()
    assert window.status.text() == "Transcripción cancelada" and window.transcript is None
    window.close()


def test_opening_another_recording_asks_before_cancelling(
        app, tools: FFmpegTools, beeps: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(ffmpeg, path, config, cancel, on_progress, on_status, place):
        while not cancel.is_set():
            time.sleep(0.01)
        raise ToolCancelled("cancelada")

    monkeypatch.setattr("meetia.ui.main_window.transcribe_file", slow)
    folder = tmp_path / "otra"
    folder.mkdir()
    other = folder / "otra.wav"
    shutil.copy(beeps, other)
    window = MainWindow(tools)
    assert window.hint.text() == OPEN_HINT
    window.open_path(beeps)
    assert window.hint.text().startswith(f"Transcribiendo «{beeps.name}»")
    first = window._job_cancel

    texts: list[str] = []

    def answer(label: str) -> None:
        def click() -> None:
            box = QApplication.activeModalWidget()
            texts.append(box.text())
            next(b for b in box.buttons() if b.text() == label).click()
        QTimer.singleShot(0, click)

    answer("Seguir con la actual")
    window.open_path(other)
    assert not first.is_set() and beeps.name in window.windowTitle()
    answer("Cancelarla y abrir la otra")
    window.open_path(other)
    assert first.is_set() and "otra.wav" in window.windowTitle()
    assert window.hint.text().startswith("Transcribiendo «otra.wav»")
    assert texts == [f"La transcripción de «{beeps.name}» no ha terminado."] * 2
    window.cancel()
    assert window.hint.text() == OPEN_HINT
    window.close()


@pytest.fixture
def two_parts(beeps: Path, tmp_path: Path) -> list[Path]:
    """Una reunión grabada en dos partes de 3 s, con la hora de OBS en el nombre."""
    folder = tmp_path / "capturas"
    folder.mkdir()
    first = folder / "Llamada 2026-03-09 10-00-00.wav"
    second = folder / "Llamada 2026-03-09 10-21-00.wav"
    shutil.copy(beeps, first)
    shutil.copy(beeps, second)
    # Terminaron (última escritura) unos segundos antes de empezar la siguiente.
    for part, end in ((first, datetime(2026, 3, 9, 10, 20, 47)), (second, datetime(2026, 3, 9, 10, 28, 0))):
        os.utime(part, (end.timestamp(), end.timestamp()))
    return [first, second]


def fake_two_part_transcript(*args, **kwargs):
    return transcribe.Transcript("es", "small", (
        Word("Empezamos.", 500_000, 900_000),
        Word("Seguimos", 4_000_000, 4_400_000), Word("después.", 4_450_000, 4_900_000)),
        (3_000_000, 3_000_000))


def test_several_files_open_as_one_meeting(app, tools: FFmpegTools, two_parts: list[Path],
                                           destination: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = two_parts
    seen = {}

    def fake(ffmpeg, parts, config, cancel, on_progress, on_status, place):
        seen["parts"] = parts
        return fake_two_part_transcript()

    monkeypatch.setattr("meetia.ui.main_window.transcribe_file", fake)
    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: [Point("tareas", "Seguir después", 4_000_000)])
    # Elegidas en el diálogo en desorden: se ordenan por la hora del nombre.
    monkeypatch.setattr("meetia.ui.main_window.QFileDialog.getOpenFileNames",
                        lambda *a: ([str(second), str(first)], ""))
    window = MainWindow(tools)
    window.player.audio.setMuted(True)
    window.choose_file()
    wait_until(app, lambda: window.transcript is not None)
    assert seen["parts"] == [first, second]
    assert window.windowTitle() == f"MeetIA — {first.name} (y 1 parte más)"
    assert "2 partes" in window.status.text()
    texts = [window.lines.item(i).text() for i in range(window.lines.count())]
    assert texts == ["0:00    Empezamos.", "0:04    Seguimos después."]  # minutos corridos
    # Clic en la frase del segundo 4: suena la segunda parte, en su segundo 1 (menos el adelanto).
    window.lines.itemClicked.emit(window.lines.item(1))
    wait_until(app, lambda: window.player.index == 1 and window.player.playing)
    window.player.pause()
    window.start_extraction()
    wait_until(app, lambda: window.points_found is not None)
    # Los resultados llevan el nombre de la primera parte; no hay audio ni video unido.
    assert files_in(destination) == [
        "Llamada 2026-03-09 10-00-00 - puntos.html", "Llamada 2026-03-09 10-00-00 - puntos.md",
        "Llamada 2026-03-09 10-00-00 - transcripción.txt", "Llamada 2026-03-09 10-00-00.meetia"]
    assert files_in(first.parent) == [first.name, second.name]
    window.close()

    # Reabrir desde el .meetia trae las dos partes y sus puntos, sin extraer otra vez.
    monkeypatch.setattr("meetia.ui.main_window.extract_points",
                        lambda *a, **k: pytest.fail("no debía extraer otra vez"))
    window = MainWindow(tools)
    window.open_path(destination / "Llamada 2026-03-09 10-00-00.meetia")
    wait_until(app, lambda: window.transcript is not None)
    assert seen["parts"] == [first.resolve(), second.resolve()]
    assert [r.text_label.text() for r in window.points.rows] == ["Seguir después"]
    window.close()


def test_dropping_a_meetia_file_among_others_opens_that_meeting(
        app, tools: FFmpegTools, two_parts: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[Path] = []
    monkeypatch.setattr(MainWindow, "open_meeting", lambda self, file: opened.append(file))
    window = MainWindow(tools)
    window.open_paths([two_parts[0], two_parts[0].with_suffix(".meetia")])
    assert opened == [two_parts[0].with_suffix(".meetia")]
    window.close()


@pytest.mark.parametrize("opened", [0, 1])
@pytest.mark.parametrize("join", [True, False])
def test_opening_any_part_suggests_the_whole_meeting(app, tools: FFmpegTools, two_parts: list[Path],
                                                     destination: Path, opened: int, join: bool,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = two_parts
    seen = {}
    suggested = {}

    def fake(ffmpeg, parts, config, cancel, on_progress, on_status, place):
        seen.update(parts=parts, place=place)
        return fake_two_part_transcript()

    def ask_join(self, path, whole):
        suggested.update(path=path, whole=whole)
        return join

    monkeypatch.setattr("meetia.ui.main_window.transcribe_file", fake)
    monkeypatch.setattr(MainWindow, "ask_join", ask_join)
    window = MainWindow(tools)
    window.open_path(two_parts[opened])
    wait_until(app, lambda: window.transcript is not None)
    assert suggested == {"path": two_parts[opened], "whole": [first, second]}
    assert seen["parts"] == ([first, second] if join else [two_parts[opened]])
    # Unidas, los resultados llevan el nombre de la primera parte aunque se abriera la segunda.
    expected = first if join else two_parts[opened]
    assert seen["place"] == MeetingPlace(destination, expected.stem)
    window.close()


def test_nothing_to_join_asks_nothing(app, tools: FFmpegTools, beeps: Path,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("meetia.ui.main_window.transcribe_file", fake_two_part_transcript)
    monkeypatch.setattr(MainWindow, "ask_join", lambda *a: pytest.fail("no debía preguntar"))
    window = MainWindow(tools)
    window.open_path(beeps)  # sola en su carpeta
    wait_until(app, lambda: window.transcript is not None)
    window.close()


def test_join_question_buttons_and_text(app, tools: FFmpegTools, two_parts: list[Path]) -> None:
    first, second = two_parts
    window = MainWindow(tools)
    texts: list[str] = []
    for label, expected in [("Unirlas", True), ("Solo esta", False)]:
        def click(label=label) -> None:
            box = QApplication.activeModalWidget()
            texts.append(box.text() + "\n" + box.informativeText())
            (button,) = [b for b in box.buttons() if b.text() == label]
            button.click()
        QTimer.singleShot(0, click)
        assert window.ask_join(second, [first, second]) is expected
    assert texts[0].splitlines()[:3] == [
        f"«{second.name}» parece ser una parte de una reunión grabada en 2 archivos, "
        "uno justo después del otro:",
        f"• {first.name} (empezó 10:00)",
        f"• {second.name} (empezó 10:21, 13 s después de terminar la anterior)  ← la que abriste"]
    window.close()
