"""Que los controles se lean y respondan igual con el ratón y con el teclado."""

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from meetia.ai.extract import Point
from meetia.core.colors import COLORS
from meetia.core.transcript import Transcript, Word
from meetia.ui.editors import DELETE, PointEditor
from meetia.ui.main_window import MainWindow
from meetia.ui.transcript_view import DOUBT_COLOR


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    window = MainWindow(None)
    window.show()
    window.activateWindow()
    app.processEvents()
    yield window
    window.close()


def contrast(a: QColor, b: QColor) -> float:
    """Contraste entre dos colores según WCAG (de 1 a 21)."""
    def luminance(color: QColor) -> float:
        parts = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
                 for c in (color.redF(), color.greenF(), color.blueF())]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]
    low, high = sorted((luminance(a), luminance(b)))
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("category", COLORS)
def test_the_colors_of_the_cards_can_be_read(category: str) -> None:
    accent, background = COLORS[category]
    assert contrast(QColor(accent), QColor(background)) >= 4.5


def test_the_audio_follows_the_slider(app, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    bar = window.player
    seeks: list[int] = []
    monkeypatch.setattr(bar, "_seek", lambda ms, play: seeks.append(ms))
    slider = bar.slider
    slider.setEnabled(True)
    slider.setRange(0, 600_000)
    app.processEvents()

    slider.setValue(100_000)  # el avance normal del audio no es un salto
    assert seeks == []
    QTest.keyClick(slider, Qt.Key.Key_Right)
    QTest.keyClick(slider, Qt.Key.Key_Left)
    QTest.keyClick(slider, Qt.Key.Key_PageUp)
    assert seeks == [105_000, 100_000, 130_000]

    seeks.clear()
    middle = slider.height() // 2
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(round(slider.width() * 0.7), middle))
    assert seeks and seeks[-1] == slider.value() > 130_000

    # Arrastrar sigue funcionando.
    seeks.clear()
    slider.setSliderDown(True)
    slider.setSliderPosition(200_000)
    slider.setSliderDown(False)
    assert seeks and seeks[-1] == 200_000


def test_only_the_next_step_stands_out(app, window: MainWindow) -> None:
    buttons = (window.open_button, window.extract_button, window.export_button)

    def primary() -> list:
        window._set_busy(False)
        return [b for b in buttons if b.property("primary")]

    assert primary() == [window.open_button]
    window.transcript = Transcript("es", "small", (Word("Hola.", 0, 1),))
    assert primary() == [window.extract_button]
    window.points_found = []
    assert primary() == [window.export_button]
    window._set_busy(True)
    assert not any(b.property("primary") for b in buttons)


def test_changing_the_language_says_when_it_applies(app, window: MainWindow) -> None:
    def choose(code: str) -> None:
        index = window.language.findData(code)
        window.language.setCurrentIndex(index)
        window.language.activated.emit(index)

    choose("en")
    assert window.status.text() == ""  # sin reunión abierta no hay nada que aclarar
    window.transcript = Transcript("es", "small", (Word("Hola.", 0, 1),))
    choose("es")  # el de la reunión abierta
    assert window.status.text() == ""
    choose("en")
    assert "próxima grabación" in window.status.text()


def test_a_long_status_does_not_widen_the_window(app, window: MainWindow) -> None:
    width = window.minimumSizeHint().width()
    message = "Reproduciendo desde 1:03 · en la transcripción, 1:02: " + "una frase muy larga " * 20
    window.status.setText(message)
    app.processEvents()
    assert window.minimumSizeHint().width() == width
    assert window.status.text() == message == window.status.toolTip()
    assert window.status.shown_text().endswith("…")
    window.status.setText("Listo")
    assert window.status.shown_text() == "Listo" and window.status.toolTip() == ""
    # Al ensanchar la ventana se vuelve a ver entero.
    window.status.setText("Un mensaje de estado que no cabe en la ventana si es estrecha, pero sí en una ancha "
                          "porque tampoco es tan largo")
    window.resize(width, 500)
    app.processEvents()
    assert window.status.shown_text().endswith("…")
    window.resize(1400, 500)
    app.processEvents()
    assert window.status.shown_text() == window.status.text()


def test_controls_have_a_name_for_screen_readers(window: MainWindow) -> None:
    for control in (window.language, window.progress, window.lines, window.doubt, window.player.slider):
        assert control.accessibleName()


def test_buttons_answer_to_the_press_and_the_focus(app, window: MainWindow) -> None:
    window.stack.setCurrentIndex(1)
    for button in (window.open_button, window.player.play_button):
        button.setEnabled(True)
        window.lines.setFocus()
        app.processEvents()
        normal = button.grab().toImage()
        button.setDown(True)
        assert button.grab().toImage() != normal
        button.setDown(False)
        assert button.grab().toImage() == normal
        button.setFocus()
        assert button.grab().toImage() != normal


def test_space_presses_the_focused_button_or_plays(app, window: MainWindow,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    pressed: list[str] = []
    monkeypatch.setattr(window.player, "toggle", lambda: pressed.append("reproducir"))
    button = window.open_button
    button.clicked.disconnect()
    button.clicked.connect(lambda: pressed.append("abrir"))

    window.language.setFocus()
    QTest.keyClick(window.language, Qt.Key.Key_Tab)
    assert button.hasFocus()
    QTest.keyClick(button, Qt.Key.Key_Space)
    assert pressed == ["abrir"]

    window.stack.setCurrentIndex(1)
    window.lines.setFocus()
    QTest.keyClick(window.lines, Qt.Key.Key_Space)
    assert pressed == ["abrir", "reproducir"]

    # Un clic con el ratón no le deja el foco al botón: Espacio sigue reproduciendo.
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert window.lines.hasFocus()
    QTest.keyClick(window.lines, Qt.Key.Key_Space)
    assert pressed == ["abrir", "reproducir", "abrir", "reproducir"]


def test_a_job_does_not_leave_the_focus_on_a_button(app, window: MainWindow) -> None:
    window.stack.setCurrentIndex(1)
    window.open_button.setFocus()
    window._set_busy(True)
    assert window.lines.hasFocus()
    window.cancel_button.setFocus()
    window._set_busy(False)
    assert window.lines.hasFocus()


def test_points_work_with_the_keyboard(app, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    window.points_found = [Point("ideas", "Pagos con tarjeta", 65_000_000),
                           Point("ideas", "Avisos por correo", 90_000_000),
                           Point("tareas", "Enviar el presupuesto", 5_000_000)]
    window.show_points(window.points_found)
    window.stack.setCurrentIndex(1)
    app.processEvents()
    played: list[int] = []
    monkeypatch.setattr(window.player, "play_from", played.append)

    first, second = window.points.rows[:2]
    assert first.accessibleName() == "1:05 Pagos con tarjeta"
    window.points.setFocus()
    before = first.grab().toImage()
    QTest.keyClick(window.points, Qt.Key.Key_Tab)
    assert first.hasFocus() and first.grab().toImage() != before  # se ve cuál tiene el foco
    QTest.keyClick(first, Qt.Key.Key_Return)
    assert played == [65_000_000]
    QTest.keyClick(first, Qt.Key.Key_Tab)
    assert second.hasFocus()

    # F2 lo corrige; el foco sigue en su lugar aunque las filas se vuelvan a crear.
    edited: list[str] = []

    def delete(dialog) -> int:
        edited.append(dialog.point.text)
        return DELETE

    monkeypatch.setattr(PointEditor, "exec", delete)
    QTest.keyClick(second, Qt.Key.Key_F2)
    app.processEvents()
    assert edited == ["Avisos por correo"]
    assert [r.point.text for r in window.points.rows] == ["Pagos con tarjeta", "Enviar el presupuesto"]
    assert window.points.rows[1].hasFocus()


def test_the_menu_key_opens_the_menu_of_the_point(app, window: MainWindow,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    window.show_points([Point("ideas", "Pagos con tarjeta", 0)])
    window.stack.setCurrentIndex(1)
    app.processEvents()
    (row,) = window.points.rows
    opened: list[str] = []

    class FakeMenu:
        def exec(self, _pos) -> None:
            opened.append(row.point.text)

        def deleteLater(self) -> None:  # noqa: N802
            pass

    monkeypatch.setattr(row, "menu", FakeMenu)
    row.setFocus()
    event = QContextMenuEvent(QContextMenuEvent.Reason.Keyboard, row.rect().center(),
                              row.mapToGlobal(row.rect().center()))
    QApplication.sendEvent(row, event)
    assert opened == ["Pagos con tarjeta"]


def test_the_delete_button_can_be_read(app, window: MainWindow) -> None:
    dialog = PointEditor(Point("ideas", "Pagos con tarjeta", 0), lambda _: None, window)
    dialog.show()
    app.processEvents()
    image = dialog.delete_button.grab().toImage()
    background = image.pixelColor(image.width() // 2, 4)  # encima del texto
    assert contrast(QColor(DOUBT_COLOR), background) >= 4.5
    dialog.close()
