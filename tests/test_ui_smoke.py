"""La ventana real (offscreen) con Whisper simulado."""

import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from meetia.core.transcript import Word
from meetia.media import transcribe
from meetia.media.tools import FFmpegTools, ToolCancelled
from meetia.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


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
    def fake(ffmpeg, path, config, cancel, on_progress, on_status):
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


def test_cancel(app, tools: FFmpegTools, beeps: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(ffmpeg, path, config, cancel, on_progress, on_status):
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
