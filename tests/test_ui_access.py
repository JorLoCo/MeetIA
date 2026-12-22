"""Que los controles se lean y respondan igual con el ratón y con el teclado."""

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from meetia.ai.extract import Point
from meetia.ui.editors import PointEditor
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


def test_the_delete_button_can_be_read(app, window: MainWindow) -> None:
    dialog = PointEditor(Point("ideas", "Pagos con tarjeta", 0), lambda _: None, window)
    dialog.show()
    app.processEvents()
    image = dialog.delete_button.grab().toImage()
    background = image.pixelColor(image.width() // 2, 4)  # encima del texto
    assert contrast(QColor(DOUBT_COLOR), background) >= 4.5
    dialog.close()
