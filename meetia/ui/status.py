"""Mensaje de estado de una línea que se acorta si no cabe."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QLabel, QWidget

MIN_WIDTH = 120


class StatusLabel(QLabel):
    """Un mensaje largo termina en «…» en vez de ensanchar la ventana, y se lee entero al pasar
    el ratón. ``text()`` devuelve siempre el mensaje completo."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self._full = ""

    def text(self) -> str:
        return self._full

    def shown_text(self) -> str:
        """Lo que se ve, acortado si no cabía."""
        return super().text()

    def setText(self, text: str) -> None:  # noqa: N802
        self._full = text
        self.setAccessibleName(text)
        self._fit()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(MIN_WIDTH, super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:  # noqa: N802
        # Según el mensaje completo: con el acortado no volvería a crecer.
        return QSize(self.fontMetrics().horizontalAdvance(self._full) + 2, super().sizeHint().height())

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        shown = self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight, self.width())
        if shown != super().text():
            super().setText(shown)
        self.setToolTip(self._full if shown != self._full else "")
        self.updateGeometry()
