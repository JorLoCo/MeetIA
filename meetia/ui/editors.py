"""Ventanas para corregir un punto o una frase de la transcripción."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from meetia.ai.extract import CATEGORIES, MAIN, Point
from meetia.core.transcript import format_time
from meetia.ui.transcript_view import DOUBT_COLOR

# Códigos de salida, además de Accepted y Rejected.
DELETE = 2  # PointEditor: borrar el punto
NEXT = 3  # LineEditor: guardar e ir a la siguiente frase con palabras dudosas


def clean(text: str) -> str:
    """Una sola línea, sin espacios de más."""
    return " ".join(text.split())


def set_primary(button: QPushButton, primary: bool = True) -> None:
    """Destaca (o deja de destacar) un botón; cómo se ve lo dice el estilo de la ventana."""
    button.setProperty("primary", primary)
    button.style().unpolish(button)  # el estilo no se vuelve a aplicar solo al cambiar una propiedad
    button.style().polish(button)


class TextBox(QPlainTextEdit):
    """Texto de varias líneas a la vista que se escribe como una sola: Enter guarda."""

    submitted = Signal()

    def __init__(self, text: str, lines: int = 4) -> None:
        super().__init__(text)
        self.setTabChangesFocus(True)
        height = self.fontMetrics().lineSpacing() * lines + 16
        self.setMinimumHeight(height)
        self.moveCursor(QTextCursor.MoveOperation.End)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.submitted.emit()
            return
        super().keyPressEvent(event)


def _listen_button(start_us: int, on_listen: Callable[[int], None]) -> QPushButton:
    button = QPushButton(f"▶  Escuchar desde {format_time(start_us)}")
    button.setAutoDefault(False)
    button.clicked.connect(lambda: on_listen(start_us))
    return button


class PointEditor(QDialog):
    """Texto, apartado y «Lo principal» de un punto; también se puede borrar."""

    def __init__(self, point: Point, on_listen: Callable[[int], None],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.point = point
        self.setWindowTitle("Corregir el punto")
        self.resize(520, 0)
        self.text = TextBox(point.text, lines=3)
        self.text.submitted.connect(self._save)
        self.category = QComboBox()
        for category in CATEGORIES:
            self.category.addItem(category.label, category.key)
        self.category.setCurrentIndex(max(self.category.findData(point.category), 0))
        self.main = QCheckBox(f"Mostrar también en «{MAIN.label}»")
        self.main.setChecked(point.main)

        form = QFormLayout()
        form.addRow("Texto:", self.text)
        form.addRow("Apartado:", self.category)
        form.addRow("", self.main)

        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton("Guardar", QDialogButtonBox.ButtonRole.AcceptRole)
        cancel = buttons.addButton("Cancelar", QDialogButtonBox.ButtonRole.RejectRole)
        # Aparte, a la izquierda: que no se confunda con «Guardar».
        self.delete_button = QPushButton("Borrar el punto")
        self.delete_button.setAutoDefault(False)
        # Con fondo propio, para que el rojo se lea sea cual sea el de los demás botones.
        self.delete_button.setStyleSheet(
            f"QPushButton {{ background: white; color: {DOUBT_COLOR}; border: 1px solid {DOUBT_COLOR}; }}"
            "QPushButton:hover { background: #fff0f0; } QPushButton:pressed { background: #ffdcdc; }"
            f"QPushButton:focus {{ border: 2px solid {DOUBT_COLOR}; }}")
        self.save_button.clicked.connect(self._save)
        self.delete_button.clicked.connect(lambda: self.done(DELETE))
        cancel.clicked.connect(self.reject)
        self.save_button.setDefault(True)
        set_primary(self.save_button)
        self.text.textChanged.connect(
            lambda: self.save_button.setEnabled(bool(clean(self.text.toPlainText()))))

        layout = QVBoxLayout(self)
        layout.addWidget(_listen_button(point.start_us, on_listen), 0, Qt.AlignmentFlag.AlignLeft)
        layout.addLayout(form)
        bottom = QHBoxLayout()
        bottom.addWidget(self.delete_button)
        bottom.addStretch(1)
        bottom.addWidget(buttons)
        layout.addLayout(bottom)

    def _save(self) -> None:
        if clean(self.text.toPlainText()):
            self.accept()

    def edited(self) -> Point:
        """El punto con lo que quedó en la ventana."""
        return Point(self.category.currentData(), clean(self.text.toPlainText()),
                     self.point.start_us, self.main.isChecked())


class LineEditor(QDialog):
    """El texto de una frase con sus palabras dudosas subrayadas en rojo."""

    def __init__(self, start_us: int, text: str, doubtful: Sequence[str],
                 on_listen: Callable[[int], None], has_next: bool,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.original = text
        self._doubtful = [word for word in dict.fromkeys(doubtful) if word.strip()]
        self.setWindowTitle("Corregir la frase")
        self.resize(620, 0)
        info = f"Frase de {format_time(start_us)}"
        if self._doubtful:
            info += f" · palabras dudosas, en rojo: {len(self._doubtful)}"
        self.info = QLabel(info)
        self.editor = TextBox(text)
        self.editor.submitted.connect(self.accept)
        self.editor.textChanged.connect(self._underline)
        self._underline()
        hint = QLabel("Enter guarda · Esc cancela")
        hint.setStyleSheet("color: #6c7086;")

        buttons = QDialogButtonBox()
        save = buttons.addButton("Guardar", QDialogButtonBox.ButtonRole.AcceptRole)
        self.next_button = buttons.addButton("Guardar y siguiente dudosa ▶",
                                             QDialogButtonBox.ButtonRole.ActionRole)
        cancel = buttons.addButton("Cancelar", QDialogButtonBox.ButtonRole.RejectRole)
        save.clicked.connect(self.accept)
        self.next_button.clicked.connect(lambda: self.done(NEXT))
        self.next_button.setVisible(has_next)
        cancel.clicked.connect(self.reject)
        save.setDefault(True)
        set_primary(save)

        top = QHBoxLayout()
        top.addWidget(self.info, 1)
        top.addWidget(_listen_button(start_us, on_listen))
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.editor)
        layout.addWidget(hint)
        layout.addWidget(buttons)

    @property
    def text(self) -> str:
        return clean(self.editor.toPlainText())

    def _underline(self) -> None:
        """Subraya las palabras dudosas que sigan escritas igual."""
        selections = []
        text = self.editor.toPlainText()
        doubt = QTextCharFormat()
        doubt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.SingleUnderline)
        doubt.setUnderlineColor(QColor(DOUBT_COLOR))
        doubt.setBackground(QColor(DOUBT_COLOR).lighter(190))
        for word in self._doubtful:
            for match in re.finditer(rf"(?<!\w){re.escape(word)}(?!\w)", text):
                selection = QTextEdit.ExtraSelection()
                selection.format = doubt
                cursor = QTextCursor(self.editor.document())
                cursor.setPosition(match.start())
                cursor.setPosition(match.end(), QTextCursor.MoveMode.KeepAnchor)
                selection.cursor = cursor
                selections.append(selection)
        self.editor.setExtraSelections(selections)

    def underlined(self) -> list[str]:
        """Las palabras subrayadas ahora mismo (para las pruebas)."""
        return [s.cursor.selectedText() for s in self.editor.extraSelections()]
