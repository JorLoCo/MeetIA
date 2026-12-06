"""Ajustes: el glosario de nombres propios, que se guarda solo en este equipo."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QVBoxLayout, QWidget


class SettingsDialog(QDialog):
    def __init__(self, glossary: Sequence[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Ajustes")
        self.resize(420, 360)
        explanation = QLabel(
            "Glosario: nombres propios que suelen salir en tus reuniones (personas, empresas, "
            "productos, lugares), uno por línea. Whisper y el modelo de LM Studio los usarán "
            "para escribirlos bien en las próximas transcripciones y extracciones.\n\n"
            "Se guarda solo en este equipo.")
        explanation.setWordWrap(True)
        self.editor = QPlainTextEdit("\n".join(glossary))
        self.editor.setPlaceholderText("Un nombre por línea")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Guardar")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Cancelar")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(explanation)
        layout.addWidget(self.editor, 1)
        layout.addWidget(buttons)

    @property
    def terms(self) -> list[str]:
        return self.editor.toPlainText().splitlines()
