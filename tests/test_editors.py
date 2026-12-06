"""Ventanas para corregir un punto o una frase."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QPushButton

from meetia.ai.extract import Point
from meetia.ui.editors import PointEditor, clean


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def button(dialog, text: str) -> QPushButton:
    return next(b for b in dialog.findChildren(QPushButton) if b.text().startswith(text))


def test_clean_leaves_one_line() -> None:
    assert clean("  Enviar\n el   presupuesto ") == "Enviar el presupuesto"


def test_point_editor(app) -> None:
    played: list[int] = []
    point = Point("ideas", "Pagos con tarjeta", 65_000_000, main=True)
    dialog = PointEditor(point, played.append)
    assert dialog.text.toPlainText() == "Pagos con tarjeta"
    assert dialog.category.currentText() == "Ideas" and dialog.main.isChecked()
    assert dialog.edited() == point

    button(dialog, "▶").click()
    assert played == [65_000_000]

    dialog.text.setPlainText("   ")
    assert not dialog.save_button.isEnabled()
    QTest.keyClick(dialog.text, Qt.Key.Key_Return)
    assert dialog.result() != QDialog.DialogCode.Accepted  # sin texto no se guarda

    dialog.text.setPlainText("Pagos con  tarjeta y\nefectivo")
    dialog.category.setCurrentIndex(dialog.category.findData("decisiones"))
    dialog.main.setChecked(False)
    assert dialog.save_button.isEnabled()
    QTest.keyClick(dialog.text, Qt.Key.Key_Return)  # Enter guarda
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.edited() == Point("decisiones", "Pagos con tarjeta y efectivo", 65_000_000)
