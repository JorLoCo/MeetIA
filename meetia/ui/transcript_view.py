"""Frases de la transcripción con las palabras dudosas de Whisper subrayadas en rojo."""

from __future__ import annotations

import math

from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QTextCharFormat, QTextCursor, QTextDocument
from PySide6.QtWidgets import QApplication, QListWidget, QStyle, QStyledItemDelegate, QStyleOptionViewItem

# [(inicio, fin)] de las palabras dudosas en el texto del elemento.
DOUBTS_ROLE = Qt.ItemDataRole.UserRole + 1
DOUBT_COLOR = "#d62828"
PADDING = 6

Index = QModelIndex | QPersistentModelIndex


class LineDelegate(QStyledItemDelegate):
    """Dibuja cada frase como texto con ajuste de línea y subraya sus palabras dudosas."""

    def __init__(self, view: QListWidget) -> None:
        super().__init__(view)
        self._view = view

    def document(self, option: QStyleOptionViewItem, index: Index, width: int) -> QTextDocument:
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(option.font)
        doc.setPlainText(str(index.data(Qt.ItemDataRole.DisplayRole) or ""))
        doc.setTextWidth(max(width, 50))
        doubt = QTextCharFormat()
        doubt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.SingleUnderline)
        doubt.setUnderlineColor(QColor(DOUBT_COLOR))
        for start, end in index.data(DOUBTS_ROLE) or ():
            cursor = QTextCursor(doc)
            cursor.setPosition(start)
            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            cursor.mergeCharFormat(doubt)
        return doc

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: Index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""  # el fondo y la selección los dibuja el estilo; el texto, el documento
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        doc = self.document(opt, index, opt.rect.width() - 2 * PADDING)
        painter.save()
        painter.translate(opt.rect.left() + PADDING, opt.rect.top() + PADDING)
        doc.drawContents(painter)
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: Index) -> QSize:  # noqa: N802
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        width = self._view.viewport().width() - 2 * PADDING
        doc = self.document(opt, index, width)
        return QSize(max(width, 50), math.ceil(doc.size().height()) + 2 * PADDING + 1)
