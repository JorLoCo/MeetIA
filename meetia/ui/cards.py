"""Puntos de la reunión en tarjetas de colores, una por apartado; clic para escucharlos,
doble clic para corregirlos y clic derecho para corregirlos, cambiarlos de apartado o
borrarlos."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QContextMenuEvent, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QScrollArea, QVBoxLayout, QWidget

from meetia.ai.extract import CATEGORIES, MAIN, Category, Point, sections
from meetia.core.colors import COLORS, TEXT_COLOR
from meetia.core.transcript import format_time

EDIT_TEXT = "Corregir…"
MOVE_TO = "Cambiar de apartado"
DELETE = "Borrar el punto"  # sin puntos suspensivos: no pregunta, se deshace con Ctrl+Z
AI_NOTICE = "Puntos generados por IA: revísalos contra la grabación"


class PointRow(QFrame):
    """Un punto: su minuto y su texto. Clic para escucharlo, clic derecho para cambiarlo."""

    clicked = Signal(object)  # start_us; object porque un int de Qt no pasa de 35 min en µs
    edit_requested = Signal(object)  # Point
    move_requested = Signal(object, str)  # Point, Category.key
    delete_requested = Signal(object)  # Point

    def __init__(self, point: Point, accent: str) -> None:
        super().__init__()
        self.point = point
        self.setObjectName("pointRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"Escuchar desde {format_time(point.start_us)}")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(f"{format_time(point.start_us)} {point.text}")
        # El borde existe siempre, transparente, para que nada se mueva al recibir el foco.
        self.setStyleSheet("#pointRow { border: 2px solid transparent; border-radius: 6px; }"
                           "#pointRow:hover { background: rgba(0, 0, 0, 0.06); }"
                           f"#pointRow:focus {{ border-color: {accent}; }}")
        self.time_label = QLabel(format_time(point.start_us))
        self.time_label.setStyleSheet(f"color: {accent}; font-weight: 600;")
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.time_label.setMinimumWidth(44)
        self.text_label = QLabel(point.text)
        self.text_label.setWordWrap(True)
        self.text_label.setStyleSheet(f"color: {TEXT_COLOR};")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)  # más los 2 px del borde
        layout.addWidget(self.time_label)
        layout.addWidget(self.text_label, 1)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.point.start_us)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.edit_requested.emit(self.point)
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Enter lo escucha y F2 lo corrige; la tecla de menú abre el de clic derecho."""
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit(self.point.start_us)
        elif event.key() == Qt.Key.Key_F2:
            self.edit_requested.emit(self.point)
        else:
            super().keyPressEvent(event)

    def menu(self) -> QMenu:
        """Lo que se puede hacer con el punto: corregirlo, cambiarlo de apartado o borrarlo."""
        menu = QMenu(self)
        menu.addAction(EDIT_TEXT, lambda: self.edit_requested.emit(self.point))
        move = QMenu(MOVE_TO, menu)  # con padre: addMenu(texto) lo deja en manos de Python
        menu.addMenu(move)
        for category in CATEGORIES:
            action = move.addAction(category.label,
                                    lambda key=category.key: self.move_requested.emit(self.point, key))
            action.setEnabled(category.key != self.point.category)
        menu.addSeparator()
        menu.addAction(DELETE, lambda: self.delete_requested.emit(self.point))
        return menu

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        menu = self.menu()
        menu.exec(event.globalPos())
        menu.deleteLater()


class CategoryCard(QFrame):
    def __init__(self, category: Category, points: Sequence[Point]) -> None:
        super().__init__()
        accent, background = COLORS[category.key]
        self.category = category
        self.setObjectName("card")
        self.setStyleSheet(f"#card {{ background: {background}; border-left: 5px solid {accent};"
                           " border-top-left-radius: 3px; border-bottom-left-radius: 3px;"
                           " border-top-right-radius: 10px; border-bottom-right-radius: 10px; }")
        self.title = QLabel(f"{category.label} ({len(points)})")
        self.title.setStyleSheet(f"color: {accent}; font-size: 15px; font-weight: 700;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 10, 10)
        layout.setSpacing(2)
        layout.addWidget(self.title)
        self.rows = [PointRow(point, accent) for point in points]
        for row in self.rows:
            layout.addWidget(row)


class PointsView(QScrollArea):
    """Tarjetas repartidas en dos columnas de altura parecida."""

    play_requested = Signal(object)  # start_us
    edit_requested = Signal(object)  # Point
    move_requested = Signal(object, str)  # Point, Category.key
    delete_requested = Signal(object)  # Point

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.viewport().setObjectName("pointsViewport")
        self.viewport().setStyleSheet("#pointsViewport { background: transparent; }")
        self.cards: list[CategoryCard] = []
        self.show_points([])

    @property
    def rows(self) -> list[PointRow]:
        return [row for card in self.cards for row in card.rows]

    def show_points(self, points: Sequence[Point], empty_text: str = "") -> None:
        # Corregir o borrar vuelve a crear las filas: el foco sigue en el mismo lugar.
        focused = self.window().focusWidget()
        position = next((i for i, row in enumerate(self.rows) if row is focused), None)
        content = QWidget()
        content.setObjectName("pointsContent")
        content.setStyleSheet("#pointsContent { background: transparent; }")
        columns = [QVBoxLayout(), QVBoxLayout()]
        heights = [0, 0]
        self.cards = []
        outer = QVBoxLayout(content)
        outer.setContentsMargins(0, 8, 4, 8)
        outer.setSpacing(12)
        for category, items in sections(points):
            card = CategoryCard(category, items)
            for row in card.rows:
                row.clicked.connect(self.play_requested.emit)
                # En cola: corregir vuelve a crear las tarjetas, y la fila (con su menú) no
                # puede borrarse mientras atiende su clic.
                queued = Qt.ConnectionType.QueuedConnection
                row.edit_requested.connect(self.edit_requested.emit, queued)
                row.move_requested.connect(self.move_requested.emit, queued)
                row.delete_requested.connect(self.delete_requested.emit, queued)
            self.cards.append(card)
            if category is MAIN:  # a todo el ancho, encima de las columnas
                outer.addWidget(card)
                continue
            # Altura estimada: título más cada punto según su largo.
            column = heights.index(min(heights))
            heights[column] += 2 + sum(1 + len(p.text) // 60 for p in items)
            columns[column].addWidget(card)

        if self.cards:
            grid = QHBoxLayout()
            grid.setSpacing(12)
            for column in columns:
                column.setSpacing(12)
                column.addStretch(1)
                grid.addLayout(column, 1)
            outer.addLayout(grid)
            notice = QLabel(AI_NOTICE)
            notice.setObjectName("hintSmall")
            notice.setStyleSheet("font-size: 11px;")
            notice.setAlignment(Qt.AlignmentFlag.AlignRight)
            outer.addWidget(notice)
        elif empty_text:
            label = QLabel(empty_text)
            label.setObjectName("hint")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            outer.addWidget(label, 1)
        self.setWidget(content)  # reemplaza (y borra) las tarjetas anteriores
        if position is not None and self.rows:
            self.rows[min(position, len(self.rows) - 1)].setFocus()
