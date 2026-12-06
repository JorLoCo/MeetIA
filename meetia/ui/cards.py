"""Puntos de la reunión en tarjetas de colores, una por apartado; clic para escucharlos."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from meetia.ai.extract import CATEGORIES, Category, Point
from meetia.core.transcript import format_time

# Apartado -> (color de acento, fondo de la tarjeta).
COLORS = {
    "requerimientos": ("#3a56d4", "#eef1ff"),
    "advertencias": ("#d9480f", "#fff1e8"),
    "ideas": ("#a86b00", "#fff8e1"),
    "arreglos": ("#c92a2a", "#fff0f0"),
    "decisiones": ("#2b8a3e", "#ebf8ee"),
    "tareas": ("#7048e8", "#f3f0ff"),
    "fechas_plazos": ("#0c7d8f", "#e6f7f9"),
    "dudas": ("#a61e4d", "#fdeef4"),
}
TEXT_COLOR = "#2b2d42"


class PointRow(QFrame):
    """Un punto: su minuto y su texto. Clic para escucharlo."""

    clicked = Signal(object)  # start_us; object porque un int de Qt no pasa de 35 min en µs

    def __init__(self, point: Point, accent: str) -> None:
        super().__init__()
        self.point = point
        self.setObjectName("pointRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"Escuchar desde {format_time(point.start_us)}")
        self.setStyleSheet("#pointRow { border-radius: 6px; }"
                           "#pointRow:hover { background: rgba(0, 0, 0, 0.06); }")
        self.time_label = QLabel(format_time(point.start_us))
        self.time_label.setStyleSheet(f"color: {accent}; font-weight: 600;")
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.time_label.setMinimumWidth(44)
        self.text_label = QLabel(point.text)
        self.text_label.setWordWrap(True)
        self.text_label.setStyleSheet(f"color: {TEXT_COLOR};")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.addWidget(self.time_label)
        layout.addWidget(self.text_label, 1)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.point.start_us)
        super().mouseReleaseEvent(event)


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
        content = QWidget()
        content.setObjectName("pointsContent")
        content.setStyleSheet("#pointsContent { background: transparent; }")
        columns = [QVBoxLayout(), QVBoxLayout()]
        heights = [0, 0]
        self.cards = []
        for category in CATEGORIES:
            items = [p for p in points if p.category == category.key]
            if not items:
                continue
            card = CategoryCard(category, items)
            for row in card.rows:
                row.clicked.connect(self.play_requested.emit)
            self.cards.append(card)
            # Altura estimada: título más cada punto según su largo.
            column = heights.index(min(heights))
            heights[column] += 2 + sum(1 + len(p.text) // 60 for p in items)
            columns[column].addWidget(card)

        outer = QVBoxLayout(content)
        outer.setContentsMargins(0, 8, 4, 8)
        if self.cards:
            grid = QHBoxLayout()
            grid.setSpacing(12)
            for column in columns:
                column.setSpacing(12)
                column.addStretch(1)
                grid.addLayout(column, 1)
            outer.addLayout(grid)
        elif empty_text:
            label = QLabel(empty_text)
            label.setObjectName("hint")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            outer.addWidget(label, 1)
        self.setWidget(content)  # reemplaza (y borra) las tarjetas anteriores
