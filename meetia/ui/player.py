"""Barra para escuchar la grabación: reproducir/pausa, posición y saltar a un minuto."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QWidget

from meetia.core.transcript import format_time

# Al saltar a un punto se empieza un poco antes, para oír el principio de la frase.
SEEK_LEAD_US = 1_000_000


class PlayerBar(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.positionChanged.connect(self._on_position)
        self.player.durationChanged.connect(self._on_duration)
        self.player.playbackStateChanged.connect(lambda _state: self._refresh())

        self.play_button = QPushButton("Reproducir")
        self.play_button.setObjectName("play")
        self.play_button.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderMoved.connect(self.player.setPosition)
        self.position_label = QLabel("0:00 / 0:00")
        self.position_label.setObjectName("position")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.play_button)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.position_label)
        self._refresh()

    @property
    def has_source(self) -> bool:
        return not self.player.source().isEmpty()

    @property
    def playing(self) -> bool:
        return self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def set_source(self, path: Path) -> None:
        self.player.pause()
        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self._on_duration(0)
        self._on_position(0)
        self._refresh()

    def toggle(self) -> None:
        if not self.has_source:
            return
        if self.playing:
            self.player.pause()
        else:
            self.player.play()

    def play_from(self, start_us: int) -> None:
        """Escucha desde ``start_us`` (un poco antes, ver SEEK_LEAD_US)."""
        if not self.has_source:
            return
        self.player.setPosition(max(start_us - SEEK_LEAD_US, 0) // 1000)
        self.player.play()

    def pause(self) -> None:
        # Solo se pausa al cerrar (como en PromptCut): stop()/setSource() pueden
        # bloquear el backend de FFmpeg de Qt.
        self.player.pause()

    def _on_duration(self, ms: int) -> None:
        self.slider.setRange(0, max(ms, 0))
        self._on_position(self.player.position())

    def _on_position(self, ms: int) -> None:
        if not self.slider.isSliderDown():
            self.slider.setValue(ms)
        self.position_label.setText(
            f"{format_time(ms * 1000)} / {format_time(self.player.duration() * 1000)}")

    def _refresh(self) -> None:
        self.play_button.setEnabled(self.has_source)
        self.slider.setEnabled(self.has_source)
        self.play_button.setText("Pausa" if self.playing else "Reproducir")
