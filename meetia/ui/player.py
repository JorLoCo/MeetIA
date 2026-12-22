"""Barra para escuchar la grabación: reproducir/pausa, posición y saltar a un minuto.

Una grabación partida se escucha como una sola: la barra y los minutos van corridos (la parte 2
empieza donde acabó la 1), al saltar a un minuto se abre la parte que toca y, al acabar una
parte, sigue la siguiente. Las partes no se unen en ningún archivo.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QWidget

from meetia.core.transcript import format_time

# Al saltar a un punto se empieza un poco antes, para oír el principio de la frase.
SEEK_LEAD_US = 1_000_000
# Lo que avanza la barra con las flechas y con Re Pág y Av Pág.
KEY_STEP_MS = 5_000
PAGE_STEP_MS = 30_000

_LOADED = (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia)


class PlayerBar(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.positionChanged.connect(self._on_position)
        self.player.durationChanged.connect(self._on_duration)
        self.player.playbackStateChanged.connect(lambda _state: self._refresh())
        self.player.mediaStatusChanged.connect(self._on_media_status)

        self._parts: list[Path] = []
        self._starts_ms: list[int] = []  # inicio de cada parte en el tiempo corrido (si se sabe)
        self._total_ms = 0
        self.index = 0  # parte que está cargada
        # Al terminar de cargar una parte: su dirección, la posición y si reproducir.
        self._pending: tuple[QUrl, int, bool] | None = None

        self.play_button = QPushButton("Reproducir")
        self.play_button.setObjectName("play")
        self.play_button.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Posición en la grabación")
        self.slider.setSingleStep(KEY_STEP_MS)
        self.slider.setPageStep(PAGE_STEP_MS)
        # sliderMoved solo avisa al arrastrar; actionTriggered, también con un clic en la barra,
        # las teclas y la rueda. sliderPosition ya es la posición nueva.
        self.slider.actionTriggered.connect(
            lambda _action: self._seek(self.slider.sliderPosition(), self.playing))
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

    @property
    def position_us(self) -> int:
        """Posición en el tiempo corrido de toda la grabación."""
        return self._overall_ms(self.player.position()) * 1000

    def set_source(self, path: Path) -> None:
        self.set_parts([path])

    def set_parts(self, parts: Sequence[Path]) -> None:
        """Las partes de la grabación, en orden; sus duraciones llegan con set_part_durations."""
        self.player.pause()
        self._parts = list(parts)
        self._starts_ms, self._total_ms = [], 0
        self._pending = None
        self._load(0)
        self._on_duration(0)
        self._refresh()

    def set_part_durations(self, durations_us: Sequence[int]) -> None:
        """Con la duración de cada parte, la barra y los minutos pasan a ser corridos."""
        if len(durations_us) != len(self._parts):
            return
        starts, total = [], 0
        for duration in durations_us:
            starts.append(total // 1000)
            total += duration
        self._starts_ms, self._total_ms = starts, total // 1000
        self._on_duration(self.player.duration())

    def toggle(self) -> None:
        if not self.has_source:
            return
        if self.playing:
            self.player.pause()
        else:
            self.player.play()

    def play_from(self, start_us: int) -> None:
        """Escucha desde ``start_us`` del tiempo corrido (un poco antes, ver SEEK_LEAD_US)."""
        if self.has_source:
            self._seek(max(start_us - SEEK_LEAD_US, 0) // 1000, play=True)

    def pause(self) -> None:
        # Solo se pausa al cerrar: stop() puede bloquear el backend de
        # FFmpeg de Qt. Cambiar de parte sí necesita setSource().
        self.player.pause()

    # --- Partes -------------------------------------------------------------------

    def _seek(self, overall_ms: int, play: bool) -> None:
        index = max(bisect_right(self._starts_ms, overall_ms) - 1, 0) if self._starts_ms else 0
        local = overall_ms - (self._starts_ms[index] if self._starts_ms else 0)
        self._load(index, local, play)

    def _load(self, index: int, position_ms: int = 0, play: bool = False) -> None:
        if not self._parts:
            return
        url = QUrl.fromLocalFile(str(self._parts[index]))
        self.index = index
        loading = self.player.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia
        if self.player.source() == url and not loading:
            self._apply(position_ms, play)
            return
        self._pending = (url, position_ms, play)
        if self.player.source() != url:
            self.player.setSource(url)

    def _apply(self, position_ms: int, play: bool) -> None:
        self.player.setPosition(max(position_ms, 0))
        if play:
            self.player.play()

    def _on_media_status(self, status: QMediaPlayer.MediaStatus) -> None:
        if status in _LOADED and self._pending is not None:
            url, position_ms, play = self._pending
            # Un «cargado» justo después de setSource() aún puede ser de la parte anterior.
            if self.player.source() == url:
                self._pending = None
                self._apply(position_ms, play)
        elif status == QMediaPlayer.MediaStatus.EndOfMedia and self.index + 1 < len(self._parts):
            # Cambiar de archivo dentro de este aviso confunde al backend de Qt: en el
            # siguiente ciclo de eventos.
            following = self.index + 1
            QTimer.singleShot(0, lambda: self._load(following, 0, play=True))

    # --- Barra --------------------------------------------------------------------

    def _overall_ms(self, local_ms: int) -> int:
        return (self._starts_ms[self.index] if self._starts_ms else 0) + local_ms

    def _total(self) -> int:
        return self._total_ms if self._starts_ms else self.player.duration()

    def _on_duration(self, _ms: int) -> None:
        self.slider.setRange(0, max(self._total(), 0))
        self._on_position(self.player.position())

    def _on_position(self, ms: int) -> None:
        overall = self._overall_ms(ms)
        if not self.slider.isSliderDown():
            self.slider.setValue(overall)
        self.position_label.setText(f"{format_time(overall * 1000)} / {format_time(self._total() * 1000)}")

    def _refresh(self) -> None:
        self.play_button.setEnabled(self.has_source)
        self.slider.setEnabled(self.has_source)
        self.play_button.setText("Pausa" if self.playing else "Reproducir")
