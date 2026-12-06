"""Ventana principal: abrir una grabación, transcribirla, ver las frases y sus puntos importantes."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from meetia.ai.extract import Point, extract_points
from meetia.ai.lmstudio import LLMCancelled, LLMConfig, LLMError
from meetia.core.transcript import Transcript, format_time, group_lines
from meetia.media.tools import FFmpegTools, ToolCancelled
from meetia.media.transcribe import (
    AUDIO_VIDEO_EXTENSIONS,
    LANGUAGES,
    TranscriptionError,
    WhisperConfig,
    transcribe_file,
)
from meetia.export import EXPORT_FILTERS, export_points, export_target, meeting_info
from meetia.settings import last_destination, remember_destination
from meetia.store import (
    MEETING_SUFFIX,
    MeetingPlace,
    clean_name,
    free_place,
    is_taken,
    load_points,
    meeting_source,
    recycle_files,
    save_points,
)
from meetia.ui.cards import PointsView
from meetia.ui.player import PlayerBar
from meetia.ui.tasks import BackgroundTasks

STYLE = """
QMainWindow { background: #f6f7fb; }
#title { font-size: 20px; font-weight: 600; color: #2b2d42; }
#hint { font-size: 15px; color: #6c7086; }
#status { color: #4a4e69; }
QPushButton { padding: 6px 14px; border-radius: 6px; background: #4361ee; color: white; }
QPushButton:disabled { background: #b8c0e8; }
QPushButton#cancel { background: #ef476f; }
#position { color: #4a4e69; }
QListWidget { background: white; border: 1px solid #dde1ee; border-radius: 8px; font-size: 14px; }
QListWidget::item { padding: 6px; border-bottom: 1px solid #f0f1f6; }
QTabWidget::pane { border: none; }
QTabBar::tab { background: transparent; color: #6c7086; padding: 6px 14px; }
QTabBar::tab:selected { color: #2b2d42; border-bottom: 2px solid #4361ee; }
QListWidget::item:selected { background: #e7ecff; color: #2b2d42; }
QProgressBar { border: none; background: #e4e7f2; border-radius: 4px; height: 8px; }
QProgressBar::chunk { background: #4361ee; border-radius: 4px; }
"""


REPLACE, OTHER_NAME, CANCEL = "reemplazar", "otro nombre", "cancelar"
NO_POINTS_YET ="Pulsa «Extraer puntos» para buscar los puntos importantes de la reunión."


class _Progress(QObject):
    """Vive en el hilo principal; sus señales emitidas desde el hilo de Whisper llegan en cola."""

    progress = Signal(float)
    status = Signal(str)


class MainWindow(QMainWindow):
    def __init__(self, tools: FFmpegTools | None) -> None:
        super().__init__()
        self._tools = tools
        self._tasks = BackgroundTasks(self)
        self._job_cancel: threading.Event | None = None
        self._job_id = 0
        self._path: Path | None = None
        self.destination: Path | None = None  # carpeta con todo lo de la reunión abierta
        self.place: MeetingPlace | None = None  # sus archivos en esa carpeta
        self._language = "es"  # con el que se transcribió: parte de la clave de la reunión guardada
        self.transcript: Transcript | None = None
        self.points_found: list[Point] | None = None
        self._cancelled_text = ""

        self.setWindowTitle("MeetIA")
        self.resize(900, 650)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLE)

        title = QLabel("MeetIA")
        title.setObjectName("title")
        self.open_button = QPushButton("Abrir grabación…")
        self.open_button.clicked.connect(self.choose_file)
        self.extract_button = QPushButton("Extraer puntos")
        self.extract_button.setToolTip("Busca con LM Studio requerimientos, tareas, decisiones…")
        self.extract_button.clicked.connect(self.start_extraction)
        self.export_button = QPushButton("Exportar…")
        self.export_button.setToolTip("Guarda los puntos de la reunión en un archivo")
        self.export_button.clicked.connect(self.export)
        self.language = QComboBox()
        for code, name in LANGUAGES.items():
            self.language.addItem(name, code)
        top = QHBoxLayout()
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(QLabel("Idioma:"))
        top.addWidget(self.language)
        top.addWidget(self.open_button)
        top.addWidget(self.extract_button)
        top.addWidget(self.export_button)

        self.status = QLabel("")
        self.status.setObjectName("status")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.cancel_button = QPushButton("Cancelar")
        self.cancel_button.setObjectName("cancel")
        self.cancel_button.clicked.connect(self.cancel)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.progress, 1)
        status_row.addWidget(self.cancel_button)
        self._set_busy(False)

        hint = QLabel("Arrastra aquí una grabación de la reunión\no pulsa «Abrir grabación…»")
        hint.setObjectName("hint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lines = QListWidget()
        self.lines.setWordWrap(True)
        self.lines.setToolTip("Clic en una frase para escucharla")
        self.lines.itemClicked.connect(self._play_item)
        self.points = PointsView()
        self.points.play_requested.connect(lambda start_us: self.player.play_from(start_us))
        self.tabs = QTabWidget()
        self.tabs.addTab(self.lines, "Transcripción")
        self.tabs.addTab(self.points, "Puntos")
        self.stack = QStackedWidget()
        self.stack.addWidget(hint)
        self.stack.addWidget(self.tabs)

        layout = QVBoxLayout()
        layout.setContentsMargins(16, 12, 16, 16)
        layout.addLayout(top)
        layout.addLayout(status_row)
        layout.addWidget(self.stack, 1)
        self.player = PlayerBar()
        layout.addWidget(self.player)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self.player.toggle)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        self._signals = _Progress(self)
        self._signals.progress.connect(lambda f: self.progress.setValue(round(f * 1000)))
        self._signals.status.connect(self.status.setText)

    # --- Abrir --------------------------------------------------------------------

    def choose_file(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in AUDIO_VIDEO_EXTENSIONS)
        filters = (f"Audio, video o reunión de MeetIA ({patterns} *{MEETING_SUFFIX});;"
                   f"Reunión de MeetIA (*{MEETING_SUFFIX});;Todos (*.*)")
        name, _ = QFileDialog.getOpenFileName(self, "Abrir grabación", "", filters)
        if name:
            self.open_path(Path(name))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        urls = [u for u in event.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.open_path(Path(urls[0].toLocalFile()))

    def ask_destination(self, path: Path) -> Path | None:
        """Carpeta donde quedará todo lo de la reunión; empieza en la última que se usó."""
        start = last_destination() or path.parent
        name = QFileDialog.getExistingDirectory(
            self, f"Carpeta para los resultados de «{path.name}»", str(start))
        if not name:
            return None
        folder = Path(name)
        remember_destination(folder)
        return folder

    def ask_replace(self, place: MeetingPlace) -> str:
        """Qué hacer si ya hay otra reunión con ese nombre: REPLACE, OTHER_NAME o CANCEL."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Ya hay una reunión con ese nombre")
        box.setText(f"En «{place.folder}» ya hay archivos de otra reunión llamada «{place.name}».")
        box.setInformativeText("Si eliges «Reemplazar», sus archivos se mandan a la Papelera de "
                               "reciclaje.\n¿Qué quieres hacer?")
        replace = box.addButton("Reemplazar", QMessageBox.ButtonRole.DestructiveRole)
        other = box.addButton("Guardar con otro nombre", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton("Cancelar", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(other)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        return REPLACE if clicked is replace else OTHER_NAME if clicked is other else CANCEL

    def resolve_place(self, place: MeetingPlace, path: Path) -> MeetingPlace | None:
        """El lugar definitivo de la reunión, preguntando si su nombre ya lo usa otra."""
        while is_taken(place, path):
            answer = self.ask_replace(place)
            if answer == REPLACE:
                try:
                    recycle_files(place)
                except OSError as exc:
                    QMessageBox.warning(self, "No se reemplazó la reunión",
                                        f"{exc}.\nNo se cambió nada en «{place.folder}».")
                    return None
                return place
            if answer != OTHER_NAME:
                return None
            name, ok = QInputDialog.getText(self, "Guardar con otro nombre",
                                            "Nombre para los archivos de esta reunión:",
                                            text=free_place(place, path).name)
            if not ok or not name.strip():
                return None
            place = MeetingPlace(place.folder, clean_name(name))
        return place

    def open_meeting(self, file: Path) -> None:
        """Vuelve a abrir una reunión guardada: su grabación, en su carpeta y con su idioma."""
        source = meeting_source(file)
        if source is None:
            QMessageBox.warning(self, "No se pudo abrir", f"No es una reunión de MeetIA válida:\n{file}")
            return
        parts, language = source
        missing = [p for p in parts if not p.is_file()]
        if missing:
            QMessageBox.warning(self, "No se encontró la grabación",
                                "La reunión es de esta grabación, que ya no está ahí:\n"
                                + "\n".join(str(p) for p in missing))
            return
        recording = parts[0]
        index = self.language.findData(language)
        if index >= 0:
            self.language.setCurrentIndex(index)
        self.open_path(recording, place=MeetingPlace.of_meeting_file(file))

    def open_path(self, path: Path, destination: Path | None = None, *,
                  place: MeetingPlace | None = None) -> None:
        """Abre una grabación; sin ``destination`` ni ``place``, pregunta en qué carpeta guardar
        los resultados."""
        if path.suffix.lower() == MEETING_SUFFIX:
            self.open_meeting(path)
            return
        if self._tools is None:
            QMessageBox.warning(self, "FFmpeg no disponible", "Sin FFmpeg no se puede leer el audio.")
            return
        if not path.is_file():
            QMessageBox.warning(self, "No se encontró", f"No existe el archivo:\n{path}")
            return
        if place is None:
            if destination is None:
                destination = self.ask_destination(path)
                if destination is None:
                    return
            place = self.resolve_place(MeetingPlace.for_recording(destination, path), path)
            if place is None:
                return
        self.cancel()
        self._path = path
        self.place = place
        self.destination = place.folder
        self.transcript = None
        self.points_found = None
        self.lines.clear()
        self.points.show_points([], NO_POINTS_YET)
        self.tabs.setCurrentWidget(self.lines)
        self.stack.setCurrentIndex(0)
        self.setWindowTitle(f"MeetIA — {path.name}")
        self.player.set_source(path)
        self._start_transcription(path)

    # --- Transcribir --------------------------------------------------------------

    def _start_transcription(self, path: Path) -> None:
        assert self._tools is not None
        self._job_id += 1
        job_id = self._job_id
        cancel = threading.Event()
        self._job_cancel = cancel
        self._cancelled_text = "Transcripción cancelada"
        config = WhisperConfig.from_env(self.language.currentData())
        self._language = config.language or "auto"
        ffmpeg = self._tools.ffmpeg
        place = self.place
        signals = self._signals
        self.progress.setValue(0)
        self.status.setText("Preparando…")
        self._set_busy(True)

        def work(app_cancel: threading.Event) -> Transcript:
            def check() -> None:
                if app_cancel.is_set():
                    cancel.set()
            check()
            return transcribe_file(ffmpeg, path, config, cancel,
                                   on_progress=lambda f: (check(), signals.progress.emit(f)),
                                   on_status=signals.status.emit, place=place)

        self._tasks.submit(work,
                           lambda result: self._transcribed(job_id, result),
                           lambda exc: self._failed(job_id, exc))

    def _transcribed(self, job_id: int, transcript: Transcript) -> None:
        if job_id != self._job_id:
            return
        self.transcript = transcript
        self.show_transcript(transcript)
        if self._path is not None and self.place is not None and not transcript.is_empty:
            saved = load_points(self.place, self._path, transcript.model, self._language)
            if saved is not None:
                self.points_found = saved
                self.show_points(saved, saved_before=True)
        self._set_busy(False)

    def _failed(self, job_id: int, exc: Exception) -> None:
        if job_id != self._job_id:
            return
        self._set_busy(False)
        if isinstance(exc, ToolCancelled):
            self.status.setText("Transcripción cancelada")
            return
        self.status.setText("No se pudo transcribir")
        message = str(exc) if isinstance(exc, TranscriptionError) else f"Error inesperado: {exc}"
        QMessageBox.warning(self, "No se pudo transcribir", message)

    def show_transcript(self, transcript: Transcript) -> None:
        self.lines.clear()
        lines = group_lines(transcript.words)
        for line in lines:
            item = QListWidgetItem(f"{format_time(line.start_us)}    {line.text}")
            item.setData(Qt.ItemDataRole.UserRole, line.start_us)
            self.lines.addItem(item)
        self.stack.setCurrentIndex(1)
        if transcript.is_empty:
            self.status.setText("No se oyó nada que transcribir")
        else:
            self.status.setText(f"{len(lines)} frases · {format_time(transcript.duration_us)} "
                                f"· {transcript.model}")

    # --- Puntos importantes ---------------------------------------------------------

    def start_extraction(self) -> None:
        if self.transcript is None or self.transcript.is_empty:
            return
        self.cancel()
        self._job_id += 1
        job_id = self._job_id
        cancel = threading.Event()
        self._job_cancel = cancel
        self._cancelled_text = "Extracción cancelada"
        lines = group_lines(self.transcript.words)
        config = LLMConfig.from_env()
        signals = self._signals
        self.progress.setValue(0)
        self.status.setText("Conectando con LM Studio…")
        self._set_busy(True)

        def work(_app_cancel: threading.Event) -> list[Point]:
            # Al cerrar la ventana se activa ``cancel`` (closeEvent).
            return extract_points(lines, config, cancel, on_progress=signals.progress.emit,
                                  on_status=signals.status.emit)

        self._tasks.submit(work,
                           lambda result: self._extracted(job_id, result, config.model),
                           lambda exc: self._extraction_failed(job_id, exc))

    def _extracted(self, job_id: int, points: list[Point], llm_model: str) -> None:
        if job_id != self._job_id:
            return
        self.points_found = points
        self._set_busy(False)
        self.show_points(points)
        if self._path is not None and self.place is not None and self.transcript is not None:
            if not save_points(self.place, self._path, self.transcript, self._language,
                               points, llm_model):
                self.status.setText(self.status.text() + " · no se pudieron guardar")

    def _extraction_failed(self, job_id: int, exc: Exception) -> None:
        if job_id != self._job_id:
            return
        self._set_busy(False)
        if isinstance(exc, LLMCancelled):
            self.status.setText("Extracción cancelada")
            return
        self.status.setText("No se pudieron extraer los puntos")
        message = str(exc) if isinstance(exc, LLMError) else f"Error inesperado: {exc}"
        QMessageBox.warning(self, "No se pudieron extraer los puntos", message)

    def show_points(self, points: list[Point], saved_before: bool = False) -> None:
        self.points.show_points(points, "No se encontraron puntos importantes en la reunión.")
        when = " (guardados)" if saved_before else ""
        if points:
            self.status.setText(f"{len(points)} puntos importantes{when} · clic en uno para escucharlo")
        else:
            self.status.setText(f"No se encontraron puntos importantes{when}")
        self.tabs.setCurrentWidget(self.points)

    def _play_item(self, item: QListWidgetItem) -> None:
        start_us = item.data(Qt.ItemDataRole.UserRole)
        if start_us is not None:
            self.player.play_from(int(start_us))

    def export(self) -> None:
        if self.points_found is None or self.transcript is None or self._path is None:
            return
        place = self.place or MeetingPlace.for_recording(self._path.parent, self._path)
        suggested = place.points_files[0]
        name, chosen = QFileDialog.getSaveFileName(self, "Exportar puntos", str(suggested),
                                                   EXPORT_FILTERS)
        if not name:
            return
        target = export_target(name, chosen)
        try:
            export_points(target, meeting_info(self._path, self.transcript), self.points_found)
        except OSError as exc:
            QMessageBox.warning(self, "No se pudo exportar", f"No se pudo guardar {target}:\n{exc}")
            return
        self.status.setText(f"Puntos exportados a {target.name}")

    def cancel(self) -> None:
        if self._job_cancel is not None:
            self._job_cancel.set()
            self._job_cancel = None
        self._job_id += 1  # se ignora lo que llegue del trabajo anterior
        if self.cancel_button.isEnabled():
            self.status.setText(self._cancelled_text)
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        self.language.setEnabled(not busy)
        has_text = self.transcript is not None and not self.transcript.is_empty
        self.extract_button.setEnabled(not busy and has_text)
        self.export_button.setEnabled(not busy and self.points_found is not None)
        self.extract_button.setText("Extraer de nuevo" if self.points_found is not None else "Extraer puntos")

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._job_cancel is not None:
            self._job_cancel.set()
        self._tasks.shutdown()
        self.player.pause()
        super().closeEvent(event)
