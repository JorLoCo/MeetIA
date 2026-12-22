"""Ventana principal: abrir una grabación, transcribirla, ver las frases y sus puntos importantes."""

from __future__ import annotations

import dataclasses
import html
import threading
from datetime import timedelta
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from meetia.ai.extract import CATEGORIES, Point, extract_points
from meetia.ai.lmstudio import LLMCancelled, LLMConfig, LLMError
from meetia.core.transcript import (
    Line,
    Transcript,
    format_time,
    group_lines,
    line_at,
    line_doubts,
    replace_line,
)
from meetia.media.parts import end_time, meeting_parts, sort_parts, start_time
from meetia.media.tools import FFmpegTools, ToolCancelled
from meetia.media.transcribe import (
    AUDIO_VIDEO_EXTENSIONS,
    LANGUAGES,
    TranscriptionError,
    WhisperConfig,
    transcribe_file,
)
from meetia.export import EXPORT_FILTERS, export_points, export_target, meeting_info
from meetia.settings import (
    doubt_percent,
    last_destination,
    remember_destination,
    remember_doubt_percent,
)
from meetia.store import (
    MEETING_SUFFIX,
    MeetingPlace,
    clean_name,
    free_place,
    is_taken,
    load_points,
    meeting_source,
    recycle_files,
    save_corrected_transcript,
    save_points,
)
from meetia.ui.cards import PointsView
from meetia.ui.editors import DELETE, NEXT, LineEditor, PointEditor, set_primary
from meetia.ui.player import PlayerBar
from meetia.ui.status import StatusLabel
from meetia.ui.tasks import BackgroundTasks
from meetia.ui.transcript_view import DOUBTS_ROLE, LineDelegate

STYLE = """
QMainWindow { background: #f6f7fb; }
#title { font-size: 20px; font-weight: 600; color: #2b2d42; }
#hint { font-size: 15px; color: #6c7086; }
#status { color: #4a4e69; }
QPushButton { padding: 5px 13px; border: 1px solid #c3c9de; border-radius: 6px;
              background: white; color: #2b2d42; }
QPushButton:hover { background: #eef1fb; }
QPushButton:pressed { background: #d5dcf5; }
QPushButton:focus { border: 2px solid #4361ee; padding: 4px 12px; }
QPushButton[primary="true"] { background: #4361ee; border-color: #4361ee; color: white; }
QPushButton[primary="true"]:hover { background: #3a56d4; }
QPushButton[primary="true"]:pressed { background: #2c43ab; }
QPushButton[primary="true"]:focus { border-color: #1b2a70; }
QPushButton#cancel { border-color: #c9284f; color: #c9284f; }
QPushButton:disabled, QPushButton[primary="true"]:disabled {
              background: #f0f1f6; border-color: #e0e3ee; color: #8a8fa8; }
#position { color: #4a4e69; }
#hintSmall { color: #6c7086; }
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
LABELS = {c.key: c.label for c in CATEGORIES}
EDIT_LINE = "Corregir la frase…"
TIME_GAP = "    "  # entre el minuto y el texto de cada frase
UNDO_LIMIT = 100  # correcciones que se pueden deshacer
OPEN_HINT = "Arrastra aquí una grabación de la reunión\no pulsa «Abrir grabación…»"
LINES_HELP ="Clic para escuchar · doble clic, Enter o F2 para corregir"
NO_POINTS_YET ="Pulsa «Extraer puntos» para buscar los puntos importantes de la reunión."


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def _minutes(gap: timedelta) -> str:
    seconds = round(gap.total_seconds())
    if seconds < 60:
        return f"{seconds} s"
    return f"{seconds // 60} min" + (f" {seconds % 60} s" if seconds % 60 else "")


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
        self._parts: list[Path] = []  # la grabación: sus partes en orden (una, si no está partida)
        self.destination: Path | None = None  # carpeta con todo lo de la reunión abierta
        self.place: MeetingPlace | None = None  # sus archivos en esa carpeta
        self._language = "es"  # con el que se transcribió: parte de la clave de la reunión guardada
        self.transcript: Transcript | None = None
        self._transcript_lines: list[Line] = []  # las frases que se muestran, en orden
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
        self.language.setToolTip("Idioma con que se transcribe la próxima grabación que abras")
        self.language.setAccessibleName("Idioma de la grabación")
        self.language.activated.connect(self._language_chosen)
        top = QHBoxLayout()
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(QLabel("Idioma:"))
        top.addWidget(self.language)
        top.addWidget(self.open_button)
        top.addWidget(self.extract_button)
        top.addWidget(self.export_button)
        self.undo_button = QPushButton("Deshacer")
        self.undo_button.clicked.connect(self.undo)
        top.addWidget(self.undo_button)
        self._undo: list[tuple[Transcript | None, list[Point] | None, str]] = []
        self._update_undo()
        QShortcut(QKeySequence.StandardKey.Undo, self, self.undo)

        self.status = StatusLabel()
        self.status.setObjectName("status")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName("Avance")
        self.cancel_button = QPushButton("Cancelar")
        self.cancel_button.setObjectName("cancel")
        self.cancel_button.clicked.connect(self.cancel)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.progress, 1)
        status_row.addWidget(self.cancel_button)
        self.hint = QLabel()  # lo que se ve mientras no hay transcripción
        self._set_busy(False)

        self.hint.setObjectName("hint")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setWordWrap(True)
        self.lines = QListWidget()
        self.lines.setAccessibleName("Frases de la transcripción")
        self.lines.setWordWrap(True)
        self.lines.setToolTip(LINES_HELP)
        self.lines.itemClicked.connect(self._play_item)
        # Doble clic o Enter (y F2) abren el editor de la frase.
        self.lines.itemActivated.connect(
            lambda item: self._later(lambda row=self.lines.row(item): self.edit_line(row)))
        QShortcut(QKeySequence(Qt.Key.Key_F2), self.lines,
                  lambda: self._later(lambda: self.edit_line(self.lines.currentRow())),
                  context=Qt.ShortcutContext.WidgetShortcut)
        self.lines.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.lines.customContextMenuRequested.connect(self._line_menu)
        self.lines.setItemDelegate(LineDelegate(self.lines))
        self.lines.setResizeMode(QListView.ResizeMode.Adjust)  # vuelve a ajustar al cambiar el ancho
        self.doubt = QSpinBox()
        self.doubt.setAccessibleName("Confianza por debajo de la cual una palabra es dudosa")
        self.doubt.setRange(0, 100)
        self.doubt.setSingleStep(5)
        self.doubt.setSuffix(" %")
        self.doubt.setSpecialValueText("no subrayar")
        self.doubt.setValue(doubt_percent())
        self.doubt.setToolTip("Las palabras que Whisper reconoció con menos confianza que esta "
                              "se subrayan en rojo en la transcripción")
        self.doubt.valueChanged.connect(self._doubt_changed)
        doubt_label = QLabel("Palabras dudosas: confianza menor a")
        doubt_label.setToolTip(self.doubt.toolTip())
        doubt_label.setObjectName("hintSmall")
        self.review_button = QPushButton("Revisar dudosas")
        self.review_button.setToolTip("Corrige una tras otra las frases con palabras dudosas, "
                                      "desde la frase marcada")
        self.review_button.clicked.connect(self.review_doubts)
        self.review_button.setEnabled(False)
        doubt_row = QHBoxLayout()
        doubt_row.setContentsMargins(0, 6, 0, 0)
        doubt_row.addStretch(1)
        doubt_row.addWidget(doubt_label)
        doubt_row.addWidget(self.doubt)
        doubt_row.addWidget(self.review_button)
        self.transcript_tab = QWidget()
        transcript_layout = QVBoxLayout(self.transcript_tab)
        transcript_layout.setContentsMargins(0, 0, 0, 0)
        transcript_layout.addWidget(self.lines, 1)
        transcript_layout.addLayout(doubt_row)
        self.points = PointsView()
        self.points.play_requested.connect(self.play_point)
        self.points.edit_requested.connect(self.edit_point)
        self.points.move_requested.connect(self.move_point)
        self.points.delete_requested.connect(self.delete_point)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.transcript_tab, "Transcripción")
        self.tabs.addTab(self.points, "Puntos")
        self.stack = QStackedWidget()
        self.stack.addWidget(self.hint)
        self.stack.addWidget(self.tabs)

        layout = QVBoxLayout()
        layout.setContentsMargins(16, 12, 16, 16)
        layout.addLayout(top)
        layout.addLayout(status_row)
        layout.addWidget(self.stack, 1)
        self.player = PlayerBar()
        layout.addWidget(self.player)
        space = QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._space)
        space.setAutoRepeat(False)
        # Solo reciben el foco con Tab: después de un clic, Espacio sigue siendo reproducir o pausar.
        for control in (self.language, self.open_button, self.extract_button, self.export_button,
                        self.undo_button, self.cancel_button, self.review_button,
                        self.player.play_button):
            control.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)

        self._signals = _Progress(self)
        self._signals.progress.connect(lambda f: self.progress.setValue(round(f * 1000)))
        self._signals.status.connect(self.status.setText)

    # --- Teclado --------------------------------------------------------------------

    def _space(self) -> None:
        """Espacio pulsa el control que tiene el foco; si no es un botón ni una lista
        desplegable, reproduce o pausa."""
        focused = self.focusWidget()
        if isinstance(focused, QAbstractButton) and focused.isEnabled():
            focused.click()
        elif isinstance(focused, QComboBox) and focused.isEnabled():
            focused.showPopup()
        else:
            self.player.toggle()

    def _focus_content(self) -> None:
        """Lleva el foco a lo que se está viendo, para que no quede en un botón cualquiera
        cuando el que lo tenía se desactiva."""
        if self.stack.currentIndex() == 0:
            self.player.slider.setFocus()
        elif self.tabs.currentWidget() is self.points:
            self.points.setFocus()
        else:
            self.lines.setFocus()

    # --- Abrir --------------------------------------------------------------------

    def choose_file(self) -> None:
        patterns = " ".join(f"*{ext}" for ext in AUDIO_VIDEO_EXTENSIONS)
        filters = (f"Audio, video o reunión de MeetIA ({patterns} *{MEETING_SUFFIX});;"
                   f"Reunión de MeetIA (*{MEETING_SUFFIX});;Todos (*.*)")
        names, _ = QFileDialog.getOpenFileNames(
            self, "Abrir grabación (varias partes de una misma reunión: elígelas juntas)", "", filters)
        if names:
            self.open_paths([Path(n) for n in names])

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.open_paths(paths)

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

    def resolve_place(self, place: MeetingPlace, parts: list[Path]) -> MeetingPlace | None:
        """El lugar definitivo de la reunión, preguntando si su nombre ya lo usa otra."""
        while is_taken(place, parts):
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
                                            text=free_place(place, parts).name)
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
        if self.cancel_button.isEnabled():  # antes de tocar el idioma, que es de la actual
            if not self.ask_abandon():
                return
            self.cancel()
        index = self.language.findData(language)
        if index >= 0:
            self.language.setCurrentIndex(index)
        self.open_parts(parts, place=MeetingPlace.of_meeting_file(file))

    def open_paths(self, paths: list[Path]) -> None:
        """Lo elegido en el diálogo o arrastrado: una reunión guardada, una grabación o varias
        partes de una misma grabación (se ordenan por hora de inicio)."""
        meetings = [p for p in paths if p.suffix.lower() == MEETING_SUFFIX]
        if meetings:
            self.open_meeting(meetings[0])
        elif len(paths) == 1:
            self.open_path(paths[0])
        else:
            missing = [p for p in paths if not p.is_file()]
            if missing:
                QMessageBox.warning(self, "No se encontró", "No existe el archivo:\n"
                                    + "\n".join(str(p) for p in missing))
                return
            self.open_parts(sort_parts(paths))

    def open_path(self, path: Path, destination: Path | None = None, *,
                  place: MeetingPlace | None = None) -> None:
        """Abre una grabación; sin ``destination`` ni ``place``, pregunta en qué carpeta guardar
        los resultados."""
        if path.suffix.lower() == MEETING_SUFFIX:
            self.open_meeting(path)
            return
        parts = [path]
        if place is None and path.is_file():
            whole = meeting_parts(path, AUDIO_VIDEO_EXTENSIONS)
            if len(whole) > 1 and self.ask_join(path, whole):
                parts = whole
        self.open_parts(parts, destination, place=place)

    def ask_join(self, path: Path, whole: list[Path]) -> bool:
        """Si abrir la reunión completa (``whole``, con ``path`` entre sus partes) en lugar de
        solo ``path``; nunca se unen sin preguntar."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("¿Es una reunión partida?")
        box.setText(f"«{path.name}» parece ser una parte de una reunión grabada en "
                    f"{len(whole)} archivos, uno justo después del otro:")
        lines = []
        for number, part in enumerate(whole):
            when = f"empezó {start_time(part):%H:%M}"
            if number:
                gap = max(start_time(part) - end_time(whole[number - 1]), timedelta(0))
                when += f", {_minutes(gap)} después de terminar la anterior"
            lines.append(f"• {part.name} ({when})" + ("  ← la que abriste" if part == path else ""))
        box.setInformativeText("\n".join(lines) + "\n\n¿Abrir la reunión completa como una sola?")
        join = box.addButton("Unirlas", QMessageBox.ButtonRole.AcceptRole)
        only = box.addButton("Solo esta", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(join)
        box.setEscapeButton(only)
        box.exec()
        return box.clickedButton() is join

    @staticmethod
    def _more_parts(parts: list[Path]) -> str:
        return f" (y {len(parts) - 1} parte{'s' if len(parts) > 2 else ''} más)" if len(parts) > 1 else ""

    def ask_abandon(self) -> bool:
        """Si cancelar el trabajo en curso para abrir otra grabación."""
        job = "transcripción" if self.transcript is None else "extracción de puntos"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(f"Hay una {job} en curso")
        box.setText(f"La {job} de «{self._parts[0].name}» no ha terminado.")
        box.setInformativeText("Si abres otra grabación, se cancela y se pierde lo avanzado.")
        leave = box.addButton("Cancelarla y abrir la otra", QMessageBox.ButtonRole.DestructiveRole)
        stay = box.addButton("Seguir con la actual", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(stay)
        box.setEscapeButton(stay)
        box.exec()
        return box.clickedButton() is leave

    def open_parts(self, parts: list[Path], destination: Path | None = None, *,
                   place: MeetingPlace | None = None) -> None:
        """Abre una grabación (sus partes, en orden) como una sola reunión."""
        if self._tools is None:
            QMessageBox.warning(self, "FFmpeg no disponible", "Sin FFmpeg no se puede leer el audio.")
            return
        missing = [p for p in parts if not p.is_file()]
        if missing:
            QMessageBox.warning(self, "No se encontró", f"No existe el archivo:\n{missing[0]}")
            return
        if self.cancel_button.isEnabled() and not self.ask_abandon():
            return
        if place is None:
            if destination is None:
                destination = self.ask_destination(parts[0])
                if destination is None:
                    return
            place = self.resolve_place(MeetingPlace.for_recording(destination, parts), parts)
            if place is None:
                return
        self.cancel()
        self._parts = list(parts)
        self.place = place
        self.destination = place.folder
        self.transcript = None
        self._transcript_lines = []
        self.points_found = None
        self._forget_corrections()
        self.lines.clear()
        self.review_button.setText("Revisar dudosas")
        self.review_button.setEnabled(False)
        self.points.show_points([], NO_POINTS_YET)
        self.tabs.setCurrentWidget(self.transcript_tab)
        self.stack.setCurrentIndex(0)
        self.setWindowTitle(f"MeetIA — {parts[0].name}{self._more_parts(parts)}")
        self.player.set_parts(parts)
        self._start_transcription(self._parts)

    def _language_chosen(self) -> None:
        """Con una reunión abierta, avisa de que el idioma elegido no la cambia."""
        if self.transcript is not None and (self.language.currentData() or "auto") != self._language:
            self.status.setText(f"Idioma «{self.language.currentText()}»: se usará en la próxima grabación "
                                "que abras; esta no cambia")

    # --- Transcribir --------------------------------------------------------------

    def _start_transcription(self, parts: list[Path]) -> None:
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
        self.hint.setText(f"Transcribiendo «{parts[0].name}»{self._more_parts(parts)}\n"
                          "Mientras tanto, puedes escucharla abajo")
        self._set_busy(True)

        def work(app_cancel: threading.Event) -> Transcript:
            def check() -> None:
                if app_cancel.is_set():
                    cancel.set()
            check()
            return transcribe_file(ffmpeg, parts, config, cancel,
                                   on_progress=lambda f: (check(), signals.progress.emit(f)),
                                   on_status=signals.status.emit, place=place)

        self._tasks.submit(work,
                           lambda result: self._transcribed(job_id, result),
                           lambda exc: self._failed(job_id, exc))

    def _transcribed(self, job_id: int, transcript: Transcript) -> None:
        if job_id != self._job_id:
            return
        self.transcript = transcript
        self.player.set_part_durations(transcript.part_durations_us)
        self.show_transcript(transcript)
        if self._parts and self.place is not None and not transcript.is_empty:
            saved = load_points(self.place, self._parts, transcript.model, self._language)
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
        self._transcript_lines = lines
        for line in lines:
            item = QListWidgetItem(f"{format_time(line.start_us)}{TIME_GAP}{line.text}")
            item.setData(Qt.ItemDataRole.UserRole, line.start_us)
            self.lines.addItem(item)
        self._mark_doubts()
        self.stack.setCurrentIndex(1)
        if transcript.is_empty:
            self.status.setText("No se oyó nada que transcribir")
        else:
            parts = f" · {len(self._parts)} partes" if len(self._parts) > 1 else ""
            self.status.setText(f"{len(lines)} frases · {format_time(transcript.duration_us)}{parts} "
                                f"· {transcript.model}")

    def _line_doubts(self) -> list[list[tuple[int, int]]]:
        """Dónde están las palabras dudosas de cada frase, con el umbral elegido."""
        if self.transcript is None:
            return []
        return line_doubts(self.transcript.words, self.doubt.value() / 100)

    def _doubtful_words(self, index: int) -> list[str]:
        doubts = self._line_doubts()
        if not 0 <= index < len(doubts):
            return []
        text = self._transcript_lines[index].text
        return [text[a:b] for a, b in doubts[index]]

    def _next_doubtful(self, after: int) -> int | None:
        """La primera frase después de ``after`` con alguna palabra dudosa."""
        return next((i for i, ranges in enumerate(self._line_doubts()) if i > after and ranges), None)

    def _mark_doubts(self) -> None:
        """Subraya en cada frase las palabras con menos confianza que la elegida (las
        transcripciones guardadas sin confianza se ven sin subrayar)."""
        if self.transcript is None:
            return
        doubts = self._line_doubts()
        for row, (line, ranges) in enumerate(zip(self._transcript_lines, doubts)):
            item = self.lines.item(row)
            offset = len(format_time(line.start_us) + TIME_GAP)
            item.setData(DOUBTS_ROLE, [(offset + a, offset + b) for a, b in ranges])
            words = ", ".join(f"«{line.text[a:b]}»" for a, b in ranges)
            # Sin dudosas, la ayuda general de la lista.
            item.setData(Qt.ItemDataRole.ToolTipRole, f"{LINES_HELP}\nDudosas: {words}" if ranges else None)
        count = sum(1 for ranges in doubts if ranges)
        self.review_button.setText(f"Revisar dudosas ({count})")
        self.review_button.setEnabled(count > 0)

    def review_doubts(self) -> None:
        """Corrige, una tras otra, las frases con palabras dudosas desde la marcada."""
        current = self.lines.currentRow()
        start = current if self._doubtful_words(current) else self._next_doubtful(current)
        if start is None:
            start = self._next_doubtful(-1)  # desde el principio
        if start is None:
            self.status.setText("No hay palabras dudosas con la confianza elegida")
            return
        self.edit_line(start)

    def _doubt_changed(self, percent: int) -> None:
        remember_doubt_percent(percent)
        self._mark_doubts()
        self.lines.viewport().update()

    def _line_menu(self, pos) -> None:
        item = self.lines.itemAt(pos)
        if item is None:
            return
        row = self.lines.row(item)
        menu = QMenu(self.lines)
        menu.addAction(EDIT_LINE, lambda: self._later(lambda: self.edit_line(row)))
        menu.exec(self.lines.viewport().mapToGlobal(pos))
        menu.deleteLater()

    @staticmethod
    def _later(action) -> None:
        """Corregir vuelve a llenar la lista: no se hace mientras la lista atiende un clic."""
        QTimer.singleShot(0, action)

    def edit_line(self, index: int) -> None:
        """Abre la frase en el editor; con «Guardar y siguiente dudosa», sigue con la
        siguiente frase con palabras dudosas hasta que se cierre."""
        while self.transcript is not None and 0 <= index < len(self._transcript_lines):
            line = self._transcript_lines[index]
            self.lines.setCurrentRow(index)
            self.lines.scrollToItem(self.lines.item(index), QAbstractItemView.ScrollHint.PositionAtCenter)
            dialog = LineEditor(line.start_us, line.text, self._doubtful_words(index),
                                self.player.play_from, self._next_doubtful(index) is not None, self)
            code = dialog.exec()
            if code not in (QDialog.DialogCode.Accepted, NEXT):
                return
            # Guardar la da por revisada: también sin cambios, si tenía palabras dudosas.
            if dialog.text and (dialog.text != line.text or self._doubtful_words(index)):
                self._correct_line(index, dialog.text)
            if code != NEXT:
                return
            following = self._next_doubtful(index)
            if following is None:
                self.status.setText("No quedan frases con palabras dudosas")
                return
            index = following

    def _correct_line(self, index: int, text: str) -> None:
        """Cambia el texto de una frase y lo guarda en el .meetia y en la transcripción en
        texto; los puntos ya extraídos se conservan."""
        assert self.transcript is not None
        self._remember("Frase corregida")
        self.transcript = replace_line(self.transcript, index, text, reviewed=True)
        self._refresh_transcript(index)
        self.status.setText("Frase corregida · Ctrl+Z lo deshace")
        if not self._save_transcript():
            self.status.setText("Frase corregida · no se pudo guardar")

    def _refresh_transcript(self, row: int) -> None:
        """Vuelve a mostrar la transcripción sin perder por dónde iba la lista."""
        assert self.transcript is not None
        scroll = self.lines.verticalScrollBar().value()
        self.show_transcript(self.transcript)
        self.lines.setCurrentRow(min(max(row, 0), self.lines.count() - 1))
        self.lines.verticalScrollBar().setValue(scroll)
        for point_row in self.points.rows:  # lo que dicen al pasar el ratón
            point_row.setToolTip(self._point_tooltip(point_row.point.start_us))

    def _save_transcript(self) -> bool:
        if not self._parts or self.place is None or self.transcript is None:
            return True
        return save_corrected_transcript(self.place, self._parts, self.transcript, self._language)

    # --- Deshacer -------------------------------------------------------------------

    def _remember(self, description: str) -> None:
        """Guarda cómo estaba la reunión antes de una corrección, para poder deshacerla."""
        self._undo.append((self.transcript, self.points_found, description))
        del self._undo[:-UNDO_LIMIT]
        self._update_undo()

    def _forget_corrections(self) -> None:
        self._undo.clear()
        self._update_undo()

    def _update_undo(self) -> None:
        self.undo_button.setEnabled(bool(self._undo))
        self.undo_button.setToolTip(f"Deshacer: {_lower_first(self._undo[-1][2])} (Ctrl+Z)" if self._undo
                                    else "No hay correcciones que deshacer")

    def undo(self) -> None:
        """Vuelve atrás la última corrección de un punto o una frase y la guarda así."""
        if not self._undo:
            return
        transcript, points, description = self._undo.pop()
        self._update_undo()
        tab = self.tabs.currentIndex()
        transcript_changed = transcript is not self.transcript
        self.transcript = transcript
        self.points_found = points
        saved = True
        if transcript_changed and transcript is not None:
            self._refresh_transcript(self.lines.currentRow())
            saved = self._save_transcript()
        if points is not None:
            scroll = self.points.verticalScrollBar().value()
            self.show_points(points)
            QTimer.singleShot(0, lambda: self.points.verticalScrollBar().setValue(scroll))
            if self._parts and self.place is not None and transcript is not None:
                saved = save_points(self.place, self._parts, transcript, self._language,
                                    points, None) and saved
        self.tabs.setCurrentIndex(tab)
        self.status.setText(f"Deshecho: {_lower_first(description)}" + ("" if saved else " · no se pudo guardar"))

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
        replaced = self.points_found is not None
        if replaced:  # «Extraer de nuevo»: los puntos de antes, con sus correcciones, se recuperan
            self._remember("Extracción nueva")
        else:
            self._forget_corrections()  # antes no había puntos a los que volver
        self.points_found = points
        self._set_busy(False)
        self.show_points(points)
        if replaced:
            found = f"{len(points)} puntos nuevos" if points else "No se encontraron puntos importantes"
            self.status.setText(f"{found} · Ctrl+Z recupera los de antes")
        if self._parts and self.place is not None and self.transcript is not None:
            if not save_points(self.place, self._parts, self.transcript, self._language,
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
        for row in self.points.rows:
            row.setToolTip(self._point_tooltip(row.point.start_us))
        when = " (guardados)" if saved_before else ""
        if points:
            self.status.setText(f"{len(points)} puntos importantes{when} · clic en uno para escucharlo")
        else:
            self.status.setText(f"No se encontraron puntos importantes{when}")
        self.tabs.setCurrentWidget(self.points)

    # --- Corregir los puntos --------------------------------------------------------

    def _index_of(self, point: Point) -> int | None:
        """Dónde está ``point`` en los puntos (el mismo objeto: dos puntos pueden ser iguales)."""
        return next((i for i, p in enumerate(self.points_found or []) if p is point), None)

    def edit_point(self, point: Point) -> None:
        index = self._index_of(point)
        if index is None:
            return
        dialog = PointEditor(point, self.player.play_from, self)
        code = dialog.exec()
        if code == DELETE:
            self._change_point(index, None, "Punto borrado")
        elif code == QDialog.DialogCode.Accepted and dialog.edited() != point:
            self._change_point(index, dialog.edited(), "Punto corregido")

    def move_point(self, point: Point, category: str) -> None:
        index = self._index_of(point)
        if index is not None and category != point.category and category in LABELS:
            self._change_point(index, dataclasses.replace(point, category=category),
                               f"Punto pasado a «{LABELS[category]}»")

    def delete_point(self, point: Point) -> None:
        index = self._index_of(point)
        if index is None:
            return
        self._change_point(index, None, "Punto borrado")

    def _change_point(self, index: int, new: Point | None, message: str) -> None:
        """Cambia (o, con None, borra) un punto, lo muestra y lo guarda en el .meetia y en los
        puntos en Markdown y HTML, sin perder por dónde iba la lista."""
        assert self.points_found is not None
        self._remember(message)
        message += " · Ctrl+Z lo deshace"
        points = list(self.points_found)
        if new is None:
            del points[index]
        else:
            points[index] = new
        self.points_found = points
        scroll = self.points.verticalScrollBar().value()
        self.show_points(points)
        QTimer.singleShot(0, lambda: self.points.verticalScrollBar().setValue(scroll))
        self.status.setText(message)
        if self._parts and self.place is not None and self.transcript is not None:
            if not save_points(self.place, self._parts, self.transcript, self._language, points, None):
                self.status.setText(f"{message} · no se pudo guardar")

    def play_point(self, start_us: int) -> None:
        """Clic en un punto: lo reproduce, dice qué se decía en la transcripción en ese minuto
        y deja marcada esa frase en la pestaña «Transcripción»."""
        self.player.play_from(start_us)
        index = line_at(self._transcript_lines, start_us)
        if index is None:
            return
        line = self._transcript_lines[index]
        item = self.lines.item(index)
        self.lines.setCurrentItem(item)
        self.lines.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
        text = line.text if len(line.text) <= 110 else line.text[:110].rsplit(" ", 1)[0] + "…"
        self.status.setText(f"Reproduciendo desde {format_time(start_us)} · en la transcripción, "
                            f"{format_time(line.start_us)}: «{text}»")

    def _point_tooltip(self, start_us: int) -> str:
        """Lo que se dijo en la transcripción alrededor del minuto del punto."""
        tip = (f"<b>Clic para escuchar desde {format_time(start_us)}</b><br>"
               "Doble clic para corregirlo · clic derecho para más opciones<br>"
               "Con el teclado: Enter para escuchar, F2 para corregir")
        index = line_at(self._transcript_lines, start_us)
        if index is None:
            return tip
        nearby = self._transcript_lines[index:index + 2]
        said = "<br>".join(f"<b>{format_time(line.start_us)}</b>&nbsp;&nbsp;{html.escape(line.text)}"
                           for line in nearby)
        return f"<qt>{tip}<br><br>En la transcripción:<br>{said}</qt>"

    def _play_item(self, item: QListWidgetItem) -> None:
        start_us = item.data(Qt.ItemDataRole.UserRole)
        if start_us is not None:
            self.player.play_from(int(start_us))

    def export(self) -> None:
        if self.points_found is None or self.transcript is None or not self._parts:
            return
        place = self.place or MeetingPlace.for_recording(self._parts[0].parent, self._parts)
        suggested = place.points_files[0]
        name, chosen = QFileDialog.getSaveFileName(self, "Exportar puntos", str(suggested),
                                                   EXPORT_FILTERS)
        if not name:
            return
        target = export_target(name, chosen)
        try:
            export_points(target, meeting_info(self._parts[0], self.transcript), self.points_found)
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
        # Al empezar y al terminar un trabajo cambian los botones disponibles.
        if isinstance(self.focusWidget(), (QAbstractButton, QComboBox)):
            self._focus_content()
        if not busy:
            self.hint.setText(OPEN_HINT)
        self.progress.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        self.language.setEnabled(not busy)
        has_text = self.transcript is not None and not self.transcript.is_empty
        self.extract_button.setEnabled(not busy and has_text)
        self.export_button.setEnabled(not busy and self.points_found is not None)
        self.extract_button.setText("Extraer de nuevo" if self.points_found is not None else "Extraer puntos")
        # Destacado, solo el botón del paso que sigue.
        following = (None if busy else self.open_button if not has_text
                     else self.extract_button if self.points_found is None else self.export_button)
        for button in (self.open_button, self.extract_button, self.export_button):
            set_primary(button, button is following)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._job_cancel is not None:
            self._job_cancel.set()
        self._tasks.shutdown()
        self.player.pause()
        super().closeEvent(event)
