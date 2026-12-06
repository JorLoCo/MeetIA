"""Transcripción local de grabaciones con faster-whisper (adaptado de PromptCut).

El audio se extrae con FFmpeg (16 kHz mono, float32). En una GPU NVIDIA se usa
``large-v3-turbo``; si la GPU falla (sin CUDA, sin memoria), se repite en CPU
con ``small``. El modelo se libera al acabar para devolver la VRAM a LM Studio.

Cada transcripción se guarda en ``Documentos\\MeetIA\\transcripciones`` con el
nombre de la grabación delante, para saber de cuál es. No caducan: una reunión
se puede volver a abrir semanas después sin transcribirla otra vez.
"""

from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from meetia.core.transcript import US_PER_SECOND, Transcript, Word
from meetia.media.tools import ToolCancelled, run_tool

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
# Una reunión larga (2-3 h) tarda más en extraerse que un clip.
DECODE_TIMEOUT_S = 1800
STORE_VERSION = 1
LANGUAGES = {"es": "Español", "auto": "Automático", "en": "Inglés"}
AUDIO_VIDEO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma",
                          ".mp4", ".mkv", ".mov", ".webm", ".avi")


class TranscriptionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class WhisperConfig:
    device: str = "auto"  # auto | cuda | cpu
    gpu_model: str = "large-v3-turbo"
    cpu_model: str = "small"
    language: str = "es"  # clave de LANGUAGES o código ISO de Whisper

    @classmethod
    def from_env(cls, language: str = "es") -> WhisperConfig:
        return cls(
            device=os.environ.get("MEETIA_WHISPER_DEVICE", "auto"),
            gpu_model=os.environ.get("MEETIA_WHISPER_GPU_MODEL", "large-v3-turbo"),
            cpu_model=os.environ.get("MEETIA_WHISPER_CPU_MODEL", "small"),
            language=language,
        )


def data_dir() -> Path:
    """Carpeta de datos de MeetIA (``MEETIA_DATA`` o ``Documentos\\MeetIA``)."""
    override = os.environ.get("MEETIA_DATA")
    return Path(override) if override else Path.home() / "Documents" / "MeetIA"


def transcripts_dir() -> Path:
    return data_dir() / "transcripciones"


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


_dll_lock = threading.Lock()
_dll_ready = False


def _expose_cuda_dlls() -> None:
    """CTranslate2 carga cuBLAS/cuDNN con la búsqueda estándar de Windows, que no
    mira ``os.add_dll_directory``: los paquetes ``nvidia-*`` se añaden al PATH."""
    global _dll_ready
    with _dll_lock:
        if _dll_ready:
            return
        site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
        dirs = [d for d in glob.glob(str(site / "*" / "bin")) if os.path.isdir(d)]
        if dirs:
            os.environ["PATH"] = os.pathsep.join([*dirs, os.environ.get("PATH", "")])
        _dll_ready = True


def _cuda_device_count() -> int:
    import ctranslate2
    return ctranslate2.get_cuda_device_count()


def decode_audio(ffmpeg: str, path: Path, cancel: threading.Event | None = None):
    """Primer flujo de audio a 16 kHz mono float32."""
    import numpy as np

    args = [
        ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error",
        "-i", str(path.resolve()), "-map", "0:a:0", "-vn",
        "-af", "aresample=async=1:first_pts=0",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ]
    try:
        output = run_tool(args, DECODE_TIMEOUT_S, cancel)
    except subprocess.TimeoutExpired as exc:
        raise TranscriptionError("FFmpeg tardó demasiado en extraer el audio") from exc
    except OSError as exc:
        raise TranscriptionError(f"No se pudo ejecutar FFmpeg: {exc}") from exc
    if output.returncode != 0:
        detail = output.stderr.decode("utf-8", "replace").strip()
        if "matches no streams" in detail:
            raise TranscriptionError("El archivo no tiene audio")
        raise TranscriptionError(f"No se pudo extraer el audio: {detail or 'sin detalles'}")
    return np.frombuffer(output.stdout, dtype=np.float32)


def _stored_file(path: Path, model: str, language: str) -> Path:
    stat = path.stat()
    raw = f"{STORE_VERSION}|{os.path.normcase(str(path.resolve()))}|{stat.st_size}|{stat.st_mtime_ns}|{model}|{language}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    stem = re.sub(r"[^\w\- ]+", "", path.stem).strip()[:60] or "grabacion"
    return transcripts_dir() / f"{stem}-{digest}.json"


def load_stored(path: Path, models: list[str], language: str) -> Transcript | None:
    for model in models:
        file = _stored_file(path, model, language)
        try:
            return Transcript.from_dict(json.loads(file.read_text(encoding="utf-8")))
        except FileNotFoundError:
            continue
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("Transcripción guardada ilegible: %s", file)
    return None


def _store(path: Path, transcript: Transcript, language: str) -> None:
    target = _stored_file(path, transcript.model, language)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        data = {"source": str(path.resolve()), **transcript.to_dict()}
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, target)
    except OSError:
        log.warning("No se pudo guardar la transcripción", exc_info=True)


def _run_whisper(audio, model_name: str, device: str, language: str, duration_s: float,
                 cancel: threading.Event, on_progress: Callable[[float], None]) -> tuple[str, list[Word]]:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from faster_whisper import WhisperModel

    if device == "cuda":
        model = WhisperModel(model_name, device="cuda", compute_type="int8_float16")
    else:
        model = WhisperModel(model_name, device="cpu", compute_type="int8",
                             cpu_threads=max(2, (os.cpu_count() or 4) // 2))
    try:
        segments, info = model.transcribe(
            audio,
            language=None if language == "auto" else language,
            word_timestamps=True,
            # VAD y sin arrastrar el texto anterior: evitan los bucles que
            # Whisper inventa sobre silencios largos ("gracias, gracias...").
            vad_filter=True,
            condition_on_previous_text=False,
        )
        words: list[Word] = []
        for segment in segments:
            if cancel.is_set():
                raise ToolCancelled("Transcripción cancelada")
            for w in segment.words or ():
                text = w.word.strip()
                if text:
                    start = round(w.start * US_PER_SECOND)
                    words.append(Word(text, start, max(round(w.end * US_PER_SECOND), start + 1)))
            if duration_s > 0:
                on_progress(min(segment.end / duration_s, 1.0))
        return info.language, words
    finally:
        del model  # libera la VRAM ya, no cuando pase el recolector


def transcribe_file(
    ffmpeg: str,
    path: Path,
    config: WhisperConfig,
    cancel: threading.Event,
    on_progress: Callable[[float], None] = lambda _f: None,
    on_status: Callable[[str], None] = lambda _s: None,
) -> Transcript:
    """Transcribe ``path`` (bloqueante; llamar desde un hilo)."""
    if not whisper_available():
        raise TranscriptionError("Falta faster-whisper (usa el entorno de Python de PromptCut)")
    language = config.language or "auto"
    devices: list[str] = []
    if config.device in ("auto", "cuda"):
        devices.append("cuda")
    if config.device in ("auto", "cpu"):
        devices.append("cpu")
    models = {"cuda": config.gpu_model, "cpu": config.cpu_model}
    stored = load_stored(path, [models[d] for d in devices], language)
    if stored is not None:
        return stored

    on_status("Extrayendo audio…")
    audio = decode_audio(ffmpeg, path, cancel)
    duration_s = len(audio) / SAMPLE_RATE
    last_error: Exception | None = None
    for device in devices:
        if device == "cuda":
            _expose_cuda_dlls()
            if _cuda_device_count() == 0:
                continue
        on_status(f"Transcribiendo con {models[device]} ({'GPU' if device == 'cuda' else 'CPU'})…")
        try:
            on_progress(0.0)
            language_found, words = _run_whisper(audio, models[device], device, language,
                                                 duration_s, cancel, on_progress)
        except ToolCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            # CTranslate2 da RuntimeError genéricos (DLL ausente, sin memoria...):
            # cualquier fallo en GPU se reintenta en CPU.
            log.warning("Whisper falló en %s: %s", device, exc)
            last_error = exc
            continue
        transcript = Transcript(language_found, models[device], tuple(words))
        _store(path, transcript, language)
        return transcript
    raise TranscriptionError(f"No se pudo transcribir: {last_error or 'no hay dispositivo disponible'}")
