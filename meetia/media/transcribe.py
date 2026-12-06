"""Transcripción local de grabaciones con faster-whisper (adaptado de PromptCut).

El audio se extrae con FFmpeg (16 kHz mono, float32). En una GPU NVIDIA se usa
``large-v3-turbo``; si la GPU falla (sin CUDA, sin memoria), se repite en CPU
con ``small``. El modelo se libera al acabar para devolver la VRAM a LM Studio.
Una grabación partida en varios archivos se transcribe como una sola: el audio de las partes
se une en memoria (sin crear archivos) y los minutos quedan corridos.
Con una carpeta de destino, la transcripción se guarda allí como reunión
(``meetia.store``) y no se repite.
"""

from __future__ import annotations

import glob
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from meetia.core.transcript import US_PER_SECOND, Transcript, Word
from meetia.media.tools import ToolCancelled, run_tool
from meetia.store import MeetingPlace, as_parts, load_transcript, save_transcript

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
# Una reunión larga (2-3 h) tarda más en extraerse que un clip.
DECODE_TIMEOUT_S = 1800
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
    glossary: tuple[str, ...] = ()  # nombres propios que debe reconocer

    @classmethod
    def from_env(cls, language: str = "es", glossary: Sequence[str] = ()) -> WhisperConfig:
        return cls(
            device=os.environ.get("MEETIA_WHISPER_DEVICE", "auto"),
            gpu_model=os.environ.get("MEETIA_WHISPER_GPU_MODEL", "large-v3-turbo"),
            cpu_model=os.environ.get("MEETIA_WHISPER_CPU_MODEL", "small"),
            language=language,
            glossary=tuple(glossary),
        )


def hotwords(glossary: Sequence[str]) -> str | None:
    """Los nombres del glosario como pista para Whisper, que la usa en cada trozo de audio."""
    return ", ".join(glossary) or None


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


def _decode_parts(ffmpeg: str, parts: Sequence[Path], cancel: threading.Event,
                  on_status: Callable[[str], None]):
    """El audio de todas las partes, una tras otra, y la duración de cada una."""
    import numpy as np

    chunks, durations_us = [], []
    for number, part in enumerate(parts, 1):
        on_status("Extrayendo audio…" if len(parts) == 1
                  else f"Extrayendo audio (parte {number} de {len(parts)})…")
        try:
            chunk = decode_audio(ffmpeg, part, cancel)
        except TranscriptionError as exc:
            if len(parts) == 1:
                raise
            raise TranscriptionError(f"{part.name}: {exc}") from exc
        chunks.append(chunk)
        durations_us.append(round(len(chunk) * US_PER_SECOND / SAMPLE_RATE))
    audio = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    return audio, tuple(durations_us)


def _run_whisper(audio, model_name: str, device: str, language: str, duration_s: float,
                 cancel: threading.Event, on_progress: Callable[[float], None],
                 glossary: Sequence[str]) -> tuple[str, list[Word]]:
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
            hotwords=hotwords(glossary),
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
    recording: Path | Sequence[Path],
    config: WhisperConfig,
    cancel: threading.Event,
    on_progress: Callable[[float], None] = lambda _f: None,
    on_status: Callable[[str], None] = lambda _s: None,
    place: MeetingPlace | None = None,
) -> Transcript:
    """Transcribe la grabación: un archivo o sus partes en orden (bloqueante; llamar desde un hilo).

    Con ``place``, primero busca allí la reunión guardada y, si no está, la guarda al acabar.
    """
    if not whisper_available():
        raise TranscriptionError("Falta faster-whisper (usa el entorno de Python de PromptCut)")
    language = config.language or "auto"
    parts = as_parts(recording)
    devices: list[str] = []
    if config.device in ("auto", "cuda"):
        devices.append("cuda")
    if config.device in ("auto", "cpu"):
        devices.append("cpu")
    models = {"cuda": config.gpu_model, "cpu": config.cpu_model}
    if place is not None:
        stored = load_transcript(place, parts, [models[d] for d in devices], language)
        if stored is not None:
            return stored

    audio, durations_us = _decode_parts(ffmpeg, parts, cancel, on_status)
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
                                                 duration_s, cancel, on_progress, config.glossary)
        except ToolCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            # CTranslate2 da RuntimeError genéricos (DLL ausente, sin memoria...):
            # cualquier fallo en GPU se reintenta en CPU.
            log.warning("Whisper falló en %s: %s", device, exc)
            last_error = exc
            continue
        transcript = Transcript(language_found, models[device], tuple(words), durations_us)
        if place is not None:
            save_transcript(place, parts, transcript, language)
        return transcript
    raise TranscriptionError(f"No se pudo transcribir: {last_error or 'no hay dispositivo disponible'}")
