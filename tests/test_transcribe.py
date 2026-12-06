"""Extracción de audio, guardado de transcripciones y elección de dispositivo (sin cargar Whisper)."""

import json
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest

from meetia.core.transcript import Word
from meetia.media import transcribe
from meetia.media.tools import FFmpegTools
from meetia.store import MeetingPlace
from meetia.media.transcribe import (
    SAMPLE_RATE,
    TranscriptionError,
    WhisperConfig,
    decode_audio,
    hotwords,
    transcribe_file,
)


def test_decoded_audio(tools: FFmpegTools, beeps: Path) -> None:
    audio = decode_audio(tools.ffmpeg, beeps)
    assert audio.dtype == np.float32 and abs(len(audio) / SAMPLE_RATE - 3) < 0.05


def test_file_without_audio_gives_clear_error(tools: FFmpegTools, silent_video: Path) -> None:
    with pytest.raises(TranscriptionError, match="no tiene audio"):
        decode_audio(tools.ffmpeg, silent_video)


@pytest.fixture
def fake_whisper(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(transcribe, "whisper_available", lambda: True)
    monkeypatch.setattr(transcribe, "_expose_cuda_dlls", lambda: None)
    monkeypatch.setattr(transcribe, "_cuda_device_count", lambda: 1)
    calls: list[str] = []
    state = {"cuda_fails": False}

    def run(audio, model, device, language, duration_s, cancel, on_progress, glossary):
        calls.append(f"{device}:{model}:{language}")
        state["glossary"] = glossary
        if device == "cuda" and state["cuda_fails"]:
            raise RuntimeError("Library cublas64_12.dll is not found")
        on_progress(1.0)
        return "es", [Word("hola", 1_000_000, 1_400_000)]

    monkeypatch.setattr(transcribe, "_run_whisper", run)
    return calls, state


def test_transcript_is_stored_in_the_destination_folder(tools: FFmpegTools, beeps: Path,
                                                       fake_whisper, tmp_path: Path) -> None:
    calls, _ = fake_whisper
    place = MeetingPlace.for_recording(tmp_path / "resultados", beeps)
    first = transcribe_file(tools.ffmpeg, beeps, WhisperConfig(), threading.Event(), place=place)
    assert first.words == (Word("hola", 1_000_000, 1_400_000),) and first.model == "large-v3-turbo"
    stored = tmp_path / "resultados" / "reunión del lunes.meetia"
    assert json.loads(stored.read_text(encoding="utf-8"))["sources"] == [str(beeps.resolve())]
    # La segunda vez se lee de disco, sin Whisper.
    assert transcribe_file(tools.ffmpeg, beeps, WhisperConfig(), threading.Event(),
                           place=place) == first
    assert calls == ["cuda:large-v3-turbo:es"]
    # Otro idioma es otra transcripción.
    transcribe_file(tools.ffmpeg, beeps, WhisperConfig(language="auto"), threading.Event(),
                    place=place)
    assert calls[-1] == "cuda:large-v3-turbo:auto"


def test_without_folder_nothing_is_stored(tools: FFmpegTools, beeps: Path, fake_whisper) -> None:
    calls, _ = fake_whisper
    transcribe_file(tools.ffmpeg, beeps, WhisperConfig(), threading.Event())
    transcribe_file(tools.ffmpeg, beeps, WhisperConfig(), threading.Event())
    assert len(calls) == 2
    assert sorted(f.name for f in beeps.parent.iterdir()) == [beeps.name]


def test_gpu_failure_falls_back_to_cpu(tools: FFmpegTools, beeps: Path, fake_whisper) -> None:
    calls, state = fake_whisper
    state["cuda_fails"] = True
    result = transcribe_file(tools.ffmpeg, beeps, WhisperConfig(), threading.Event())
    assert calls == ["cuda:large-v3-turbo:es", "cpu:small:es"] and result.model == "small"
    with pytest.raises(TranscriptionError, match="cublas"):
        transcribe_file(tools.ffmpeg, beeps, WhisperConfig(device="cuda", language="en"),
                        threading.Event())


def test_parts_are_transcribed_as_one_meeting(tools: FFmpegTools, beeps: Path, tmp_path: Path,
                                              fake_whisper, monkeypatch: pytest.MonkeyPatch) -> None:
    second = tmp_path / "parte 2.wav"
    shutil.copy(beeps, second)
    heard: list[float] = []
    original = transcribe._run_whisper

    def run(audio, *args):
        heard.append(len(audio) / SAMPLE_RATE)
        return original(audio, *args)

    monkeypatch.setattr(transcribe, "_run_whisper", run)
    statuses: list[str] = []
    place = MeetingPlace.for_recording(tmp_path / "resultados", [beeps, second])
    result = transcribe_file(tools.ffmpeg, [beeps, second], WhisperConfig(), threading.Event(),
                             on_status=statuses.append, place=place)
    assert abs(heard[0] - 6) < 0.1  # una sola pasada de Whisper con el audio de las dos
    assert [round(d / 1_000_000, 1) for d in result.part_durations_us] == [3.0, 3.0]
    assert result.part_starts_us == (0, result.part_durations_us[0])
    assert "Extrayendo audio (parte 2 de 2)…" in statuses
    # Guardada con sus partes: la segunda vez no se transcribe.
    again = transcribe_file(tools.ffmpeg, [beeps, second], WhisperConfig(), threading.Event(),
                            place=place)
    assert again == result and len(heard) == 1
    # No se creó ningún audio ni video unido.
    assert sorted(f.name for f in tmp_path.iterdir() if f.is_file()) == ["parte 2.wav", beeps.name]


def test_glossary_reaches_whisper_as_hotwords(tools: FFmpegTools, beeps: Path, fake_whisper,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    _, state = fake_whisper
    transcribe_file(tools.ffmpeg, beeps, WhisperConfig(), threading.Event())
    assert state["glossary"] == ()
    config = WhisperConfig.from_env("es", ["Zorzal Logística", "Pirámide Azul"])
    transcribe_file(tools.ffmpeg, beeps, config, threading.Event())
    assert state["glossary"] == ("Zorzal Logística", "Pirámide Azul")
    assert hotwords(state["glossary"]) == "Zorzal Logística, Pirámide Azul"
    assert hotwords(()) is None


def test_part_without_audio_names_the_file(tools: FFmpegTools, beeps: Path, silent_video: Path,
                                           fake_whisper) -> None:
    with pytest.raises(TranscriptionError, match="sin audio.mp4: El archivo no tiene audio"):
        transcribe_file(tools.ffmpeg, [beeps, silent_video], WhisperConfig(), threading.Event())


def test_meeting_from_the_previous_version_is_not_transcribed_again(
        tools: FFmpegTools, beeps: Path, tmp_path: Path, fake_whisper) -> None:
    calls, _ = fake_whisper
    stat = beeps.stat()
    place = MeetingPlace.for_recording(tmp_path / "resultados", beeps)
    place.folder.mkdir()
    place.meeting_file.write_text(json.dumps({
        "version": 2, "source": str(beeps.resolve()),
        "recording": {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}, "requested_language": "es",
        "language": "es", "model": "large-v3-turbo", "words": [{"t": "guardado", "s": 0, "e": 1}]}),
        encoding="utf-8")
    result = transcribe_file(tools.ffmpeg, beeps, WhisperConfig(), threading.Event(), place=place)
    assert calls == [] and [w.text for w in result.words] == ["guardado"]
