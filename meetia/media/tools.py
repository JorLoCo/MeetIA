"""Localización y ejecución supervisada de FFmpeg/FFprobe."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import IO, Any


class ToolNotFoundError(RuntimeError):
    pass


class ToolCancelled(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class FFmpegTools:
    ffmpeg: str
    ffprobe: str


def _find(name: str, env_var: str) -> str:
    override = os.environ.get(env_var)
    if override:
        if shutil.which(override) is None:
            raise ToolNotFoundError(f"{env_var}={override!r} no apunta a un ejecutable")
        return override
    found = shutil.which(name)
    if found is None:
        raise ToolNotFoundError(
            f"No se encontró '{name}' en el PATH. Instálalo (p. ej. "
            f"'winget install Gyan.FFmpeg') o define {env_var} con su ruta."
        )
    return found


def find_tools() -> FFmpegTools:
    return FFmpegTools(
        ffmpeg=_find("ffmpeg", "MEETIA_FFMPEG"),
        ffprobe=_find("ffprobe", "MEETIA_FFPROBE"),
    )


def subprocess_flags() -> int:
    """Evita que cada proceso hijo abra una consola en Windows."""
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


# --- Procesos hijos ligados a la vida de la aplicación -----------------------------


class _ChildJob:
    """Job Object de Windows con JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.

    Los procesos asignados mueren cuando se cierra el último handle del job,
    lo que ocurre también si MeetIA termina de forma abrupta. Solo se
    asignan los hijos, no el propio proceso de Python.
    """

    _KILL_ON_JOB_CLOSE = 0x2000
    _EXTENDED_LIMIT_INFORMATION = 9
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
                ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimits),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32 = kernel32

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = self._KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            job, self._EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        # El handle se mantiene abierto mientras viva el proceso; nunca se cierra.
        self._job = job

    def adopt(self, pid: int) -> bool:
        handle = self._kernel32.OpenProcess(
            self._PROCESS_SET_QUOTA | self._PROCESS_TERMINATE, False, pid
        )
        if not handle:
            return False
        try:
            return bool(self._kernel32.AssignProcessToJobObject(self._job, handle))
        finally:
            self._kernel32.CloseHandle(handle)


_job: _ChildJob | None = None
_job_lock = threading.Lock()


def _adopt(pid: int) -> None:
    global _job
    if sys.platform != "win32":
        return
    with _job_lock:
        if _job is None:
            _job = _ChildJob()
        _job.adopt(pid)


def start_process(args: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
    """Popen sin consola y ligado a la vida de MeetIA."""
    process = subprocess.Popen(args, creationflags=subprocess_flags(), **kwargs)
    _adopt(process.pid)
    return process


@dataclass(frozen=True, slots=True)
class ToolOutput:
    returncode: int
    stdout: bytes
    stderr: bytes


def run_tool(
    args: list[str], timeout_s: float, cancel: threading.Event | None = None
) -> ToolOutput:
    """Ejecuta una herramienta capturando su salida, con límite de tiempo y cancelación.

    Lanza ``subprocess.TimeoutExpired``, ``ToolCancelled`` u ``OSError``.
    """
    process = start_process(
        args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    chunks: dict[str, list[bytes]] = {"out": [], "err": []}

    def drain(stream: IO[bytes], key: str) -> None:
        chunks[key].append(stream.read())

    assert process.stdout is not None and process.stderr is not None
    readers = [
        threading.Thread(target=drain, args=(process.stdout, "out"), daemon=True),
        threading.Thread(target=drain, args=(process.stderr, "err"), daemon=True),
    ]
    for reader in readers:
        reader.start()
    waited = 0.0
    try:
        while True:
            try:
                process.wait(0.1)
                break
            except subprocess.TimeoutExpired:
                waited += 0.1
                if cancel is not None and cancel.is_set():
                    raise ToolCancelled("Operación cancelada") from None
                if waited >= timeout_s:
                    raise subprocess.TimeoutExpired(args, timeout_s) from None
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        for reader in readers:
            reader.join(5)
        process.stdout.close()
        process.stderr.close()
    return ToolOutput(process.returncode, b"".join(chunks["out"]), b"".join(chunks["err"]))
