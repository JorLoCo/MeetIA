"""Mandar archivos a la Papelera de reciclaje con la API de Windows (``SHFileOperationW``)."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Iterable
from ctypes import wintypes
from pathlib import Path

FO_DELETE = 0x0003
FOF_SILENT = 0x0004  # sin ventana de progreso
FOF_NOCONFIRMATION = 0x0010
FOF_ALLOWUNDO = 0x0040  # a la Papelera, no borrado definitivo
FOF_NOERRORUI = 0x0400
# Donde no hay Papelera (unidades de red, algunas USB), Windows avisa antes de borrar
# para siempre en lugar de hacerlo en silencio; si se dice que no, se cancela.
FOF_WANTNUKEWARNING = 0x4000
FLAGS = FOF_SILENT | FOF_NOCONFIRMATION | FOF_ALLOWUNDO | FOF_NOERRORUI | FOF_WANTNUKEWARNING


class RecycleError(OSError):
    pass


class _SHFileOpStruct(ctypes.Structure):
    # shellapi.h empaqueta la estructura a 1 byte solo en Windows de 32 bits.
    _pack_ = 1 if sys.maxsize <= 2**32 else 8
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", wintypes.UINT),
        ("pFrom", wintypes.LPCWSTR),
        ("pTo", wintypes.LPCWSTR),
        ("fFlags", wintypes.WORD),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", wintypes.LPVOID),
        ("lpszProgressTitle", wintypes.LPCWSTR),
    ]


def send_to_recycle_bin(paths: Iterable[Path]) -> None:
    """Manda ``paths`` a la Papelera. Lanza RecycleError si Windows no lo hace o se cancela."""
    full = [str(Path(p).resolve()) for p in paths]
    if not full:
        return
    # pFrom: rutas completas separadas por un nulo y terminadas en dos.
    buffer = ctypes.create_unicode_buffer("\0".join(full) + "\0\0")
    operation = _SHFileOpStruct(wFunc=FO_DELETE, pFrom=ctypes.cast(buffer, wintypes.LPCWSTR),
                                fFlags=FLAGS)
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if code != 0:
        raise RecycleError(f"Windows no pudo mandar los archivos a la Papelera (código {code:#x})")
    if operation.fAnyOperationsAborted:
        raise RecycleError("Se canceló el envío a la Papelera")
