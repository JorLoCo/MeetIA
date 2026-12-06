"""La llamada real a la API de Windows, sin mandar nada a la Papelera del usuario."""

import ctypes
import sys
from pathlib import Path

import pytest

from meetia.recycle import RecycleError, _SHFileOpStruct, send_to_recycle_bin


def test_nothing_to_send_does_nothing() -> None:
    send_to_recycle_bin([])


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(RecycleError):
        send_to_recycle_bin([tmp_path / "no existe.meetia"])


@pytest.mark.skipif(sys.maxsize <= 2**32, reason="solo en Python de 64 bits")
def test_structure_has_the_windows_layout() -> None:
    assert ctypes.sizeof(_SHFileOpStruct) == 56
