import os
import shutil
import subprocess
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from meetia.media.tools import FFmpegTools, ToolNotFoundError, find_tools  # noqa: E402


@pytest.fixture(scope="session")
def tools() -> FFmpegTools:
    try:
        return find_tools()
    except ToolNotFoundError:
        pytest.skip("FFmpeg no está instalado")


@pytest.fixture(autouse=True)
def settings_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Las preferencias van a un .ini temporal, nunca al registro de Windows."""
    ini = tmp_path / "preferencias.ini"
    monkeypatch.setenv("MEETIA_SETTINGS", str(ini))
    return ini


@pytest.fixture(autouse=True)
def recycled(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """En las pruebas, «mandar a la Papelera» solo anota y quita el archivo: la Papelera
    real del usuario no se toca."""
    sent: list[Path] = []

    def fake(paths) -> None:
        for path in paths:
            sent.append(Path(path))
            Path(path).unlink()

    monkeypatch.setattr("meetia.store.send_to_recycle_bin", fake)
    return sent


def _make(tools: FFmpegTools, out: Path, args: list[str]) -> Path:
    subprocess.run([tools.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *args, str(out)],
                   check=True)
    return out


@pytest.fixture
def beeps(tools: FFmpegTools, tmp_path: Path) -> Path:
    """3 s de audio con un pitido al inicio de cada segundo."""
    return _make(tools, tmp_path / "reunión del lunes.wav", [
        "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=48000:duration=3",
        "-af", "volume='if(lt(mod(t,1),0.1),1,0)':eval=frame"])


@pytest.fixture
def silent_video(tools: FFmpegTools, tmp_path: Path) -> Path:
    """Video sin pista de audio."""
    return _make(tools, tmp_path / "sin audio.mp4", [
        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
