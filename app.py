"""Punto de entrada: python app.py [grabación o reunión .meetia, o varias partes]"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from meetia.media.tools import FFmpegTools, ToolNotFoundError, find_tools
from meetia.ui.main_window import MainWindow


def main() -> int:
    # Con pythonw (MeetIA.cmd) no hay consola: lo que se escriba en ella se descarta.
    if sys.stdout is None or sys.stderr is None:
        devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        sys.stdout = sys.stdout or devnull
        sys.stderr = sys.stderr or devnull
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = QApplication(sys.argv)
    app.setApplicationName("MeetIA")
    # La ventana tiene colores claros fijos: con Windows en modo oscuro, Qt pintaba
    # en blanco el texto de etiquetas, pestañas y desplegables.
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)

    tools: FFmpegTools | None
    try:
        tools = find_tools()
        tools_error = None
    except ToolNotFoundError as exc:
        tools, tools_error = None, str(exc)

    window = MainWindow(tools)
    window.show()
    if tools_error:
        QMessageBox.warning(window, "FFmpeg no disponible", tools_error)
    if len(sys.argv) > 1:
        window.open_paths([Path(arg) for arg in sys.argv[1:]])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
