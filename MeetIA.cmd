@echo off
rem Abre MeetIA con el Python de PromptCut, sin ventana de consola.
rem Se le pueden arrastrar encima una grabación, varias partes o una reunión .meetia.
set "PYTHONW=%~dp0..\PromptCut\.venv\Scripts\pythonw.exe"
if not exist "%PYTHONW%" (
    echo No se encontro el Python de PromptCut en:
    echo %PYTHONW%
    pause
    exit /b 1
)
start "" "%PYTHONW%" "%~dp0app.py" %*
