@echo off
rem Abre MeetIA sin ventana de consola, con el Python del .venv del proyecto o, si no
rem existe, con el que indique la variable MEETIA_PYTHON.
rem Se le pueden arrastrar encima una grabacion, varias partes o una reunion .meetia.
set "PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
if exist "%PYTHONW%" goto run
if not defined MEETIA_PYTHON goto missing
for %%I in ("%MEETIA_PYTHON%") do set "PYTHONW=%%~dpIpythonw.exe"
if exist "%PYTHONW%" goto run
set "PYTHONW=%MEETIA_PYTHON%"
if exist "%PYTHONW%" goto run
:missing
echo No se encontro el Python de MeetIA: ni .venv en el proyecto ni MEETIA_PYTHON valido.
echo Mira las instrucciones de instalacion del README.
pause
exit /b 1
:run
start "" "%PYTHONW%" "%~dp0app.py" %*
