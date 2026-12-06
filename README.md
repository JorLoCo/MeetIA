# MeetIA

App de escritorio para Windows que transcribe grabaciones de reuniones de forma 100 % local.

## Qué hace

- Abre una grabación de audio o video (MP3, WAV, M4A, OGG, FLAC, MP4, MKV, MOV, WEBM…) con el
  botón «Abrir grabación…» o arrastrándola a la ventana.
- La transcribe con Whisper (faster-whisper) en segundo plano, con barra de progreso y botón
  para cancelar. En una GPU NVIDIA usa `large-v3-turbo`; si la GPU falla, `small` en la CPU.
- Muestra la transcripción en frases, cada una con el minuto en que se dijo.
- Idioma: español (por defecto), automático o inglés.
- Guarda cada transcripción en `Documentos\MeetIA\transcripciones`, con el nombre de la
  grabación delante. Al volver a abrir la misma grabación se carga al momento, sin
  transcribirla otra vez. No se borran solas.

## Requisitos

- Windows 10/11, Python 3.13.
- FFmpeg en el `PATH` (o su ruta en la variable `MEETIA_FFMPEG`).
- Las mismas dependencias que PromptCut (`requirements.txt`). MeetIA usa el entorno de Python
  de PromptCut, así que no hay que instalar nada más.

Variables opcionales: `MEETIA_WHISPER_DEVICE` (`auto`, `cuda`, `cpu`),
`MEETIA_WHISPER_GPU_MODEL`, `MEETIA_WHISPER_CPU_MODEL` y `MEETIA_DATA` (otra carpeta de datos).

## Uso

```powershell
..\PromptCut\.venv\Scripts\python app.py               # o: app.py ruta\a\la\grabacion.mp4
```

## Pruebas

```powershell
..\PromptCut\.venv\Scripts\python -m pytest
```

Las pruebas generan audio sintético con FFmpeg en una carpeta temporal y simulan Whisper: no
cargan el modelo ni escriben en `Documentos\MeetIA`.

## Estructura

```
app.py                     punto de entrada
meetia/core/transcript.py  palabras, frases y formato de tiempo
meetia/media/tools.py      localización y ejecución de FFmpeg (de PromptCut)
meetia/media/transcribe.py Whisper: audio con FFmpeg, GPU/CPU y transcripciones guardadas
meetia/ui/main_window.py   ventana principal
meetia/ui/tasks.py         tareas en segundo plano (de PromptCut)
tests/                     pytest
```
