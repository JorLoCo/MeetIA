# MeetIA

App de escritorio para Windows que transcribe grabaciones de reuniones de forma 100 % local.

## Qué hace

- Abre una grabación de audio o video (MP3, WAV, M4A, OGG, FLAC, MP4, MKV, MOV, WEBM…) con el
  botón «Abrir grabación…» o arrastrándola a la ventana.
- La transcribe con Whisper (faster-whisper) en segundo plano, con barra de progreso y botón
  para cancelar. En una GPU NVIDIA usa `large-v3-turbo`; si la GPU falla, `small` en la CPU.
- Muestra la transcripción en frases, cada una con el minuto en que se dijo.
- Abajo hay una barra para escuchar la grabación (la barra espaciadora reproduce o pausa). Un
  clic en una frase de la transcripción la reproduce desde ese momento.
- Idioma: español (por defecto), automático o inglés.
- Guarda cada reunión (transcripción y puntos) en `Documentos\MeetIA\reuniones`, con el
  nombre de la grabación delante. Al volver a abrir la misma grabación se carga al momento con
  sus puntos, sin transcribirla ni extraerlos otra vez. No se borran solas.
- Con «Extraer puntos», un modelo local de LM Studio (`qwen2.5-7b-instruct`) lee la
  transcripción y la ordena en requerimientos, advertencias, ideas, arreglos, decisiones,
  tareas, fechas y plazos, y dudas sin resolver, cada punto con el minuto en que se dijo. Las
  reuniones largas se leen por partes y se quitan los puntos repetidos. Se muestran en
  tarjetas de colores, una por apartado; un clic en un punto reproduce el momento en que se
  dijo.
- «Exportar…» guarda los puntos de una reunión en Markdown (`.md`) o como página web con las
  tarjetas de colores (`.html`), que se puede abrir en el navegador o imprimir a PDF.

## Requisitos

- Windows 10/11, Python 3.13.
- FFmpeg en el `PATH` (o su ruta en la variable `MEETIA_FFMPEG`).
- Las mismas dependencias que PromptCut (`requirements.txt`). MeetIA usa el entorno de Python
  de PromptCut, así que no hay que instalar nada más.
- Para extraer los puntos: LM Studio con el servidor local iniciado (`http://localhost:1234`)
  y el modelo `qwen2.5-7b-instruct` descargado.

Variables opcionales: `MEETIA_WHISPER_DEVICE` (`auto`, `cuda`, `cpu`),
`MEETIA_WHISPER_GPU_MODEL`, `MEETIA_WHISPER_CPU_MODEL`, `MEETIA_DATA` (otra carpeta de datos),
`MEETIA_LLM_URL` y `MEETIA_LLM_MODEL`.

## Uso

```powershell
..\PromptCut\.venv\Scripts\python app.py               # o: app.py ruta\a\la\grabacion.mp4
```

## Pruebas

```powershell
..\PromptCut\.venv\Scripts\python -m pytest
```

Las pruebas generan audio sintético con FFmpeg en una carpeta temporal y simulan Whisper y LM Studio: no
cargan el modelo ni escriben en `Documentos\MeetIA`.

## Estructura

```
app.py                     punto de entrada
meetia/ai/lmstudio.py      cliente de LM Studio (de PromptCut)
meetia/ai/extract.py       apartados, trozos y unión de los puntos
meetia/core/transcript.py  palabras, frases y formato de tiempo
meetia/media/tools.py      localización y ejecución de FFmpeg (de PromptCut)
meetia/media/transcribe.py Whisper: audio con FFmpeg y GPU/CPU
meetia/store.py            reuniones guardadas (transcripción y puntos)
meetia/export.py           exportación a Markdown y HTML
meetia/core/colors.py      colores de cada apartado
meetia/ui/main_window.py   ventana principal
meetia/ui/player.py        barra para escuchar la grabación
meetia/ui/cards.py         tarjetas de colores de los puntos
meetia/ui/tasks.py         tareas en segundo plano (de PromptCut)
tests/                     pytest
```
