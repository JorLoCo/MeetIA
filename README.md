# MeetIA

App de escritorio para Windows que transcribe grabaciones de reuniones de forma 100 % local
con Whisper y, con un modelo local de LM Studio, extrae sus puntos importantes:
requerimientos, advertencias, ideas, arreglos, decisiones, tareas, fechas y plazos, y dudas
sin resolver, cada uno con el minuto en que se dijo, además de una sección «Lo principal».
La transcripción y los puntos pueden tener errores: las palabras dudosas se marcan para
corregirlas y conviene revisar los puntos contra la grabación.

## Qué hace

- Abre una grabación de audio o video (MP3, WAV, M4A, OGG, FLAC, MP4, MKV, MOV, WEBM…) con el
  botón «Abrir grabación…» o arrastrándola a la ventana, y pide la carpeta de destino donde
  quedará todo lo de esa reunión (empieza en la última que se usó).
- Una reunión grabada en varios archivos se trata como una sola: se pueden elegir o arrastrar
  todas sus partes juntas (se ordenan por la hora de inicio que OBS pone en el nombre o, si no
  la tiene, por la fecha del archivo). Al abrir una de las partes, si en la misma carpeta hay
  otras grabadas justo antes o justo después (menos de 15 minutos entre el final de una y el
  inicio de la siguiente), sugiere abrir la reunión completa. Los minutos van corridos, un clic
  en una frase o en un punto reproduce la parte y el momento que tocan, y no se crea ningún
  audio ni video unido. Los resultados llevan el nombre de la primera parte.
- La transcribe con Whisper (faster-whisper) en segundo plano, con barra de progreso y botón
  para cancelar. En una GPU NVIDIA usa `large-v3-turbo`; si la GPU falla, `small` en la CPU.
- Muestra la transcripción en frases, cada una con el minuto en que se dijo. Las palabras que
  Whisper reconoció con poca confianza se subrayan en rojo; debajo de la transcripción se elige
  desde qué confianza (50 % al principio; se recuerda). Las reuniones transcritas antes de que
  MeetIA guardara la confianza se abren igual, sin subrayado.
- No se marcan como dudosas las palabras de 3 letras o menos ni los artículos, preposiciones,
  conjunciones y pronombres, que casi siempre están bien; las siglas en mayúsculas (como «ID»)
  sí se marcan aunque sean cortas.
- Con doble clic, Enter o F2 en una frase se abre una ventana para corregirla, con sus
  palabras dudosas marcadas y un botón para escucharla. Las palabras que no cambian conservan
  su minuto, la frase queda revisada (ya no se subraya) y los puntos ya extraídos se mantienen.
  «Revisar dudosas» abre una tras otra las frases con palabras dudosas.
- Abajo hay una barra para escuchar la grabación (la barra espaciadora reproduce o pausa). Un
  clic en una frase de la transcripción la reproduce desde ese momento.
- Idioma: español (por defecto), automático o inglés.
- En la carpeta de destino guarda, con el nombre de la grabación delante, la transcripción
  (`- transcripción.txt`), los puntos (`- puntos.md` y `- puntos.html`) y la reunión
  (`.meetia`). Al abrir el archivo `.meetia` se carga al momento con sus puntos, sin
  transcribirla ni extraerlos otra vez. La grabación no se mueve, no se copia y no se borra.
- Si en la carpeta de destino ya hay archivos de otra reunión con el mismo nombre, pregunta si
  reemplazarlos (van a la Papelera de reciclaje), guardarlos con otro nombre o cancelar.
- Con «Extraer puntos», un modelo local de LM Studio (`qwen2.5-7b-instruct`) lee la
  transcripción y la ordena en requerimientos, advertencias, ideas, arreglos, decisiones,
  tareas, fechas y plazos, y dudas sin resolver, cada punto en un solo apartado y con el minuto
  en que se dijo. Si el modelo no estaba cargado, MeetIA lo carga con 16384 tokens de contexto.
  Las reuniones largas se leen por partes y se quitan los puntos repetidos. Una pasada aparte
  busca los plazos solo en los tramos donde se menciona un tiempo (días de la semana,
  «mañana», «la próxima semana», «en dos semanas», fechas). Después se eligen entre 5 y 10
  puntos para «Lo principal», repartidos por tramos de toda la reunión.
- Los puntos se muestran en tarjetas de colores, una por apartado, con «Lo principal» arriba.
  Un clic en un punto reproduce el momento en que se dijo y marca esa frase en la
  transcripción; al pasar el ratón se ve qué se decía en ese minuto. Con doble clic en un punto
  se abre una ventana para corregir su texto, cambiarlo de apartado, ponerlo o quitarlo de «Lo
  principal», escucharlo o borrarlo; con clic derecho también se puede cambiar de apartado o
  borrar. Los cambios se guardan en el `.meetia`, en `- puntos.md` y en `- puntos.html`.
- «Deshacer» (o Ctrl+Z) vuelve atrás, una por una, las correcciones de puntos y frases, hasta
  que se abre otra reunión. También recupera los puntos anteriores después de «Extraer de nuevo».
- Con el teclado, Tab recorre los botones y los puntos. En un punto, Enter lo reproduce y F2 lo
  corrige.
- «Exportar…» guarda los puntos de una reunión en Markdown (`.md`) o como página web con las
  tarjetas de colores (`.html`), que se puede abrir en el navegador o imprimir a PDF.

## Requisitos

- Windows 10/11 y Python 3.13.
- FFmpeg en el `PATH` (o su ruta en la variable `MEETIA_FFMPEG`).
- Para transcribir en la GPU, una tarjeta NVIDIA; sin ella, Whisper usa la CPU.
- Para extraer los puntos: LM Studio con el servidor local iniciado (`http://localhost:1234`)
  y el modelo `qwen2.5-7b-instruct` descargado.

Variables opcionales: `MEETIA_WHISPER_DEVICE` (`auto`, `cuda`, `cpu`),
`MEETIA_WHISPER_GPU_MODEL`, `MEETIA_WHISPER_CPU_MODEL`, `MEETIA_LLM_URL`, `MEETIA_LLM_MODEL` y
`MEETIA_LLM_CONTEXT` (contexto con que se carga el modelo; 16384 si no se indica).
`MEETIA_PYTHON`: ruta de un `python.exe` con que `MeetIA.cmd` abre la app si no hay `.venv`.

## Instalación

En la carpeta del proyecto:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

La instalación ocupa unos 3 GB, la mayor parte por las bibliotecas de CUDA. La primera vez
que transcribe, Whisper descarga su modelo.

## Uso

```powershell
.venv\Scripts\python app.py               # o: app.py ruta\a\la\grabacion.mp4
```

O doble clic en `MeetIA.cmd`, que abre la app sin consola; se le puede arrastrar encima una
grabación, varias partes o un `.meetia`.

## Pruebas

```powershell
.venv\Scripts\python -m pytest
```

Las pruebas generan audio sintético con FFmpeg en una carpeta temporal y simulan Whisper y LM Studio: no
cargan el modelo ni guardan preferencias en el registro de Windows.

## Estructura

```
app.py                     punto de entrada
meetia/ai/lmstudio.py      cliente de LM Studio
meetia/ai/extract.py       apartados, trozos, unión de los puntos y «Lo principal»
meetia/core/transcript.py  palabras con su confianza, frases, corrección y formato de tiempo
meetia/media/tools.py      localización y ejecución de FFmpeg
meetia/media/transcribe.py Whisper: audio con FFmpeg y GPU/CPU
meetia/media/parts.py      partes de una grabación: orden y cuáles van antes y después
meetia/store.py            reunión guardada en su carpeta (.meetia, transcripción y puntos)
meetia/settings.py         última carpeta de destino y umbral de las palabras dudosas
meetia/recycle.py          enviar archivos a la Papelera de reciclaje
meetia/export.py           exportación a Markdown y HTML
meetia/core/colors.py      colores de cada apartado
meetia/ui/main_window.py   ventana principal
meetia/ui/player.py        barra para escuchar la grabación
meetia/ui/cards.py         tarjetas de colores de los puntos y su menú de clic derecho
meetia/ui/transcript_view.py frases con las palabras dudosas subrayadas
meetia/ui/editors.py       ventanas para corregir un punto o una frase
meetia/ui/tasks.py         tareas en segundo plano
tests/                     pytest
```
