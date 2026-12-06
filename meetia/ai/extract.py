"""Puntos importantes de una reunión, extraídos con un modelo local (LM Studio).

La transcripción se parte en trozos de frases, cada una con su minuto, que caben
junto al prompt y la respuesta en el contexto con que está cargado el modelo (MeetIA
lo carga con 16384 tokens si no lo estaba). Cada trozo se pide por separado con un
esquema JSON de los apartados y después se unen los resultados sin repetidos: los
trozos se solapan un par de frases y una misma idea suele salir con otras palabras.

El modelo copia el minuto de la frase donde se dijo cada punto; ese minuto se
ajusta a la frase más cercana del trozo, así que nunca cae fuera de él.
"""

from __future__ import annotations

import dataclasses
import re
import threading
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from meetia.ai.lmstudio import LLMCancelled, LLMConfig, LLMTruncated, chat_json, prepare_model
from meetia.core.transcript import US_PER_SECOND, Line, format_time


@dataclass(frozen=True, slots=True)
class Category:
    key: str  # clave en el JSON del modelo
    label: str
    meaning: str  # para el prompt


CATEGORIES = (
    Category("requerimientos", "Requerimientos",
             "lo que el producto o el trabajo tiene que tener o cumplir"),
    Category("advertencias", "Advertencias",
             "riesgos, problemas, límites o cosas con las que hay que tener cuidado"),
    Category("ideas", "Ideas", "propuestas o sugerencias que no se llegaron a decidir"),
    Category("arreglos", "Arreglos", "errores o fallos que hay que corregir o cambiar"),
    Category("decisiones", "Decisiones", "lo que se acordó o se decidió"),
    Category("tareas", "Tareas",
             "trabajos concretos que se encargaron o que alguien se comprometió a hacer"),
    Category("fechas_plazos", "Fechas y plazos",
             "días, fechas u horas concretos: plazos, entregas y próximas reuniones"),
    Category("dudas", "Dudas sin resolver",
             "preguntas o temas que quedaron sin respuesta, sin decidir o sin responsable"),
)
_ORDER = {c.key: i for i, c in enumerate(CATEGORIES)}


@dataclass(frozen=True, slots=True)
class Point:
    category: str  # Category.key
    text: str
    start_us: int


# Tokens de la respuesta, unos 40 por punto: un trozo más grande trae más puntos.
MIN_OUTPUT_TOKENS = 1024
# Caracteres por token, a la baja, para español con el tokenizador de Qwen (medido: 3,1).
CHARS_PER_TOKEN = 3
# Plantilla de chat y marcas de cada mensaje.
TEMPLATE_TOKENS = 64
# Parte del espacio libre que se llena de transcripción: margen para el cálculo de tokens.
CHUNK_FILL = 0.85
MIN_CHUNK_CHARS = 1000
OVERLAP_LINES = 2
# Parte de las raíces del punto más corto que debe estar en el otro para que sean el mismo.
SAME_POINT_RATIO = 0.8
STEM_CHARS = 5

SYSTEM_PROMPT = (
    "Lees la transcripción de un trozo de una reunión de trabajo y extraes sus puntos "
    "importantes. Cada línea empieza con el minuto en que se dijo, entre corchetes.\n\n"
    "Apartados:\n"
    + "".join(f"- {c.key}: {c.meaning}.\n" for c in CATEGORIES)
    + "\nReglas:\n"
    "- Escribe cada punto en español, en una frase corta y clara (máximo 25 palabras) que "
    "se entienda sin haber oído la reunión.\n"
    "- No pongas nombres de personas ni digas quién lo dijo o quién lo hará (cliente, "
    "desarrollador, jefe…): escribe solo el contenido, de forma impersonal. Por ejemplo, "
    "«Laura enviará el presupuesto» se escribe «Enviar el presupuesto».\n"
    "- Lo que no se sabe, no se decidió o no tiene responsable va en dudas, no en tareas ni "
    "en fechas_plazos.\n"
    "- \"minuto\": el tiempo entre corchetes de la línea donde se dijo, copiado tal cual "
    "(por ejemplo \"12:34\").\n"
    "- Solo lo que se dice en el texto; no inventes nada. Saludos, charla y relleno no son "
    "puntos.\n"
    "- No repitas un punto en el mismo apartado. Si un apartado no tiene nada, déjalo vacío."
)
USER_PREFIX = "Transcripción:\n"

_ITEM = {
    "type": "object",
    # El minuto primero: el modelo elige la frase y luego la resume.
    "properties": {"minuto": {"type": "string"}, "texto": {"type": "string"}},
    "required": ["minuto", "texto"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {c.key: {"type": "array", "items": _ITEM} for c in CATEGORIES},
    "required": [c.key for c in CATEGORIES],
    "additionalProperties": False,
}


def output_tokens(context_tokens: int) -> int:
    return max(MIN_OUTPUT_TOKENS, context_tokens // 8)


def chunk_chars(context_tokens: int) -> int:
    """Caracteres de transcripción por trozo que caben con el prompt y la respuesta."""
    prompt = (len(SYSTEM_PROMPT) + len(USER_PREFIX)) / CHARS_PER_TOKEN
    free = context_tokens - output_tokens(context_tokens) - TEMPLATE_TOKENS - prompt
    return max(MIN_CHUNK_CHARS, int(free * CHARS_PER_TOKEN * CHUNK_FILL))


def _format_line(line: Line) -> str:
    return f"[{format_time(line.start_us)}] {line.text}"


def format_chunk(lines: Sequence[Line]) -> str:
    return "\n".join(_format_line(line) for line in lines)


def split_chunks(lines: Sequence[Line], max_chars: int,
                 overlap: int = OVERLAP_LINES) -> list[list[Line]]:
    """Trozos de frases seguidas de hasta ``max_chars``; cada uno repite las
    ``overlap`` últimas del anterior para no partir una idea por la mitad."""
    chunks: list[list[Line]] = []
    start = 0
    while start < len(lines):
        size = 0
        end = start
        while end < len(lines):
            length = len(_format_line(lines[end])) + 1
            if end > start and size + length > max_chars:
                break
            size += length
            end += 1
        chunks.append(list(lines[start:end]))
        if end >= len(lines):
            break
        start = max(end - overlap, start + 1)
    return chunks


_TIME_RE = re.compile(r"\[?\s*(\d+):(\d{1,2})(?::(\d{1,2}))?\s*\]?")


def parse_time(text: str) -> int | None:
    """Segundos de «12:34» o «1:02:03» (con o sin corchetes)."""
    match = _TIME_RE.fullmatch(text.strip())
    if not match:
        return None
    a, b, c = match.groups()
    if c is None:
        return int(a) * 60 + int(b)
    return int(a) * 3600 + int(b) * 60 + int(c)


def locate(minute: str, lines: Sequence[Line]) -> int:
    """Inicio de la frase del trozo más cercana al minuto que dio el modelo."""
    seconds = parse_time(minute)
    if seconds is None:
        return lines[0].start_us
    return min(lines, key=lambda line: abs(line.start_us // US_PER_SECOND - seconds)).start_us


def parse_answer(answer: dict, lines: Sequence[Line]) -> list[Point]:
    points: list[Point] = []
    for category in CATEGORIES:
        items = answer.get(category.key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("texto"), str):
                continue
            minute = item.get("minuto")
            start = locate(minute if isinstance(minute, str) else "", lines)
            points.append(Point(category.key, " ".join(item["texto"].split()), start))
    return points


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(re.sub(r"[^\w\s]", " ", plain).split())


def _stems(norm: str) -> set[str]:
    """Raíces burdas de las palabras con contenido: «preparará» y «preparar» -> «prepa»."""
    return {word[:STEM_CHARS] for word in norm.split() if len(word) > 4}


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    shorter, longer = sorted((a, b), key=len)
    if len(shorter) >= 12 and shorter in longer:
        return True
    # El mismo punto con otras palabras o más detalle: casi todas las raíces del corto
    # están en el largo. No se comparan letras: «enviar el presupuesto» y «revisar el
    # presupuesto» se parecen mucho letra a letra y son tareas distintas.
    small, large = sorted((_stems(a), _stems(b)), key=len)
    return len(small) >= 2 and len(small & large) / len(small) >= SAME_POINT_RATIO


def merge_points(points: Iterable[Point]) -> list[Point]:
    """Quita los repetidos de cada apartado: se queda con el minuto más temprano
    y con el texto más completo. Devuelve por apartado y, dentro, por minuto."""
    kept: list[Point] = []
    norms: list[str] = []
    for point in sorted(points, key=lambda p: p.start_us):
        norm = _normalize(point.text)
        if len(norm) < 3 or point.category not in _ORDER:
            continue
        for index, previous in enumerate(kept):
            if previous.category == point.category and _same(norms[index], norm):
                if len(norm) > len(norms[index]):
                    kept[index] = dataclasses.replace(previous, text=point.text)
                    norms[index] = norm
                break
        else:
            kept.append(point)
            norms.append(norm)
    return sorted(kept, key=lambda p: (_ORDER[p.category], p.start_us))


def _ask(config: LLMConfig, lines: Sequence[Line], cancel: threading.Event) -> list[Point]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PREFIX + format_chunk(lines)},
    ]
    try:
        answer = chat_json(config, messages, SCHEMA, cancel)
    except LLMTruncated:
        # Demasiados puntos para una respuesta: se pide cada mitad por separado.
        if len(lines) < 2:
            raise
        half = len(lines) // 2
        return _ask(config, lines[:half], cancel) + _ask(config, lines[half:], cancel)
    return parse_answer(answer, lines)


def extract_points(
    lines: Sequence[Line],
    config: LLMConfig,
    cancel: threading.Event,
    on_progress: Callable[[float], None] = lambda _f: None,
    on_status: Callable[[str], None] = lambda _s: None,
) -> list[Point]:
    """Puntos de toda la reunión (bloqueante; llamar desde un hilo)."""
    if not lines:
        return []
    on_status("Preparando el modelo en LM Studio…")
    context = prepare_model(config)
    config = dataclasses.replace(config, max_tokens=output_tokens(context))
    chunks = split_chunks(lines, chunk_chars(context))
    found: list[Point] = []
    on_progress(0.0)
    for index, chunk in enumerate(chunks):
        if cancel.is_set():
            raise LLMCancelled("Cancelado")
        on_status(f"Buscando puntos importantes (parte {index + 1} de {len(chunks)})…")
        found.extend(_ask(config, chunk, cancel))
        on_progress((index + 1) / len(chunks))
    return merge_points(found)
