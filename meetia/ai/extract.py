"""Puntos importantes de una reunión, extraídos con un modelo local (LM Studio).

La transcripción se parte en trozos de frases, cada una con su minuto, que caben
junto al prompt y la respuesta en el contexto con que está cargado el modelo (MeetIA
lo carga con 16384 tokens si no lo estaba). Cada trozo se pide por separado con un
esquema JSON de los apartados y después se unen los resultados sin repetidos: los
trozos se solapan un par de frases y una misma idea suele salir con otras palabras.

Después, una pasada aparte busca los plazos: solo con los tramos donde se dice algún tiempo
(días de la semana, «mañana», «la próxima semana», «en dos semanas», fechas…).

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

from meetia.ai.lmstudio import (
    LLMCancelled,
    LLMConfig,
    LLMError,
    LLMTruncated,
    chat_json,
    prepare_model,
)
from meetia.core.transcript import US_PER_SECOND, Line, format_time


@dataclass(frozen=True, slots=True)
class Category:
    key: str  # clave en el JSON del modelo
    label: str
    meaning: str  # definición para el prompt
    example: str  # un punto inventado de este apartado, para el prompt


CATEGORIES = (
    Category("requerimientos", "Requerimientos",
             "lo que el cliente pide que el sistema o producto haga, tenga o cumpla "
             "(funciones, datos, reglas del negocio)",
             "El sistema debe enviar un correo cuando venza cada préstamo"),
    Category("advertencias", "Advertencias",
             "un riesgo, un problema posible o una restricción que alguien señaló («cuidado "
             "con…», «el problema es que…», «si no…»), también sobre el sistema",
             "Si se borra un socio se pierden sus préstamos"),
    Category("ideas", "Ideas",
             "una propuesta o sugerencia que se mencionó pero no se acordó",
             "Quizá más adelante avisar por teléfono de cada multa"),
    Category("arreglos", "Arreglos",
             "corregir o cambiar algo que ya existe y falla, está mal o no gusta",
             "Corregir el buscador, que no encuentra los títulos con tilde"),
    Category("decisiones", "Decisiones",
             "algo que en la reunión quedó acordado o confirmado («así lo dejamos», «de "
             "acuerdo, que sea…»), también sobre cómo será el sistema",
             "Las multas se mostrarán en la ficha de cada socio"),
    Category("tareas", "Tareas",
             "una acción concreta que alguien se comprometió a hacer fuera de la reunión "
             "(enviar, revisar, preparar, probar…); no es lo que debe hacer el sistema",
             "Enviar la lista actualizada de libros en PDF"),
    Category("fechas_plazos", "Fechas y plazos",
             "cualquier día, fecha, hora o plazo que se mencionó, aunque sea aproximado («el "
             "viernes», «en dos semanas», «antes de fin de mes»): entregas, próxima reunión…",
             "Entregar la primera versión el viernes 20"),
    Category("dudas", "Dudas sin resolver",
             "una pregunta que quedó sin respuesta o un tema que quedó sin decidir",
             "No se sabe si las multas las cobra la biblioteca o cada maestro"),
)
_ORDER = {c.key: i for i, c in enumerate(CATEGORIES)}
# Sección que va antes de los apartados: repite los puntos marcados como principales.
MAIN = Category("principal", "Lo principal",
                "lo que debe saber alguien que no estuvo en la reunión", "")


@dataclass(frozen=True, slots=True)
class Point:
    category: str  # Category.key
    text: str
    start_us: int
    main: bool = False  # elegido para «Lo principal»


def sections(points: Sequence[Point]) -> list[tuple[Category, list[Point]]]:
    """«Lo principal», si hay puntos marcados, y después los apartados con puntos, en el
    orden de CATEGORIES; dentro de cada uno, por minuto."""
    by_time = sorted(points, key=lambda p: p.start_us)
    main = [p for p in by_time if p.main]
    groups = [(MAIN, main)] if main else []
    for category in CATEGORIES:
        items = [p for p in by_time if p.category == category.key]
        if items:
            groups.append((category, items))
    return groups


# Tokens de la respuesta, unos 40 por punto: un trozo más grande trae más puntos.
MIN_OUTPUT_TOKENS = 1024
# Caracteres por token, a la baja, para español con el tokenizador de Qwen (medido: 3,1).
CHARS_PER_TOKEN = 3
# Plantilla de chat y marcas de cada mensaje.
TEMPLATE_TOKENS = 64
# Parte del espacio libre que se llena de transcripción: margen para el cálculo de tokens.
CHUNK_FILL = 0.85
MIN_CHUNK_CHARS = 1000
# Aunque quepa más, un modelo de 7B con trozos mucho más largos devuelve pocos puntos por
# trozo y se salta temas (medido con una reunión de una hora: 16 puntos con 35000).
MAX_CHUNK_CHARS = 12000
OVERLAP_LINES = 2
# Parte de las raíces del punto más corto que debe estar en el otro para que sean el mismo.
SAME_POINT_RATIO = 0.8
STEM_CHARS = 5
# Si un punto sale repetido en varios apartados, se queda en el primero de estos que tenga:
# el modelo tiende a meterlo todo en requerimientos o tareas y se perdían.
PREFERRED = ("fechas_plazos", "decisiones", "advertencias")

SYSTEM_PROMPT = (
    "Lees la transcripción de un trozo de una reunión de trabajo y extraes sus puntos "
    "importantes. Cada línea empieza con el minuto en que se dijo, entre corchetes.\n\n"
    "Apartados (definición y un ejemplo):\n"
    + "".join(f"- {c.key}: {c.meaning}. Ejemplo: «{c.example}».\n" for c in CATEGORIES)
    + "\nReglas:\n"
    "- Escribe cada punto en español, en una frase corta y clara (máximo 25 palabras) que "
    "se entienda sin haber oído la reunión.\n"
    "- No pongas nombres de personas ni digas quién lo dijo o quién lo hará (cliente, "
    "desarrollador, jefe…): escribe solo el contenido, de forma impersonal. Por ejemplo, "
    "«Laura enviará el presupuesto» se escribe «Enviar el presupuesto».\n"
    "- Cuando se muestra el sistema en una demostración, lo que solo se narra o se describe "
    "(«aquí le damos clic», «en esta pantalla aparecen los libros») no es un punto. Solo lo es "
    "si alguien pide un cambio, pregunta algo, advierte de algo, acuerda algo o se "
    "compromete a algo.\n"
    "- Lo que el sistema ya hace y solo se muestra no es un requerimiento. Lo que se pide que "
    "el sistema haga es requerimiento (o arreglo, si corrige algo que ya existe), nunca "
    "tarea: una tarea es algo que una persona hará.\n"
    "- Antes de elegir requerimientos, tareas o ideas, revisa: si se dice que quedó "
    "acordado, es decisión aunque sea sobre el sistema; si menciona un día, una fecha o un "
    "plazo, va en fechas_plazos aunque también sea una tarea; si avisa de un riesgo o un "
    "problema posible, es advertencia.\n"
    "- Lo que no se sabe o no se decidió va en dudas, no en tareas ni en decisiones.\n"
    "- \"minuto\": el tiempo entre corchetes de la línea donde se dijo, copiado tal cual "
    "(por ejemplo \"12:34\").\n"
    "- Solo lo que se dice en el texto; no inventes nada. Saludos, charla y relleno no son "
    "puntos.\n"
    "- \"apartado\": uno solo, el que mejor describe el punto según las definiciones. Cada "
    "idea va una sola vez: no la repitas en otro apartado ni con otras palabras.\n"
    "- No hace falta que haya puntos de todos los apartados."
)
USER_PREFIX = "Transcripción:\n"

_ITEM = {
    "type": "object",
    # El minuto primero: el modelo elige la frase, la resume y después decide su apartado.
    "properties": {"minuto": {"type": "string"}, "texto": {"type": "string"},
                   "apartado": {"type": "string", "enum": [c.key for c in CATEGORIES]}},
    "required": ["minuto", "texto", "apartado"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {"puntos": {"type": "array", "items": _ITEM}},
    "required": ["puntos"],
    "additionalProperties": False,
}


def output_tokens(context_tokens: int) -> int:
    return max(MIN_OUTPUT_TOKENS, context_tokens // 8)


def chunk_chars(context_tokens: int, system_prompt: str = SYSTEM_PROMPT) -> int:
    """Caracteres de transcripción por trozo que caben con el prompt y la respuesta."""
    prompt = (len(system_prompt) + len(USER_PREFIX)) / CHARS_PER_TOKEN
    free = context_tokens - output_tokens(context_tokens) - TEMPLATE_TOKENS - prompt
    return min(MAX_CHUNK_CHARS, max(MIN_CHUNK_CHARS, int(free * CHARS_PER_TOKEN * CHUNK_FILL)))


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
    items = answer.get("puntos")
    for item in items if isinstance(items, list) else []:
        if (not isinstance(item, dict) or not isinstance(item.get("texto"), str)
                or item.get("apartado") not in _ORDER):
            continue
        minute = item.get("minuto")
        start = locate(minute if isinstance(minute, str) else "", lines)
        points.append(Point(item["apartado"], " ".join(item["texto"].split()), start))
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


def _rank(category: str) -> int:
    return PREFERRED.index(category) if category in PREFERRED else len(PREFERRED)


def merge_points(points: Iterable[Point]) -> list[Point]:
    """Quita los repetidos, también entre apartados: cada punto queda en un solo apartado,
    con el minuto más temprano y el texto más completo. El apartado es el de la primera vez
    que salió, salvo que otra vez saliera en uno de PREFERRED. Devuelve por apartado y,
    dentro, por minuto."""
    kept: list[Point] = []
    norms: list[str] = []
    for point in sorted(points, key=lambda p: p.start_us):
        norm = _normalize(point.text)
        if len(norm) < 3 or point.category not in _ORDER:
            continue
        for index, previous in enumerate(kept):
            if _same(norms[index], norm):
                if len(norm) > len(norms[index]):
                    kept[index] = dataclasses.replace(kept[index], text=point.text)
                    norms[index] = norm
                if _rank(point.category) < _rank(previous.category):
                    kept[index] = dataclasses.replace(kept[index], category=point.category)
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


# --- Pasada de plazos -------------------------------------------------------------
# En la pasada general el modelo casi nunca sacaba plazos: se pierden entre todo lo demás.
# Aquí se le dan solo los tramos donde se dice algún tiempo, para que saque los plazos.

_NUMBER = r"(?:un|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|quince|veinte|\d+)"
_MONTHS = ("enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre"
           "|noviembre|diciembre")
TIME_WORDS = re.compile(
    r"(?<!\w)(?:"
    r"lunes|martes|mi[ée]rcoles|jueves|viernes|s[áa]bado|domingo"
    r"|(?:pasado\s+)?mañana"
    r"|(?:pr[óo]xima|siguiente|otra)\s+semana|semana\s+que\s+viene"
    r"|fin(?:al)?(?:es)?\s+de\s+(?:mes|semana|año)"
    rf"|{_NUMBER}\s+(?:d[íi]as?|semanas?|mes(?:es)?|horas?)"
    rf"|\d{{1,2}}\s+de\s+(?:{_MONTHS})|\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?"
    rf"|(?:en|para|antes\s+de|a\s+finales\s+de|a\s+principios\s+de)\s+(?:{_MONTHS})"
    r")(?!\w)",
    re.IGNORECASE)
DEADLINE_CONTEXT = 1  # frases de antes y de después que acompañan a la que dice un tiempo

DEADLINE_PROMPT = (
    "Lees tramos sueltos de la transcripción de una reunión de trabajo; en cada uno alguien "
    "menciona un día, una fecha o un tiempo. Cada línea empieza con el minuto en que se dijo, "
    "entre corchetes.\n\n"
    "Extrae solo los plazos y las fechas que importan para después de la reunión: entregas, "
    "próximas reuniones, fechas límite, cuándo se hará, se enviará o se revisará algo.\n\n"
    "Reglas:\n"
    "- Cada punto dice qué pasará y cuándo, en español, en una frase corta y clara (máximo "
    "25 palabras), de forma impersonal y sin nombres de personas. Ejemplo: «Volver a reunirse "
    "la próxima semana para resolver dudas».\n"
    "- No es un plazo cuando el tiempo solo describe cómo se trabaja siempre o es un ejemplo "
    "(«las plantas se riegan los lunes y los jueves», «la ficha lleva la fecha de hoy»): no lo "
    "pongas.\n"
    "- \"minuto\": el tiempo entre corchetes de la línea donde se dijo, copiado tal cual.\n"
    "- Solo lo que se dice en el texto; no inventes nada. Si no hay ningún plazo, devuelve la "
    "lista vacía."
)
DEADLINE_PREFIX = "Tramos:\n"
DEADLINE_SCHEMA = {
    "type": "object",
    "properties": {"puntos": {"type": "array", "items": {
        "type": "object",
        "properties": {"minuto": {"type": "string"}, "texto": {"type": "string"}},
        "required": ["minuto", "texto"],
        "additionalProperties": False,
    }}},
    "required": ["puntos"],
    "additionalProperties": False,
}


def deadline_spans(lines: Sequence[Line], context: int = DEADLINE_CONTEXT) -> list[tuple[int, int]]:
    """Tramos (inicio y fin, sin incluir) alrededor de las frases que dicen un tiempo; los
    que se tocan o se solapan se juntan."""
    spans: list[tuple[int, int]] = []
    for index, line in enumerate(lines):
        if not TIME_WORDS.search(line.text):
            continue
        start, end = max(0, index - context), min(len(lines), index + context + 1)
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def deadline_batches(lines: Sequence[Line], max_chars: int) -> list[list[list[Line]]]:
    """Los tramos con tiempos, agrupados en peticiones de hasta ``max_chars``."""
    batches: list[list[list[Line]]] = []
    size = 0
    for start, end in deadline_spans(lines):
        span = list(lines[start:end])
        length = len(format_chunk(span)) + 16
        if not batches or size + length > max_chars:
            batches.append([])
            size = 0
        batches[-1].append(span)
        size += length
    return batches


def format_spans(spans: Sequence[Sequence[Line]]) -> str:
    return "\n\n".join(f"Tramo {n}:\n{format_chunk(span)}" for n, span in enumerate(spans, 1))


def _ask_deadlines(config: LLMConfig, spans: Sequence[Sequence[Line]],
                   cancel: threading.Event) -> list[Point]:
    messages = [{"role": "system", "content": DEADLINE_PROMPT},
                {"role": "user", "content": DEADLINE_PREFIX + format_spans(spans)}]
    try:
        answer = chat_json(config, messages, DEADLINE_SCHEMA, cancel)
    except LLMTruncated:
        if len(spans) < 2:
            raise
        half = len(spans) // 2
        return (_ask_deadlines(config, spans[:half], cancel)
                + _ask_deadlines(config, spans[half:], cancel))
    lines = [line for span in spans for line in span]
    items = answer.get("puntos")
    points = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and isinstance(item.get("texto"), str) and item["texto"].strip():
            minute = item.get("minuto")
            points.append(Point("fechas_plazos", " ".join(item["texto"].split()),
                                locate(minute if isinstance(minute, str) else "", lines)))
    return points


MAIN_MIN = 5
MAIN_MAX = 10
MAIN_OUTPUT_TOKENS = 256
# «Lo principal» se elige por tramos de la reunión de igual duración, cada uno con su parte
# de MAIN_MAX: de una sola lista, el modelo elegía casi todo del principio.
MAIN_MAX_BLOCKS = 5
MAIN_POINTS_PER_BLOCK = 8  # menos puntos por tramo, menos tramos


def main_prompt(lowest: int, highest: int, single: bool) -> str:
    where = ("de una reunión de trabajo" if single
             else "de un tramo de una reunión de trabajo")
    return (
        f"Recibes la lista numerada de los puntos que salieron {where}, cada uno con su "
        f"minuto y su apartado. Elige los más importantes, entre {lowest} y {highest}: "
        f"{MAIN.meaning}. Prefiere decisiones tomadas, requerimientos clave, compromisos con "
        "fecha y riesgos graves; deja fuera detalles y lo que se repite. El orden de la lista "
        "es solo el del minuto y no indica importancia. Devuelve solo sus números."
    )
MAIN_SCHEMA = {
    "type": "object",
    "properties": {"principales": {"type": "array", "items": {"type": "integer"}}},
    "required": ["principales"],
    "additionalProperties": False,
}
_LABELS = {c.key: c.label for c in CATEGORIES}


def format_listing(points: Sequence[Point]) -> str:
    return "\n".join(f"{n}. [{format_time(p.start_us)}] ({_LABELS[p.category]}) {p.text}"
                     for n, p in enumerate(points, 1))


def main_blocks(points: Sequence[Point]) -> tuple[int, list[list[int]]]:
    """Cuántos tramos de igual duración tiene la reunión y los índices de los puntos de
    cada tramo, por minuto. Los tramos sin puntos no se devuelven."""
    count = max(1, min(MAIN_MAX_BLOCKS, len(points) // MAIN_POINTS_PER_BLOCK))
    first = min(p.start_us for p in points)
    span = max(1, max(p.start_us for p in points) - first)
    blocks: list[list[int]] = [[] for _ in range(count)]
    for index in sorted(range(len(points)), key=lambda i: points[i].start_us):
        blocks[min(count - 1, (points[index].start_us - first) * count // span)].append(index)
    return count, [block for block in blocks if block]


def _choose(block: Sequence[Point], lowest: int, highest: int, single: bool,
            config: LLMConfig, cancel: threading.Event) -> list[int]:
    """Índices (en ``block``) que el modelo elige como principales; ninguno si falla."""
    messages = [{"role": "system", "content": main_prompt(lowest, highest, single)},
                {"role": "user", "content": "Puntos:\n" + format_listing(block)}]
    try:
        answer = chat_json(dataclasses.replace(config, max_tokens=MAIN_OUTPUT_TOKENS),
                           messages, MAIN_SCHEMA, cancel)
    except LLMCancelled:
        raise
    except LLMError:
        return []
    chosen: list[int] = []
    numbers = answer.get("principales")
    for number in numbers if isinstance(numbers, list) else []:
        if (isinstance(number, int) and not isinstance(number, bool)
                and 1 <= number <= len(block) and number - 1 not in chosen):
            chosen.append(number - 1)
    return chosen[:highest]


def mark_main(points: Sequence[Point], config: LLMConfig, cancel: threading.Event,
              on_block: Callable[[float], None] = lambda _f: None) -> list[Point]:
    """Segunda pasada: el modelo elige los puntos de «Lo principal», tramo por tramo de la
    reunión para que salgan de toda ella. ``on_block`` recibe la parte hecha (0 a 1).

    Con pocos puntos no hace falta (sería repetirlos todos). Si un tramo falla, se queda
    sin principales: los puntos ya se extrajeron y no se pierden."""
    if len(points) <= MAIN_MIN:
        return list(points)
    count, blocks = main_blocks(points)
    highest = MAIN_MAX // count
    lowest = max(1, MAIN_MIN // count)
    picked: set[int] = set()
    for done, block in enumerate(blocks, 1):
        if cancel.is_set():
            raise LLMCancelled("Cancelado")
        chosen = _choose([points[i] for i in block], min(lowest, len(block)),
                         min(highest, len(block)), count == 1, config, cancel)
        picked.update(block[i] for i in chosen)
        on_block(done / len(blocks))
    return [dataclasses.replace(p, main=True) if i in picked else p for i, p in enumerate(points)]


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
    batches = deadline_batches(lines, chunk_chars(context, DEADLINE_PROMPT))
    found: list[Point] = []
    done = 0
    steps = len(chunks) + len(batches) + 1  # y la pasada de «Lo principal»
    on_progress(0.0)
    for index, chunk in enumerate(chunks):
        if cancel.is_set():
            raise LLMCancelled("Cancelado")
        on_status(f"Buscando puntos importantes (parte {index + 1} de {len(chunks)})…")
        found.extend(_ask(config, chunk, cancel))
        done += 1
        on_progress(done / steps)
    for index, batch in enumerate(batches):
        if cancel.is_set():
            raise LLMCancelled("Cancelado")
        on_status(f"Buscando fechas y plazos (parte {index + 1} de {len(batches)})…")
        found.extend(_ask_deadlines(config, batch, cancel))
        done += 1
        on_progress(done / steps)
    if cancel.is_set():
        raise LLMCancelled("Cancelado")
    on_status("Eligiendo lo principal…")
    points = mark_main(merge_points(found), config, cancel,
                       on_block=lambda part: on_progress((done + part) / steps))
    on_progress(1.0)
    return points
