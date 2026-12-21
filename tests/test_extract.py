"""Extracción de puntos con el modelo simulado (sin LM Studio)."""

import dataclasses
import threading

import pytest

from meetia.ai import extract
from meetia.ai.extract import (
    CATEGORIES,
    CHARS_PER_TOKEN,
    DEADLINE_PREFIX,
    DEADLINE_PROMPT,
    DEADLINE_SCHEMA,
    TIME_WORDS,
    MAIN_MAX,
    MAIN_MAX_BLOCKS,
    MAIN_MIN,
    MAIN_OUTPUT_TOKENS,
    MAIN_SCHEMA,
    MAX_CHUNK_CHARS,
    SCHEMA,
    SYSTEM_PROMPT,
    TEMPLATE_TOKENS,
    USER_PREFIX,
    Point,
    chunk_chars,
    deadline_batches,
    deadline_spans,
    extract_points,
    format_spans,
    format_chunk,
    format_listing,
    locate,
    main_blocks,
    mark_main,
    merge_points,
    output_tokens,
    parse_answer,
    parse_time,
    sections,
    split_chunks,
)
from meetia.ai.lmstudio import LLMCancelled, LLMConfig, LLMTruncated
from meetia.core.transcript import Line

S = 1_000_000
DISTINCT = ["Migrar la base de datos", "Cambiar el color del logo", "Contratar un diseñador",
            "Publicar la versión beta", "Comprar más servidores", "Traducir la web al inglés"]
CONFIG = LLMConfig(base_url="http://127.0.0.1:9/v1", model="m")


def line(second: int, text: str = "texto de relleno") -> Line:
    return Line(second * S, second * S + S // 2, text)


@pytest.fixture(autouse=True)
def loaded_model(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """El modelo ya está cargado en LM Studio con el contexto de ``loaded_model[0]``."""
    context = [4096]
    monkeypatch.setattr(extract, "prepare_model", lambda config: context[0])
    return context


@pytest.mark.parametrize("context", [4096, 8192, 16384, 32768])
def test_prompt_and_chunk_fit_the_context(context: int) -> None:
    prompt_chars = len(SYSTEM_PROMPT) + len(USER_PREFIX) + chunk_chars(context)
    assert prompt_chars / CHARS_PER_TOKEN + output_tokens(context) + TEMPLATE_TOKENS <= context


def test_bigger_context_means_bigger_chunks_and_answers() -> None:
    assert 4500 < chunk_chars(4096) < chunk_chars(16384) == chunk_chars(32768) == MAX_CHUNK_CHARS
    assert output_tokens(4096) == 1024 and output_tokens(16384) == 2048


def test_schema_asks_for_one_category_per_point() -> None:
    item = SCHEMA["properties"]["puntos"]["items"]
    assert SCHEMA["required"] == ["puntos"]
    assert item["required"] == ["minuto", "texto", "apartado"]
    assert item["properties"]["apartado"]["enum"] == [c.key for c in CATEGORIES]
    assert all(f"- {c.key}: {c.meaning}. Ejemplo: «{c.example}»." in SYSTEM_PROMPT
               for c in CATEGORIES)
    assert "demostración" in SYSTEM_PROMPT


def test_chunks_fit_overlap_and_cover_everything() -> None:
    lines = [line(i, f"frase número {i} " + "x" * 30) for i in range(40)]
    chunks = split_chunks(lines, max_chars=400, overlap=2)
    assert len(chunks) > 3
    assert all(len(format_chunk(c)) <= 400 for c in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        assert current[:2] == previous[-2:]
    assert chunks[0][0] == lines[0] and chunks[-1][-1] == lines[-1]
    assert {l for c in chunks for l in c} == set(lines)


def test_short_transcript_is_one_chunk_and_long_line_is_not_lost() -> None:
    assert split_chunks([line(0), line(1)], max_chars=6000) == [[line(0), line(1)]]
    huge = line(5, "y" * 500)
    assert split_chunks([huge, line(6)], max_chars=100) == [[huge], [line(6)]]


def test_parse_time() -> None:
    assert parse_time("1:05") == 65
    assert parse_time("[12:34]") == 754
    assert parse_time(" 1:02:03 ") == 3723
    assert parse_time("minuto 3") is None


def test_locate_snaps_to_the_nearest_line_of_the_chunk() -> None:
    lines = [line(60), line(75), line(120)]
    assert locate("1:15", lines) == 75 * S
    assert locate("1:20", lines) == 75 * S
    assert locate("9:00", lines) == 120 * S  # fuera del trozo: la frase más cercana
    assert locate("no sé", lines) == 60 * S


def test_parse_answer_ignores_malformed_items() -> None:
    lines = [line(10), line(20)]
    answer = {"puntos": [
        {"minuto": "0:20", "texto": "  Enviar   el presupuesto ", "apartado": "tareas"},
        {"minuto": "0:10", "apartado": "ideas"}, "basura",
        {"minuto": "0:10", "texto": "categoría inventada", "apartado": "otra"},
        {"minuto": "0:10", "texto": "sin apartado"},
        {"texto": "Revisar el logo", "apartado": "arreglos"},
    ]}
    assert parse_answer(answer, lines) == [Point("tareas", "Enviar el presupuesto", 20 * S),
                                           Point("arreglos", "Revisar el logo", 10 * S)]
    assert parse_answer({"puntos": "no es lista"}, lines) == []
    assert parse_answer({"tareas": []}, lines) == []


def test_merge_leaves_each_point_in_one_category() -> None:
    points = [
        Point("tareas", "Enviar el presupuesto al cliente el viernes", 300 * S),
        Point("tareas", "Enviar el presupuesto", 100 * S),
        Point("tareas", "Enviar el presupuesto.", 110 * S),
        Point("fechas_plazos", "Enviar el presupuesto el viernes", 300 * S),
        Point("decisiones", "Revisar el diseño de la portada", 210 * S),
        Point("tareas", "Revisar el diseño de la portada", 200 * S),
        Point("requerimientos", "La app debe funcionar sin conexión", 50 * S),
        Point("ideas", "ok", 60 * S),
    ]
    # Repetido en fechas o decisiones, el punto se queda allí con su primer minuto.
    assert merge_points(points) == [
        Point("requerimientos", "La app debe funcionar sin conexión", 50 * S),
        Point("decisiones", "Revisar el diseño de la portada", 200 * S),
        Point("fechas_plazos", "Enviar el presupuesto al cliente el viernes", 100 * S),
    ]


def test_merge_keeps_warnings_decisions_and_dates() -> None:
    points = [
        Point("requerimientos", "Guardar copia de los pedidos cada noche", 10 * S),
        Point("advertencias", "Si no se guarda copia de los pedidos cada noche", 20 * S),
        Point("advertencias", "El servidor actual no aguanta más usuarios", 30 * S),
        Point("tareas", "El servidor actual no aguanta más usuarios", 40 * S),
        Point("fechas_plazos", "Entregar el módulo de envíos el lunes", 50 * S),
        Point("decisiones", "Entregar el módulo de envíos el lunes", 60 * S),
    ]
    assert [(p.category, p.start_us // S) for p in merge_points(points)] == [
        ("advertencias", 10), ("advertencias", 30), ("fechas_plazos", 50)]


def test_prompt_lets_agreements_dates_and_risks_out_of_requirements() -> None:
    assert "es decisión aunque sea sobre el sistema" in SYSTEM_PROMPT
    assert "va en fechas_plazos aunque también sea una tarea" in SYSTEM_PROMPT
    assert "es advertencia" in SYSTEM_PROMPT
    assert "sin fecha o plazo concreto" not in SYSTEM_PROMPT


def test_merge_matches_without_accents_or_case() -> None:
    points = [Point("decisiones", "Se usará PostgreSQL como base de datos", 10 * S),
              Point("decisiones", "se usara postgresql como base de datos", 20 * S)]
    assert merge_points(points) == [points[0]]


def test_merge_matches_the_same_point_with_more_detail() -> None:
    points = [Point("tareas", "Preparar el diseño de la página de inicio", 140 * S),
              Point("tareas", "Se preparará el diseño de la página de inicio para el jueves 14", 152 * S),
              Point("tareas", "Revisar el diseño de la página de contacto", 160 * S),
              Point("tareas", "Enviar el presupuesto al cliente", 170 * S),
              Point("tareas", "Revisar el presupuesto del cliente", 180 * S)]
    assert merge_points(points) == [
        Point("tareas", "Se preparará el diseño de la página de inicio para el jueves 14", 140 * S),
        *points[2:]]


def test_extract_points_joins_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [line(i * 10, f"frase {i} " + "z" * 40) for i in range(300)]
    calls: list[str] = []

    def fake(config, messages, schema, cancel):
        assert config.max_tokens == output_tokens(4096) and schema is SCHEMA
        text = messages[1]["content"]
        calls.append(text)
        first = text.splitlines()[1]  # [m:ss] de la primera frase del trozo
        minute = first[1:first.index("]")]
        return {"puntos": [
            {"minuto": minute, "texto": "Preparar la demo para el cliente", "apartado": "tareas"},
            {"minuto": minute, "texto": DISTINCT[len(calls)], "apartado": "decisiones"},
        ]}

    monkeypatch.setattr(extract, "chat_json", fake)
    progress: list[float] = []
    statuses: list[str] = []
    points = extract_points(lines, CONFIG, threading.Event(), progress.append, statuses.append)

    assert len(calls) > 1 and all(len(c) < chunk_chars(4096) + 100 for c in calls)
    # Con 5 puntos o menos no hay segunda pasada.
    assert len(calls) + 1 <= MAIN_MIN
    assert progress[0] == 0.0 and progress[-1] == 1.0 and len(progress) == len(calls) + 2
    assert statuses[-2].endswith(f"(parte {len(calls)} de {len(calls)})…")
    assert statuses[-1] == "Eligiendo lo principal…"
    tareas = [p for p in points if p.category == "tareas"]
    assert tareas == [Point("tareas", "Preparar la demo para el cliente", 0)]
    decisiones = [p for p in points if p.category == "decisiones"]
    assert len(decisiones) == len(calls)
    assert [p.category for p in points] == ["decisiones"] * len(calls) + ["tareas"]


def test_chunks_follow_the_context_of_the_loaded_model(monkeypatch: pytest.MonkeyPatch,
                                                       loaded_model: list[int]) -> None:
    lines = [line(i * 10, f"frase {i} " + "z" * 40) for i in range(150)]

    def count_calls(context: int) -> list[int]:
        loaded_model[0] = context
        budgets: list[int] = []

        def fake(config, messages, schema, cancel):
            budgets.append(config.max_tokens)
            return {}

        monkeypatch.setattr(extract, "chat_json", fake)
        extract_points(lines, CONFIG, threading.Event())
        return budgets

    assert count_calls(16384) == [2048]
    assert count_calls(4096) == [1024] * len(split_chunks(lines, chunk_chars(4096))) != [1024]


def test_truncated_answer_is_retried_in_halves(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [line(i) for i in range(8)]
    sizes: list[int] = []

    def fake(config, messages, schema, cancel):
        count = len(messages[1]["content"].splitlines()) - 1
        sizes.append(count)
        if count > 2:
            raise LLMTruncated("cortada")
        return {"puntos": [{"minuto": f"0:0{count}", "apartado": "ideas",
                            "texto": DISTINCT[len(sizes) % len(DISTINCT)]}]}

    monkeypatch.setattr(extract, "chat_json", fake)
    points = extract_points(lines, CONFIG, threading.Event())
    assert sizes == [8, 4, 2, 2, 4, 2, 2]
    assert len(points) == 4


MANY = [Point("tareas", text, n * 60 * S) for n, text in enumerate(DISTINCT + [
    "Revisar contratos pendientes", "Llamar al proveedor eléctrico", "Diseñar nuevas tarjetas",
    "Regar las plantas del jardín", "Mover los estantes a la sala", "Forrar los libros nuevos"], 1)]


def test_main_points_are_chosen_by_number(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[list[dict]] = []

    def fake(config, messages, schema, cancel):
        asked.append(messages)
        assert schema is MAIN_SCHEMA and config.max_tokens == MAIN_OUTPUT_TOKENS
        # Repetidos, fuera de rango, booleanos y de más: solo cuentan los 10 primeros válidos.
        return {"principales": [3, 3, 0, 13, True, "2", 12, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]}

    monkeypatch.setattr(extract, "chat_json", fake)
    marked = mark_main(MANY, CONFIG, threading.Event())
    assert [p.main for p in marked] == [True] * 9 + [False, False, True]
    assert [dataclasses.replace(p, main=False) for p in marked] == MANY
    listing = asked[0][1]["content"]
    assert listing.splitlines()[1] == "1. [1:00] (Tareas) Migrar la base de datos"
    assert format_listing(MANY[:1]) in listing


def test_main_points_come_from_every_part_of_the_meeting(monkeypatch: pytest.MonkeyPatch) -> None:
    # 40 puntos en una hora, ordenados por apartado como los deja merge_points.
    points = sorted([Point("tareas" if n % 2 else "requerimientos", f"Punto {n}", n * 90 * S)
                     for n in range(40)], key=lambda p: p.category != "requerimientos")
    count, blocks = main_blocks(points)
    assert count == MAIN_MAX_BLOCKS == len(blocks)
    starts = [[points[i].start_us for i in block] for block in blocks]
    assert all(s == sorted(s) for s in starts)  # cada tramo, por minuto
    assert all(a[-1] < b[0] for a, b in zip(starts, starts[1:]))
    listings: list[str] = []

    def fake(config, messages, schema, cancel):
        listings.append(messages[1]["content"])
        assert "entre 1 y 2" in messages[0]["content"] and "tramo" in messages[0]["content"]
        return {"principales": [1, 2, 3]}  # el tercero sobra: el cupo es 2 por tramo

    monkeypatch.setattr(extract, "chat_json", fake)
    parts: list[float] = []
    marked = mark_main(points, CONFIG, threading.Event(), parts.append)
    assert parts == [0.2, 0.4, 0.6, 0.8, 1.0]
    main = sorted(p.start_us for p in marked if p.main)
    assert main == sorted(points[block[i]].start_us for block in blocks for i in (0, 1))
    assert len(main) == MAIN_MAX
    assert listings[0].splitlines()[1].startswith("1. [0:00] (Requerimientos)")
    assert listings[0].splitlines()[2].startswith("2. [1:30] (Tareas)")


def test_failed_part_keeps_the_main_points_of_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    points = [Point("tareas", f"Tarea número {n} " + "v" * n, n * 60 * S) for n in range(16)]
    answers = iter([LLMTruncated("cortada"), {"principales": [8]}])

    def fake(config, messages, schema, cancel):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(extract, "chat_json", fake)
    assert [p.start_us // S for p in mark_main(points, CONFIG, threading.Event()) if p.main] == [900]


def test_few_points_need_no_second_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extract, "chat_json", lambda *a: pytest.fail("no debía preguntar"))
    assert mark_main(MANY[:MAIN_MIN], CONFIG, threading.Event()) == MANY[:MAIN_MIN]


def test_failed_second_pass_keeps_the_points(monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(*args):
        raise LLMTruncated("cortada")

    monkeypatch.setattr(extract, "chat_json", fails)
    assert mark_main(MANY, CONFIG, threading.Event()) == MANY

    def cancelled(*args):
        raise LLMCancelled("Cancelado")

    monkeypatch.setattr(extract, "chat_json", cancelled)
    with pytest.raises(LLMCancelled):
        mark_main(MANY, CONFIG, threading.Event())


def test_extract_points_marks_the_main_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [line(i * 60) for i in range(12)]

    def fake(config, messages, schema, cancel):
        if schema is MAIN_SCHEMA:
            return {"principales": [2]}
        return {"puntos": [{"minuto": f"{n}:00", "texto": p.text, "apartado": "tareas"}
                           for n, p in enumerate(MANY)]}

    monkeypatch.setattr(extract, "chat_json", fake)
    points = extract_points(lines, CONFIG, threading.Event())
    assert [p.text for p in points if p.main] == [MANY[1].text]


def test_sections_put_the_main_points_first() -> None:
    points = [Point("tareas", "Enviar el presupuesto", 90 * S, main=True),
              Point("requerimientos", "Pagar con tarjeta", 30 * S),
              Point("decisiones", "Usar Stripe", 10 * S, main=True)]
    assert [(c.key, [p.text for p in items]) for c, items in sections(points)] == [
        ("principal", ["Usar Stripe", "Enviar el presupuesto"]),
        ("requerimientos", ["Pagar con tarjeta"]),
        ("decisiones", ["Usar Stripe"]),
        ("tareas", ["Enviar el presupuesto"]),
    ]
    assert sections(points[1:2]) == [(CATEGORIES[0], points[1:2])]


@pytest.mark.parametrize("text", [
    "nos vemos el lunes", "para el Miércoles", "mañana lo reviso", "pasado mañana",
    "la próxima semana volvemos", "la semana que viene", "a fin de mes", "en dos semanas",
    "una semana, dos semanas más", "en 3 días", "dentro de un mes", "el 27 de octubre",
    "el 3/12", "antes de diciembre", "para enero"])
def test_time_words_are_found(text: str) -> None:
    assert TIME_WORDS.search(text)


@pytest.mark.parametrize("text", [
    "estamos en la semana 12", "la fecha de caducidad", "hoy no", "las mañanas son tranquilas",
    "el número de semana", "mayo"])
def test_other_words_are_not_time(text: str) -> None:
    assert not TIME_WORDS.search(text)


def test_deadline_spans_take_the_lines_around_and_join_them() -> None:
    texts = ["hola", "lo vemos", "el lunes", "sí", "nada", "nada", "en dos semanas", "ok",
             "nada", "nada", "mañana", "listo", "el viernes"]
    lines = [line(i, t) for i, t in enumerate(texts)]
    assert deadline_spans(lines) == [(1, 4), (5, 8), (9, 13)]
    assert deadline_spans(lines[:1]) == []
    batches = deadline_batches(lines, max_chars=10_000)
    assert [[len(span) for span in batch] for batch in batches] == [[3, 3, 4]]
    assert len(deadline_batches(lines, max_chars=60)) == 3
    assert format_spans(batches[0][:2]).splitlines()[:2] == ["Tramo 1:", "[0:01] lo vemos"]


def test_deadlines_get_their_own_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [line(i * 60, f"frase normal {i}") for i in range(20)]
    lines[12] = line(720, "lo hablamos la próxima semana")
    asked: list[str] = []

    def fake(config, messages, schema, cancel):
        if schema is DEADLINE_SCHEMA:
            asked.append(messages[1]["content"])
            assert messages[0]["content"] == DEADLINE_PROMPT
            return {"puntos": [{"minuto": "12:00", "texto": " Volver a  reunirse la próxima semana "},
                               {"minuto": "12:00", "texto": "  "}, "basura"]}
        if schema is SCHEMA:
            return {"puntos": [{"minuto": "12:00", "texto": "Volver a reunirse la próxima semana",
                                "apartado": "tareas"}]}
        return {"principales": []}

    monkeypatch.setattr(extract, "chat_json", fake)
    statuses: list[str] = []
    points = extract_points(lines, CONFIG, threading.Event(), on_status=statuses.append)
    # Solo el tramo con el tiempo, con una frase antes y otra después.
    assert asked == [DEADLINE_PREFIX + "Tramo 1:\n[11:00] frase normal 11\n"
                     "[12:00] lo hablamos la próxima semana\n[13:00] frase normal 13"]
    assert "Buscando fechas y plazos (parte 1 de 1)…" in statuses
    # El mismo punto salió como tarea en la pasada general: queda en fechas.
    assert points == [Point("fechas_plazos", "Volver a reunirse la próxima semana", 720 * S)]


def test_no_time_words_means_no_deadline_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    schemas = []
    monkeypatch.setattr(extract, "chat_json", lambda c, m, schema, x: schemas.append(schema) or {})
    extract_points([line(0), line(1)], CONFIG, threading.Event())
    assert schemas == [SCHEMA]


def test_cancel_before_asking(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extract, "chat_json", lambda *a: pytest.fail("no debía preguntar"))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(LLMCancelled):
        extract_points([line(0)], CONFIG, cancel)


def test_empty_transcript() -> None:
    assert extract_points([], CONFIG, threading.Event()) == []
