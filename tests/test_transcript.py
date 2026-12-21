from meetia.core.transcript import (
    Line,
    Transcript,
    Word,
    format_time,
    group_lines,
    is_doubt_candidate,
    line_at,
    line_doubts,
    line_spans,
    replace_line,
)

S = 1_000_000


def w(text: str, start: float, end: float) -> Word:
    return Word(text, round(start * S), round(end * S))


def test_lines_break_at_pauses_and_sentence_ends() -> None:
    words = [w("Hola", 0, 0.3), w("a", 0.35, 0.4), w("todos.", 0.45, 0.8),
             w("Empezamos", 0.9, 1.3), w("ya", 1.35, 1.5),
             w("Siguiente", 3.0, 3.4), w("tema", 3.45, 3.8)]
    lines = group_lines(words)
    assert [l.text for l in lines] == ["Hola a todos.", "Empezamos ya", "Siguiente tema"]
    assert lines[1].start_us == round(0.9 * S) and lines[1].end_us == round(1.5 * S)


def test_long_speech_is_split() -> None:
    words = [w(f"p{i}", i * 0.3, i * 0.3 + 0.2) for i in range(100)]
    lines = group_lines(words, max_words=40)
    assert [len(l.text.split()) for l in lines] == [40, 40, 20]


def test_empty() -> None:
    assert group_lines([]) == []
    assert Transcript("es", "small", ()).duration_us == 0


def test_format_time() -> None:
    assert format_time(0) == "0:00"
    assert format_time(65 * S + 999_999) == "1:05"
    assert format_time(3723 * S) == "1:02:03"


def test_round_trip() -> None:
    t = Transcript("es", "large-v3-turbo", (w("Hola", 0, 0.5), w("qué", 0.6, 0.8)))
    assert Transcript.from_dict(t.to_dict()) == t


def test_word_confidence_round_trip_and_old_transcripts() -> None:
    t = Transcript("es", "small", (Word("hola", 0, 1, 0.97), Word("Zorzal", 2, 3, 0.214),
                                   Word("ya", 4, 5)))
    data = t.to_dict()
    assert data["words"][1] == {"t": "Zorzal", "s": 2, "e": 3, "p": 0.214}
    assert "p" not in data["words"][2]
    assert Transcript.from_dict(data) == t
    # Guardada antes de que existiera la confianza: se lee sin ella.
    old = {"language": "es", "model": "small", "words": [{"t": "hola", "s": 0, "e": 1}]}
    assert Transcript.from_dict(old).words == (Word("hola", 0, 1),)
    assert Word.from_dict({"t": "x", "s": 0, "e": 1, "p": True}).prob is None


def test_doubtful_words_of_each_line() -> None:
    words = [Word("Hola.", 0, 1, 0.3), Word("Habla", 2, 3, 0.95), Word("Sorsal", 4, 5, 0.42),
             Word("hoy", 6, 7), Word("tarde.", 8, 9, 0.5)]
    lines = group_lines(words)
    doubts = line_doubts(words, 0.5)
    assert doubts == [[(0, 5)], [(6, 12)]]
    assert lines[1].text[6:12] == "Sorsal"
    assert line_doubts(words, 0.0) == [[], []]  # 0 %: no se subraya nada
    assert line_doubts(words, 0.51)[1] == [(6, 12), (17, 23)]  # sin confianza («hoy»), nunca


def test_short_and_common_words_are_never_doubtful() -> None:
    words = [Word(text, i * 10, i * 10 + 5, 0.1) for i, text in enumerate(
        ["Pero", "no", "o", "y", "es", "para", "voy", "«Eso»", "¿cómo", "nosotros", "Sorsal,",
         "estantes."])]
    (ranges,) = line_doubts(words, 0.5)
    text = group_lines(words)[0].text
    assert [text[a:b] for a, b in ranges] == ["Sorsal,", "estantes."]
    assert is_doubt_candidate("Zorzal") and not is_doubt_candidate("¡Pues!")
    assert not is_doubt_candidate("hay") and is_doubt_candidate("hoyo")


def test_short_acronyms_in_capitals_can_be_doubtful() -> None:
    assert all(is_doubt_candidate(word) for word in ["ID", "CRM", "(IVA)", "API,", "«QR»"])
    # Una sola letra, o con minúsculas, sigue siendo corta.
    assert not any(is_doubt_candidate(word) for word in ["O", "Y", "No", "Id", "es", "3D"])
    words = [Word("El", 0, 1, 0.2), Word("CRM", 2, 3, 0.2), Word("no", 4, 5, 0.2)]
    assert line_doubts(words, 0.5) == [[(3, 6)]]


def test_corrected_words_lose_their_confidence() -> None:
    t = Transcript("es", "small", (Word("Hay", 0, 100, 0.9), Word("Sorsal", 200, 400, 0.2),
                                   Word("hoy.", 500, 600, 0.8)))
    fixed = replace_line(t, 0, "Hay Zorzal hoy.")
    assert [x.prob for x in fixed.words] == [0.9, None, 0.8]
    # Revisada: nada queda dudoso, aunque el texto no cambie.
    reviewed = replace_line(t, 0, "Hay Sorsal hoy.", reviewed=True)
    assert [x.prob for x in reviewed.words] == [None, None, None]
    assert [(x.text, x.start_us) for x in reviewed.words] == [(x.text, x.start_us) for x in t.words]


def test_parts_round_trip_and_starts() -> None:
    t = Transcript("es", "small", (Word("hola", 0, 1),), (90_000_000, 60_000_000, 30_000_000))
    assert Transcript.from_dict(t.to_dict()) == t
    assert t.part_starts_us == (0, 90_000_000, 150_000_000)
    # Una transcripción guardada antes de que existieran las partes se sigue leyendo.
    old = {"language": "es", "model": "small", "words": []}
    assert Transcript.from_dict(old).part_durations_us == ()


def test_line_at_a_moment() -> None:
    lines = [Line(2 * S, 5 * S, "a"), Line(10 * S, 12 * S, "b"), Line(20 * S, 25 * S, "c")]
    assert line_at(lines, 11 * S) == 1  # dentro de una frase
    assert line_at(lines, 15 * S) == 1  # en el silencio, la última que empezó
    assert line_at(lines, 20 * S) == 2  # justo al empezar
    assert line_at(lines, 0) == 0  # antes de la primera
    assert line_at(lines, 99 * S) == 2
    assert line_at([], 5 * S) is None


def test_correcting_a_line_keeps_the_times_of_the_words_that_stay() -> None:
    words = (w("Hola.", 0, 0.5),
             w("Hay", 2, 2.2), w("que", 2.3, 2.4), w("mandar", 2.5, 3), w("el", 3.1, 3.2),
             w("pre", 3.3, 3.5), w("supuesto.", 3.6, 4),
             w("Adiós.", 6, 6.5))
    t = Transcript("es", "small", words, (7 * S,))
    fixed = replace_line(t, 1, " Hay que  enviar el presupuesto hoy.")
    assert [l.text for l in group_lines(fixed.words)] == [
        "Hola.", "Hay que enviar el presupuesto hoy.", "Adiós."]
    by_text = {word.text: word for word in fixed.words}
    assert by_text["Hay"] == words[1] and by_text["el"] == words[4] and by_text["Adiós."] == words[7]
    assert (by_text["enviar"].start_us, by_text["enviar"].end_us) == (2.5 * S, 3 * S)
    # «pre supuesto.» pasa a «presupuesto hoy.»: se reparten su tiempo.
    assert by_text["presupuesto"].start_us == 3.3 * S and by_text["hoy."].end_us == 4 * S
    assert [x.start_us for x in fixed.words] == sorted(x.start_us for x in fixed.words)
    assert fixed.part_durations_us == t.part_durations_us and fixed.model == "small"
    # Quitar palabras y añadir al principio y al final.
    shorter = replace_line(t, 1, "Bueno, hay que mandar el presupuesto. Gracias.")
    assert [x.text for x in shorter.words[1:-1]] == [
        "Bueno,", "hay", "que", "mandar", "el", "presupuesto.", "Gracias."]
    assert shorter.words[3] == words[2]


def test_line_spans_match_the_lines() -> None:
    words = [w("Uno.", 0, 0.2), w("dos", 0.3, 0.4), w("tres", 3, 3.2)]
    assert line_spans(words) == [(0, 1), (1, 2), (2, 3)]
    assert line_spans([]) == []
