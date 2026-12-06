from meetia.core.transcript import Transcript, Word, format_time, group_lines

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
