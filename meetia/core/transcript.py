"""Transcripción de una reunión: palabras de Whisper agrupadas en frases con su tiempo."""

from __future__ import annotations

import dataclasses
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

US_PER_SECOND = 1_000_000

# Una frase se corta en una pausa, al final de una oración o al llegar a este tamaño.
# Más larga que en PromptCut: en una reunión se lee mejor por ideas completas.
LINE_GAP_US = 1_000_000
LINE_MAX_WORDS = 40
_SENTENCE_END = (".", "?", "!", "…")


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start_us: int
    end_us: int
    # Confianza de Whisper en la palabra (0 a 1). None si no se sabe: transcripciones de
    # antes de guardarla o palabras corregidas a mano.
    prob: float | None = None

    def to_dict(self) -> dict:
        data: dict = {"t": self.text, "s": self.start_us, "e": self.end_us}
        if self.prob is not None:
            data["p"] = self.prob
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Word:
        prob = data.get("p")
        return cls(str(data["t"]), int(data["s"]), int(data["e"]),
                   float(prob) if isinstance(prob, (int, float)) and not isinstance(prob, bool) else None)


@dataclass(frozen=True, slots=True)
class Transcript:
    language: str
    model: str
    words: tuple[Word, ...]  # en orden, con tiempos corridos si la grabación tiene varias partes
    # Duración de cada parte de la grabación, en orden (vacío si no se sabe).
    part_durations_us: tuple[int, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.words

    @property
    def part_starts_us(self) -> tuple[int, ...]:
        """Dónde empieza cada parte en el tiempo corrido de la reunión."""
        starts, total = [], 0
        for duration in self.part_durations_us:
            starts.append(total)
            total += duration
        return tuple(starts)

    @property
    def duration_us(self) -> int:
        return self.words[-1].end_us if self.words else 0

    def to_dict(self) -> dict:
        return {"language": self.language, "model": self.model,
                "words": [w.to_dict() for w in self.words],
                "parts_us": list(self.part_durations_us)}

    @classmethod
    def from_dict(cls, data: dict) -> Transcript:
        words = tuple(Word.from_dict(w) for w in data["words"])
        parts = tuple(int(d) for d in data.get("parts_us", ()))
        return cls(str(data["language"]), str(data["model"]), words, parts)


@dataclass(frozen=True, slots=True)
class Line:
    start_us: int
    end_us: int
    text: str


def line_spans(words: Sequence[Word], gap_us: int = LINE_GAP_US,
               max_words: int = LINE_MAX_WORDS) -> list[tuple[int, int]]:
    """Dónde empieza y termina (sin incluir) cada frase en ``words``."""
    spans: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(words)):
        previous = words[index - 1]
        if (words[index].start_us - previous.end_us > gap_us
                or previous.text.endswith(_SENTENCE_END)
                or index - start >= max_words):
            spans.append((start, index))
            start = index
    if words:
        spans.append((start, len(words)))
    return spans


def group_lines(words: Sequence[Word], gap_us: int = LINE_GAP_US,
                max_words: int = LINE_MAX_WORDS) -> list[Line]:
    return [Line(words[start].start_us, words[end - 1].end_us,
                 " ".join(w.text for w in words[start:end]))
            for start, end in line_spans(words, gap_us, max_words)]


# Palabras que casi siempre están bien aunque Whisper dude de ellas: no se marcan como
# dudosas. Además de estas, ninguna de 3 letras o menos («no», «y», «es», «voy»), salvo
# las siglas en mayúsculas («ID», «CRM»).
DOUBT_MIN_LETTERS = 4
COMMON_WORDS = frozenset("""
    unos unas
    ante bajo cabe contra desde durante entre hacia hasta mediante para según segun sobre
    tras pero sino aunque porque pues como cómo cuando cuándo mientras donde dónde entonces
    también tambien tampoco luego sea bien
    ella ello ellas ellos nosotros nosotras vosotros vosotras usted ustedes
    mío mía míos mías tuyo tuya tuyos tuyas suyo suya suyos suyas nuestro nuestra nuestros
    nuestras conmigo contigo consigo
    este esta esto estos estas ese esa eso esos esas aquel aquella aquello aquellos aquellas
    algo alguien alguno alguna algunos algunas nada nadie ninguno ninguna quien quién quienes
    quiénes cual cuál cuales cuáles cuanto cuánto cuanta cuánta cuantos cuántos cuantas
    cuántas todo toda todos todas otro otra otros otras mismo misma mismos mismas cada
""".split())
_EDGES = "¿?¡!.,;:«»\"'“”‘’…()[]-—"


def is_doubt_candidate(text: str) -> bool:
    """Si una palabra puede marcarse como dudosa: ni corta ni de las comunes. Las siglas
    (dos o más letras, todas mayúsculas) sí, aunque sean cortas: Whisper suele errarlas."""
    word = text.strip(_EDGES)
    if len(word) >= 2 and word.isalpha() and word.isupper():
        return True
    return len(word) >= DOUBT_MIN_LETTERS and word.lower() not in COMMON_WORDS


def line_doubts(words: Sequence[Word], threshold: float) -> list[list[tuple[int, int]]]:
    """Por cada frase de ``group_lines``, dónde están (inicio y fin en su texto) las palabras
    con confianza menor que ``threshold``. Las palabras sin confianza nunca son dudosas, ni
    las cortas o comunes (``is_doubt_candidate``)."""
    result: list[list[tuple[int, int]]] = []
    for start, end in line_spans(words):
        ranges: list[tuple[int, int]] = []
        position = 0
        for word in words[start:end]:
            if word.prob is not None and word.prob < threshold and is_doubt_candidate(word.text):
                ranges.append((position, position + len(word.text)))
            position += len(word.text) + 1
        result.append(ranges)
    return result


def replace_line(transcript: Transcript, index: int, text: str,
                 reviewed: bool = False) -> Transcript:
    """La transcripción con la frase ``index`` (de ``group_lines``) corregida a ``text``.

    Las palabras que no cambian conservan su tiempo; las nuevas se reparten el tiempo de
    las que reemplazan (o el hueco donde se insertan). Con ``reviewed``, la frase se da por
    revisada: ninguna de sus palabras queda dudosa (pierden la confianza de Whisper)."""
    start, end = line_spans(transcript.words)[index]
    old = transcript.words[start:end]
    new = text.split()
    result: list[Word] = []
    matcher = SequenceMatcher(a=[w.text for w in old], b=new, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            result.extend(old[i1:i2])
            continue
        if j1 == j2:  # palabras quitadas
            continue
        if i2 > i1:
            begin, finish = old[i1].start_us, old[i2 - 1].end_us
        else:  # insertadas entre dos palabras
            begin = result[-1].end_us if result else old[0].start_us
            finish = old[i1].start_us if i1 < len(old) else old[-1].end_us
        finish = max(finish, begin)
        step = (finish - begin) / (j2 - j1)
        result += [Word(word, begin + round(k * step), begin + round((k + 1) * step))
                   for k, word in enumerate(new[j1:j2])]
    if reviewed:
        result = [dataclasses.replace(word, prob=None) for word in result]
    words = transcript.words[:start] + tuple(result) + transcript.words[end:]
    return dataclasses.replace(transcript, words=words)


def line_at(lines: Sequence[Line], us: int) -> int | None:
    """Índice de la frase que se estaba diciendo en ``us``: la última que empezó antes
    (o la primera, si ``us`` es anterior a todas). None si no hay frases."""
    if not lines:
        return None
    return max(bisect_right([line.start_us for line in lines], us) - 1, 0)


def format_time(us: int) -> str:
    """«1:05» o, pasada la hora, «1:02:03»."""
    total = max(us, 0) // US_PER_SECOND
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"
