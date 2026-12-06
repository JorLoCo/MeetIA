"""Transcripción de una reunión: palabras de Whisper agrupadas en frases con su tiempo."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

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
                "words": [{"t": w.text, "s": w.start_us, "e": w.end_us} for w in self.words],
                "parts_us": list(self.part_durations_us)}

    @classmethod
    def from_dict(cls, data: dict) -> Transcript:
        words = tuple(Word(str(w["t"]), int(w["s"]), int(w["e"])) for w in data["words"])
        parts = tuple(int(d) for d in data.get("parts_us", ()))
        return cls(str(data["language"]), str(data["model"]), words, parts)


@dataclass(frozen=True, slots=True)
class Line:
    start_us: int
    end_us: int
    text: str


def group_lines(words: Sequence[Word], gap_us: int = LINE_GAP_US,
                max_words: int = LINE_MAX_WORDS) -> list[Line]:
    lines: list[Line] = []
    current: list[Word] = []

    def close() -> None:
        lines.append(Line(current[0].start_us, current[-1].end_us, " ".join(w.text for w in current)))
        current.clear()

    for word in words:
        if current:
            previous = current[-1]
            if (word.start_us - previous.end_us > gap_us
                    or previous.text.endswith(_SENTENCE_END)
                    or len(current) >= max_words):
                close()
        current.append(word)
    if current:
        close()
    return lines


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
