"""Кандидаты только из реплик покупателя, с полуоткрытым интервалом [start, end)."""

import re
from dataclasses import dataclass

from .normalization import PRICE, normalize
from .preprocessing import Chat


@dataclass(frozen=True)
class Candidate:
    text: str
    message: int
    start: int
    end: int
    value: float | None
    alternative: bool = False


def extract(chat: Chat) -> list[Candidate]:
    result = []
    for i, message in enumerate(chat.messages):
        if message["side"]:
            continue
        text = message["text"]
        for m in PRICE.finditer(text):
            start, end = m.span()
            ends = [end]
            # Точка в сокращении и одиночное «к» после числа неоднозначны.
            if text[end : end + 1] == "." and re.search(
                r"[а-яё]$", m[0], re.IGNORECASE
            ):
                if re.search(r"т\.\s*р$", m[0], re.IGNORECASE):
                    ends.insert(0, end + 1)
                else:
                    ends.append(end + 1)
            if m["scale"] or m["currency"]:
                ends.append(m.end("number"))
            for k, stop in enumerate(ends):
                span = text[start:stop]
                result.append(Candidate(span, i, start, stop, normalize(span), k > 0))
    return result
