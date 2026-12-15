"""Признаки разных текстов ответа в одном диалоге, без чтения эталона."""

import math
import re
from dataclasses import dataclass

from .expanded import inferred
from .features import clean
from .services import amounts
from .verify_features import agreement, role_features

WORDS = re.compile(r"[а-яa-z]+|0|[!?%₽]")


@dataclass
class Option:
    text: str
    fields: dict
    local: str
    words: str


def distinct(options, scores):
    """Повтор одной строки оставляет в конкурсе одно, самое уверенное вхождение."""
    seen = set()
    for j in sorted(range(len(options)), key=scores.__getitem__, reverse=True):
        if scores[j] > 0 and options[j].text not in seen:
            seen.add(options[j].text)
            yield j


def context_text(row, c):
    """Позиционные префиксы слов и символьный контекст без самой цены."""
    i = c.message
    raw = row.messages[i]["text"]
    left, right = clean(raw[: c.start])[-90:], clean(raw[c.end :])[:90]
    words = []
    for side, line in (("left", left), ("right", right)):
        tokens = WORDS.findall(line)
        if side == "left":
            tokens.reverse()
        for distance, token in enumerate(tokens[:12]):
            words.append(f"{side}_{token[:5]}")
            if distance < 3:
                words.append(f"{side}{distance}_{token[:5]}")
    for k in range(max(0, i - 3), min(len(row.messages), i + 4)):
        if k == i:
            continue
        msg = row.messages[k]
        role = "s" if msg["side"] else "b"
        zone = "before" if k < i else "after"
        for token in WORDS.findall(clean(msg["text"]))[:24]:
            words.append(f"{role}_{zone}_{token[:5]}")
    return f"^ {left} @ {right} $", " ".join(words)


def relations(row, c, values, reference):
    """Сравнение сумм по обе стороны хода покупателя, в том числе кратких ставок."""
    x = inferred(c, reference)
    result = {}
    for earlier in (True, False):
        seq = (
            range(c.message - 1, -1, -1)
            if earlier
            else range(c.message + 1, len(values))
        )
        for seller in (True, False):
            key = ("seller" if seller else "buyer") + ("_prev" if earlier else "_next")
            idx = next(
                (i for i in seq if row.messages[i]["side"] == seller and values[i]),
                None,
            )
            result[key + "_distance"] = abs(idx - c.message) if idx is not None else 0
            ratios = []
            if x and idx is not None:
                for v in values[idx]:
                    # Близость по порядку величины нужна и для «15» рядом с «16000».
                    ratios.extend(
                        x / n
                        for n in (v, v * 1000, v / 1000)
                        if 0.4 * n <= x <= 2.5 * n
                    )
            ratio = min(ratios, key=lambda r: abs(math.log(r)), default=0)
            result[key + "_ratio"] = round(ratio, 3)
            result[key + "_lower"] = 0 < ratio < 1
            result[key + "_equal"] = ratio == 1
    return result


def feature_groups(batch, scores):
    """В каждой группе первый элемент — лидер V4 до проверки. Пустая группа допустима."""
    if any(len(p) != len(batch.flags) for p in scores.values()):
        raise ValueError("Нарушено соответствие оценок и кандидатов")
    result = []
    start = 0
    for row, opts in zip(batch.chats, batch.choices, strict=True):
        end = start + len(opts)
        local = scores["context"][start:end]
        support = scores["v2"][start:end]
        flags = batch.flags[start:end]
        group = []
        indices = list(distinct(opts, local))
        if indices:
            values = [list(amounts(m["text"].lower())) for m in row.messages]
            reference = [v for line in values for v in line if 1000 <= v < 1e9]
        for rank, j in enumerate(indices):
            c = opts[j]
            f = flags[j]
            raw = row.messages[c.message]["text"]
            fields = {
                **agreement(opts, flags, local, support, j, row.vertical),
                **role_features(row, c, f, batch.snippets[start + j]),
                **relations(row, c, values, reference),
                **{
                    k: f[k]
                    for k in (
                        "compound",
                        "millions",
                        "thousands",
                        "ends_dot",
                        "same_start",
                        "more",
                        "less",
                        "later",
                        "earlier",
                        "len_msg",
                    )
                },
                "rank": rank,
                "choices": len(indices),
                "length": len(c.text),
                "from_start": c.start,
                "to_end": len(raw) - c.end,
                "chars_after": raw[c.end : c.end + 1].isalpha(),
                "chars_before": raw[max(0, c.start - 1) : c.start].isalpha(),
                "nonzero_digits": sum(a.isdigit() and a != "0" for a in c.text),
                "zeros": len(c.text) - len(c.text.rstrip("0")),
                "last_turn": c.message == len(row.messages) - 1,
            }
            group.append(Option(c.text, fields, *context_text(row, c)))
        result.append(group)
        start = end
    if start != len(batch.flags):
        raise ValueError("Нарушено соответствие признаков и кандидатов")
    return result
