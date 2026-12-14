"""Посимвольное сравнение с эталоном. Нормализация к метрике не применяется."""

import re
from statistics import mean

from .preprocessing import NONE, VERTICALS


def ratio(a, b):
    return a / b if b else 0.0


def boundary_error(gold, pred):
    """Прокси для ошибки границ, поскольку у эталона нет координат."""
    if NONE in (gold, pred) or gold == pred:
        return False
    shorter, longer = sorted((gold, pred), key=len)
    if shorter not in longer:
        return False
    return re.findall(r"\d+", shorter) == re.findall(r"\d+", longer)


def exact_match(gold, predictions, options=None):
    if len(gold) != len(predictions):
        raise ValueError("Разная длина ответов и разметки")
    pairs = list(zip(gold, predictions))
    p = sum(y != NONE for y in predictions)
    t = sum(x != NONE for x in gold)
    c = sum(x == y != NONE for x, y in pairs)
    result = {
        "P": p,
        "T": t,
        "C": c,
        "precision": ratio(c, p),
        "recall": ratio(c, t),
        "f1": ratio(2 * c, p + t),
        "false_positives": sum(x == NONE != y for x, y in pairs),
        "missed": sum(x != NONE == y for x, y in pairs),
        "wrong_price": sum(x != y and NONE not in (x, y) for x, y in pairs),
        "boundary": sum(boundary_error(x, y) for x, y in pairs),
    }
    if options is not None:
        hits = sum(
            x != NONE and x in spans for x, spans in zip(gold, options, strict=True)
        )
        result.update(candidate_hits=hits, candidate_recall=ratio(hits, t))
    return result


def evaluate(chats, predictions, options):
    if any(c.target is None or c.vertical not in VERTICALS for c in chats):
        raise ValueError("Нужны метки и известные вертикали")
    targets = [c.target for c in chats]
    total = exact_match(targets, predictions, options)
    by_vertical = {}
    for v in VERTICALS:
        indices = [i for i, c in enumerate(chats) if c.vertical == v]
        by_vertical[v] = exact_match(
            [targets[i] for i in indices],
            [predictions[i] for i in indices],
            [options[i] for i in indices],
        )
    macro = {
        k: mean(s[k] for s in by_vertical.values())
        for k in ("precision", "recall", "f1", "candidate_recall")
    }
    return {"macro": macro, "micro": total, **by_vertical}
