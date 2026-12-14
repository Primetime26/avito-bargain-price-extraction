"""Диагностические признаки могут пересекаться. Это не ручная разметка причин."""

import re
from collections import Counter

from .baseline import context, predict
from .candidates import extract
from .metrics import boundary_error, evaluate
from .normalization import normalize
from .preprocessing import NONE, load, save_report


def error_tags(chat, pred, options):
    gold = chat.target
    if gold == pred:
        return
    if gold != NONE and gold not in [c.text for c in options]:
        yield "absent_candidate"
    if gold == NONE:
        yield "false_positive"
    elif pred == NONE:
        yield "missed"
    else:
        if boundary_error(gold, pred):
            yield "boundary"
        a, b = normalize(gold), normalize(pred)
        if a and b and a > b and any(c.text == gold for c in options):
            yield "lower_than_available_gold"
    if pred != NONE:
        if not any(pred in t for t in chat.texts()) and any(
            pred in t for t in chat.texts(True)
        ):
            yield "seller_only"
        matched = [context(chat, c) for c in options if c.text == pred]
        for tag in ("discount", "shipping", "exchange", "unit"):
            if any(f[tag] for f in matched):
                yield tag + "_near_prediction"
    prices = [s for s in (pred, gold) if s != NONE]
    if any(re.search(r"\d\s*(?:[ткрk]|мл|руб)", s, re.IGNORECASE) for s in prices):
        yield "abbreviation"
    if any(not re.search(r"\d", s) for s in prices):
        yield "words"
    if gold != NONE and sum(t.count(gold) for t in chat.texts()) != 1:
        yield "ambiguous_location"


def report(rows, choices, predictions):
    scores = evaluate(rows, predictions, [[c.text for c in o] for o in choices])
    counts = Counter({"seller_only": 0})
    for row, opts, pred in zip(rows, choices, predictions, strict=True):
        counts.update(error_tags(row, pred, opts))
    return {"scores": scores, "error_tags": counts}


def main():
    rows = load("val")
    choices = [extract(row) for row in rows]
    predictions = [predict(row, opts) for row, opts in zip(rows, choices)]
    result = report(rows, choices, predictions)
    save_report("baseline.json", result)
    print(result)


if __name__ == "__main__":
    main()
