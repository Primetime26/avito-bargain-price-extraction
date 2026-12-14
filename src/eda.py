"""Агрегаты для исследования данных. В отчёте нет исходных текстов и ID."""

import re
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

from .candidates import extract
from .preprocessing import NONE, load, save_report


def price_format(price):
    if price.isdecimal():
        return "digits"
    if not re.search(r"\d", price):
        return "words"
    if re.fullmatch(r"[\d\s]+", price):
        return "spaced"
    if re.fullmatch(r"[\d.,\s]+", price):
        return "dot_or_comma"
    if re.search(r"мл|мил|лям", price, re.IGNORECASE):
        return "millions"
    if re.search(r"[ткk]|тыс", price, re.IGNORECASE):
        return "thousands_or_abbreviation"
    if re.search(r"[р₽$€]", price, re.IGNORECASE):
        return "currency"
    return "other"


def summary(values):
    values = sorted(values)
    return {
        "mean": round(mean(values), 2),
        "p50": values[len(values) // 2],
        "p95": values[int(len(values) * 0.95)],
        "max": values[-1],
    }


def dialogue_key(row):
    return tuple((m["side"], m["text"]) for m in row.messages)


def describe(rows):
    ids = defaultdict(set)
    exact = defaultdict(set)
    normalized = defaultdict(set)
    for r in rows:
        key = dialogue_key(r)
        ids[r.chat_id].add(r.target)
        exact[key].add(r.target)
        normalized[r.group()].add(r.target)
    messages = [m for r in rows for m in r.messages]
    result = {
        "size": len(rows),
        "verticals": Counter(r.vertical for r in rows),
        "empty_id": sum(not r.chat_id.strip() for r in rows),
        "leading_zero_id": sum(r.chat_id.startswith("0") for r in rows),
        "empty_dialogue": sum(not r.messages for r in rows),
        "empty_text": sum(not m["text"].strip() for m in messages),
        "duplicate_id_rows": len(rows) - len({r.chat_id for r in rows}),
        "duplicate_dialogue_rows": len(rows) - len(exact),
        "normalized_duplicate_rows": len(rows) - len(normalized),
        "messages": summary([len(r.messages) for r in rows]),
        "characters": summary([sum(len(m["text"]) for m in r.messages) for r in rows]),
        "primary_candidates_5_plus": Counter(
            min(5, sum(not c.alternative for c in extract(r))) for r in rows
        ),
        "digit_runs_buyer": Counter(
            min(5, sum(len(re.findall(r"\d+", s)) for s in r.texts())) for r in rows
        ),
    }
    if rows[0].target is None:
        return result

    positives = [r for r in rows if r.target != NONE]
    prices = [r.target for r in positives]
    result.update(
        empty_target=sum(not r.target.strip() for r in rows),
        none=len(rows) - len(positives),
        none_fraction=round(1 - len(positives) / len(rows), 5),
        none_by_vertical=Counter(r.vertical for r in rows if r.target == NONE),
        conflicting_ids=sum(len(ts) > 1 for ts in ids.values()),
        conflicting_groups=sum(len(ts) > 1 for ts in exact.values()),
        normalized_conflicts=sum(len(ts) > 1 for ts in normalized.values()),
        price_formats=Counter(map(price_format, prices)),
        unusual_formats={
            "nonbreaking_space": sum("\xa0" in p for p in prices),
            "repeated_dot": sum(p.count(".") > 1 for p in prices),
            "digit_comma_digit": sum(bool(re.search(r"\d,\d", p)) for p in prices),
            "trailing_dot": sum(p.endswith(".") for p in prices),
            "outer_whitespace": sum(p != p.strip() for p in prices),
            "uppercase_letters": sum(bool(re.search("[А-ЯA-Z]", p)) for p in prices),
        },
        occurrences=Counter(
            "buyer"
            if any(r.target in t for t in r.texts())
            else "seller_only"
            if any(r.target in t for t in r.texts(True))
            else "absent"
            for r in positives
        ),
        multiple_buyer_occurrences=sum(
            sum(s.count(r.target) for s in r.texts()) > 1 for r in positives
        ),
    )
    return result


def main():
    splits = {name: load(name) for name in ("train", "val", "test")}
    report = {name: describe(rows) for name, rows in splits.items()}
    for a, b in combinations(splits, 2):
        left, right = splits[a], splits[b]
        shared = {r.group() for r in left} & {r.group() for r in right}
        overlap = {
            "ids": len({r.chat_id for r in left} & {r.chat_id for r in right}),
            "exact_groups": len(
                set(map(dialogue_key, left)) & set(map(dialogue_key, right))
            ),
            "normalized_groups": len(shared),
            "rows_in_second": sum(r.group() in shared for r in right),
        }
        if b != "test":
            labels = defaultdict(set)
            for r in left + right:
                if r.group() in shared:
                    labels[r.group()].add(r.target)
            overlap["normalized_conflicts"] = sum(len(v) > 1 for v in labels.values())
        report[f"{a}_{b}"] = overlap
    save_report("eda.json", report)


if __name__ == "__main__":
    main()
