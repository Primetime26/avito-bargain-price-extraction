"""Сводки по второй версии. Не сохраняем тексты, идентификаторы и прогнозы отдельных строк."""

from collections import Counter, defaultdict

import numpy as np

from .analysis import report
from .eda import price_format
from .ensemble import largest_above
from .metrics import evaluate, exact_match
from .model import SEED, decide
from .preprocessing import NONE, VERTICALS
from .rerank import final_scores
from .train import subset_report

NAMES = ("rank", "context", "specialized", "v2")


def original_scores(batch, crf_weight=1 / 3):
    return np.array(
        [
            0.0
            if f["cost_v1"]
            else f["crf"] * crf_weight
            if f["outside_regex"]
            else f["avg"]
            for f in batch.flags
        ]
    )


def crf_only(batch):
    return np.array(
        [f["outside_regex"] and f["crf"] > 0 and not f["compound"] for f in batch.flags]
    )


def summarize(batch, predictions):
    scores = evaluate(
        batch.chats, predictions, [[c.text for c in o] for o in batch.choices]
    )
    return {v: scores[v]["f1"] for v in (*VERTICALS, "macro")}


def experiments(batch, scores, thresholds, original):
    results = {}

    def record(name, q, cutoffs):
        results[name] = summarize(batch, decide(batch, q, cutoffs))

    record("v1", original_scores(batch), original)
    for weight in (0.7, 1.0):
        record(f"crf_only_{weight}", original_scores(batch, weight), original)
    final = final_scores(batch, scores[-1])
    for name, q, modes in zip(NAMES, [*scores, final], thresholds, strict=True):
        for mode, cutoffs in modes.items():
            record(f"{name}_{mode}", q, cutoffs)
    common = thresholds[-1]["common"]
    for label, mask in (
        ("regex_only", np.array([f["outside_regex"] for f in batch.flags])),
        ("no_crf_only", crf_only(batch)),
    ):
        record(label, final_scores(batch, np.where(mask, 0, scores[-1])), common)
    results["largest"] = summarize(batch, largest_above(batch, final, common))
    return results


def paired_interval(rows, first, second):
    """Парный бутстрэп групп внутри вертикалей. Одни веса для обеих версий."""
    rng = np.random.default_rng(SEED)
    deltas = []
    for vertical in VERTICALS:
        groups = defaultdict(lambda: np.zeros(5, dtype=int))
        for row, a, b in zip(rows, first, second, strict=True):
            if row.vertical == vertical:
                y = row.target
                groups[row.group()] += [
                    y != NONE,
                    a != NONE,
                    a == y != NONE,
                    b != NONE,
                    b == y != NONE,
                ]
        # Группы с одинаковыми счётчиками можно сэмплировать вместе.
        values, counts = np.unique(list(groups.values()), axis=0, return_counts=True)
        weights = rng.multinomial(len(groups), counts / len(groups), size=5000)
        t, p1, c1, p2, c2 = (weights @ values).T
        deltas.append(2 * c2 / np.maximum(1, p2 + t) - 2 * c1 / np.maximum(1, p1 + t))
    return np.quantile(np.mean(deltas, axis=0), [0.025, 0.975]).tolist()


def diagnostics(batch, scores, common, original, excluded):
    before = decide(batch, original_scores(batch), original)
    after = decide(batch, scores, common)
    groups = defaultdict(list)
    formats = defaultdict(Counter)
    sources = defaultdict(Counter)
    counts = Counter()
    coverage = defaultdict(Counter)
    original_choices = []
    service_errors = defaultdict(Counter)
    offset = 0
    for i, (row, opts) in enumerate(zip(batch.chats, batch.choices, strict=True)):
        gold = row.target
        a, b = before[i], after[i]
        prefix = "none" if gold == NONE else "price"
        groups[row.vertical].append(i)
        fields = batch.flags[offset : offset + len(opts)]
        offset += len(opts)
        original_choices.append(
            [c for c, f in zip(opts, fields) if not f["outside_regex"] or f["crf"] > 0]
        )
        primary = [
            c
            for c, f in zip(opts, fields)
            if not f["outside_regex"] and not c.alternative
        ]
        if len(primary) >= 2:
            groups["multiple"].append(i)
        for c, f in zip(opts, fields):
            for source, flag in [
                ("compound", f["compound"]),
                ("crf_not_regex", f["outside_regex"] and f["crf"] > 0),
                ("crf_only", f["outside_regex"] and f["crf"] > 0 and not f["compound"]),
            ]:
                if flag:
                    counts[source] += 1
                    counts[source + "_hit"] += int(c.text == gold)
        if gold != NONE:
            right = [f for c, f in zip(opts, fields) if c.text == gold]
            has_regex = any(not f["outside_regex"] for f in right)
            has_crf = any(f["crf"] > 0 for f in right)
            origin = {
                (True, True): "both",
                (True, False): "regex",
                (False, True): "crf",
                (False, False): "neither",
            }[has_regex, has_crf]
            sources[row.vertical][origin] += 1
            if a == NONE:
                sources[row.vertical]["missed_v1_" + origin] += 1
            fmt = formats[price_format(gold)]
            fmt["T"] += 1
            fmt["v1"] += int(a == gold)
            fmt["v2"] += int(b == gold)
            fmt["available"] += int(bool(right))
        if row.vertical == "Services":
            contexts = batch.snippets[offset - len(opts) : offset]
            for name, pred in (("v1", a), ("v2", b)):
                if pred == gold:
                    continue
                kind = "fp" if gold == NONE else "miss" if pred == NONE else "wrong"
                selected = [
                    d
                    for c, d in zip(opts, contexts)
                    if c.text == (gold if pred == NONE else pred)
                ]
                stats = service_errors[name + "_" + kind]
                stats["total"] += 1
                stats["absent"] += int(not selected)
                for flag in (
                    "price_question",
                    "competitor",
                    "seller_request",
                    "seller_before_match",
                    "seller_refusal",
                    "budget_offer",
                    "service_rate",
                    "details",
                    "announced",
                ):
                    stats[flag] += int(any(d[flag] for d in selected))
        if a != b:
            key = "fixed" if b == gold else "lost" if a == gold else "both_wrong"
            coverage[row.vertical][prefix + "_" + key] += 1
    slices = {}
    for name, indices in groups.items():
        gold = [batch.chats[i].target for i in indices]
        slices[name] = {"size": len(indices)}
        for version, out in (("v1", before), ("v2", after)):
            slices[name][version] = exact_match(gold, [out[i] for i in indices])
    return {
        "slices": slices,
        "formats": formats,
        "sources": sources,
        "spans": counts,
        "changes": coverage,
        "delta_macro_95": paired_interval(batch.chats, before, after),
        "without_overlaps": {
            "size": sum(r.group() not in excluded for r in batch.chats),
            **{
                name: subset_report(batch, out, excluded)["scores"]["macro"]["f1"]
                for name, out in (("v1", before), ("v2", after))
            },
        },
        "service_error_signals": service_errors,
        "v1": report(batch.chats, original_choices, before),
        "v2": report(batch.chats, batch.choices, after),
    }


def service_curve(batch, scores):
    mask = [i for i, r in enumerate(batch.chats) if r.vertical == "Services"]
    winners, confidences = batch.best(scores)
    gold = [batch.chats[i].target for i in mask]
    return {
        str(t): exact_match(
            gold, [winners[i] if confidences[i] >= t else NONE for i in mask]
        )
        for t in (0.15, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40, 0.44)
    }


def build_report(
    development,
    val,
    control,
    oof_scores,
    val_scores,
    control_scores,
    thresholds,
    original,
):
    common = thresholds[-1]["common"]
    final = final_scores(val, val_scores[-1])
    check = final_scores(control, control_scores)
    return {
        "split": {
            "development": len(development.chats),
            "control": len(control.chats),
            "val": len(val.chats),
        },
        "thresholds": dict(zip(NAMES, thresholds, strict=True)),
        "oof": experiments(development, oof_scores, thresholds, original),
        "val": experiments(val, val_scores, thresholds, original),
        "val_analysis": diagnostics(
            val,
            final,
            common,
            original,
            {r.group() for r in development.chats + control.chats},
        ),
        "control_analysis": diagnostics(
            control, check, common, original, {r.group() for r in val.chats}
        ),
        "services_thresholds": {
            "v1": service_curve(val, original_scores(val)),
            "v2": service_curve(val, final),
            "oof_v2": service_curve(
                development, final_scores(development, oof_scores[-1])
            ),
        },
    }
