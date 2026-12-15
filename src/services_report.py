"""Оценка изменений в услугах. В файл попадают только агрегаты."""

import json
from collections import Counter, defaultdict

import numpy as np

from .metrics import exact_match
from .model import SEED, decide
from .preprocessing import NONE, REPORTS
from .rerank import final_scores, rank_scores
from .service_adjustment import adjust, service_scores
from .services import TOPICS, service_features, topic_labels
from .train import tune
from .v2_report import original_scores


def errors(batch, scores, threshold):
    """Категории не пересекаются. Сначала проверяем доступность эталона."""
    predictions = decide(batch, scores, {"Services": threshold})
    leaders, _ = batch.best(scores)
    counts = Counter()
    for row, opts, pred, leader in zip(
        batch.chats, batch.choices, predictions, leaders, strict=True
    ):
        target = row.target
        if pred == target:
            continue
        if target == NONE:
            counts["false_positive"] += 1
        elif not any(o.text == target for o in opts):
            counts["absent"] += 1
            if not any(target in t for t in row.texts()) and any(
                target in t for t in row.texts(True)
            ):
                counts["absent_seller_only"] += 1
        elif pred == NONE and leader == target:
            counts["below_threshold"] += 1
        elif pred == NONE:
            counts["ranking_and_threshold"] += 1
        else:
            counts["ranking"] += 1
    counts["none_decision"] = counts["below_threshold"] + counts["false_positive"]
    counts["total"] = sum(
        a != r.target for r, a in zip(batch.chats, predictions, strict=True)
    )
    return counts


def ceiling(batch, scores):
    leaders, _ = batch.best(scores)
    gold = [r.target for r in batch.chats]
    available = [
        y if any(c.text == y for c in opts) else NONE
        for y, opts in zip(gold, batch.choices, strict=True)
    ]
    best_selection = [
        y if y == leader else NONE for y, leader in zip(gold, leaders, strict=True)
    ]
    return {
        "all_candidates": exact_match(gold, available),
        "fixed_leader": exact_match(gold, best_selection),
    }


def measure(batch, scores, threshold):
    pred = decide(batch, scores, {"Services": threshold})
    return exact_match(
        [r.target for r in batch.chats],
        pred,
        [[c.text for c in opts] for opts in batch.choices],
    )


def topics(batch, before, after, threshold):
    labels = [topic_labels(" ".join(row.texts())) for row in batch.chats]
    result = {}
    for name in (*TOPICS, "other"):
        ids = [
            i
            for i, d in enumerate(labels)
            if d.get(name, False) or (name == "other" and not any(d.values()))
        ]
        gold = [batch.chats[i].target for i in ids]
        options = [[c.text for c in batch.choices[i]] for i in ids]
        result[name] = {"size": len(ids)}
        for version, scores in (("v2", before), ("v3", after)):
            pred = decide(batch, scores, {"Services": threshold})
            result[name][version] = exact_match(gold, [pred[i] for i in ids], options)
    return result


def compare(batch, first, second, threshold):
    """Парный бутстрэп групп. В каждой повторной выборке сравниваем те же диалоги."""
    a = decide(batch, first, {"Services": threshold})
    b = decide(batch, second, {"Services": threshold})
    groups = defaultdict(lambda: np.zeros(5, dtype=int))
    changes = Counter()
    for row, x, y in zip(batch.chats, a, b, strict=True):
        t = row.target
        groups[row.group()] += [
            t != NONE,
            x != NONE,
            x == t != NONE,
            y != NONE,
            y == t != NONE,
        ]
        if x != y:
            changes["fixed" if t == y else "lost" if t == x else "both_wrong"] += 1
    values, freq = np.unique(list(groups.values()), axis=0, return_counts=True)
    rng = np.random.default_rng(SEED)
    multiplicities = rng.multinomial(len(groups), freq / len(groups), size=5000)
    t, p1, c1, p2, c2 = (multiplicities @ values).T
    diff = 2 * c2 / np.maximum(1, p2 + t) - 2 * c1 / np.maximum(1, p1 + t)
    return {
        "v2": measure(batch, first, threshold),
        "v3": measure(batch, second, threshold),
        "delta_f1_95": np.quantile(diff, [0.025, 0.975]).tolist(),
        "changes": changes,
    }


def gate_scores(batch, raw, probability):
    """Отдельная оценка наличия цены влияет только на уверенность в лидере."""
    original = final_scores(batch, raw)
    adjusted = np.zeros_like(raw)
    offset = 0
    for opts, prob in zip(batch.choices, probability, strict=True):
        if opts:
            top = offset + int(np.argmax(original[offset : offset + len(opts)]))
            if original[top] > 0:
                adjusted[top] = (original[top] + prob) / 2
        offset += len(opts)
    return adjusted


def context_search(batch, scores, threshold):
    """Проверка 8 вариантов повышения и 6 вариантов снижения шансов на OOF."""
    up, down = [], []
    for ctx, x in zip(batch.snippets, service_features(batch), strict=True):
        offer = (
            x["bid"] or x["offer_suggestion"] or x["budget_pre"] or ctx["direct_offer"]
        )
        denied = x["mentions_reduction"] or x["reply_start_no"]
        prior = ctx["seller_before_match"]
        new = denied and not prior
        repeated = denied and ctx["seller_after_match"]
        negotiation = x["early_negotiation"] and (offer or x["buyer_final"])
        final = x["topic_final"] or x["budget_pre"]
        echo = prior and not offer
        quoted = x["response_price"] and not x["explicit_refusal"]
        no_offer = (quoted and not offer) or (ctx["announced"] and not x["bid"])
        clarify = prior and (x["ask"] or ctx["announced"] or not offer)
        specs = (
            x["response_question"] and x["response_specs"] and not x["explicit_refusal"]
        )
        weak = prior and not x["bid"] and not x["budget_pre"]
        up.append(
            [
                new,
                repeated,
                denied,
                denied or negotiation,
                (ctx["seller_after_match"] and x["explicit_refusal"]) or new or final,
                denied or final,
                denied or final or negotiation,
                x["early_negotiation"] or denied or final,
            ]
        )
        down.append(
            [
                False,
                echo,
                echo or no_offer,
                clarify or quoted,
                x["repeated_quote"] or (quoted and not x["bid"]),
                specs or weak or no_offer,
            ]
        )
    checks = {}
    for i, yes in enumerate(np.array(up).T):
        for j, no in enumerate(np.array(down).T):
            z = final_scores(batch, adjust(scores, yes, no))
            checks[f"up_{i}_down_{j}"] = measure(batch, z, threshold)["f1"]
    return checks


def build_report(folds, train, val, hold, models, threshold, variants, seeds, gate):
    previous = json.loads((REPORTS / "v2.json").read_text(encoding="utf-8"))
    results = {}

    def record(name, scores, cutoff=None):
        q, t = scores
        if cutoff is None:
            cutoff = tune(train, q)["separate"]["Services"]
        m = measure(val, t, cutoff)
        other = previous["val"]["v1" if name == "v1" else "v2_common"]
        results[name] = {
            "threshold": cutoff,
            "oof": measure(train, q, cutoff),
            "val": m,
            "macro_val": (
                sum(other[v] for v in ("Goods", "Transport", "Realty")) + m["f1"]
            )
            / 4,
        }

    def finalize(pair, correct=False):
        return tuple(
            final_scores(b, service_scores(b, q) if correct else q)
            for b, q in zip((train, val), pair, strict=True)
        )

    record("v1", (original_scores(train), original_scores(val)), 0.44)
    base = variants["v2"]
    for name, pair in variants.items():
        record(name, finalize(pair), threshold if name == "v2" else None)
        if name != "v2":
            mixed = tuple((a + b) / 2 for a, b in zip(base, pair, strict=True))
            record("blend_" + name, finalize(mixed))
    record(
        "dialogue_gate",
        tuple(
            gate_scores(b, q, g)
            for b, q, g in zip((train, val), base, gate, strict=True)
        ),
    )
    dev2, val2 = finalize(base)
    dev3, val3 = finalize(base, True)
    record("v3_tuned", (dev3, val3))
    record("v3", (dev3, val3), threshold)
    _, frozen = rank_scores(val, models)
    if not np.allclose(frozen, base[1], rtol=0, atol=1e-10):
        raise ValueError("Повторное обучение не воспроизвело оценки V2 на val")
    _, control = rank_scores(hold, models)
    hold2 = final_scores(hold, control)
    hold3 = final_scores(hold, service_scores(hold, control))
    data = {
        "oof": (train, dev2, dev3),
        "val": (val, val2, val3),
        "control": (hold, hold2, hold3),
    }
    report = {
        "comparison": results,
        "splits": {},
        "folds": [],
        "seeds": {},
        "context_search_oof": context_search(train, base[0], threshold),
    }
    for label, (batch, before, after) in data.items():
        report["splits"][label] = {
            "rows": len(batch.chats),
            "with_candidates": sum(bool(o) for o in batch.choices),
            **compare(batch, before, after, threshold),
            "errors_v2": errors(batch, before, threshold),
            "errors_v3": errors(batch, after, threshold),
            "ceiling_v2": ceiling(batch, before),
            "topics": topics(batch, before, after, threshold),
        }
    for seed, pair in seeds.items():
        report["seeds"][str(seed)] = {}
        for name, b, q, t in zip(
            ("oof", "val"),
            (train, val),
            finalize(pair),
            finalize(pair, True),
            strict=True,
        ):
            report["seeds"][str(seed)][name] = {
                key: measure(b, s, threshold)["f1"] for key, s in (("v2", q), ("v3", t))
            }
    offset = 0
    for fold in folds:
        end = offset + len(fold.flags)
        report["folds"].append(
            {
                key: measure(fold, s[offset:end], threshold)["f1"]
                for key, s in (("v2", dev2), ("v3", dev3))
            }
        )
        offset = end
    return report
