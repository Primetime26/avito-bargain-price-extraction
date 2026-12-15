"""Агрегаты по независимым прогнозам, без ID или фрагментов переписок."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .baseline import DISCOUNT, EXCHANGE
from .cv import groups
from .eda import price_format
from .expanded import inferred, signals
from .metrics import boundary_error, ratio
from .model import SEED
from .preprocessing import NONE, VERTICALS
from .v2_report import crf_only


def paired(rows, base, variant, repetitions=5000, ids=None, by_vertical=False):
    """Одинаковые случайные веса для обеих версий. Повторы не разделяются."""
    if ids is None:
        ids = groups(rows)
    table = np.zeros((max(ids) + 1, 4, 5), dtype=int)
    for i, r, a, b in zip(ids, rows, base, variant, strict=True):
        gold = r.target
        table[i, VERTICALS.index(r.vertical)] += [
            gold != NONE,
            a != NONE,
            a == gold != NONE,
            b != NONE,
            b == gold != NONE,
        ]
    # Группы с одинаковыми вкладами в метрику можно пересэмплировать вместе.
    patterns, counts = np.unique(
        table.reshape(len(table), -1), axis=0, return_counts=True
    )
    weights = np.random.default_rng(SEED).multinomial(
        len(table), counts / len(table), size=repetitions
    )
    t, p1, c1, p2, c2 = (weights @ patterns).reshape(repetitions, 4, 5).T
    delta = 2 * c2 / np.maximum(1, t + p2) - 2 * c1 / np.maximum(1, t + p1)
    macro = np.quantile(delta.mean(0), [0.025, 0.975]).tolist()
    if by_vertical:
        return macro, {
            v: np.quantile(row, [0.025, 0.975]).tolist()
            for v, row in zip(VERTICALS, delta, strict=True)
        }
    return macro


def candidate_info(batch):
    result = {}
    for name in VERTICALS:
        total = hit = count = unrelated = 0
        for row, opts in zip(batch.chats, batch.choices, strict=True):
            if row.vertical != name:
                continue
            total += int(row.target != NONE)
            hit += int(row.target != NONE and any(c.text == row.target for c in opts))
            count += len(opts)
            unrelated += sum(c.text != row.target for c in opts)
        result[name] = {
            "T": total,
            "hits": hit,
            "spans": count,
            "non_target": unrelated,
            "recall": ratio(hit, total),
            "oracle": ratio(2 * hit, total + hit),
        }
    return result


def diagnose(batch, predictions, raw):
    leaders, _ = batch.best(raw)
    methods = ("lr", "cb", "crf", "v2")
    counts = defaultdict(Counter)
    mistakes = defaultdict(Counter)
    formats = defaultdict(lambda: defaultdict(Counter))
    topics = defaultdict(lambda: defaultdict(Counter))
    exclusive = crf_only(batch)
    offset = 0
    service_topics = (
        "asks",
        "budget",
        "materials",
        "operation",
        "hourly",
        "quantity",
        "delivery",
        "final",
    )
    for i, (row, opts) in enumerate(zip(batch.chats, batch.choices, strict=True)):
        v = row.vertical
        s = counts[v]
        y = row.target
        out = predictions["v2"][i]
        available = any(c.text == y for c in opts)
        section = exclusive[offset : offset + len(opts)]
        offset += len(opts)
        s["crf_only"] += int(section.sum())
        s["crf_required"] += int(
            y != NONE
            and available
            and all(flag for flag, c in zip(section, opts) if c.text == y)
        )
        s["crf_only_exact"] += sum(
            int(flag and c.text == y) for flag, c in zip(section, opts)
        )
        s["crf_only_winner"] += int(
            out != NONE
            and any(section)
            and all(flag for flag, c in zip(section, opts) if c.text == out)
        )
        if y != NONE:
            fmt = formats[v][price_format(y)]
            fmt["T"] += 1
            fmt["missing"] += int(not available)
            fmt["incorrect"] += int(out != y)
            fmt["boundary"] += int(boundary_error(y, out))
        bad = [m for m in methods if predictions[m][i] != y]
        for k in range(1, len(bad) + 1):
            for combo in combinations(bad, k):
                mistakes[v]["&".join(combo)] += 1
        if v == "Services":
            cues = signals(" ".join(row.texts()))
            for name in service_topics:
                if cues[name]:
                    sub = topics[v][name]
                    sub["rows"] += 1
                    sub["T"] += int(y != NONE)
                    for method in (
                        "v2",
                        "general",
                        "v3",
                        "candidate",
                        "rich_special",
                        "gate_mean",
                        "rank_none",
                    ):
                        p = predictions[method][i]
                        sub[method + "_predicted"] += int(p != NONE)
                        sub[method + "_exact"] += int(p == y != NONE)
                        sub[method + "_fp"] += int(p != NONE == y)
                        sub[method + "_miss"] += int(p == NONE != y)
                        sub[method + "_wrong"] += int(p != y and NONE not in (p, y))
        if y != NONE and not available and out == NONE:
            s["missing_abstained"] += 1
        if out == y:
            continue
        s["errors"] += 1
        if y == NONE:
            s["none_fp"] += 1
        elif not available:
            s["missing_candidate"] += 1
            if not any(y in t for t in row.texts()):
                s["not_in_buyer"] += 1
        elif out == NONE:
            s["miss_leader" if y == leaders[i] else "miss_and_rank"] += 1
        else:
            s["rank"] += 1
            if boundary_error(y, out):
                s["boundary"] += 1
            else:
                ref = [c.value for c in opts if c.value and not c.alternative]
                amounts = {c.text: inferred(c, ref) for c in opts}
                if 0 < amounts[out] < amounts[y]:
                    s["below_available_target"] += 1
                elif amounts[out] > amounts[y] > 0:
                    s["above_available_target"] += 1
        around = [
            row.messages[c.message]["text"]
            for c in opts
            if c.text == (y if out == NONE else out)
        ]
        text = " ".join(around).lower()
        cues = signals(text)
        cues["discount"] = DISCOUNT.search(text)
        cues["exchange"] = EXCHANGE.search(text)
        for label, match in cues.items():
            if match:
                s["context_" + label] += 1
    upper = candidate_info(batch)
    for v in VERTICALS:
        s = counts[v]
        datum = upper[v]
        t = datum["T"]
        c = datum["hits"] - s["miss_leader"] - s["miss_and_rank"] - s["rank"]
        p = (
            c
            + s["none_fp"]
            + s["rank"]
            + s["missing_candidate"]
            - s["missing_abstained"]
        )
        # Изолированные сценарии с доступом к ответам. Не прогнозы моделей.
        top = c + s["miss_leader"]
        datum["ideal_abstention"] = ratio(2 * top, t + top)
        datum["ideal_ranking_fixed_gate"] = ratio(2 * (c + s["rank"]), t + p)
        datum["repair_missing_only"] = ratio(
            2 * (c + s["missing_candidate"]), t + p + s["missing_abstained"]
        )
    return {
        "error_counts": counts,
        "overlap_inclusive": mistakes,
        "formats": formats,
        "service_topics": topics["Services"],
        "upper_bound": upper,
    }
