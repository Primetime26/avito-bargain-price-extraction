"""Сравнение проверки лидеров. Сначала замораживаем выбор по train, затем проверяем val."""

import argparse
import csv
import json
from statistics import mean, stdev

import joblib
import numpy as np

from .cv import CACHE, FOLDS, groups
from .cv_diagnostics import paired
from .metrics import exact_match, ratio
from .preprocessing import NONE, REPORTS, VERTICALS, load, save_report
from .verify_features import build_features
from .verify_oof import PARTS, STORE
from .verify_train import BASES, ROLES, correct, describe, roles, threshold


def compare(rows, leaders, scores, pred):
    """Среди пропусков отдельно считаем правильных лидеров до порога."""

    def metrics(indices):
        gold = [rows[i].target for i in indices]
        result = exact_match(gold, [pred[i] for i in indices])
        result["rejected_correct"] = sum(
            pred[i] == NONE and correct(rows[i], leaders[i]) for i in indices
        )
        result["blocked_correct"] = sum(
            leaders[i].score == 0 and correct(rows[i], leaders[i]) for i in indices
        )
        errors = [
            (scores[i] - int(correct(rows[i], leaders[i]))) ** 2
            for i in indices
            if leaders[i].score > 0
        ]
        result["eligible"] = len(errors)
        result["brier"] = float(np.mean(errors)) if errors else None
        # Проверка чувствительности к меньшей доле положительных диалогов.
        result["half_positive_f1"] = ratio(
            2 * result["C"], result["T"] + result["P"] + result["false_positives"]
        )
        return result

    summary = {
        v: metrics([i for i, r in enumerate(rows) if r.vertical == v])
        for v in VERTICALS
    }
    summary["macro"] = mean(summary[v]["f1"] for v in VERTICALS)
    summary["all"] = metrics(range(len(rows)))
    return summary


def evaluate_fold(i):
    rows, leaders = build_features(i)
    probabilities, meta = joblib.load(STORE / f"verified_{i}.joblib")
    outputs = {}
    for name in (*BASES, "route"):
        selected = [
            meta["route"][r.vertical] if name == "route" else name for r in rows
        ]
        active = [leaders[b][j] for j, b in enumerate(selected)]
        for method in probabilities["v2"]:
            scores = [
                float(probabilities[b][method][j]) for j, b in enumerate(selected)
            ]
            predictions = [
                c.answer if c.score > 0 and p >= threshold(method) else NONE
                for c, p in zip(active, scores, strict=True)
            ]
            outputs[name + "_" + method] = (active, scores, predictions)
    return rows, outputs, meta


def role_counts(rows, leaders, predictions):
    counts = {}
    for k in ROLES:
        ids = [i for i, c in enumerate(leaders) if k in roles(c) and c.score > 0]
        counts[k] = {
            "eligible": len(ids),
            "exact_leader": sum(correct(rows[i], leaders[i]) for i in ids),
            **exact_match([rows[i].target for i in ids], [predictions[i] for i in ids]),
        }
    return counts


def aggregate(runs):
    rows = [r for data, _, _ in runs for r in data]
    ids = groups(rows)
    result = {}
    predictions = {}
    pooled = {}
    for name in runs[0][1]:
        leaders, scores, pred = [
            [v for _, out, _ in runs for v in out[name][j]] for j in range(3)
        ]
        predictions[name] = pred
        pooled[name] = leaders
        metrics = compare(rows, leaders, scores, pred)
        folds = [compare(data, *out[name]) for data, out, _ in runs]
        entry = {"scores": metrics, "roles": role_counts(rows, leaders, pred)}
        if len(runs) > 1:
            f1s = [f["macro"] for f in folds]
            control = result.get("v2_base", {}).get("folds", folds)
            ci, vertical = paired(
                rows, predictions["v2_base"], pred, ids=ids, by_vertical=True
            )
            entry.update(
                folds=folds,
                mean=mean(f1s),
                std=stdev(f1s),
                delta=mean(x - y["macro"] for x, y in zip(f1s, control, strict=True)),
                wins=sum(x > y["macro"] for x, y in zip(f1s, control, strict=True)),
                interval=ci,
                vertical_intervals=vertical,
            )
            base = name.split("_")[0] + "_base"
            entry["against_own_base"] = paired(rows, predictions[base], pred, ids=ids)
        result[name] = entry
    return result, predictions, {b: describe(rows, pooled[b + "_base"]) for b in BASES}


def transitions(rows, previous, current):
    """Улучшение F1 и сокращение числа ошибок могут расходиться."""
    pairs = [(r.target, a, b) for r, a, b in zip(rows, previous, current, strict=True)]
    return {
        "fixed_fp": sum(y == NONE and a != NONE and b == NONE for y, a, b in pairs),
        "added_fp": sum(y == NONE and a == NONE and b != NONE for y, a, b in pairs),
        "lost_exact_to_none": sum(y == a != NONE and b == NONE for y, a, b in pairs),
        "recovered_from_none": sum(y == b != NONE and a == NONE for y, a, b in pairs),
        "lost_exact_to_other": sum(
            y == a != NONE and b not in (NONE, y) for y, a, b in pairs
        ),
        "recovered_from_other": sum(
            y == b != NONE and a not in (NONE, y) for y, a, b in pairs
        ),
    }


def confirm(val, predictions, name):
    """Диагностика единственной зафиксированной модели, без смены победителя."""
    train = load("train")
    g = groups(train + val)
    keep = ~np.isin(g[len(train) :], g[: len(train)])
    output = {"val_nonoverlap": int(keep.sum()), "comparisons": {}}
    for base in ("v2_base", "context_base"):
        a, b = predictions[base], predictions[name]
        interval, each = paired(val, a, b, by_vertical=True)
        result = {"interval": interval, "vertical_intervals": each}
        for v in (*VERTICALS, "all"):
            ids = [i for i, r in enumerate(val) if v == "all" or r.vertical == v]
            result[v] = transitions(
                [val[i] for i in ids], [a[i] for i in ids], [b[i] for i in ids]
            )
        output["comparisons"][base] = result
    output["without_overlap"] = {}
    for method in ("v2_base", "context_base", name):
        f1 = []
        for v in VERTICALS:
            ids = [i for i, r in enumerate(val) if keep[i] and r.vertical == v]
            f1.append(
                exact_match(
                    [val[i].target for i in ids], [predictions[method][i] for i in ids]
                )["f1"]
            )
        output["without_overlap"][method] = mean(f1)
    return output


def select(table):
    eligible = [name for name in table if name not in ("v2_base", "context_base")]
    best = max(eligible, key=lambda n: table[n]["mean"])
    trial = table[best]
    passed = trial["delta"] > 0 and trial["wins"] >= 4 and trial["interval"][0] > 0
    return {
        "best_new": best,
        "passes_train": passed,
        "cv_mean": trial["mean"],
        "cv_interval": trial["interval"],
    }


def export(report):
    columns = [
        "method",
        "split",
        "mean_cv",
        "std_cv",
        "delta_cv",
        "wins",
        "low",
        "high",
        "macro",
        *VERTICALS,
        "false_positives",
        "missed",
        "rejected_correct",
        "wrong_price",
        "brier",
    ]
    with (REPORTS / "verification.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for split in ["oof", "val"]:
            for name, d in report[split].items():
                s = d["scores"]
                data = [d.get(k, "") for k in ("mean", "std", "delta", "wins")]
                data.extend(d.get("interval", ["", ""]))
                data.extend([s["macro"], *[s[v]["f1"] for v in VERTICALS]])
                data.extend([s["all"][k] for k in columns[-5:]])
                writer.writerow(
                    [
                        name,
                        split,
                        *[round(x, 6) if isinstance(x, float) else x for x in data],
                    ]
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", action="store_true")
    args = parser.parse_args()
    chosen = STORE / "selection.json"
    if args.val and not chosen.exists():
        parser.error("Сначала выполните расчёт без --val")
    split = "val" if args.val else "oof"
    runs = [evaluate_fold(i) for i in ([FOLDS] if args.val else PARTS)]
    results, predictions, hard = aggregate(runs)
    old = joblib.load(CACHE / "predictions.joblib")[split]
    for key, previous in (("v2_base", "v2"), ("context_base", "candidate")):
        if predictions[key] != old[previous]:
            raise ValueError("Базовые ответы не совпали с прежними")
    joblib.dump(predictions, STORE / (split + "_outputs.joblib"), compress=2)
    if args.val:
        report = json.loads((STORE / "oof.json").read_text())
        if json.loads(chosen.read_text()) != report["selection"]:
            raise ValueError("Зафиксированная модель изменилась")
        decision = report["selection"]
        best = decision["best_new"]
        report["confirmation"] = confirm(runs[0][0], predictions, best)
        decision["passes_val"] = (
            results[best]["scores"]["macro"] > results["v2_base"]["scores"]["macro"]
        )
        decision["release"] = decision["passes_val"] and decision["passes_train"]
    else:
        decision = select(results)
        if chosen.exists() and json.loads(chosen.read_text()) != decision:
            raise ValueError(
                "Прежний выбор сохранён. Для нового опыта используйте другой каталог."
            )
        chosen.write_text(json.dumps(decision, indent=2))
        report = {"selection": decision}
    report[split] = results
    report[split + "_hard"] = hard
    report[split + "_training"] = [r[2] for r in runs]
    if args.val:
        save_report("verification.json", report)
        export(report)
    else:
        (STORE / "oof.json").write_text(json.dumps(report, indent=2))
    for name, entry in results.items():
        s = entry["scores"]
        print(
            name,
            round(entry.get("mean", s["macro"]), 6),
            entry.get("wins", ""),
            round(s["Services"]["f1"], 5),
        )
    print(decision)


if __name__ == "__main__":
    main()
