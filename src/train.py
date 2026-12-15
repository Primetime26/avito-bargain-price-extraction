"""Основной запуск обучения V4 и сохранённая процедура V1 (--v1)."""

import csv
import sys
from collections import Counter

import joblib
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from . import baseline
from .analysis import report
from .ensemble import MODEL_PATH, all_scores, largest_above
from .model import SEED, Batch, decide, fit
from .preprocessing import NONE, REPORTS, ROOT, VERTICALS, load, save_report
from .sequence import train_crf

GRID = np.arange(10, 91, 2) / 100


def split_groups(chats):
    keys = {}
    groups = [keys.setdefault(c.group(), len(keys)) for c in chats]
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    a, b = next(split.split(chats, groups=groups))
    train, control = [chats[i] for i in a], [chats[i] for i in b]
    if {r.chat_id for r in train} & {r.chat_id for r in control}:
        raise ValueError("Один ID с разными диалогами пересёк границу разбиения")
    return train, control


def tune(batch, scores):
    winners, confidence = batch.best(scores)
    gold = np.array([r.target for r in batch.chats])
    vertical = np.array([r.vertical for r in batch.chats])
    curves = {}
    for v in VERTICALS:
        mask = vertical == v
        selected = confidence[mask, None] >= GRID
        correct = (winners[mask] == gold[mask]) & (gold[mask] != NONE)
        t = np.sum(gold[mask] != NONE)
        c = (selected & correct[:, None]).sum(axis=0)
        curves[v] = 2 * c / np.maximum(1, selected.sum(axis=0) + t)
    macro = np.mean(list(curves.values()), axis=0)
    common = float(GRID[macro.argmax()])
    return {
        "common": dict.fromkeys(VERTICALS, common),
        "separate": {v: float(GRID[f.argmax()]) for v, f in curves.items()},
    }


def evaluate_run(batch, predictions):
    return report(batch.chats, batch.choices, predictions)


def export(results):
    save_report("experiments.json", results)
    with (REPORTS / "experiments.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "stage",
                "split",
                "model",
                "threshold",
                *VERTICALS,
                "macro_f1",
                "macro_precision",
                "macro_recall",
                "micro_candidate_recall",
                "fp_none",
                "missed",
                "wrong",
                "boundary",
            ]
        )
        for key, result in results.items():
            s = result["scores"]
            micro = s["micro"]
            values = [s[v]["f1"] for v in VERTICALS]
            values.extend(s["macro"][k] for k in ("f1", "precision", "recall"))
            values.append(micro["candidate_recall"])
            writer.writerow(
                [
                    *key.split("/"),
                    *[round(n, 6) for n in values],
                    micro["false_positives"],
                    micro["missed"],
                    micro["wrong_price"],
                    micro["boundary"],
                ]
            )


def subset_report(batch, predictions, excluded):
    indices = [i for i, row in enumerate(batch.chats) if row.group() not in excluded]
    return report(
        [batch.chats[i] for i in indices],
        [batch.choices[i] for i in indices],
        [predictions[i] for i in indices],
    )


def train_v1():
    train, val = load("train"), load("val")
    part, control = split_groups(train)
    train_keys = {r.group() for r in train}
    val_keys = {r.group() for r in val}
    results = {}
    stats = {
        "train_part": len(part),
        "control": len(control),
        "control_by_vertical": Counter(c.vertical for c in control),
        "control_without_val": sum(c.group() not in val_keys for c in control),
        "full_train": len(train),
        "validation_without_train": sum(c.group() not in train_keys for c in val),
    }
    for name, rows in [("val", val), ("control", control)]:
        batch = Batch.build(rows)
        predictions = [baseline.predict(r, o) for r, o in zip(rows, batch.choices)]
        results[f"rules/{name}/baseline/fixed"] = evaluate_run(batch, predictions)

    thresholds = {"pilot": {}, "full": {}}
    for stage, fit_rows in [("pilot", part), ("full", train)]:
        print("Обучение", stage, len(fit_rows), flush=True)
        training = Batch.build(fit_rows)
        model = fit(training)
        crf_path = ROOT / "models" / f"{stage}.crfsuite"
        stats[stage + "_crf"] = train_crf(fit_rows, crf_path)
        splits = [("val", val)]
        if stage == "pilot":
            splits.append(("control", control))
        for split, rows in splits:
            for name, batch, scores in all_scores(rows, model, crf_path):
                if split == "val":
                    thresholds[stage][name] = tune(batch, scores)
                modes = thresholds[stage][name].copy()
                if stage == "full":
                    modes["frozen"] = thresholds["pilot"][name]["common"]
                for mode, cutoffs in modes.items():
                    key = f"{stage}/{split}/{name}/{mode}"
                    preds = decide(batch, scores, cutoffs)
                    results[key] = evaluate_run(batch, preds)
                    print(key, round(results[key]["scores"]["macro"]["f1"], 6))
                    if name == "filtered" and mode == "common":
                        if stage == "full":
                            results["full/unseen/filtered/common"] = subset_report(
                                batch, preds, train_keys
                            )
                            results["full/val/largest/common"] = evaluate_run(
                                batch, largest_above(batch, scores, cutoffs)
                            )
                        if split == "control":
                            results["pilot/unseen_control/filtered/common"] = (
                                subset_report(batch, preds, val_keys)
                            )
    labels, weights = training.labels()
    stats.update(
        candidates=len(labels),
        positive_candidates=int(labels.sum()),
        zero_weight_candidates=int(sum(weights == 0)),
        unreachable_train=sum(
            r.target != NONE and all(c.text != r.target for c in opts)
            for r, opts in zip(train, training.choices)
        ),
    )
    save_report("training.json", stats)
    save_report("thresholds.json", thresholds)
    joblib.dump(
        (model, thresholds["full"]["filtered"]["common"]), MODEL_PATH, compress=3
    )
    export(results)


def main():
    if sys.argv[1:] == ["--v1"]:
        train_v1()
        return

    # V4 сама разбирает параметры запуска. Локальный импорт исключает цикл
    # с train_v2, который использует функцию tune из этого модуля.
    from .train_v4 import main as train_final

    train_final()


if __name__ == "__main__":
    main()
