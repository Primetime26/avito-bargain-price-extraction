"""Финальная оценка на одних и тех же строках и в одном порядке для всех моделей."""

import csv
import json
from statistics import mean, stdev

import joblib
import numpy as np

from .cv import CACHE, FOLDS, cached, groups, outer_splits, path_for
from .cv_control import control
from .cv_diagnostics import candidate_info, diagnose, paired
from .cv_seeds import SEEDS
from .expanded import extend
from .metrics import evaluate
from .model import Batch, decide
from .preprocessing import NONE, REPORTS, VERTICALS, load, save_report
from .rerank import final_scores
from .service_adjustment import service_scores
from .train_v2 import combine
from .v2_report import crf_only


def cutoff(n):
    return dict.fromkeys(VERTICALS, n)


def gated(batch, scores, confidence, threshold):
    """Если диалог прошёл фильтр, сравниваем цены внутри его группы."""
    names, best = batch.best(scores)
    return [
        s if p >= threshold and maximum > -1e8 else NONE
        for s, p, maximum in zip(names, confidence, best, strict=True)
    ]


def selection(batch, keep):
    result = []
    start = 0
    for opts in batch.choices:
        result.append([c for j, c in enumerate(opts, start) if keep[j]])
        start += len(opts)
    return result


def run_fold(fold):
    directory = CACHE / f"fold{fold}"
    b = cached(fold, "outer")
    d = control(fold)
    results = {}
    predictions = {}

    def record(name, pred, time_s, options=None):
        pool = b.choices if options is None else options
        predictions[name] = pred
        scores = evaluate(b.chats, pred, [[c.text for c in group] for group in pool])
        results[name] = {"scores": scores, "fit_s": float(time_s)}

    timing = [
        json.loads((path_for(fold, k) / "timing.json").read_text())
        for k in ("outer", "inner0", "inner1", "inner2", "inner3")
    ]
    base = sum(x["base_s"] + x["crf_s"] for x in timing)
    direct = timing[0]["base_s"] + timing[0]["crf_s"]
    full = base + d["seconds"]
    for name, (s, t) in d["components"].items():
        allowed = [
            f["crf"] > 0 if name == "crf" else not f["outside_regex"] for f in b.flags
        ]
        record(name, decide(b, s, t), direct, selection(b, allowed))
    record(
        "v1",
        decide(b, d["v1"], cutoff(0.44)),
        direct,
        selection(b, [not f["outside_regex"] or f["crf"] > 0 for f in b.flags]),
    )
    for name in ("v2", "general", "without_crf_only"):
        pool = selection(b, ~crf_only(b)) if name == "without_crf_only" else None
        record(name, decide(b, d[name], cutoff(0.32)), full, pool)
    v3 = final_scores(b, service_scores(b, d["raw"]))
    record("v3", decide(b, v3, cutoff(0.32)), full)
    for name, t in d["thresholds"].items():
        record("inner_" + name, decide(b, d["v2"], t), full + d["inner_cv_s"])

    opts, s, _seconds = joblib.load(directory / "average.joblib")
    bag = Batch(b.chats, opts, [], [])
    record("fold_mean", decide(bag, s, cutoff(0.32)), full, opts)
    extra = extend(b)
    z, t = joblib.load(directory / "experiments.joblib")
    mask = np.array([f["cost_v1"] for f in b.flags])
    rank = np.where(mask, -1e9, z["rank"])
    joint = np.where(mask, -1e9, z["joint"])
    joint_time = base + t["joint"] + t["features"]
    record("rank_none", decide(b, joint, cutoff(0)), joint_time)
    record(
        "candidate",
        decide(b, z["candidate"], cutoff(0.32)),
        base + t["candidate"] + t["features"],
    )
    record(
        "expanded",
        decide(extra, z["expanded"], cutoff(0.32)),
        base + t["expanded"] + t["extra_features"],
        extra.choices,
    )
    record(
        "stack_mean",
        decide(b, (d["v2"] + z["candidate"]) / 2, cutoff(0.32)),
        full + t["candidate"] + t["features"],
    )
    shared, special, duration = joblib.load(directory / "seeds.joblib")
    single = (
        base + duration["features"] + duration["shared"][0] + duration["services"][0]
    )
    shared_time = base + duration["features"] + sum(duration["shared"])
    record("rich_special", decide(b, special[0], cutoff(0.32)), single)
    record("rich_mean", decide(b, shared.mean(0), cutoff(0.32)), shared_time)
    record(
        "rich_special_mean",
        decide(b, special.mean(0), cutoff(0.32)),
        shared_time + sum(duration["services"]),
    )
    stability = {}
    pool = [[c.text for c in group] for group in b.choices]
    for label, all_scores in (("candidate", shared), ("rich_special", special)):
        per_seed = {}
        for seed, trial in zip(SEEDS, all_scores, strict=True):
            quality = evaluate(b.chats, decide(b, trial, cutoff(0.32)), pool)
            per_seed[seed] = {k: quality[k]["f1"] for k in (*VERTICALS, "macro")}
        stability[label] = per_seed
    stability["time_s"] = duration
    _, confidence = b.best(d["v2"])
    safe = np.where(d["v2"] > 0, d["v2"], -1e9)
    record(
        "platt",
        gated(b, safe, z["calibration"], 0.4),
        full + d["inner_cv_s"] + t["calibration"],
    )
    record(
        "v2_rank", gated(b, rank, confidence, 0.32), full + t["features"] + t["rank"]
    )
    for key, limit in (("lr", 0.35), ("svm", 0), ("cat", 0.35), ("lgb", 0.35)):
        duration = base + t["features"] + t["rank"] + t[key]
        if key in ("lr", "svm"):
            duration += t["tfidf"]
        record("gate_" + key, gated(b, rank, z[key], limit), duration)
    blended = (z["cat"] + z["lgb"]) / 2
    record(
        "gate_mean",
        gated(b, rank, blended, 0.35),
        base + t["features"] + t["rank"] + t["cat"] + t["lgb"],
    )
    # Две разные оценки: наличие ставки в диалоге и точность строки-лидера.
    record(
        "confidence_mean",
        gated(b, safe, (blended + confidence) / 2, 0.35),
        full + t["features"] + t["cat"] + t["lgb"],
    )
    # Для ранжирования сравниваем логарифмы шансов и относительные оценки PairLogit.
    p = np.clip(d["v2"], 0.0001, 0.9999)
    ordering = np.log(p / (1 - p)) + rank
    record(
        "rank_blend",
        gated(b, ordering, (blended + confidence) / 2, 0.35),
        full + t["features"] + t["rank"] + t["cat"] + t["lgb"],
    )
    scores, elapsed, _history = joblib.load(directory / "neural.joblib")
    scores = np.where([f["cost_v1"] for f in b.flags], 0, scores)
    record("span_net", decide(b, scores, cutoff(0.5)), direct + elapsed)
    record(
        "net_mean",
        decide(b, 0.75 * d["v2"] + 0.25 * scores, cutoff(0.32)),
        full + elapsed,
    )
    return b, d["v2"], results, predictions, candidate_info(extra), stability


def combine_results(runs):
    return {k: [x for run in runs for x in run[3][k]] for k in runs[0][3]}


def summary(runs, validation):
    batch = combine([r[0] for r in runs])
    predictions = combine_results(runs)
    result = {}
    ids = groups(batch.chats)
    for name, pred in predictions.items():
        raw = [r[2][name] for r in runs]
        folds = [r["scores"]["macro"]["f1"] for r in raw]
        difference = [
            s - r[2]["v2"]["scores"]["macro"]["f1"]
            for s, r in zip(folds, runs, strict=True)
        ]
        pooled = evaluate(
            batch.chats, pred, [[c.text for c in g] for g in batch.choices]
        )
        for v in (*VERTICALS, "micro"):
            hits = sum(r["scores"][v]["candidate_hits"] for r in raw)
            pooled[v]["candidate_hits"] = hits
            pooled[v]["candidate_recall"] = hits / pooled[v]["T"]
        pooled["macro"]["candidate_recall"] = mean(
            pooled[k]["candidate_recall"] for k in VERTICALS
        )
        interval, per_vertical = paired(
            batch.chats, predictions["v2"], pred, ids=ids, by_vertical=True
        )
        result[name] = {
            "mean": mean(folds),
            "std": stdev(folds),
            "delta": mean(difference),
            "wins": sum(x > 0 for x in difference),
            "delta_95": interval,
            "vertical_delta_95": per_vertical,
            "cv_fit_s": sum(r["fit_s"] for r in raw),
            "folds": raw,
            "oof": pooled,
            "val": validation[2][name],
        }
    return result


def export(table):
    columns = [
        "name",
        "mean",
        "std",
        "delta",
        "wins",
        "low",
        "high",
        "fit_s",
        "oof_macro",
        "candidate_recall",
        *VERTICALS,
        "val_macro",
        *["val_" + v for v in VERTICALS],
    ]
    with (REPORTS / "cv.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for name, z in table.items():
            oof = z["oof"]
            val = z["val"]["scores"]
            numbers = [
                z["mean"],
                z["std"],
                z["delta"],
                z["wins"],
                *z["delta_95"],
                z["cv_fit_s"],
                oof["macro"]["f1"],
                oof["micro"]["candidate_recall"],
                *[oof[k]["f1"] for k in VERTICALS],
                val["macro"]["f1"],
                *[val[k]["f1"] for k in VERTICALS],
            ]
            writer.writerow([name, *[round(v, 6) for v in numbers]])


def main():
    runs = [run_fold(i) for i in range(FOLDS)]
    validation = run_fold(FOLDS)
    table = summary(runs, validation)
    batch = combine([r[0] for r in runs])
    predictions = combine_results(runs)
    rows = load("train")
    indices = np.concatenate([v for _, v in outer_splits(rows)])
    if batch.chats != [rows[i] for i in indices] or validation[0].chats != load("val"):
        raise ValueError(
            "Данные или порядок строк изменились. Нужен новый каталог кэша"
        )
    connected = groups(rows + validation[0].chats)
    valid = ~np.isin(connected[len(rows) :], connected[: len(rows)])
    clean_val = [r for r, use in zip(validation[0].chats, valid) if use]
    for name, pred in validation[3].items():
        values = [s for s, use in zip(pred, valid) if use]
        quality = evaluate(clean_val, values, [[] for _ in values])
        table[name]["val_without_overlap"] = {
            k: quality[k]["f1"] for k in (*VERTICALS, "macro")
        }
    report = {
        "val_unique_rows": len(clean_val),
        "train_groups": len(set(connected[: len(rows)])),
        "models": table,
        "train": diagnose(batch, predictions, np.concatenate([r[1] for r in runs])),
        "val": diagnose(validation[0], validation[3], validation[1]),
        "expanded_folds": [r[4] for r in runs],
        "expanded_val": validation[4],
        "seed_folds": [r[5] for r in runs],
        "seed_val": validation[5],
        "sizes": [len(r[0].chats) for r in runs],
        "timing_s": [
            {
                "level1": {
                    k: json.loads((path_for(i, k) / "timing.json").read_text())
                    for k in ("outer", "inner0", "inner1", "inner2", "inner3")
                },
                "rankers": control(i)["seconds"],
                "recalibration_cv": control(i)["inner_cv_s"],
                "new_methods": joblib.load(CACHE / f"fold{i}" / "experiments.joblib")[
                    1
                ],
                "span_net": joblib.load(CACHE / f"fold{i}" / "neural.joblib")[1],
                "fold_mean_inference": joblib.load(
                    CACHE / f"fold{i}" / "average.joblib"
                )[2],
            }
            for i in range(FOLDS + 1)
        ],
        "thresholds": [control(i)["thresholds"] for i in range(FOLDS + 1)],
        "component_thresholds": [
            {k: val[1] for k, val in control(i)["components"].items()}
            for i in range(FOLDS + 1)
        ],
        "neural_loss": [
            joblib.load(CACHE / f"fold{i}" / "neural.joblib")[2]
            for i in range(FOLDS + 1)
        ],
    }
    for stage in report["timing_s"]:
        for timing in stage["level1"].values():
            timing.pop("data_key")
    save_report("cv.json", report)
    export(table)
    joblib.dump(
        {"train_indices": indices, "oof": predictions, "val": validation[3]},
        CACHE / "predictions.joblib",
        compress=3,
    )
    for name, r in table.items():
        print(
            name,
            round(r["mean"], 6),
            round(r["delta"], 6),
            r["wins"],
            round(r["val"]["scores"]["macro"]["f1"], 6),
        )


if __name__ == "__main__":
    main()
