"""Последняя проверка V5 на разбиениях V4. Тестовые данные не читаются."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev

import joblib
import numpy as np

from .cv import FOLDS
from .cv import groups as group_ids
from .cv_diagnostics import paired
from .final_checks import metrics
from .joint import fit_joint, joint_scores, variants
from .joint_features import feature_groups
from .metrics import exact_match
from .preprocessing import NONE, ROOT, VERTICALS, load, save_report
from .rerank import ranking_data
from .v4 import V4_DIR, rank_both
from .verify_features import examples
from .verify_oof import PARTS, STORE, design, inner, outer
from .verify_report import transitions
from .verify_train import check_scores

CACHE = ROOT / "models" / "cv5"


def prepare_fold(i):
    train = load("train")
    splits = design(train)
    for j in PARTS:
        batch, scores = outer(i) if j == i else inner(i, j)
        if batch.chats != [train[k] for k in splits[j]]:
            raise ValueError("Изменились группы или порядок диалогов")
        groups = feature_groups(batch, scores)
        joblib.dump(groups, CACHE / f"part_{i}_{j}.joblib", compress=2)
        print("Готовы признаки", i, j, len(groups), flush=True)


def prepare(jobs):
    CACHE.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(prepare_fold, PARTS))


def training_parts(i, train, splits):
    rows, groups = [], []
    for j in PARTS:
        if j == i:
            continue
        k = j if i == FOLDS else i
        part = joblib.load(CACHE / f"part_{k}_{j}.joblib")
        if len(part) != len(splits[j]):
            raise ValueError("Неполная обучающая часть")
        rows.extend(train[idx] for idx in splits[j])
        groups.extend(part)
    return rows, groups


def fit_fold(i):
    train = load("train")
    rows, groups = training_parts(i, train, design(train))
    print("Обучение", i, len(rows), flush=True)
    models = fit_joint(rows, groups)
    held = joblib.load(CACHE / f"part_{i}_{i}.joblib")
    pred = joint_scores(models, held)
    joblib.dump(pred, CACHE / f"pred_{i}.joblib", compress=2)
    print("Внешняя проверка", i, len(pred), flush=True)


def fit_folds(jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(fit_fold, PARTS))


def predict_all(groups, confidence, scores):
    answers = {}
    for group, p, (tree, linear) in zip(groups, confidence, scores, strict=True):
        for name, answer in variants(group, p, tree, linear).items():
            answers.setdefault(name, []).append(answer)
    return answers


def error_counts(rows, options, pred):
    """Разделяем все пропуски. Нулевые оценки после правил исключены."""
    counts = {"rejected": 0, "alternative": 0, "unavailable": 0}
    for r, group, p in zip(rows, options, pred, strict=True):
        if p == NONE and r.target != NONE:
            if group and group[0] == r.target:
                counts["rejected"] += 1
            elif r.target in group:
                counts["alternative"] += 1
            else:
                counts["unavailable"] += 1
    return counts


def recovery_diagnostics(rows, predictions):
    """Где модели совпадают и в каких случаях исправляют разные пропуски V4."""
    result = {}
    for v in (*VERTICALS, "all"):
        idx = [i for i, r in enumerate(rows) if v == "all" or r.vertical == v]
        gold = [rows[i].target for i in idx]
        v4, recover, tree, linear = (
            [predictions[k][i] for i in idx]
            for k in ("v4", "recover", "tree", "linear")
        )
        extra = {"tree_only": 0, "linear_only": 0, "both": 0}
        for y, old, a, b in zip(gold, v4, tree, linear, strict=True):
            if y != NONE and old == NONE and y in (a, b):
                key = "both" if a == b else "tree_only" if y == a else "linear_only"
                extra[key] += 1
        result[v] = {
            "v4": exact_match(gold, v4),
            "recover": exact_match(gold, recover),
            "corrected_misses": extra,
        }
    return result


def details(rows, options, predictions):
    base = predictions["v4"]
    table = {}
    for name, pred in predictions.items():
        result = metrics(rows, pred)
        result["vs_v4"] = transitions(rows, base, pred)
        if name == "v4":
            result["misses"] = error_counts(rows, options, base)
            result["by_vertical"] = {}
            for v in VERTICALS:
                idx = [i for i, r in enumerate(rows) if r.vertical == v]
                result["by_vertical"][v] = error_counts(
                    [rows[i] for i in idx],
                    [options[i] for i in idx],
                    [base[i] for i in idx],
                )
        result["recovered_leaders"] = sum(
            bool(g) and r.target == g[0] == b and a == NONE
            for r, g, a, b in zip(rows, options, base, pred, strict=True)
        )
        result["different"] = sum(a != b for a, b in zip(base, pred, strict=True))
        table[name] = result
    return table


def choose(table):
    valid = [
        name
        for name, run in table.items()
        if run["wins"] >= 4 and run["interval"][0] > 0
    ]
    return max(["v4", *valid], key=lambda name: table[name]["mean"])


def evaluate_train():
    train = load("train")
    splits = design(train)
    rows, options, folds = [], [], []
    predictions = {}
    for i, idx in enumerate(splits):
        part = [train[k] for k in idx]
        groups = joblib.load(CACHE / f"part_{i}_{i}.joblib")
        p = joblib.load(STORE / f"verified_{i}.joblib")[0]["context"]["blend"]
        scores = joblib.load(CACHE / f"pred_{i}.joblib")
        answers = predict_all(groups, p, scores)
        rows.extend(part)
        options.extend([[c.text for c in g] for g in groups])
        folds.append({name: metrics(part, pred) for name, pred in answers.items()})
        for name, out in answers.items():
            predictions.setdefault(name, []).extend(out)
    if predictions["v4"] != joblib.load(STORE / "oof_outputs.joblib")["context_blend"]:
        raise ValueError("Внешние прогнозы V4 не воспроизведены")
    pooled = details(rows, options, predictions)
    table = {}
    for name, pred in predictions.items():
        scores = [part[name]["macro"] for part in folds]
        diff = [part[name]["macro"] - part["v4"]["macro"] for part in folds]
        interval, vertical = paired(rows, predictions["v4"], pred, by_vertical=True)
        table[name] = {
            "mean": mean(scores),
            "std": stdev(scores),
            "wins": sum(d > 0 for d in diff),
            "delta": mean(diff),
            "interval": interval,
            "vertical_intervals": vertical,
            "pooled": pooled[name],
            "folds": [part[name] for part in folds],
        }
        print(
            name, round(mean(scores), 6), sum(d > 0 for d in diff), interval, flush=True
        )
    selected = choose(table)
    print("По train выбрана конфигурация", selected, flush=True)
    report = {
        "cv": table,
        "selected": selected,
        "oof_recovery": recovery_diagnostics(rows, predictions),
    }
    joblib.dump(predictions, CACHE / "oof.joblib", compress=2)
    save_report("v5.json", report)
    return report


def evaluate_val(report):
    """Только после фиксации результата по пяти внешним частям train."""
    train = load("train")
    models = fit_joint(*training_parts(FOLDS, train, design(train)))
    joblib.dump(models, CACHE / "joint.joblib", compress=3)
    rows = load("val")
    base, ranking, checks = joblib.load(V4_DIR / "pipeline.joblib")
    batch = ranking_data(rows, base, V4_DIR / "tags.crfsuite")
    scores = rank_both(batch, ranking)
    confidence = check_scores(checks, examples(batch, scores)["context"])
    options = feature_groups(batch, scores)
    answers = predict_all(options, confidence, joint_scores(models, options))
    if answers["v4"] != joblib.load(STORE / "val_outputs.joblib")["context_blend"]:
        raise ValueError("Контрольная V4 не совпала с сохранённой")
    joblib.dump(answers, CACHE / "val.joblib", compress=2)
    texts = [[c.text for c in group] for group in options]
    report["val"] = details(rows, texts, answers)
    report["val_recovery"] = recovery_diagnostics(rows, answers)
    ids = group_ids(train + rows)
    keep = np.flatnonzero(~np.isin(ids[len(train) :], ids[: len(train)]))
    report["val_unique_size"] = len(keep)
    for name, pred in answers.items():
        result = report["val"][name]
        result["unique_macro"] = metrics(
            [rows[i] for i in keep], [pred[i] for i in keep]
        )["macro"]
        result["interval"] = paired(rows, answers["v4"], pred)
        print("val", name, round(result["macro"], 6), flush=True)
    save_report("v5.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    prepare(args.jobs)
    fit_folds(args.jobs)
    report = evaluate_train()
    evaluate_val(report)


if __name__ == "__main__":
    main()
