"""Сравнение V4 с выбором по вертикалям и с заменой отклонённого лидера."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from statistics import mean, stdev

import joblib

from .cv import FOLDS
from .cv_diagnostics import paired
from .metrics import exact_match
from .preprocessing import NONE, VERTICALS, load, save_report
from .verify_features import alternatives, build_features, examples
from .verify_oof import (
    PARTS,
    STORE,
    design,
    directory,
    inner,
    leaders,
    outer,
    part,
    prepare,
)
from .verify_train import BASE_LIMIT, LIMIT, check_scores, fit_checks, select_answers


def route_data(jobs):
    # Ещё один уровень нужен для проверки всей V4, включая проверяющие модели.
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        list(workers.map(prepare, combinations(PARTS, 4)))
        list(workers.map(leaders, combinations(PARTS, 3)))


def metrics(rows, pred):
    gold = [r.target for r in rows]
    result = exact_match(gold, pred)
    for v in VERTICALS:
        ids = [i for i, r in enumerate(rows) if r.vertical == v]
        result[v] = exact_match([gold[i] for i in ids], [pred[i] for i in ids])["f1"]
    result["macro"] = mean(result[v] for v in VERTICALS)
    return result


def margins(rows, v2, v4):
    a, b = metrics(rows, v2), metrics(rows, v4)
    return {v: b[v] - a[v] for v in VERTICALS}


def route_pair(held):
    """Обучаем проверку без обеих частей. На j выбираем модель для i и наоборот."""
    train, chosen = [], []
    for k in PARTS:
        if k in held:
            continue
        excluded = (*held, k)
        batch = part(excluded, k)
        scores = joblib.load(directory(excluded) / f"scores{k}.joblib")
        train.extend(batch.chats)
        chosen.extend(examples(batch, scores)["context"])
    models = fit_checks(train, chosen)
    result = {}
    for i, j in (held, held[::-1]):
        rows, items = build_features(i, j)
        v2 = select_answers(items["v2"], [c.score for c in items["v2"]], BASE_LIMIT)
        v4 = select_answers(items["context"], check_scores(models, items["context"]))
        result[i, j] = margins(rows, v2, v4)
    print("Сравнение на внутренних частях", held, flush=True)
    return result


def choose_route(deltas):
    route = {}
    for v in VERTICALS:
        diff = [d[v] for d in deltas]
        wins = sum(x > 0 for x in diff)
        route[v] = "v4" if wins > len(diff) / 2 and mean(diff) > 0 else "v2"
    return route


def other_scores(i):
    """Проверку альтернатив обучаем на позициях 2 и 3 в прогнозах без части i."""
    rows, train = [], []
    for j in PARTS:
        if i == j:
            continue
        batch, scores = inner(i, j)
        for idx, candidate in alternatives(batch, scores):
            rows.append(batch.chats[idx])
            train.append(candidate)
    checks = fit_checks(rows, train)
    batch, scores = outer(i)
    options = list(alternatives(batch, scores))
    probabilities = check_scores(checks, [c for _, c in options])
    result = [
        (idx, c.answer, float(p))
        for (idx, c), p in zip(options, probabilities, strict=True)
    ]
    print("Проверка альтернатив", i, len(train), len(options), flush=True)
    return result


def replace_rejected(pred, options):
    best = {}
    for i, text, p in options:
        if pred[i] == NONE and p >= LIMIT and (i not in best or p > best[i][0]):
            best[i] = (p, text)
    return [best[i][1] if i in best else original for i, original in enumerate(pred)]


def compare_fold(rows, v2, v4, route, options):
    routed = [
        a if route[r.vertical] == "v2" else b
        for r, a, b in zip(rows, v2, v4, strict=True)
    ]
    answers = {
        "v2": v2,
        "v4": v4,
        "route": routed,
        "top3": replace_rejected(v4, options),
    }
    return answers, {name: metrics(rows, pred) for name, pred in answers.items()}


def select_variant(table):
    # Дополнительная сложность оправдана при устойчивом выигрыше над самой V4.
    eligible = ["v4"]
    for k in ("route", "top3"):
        if table[k]["wins_vs_v4"] >= 4 and table[k]["interval_vs_v4"][0] > 0:
            eligible.append(k)
    return max(eligible, key=lambda name: table[name]["mean"])


def compare_train(pairs, others):
    train = load("train")
    splits = design(train)
    deltas = {k: v for pair in pairs for k, v in pair.items()}
    old = joblib.load(STORE / "oof_outputs.joblib")
    runs = []
    rows = []
    routing = []
    outer_delta = []
    for i, idx in enumerate(splits):
        part_rows = [train[k] for k in idx]
        if part_rows != build_features(i)[0]:
            raise ValueError("Порядок внешних диалогов изменился")
        span = slice(len(rows), len(rows) + len(idx))
        rows.extend(part_rows)
        v2, v4 = old["v2_base"][span], old["context_blend"][span]
        inner_delta = [deltas[i, j] for j in PARTS if i != j]
        route = choose_route(inner_delta)
        routing.append({"selection": route, "inner_delta": inner_delta})
        outer_delta.append(margins(part_rows, v2, v4))
        runs.append(compare_fold(part_rows, v2, v4, route, others[i]))
    all_predictions = {
        key: [a for output, _ in runs for a in output[key]] for key in runs[0][0]
    }
    table = {}
    for name, prediction in all_predictions.items():
        folds = [scores[name] for _, scores in runs]
        values = [f["macro"] for f in folds]
        result = {
            "mean": mean(values),
            "std": stdev(values),
            "folds": folds,
            "pooled": metrics(rows, prediction),
        }
        for base in ("v2", "v4"):
            result["wins_vs_" + base] = sum(
                score[name]["macro"] > score[base]["macro"] for _, score in runs
            )
            result["interval_vs_" + base] = paired(
                rows, all_predictions[base], prediction
            )
        table[name] = result
        print(
            name,
            round(result["mean"], 6),
            result["wins_vs_v4"],
            result["interval_vs_v4"],
            flush=True,
        )
    return {
        "cv": table,
        "routing": routing,
        "full_route": choose_route(outer_delta),
        "selected": select_variant(table),
    }


def finish(pairs, others):
    report = compare_train(pairs, others)
    print("Выбор на train", report["selected"], report["full_route"], flush=True)
    save_report("final.json", report)
    old = joblib.load(STORE / "val_outputs.joblib")
    val = load("val")
    if val != build_features(FOLDS)[0]:
        raise ValueError("Порядок диалогов val изменился")
    _, report["val"] = compare_fold(
        val,
        old["v2_base"],
        old["context_blend"],
        report["full_route"],
        other_scores(FOLDS),
    )
    save_report("final.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    route_data(args.jobs)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pairs = list(pool.map(route_pair, combinations(PARTS, 2)))
        others = list(pool.map(other_scores, PARTS))
    finish(pairs, others)


if __name__ == "__main__":
    main()
