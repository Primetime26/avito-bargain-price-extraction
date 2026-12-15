"""Групповые разбиения и повторное обучение первого уровня V2 без доступа к test."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold

from .model import SEED, Batch, fit, probabilities
from .preprocessing import NONE, ROOT, load
from .rerank import build_ranking
from .sequence import crf_scores, train_crf

CACHE = ROOT / "models" / "cv4"
FOLDS = 5


def groups(rows):
    """Компоненты связности по ID и по нормализованному диалогу."""
    parent = list(range(len(rows)))
    seen = {}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        for key in (row.chat_id, row.group()):
            j = seen.setdefault(key, i)
            parent[root(i)] = root(j)
    ids = {}
    return np.array([ids.setdefault(root(i), len(ids)) for i in range(len(rows))])


def outer_splits(rows):
    strata = [(r.vertical + ("_price" if r.target != NONE else "_none")) for r in rows]
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    group = groups(rows)
    visited = np.zeros(len(rows), dtype=int)
    for learn, check in splitter.split(rows, strata, group):
        if set(group[learn]) & set(group[check]):
            raise ValueError("Пересечение групп внешних разбиений")
        visited[check] += 1
        yield learn, check
    if not np.all(visited == 1):
        raise ValueError("Нарушено покрытие OOF")


def inner_splits(rows, learn):
    """Воспроизводим отбор 80% и четыре внутренние части V2."""
    group = groups([rows[i] for i in learn])
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED + 1)
    part, _ = next(split.split(learn, groups=group))
    subset = learn[part]
    splitter = GroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    for a, b in splitter.split(subset, groups=groups([rows[i] for i in subset])):
        yield subset[a], subset[b]


def tasks(rows):
    for fold, (a, b) in enumerate(outer_splits(rows)):
        yield fold, "outer", a, b
        for j, (u, v) in enumerate(inner_splits(rows, a)):
            yield fold, f"inner{j}", u, v
    # Финальная модель на всех данных train, контроль только на val.
    indices = np.arange(len(rows))
    yield FOLDS, "outer", indices, None
    for j, (u, v) in enumerate(inner_splits(rows, indices)):
        yield FOLDS, f"inner{j}", u, v


def path_for(fold, name):
    return CACHE / f"fold{fold}" / name


def fit_one(task):
    fold, name, train_idx, eval_idx = task
    rows = load("train")
    train = [rows[i] for i in train_idx]
    check = load("val") if eval_idx is None else [rows[i] for i in eval_idx]
    dest = path_for(fold, name)
    dest.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(joblib.hash((train, check)).encode()).hexdigest()
    stamp = dest / "timing.json"
    if stamp.exists() and json.loads(stamp.read_text())["data_key"] == key:
        return
    print("Обучение", fold, name, len(train), len(check), flush=True)
    started = perf_counter()
    model = fit(Batch.build(train))
    first = perf_counter()
    train_crf(train, dest / "tags.crfsuite")
    second = perf_counter()
    regex = Batch.build(check)
    scores = probabilities(model, regex)
    spans = crf_scores(dest / "tags.crfsuite", check)
    batch = build_ranking(regex, scores, spans)
    joblib.dump(model, dest / "base.joblib", compress=2)
    joblib.dump(batch, dest / "ranking.joblib", compress=2)
    timing = {
        "data_key": key,
        "train": len(train),
        "check": len(check),
        "base_s": first - started,
        "crf_s": second - first,
        "transform_s": perf_counter() - second,
    }
    stamp.write_text(json.dumps(timing))
    print("Готово", fold, name, round(perf_counter() - started, 1), flush=True)


def cached(fold, name):
    return joblib.load(path_for(fold, name) / "ranking.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    jobs = list(tasks(load("train")))
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        list(workers.map(fit_one, jobs))


if __name__ == "__main__":
    main()
