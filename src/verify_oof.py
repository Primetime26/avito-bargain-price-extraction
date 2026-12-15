"""Вложенные прогнозы для обучения проверки лидера без доступа к внешней части."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
from time import perf_counter

import joblib
import numpy as np

from .cv import CACHE, FOLDS, cached, groups, outer_splits
from .cv_models import candidates, feature_pair
from .model import Batch, fit, probabilities
from .preprocessing import ROOT, load
from .rerank import build_ranking, final_scores, fit_rankers, rank_scores
from .sequence import crf_scores, train_crf
from .train_v2 import combine

STORE = ROOT / "models" / "verification"
PARTS = tuple(range(FOLDS))


def design(rows):
    splits = [check for _, check in outer_splits(rows)]
    group = groups(rows)
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            if set(group[a]) & set(group[b]):
                raise ValueError("Обнаружена общая группа")
    return splits


def directory(held):
    return STORE / ("hold_" + "".join(map(str, sorted(held))))


def prepare(held):
    """Одна модель на дополнении к паре или тройке. Возвращаем части по отдельности."""
    dest = directory(held)
    dest.mkdir(exist_ok=True, parents=True)
    stamp = dest / "base.json"
    if stamp.exists():
        return
    rows = load("train")
    splits = design(rows)
    used = np.ones(len(rows), bool)
    used[np.concatenate([splits[i] for i in held])] = False
    train = [rows[j] for j in np.flatnonzero(used)]
    t = perf_counter()
    model = fit(Batch.build(train))
    path = dest / "base.crfsuite"
    train_crf(train, path)
    fitted = perf_counter() - t
    for i in held:
        check = [rows[j] for j in splits[i]]
        regex = Batch.build(check)
        batch = build_ranking(
            regex, probabilities(model, regex), crf_scores(path, check)
        )
        joblib.dump(batch, dest / f"part{i}.joblib", compress=2)
    meta = {
        "held": held,
        "train": len(train),
        "fit_s": fitted,
        "seconds": perf_counter() - t,
    }
    stamp.write_text(json.dumps(meta))
    print(
        "Готов первый уровень", held, len(train), round(meta["seconds"], 1), flush=True
    )


def part(held, i):
    if i not in held:
        raise ValueError("Прогноз запрошен на обучающей части")
    return joblib.load(directory(held) / f"part{i}.joblib")


def leaders(held):
    """Для проверки на i обучаемся без i и j. Оба ранжировщика видят только оставшиеся три части."""
    dest = directory(held)
    stamp = dest / "leaders.json"
    if stamp.exists():
        return
    t = perf_counter()
    inner = [part((*held, k), k) for k in PARTS if k not in held]
    train = combine(inner)
    checks = [part(held, j) for j in held]
    check = combine(checks)
    models = fit_rankers(train)
    v2 = final_scores(check, rank_scores(check, models)[1])
    x, z = feature_pair(train, check)
    context = candidates(train, check, x, z)
    offset = 0
    for j, batch in zip(held, checks, strict=True):
        end = offset + len(batch.flags)
        joblib.dump(
            {"v2": v2[offset:end], "context": context[offset:end]},
            dest / f"scores{j}.joblib",
        )
        offset = end
    meta = {"held": held, "train": len(train.chats), "seconds": perf_counter() - t}
    stamp.write_text(json.dumps(meta))
    print("Готовы лидеры", held, round(meta["seconds"], 1), flush=True)


def outer(i):
    """Уже зафиксированные прогнозы из исследования после V3."""
    folder = CACHE / f"fold{i}"
    batch = cached(i, "outer")
    v2 = joblib.load(folder / "control.joblib")["v2"]
    context = joblib.load(folder / "experiments.joblib")[0]["candidate"]
    return batch, {"v2": v2, "context": context}


def inner(i, j):
    if i == j:
        raise ValueError("Нельзя использовать внешнюю часть в обучении")
    if i == FOLDS:
        return outer(j)
    return part((i, j), j), joblib.load(directory((i, j)) / f"scores{j}.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    STORE.mkdir(parents=True, exist_ok=True)
    train = load("train")
    index = design(train)
    key = sha256(joblib.hash((train, index)).encode()).hexdigest()
    manifest = STORE / "split.txt"
    if manifest.exists() and manifest.read_text() != key:
        raise ValueError("Разбиение изменилось. Сохраните старый кэш отдельно.")
    manifest.write_text(key)
    for i, check in enumerate(index):
        if cached(i, "outer").chats != [train[j] for j in check]:
            raise ValueError("Нет соответствия исходным частям V2")
    pairs = list(combinations(PARTS, 2))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(prepare, [*combinations(PARTS, 3), *pairs]))
        list(pool.map(leaders, pairs))


if __name__ == "__main__":
    main()
