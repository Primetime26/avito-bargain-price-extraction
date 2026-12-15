"""Оценки V2 и её компонентов на внешних частях. Без чтения теста."""

from time import perf_counter

import joblib
import numpy as np

from .cv import CACHE, FOLDS, cached, path_for
from .model import decide
from .preprocessing import VERTICALS
from .rerank import V2_PATH, final_scores, fit_rankers, rank_scores
from .train import tune
from .train_v2 import combine
from .v2_report import crf_only, original_scores


def crossfit(folds):
    scores = []
    for i, held in enumerate(folds):
        other = combine(folds[:i] + folds[i + 1 :])
        model = fit_rankers(other)
        _, q = rank_scores(held, model)
        scores.append(final_scores(held, q))
    return np.concatenate(scores)


def control(fold):
    path = CACHE / f"fold{fold}" / "control.joblib"
    if path.exists():
        return joblib.load(path)
    inner = [cached(fold, f"inner{i}") for i in range(4)]
    train = combine(inner)
    held = cached(fold, "outer")
    start = perf_counter()
    models = fit_rankers(train)
    elapsed = perf_counter() - start
    general, special = rank_scores(held, models)
    scores = final_scores(held, special)
    if fold == FOLDS:
        frozen, thresholds = joblib.load(V2_PATH)
        old = final_scores(held, rank_scores(held, frozen)[1])
        if not np.array_equal(
            decide(held, old, thresholds), decide(held, scores, thresholds)
        ):
            raise ValueError("Проверка воспроизводимости V2 не прошла")
    start = perf_counter()
    q = crossfit(inner)
    options = tune(train, q)
    elapsed_cv = perf_counter() - start
    components = {}
    for key in ("lr", "cb", "crf"):
        z = np.array([f[key] for f in train.flags])
        t = tune(train, z)["common"]
        components[key] = (np.array([f[key] for f in held.flags]), t)
    payload = {
        "seconds": elapsed,
        "inner_cv_s": elapsed_cv,
        "thresholds": options,
        "raw": special,
        "v2": scores,
        "general": final_scores(held, general),
        "v1": original_scores(held),
        "inner_oof": q,
        "components": components,
        "without_crf_only": final_scores(held, np.where(crf_only(held), 0, special)),
    }
    joblib.dump(models, path.parent / "v2.joblib", compress=2)
    joblib.dump(payload, path)
    return payload


def stages():
    for fold in range(FOLDS + 1):
        if not all(
            (path_for(fold, k) / "timing.json").exists()
            for k in ("outer", "inner0", "inner1", "inner2", "inner3")
        ):
            raise FileNotFoundError("Сначала запустите python -m src.cv")
        yield fold


if __name__ == "__main__":
    for fold in stages():
        result = control(fold)
        print("V2", fold, result["thresholds"]["common"][VERTICALS[0]], flush=True)
