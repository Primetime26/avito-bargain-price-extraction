"""Контроль чувствительности к seed и к обучению отдельной модели услуг."""

from time import perf_counter

import joblib
import numpy as np
from catboost import CatBoostClassifier

from .cv import CACHE, cached
from .cv_control import stages
from .cv_models import feature_pair
from .model import SEED
from .rerank import final_scores
from .train_v2 import combine

SEEDS = range(SEED, SEED + 5)


def stability(fold):
    folder = CACHE / f"fold{fold}"
    dest = folder / "seeds.joblib"
    if dest.exists():
        return
    train = combine([cached(fold, f"inner{i}") for i in range(4)])
    held = cached(fold, "outer")
    started = perf_counter()
    x, v = feature_pair(train, held)
    y, weights = train.labels()
    services = np.array([f["Services"] for f in train.flags])
    replace = np.array([f["Services"] for f in held.flags])
    block = np.array([f["cost_v1"] for f in held.flags])
    times = {"features": perf_counter() - started, "shared": [], "services": []}
    shared, specialist = [], []

    def fit(seed, separate):
        start = perf_counter()
        mask = weights > 0
        if separate:
            mask &= services
        model = CatBoostClassifier(
            iterations=180 if separate else 230,
            depth=5 if separate else 6,
            learning_rate=0.07,
            l2_leaf_reg=4,
            thread_count=4,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(x[mask], y[mask], sample_weight=weights[mask])
        times["services" if separate else "shared"].append(perf_counter() - start)
        return model.predict_proba(v[replace] if separate else v, thread_count=4)[:, 1]

    for seed in SEEDS:
        scores = fit(seed, False)
        shared.append(final_scores(held, np.where(block, 0, scores)))
        scores[replace] = fit(seed, True)
        specialist.append(final_scores(held, np.where(block, 0, scores)))

    first = joblib.load(folder / "experiments.joblib")[0]["candidate"]
    np.testing.assert_allclose(shared[0], first, atol=1e-8)
    joblib.dump((np.stack(shared), np.stack(specialist), times), dest)
    print("Разбиение", fold, "готово", round(perf_counter() - started, 1), flush=True)


if __name__ == "__main__":
    for index in stages():
        stability(index)
