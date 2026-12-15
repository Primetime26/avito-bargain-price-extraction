"""Усреднение прогнозов четырёх внутренних моделей на незнакомых группах."""

from time import perf_counter

import joblib
import numpy as np

from .cv import CACHE, cached, path_for
from .cv_control import control, stages
from .rerank import final_scores, key, rank_scores, ranking_data


def average(fold):
    root = CACHE / f"fold{fold}"
    dest = root / "average.joblib"
    if dest.exists():
        return
    control(fold)
    started = perf_counter()
    models = joblib.load(root / "v2.joblib")
    rows = cached(fold, "outer").chats
    pools = [{} for _ in rows]
    for i in range(4):
        directory = path_for(fold, f"inner{i}")
        batch = ranking_data(
            rows, joblib.load(directory / "base.joblib"), directory / "tags.crfsuite"
        )
        scores = final_scores(batch, rank_scores(batch, models)[1])
        offset = 0
        for opts, pool in zip(batch.choices, pools, strict=True):
            for c in opts:
                point = key(c)
                if point not in pool:
                    pool[point] = [c, 0.0]
                pool[point][1] += scores[offset] / 4
                offset += 1
    choices = [[z[0] for z in pool.values()] for pool in pools]
    values = np.array([z[1] for pool in pools for z in pool.values()])
    joblib.dump((choices, values, perf_counter() - started), dest)
    print("Среднее", fold, round(perf_counter() - started), flush=True)


if __name__ == "__main__":
    for index in stages():
        average(index)
