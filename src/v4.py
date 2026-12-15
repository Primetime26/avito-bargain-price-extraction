"""V4. Контекстный выбор цены и отдельная проверка точности фрагмента."""

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer

from .cv_models import candidate_scores, fit_candidates
from .expanded import richer_features
from .preprocessing import ROOT, load
from .rerank import final_scores, fit_rankers, rank_scores, ranking_data
from .verify_features import examples
from .verify_train import check_scores, select_answers

V4_DIR = ROOT / "models" / "v4"


def fit_ranking(batch):
    fields = DictVectorizer(sparse=False, dtype=np.float32)
    x = fields.fit_transform(richer_features(batch))
    return fields, fit_candidates(batch, x), fit_rankers(batch)


def rank_both(batch, ranking):
    if not batch.flags:
        return {"v2": np.array([]), "context": np.array([])}
    fields, context, support = ranking
    x = fields.transform(richer_features(batch))
    return {
        "context": candidate_scores(context, batch, x),
        "v2": final_scores(batch, rank_scores(batch, support)[1]),
    }


def infer(rows, directory):
    base, ranking, checks = joblib.load(directory / "pipeline.joblib")
    batch = ranking_data(rows, base, directory / "tags.crfsuite")
    scores = rank_both(batch, ranking)
    leaders = examples(batch, scores)["context"]
    return batch, select_answers(leaders, check_scores(checks, leaders))


def predict_v4(rows, directory=V4_DIR):
    return infer(rows, directory)[1]


if __name__ == "__main__":
    from .v2_report import summarize

    batch, answers = infer(load("val"), V4_DIR)
    for key, value in summarize(batch, answers).items():
        print(key, f"{value:.6f}")
