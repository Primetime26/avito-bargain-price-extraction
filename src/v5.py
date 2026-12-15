"""V5 оставляет все принятые V4 цены и перепроверяет её отказы."""

import joblib

from .joint import joint_scores, variants
from .joint_features import feature_groups
from .preprocessing import ROOT, load
from .rerank import ranking_data
from .v4 import V4_DIR, rank_both
from .verify_features import examples
from .verify_train import check_scores

V5_PATH = ROOT / "models" / "v5" / "joint.joblib"


def infer(rows):
    base, ranking, checks = joblib.load(V4_DIR / "pipeline.joblib")
    batch = ranking_data(rows, base, V4_DIR / "tags.crfsuite")
    scores = rank_both(batch, ranking)
    leaders = examples(batch, scores)["context"]
    confidence = check_scores(checks, leaders)
    options = feature_groups(batch, scores)
    probabilities = joint_scores(joblib.load(V5_PATH), options)
    answers = [
        variants(group, p, tree, linear)["recover"]
        for group, p, (tree, linear) in zip(
            options, confidence, probabilities, strict=True
        )
    ]
    return batch, answers


def predict_v5(rows):
    return infer(rows)[1]


if __name__ == "__main__":
    from .v2_report import summarize

    batch, answers = infer(load("val"))
    for key, value in summarize(batch, answers).items():
        print(key, f"{value:.6f}")
