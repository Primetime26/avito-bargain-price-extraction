"""Сравнение моделей Services на train и val. Не изменяет сохранённые модели."""

import joblib
import numpy as np
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .ensemble import CRF_PATH, MODEL_PATH
from .model import SEED
from .preprocessing import NONE, load, save_report
from .rerank import V2_PATH, feature_rows, ranking_data
from .services import service_features
from .services_report import build_report
from .train_v2 import combine, out_of_fold, split


def services(rows):
    return [r for r in rows if r.vertical == "Services"]


def prepare():
    """Воспроизводим разбиения V2. Базовые модели видят все вертикали."""
    train = load("train")
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED + 1)
    part, control = next(split(train, outer))
    folds = []
    inner = GroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    for i, (learn, check) in enumerate(split(part, inner), 1):
        print(f"Базовые модели, разбиение {i}/4", flush=True)
        folds.append(out_of_fold(learn, services(check)))
    print("Контрольное разбиение", flush=True)
    hold = out_of_fold(part, services(control))
    base, _ = joblib.load(MODEL_PATH)
    val = ranking_data(services(load("val")), base, CRF_PATH)
    return folds, val, hold


def estimator(kind, seed=SEED, depth=5, iterations=180):
    if kind == "extra":
        return ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.4,
            random_state=seed,
            n_jobs=4,
        )
    if kind == "forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.3,
            random_state=seed,
            n_jobs=4,
        )
    if kind == "linear":
        return make_pipeline(
            StandardScaler(), LogisticRegression(alpha=40, max_iter=500)
        )
    return CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=0.07,
        random_seed=seed,
        l2_leaf_reg=4,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    )


def matrices(train, val, extended):
    def features(batch):
        base = feature_rows(batch, True)
        if not extended:
            return base
        return [
            {**f, **extra}
            for f, extra in zip(base, service_features(batch), strict=True)
        ]

    vectorizer = DictVectorizer(sparse=False)
    return vectorizer.fit_transform(features(train)), vectorizer.transform(
        features(val)
    )


def dialogue_rows(batch, matrix):
    """Для бинарного решения берём признаки лидера первого уровня по средней оценке."""
    indices = []
    offset = 0
    for opts in batch.choices:
        group = batch.flags[offset : offset + len(opts)]
        indices.append(
            offset + int(np.argmax([f["avg"] for f in group])) if group else 0
        )
        offset += len(opts)
    return matrix[indices]


def cross_fit(
    folds, train, val, matrices, kind="boost", weight=1.0, gate=False, **settings
):
    """Каждый прогноз для подбора порога получен на чужой группе диалогов."""
    x, x_val = matrices
    if gate:
        x, x_val = dialogue_rows(train, x), dialogue_rows(val, x_val)
        y = np.array([r.target != NONE for r in train.chats], dtype=int)
        weights = np.array([float(bool(opts)) for opts in train.choices])
    else:
        y, weights = train.labels()
    weights *= np.where(y, weight, 1.0)
    indices = np.arange(len(y))

    def predict(idx, data):
        keep = idx[weights[idx] > 0]
        model = estimator(kind, **settings)
        key = (
            "logisticregression__sample_weight" if kind == "linear" else "sample_weight"
        )
        model.fit(x[keep], y[keep], **{key: weights[keep]})
        return model.predict_proba(data)[:, 1]

    start = 0
    oof = np.zeros(len(y))
    for fold in folds:
        end = start + (len(fold.chats) if gate else len(fold.flags))
        oof[start:end] = predict(np.r_[indices[:start], indices[end:]], x[start:end])
        start = end
    external = predict(indices, x_val)
    if not gate:
        for b, q in ((train, oof), (val, external)):
            q[[f["cost_v1"] for f in b.flags]] = 0
    return oof, external


def experiments(folds, val, hold):
    train = combine(folds)
    original = matrices(train, val, False)
    richer = matrices(train, val, True)
    variants = {}
    seeds = {}
    for seed in range(SEED, SEED + 5):
        print("Проверка устойчивости", seed, flush=True)
        seeds[seed] = cross_fit(folds, train, val, original, seed=seed)
    variants["v2"] = seeds[SEED]
    configs = {
        "context": {},
        "positive_half": {"weight": 0.5},
        "positive_double": {"weight": 2},
        "depth4": {"depth": 4, "iterations": 140},
        "depth6": {"depth": 6, "iterations": 240},
        "extra_trees": {"kind": "extra"},
        "random_forest": {"kind": "forest"},
        "logistic": {"kind": "linear"},
    }
    for name, cfg in configs.items():
        print("Вариант", name, flush=True)
        variants[name] = cross_fit(folds, train, val, richer, **cfg)
    gate = cross_fit(folds, train, val, original, gate=True)
    models, thresholds = joblib.load(V2_PATH)
    return build_report(
        folds, train, val, hold, models, thresholds["Services"], variants, seeds, gate
    )


def main():
    report = experiments(*prepare())
    save_report("services.json", report)
    for name, result in report["comparison"].items():
        print(name, round(result["val"]["f1"], 6), round(result["macro_val"], 6))


if __name__ == "__main__":
    main()
