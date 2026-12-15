"""Обучение второго уровня только на train. Нужны сохранённые модели первой версии."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .ensemble import CRF_PATH, MODEL_PATH
from .model import SEED, Batch, decide, fit
from .preprocessing import load, save_report
from .rerank import (
    V2_PATH,
    feature_rows,
    final_scores,
    fit_rankers,
    rank_scores,
    ranking_data,
)
from .sequence import train_crf
from .train import tune
from .v2_report import build_report, summarize


def group_ids(rows):
    ids = {}
    return [ids.setdefault(row.group(), len(ids)) for row in rows]


def split(rows, splitter):
    for train_idx, check_idx in splitter.split(rows, groups=group_ids(rows)):
        train = [rows[i] for i in train_idx]
        check = [rows[i] for i in check_idx]
        if {r.chat_id for r in train} & {r.chat_id for r in check}:
            raise ValueError("Пересечение по chat_id")
        yield train, check


def out_of_fold(train, check):
    """Базовые модели видят только тренировочную часть текущего разбиения."""
    with TemporaryDirectory() as folder:
        crf = Path(folder) / "fold.crfsuite"
        model = fit(Batch.build(train))
        train_crf(train, crf)
        return ranking_data(check, model, crf)


def combine(folds):
    return Batch(
        [r for f in folds for r in f.chats],
        [opts for f in folds for opts in f.choices],
        [d for f in folds for d in f.snippets],
        [a for f in folds for a in f.flags],
    )


def compare_models(folds, development, val):
    """Для порогов повторно разбиваем оценки по тем же группам диалогов."""
    held_out = []
    for i, check in enumerate(folds):
        others = combine(folds[:i] + folds[i + 1 :])
        simple, _ = rank_scores(check, fit_rankers(others, with_context=False))
        general, specialized = rank_scores(check, fit_rankers(others))
        held_out.append((simple, general, specialized))
    train_scores = [np.concatenate(s) for s in zip(*held_out, strict=True)]
    simple, _ = rank_scores(val, fit_rankers(development, with_context=False))
    models = fit_rankers(development)
    val_scores = [simple, *rank_scores(val, models)]
    return models, train_scores, val_scores


def service_stability(train, val, models, thresholds):
    """Меняем только seed специализированной модели. Порог и выбор версии фиксированы."""
    features = models["vectorizer"].transform(feature_rows(train, True))
    y, weights = train.labels()
    keep = (weights > 0) & np.array([f["Services"] for f in train.flags])
    results = {}
    for seed in range(SEED, SEED + 5):
        params = models["services"].get_params()
        params["random_seed"] = seed
        model = CatBoostClassifier(**params)
        model.fit(features[keep], y[keep], sample_weight=weights[keep])
        _, scores = rank_scores(val, {**models, "services": model})
        predictions = decide(val, final_scores(val, scores), thresholds)
        results[str(seed)] = summarize(val, predictions)["Services"]
    return results


def main():
    train = load("train")
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED + 1)
    part, control = next(split(train, outer))
    inner = GroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    folds = []
    for i, (learn, check) in enumerate(split(part, inner), 1):
        print(
            f"Разбиение {i}/4. Обучение {len(learn)}, оценка {len(check)}", flush=True
        )
        folds.append(out_of_fold(learn, check))
    development = combine(folds)
    base, v1_thresholds = joblib.load(MODEL_PATH)
    val = ranking_data(load("val"), base, CRF_PATH)
    models, oof_scores, val_scores = compare_models(folds, development, val)
    variants = [tune(development, q) for q in oof_scores]
    variants.append(tune(development, final_scores(development, oof_scores[-1])))
    thresholds = variants[-1]["common"]
    print("Общие пороги v2", thresholds, flush=True)
    joblib.dump((models, thresholds), V2_PATH, compress=3)

    # Контроль вычисляется после фиксации модели и порогов.
    check = out_of_fold(part, control)
    general, control_scores = rank_scores(check, models)

    report = build_report(
        development,
        val,
        check,
        oof_scores,
        val_scores,
        control_scores,
        variants,
        v1_thresholds,
    )
    report["control_diagnostics"] = {
        "general_at_common": summarize(check, decide(check, general, thresholds)),
        "separate": summarize(
            check,
            decide(
                check, final_scores(check, control_scores), variants[-1]["separate"]
            ),
        ),
    }
    report["services_seeds_val"] = service_stability(
        development, val, models, thresholds
    )
    save_report("v2.json", report)
    for name, run in report["val"].items():
        print(name, round(run["macro"], 6))


if __name__ == "__main__":
    main()
