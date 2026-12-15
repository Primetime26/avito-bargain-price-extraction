"""Бинарная проверка точности строки, выбранной V2 или контекстным CatBoost."""

import argparse
from collections import Counter
from time import perf_counter

import joblib
import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .cv import FOLDS, groups
from .metrics import exact_match
from .model import SEED
from .preprocessing import NONE, VERTICALS, load
from .verify_features import build_features
from .verify_oof import PARTS, STORE, design

BASES = ("v2", "context")
BASE_LIMIT = 0.32
LIMIT = 0.40
ROLES = (
    "seller_echo",
    "foreign_quote",
    "quote_query",
    "discount",
    "materials",
    "exchange",
    "delivery",
    "non_price",
    "multiple",
    "own_bid",
    "own_budget",
)


def correct(row, leader):
    return row.target == leader.answer != NONE


def hard_negative(row, leader):
    """Сложный отрицательный пример — неверная строка, выданная базовой моделью."""
    return leader.score >= BASE_LIMIT and not correct(row, leader)


def roles(leader):
    if not leader.span:
        return []
    matched = [k for k in ROLES if leader.context.get(k, False)]
    if leader.confidence["rivals"]:
        matched.append("multiple")
    return matched


def describe(rows, leaders):
    counts = Counter()
    for r, c in zip(rows, leaders, strict=True):
        counts["eligible"] += int(c.score > 0)
        counts["positive"] += int(c.score > 0 and correct(r, c))
        if hard_negative(r, c):
            counts["hard"] += 1
            counts["none" if r.target == NONE else "wrong"] += 1
            counts.update(roles(c))
    return dict(counts)


def inputs(leaders, semantic):
    return [c.confidence | c.context if semantic else c.confidence for c in leaders]


def fit_classifier(train, y, semantic, weight=None):
    vec = DictVectorizer(sparse=False, dtype=np.float32)
    x = vec.fit_transform(inputs(train, semantic))
    model = CatBoostClassifier(
        iterations=165,
        depth=4,
        learning_rate=0.065,
        l2_leaf_reg=5,
        random_seed=SEED,
        verbose=False,
        thread_count=3,
        allow_writing_files=False,
    )
    model.fit(x, y, sample_weight=weight)
    return vec, model


def classify(train, check, y, semantic, weight=None):
    vec, model = fit_classifier(train, y, semantic, weight)
    return model.predict_proba(vec.transform(inputs(check, semantic)), thread_count=3)[
        :, 1
    ]


def lexical_features(c):
    # Логарифм ограничивает вклад длинных сообщений и больших счётчиков.
    values = {
        k: np.log1p(v) if v > 1 else v for k, v in (c.confidence | c.context).items()
    }
    p = np.clip(c.score, 1e-5, 1 - 1e-5)
    values["odds"] = np.log(p / (1 - p))
    return values


def fit_lexical(train, y):
    """Модель с отмеченным лидером, ролями и словами из всего диалога."""
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
        max_features=45000,
        dtype=np.float64,
    )
    fields = DictVectorizer()

    x = hstack(
        [
            fields.fit_transform(map(lexical_features, train)),
            5 * vec.fit_transform(c.text for c in train),
        ],
        format="csr",
    )
    model = LogisticRegression(
        C=0.45, solver="liblinear", max_iter=400, random_state=SEED
    )
    model.fit(x, y)
    return fields, vec, model


def predict_lexical(fitted, check):
    fields, vec, model = fitted
    z = hstack(
        [
            fields.transform(map(lexical_features, check)),
            5 * vec.transform(c.text for c in check),
        ],
        format="csr",
    )
    return model.predict_proba(z)[:, 1]


def lexical(train, check, y):
    return predict_lexical(fit_lexical(train, y), check)


def fit_checks(rows, leaders):
    """Метка равна единице только для точного совпадения выбранной строки."""
    keep = [(r, c) for r, c in zip(rows, leaders, strict=True) if c.score > 0]
    if any(r.target is None for r, _ in keep):
        raise ValueError("Для обучения проверки нужны размеченные диалоги")
    train = [c for _, c in keep]
    y = np.array([correct(r, c) for r, c in keep], int)
    return fit_classifier(train, y, True), fit_lexical(train, y)


def check_scores(models, leaders):
    """Пропускаем пустые и запрещённые фрагменты, сохраняя порядок диалогов."""
    result = np.zeros(len(leaders))
    use = [i for i, c in enumerate(leaders) if c.score > 0]
    if use:
        check = [leaders[i] for i in use]
        (vec, model), lexical_model = models
        features = vec.transform(inputs(check, True))
        semantic = model.predict_proba(features, thread_count=3)[:, 1]
        result[use] = (semantic + predict_lexical(lexical_model, check)) / 2
    return result


def select_answers(leaders, scores, limit=LIMIT):
    return [
        c.answer if c.score > 0 and p >= limit else NONE
        for c, p in zip(leaders, scores, strict=True)
    ]


def undo_weight(p, weights):
    """Обратный сдвиг шансов для взвешенной логистической потери."""
    return weights * p / (1 - p + weights * p)


def verify(rows, leaders, held):
    # Нулевые оценки обозначают отсутствие кандидата или запрет расхода.
    keep = [(r, c) for r, c in zip(rows, leaders, strict=True) if c.score > 0]
    train = [c for r, c in keep]
    y = np.array([correct(r, c) for r, c in keep], int)
    hard = np.array([hard_negative(r, c) for r, c in keep])
    use = np.array([c.score > 0 for c in held])
    check = [c for c in held if c.score > 0]
    start = perf_counter()
    confidence = classify(train, check, y, False)
    semantic = classify(train, check, y, True)
    mined = classify(train, check, y, True, np.where(hard, 2.0, 1.0))
    active = np.array([c.score >= BASE_LIMIT for c in check])
    corrected = undo_weight(mined, np.where(active, 2.0, 1.0))
    text = lexical(train, check, y)
    result = {"base": np.array([c.score for c in held])}
    variants = {
        "confidence": confidence,
        "semantic": semantic,
        "hard": mined,
        "corrected": corrected,
        "text": text,
        "blend": (text + semantic) / 2,
    }
    for name, values in variants.items():
        result[name] = np.zeros(len(held))
        result[name][use] = values
    return result, {"train": describe(rows, leaders), "seconds": perf_counter() - start}


def threshold(method):
    return BASE_LIMIT if method == "base" else LIMIT


def choose_bases(parts):
    """Назначаем базовую модель вертикали только по внутренним прогнозам."""
    route = {}
    differences = {}
    for v in VERTICALS:
        margins = []
        for rows, items in parts:
            ids = [i for i, r in enumerate(rows) if r.vertical == v]
            target = [rows[i].target for i in ids]
            quality = {}
            for name, leaders in items.items():
                pred = [
                    leaders[i].answer if leaders[i].score >= BASE_LIMIT else NONE
                    for i in ids
                ]
                quality[name] = exact_match(target, pred)["f1"]
            margins.append(quality["context"] - quality["v2"])
        differences[v] = margins
        # Устойчивая победа на большинстве внутренних частей, при равенстве остаётся V2.
        pick = sum(d > 0 for d in margins) > len(margins) / 2 and sum(margins) > 0
        route[v] = "context" if pick else "v2"
    return route, differences


def train_fold(i, train, index):
    parts = []
    for j in PARTS:
        if j == i:
            continue
        rows, items = build_features(j) if i == FOLDS else build_features(i, j)
        if rows != [train[k] for k in index[j]]:
            raise ValueError("Нарушен порядок внутренней части")
        parts.append((rows, items))
    rows = [r for part, _ in parts for r in part]
    check, test_items = build_features(i)
    expected = load("val") if i == FOLDS else [train[k] for k in index[i]]
    if check != expected:
        raise ValueError("Нарушен порядок контрольной части")
    if i != FOLDS:
        g = groups(rows + check)
        if set(g[: len(rows)]) & set(g[len(rows) :]):
            raise ValueError("Общая группа между обучением и проверкой")
    route, margins = choose_bases(parts)
    stats = {"route": route, "inner_delta": margins}
    scores = {}
    for b in BASES:
        leaders = [c for _, items in parts for c in items[b]]
        scores[b], stats[b] = verify(rows, leaders, test_items[b])
        print(
            "Проверка",
            i,
            b,
            stats[b]["train"]["hard"],
            round(stats[b]["seconds"], 1),
            flush=True,
        )
    joblib.dump((scores, stats), STORE / f"verified_{i}.joblib", compress=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--val",
        action="store_true",
        help="Контроль на val после фиксации выбора на train",
    )
    args = parser.parse_args()
    rows = load("train")
    index = design(rows)
    if args.val and not (STORE / "selection.json").exists():
        parser.error("Сначала зафиксируйте решение по OOF в src.verify_report")
    for i in [FOLDS] if args.val else PARTS:
        train_fold(i, rows, index)


if __name__ == "__main__":
    main()
