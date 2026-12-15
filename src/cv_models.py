"""Модели наличия предложения, ранжирование по диалогам и совместный выбор с NONE."""

import re
from time import perf_counter

import joblib
import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker
from scipy.sparse import hstack
from scipy.special import logit
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .cv import CACHE, cached
from .cv_control import control, stages
from .expanded import extend, richer_features, signals
from .model import SEED
from .preprocessing import NONE
from .rerank import final_scores
from .train_v2 import combine


def text_data(rows):
    for row in rows:
        parts = [row.vertical]
        for m in row.messages:
            role = "продавец" if m["side"] else "покупатель"
            text = re.sub(
                r"\d+",
                lambda x: "0" * min(7, len(x[0])),
                m["text"].lower().replace("ё", "е"),
            )
            parts.append(role + " " + text)
        yield " | ".join(parts)


def document_matrix(train, val):
    out = [[], []]
    for kind, ngram in (("char", (3, 5)), ("word", (1, 2))):
        vec = TfidfVectorizer(
            analyzer=kind,
            ngram_range=ngram,
            min_df=4,
            max_features=60000,
            dtype=np.float32,
            sublinear_tf=True,
        )
        out[0].append(vec.fit_transform(text_data(train.chats)))
        out[1].append(vec.transform(text_data(val.chats)))
    return [hstack(m, format="csr") * 5 for m in out]


def dialogue_matrix(batch, matrix):
    output = []
    offset = 0
    for row, opts in zip(batch.chats, batch.choices, strict=True):
        end = offset + len(opts)
        fields = batch.flags[offset:end]
        if opts:
            best = max(range(len(opts)), key=lambda j: fields[j]["avg"])
            top = matrix[offset + best]
        else:
            top = np.zeros(matrix.shape[1])
        pools = [
            max((f[k] for f in fields), default=0) for k in ("lr", "cb", "crf", "avg")
        ]
        pools.extend(sum(f["avg"] >= t for f in fields) for t in (0.05, 0.2, 0.5))
        global_signals = signals(" ".join(row.texts()))
        output.append(
            np.r_[
                top, pools, list(global_signals.values()), len(opts), len(row.messages)
            ]
        )
        offset = end
    return np.array(output, dtype=float)


def rank_matrix(batch, x, include_none, training=True):
    """Метка означает победителя. Другие цены могут быть допустимыми ставками."""
    y = batch.labels()[0] if training else np.zeros(len(batch.flags))
    sizes = np.array([len(opts) for opts in batch.choices])
    group = np.repeat(np.arange(len(sizes)), sizes)
    if not include_none:
        return x, y, group, np.zeros(len(y), dtype=bool)
    # Отдельная строка без координат. Контекстные признаки фрагментов у неё нулевые.
    order = np.argsort(np.r_[group, np.arange(len(sizes))], kind="stable")
    is_none = np.r_[np.zeros(len(y), bool), np.ones(len(sizes), bool)][order]
    z = np.zeros((len(order), x.shape[1] + 1), dtype=np.float32)
    z[~is_none, :-1] = x
    z[is_none, -1] = 1
    dummy = (
        [r.target == NONE for r in batch.chats] if training else np.zeros(len(sizes))
    )
    labels = np.r_[y, dummy][order]
    return z, labels, np.repeat(np.arange(len(sizes)), sizes + 1), is_none


def rank(train, check, x, v, include_none):
    a, y, groups, _ = rank_matrix(train, x, include_none)
    # Без сравнимых пар диалог нельзя использовать в PairLogit.
    positives = np.bincount(groups, weights=y, minlength=len(train.chats))
    counts = np.bincount(groups, minlength=len(train.chats))
    use = ((positives > 0) & (positives < counts))[groups]
    model = CatBoostRanker(
        loss_function="PairLogit",
        iterations=220,
        depth=5,
        learning_rate=0.075,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=3,
    )
    model.fit(a[use], y[use], group_id=groups[use])
    b, _, g, mask = rank_matrix(check, v, include_none, training=False)
    raw = model.predict(b, thread_count=3)
    if include_none:
        return raw[~mask] - raw[mask][g[~mask]]
    return raw


def fit_candidates(train, x):
    y, w = train.labels()
    idx = w > 0
    model = CatBoostClassifier(
        iterations=230,
        depth=6,
        learning_rate=0.07,
        l2_leaf_reg=4,
        thread_count=3,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x[idx], y[idx], sample_weight=w[idx])
    return model


def candidate_scores(model, check, v):
    pred = model.predict_proba(v, thread_count=3)[:, 1]
    return final_scores(check, np.where([f["cost_v1"] for f in check.flags], 0, pred))


def candidates(train, check, x, v):
    return candidate_scores(fit_candidates(train, x), check, v)


def calibrated(train, check, q, s):
    """Калибруем вероятность точности победителя по внутренним OOF."""

    def design(batch, scores):
        winners, conf = batch.best(scores)
        x = logit(np.clip(conf, 0.0001, 0.9999))[:, None]
        return x, winners

    x, winners = design(train, q)
    y = np.array([r.target == pred != NONE for r, pred in zip(train.chats, winners)])
    model = LogisticRegression().fit(x, y)
    z, _ = design(check, s)
    return model.predict_proba(z)[:, 1]


def feature_pair(a, b):
    vec = DictVectorizer(sparse=False, dtype=np.float32)
    return vec.fit_transform(richer_features(a)), vec.transform(richer_features(b))


def experiment(fold):
    from lightgbm import LGBMClassifier

    dest = CACHE / f"fold{fold}" / "experiments.joblib"
    if dest.exists():
        return
    baseline = control(fold)
    train = combine([cached(fold, f"inner{i}") for i in range(4)])
    check = cached(fold, "outer")
    scores = {}
    elapsed = {}

    def timed(label, func, *args):
        started = perf_counter()
        result = func(*args)
        elapsed[label] = perf_counter() - started
        return result

    y = np.array([r.target != NONE for r in train.chats], int)
    a, b = timed("tfidf", document_matrix, train, check)
    lr = timed("lr", LogisticRegression(max_iter=300).fit, a, y)
    scores["lr"] = lr.predict_proba(b)[:, 1]
    svm = timed("svm", LinearSVC(random_state=SEED, max_iter=3000, dual=True).fit, a, y)
    scores["svm"] = svm.decision_function(b)
    del a, b, lr, svm
    x, v = timed("features", feature_pair, train, check)
    dx = dialogue_matrix(train, x)
    dv = dialogue_matrix(check, v)
    cat = CatBoostClassifier(
        iterations=180,
        depth=5,
        learning_rate=0.07,
        l2_leaf_reg=4,
        thread_count=3,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
    )
    timed("cat", cat.fit, dx, y)
    scores["cat"] = cat.predict_proba(dv, thread_count=3)[:, 1]
    lgb = LGBMClassifier(
        n_estimators=160,
        learning_rate=0.05,
        num_leaves=15,
        verbosity=-1,
        random_state=SEED,
        n_jobs=3,
    )
    timed("lgb", lgb.fit, dx, y)
    scores["lgb"] = lgb.booster_.predict(dv, num_threads=3)
    scores["candidate"] = timed("candidate", candidates, train, check, x, v)
    scores["rank"] = timed("rank", rank, train, check, x, v, False)
    scores["joint"] = timed("joint", rank, train, check, x, v, True)
    scores["calibration"] = timed(
        "calibration", calibrated, train, check, baseline["inner_oof"], baseline["v2"]
    )
    del x, v, dx, dv
    started = perf_counter()
    extra_train, extra_check = extend(train), extend(check)
    x, v = feature_pair(extra_train, extra_check)
    elapsed["extra_features"] = perf_counter() - started
    scores["expanded"] = timed("expanded", candidates, extra_train, extra_check, x, v)
    joblib.dump((scores, elapsed), dest)
    print("Готовы модели", fold, round(sum(elapsed.values()), 1), flush=True)


if __name__ == "__main__":
    for index in stages():
        experiment(index)
