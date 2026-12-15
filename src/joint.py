"""Совместный выбор точной строки и NONE с нормировкой внутри диалога."""

import math

import numpy as np
from catboost import CatBoostRanker
from scipy.optimize import minimize
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from .model import SEED
from .preprocessing import NONE
from .verify_train import LIMIT


def training_set(rows, groups):
    kept, labels = [], []
    for row, group in zip(rows, groups, strict=True):
        if row.target is None:
            raise ValueError("Нужен эталон для обучения")
        # Нельзя считать NONE верным ответом, если генератор потерял эталон.
        answers = [c.text for c in group] + [NONE]
        if not group or row.target not in answers:
            continue
        kept.append(group)
        labels.extend(int(t == row.target) for t in answers)
    return kept, np.array(labels, dtype=float)


def fields(groups):
    for group in groups:
        for c in group:
            yield c.fields
        # У отказа есть свой контекст. Даже если две цены равновероятны,
        # модель может отличить их от группы совершенно неподходящих чисел.
        yield {
            "none": 1,
            "pool_size": len(group),
            "pool_top": max((c.fields["leader"] for c in group), default=0),
            "pool_support": max((c.fields["other_support"] for c in group), default=0),
            "pool_bids": sum(c.fields["own_bid"] for c in group),
            "pool_echo": sum(c.fields["seller_echo"] for c in group),
        }


def linear_fields(options):
    for c in options:
        if c is None:
            yield {}
            continue
        row = {k: 1 + math.log(x) if x > 1 else x for k, x in c.fields.items()}
        row["bias"] = 1
        for key in ("leader", "other_support", "lr", "cb", "crf"):
            p = min(0.999, max(0.001, c.fields[key]))
            row[key + "_odds"] = math.log(p / (1 - p))
        yield row


def text_matrix(groups, vectorizers=None):
    train = vectorizers is None
    if train:
        vectorizers = (
            DictVectorizer(),
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=4,
                max_features=50000,
                sublinear_tf=True,
            ),
            TfidfVectorizer(
                tokenizer=str.split,
                token_pattern=None,
                min_df=3,
                max_features=30000,
                sublinear_tf=True,
            ),
        )
    opts = [c for group in groups for c in (*group, None)]
    inputs = (
        linear_fields(opts),
        (c.local if c else "" for c in opts),
        (c.words if c else "" for c in opts),
    )
    blocks = []
    for vec, docs, scale in zip(vectorizers, inputs, (0.5, 3, 4), strict=True):
        part = vec.fit_transform(docs) if train else vec.transform(docs)
        blocks.append(part * scale)
    return vectorizers, hstack(blocks, format="csr")


def loss_gradient(weights, x, target, starts, ids):
    """Сумма отрицательных логарифмов вероятностей ответов и L2-штраф."""
    logits = x @ weights
    logits -= np.maximum.reduceat(logits, starts)[ids]
    exp = np.exp(logits)
    denominators = np.add.reduceat(exp, starts)
    loss = np.log(denominators).sum() - target @ logits + 0.5 * (weights @ weights)
    gradient = x.T @ (exp / denominators[ids] - target) + weights
    return loss, gradient


def fit_joint(rows, groups):
    groups, y = training_set(rows, groups)
    sizes = np.array([len(g) + 1 for g in groups])
    ids = np.repeat(np.arange(len(groups)), sizes)
    starts = np.cumsum(sizes) - sizes
    dense = DictVectorizer(sparse=False, dtype=np.float32)
    tree = CatBoostRanker(
        loss_function="QuerySoftMax",
        depth=5,
        iterations=300,
        learning_rate=0.08,
        l2_leaf_reg=3,
        random_seed=SEED,
        thread_count=3,
        allow_writing_files=False,
        verbose=False,
    )
    tree.fit(dense.fit_transform(fields(groups)), y, group_id=ids)
    vec, x = text_matrix(groups)
    fitted = minimize(
        loss_gradient,
        np.zeros(x.shape[1]),
        args=(x, y, starts, ids),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 450, "ftol": 1e-7},
    )
    if not fitted.success:
        raise RuntimeError(f"Не удалось обучить линейную модель: {fitted.message}")
    return dense, tree, vec, fitted.x


def joint_scores(models, groups):
    dense, tree, vec, weights = models
    logits = tree.predict(dense.transform(fields(groups)), thread_count=3)
    _, x = text_matrix(groups, vec)
    linear = x @ weights
    result = []
    start = 0
    for g in groups:
        end = start + len(g) + 1
        result.append((softmax(logits[start:end]), softmax(linear[start:end])))
        start = end
    return result


def blend_leader(joint, confidence):
    """Уточняем вероятность лидера. У альтернатив и NONE сохраняем отношение шансов."""
    blend = joint.copy()
    blend[0] = (confidence + joint[0]) / 2
    rest = joint[1:].sum()
    if rest > 0:
        blend[1:] *= (1 - blend[0]) / rest
    else:
        blend[-1] = 1 - blend[0]
    return blend


def decide_group(group, probs):
    if not group:
        return NONE
    best = int(np.argmax(probs[:-1]))
    return group[best].text if probs[best] >= LIMIT else NONE


def variants(group, confidence, tree, linear):
    joint = (tree + linear) / 2
    v4 = group[0].text if group and confidence >= LIMIT else NONE
    recover = v4
    if (
        group
        and v4 == NONE
        and min(tree[0], linear[0]) >= LIMIT
        and all(np.argmax(p[:-1]) == 0 for p in (tree, linear))
    ):
        recover = group[0].text
    return {
        "v4": v4,
        "tree": decide_group(group, tree),
        "linear": decide_group(group, linear),
        "joint": decide_group(group, joint),
        "recover": recover,
        "blend": decide_group(group, blend_leader(joint, confidence))
        if group
        else NONE,
    }
