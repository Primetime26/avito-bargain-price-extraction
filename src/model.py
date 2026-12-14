"""Обучение на событии «эта строка является итоговым ответом»."""

from dataclasses import dataclass

import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .candidates import extract
from .features import features
from .preprocessing import NONE

SEED = 2027


@dataclass
class Batch:
    chats: list
    choices: list
    snippets: list
    flags: list

    @classmethod
    def build(cls, chats):
        choices = [extract(chat) for chat in chats]
        snippets, flags = [], []
        for chat, opts in zip(chats, choices):
            for snippet, fields in features(chat, opts):
                snippets.append(snippet)
                flags.append(fields)
        return cls(chats, choices, snippets, flags)

    def labels(self):
        labels, weights = [], []
        for row, opts in zip(self.chats, self.choices):
            hits = sum(c.text == row.target for c in opts)
            for c in opts:
                hit = c.text == row.target
                labels.append(int(hit))
                # Без доступного ответа нельзя разметить победителя. Повторы
                # одного ответа делят между собой вес одной положительной метки.
                if row.target != NONE and not hits:
                    weights.append(0)
                else:
                    weights.append(1 / hits if hit else 1)
        return np.array(labels), np.array(weights)

    def best(self, scores):
        winners, maxima = [], []
        offset = 0
        for opts in self.choices:
            if opts:
                j = np.argmax(scores[offset : offset + len(opts)])
                winners.append(opts[j].text)
                maxima.append(scores[offset + j])
            else:
                winners.append(NONE)
                maxima.append(0)
            offset += len(opts)
        return np.array(winners, dtype=object), np.array(maxima)


def fit(batch):
    y, weights = batch.labels()
    keep = weights > 0
    fields = DictVectorizer()
    structured = fields.fit_transform(batch.flags)
    tfidf = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=4,
        sublinear_tf=True,
        max_features=100000,
    )
    text = tfidf.fit_transform(batch.snippets)
    x = hstack([structured, text * 5], format="csr")
    lr = LogisticRegression(solver="lbfgs", max_iter=500, random_state=SEED)
    lr.fit(x[keep], y[keep], sample_weight=weights[keep])
    boost = CatBoostClassifier(
        iterations=400,
        learning_rate=0.07,
        depth=6,
        l2_leaf_reg=4,
        random_seed=SEED,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    boost.fit(structured.toarray()[keep], y[keep], sample_weight=weights[keep])
    return {"fields": fields, "tfidf": tfidf, "lr": lr, "boost": boost}


def probabilities(model, batch):
    if not batch.flags:
        return {key: np.array([]) for key in ("lr", "boost", "blend")}
    structured = model["fields"].transform(batch.flags)
    text = model["tfidf"].transform(batch.snippets)
    x = hstack([structured, text * 5], format="csr")
    lr = model["lr"].predict_proba(x)[:, 1]
    boost = model["boost"].predict_proba(structured.toarray(), thread_count=4)[:, 1]
    return {"lr": lr, "boost": boost, "blend": (lr + boost) / 2}


def decide(batch, probabilities, thresholds):
    winners, scores = batch.best(probabilities)
    return [
        text if score >= thresholds[row.vertical] else NONE
        for row, text, score in zip(batch.chats, winners, scores, strict=True)
    ]
