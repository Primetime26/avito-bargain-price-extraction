"""Повторная оценка кандидатов по контексту и конкурирующим предложениям."""

import itertools
import math
import re
from collections import defaultdict

import joblib
import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction import DictVectorizer

from .baseline import context
from .candidates import Candidate
from .dialogue import negotiation, seller_context
from .ensemble import CRF_PATH, MODEL_PATH, extra_cost
from .model import SEED, Batch, decide, probabilities
from .normalization import MILLION, PRICE, normalize
from .preprocessing import VERTICALS
from .sequence import crf_scores

V2_PATH = MODEL_PATH.with_name("reranker.joblib")
BIG_UNIT = re.compile(rf"(?:{MILLION})$", re.IGNORECASE)
SMALL_UNIT = re.compile(r"тыс|тыщ|[ткk]$|тр$", re.IGNORECASE)


def compound_candidates(chat, options):
    """Добавляем целиком суммы вида «2 млн 300 тысяч» и «миллион двести»."""
    for first, last in itertools.pairwise(options):
        if first.message != last.message or not BIG_UNIT.search(first.text):
            continue
        text = chat.messages[first.message]["text"]
        if not re.fullmatch(r"[^\S\r\n]+", text[first.end : last.start]):
            continue
        value = last.value or 0
        if not SMALL_UNIT.search(last.text):
            value *= 1000
        if 0 < value < 1_000_000 and (first.value or 0) >= 1_000_000:
            yield Candidate(
                text[first.start : last.end],
                first.message,
                first.start,
                last.end,
                first.value + value,
            )


def key(c):
    return c.message, c.start, c.end


def candidate_features(chat, opts, lr, cb, crf):
    """Сводим оценки по координатам, сохраняя исходные варианты границ."""
    primary = [c for c in opts if not c.alternative]
    extra = list(compound_candidates(chat, primary))
    pool = {(c.message, c.start, c.end): c for c in opts}
    for c in extra + list(crf):
        if "\n" not in c.text and "\r" not in c.text and not c.text.endswith("?"):
            pool.setdefault((c.message, c.start, c.end), c)
    candidates = list(pool.values())
    seq = {key(c): s for c, s in crf.items()}
    compound = {key(c) for c in extra}
    scores = []
    for j, c in enumerate(candidates):
        a, b = (lr[j], cb[j]) if j < len(opts) else (0.0, 0.0)
        scores.append((a, b, seq.get(key(c), 0.0)))
    mean = [sum(t) / 3 for t in scores]
    values = defaultdict(list)
    all_values = defaultdict(list)
    for i, m in enumerate(chat.messages):
        if m["side"]:
            for match in PRICE.finditer(m["text"]):
                amount = normalize(match[0])
                if match[0][0].isdigit():
                    values[i].append(amount)
                if amount and amount > 0:
                    all_values[i].append(amount)
    for j, c in enumerate(candidates):
        f = context(chat, c)
        a, b, d = scores[j]
        x = c.value or 0
        rivals = [
            k
            for k, o in enumerate(candidates)
            if o.text != c.text
            and (o.message != c.message or o.end <= c.start or o.start >= c.end)
        ]
        same = [
            k
            for k, o in enumerate(candidates)
            if o != c and o.message == c.message and o.start == c.start
        ]
        higher = [k for k in rivals if x < (candidates[k].value or 0) <= x * 2]
        lower = [k for k in rivals if x / 2 <= (candidates[k].value or 0) < x]

        def peak(indices):
            return max((mean[k] for k in indices), default=0.0)

        fields = {
            **{v: chat.vertical == v for v in VERTICALS},
            "lr": a,
            "cb": b,
            "crf": d,
            "avg": mean[j],
            "pair": (a + b) / 2,
            "outside_regex": j >= len(opts),
            "compound": key(c) in compound,
            "cost_v1": extra_cost(chat, c),
            "alternative": c.alternative,
            "log_value": math.log10(1 + min(x, 1e12)),
            "is_word": not any(t.isdigit() for t in c.text),
            "currency": bool(re.search("₽|руб|р\\.?$", c.text, re.IGNORECASE)),
            "millions": bool(BIG_UNIT.search(c.text)),
            "thousands": bool(SMALL_UNIT.search(c.text)),
            "ends_dot": c.text.endswith("."),
            "digits": c.text.isdigit(),
            "question": f["question"],
            "unit": f["unit"],
            "offer": f["offer"],
            "prefix": f["prefix"],
            "money": f["money"],
            "contact": f["contact"],
            "standalone": f["standalone"],
            "discount": f["discount"],
            "shipping": f["shipping"],
            "exchange": f["exchange"],
            "position": c.message / len(chat.messages),
            "len_chat": len(chat.messages),
            "len_msg": len(chat.messages[c.message]["text"]),
            "more": peak(higher),
            "less": peak(lower),
            "rival": peak(rivals),
            "margin": mean[j] - peak(rivals),
            "same_start": peak(same),
            "later": peak(k for k in rivals if key(candidates[k]) > key(c)),
            "earlier": peak(k for k in rivals if key(candidates[k]) < key(c)),
            "count": len(primary),
        }
        yield (
            c,
            fields,
            {
                **seller_context(chat, c, values),
                **negotiation(chat, c, candidates, all_values),
            },
        )


def build_ranking(batch, p, seq):
    """Храним признаки сравнения и контекста отдельно для эксперимента без контекста."""
    choices = []
    flags = []
    dialog = []
    offset = 0
    for chat, opts, spans in zip(batch.chats, batch.choices, seq, strict=True):
        group = []
        for c, fields, ctx in candidate_features(
            chat, opts, p["lr"][offset:], p["boost"][offset:], spans
        ):
            group.append(c)
            flags.append(fields)
            dialog.append(ctx)
        choices.append(group)
        offset += len(opts)
    return Batch(batch.chats, choices, dialog, flags)


def ranking_data(rows, model, path):
    regex = Batch.build(rows)
    return build_ranking(regex, probabilities(model, regex), crf_scores(path, rows))


def feature_rows(batch, with_context):
    if not with_context:
        return batch.flags
    return [
        {**base, **dialogue}
        for base, dialogue in zip(batch.flags, batch.snippets, strict=True)
    ]


def fit_rankers(batch, with_context=True):
    """Учимся предсказывать точную строку победителя по чужим прогнозам."""
    vectorizer = DictVectorizer(sparse=False)
    features = vectorizer.fit_transform(feature_rows(batch, with_context))
    labels, weights = batch.labels()
    services = np.array([f["Services"] for f in batch.flags])

    def train(mask, depth, iterations):
        model = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=0.07,
            random_seed=SEED,
            l2_leaf_reg=4,
            verbose=False,
            allow_writing_files=False,
            thread_count=4,
        )
        model.fit(features[mask], labels[mask], sample_weight=weights[mask])
        return model

    use = weights > 0
    return {
        "vectorizer": vectorizer,
        "context": with_context,
        "general": train(use, 6, 240) if with_context else train(use, 5, 180),
        "services": train(use & services, 5, 180) if with_context else None,
    }


def rank_scores(batch, models):
    """Общая оценка и вариант с отдельной моделью для услуг."""
    if not batch.flags:
        return np.array([]), np.array([])
    matrix = models["vectorizer"].transform(feature_rows(batch, models["context"]))
    general = models["general"].predict_proba(matrix, thread_count=4)[:, 1]
    result = general.copy()
    services = np.array([f["Services"] for f in batch.flags])
    if models["services"] is not None and services.any():
        result[services] = models["services"].predict_proba(
            matrix[services], thread_count=4
        )[:, 1]
    reject = [f["cost_v1"] for f in batch.flags]
    general[reject] = 0
    result[reject] = 0
    return general, result


def predict_v2(rows):
    base, _ = joblib.load(MODEL_PATH)
    models, thresholds = joblib.load(V2_PATH)
    batch = ranking_data(rows, base, CRF_PATH)
    _, scores = rank_scores(batch, models)
    return decide(batch, final_scores(batch, scores), thresholds)


EXPENSE = re.compile(
    r"\b(?:скидк\w*\s+в|доплачу|доплатить|"
    r"(?:за\s+)?(?:доставк[ауи]|отправку|пересылку)\s+"
    r"(?:стоит|заплачу|отдам|готов отдать|отдельно|будет))\s*$",
    re.IGNORECASE,
)
WORD_OFFER = re.compile(
    r"\b(?:дам|даю|заберу за|куплю за|готов заплатить|предлагаю|бюджет до)\s*$",
    re.IGNORECASE,
)
WORD_MONEY = re.compile(
    r"сотен|тысяч[иу]?|тыщ[иу]?|миллион(?:а|ов)?|рублей|рубля|рубль", re.IGNORECASE
)


def apply_rules(batch, scores):
    """Точечные исключения для явных расходов и предложений сумм прописью."""
    adjusted = scores.copy()
    offset = 0
    for row, opts in zip(batch.chats, batch.choices, strict=True):
        for c in opts:
            text = row.messages[c.message]["text"]
            left, right = text[: c.start], text[c.end :]
            if EXPENSE.search(left) or (
                re.search(r"\bна\s*$", left, re.IGNORECASE)
                and re.match(r"^\s*дешевле\b", right, re.IGNORECASE)
            ):
                adjusted[offset] = 0
            elif (
                adjusted[offset] > 0
                and c.value
                and not any(s.isdigit() for s in c.text)
                and WORD_MONEY.search(c.text)
                and WORD_OFFER.search(left)
                and re.fullmatch(r"[\s.?!]*", right)
                and not c.alternative
            ):
                adjusted[offset] = max(adjusted[offset], 0.5)
            offset += 1
    return adjusted


def prefer_counteroffer(batch, scores):
    """Более поздняя ставка покупателя может уточнять предыдущую цену."""
    adjusted = scores.copy()
    offset = 0
    for opts in batch.choices:
        end = offset + len(opts)
        if opts:
            top = int(np.argmax(scores[offset:end]))
            first = opts[top]
            best = first.value or 0
            winner = top
            for j, candidate in enumerate(opts):
                f = batch.flags[offset + j]
                if (
                    candidate.message > first.message
                    and best < (candidate.value or 0) <= 2 * (first.value or 0)
                    and scores[offset + j] >= 0.10
                    and (f["standalone"] or f["offer"])
                    and not any(
                        f[k]
                        for k in ("contact", "discount", "unit", "shipping", "exchange")
                    )
                    and not batch.snippets[offset + j]["seller_repeat"]
                ):
                    winner, best = j, candidate.value
            if winner != top:
                adjusted[offset + winner] = scores[offset + top]
                adjusted[offset + top] = 0
        offset = end
    return adjusted


def final_scores(batch, scores):
    return prefer_counteroffer(batch, apply_rules(batch, scores))
