"""Поправка только для Services поверх готовых моделей V2."""

import joblib
import numpy as np

from .ensemble import CRF_PATH, MODEL_PATH
from .model import decide
from .rerank import V2_PATH, final_scores, rank_scores, ranking_data
from .services import features_for_chat


def signals(context, extra):
    """Положительные и отрицательные признаки могут сработать одновременно."""
    offer = (
        extra["bid"]
        or extra["offer_suggestion"]
        or extra["budget_pre"]
        or context["direct_offer"]
    )
    boost = (
        extra["mentions_reduction"]
        or extra["reply_start_no"]
        or extra["topic_final"]
        or extra["budget_pre"]
    )
    echo = context["seller_before_match"] and not offer
    quote = extra["response_price"] and not extra["explicit_refusal"] and not offer
    reference = context["announced"] and not extra["bid"]
    return boost, echo or quote or reference


def adjust(scores, promote, demote):
    """Удваиваем или делим пополам шансы p/(1-p). При конфликте сохраняем p."""
    direction = np.asarray(promote, dtype=int) - np.asarray(demote, dtype=int)
    return np.where(
        direction > 0,
        2 * scores / (1 + scores),
        np.where(direction < 0, scores / (2 - scores), scores),
    )


def service_scores(batch, scores):
    up = np.zeros(len(scores), dtype=bool)
    down = np.zeros(len(scores), dtype=bool)
    offset = 0
    for row, opts in zip(batch.chats, batch.choices, strict=True):
        if row.vertical == "Services":
            for j, extra in enumerate(features_for_chat(row, opts), offset):
                up[j], down[j] = signals(batch.snippets[j], extra)
        offset += len(opts)
    return adjust(scores, up, down)


def predict_v3(rows):
    base, _ = joblib.load(MODEL_PATH)
    models, thresholds = joblib.load(V2_PATH)
    batch = ranking_data(rows, base, CRF_PATH)
    _, scores = rank_scores(batch, models)
    return decide(batch, final_scores(batch, service_scores(batch, scores)), thresholds)
