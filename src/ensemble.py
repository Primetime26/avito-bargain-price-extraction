"""Общий список фрагментов, объединение оценок и фильтр явных расходов."""

import re

import numpy as np

from .model import Batch, probabilities
from .preprocessing import NONE, ROOT
from .sequence import crf_scores

MODEL_PATH = ROOT / "models" / "price.joblib"
CRF_PATH = ROOT / "models" / "full.crfsuite"

EXTRA_BEFORE = re.compile(
    r"\b(?:скин(?:ете|ешь|уть|ьте|ь|у)|сброс(?:ите|ить|ишь|ьте)|"
    r"скидк[аиуеой]+|доплат\w*|доставк[ауи]|доставить|пересылк[ауи]|"
    r"за\s+доставку|стоимость\s+доставки|на\s+доставку)"
    r"\s*(?:на|ещ[её]|хотя бы|в размере|за)?[\s:–—-]*$",
    re.IGNORECASE,
)
EXTRA_AFTER = re.compile(
    r"^\s*(?:за доставку|за пересылку|на доставку|доплат\w*|скидк\w*|"
    r"скинете|сбросите)\b",
    re.IGNORECASE,
)


def extra_cost(chat, c):
    text = chat.messages[c.message]["text"]
    return bool(
        EXTRA_BEFORE.search(text[: c.start]) or EXTRA_AFTER.match(text[c.end :])
    )


def merge(batch, scores, sequences):
    """Совпадение по реплике и обоим краям. За отсутствующий фрагмент ставим 0."""
    choices, combined = [], []
    offset = 0
    for candidates, spans in zip(batch.choices, sequences, strict=True):
        remaining = {(c.message, c.start, c.end): c for c in spans}
        options = list(candidates)
        for c in candidates:
            same = remaining.pop((c.message, c.start, c.end), None)
            combined.append((2 * scores[offset] + spans.get(same, 0)) / 3)
            offset += 1
        for c in remaining.values():
            options.append(c)
            combined.append(spans[c] / 3)
        choices.append(options)
    return Batch(batch.chats, choices, [], []), np.array(combined)


def filter_costs(batch, scores):
    allowed = [
        not extra_cost(r, c)
        for r, opts in zip(batch.chats, batch.choices)
        for c in opts
    ]
    return np.where(allowed, scores, 0.0)


def all_scores(rows, model, crf_path):
    batch = Batch.build(rows)
    estimates = probabilities(model, batch)
    for name, scores in estimates.items():
        yield name, batch, scores
    sequences = crf_scores(crf_path, rows)
    seq_batch = Batch(rows, [list(d) for d in sequences], [], [])
    seq_scores = np.array([s for d in sequences for s in d.values()])
    yield "crf", seq_batch, seq_scores
    trio, scores = merge(batch, estimates["blend"], sequences)
    yield "trio", trio, scores
    yield "filtered", trio, filter_costs(trio, scores)


def largest_above(batch, scores, thresholds):
    """Альтернатива выбору самого уверенного кандидата для сравнения на val."""
    predictions = []
    offset = 0
    for chat, opts in zip(batch.chats, batch.choices):
        valid = [
            (c.value or 0, score, c.text)
            for c, score in zip(opts, scores[offset : offset + len(opts)])
            if score >= thresholds[chat.vertical]
        ]
        predictions.append(max(valid)[-1] if valid else NONE)
        offset += len(opts)
    return predictions
