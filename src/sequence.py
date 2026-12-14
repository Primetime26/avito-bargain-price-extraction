"""Линейная CRF размечает токены покупателя метками B, I, O."""

import re
from collections import Counter

import pycrfsuite

from .baseline import OFFER, PREFIX, UNIT
from .candidates import Candidate
from .normalization import WORDS, normalize
from .preprocessing import NONE

TOKEN = re.compile(r"\d+|[^\W\d_]+|[^\s]", re.UNICODE)
PRICE_WORD = re.compile(r"^(?:руб|тыс|тыщ|мил|мл|лям|тр$|[тмкрk₽$€]$)")


def token_groups(chat):
    return [
        [] if msg["side"] else list(TOKEN.finditer(msg["text"]))
        for msg in chat.messages
    ]


def align(tokens, target):
    """Точное совпадение обоих краёв. Внутренние пробелы остаются в строке."""
    labels = ["O"] * len(tokens)
    if not tokens or target == NONE:
        return labels
    text = tokens[0].string
    ends = {m.end(): i for i, m in enumerate(tokens)}
    for i, m in enumerate(tokens):
        stop = m.start() + len(target)
        if labels[i] == "O" and stop in ends and text.startswith(target, m.start()):
            labels[i] = "B"
            for j in range(i + 1, ends[stop] + 1):
                labels[j] = "I"
    return labels


def symbol(token):
    text = token[0].lower()
    return "#" if text.isdecimal() else text[:7]


def attributes(chat, index, tokens):
    messages = chat.messages
    sentence = messages[index]["text"].lower()
    words = [symbol(m) for m in tokens]
    prev = messages[index - 1] if index else None
    after = messages[index + 1] if index + 1 < len(messages) else None
    reply = after["text"].lower() if after else ""
    common = [
        f"v={chat.vertical}",
        f"size={min(8, len(words) // 3)}",
        f"numbers={min(4, words.count('#'))}",
        f"first={index == 0}",
        f"last={index == len(messages) - 1}",
        f"prev_seller={bool(prev and prev['side'])}",
        f"next_seller={bool(after and after['side'])}",
        f"reply={reply[:5]}",
        f"offer={bool(OFFER.search(sentence))}",
    ]
    sequence = []
    for i, word in enumerate(words):
        t = tokens[i]
        attrs = [
            "bias",
            f"w={word}",
            f"p={min(i, 5)}",
            f"tail={min(5, len(words) - i)}",
        ]
        for shift in (-2, -1, 1, 2):
            j = i + shift
            if 0 <= j < len(words):
                attrs.append(f"w{shift}={words[j]}")
        if i and tokens[i - 1].end() == t.start():
            attrs.append("attached")
        if PRICE_WORD.match(word):
            attrs.append("currency")
        if word == "#" or word in WORDS or PRICE_WORD.match(word):
            left = sentence[max(0, t.start() - 45) : t.start()]
            right = sentence[t.end() : t.end() + 45]
            attrs.extend(common)
            attrs.extend(
                [
                    f"digits={min(len(t[0]), 10) if word == '#' else 0}",
                    f"zeros={min(5, len(t[0]) - len(t[0].rstrip('0')))}",
                    f"unit={bool(UNIT.match(right))}",
                    f"prefix={bool(PREFIX.search(left))}",
                    f"vertical_word={chat.vertical}/{word}",
                    f"previous_match={bool(prev and t[0] in prev['text'])}",
                ]
            )
            if word == "#":
                attrs.append(f"range={chat.vertical}/{min(len(t[0]), 9)}")
                attrs.extend("context=" + x for x in words[max(0, i - 6) : i + 7])
        sequence.append(attrs)
    return sequence


def train_crf(rows, path):
    trainer = pycrfsuite.Trainer(verbose=False)
    counts = Counter()
    for chat in rows:
        groups = token_groups(chat)
        labels = [align(tokens, chat.target) for tokens in groups]
        if chat.target != NONE and not any("B" in seq for seq in labels):
            counts["unaligned"] += 1
            continue
        for i, tokens in enumerate(groups):
            if tokens:
                trainer.append(attributes(chat, i, tokens), labels[i])
                counts.update(labels[i])
    trainer.set_params(
        {
            "c1": 0.1,
            "c2": 1.0,
            "max_iterations": 65,
            "feature.minfreq": 3,
            "feature.possible_transitions": True,
        }
    )
    path.parent.mkdir(exist_ok=True)
    print("Токены и пропуски", counts, flush=True)
    trainer.train(str(path))
    return counts


def spans(tagger, chat):
    """Продлеваем фрагмент, пока P(I) не упала ниже половины P(B) начала."""
    answers = {}
    for i, tokens in enumerate(token_groups(chat)):
        if not tokens:
            continue
        tagger.set(attributes(chat, i, tokens))
        for j, first in enumerate(tokens):
            score = tagger.marginal("B", j)
            if score < 0.02:
                continue
            end = j
            while end + 1 < len(tokens) and tagger.marginal("I", end + 1) >= score / 2:
                end += 1
            text = first.string[first.start() : tokens[end].end()]
            c = Candidate(text, i, first.start(), tokens[end].end(), normalize(text))
            answers[c] = score
    return answers


def crf_scores(path, rows):
    tagger = pycrfsuite.Tagger()
    tagger.open(str(path))
    return [spans(tagger, r) for r in rows]
