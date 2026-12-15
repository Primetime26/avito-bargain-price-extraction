"""Локальный слепой набор для ручной разметки. Только train, без эталонов в форме."""

import json
import random
import re
from collections import Counter
from html import escape
from pathlib import Path

from .model import SEED
from .preprocessing import ROOT, load
from .verify_features import build_features
from .verify_oof import PARTS, design
from .verify_train import BASE_LIMIT, correct, hard_negative, roles

DEST = ROOT / "local_notes" / "verification"
CONTACT = re.compile(
    r"https?://|www\.|t\.me/|@|(?:\d[\s()\-]*){9,}|(?:телефон|адрес|ватсап|вотсап)\s*[:+]",
    re.IGNORECASE,
)


def sample():
    train = load("train")
    parts = design(train)
    available = []
    for j in PARTS:
        rows, data = build_features(j)
        for index, row, c in zip(parts[j], rows, data["v2"], strict=True):
            if row != train[index]:
                raise ValueError("Ожидается исходная строка train")
            text = " ".join(m["text"] for m in row.messages)
            if c.score <= 0 or len(text) > 1600 or CONTACT.search(text):
                continue
            available.append((int(index), row, c))
    rng = random.Random(SEED)
    rng.shuffle(available)
    selected = []
    used = set()

    def take(n, predicate):
        if n <= 0:
            return
        found = 0
        for idx, r, c in available:
            if r.group() in used or not predicate(r, c):
                continue
            selected.append((idx, r, c))
            used.add(r.group())
            found += 1
            if found == n:
                break

    # Сначала редкие признаки. В остальных случаях добираем примеры с неоднозначным контекстом.
    for role in (
        "exchange",
        "materials",
        "non_price",
        "delivery",
        "discount",
        "seller_echo",
        "quote_query",
        "foreign_quote",
    ):
        take(2, lambda r, c, role=role: hard_negative(r, c) and role in roles(c))
    take(
        4,
        lambda r, c: (
            hard_negative(r, c) and r.target != "NONE" and "multiple" in roles(c)
        ),
    )
    take(
        20 - len(selected),
        lambda r, c: r.vertical == "Services" and hard_negative(r, c),
    )
    take(
        6,
        lambda r, c: (
            r.vertical == "Services" and c.score < BASE_LIMIT and correct(r, c)
        ),
    )
    take(2, lambda r, c: c.score < BASE_LIMIT and correct(r, c))
    take(
        4,
        lambda r, c: correct(r, c) and BASE_LIMIT <= c.score < 0.65 and bool(roles(c)),
    )
    if len(selected) != 32:
        raise ValueError("Не набрано 32 примера")
    rng.shuffle(selected)
    return selected


def card(number, row, c):
    span = c.span
    pieces = [f"<article hidden><h2>Пример {number} · {escape(row.vertical)}</h2>"]
    for i, m in enumerate(row.messages):
        raw = m["text"]
        text = escape(raw)
        if i == span.message:
            if m["side"] or raw[span.start : span.end] != span.text:
                raise ValueError("Неверные роль или границы")
            text = (
                escape(raw[: span.start])
                + "<mark>"
                + escape(span.text)
                + "</mark>"
                + escape(raw[span.end :])
            )
        speaker = "Продавец" if m["side"] else "Покупатель"
        pieces.append(f"<p><strong>{speaker}</strong><span>{text}</span></p>")
    return "".join(pieces) + "</article>"


def main():
    data = sample()
    DEST.mkdir(parents=True, exist_ok=True)
    template = (
        Path(__file__).with_name("verification_form.html").read_text(encoding="utf-8")
    )
    cards = []
    keys = {}
    for number, (idx, row, c) in enumerate(data, 1):
        cards.append(card(number, row, c))
        keys[number] = [idx, c.span.message, c.span.start, c.span.end]
    outputs = {
        "annotation.html": template.replace("<!--CARDS-->", "\n".join(cards)),
        "sample_index.json": json.dumps(keys, indent=2),
    }
    for name, text in outputs.items():
        path = DEST / name
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Сохраните предыдущую выборку отдельно: {name}")
        if not path.exists():
            path.write_text(text, encoding="utf-8")
    print("Подготовлено", len(data), Counter(r.vertical for _, r, _ in data))
    print("Сложные ошибки", sum(hard_negative(r, c) for _, r, c in data))
    print("Автоматические признаки", Counter(k for _, r, c in data for k in roles(c)))


if __name__ == "__main__":
    main()
