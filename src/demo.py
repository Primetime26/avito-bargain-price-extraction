"""Разбор синтетических примеров без доступа к архиву."""

import joblib

from .baseline import predict as baseline
from .candidates import extract
from .ensemble import CRF_PATH, MODEL_PATH, all_scores
from .model import decide
from .preprocessing import Chat


def main():
    rows = [
        Chat(
            "001",
            "Goods",
            [
                {"text": "За 12,5к заберу?", "side": False},
                {"text": "Меньше 16 тысяч не хочу", "side": True},
                {"text": "Ну максимум 13 тысяч", "side": False},
            ],
        ),
        Chat("002", "Goods", [{"text": "Скинете 2000 рублей?", "side": False}]),
    ]
    for row in rows:
        options = extract(row)
        print("Диалог", row.chat_id, "ответ правил", baseline(row, options))
        for c in options:
            print(c.message, (c.start, c.end), repr(c.text), c.value)
    model, thresholds = joblib.load(MODEL_PATH)
    for name, batch, scores in all_scores(rows, model, CRF_PATH):
        print(name)
        offset = 0
        for row, opts in zip(rows, batch.choices):
            print(
                row.chat_id,
                [
                    (c.text, round(float(s), 4))
                    for c, s in zip(opts, scores[offset : offset + len(opts)])
                ],
            )
            offset += len(opts)
        if name == "filtered":
            print("Итог", decide(batch, scores, thresholds))


if __name__ == "__main__":
    main()
