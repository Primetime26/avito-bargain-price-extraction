import unittest

import numpy as np
from sklearn.model_selection import GroupKFold

from src.candidates import Candidate, extract
from src.ensemble import CRF_PATH, MODEL_PATH
from src.model import Batch, decide
from src.preprocessing import NONE, Chat
from src.rerank import (
    V2_PATH,
    build_ranking,
    compound_candidates,
    final_scores,
    predict_v2,
)
from src.train_v2 import split
from src.v2_report import crf_only, original_scores


def dialogue(*messages, vertical="Goods"):
    return Chat(
        "0001",
        vertical,
        [{"text": text, "side": i % 2 == 1} for i, text in enumerate(messages)],
    )


def batch_for(chat, spans=None):
    batch = Batch.build([chat])
    p = np.full(len(batch.flags), 0.6)
    return build_ranking(batch, {"lr": p, "boost": p}, [spans or {}])


class RankingTests(unittest.TestCase):
    def test_group_integrity(self):
        rows = [dialogue(s) for s in ("Привет", "   привет ", "1000", "1200")]
        for i, row in enumerate(rows):
            row.chat_id = str(i)
        for train, held in split(rows, GroupKFold(n_splits=2)):
            self.assertFalse({r.group() for r in train} & {r.group() for r in held})

    def test_compound_offsets(self):
        for price, value in (
            ("3 МЛН  200 тысяч", 3200000),
            ("миллион двести", 1200000),
        ):
            chat = dialogue(f"Дам {price}?")
            primary = [c for c in extract(chat) if not c.alternative]
            (candidate,) = compound_candidates(chat, primary)
            self.assertEqual(candidate.value, value)
            self.assertEqual(candidate.text, price)
            self.assertEqual(chat.texts()[0][candidate.start : candidate.end], price)
        for chat in (dialogue("миллион", "нет", "двести"), dialogue("миллион\nдвести")):
            self.assertEqual(list(compound_candidates(chat, extract(chat))), [])

    def test_crf_only_has_own_score(self):
        chat = dialogue("Дам 2кк")
        span = Candidate("2кк", 0, 4, 7, None)
        batch = batch_for(chat, {span: 0.9})
        self.assertEqual(batch.choices[0].count(span), 1)
        self.assertTrue(crf_only(batch)[-1])
        self.assertAlmostEqual(original_scores(batch)[-1], 0.3)
        scores = np.zeros(len(batch.flags))
        scores[-1] = 0.7
        self.assertEqual(
            decide(batch, final_scores(batch, scores), {"Goods": 0.32}), ["2кк"]
        )

    def test_context_does_not_add_seller_candidates(self):
        chat = dialogue(
            "Ремонт",
            "Какой бюджет? Могу за 16000",
            "12000",
            "Нет, это мало",
            vertical="Services",
        )
        batch = batch_for(chat)
        self.assertEqual([o.text for o in batch.choices[0]], ["12000"])
        self.assertTrue(batch.snippets[0]["seller_request"])
        self.assertTrue(batch.snippets[0]["seller_rejects"])
        self.assertTrue(batch.snippets[0]["seller_higher"])

    def test_prefer_later_bid_but_not_seller_quote(self):
        for reply, expected in [("Мало", "13000"), ("Могу за 13000", "12000")]:
            batch = batch_for(dialogue("За 12000 заберу", reply, "13000"))
            scores = final_scores(batch, np.array([0.8, 0.2]))
            self.assertEqual(decide(batch, scores, {"Goods": 0.32}), [expected])

    def test_expenses_and_floor(self):
        for text in (
            "Скидку в 500?",
            "Доплачу 500 за обмен",
            "За доставку готов отдать 500",
            "На 500 дешевле?",
        ):
            batch = batch_for(dialogue(text))
            self.assertEqual(final_scores(batch, np.array([0.95])).tolist(), [0])
        batch = batch_for(dialogue("Дам полтора миллиона"))
        scores = final_scores(batch, np.full(len(batch.flags), 0.15))
        self.assertEqual(decide(batch, scores, {"Goods": 0.32}), ["полтора миллиона"])

    @unittest.skipUnless(
        all(p.exists() for p in (MODEL_PATH, CRF_PATH, V2_PATH)),
        "Сначала выполните python -m src.train --v1 и python -m src.train_v2",
    )
    def test_v2_on_synthetic_chats(self):
        rows = [
            dialogue("За 12,5к заберу"),
            dialogue("Ну максимум 13 тысяч"),
            dialogue("Скинете 2000 рублей?"),
            dialogue("У меня бюджет от 10 до 15 тыс"),
            dialogue("Готов купить за шесть сотен"),
            dialogue("За 3 миллиона 200 тысяч возьму", vertical="Realty"),
            dialogue("Дам 12000, максимум 14000, за доставку отдельно 500"),
            dialogue("За 12000 заберу?", "Мало", "Тогда 13000"),
        ]
        self.assertEqual(
            predict_v2(rows),
            [
                "12,5к",
                "13 тысяч",
                NONE,
                "15 тыс",
                "шесть сотен",
                "3 миллиона 200 тысяч",
                "14000",
                "13000",
            ],
        )
        self.assertEqual(predict_v2([dialogue("Привет", "15000")]), [NONE])
