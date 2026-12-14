import unittest

import numpy as np

from src.candidates import extract
from src.ensemble import extra_cost, merge
from src.model import Batch
from src.preprocessing import Chat
from src.sequence import TOKEN, align, token_groups


class SequenceTests(unittest.TestCase):
    def test_alignment(self):
        tokens = list(TOKEN.finditer("12,5к или 12,5к?"))
        self.assertEqual(align(tokens, "12,5к"), list("BIIIOBIIIO"))
        self.assertEqual(align(list(TOKEN.finditer("12000")), "200"), ["O"])
        self.assertEqual(
            align(list(TOKEN.finditer("15 000 ₽")), "15 000 ₽"), list("BII")
        )

    def test_seller_and_positions(self):
        row = Chat(
            "1",
            "Goods",
            [{"text": "За 120", "side": True}, {"text": "120  или 120", "side": False}],
        )
        self.assertEqual(token_groups(row)[0], [])
        batch = Batch.build([row])
        second = batch.choices[0][1]
        _, scores = merge(batch, np.array([0.3, 0.3]), [{second: 0.9}])
        np.testing.assert_allclose(scores, [0.2, 0.5])

    def test_costs(self):
        for text, expected in {
            "Скинете 2000 рублей?": True,
            "Доставка за 500?": True,
            "Скинете до 2000?": False,
            "Заберу за 1500 с доставкой": False,
            "500 за доставку": True,
            "Обмен с доплатой 2000": True,
        }.items():
            row = Chat("001", "Goods", [{"text": text, "side": False}])
            with self.subTest(text=text):
                self.assertEqual(extra_cost(row, extract(row)[0]), expected)
