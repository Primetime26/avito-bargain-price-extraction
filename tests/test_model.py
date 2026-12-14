import unittest

import numpy as np

from src.model import Batch, decide
from src.preprocessing import NONE, VERTICALS, Chat
from src.train import split_groups, tune


def chat(text, target, i=0, vertical="Goods"):
    return Chat(str(i), vertical, [{"side": False, "text": text}], target)


class ModelTests(unittest.TestCase):
    def test_partial_labels(self):
        batch = Batch.build(
            [chat("10 или 10", "10"), chat("30", "50"), chat("70", NONE)]
        )
        y, weights = batch.labels()
        self.assertEqual(y.tolist(), [1, 1, 0, 0])
        self.assertEqual(weights.tolist(), [0.5, 0.5, 0.0, 1.0])

    def test_select_and_abstain(self):
        rows = [chat("10 или 20", "20"), chat("Добрый день", NONE), chat("30", NONE)]
        batch = Batch.build(rows)
        scores = np.array([0.3, 0.6, 0.4])
        self.assertEqual(decide(batch, scores, {"Goods": 0.6}), ["20", NONE, NONE])
        optimum = tune(batch, scores)["common"]
        self.assertEqual(decide(batch, scores, optimum), ["20", NONE, NONE])

    def test_duplicate_groups(self):
        rows = [chat(f"цена {i}", NONE, i) for i in range(20)]
        rows += [chat(f" Цена   {i}", str(i), 20 + i) for i in range(20)]
        a, b = split_groups(rows)
        self.assertFalse({r.group() for r in a} & {r.group() for r in b})

    def test_vertical_thresholds(self):
        batch = Batch.build([chat("20", "20", i, v) for i, v in enumerate(VERTICALS)])
        pred = decide(
            batch, np.repeat(0.5, 4), dict(zip(VERTICALS, [0.2, 0.3, 0.6, 0.7]))
        )
        self.assertEqual(pred, ["20", "20", NONE, NONE])
