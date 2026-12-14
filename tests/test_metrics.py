import unittest

from src.metrics import evaluate, exact_match
from src.preprocessing import NONE, VERTICALS, Chat


class MetricTests(unittest.TestCase):
    def test_exact_string(self):
        score = exact_match(
            ["1", "2 К", "3", "4", NONE, NONE],
            ["1", "2 к", NONE, "4 ₽", "5", NONE],
            [["1"], ["2 К"], [], ["4 ₽"], ["5"], []],
        )
        self.assertEqual((score["P"], score["T"], score["C"]), (4, 4, 1))
        self.assertEqual(score["f1"], 0.25)
        self.assertEqual(score["candidate_recall"], 0.5)
        self.assertEqual(score["false_positives"], 1)
        self.assertEqual(score["missed"], 1)
        self.assertEqual(score["wrong_price"], 2)
        self.assertEqual(score["boundary"], 1)

    def test_macro_not_micro(self):
        rows = [Chat(str(i), v, [], "1") for i, v in enumerate(VERTICALS)]
        rows += [Chat("4", VERTICALS[0], [], "1")]
        scores = evaluate(rows, ["1", NONE, NONE, NONE, "1"], [["1"]] * 5)
        self.assertEqual(scores["macro"]["f1"], 0.25)
        self.assertAlmostEqual(scores["micro"]["f1"], 4 / 7)
        self.assertEqual(scores["micro"]["precision"], 1)
        self.assertEqual(scores["micro"]["recall"], 0.4)

    def test_none_and_whitespace(self):
        for gold, pred in [(NONE, NONE), ("10 000", "10 000"), ("500", "500 ")]:
            score = exact_match([gold], [pred])
            self.assertEqual(score["C"], 0)
            self.assertEqual(score["f1"], 0)

    def test_misaligned(self):
        with self.assertRaises(ValueError):
            exact_match(["1"], [])
        with self.assertRaises(ValueError):
            exact_match(["1"], ["1"], [])
