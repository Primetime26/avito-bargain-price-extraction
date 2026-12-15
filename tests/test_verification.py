"""Синтетические диалоги для проверки отказов, выбора модели и слепой разметки."""

import unittest

import numpy as np

from src.candidates import Candidate
from src.model import Batch
from src.preprocessing import NONE, Chat
from src.rerank import build_ranking
from src.verification_sample import card
from src.verify_features import Leader, examples
from src.verify_oof import inner, part
from src.verify_report import compare, select, transitions
from src.verify_train import choose_bases, correct, hard_negative, undo_weight


def chat(gold):
    return Chat(
        "id",
        "Services",
        [
            {"side": True, "text": "За монтаж 900. <script>"},
            {"side": False, "text": "У вас 900? Мой бюджет 750."},
        ],
        gold,
    )


def scores(row):
    batch = Batch.build([row])
    z = np.array([0.3, 0.7])
    data = build_ranking(batch, {"lr": z, "boost": z}, [{}])
    return examples(data, {"v2": z, "context": z[::-1]})


def leader(text, score):
    return Leader(Candidate(text, 1, 0, len(text), None), score, {}, {}, "")


class VerificationTests(unittest.TestCase):
    def test_features_ignore_target(self):
        self.assertEqual(scores(chat("900")), scores(chat("750")))
        self.assertEqual(scores(chat(NONE)), scores(chat(None)))

    def test_mark_correct_occurrence(self):
        data = scores(chat("750"))
        c = data["context"][0]
        self.assertTrue(c.context["seller_echo"])
        self.assertEqual(c.answer, "900")
        self.assertNotEqual(c.text, data["v2"][0].text)
        self.assertIn("покупатель_здесь_кандидат", c.text)
        self.assertFalse(c.confidence["other_same_text"])
        self.assertAlmostEqual(c.confidence["margin_text"], 0.4)

    def test_negative_is_not_just_absence(self):
        r = chat("750")
        self.assertTrue(hard_negative(r, leader("900", 0.32)))
        self.assertTrue(hard_negative(chat(NONE), leader("900", 0.60)))
        self.assertFalse(hard_negative(r, leader("900", 0.31)))
        self.assertTrue(correct(r, leader("750", 0.1)))
        self.assertFalse(correct(chat(NONE), Leader(None, 0, {}, {}, "")))

    def test_rejected_counts_only_exact_leaders(self):
        rows = [chat("750"), chat("750"), chat(NONE), chat("750")]
        leaders = [leader(v, 0.5) for v in ("750", "900", "900", "900")]
        result = compare(
            rows, leaders, [0.1, 0.1, 0.7, 0.8], [NONE, NONE, "900", "900"]
        )["all"]
        self.assertEqual(result["missed"], 2)
        self.assertEqual(result["rejected_correct"], 1)
        self.assertEqual(result["wrong_price"], 1)
        self.assertEqual(result["false_positives"], 1)

    def test_no_self_prediction(self):
        with self.assertRaises(ValueError):
            inner(2, 2)
        with self.assertRaises(ValueError):
            part((1, 2), 3)

    def test_weight_correction(self):
        p = np.array([0.1, 0.5, 0.8])
        w = np.array([1.0, 2.0, 2.0])
        weighted = p / (p + w * (1 - p))
        np.testing.assert_allclose(undo_weight(weighted, w), p)

    def test_vertical_selection_needs_majority(self):
        a = (
            [chat("750")],
            {"context": [leader("750", 0.9)], "v2": [leader("900", 0.9)]},
        )
        b = (
            [chat("750")],
            {"v2": [leader("750", 0.9)], "context": [leader("900", 0.9)]},
        )
        self.assertEqual(choose_bases([a, a, b, b])[0]["Services"], "v2")
        route, _ = choose_bases([a, a, a, b])
        self.assertEqual(route["Services"], "context")
        self.assertEqual(route["Goods"], "v2")

    def test_selection_ignores_val(self):
        base = {"mean": 0.81, "wins": 5, "delta": 0.01, "interval": [0.001, 0.02]}
        selected = select(
            {"first": dict(base, val=0.2), "second": dict(base, mean=0.80, val=0.98)}
        )
        self.assertEqual(selected["best_new"], "first")
        self.assertTrue(selected["passes_train"])

    def test_blind_annotation_escapes_html(self):
        row = chat("секретная метка")
        html = card(1, row, scores(row)["context"][0])
        self.assertNotIn("<script>", html)
        self.assertNotIn(row.target, html)
        self.assertEqual(html.count("<mark>900</mark>"), 1)

    def test_transition_accounting(self):
        t = transitions([chat("750"), chat(NONE)], ["750", "900"], [NONE, NONE])
        self.assertEqual(t["lost_exact_to_none"], 1)
        self.assertEqual(t["fixed_fp"], 1)
