"""Проверка решения V4 и двух последних вариантов на синтетических данных."""

import unittest

import numpy as np

from src.candidates import Candidate
from src.final_checks import choose_route, replace_rejected, select_variant
from src.model import Batch
from src.preprocessing import NONE, VERTICALS, Chat
from src.v4 import V4_DIR, predict_v4, rank_both
from src.verify_features import Leader, examples, runners_up
from src.verify_train import check_scores, fit_checks, select_answers


def span(text):
    return Candidate(text, 0, 0, len(text), None)


class ReleaseTests(unittest.TestCase):
    def test_no_candidates(self):
        batch = Batch([Chat("00", "Goods", [])], [[]], [], [])
        leaders = examples(batch, rank_both(batch, None))["context"]
        self.assertEqual(select_answers(leaders, check_scores(None, leaders)), [NONE])

    def test_exact_threshold_and_blocked_candidate(self):
        leaders = [Leader(span("15К"), s, {}, {}, "") for s in (0.1, 0.1, 0)]
        self.assertEqual(select_answers(leaders, [0.4, 0.399, 1]), ["15К", NONE, NONE])
        self.assertEqual(check_scores(None, leaders[-1:]).tolist(), [0])
        with self.assertRaises(ValueError):
            fit_checks([Chat("001", "Realty", [])], leaders[:1])

    def test_alternatives_are_distinct_and_eligible(self):
        opts = [span(s) for s in ("5", "3", "5", "2", "3", "8", "9")]
        scores = np.array([0.7, 0.6, 0.9, 0, 0.61, 0.4, 0.35])
        self.assertEqual(list(runners_up(opts, scores)), [4, 5])
        self.assertEqual(list(runners_up(opts, scores * 0)), [])

    def test_only_rejected_leaders_can_change(self):
        options = [(0, "3", 0.99), (1, "5", 0.4), (1, "6", 0.6), (2, "4", 0.39)]
        self.assertEqual(replace_rejected(["7", NONE, NONE], options), ["7", "6", NONE])

    def test_route_requires_positive_average_and_majority(self):
        folds = [dict.fromkeys(VERTICALS, d) for d in (-0.1, 0.1, 0.1, 0.1)]
        folds[1]["Goods"] = -0.01
        folds[0]["Services"] = -0.6
        route = choose_route(folds)
        self.assertEqual(route["Goods"], "v2")
        self.assertEqual(route["Services"], "v2")
        self.assertEqual(route["Transport"], "v4")

    def test_unstable_gain_does_not_justify_added_models(self):
        table = {
            "v4": {"mean": 0.8},
            "route": {"mean": 0.82, "wins_vs_v4": 3, "interval_vs_v4": [0.001, 0.04]},
            "top3": {"mean": 0.81, "wins_vs_v4": 5, "interval_vs_v4": [-0.01, 0.02]},
        }
        self.assertEqual(select_variant(table), "v4")
        table["route"]["wins_vs_v4"] = 4
        self.assertEqual(select_variant(table), "route")

    @unittest.skipUnless((V4_DIR / "pipeline.joblib").exists(), "Нужна обученная V4")
    def test_v4_real_pipeline_on_synthetic_chats(self):
        rows = [
            Chat("01", "Goods", [{"side": False, "text": "За 12,5к заберу"}]),
            Chat("02", "Services", [{"side": True, "text": "Монтаж 6900 рублей"}]),
            Chat("03", "Transport", [{"side": False, "text": "Здравствуйте"}]),
        ]
        self.assertEqual(predict_v4(rows), ["12,5к", NONE, NONE])
