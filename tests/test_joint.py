"""Синтетические диалоги и численные проверки совместного выбора."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from src.joint import blend_leader, loss_gradient, training_set, variants
from src.joint_features import Option, distinct, feature_groups
from src.model import Batch
from src.preprocessing import NONE, Chat
from src.rerank import build_ranking
from src.study_v5 import choose, error_counts
from src.v5 import V5_PATH, predict_v5


def chat(target=None):
    return Chat(
        "003",
        "Services",
        [
            {"side": True, "text": "Работа стоит 2500"},
            {"side": False, "text": "Мой бюджет от 1200 до 1800"},
        ],
        target,
    )


def options(target=None):
    batch = Batch.build([chat(target)])
    p = np.array([0.4, 0.5])
    ranked = build_ranking(batch, {"lr": p, "boost": p}, [{}])
    return feature_groups(ranked, {"context": p, "v2": p[::-1]})[0]


class JointTests(unittest.TestCase):
    @unittest.skipUnless(V5_PATH.is_file(), "Нужны веса V4 и V5")
    def test_inference_without_candidates_and_with_accepted_text(self):
        empty = Chat("01", "Services", [{"side": True, "text": "Работа стоит 2500"}])
        self.assertEqual(predict_v5([empty]), [NONE])
        bid = Chat("02", "Goods", [{"side": False, "text": "За 12,5к заберу"}])
        self.assertEqual(predict_v5([empty, bid]), [NONE, "12,5к"])

    def test_no_labels_or_seller_in_answers(self):
        selected = options()
        self.assertEqual(selected, options("1200"))
        self.assertEqual(selected, options(NONE))
        self.assertEqual([x.text for x in selected], ["1800", "1200"])

    def test_duplicate_and_blocked_text(self):
        choices = [Option(t, {}, "", "") for t in ("15К", "15К", "9", "15к")]
        self.assertEqual(list(distinct(choices, [0.05, 0.5, 0, 0.4])), [1, 3])

    def test_training_groups_have_one_winner(self):
        g = options()
        kept, labels = training_set(
            [chat("1800"), chat("999"), chat(NONE), chat(NONE)], [g, g, g, []]
        )
        self.assertEqual(len(kept), 2)
        self.assertEqual(labels.tolist(), [1, 0, 0, 0, 0, 1])
        with self.assertRaises(ValueError):
            training_set([chat()], [g])

    def test_gradient_by_finite_differences(self):
        x = csr_matrix([[1.0, 0.1], [0.2, -2], [0, 0], [1, 2], [0, 0]])
        y = np.array([0, 1, 0, 0, 1])
        args = (x, y, np.array([0, 3]), np.array([0, 0, 0, 1, 1]))
        w = np.array([0.4, -0.8])
        _, gradient = loss_gradient(w, *args)

        def f(point):
            return loss_gradient(point, *args)[0]

        approx = [(f(w + h) - f(w - h)) / (2e-6) for h in np.eye(2) * 1e-6]
        np.testing.assert_allclose(gradient, approx, atol=1e-7)
        self.assertAlmostEqual(f(np.zeros(2)), np.log(3) + np.log(2))
        self.assertTrue(np.isfinite(f(np.array([2000.0, -5000.0]))))

    def test_mass_conserved(self):
        p = np.array([0.6, 0.1, 0.3])
        out = blend_leader(p, 0.8)
        np.testing.assert_allclose(out, [0.7, 0.075, 0.225])
        np.testing.assert_allclose(p, [0.6, 0.1, 0.3])
        np.testing.assert_allclose(
            blend_leader(np.array([1.0, 0.0, 0.0]), 0.3), [0.65, 0.0, 0.35]
        )

    def test_recovery_is_limited_to_rejected_leader(self):
        g = options()
        a = np.array([0.5, 0.2, 0.3])
        b = np.array([0.4, 0.1, 0.5])
        self.assertEqual(variants(g, 0.3, a, b)["recover"], "1800")
        self.assertEqual(variants(g, 0.3, a, a[::-1])["recover"], NONE)
        other = np.array([0.1, 0.8, 0.1])
        self.assertEqual(variants(g, 0.6, other, other)["recover"], "1800")
        self.assertEqual(variants(g, 0.1, other, other)["joint"], "1200")
        empty = np.array([1.0])
        self.assertEqual(set(variants([], 0.0, empty, empty).values()), {NONE})

    def test_select_by_train_only(self):
        table = {
            "v4": {"mean": 0.85, "wins": 0, "interval": [0, 0]},
            "joint": {"mean": 0.86, "wins": 5, "interval": [-0.01, 0.03]},
            "linear": {"mean": 0.87, "wins": 3, "interval": [0.01, 0.03]},
        }
        self.assertEqual(choose(table), "v4")
        table["joint"]["interval"] = [0.001, 0.019]
        self.assertEqual(choose(table), "joint")

    def test_decomposition(self):
        rows = [chat(t) for t in ("1800", "1200", "900", NONE)]
        result = error_counts(rows, [["1800", "1200"]] * 4, [NONE] * 4)
        self.assertEqual(result, {"rejected": 1, "alternative": 1, "unavailable": 1})
