import unittest

import numpy as np

from src.model import Batch
from src.preprocessing import NONE, Chat
from src.rerank import build_ranking
from src.service_adjustment import adjust, service_scores
from src.services import topic_labels
from src.services_report import ceiling, errors


def chat(text, target=NONE, vertical="Services", previous=None):
    messages = []
    if previous:
        messages.append({"text": previous, "side": True})
    messages.append({"text": text, "side": False})
    return Chat("0001", vertical, messages, target)


def batch_for(rows):
    batch = Batch.build(rows)
    scores = np.zeros(len(batch.flags))
    return build_ranking(batch, {"lr": scores, "boost": scores}, [{} for _ in rows])


class ServiceTests(unittest.TestCase):
    def test_odds_and_conflict(self):
        p = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
        out = adjust(
            p, [True, True, True, False, False], [False, False, True, True, True]
        )
        np.testing.assert_allclose(out, [0, 1 / 3, 0.5, 2 / 3, 1])
        np.testing.assert_allclose(p, [0, 0.2, 0.5, 0.8, 1])

    def test_only_services_are_adjusted(self):
        rows = [
            chat("Бюджет 12000", vertical=v)
            for v in ("Goods", "Services", "Transport", "Realty")
        ]
        batch = batch_for(rows)
        np.testing.assert_allclose(
            service_scores(batch, np.full(4, 0.2)), [0.2, 1 / 3, 0.2, 0.2]
        )

    def test_quote_vs_bid(self):
        previous = "Стоимость 5000 рублей"
        batch = batch_for(
            [chat("5000?", previous=previous), chat("Дам 5000", previous=previous)]
        )
        np.testing.assert_allclose(service_scores(batch, np.full(2, 0.5)), [1 / 3, 0.5])
        self.assertEqual([len(opts) for opts in batch.choices], [1, 1])

    def test_overlapping_topics(self):
        labels = topic_labels(
            "Бюджет на работу 9000 за всё, материалы отдельно. Сколько за час?"
        )
        self.assertTrue(all(labels.values()))

    def test_empty_pool(self):
        batch = batch_for([chat("Здравствуйте!", previous="У нас 3000")])
        self.assertEqual(service_scores(batch, np.array([])).size, 0)
        self.assertEqual(ceiling(batch, np.array([]))["all_candidates"]["f1"], 0)

    def test_partition_and_upper_bound(self):
        rows = [
            chat("Оплата 500", "500"),
            chat("700 или 900", "900"),
            chat("500", "600", previous="600"),
            chat("400"),
            chat("Плачу 800", "800"),
            chat("500 или 900", "900"),
        ]
        batch = batch_for(rows)
        scores = np.array([0.22, 0.7, 0.5, 0.1, 0.76, 0.93, 0.23, 0.09])
        counts = errors(batch, scores, 0.32)
        self.assertEqual(counts["total"], 5)
        self.assertEqual(counts["absent"], 1)
        self.assertEqual(counts["absent_seller_only"], 1)
        self.assertEqual(counts["none_decision"], 2)
        self.assertEqual(counts["ranking"], 1)
        self.assertEqual(counts["ranking_and_threshold"], 1)
        report = ceiling(batch, scores)
        self.assertAlmostEqual(report["all_candidates"]["f1"], 8 / 9)
        self.assertAlmostEqual(report["fixed_leader"]["f1"], 4 / 7)
