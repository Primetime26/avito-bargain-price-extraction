"""Синтетические примеры. Для запуска не нужны архив и исследовательские веса."""

import unittest

import numpy as np

from src.candidates import Candidate
from src.cv import groups, inner_splits, outer_splits
from src.cv_diagnostics import candidate_info, paired
from src.cv_models import rank_matrix
from src.cv_results import gated
from src.expanded import alternatives, inferred, signals
from src.model import Batch
from src.preprocessing import NONE, VERTICALS, Chat


def chat(i, text, target=NONE, vertical="Services"):
    return Chat(str(i), vertical, [{"text": text, "side": False}], target)


class SplitTests(unittest.TestCase):
    def test_transitive_groups_keep_sides(self):
        rows = [
            chat(0, "куплю"),
            chat(0, "Сколько   стоит?"),
            chat(1, "сколько стоит?"),
            chat(2, "куплю"),
        ]
        rows[-1].messages[0]["side"] = True
        self.assertEqual(groups(rows).tolist(), [0, 0, 0, 1])

    def test_no_overlap_or_missing_rows(self):
        rows = [
            chat(i, f"Запрос {i}", NONE if i % 8 < 4 else str(i), VERTICALS[i % 4])
            for i in range(120)
        ]
        rows.extend([rows[0], rows[25]])
        g = groups(rows)
        seen = []
        for learn, check in outer_splits(rows):
            self.assertTrue(set(g[learn]).isdisjoint(g[check]))
            seen.extend(check)
            for a, b in inner_splits(rows, learn):
                self.assertTrue(set(g[a]).isdisjoint(g[b]))
                self.assertTrue(set(a) | set(b) <= set(learn))
        self.assertEqual(sorted(seen), list(range(len(rows))))

    def test_paired(self):
        rows = [
            chat(i, "Ставка " + str(i), str(i), VERTICALS[i % 4]) for i in range(40)
        ]
        correct = [r.target for r in rows]
        empty = [NONE] * len(rows)
        self.assertEqual(paired(rows, correct, correct, 100), [0, 0])
        self.assertGreater(paired(rows, empty, correct, 100)[0], 0)


class SelectionTests(unittest.TestCase):
    def test_oracle_excludes_unreachable_and_repeated_hits(self):
        batch = Batch.build(
            [chat(1, "700 или 700", "700"), chat(2, "да", "800"), chat(3, "900")]
        )
        c = candidate_info(batch)["Services"]
        self.assertEqual((c["T"], c["hits"], c["non_target"]), (2, 1, 1))
        self.assertAlmostEqual(c["oracle"], 2 / 3)

    def test_rank_group_including_none(self):
        b = Batch.build([chat(0, "40 или 80", "80"), chat(1, "да"), chat(2, "в 15")])
        x = np.arange(3).reshape(-1, 1)
        matrix, labels, ids, mask = rank_matrix(b, x, True)
        self.assertEqual(ids.tolist(), [0, 0, 0, 1, 2, 2])
        self.assertEqual(labels.tolist(), [0, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(matrix[~mask, :-1], x)
        for r in b.chats:
            r.target = None
        b.labels = lambda: self.fail("Для прогноза прочитаны метки")
        test_matrix, _, _, _ = rank_matrix(b, x, True, training=False)
        np.testing.assert_array_equal(matrix, test_matrix)

    def test_gate_cannot_return_blocked_or_empty(self):
        b = Batch.build(
            [chat(0, "30"), chat(1, "да"), chat(2, "50"), chat(3, "60 или 70")]
        )
        pred = gated(b, [-1e9, 2, 0.1, 0.8], [1, 1, 0.29, 0.3], 0.3)
        self.assertEqual(pred, [NONE, NONE, NONE, "70"])

    def test_expanded_spans_keep_offsets(self):
        row = chat(1, "Дам две с половиной тысячи или 3 тыс 500 за всё?")
        row.messages.insert(0, {"side": True, "text": "четыре с половиной тысячи"})
        found = list(alternatives(row, []))
        values = {c.text: c.value for c in found}
        self.assertEqual(values["две с половиной тысячи"], 2500)
        self.assertEqual(values["3 тыс 500"], 3500)
        for c in found:
            self.assertEqual(c.message, 1)
            self.assertEqual(c.text, row.messages[1]["text"][c.start : c.end])

    def test_context_does_not_rewrite_text(self):
        c = Candidate("25", 0, 0, 2, 25)
        self.assertEqual(inferred(c, [27000]), 25000)
        self.assertEqual(inferred(c, []), 25)
        self.assertEqual(c.text, "25")
        tags = signals("Сколько за выезд? Бюджет 2200 за всё с материалами")
        self.assertTrue(
            all(tags[k] for k in ("asks", "budget", "final", "materials", "operation"))
        )
