import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.predict import write_answer
from src.preprocessing import NONE, Chat
from src.validate import validate


class AnswerTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "answer.csv"
        self.rows = [
            Chat("0001", "Goods", [{"text": "За 12,5к?", "side": False}]),
            Chat("0002", "Realty", [{"text": "За 10", "side": True}]),
        ]

    def test_roundtrip(self):
        write_answer(self.path, self.rows, ["12,5к", NONE])
        self.assertIn('0001,"12,5к"', self.path.read_text(encoding="utf-8"))
        self.assertEqual(validate(self.path, self.rows, 2)["prices"], 1)

    def test_invalid(self):
        for body in (
            "0001,NONE\n0002,10",
            "0001,NONE\n0001,NONE",
            "0001,NONE",
            "1,NONE\n0002,NONE",
            "0001,12,5к\n0002,NONE",
            "0001,\n0002,NONE",
            "0001,none\n0002,NONE",
            '0001,"12,5К"\n0002,NONE',
        ):
            self.path.write_text("chat_id,target_price\n" + body, encoding="utf-8")
            with self.subTest(body=body), self.assertRaises(ValueError):
                validate(self.path, self.rows, 2)
