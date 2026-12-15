import csv
import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.ensemble import CRF_PATH, MODEL_PATH
from src.predict import predict_v1
from src.preprocessing import NONE, Chat, load


class PipelineTests(unittest.TestCase):
    def test_csv_preserves_id_and_spaces(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "data.zip"
            raw = StringIO()
            writer = csv.writer(raw)
            writer.writerow(["chat_id", "vertical", "payload"])
            messages = [{"side": False, "text": " За 12,5к? "}]
            writer.writerow(["000123", "Goods", json.dumps(messages)])
            with ZipFile(archive, "w") as data:
                data.writestr("test.csv", raw.getvalue())
            (row,) = load("test", archive)
            self.assertEqual(row.chat_id, "000123")
            self.assertEqual(row.messages, messages)
            self.assertIsNone(row.target)

    @unittest.skipUnless(
        MODEL_PATH.exists() and CRF_PATH.exists(),
        "Сначала выполните python -m src.train --v1",
    )
    def test_trained_ensemble(self):
        examples = {
            "За 12,5к заберу": "12,5к",
            "Ну максимум 13 тысяч": "13 тысяч",
            "Скинете 2000 рублей?": NONE,
            "Скинете до 2000?": "2000",
            "У меня бюджет от 10 до 15 тыс": "15 тыс",
            "Готов купить за шесть сотен": "шесть сотен",
            "Доставка за 500?": NONE,
            "Обмен с доплатой 2000 рублей?": NONE,
        }
        chats = [
            Chat(str(i), "Goods", [{"text": t, "side": False}])
            for i, t in enumerate(examples)
        ]
        self.assertEqual(predict_v1(chats), list(examples.values()))
