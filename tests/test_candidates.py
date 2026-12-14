import unittest

from src.baseline import predict
from src.candidates import extract
from src.preprocessing import NONE, Chat


def dialogue(*texts):
    return Chat(
        "001",
        "Goods",
        [{"text": text, "side": i % 2 == 1} for i, text in enumerate(texts)],
    )


class CandidateTests(unittest.TestCase):
    def test_original_and_role(self):
        chat = dialogue("За 12,5к заберу?", "Хочу 20к", "Тогда за 13  000 ₽?")
        options = extract(chat)
        for c in options:
            msg = chat.messages[c.message]
            self.assertFalse(msg["side"])
            self.assertEqual(msg["text"][c.start : c.end], c.text)
        self.assertEqual(predict(chat, options), "13  000 ₽")

    def test_baseline(self):
        for text, expected in {
            "За 12,5к заберу": "12,5к",
            "Ну максимум 13 тысяч": "13 тысяч",
            "У меня бюджет от 10 до 15 тыс": "15 тыс",
            "Готов купить за шесть сотен": "шесть сотен",
            "За 150тр?": "150тр",
            "Готов за 10К, максимум 12К": "12К",
        }.items():
            with self.subTest(text=text):
                row = dialogue(text)
                self.assertEqual(predict(row, extract(row)), expected)

    def test_non_prices(self):
        for text in (
            "Скинете 2000 рублей?",
            "Обмен с доплатой 3000?",
            "Доставка за 500",
            "Готов 12.02.2026",
            "Куплю 2 шт",
            "Размер 44?",
            "Скидка до 2000",
            "Готов за 2х3",
            "Готов забрать в 12:45",
            "Позвоните +7 900 000 00 00",
        ):
            with self.subTest(text=text):
                row = dialogue(text, "Предлагаю за 50 тысяч")
                self.assertEqual(predict(row, extract(row)), NONE)
