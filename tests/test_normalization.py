import unittest

from src.normalization import normalize


class NormalizationTests(unittest.TestCase):
    def test_formats(self):
        for text in (
            "15000",
            "15 000",
            "15 000 ₽",
            "15к",
            "15К",
            "15 тыс",
            "15 тысяч",
            "15.000",
            "15 т.р.",
            "15 k",
        ):
            with self.subTest(text=text):
                self.assertEqual(normalize(text), 15000)

    def test_scales(self):
        for text, value in {
            "150тр": 150000,
            "2,8 млн": 2800000,
            "полтора миллиона": 1500000,
            "шесть сотен": 600,
            "12,5к": 12500,
            "2.800.000": 2800000,
            "двадцать пять тысяч": 25000,
            "неизвестно": None,
        }.items():
            with self.subTest(text=text):
                self.assertEqual(normalize(text), value)
