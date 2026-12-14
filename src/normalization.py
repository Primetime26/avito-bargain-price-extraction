"""Приближённый разбор суммы для сравнения. Сам ответ берём срезом строки."""

import re

WORDS = {
    "ноль": 0,
    "один": 1,
    "одна": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "полтора": 1.5,
    "полторы": 1.5,
    "сотку": 100,
    "полтинник": 50,
    "полмиллиона": 500000,
    "трехсот": 300,
    "трёхсот": 300,
}
MILLION = r"миллион(?:а|ов)?|мил+ион|лям(?:а|ов)?|млн|мил|мл|м"
THOUSAND = r"тысяч(?:а|и|у)?|тыщ(?:а|и|у)?|тыс|[тkк]"
HUNDRED = r"сотен|сотни|сотня"
SCALE = rf"(?:{MILLION}|{THOUSAND}|{HUNDRED})"
CURRENCY = r"(?:рублей|рубля|рубль|руб|р|доллар(?:а|ов)?|евро|[₽$€])"
SPACE = r"[ \t\xa0\u202f]"
DIGITS = rf"\d+(?:(?:{SPACE}+|[.’',])\d{{3}}(?!\d))*(?:[.,]\d+)?"
NUMBER_WORD = r"(?:" + "|".join(sorted(WORDS, key=len, reverse=True)) + ")"
NUMBER = rf"(?:{DIGITS}|\b{NUMBER_WORD}(?:{SPACE}+{NUMBER_WORD}){{0,2}}\b)"
BARE_SCALE = r"\b(?:тысяч[ауи]?|тыщ[ауи]?|миллион(?:а|ов)?|лям(?:а|ов)?)\b"
PRICE = re.compile(
    rf"(?P<number>{NUMBER}|{BARE_SCALE})"
    rf"(?P<scale>{SPACE}*(?:{SCALE})(?![а-яёa-z])|{SPACE}*т(?=р\b))?"
    rf"(?P<currency>(?:\.?(?:{SPACE})*){CURRENCY}(?![а-яёa-z]))?",
    re.IGNORECASE,
)


def numeric_value(number):
    if not number[0].isdigit():
        if re.fullmatch(BARE_SCALE, number):
            return 1000 if number.startswith("т") else 1_000_000
        return sum(WORDS[word] for word in number.split())
    compact = re.sub(r"[\s’']", "", number).replace(",", ".")
    parts = compact.split(".")
    if len(parts) == 1 or len(parts[-1]) == 3:
        return float("".join(parts))
    return float("".join(parts[:-1]) + "." + parts[-1])


def normalize(text):
    match = PRICE.fullmatch(text.lower().strip().rstrip("."))
    if not match:
        return None
    scale = (match["scale"] or "").strip()
    value = numeric_value(match["number"])
    if re.fullmatch(MILLION, scale):
        return value * 1_000_000
    if re.fullmatch(THOUSAND, scale):
        return value * 1000
    if re.fullmatch(HUNDRED, scale):
        return value * 100
    return value
