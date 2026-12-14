"""Детерминированный отбор кандидатов по контексту."""

import re

from .preprocessing import NONE

OFFER = re.compile(
    r"заб[еи]р|возьм|купл|готов|предл[оа]|бюджет|макси|устроит|"
    r"отда(дите|шь|ете)|продад|соглас|рассмотр|приобр|да[мю]\b|беру|"
    r"уступите за|хватит|рассчитыва|расчет|в наличии есть"
)
PREFIX = re.compile(r"\b(?:за|до|по|макс|дам|даю|есть|в пределах|бюджет)\s*[:\-]?\s*$")
DISCOUNT = re.compile(r"скид|скин|сбро[сш]|торг|уступ|дешевле|минус|убав|подвин")
SHIPPING = re.compile(r"достав|пересыл|отправк|курьер")
EXCHANGE = re.compile(r"доплат|обмен|меняю")
UNIT = re.compile(
    r"^\s*(?:%|[:хx×]\s*\d|шт|штук\w*|пар[ыау]?|лет|год\w*|г|дн\w*|день|"
    r"час\w*|мин\w*|кг|км|мм|см|м2|м²|кв|размер\w*|шт\w*|чел\w*|"
    r"этаж\w*|комн\w*|л|гб|gb|ватт|мест\w*|месяц\w*|раз[а]?|январ\w*|"
    r"феврал\w*|март\w*|апрел\w*|ма[яй]|ию[нл]\w*|август\w*|"
    r"сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)\b|^\s*%"
)
CONTACT = re.compile(
    r"\d+\s*[xх×]\s*\d+|(?<!\d)(?:\+?[78][ ()-]*)?(?:\d[ ()-]*){9}\d(?!\d)|"
    r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b|\b\d{1,2}:\d{2}\b"
)


def context(chat, c):
    text = chat.messages[c.message]["text"].lower()
    left = text[: c.start]
    right = text[c.end :]
    window = left[-45:] + " " + right[:35]
    contact = any(
        m.start() < c.end and c.start < m.end() for m in CONTACT.finditer(text)
    )
    return {
        "offer": bool(OFFER.search(window)),
        "prefix": bool(PREFIX.search(left)),
        "discount": bool(DISCOUNT.search(window)),
        "shipping": bool(SHIPPING.search(window)),
        "exchange": bool(EXCHANGE.search(window)),
        "unit": bool(UNIT.search(right)) or bool(re.search(r"размер\w*\s*$", left)),
        "contact": contact,
        "extra_cost": bool(
            re.search(
                r"(?:скидк|доставк|доплат|пересылк)\w*\s*(?:за|до|в|на)?\s*$", left
            )
            or re.match(r"^\s*(?:за достав|доплат|скидк)", right)
        ),
        "money": bool(
            re.search(r"[₽$€]|тыс|руб|млн|миллион|лям|\d[ткрk]", c.text, re.IGNORECASE)
        ),
        "standalone": text.strip(" ?!.\n") == c.text.lower(),
        "question": "?" in right[:6],
        "range": bool(re.search(r"\d\s*(?:[-–—]|до)\s*$", left)),
    }


def acceptable(chat, c):
    if c.alternative or not c.value or c.value >= 1e9:
        return False
    f = context(chat, c)
    if f["unit"] or f["contact"] or f["extra_cost"]:
        return False
    if (f["discount"] or f["shipping"] or f["exchange"]) and not f["prefix"]:
        return False
    if f["offer"] or f["prefix"] or f["range"] or f["money"]:
        return True
    minimum = {"Goods": 10, "Transport": 30, "Services": 100, "Realty": 5}
    return (f["standalone"] or f["question"]) and c.value >= minimum[chat.vertical]


def predict(chat, candidates):
    valid = [c for c in candidates if acceptable(chat, c)]
    if not valid:
        return NONE
    return max(valid, key=lambda c: (c.value, c.message, c.start)).text
