"""Альтернативные границы сумм и контекст цены. Все интервалы полуоткрытые."""

import re
from collections import Counter

from .candidates import Candidate
from .model import Batch
from .normalization import DIGITS, NUMBER_WORD, PRICE, normalize
from .rerank import candidate_features, key
from .services import ASK, BID, DEAL, NEGOTIATE, RATE, clean, topic_labels

UNITS = {
    1: r"рубл[яьеий]+|рублю|рэ|р[.]|руб[.]|рупий|рубликов",
    1000: r"тыс[.]?\s*руб[.]?|тысч?|тысячи|тысяч[аеу]?|т[.]?\s*р[.]?|т[.]|тыщ[аиеу]?|косар(?:ь|я|ей)|кило|штук[аи]?|т[ыи]с(?:яч)?|т[.]?\s*руб[.]?",
    1000000: r"кк|kk|млн[.]?|лям(?:а|ов)?|миллион(?:а|ов)?|млн\s*руб[.]?|мильон(?:а|ов)?|мл[.]?",
}
SUFFIXES = {
    v: re.compile(rf"^[ \u00a0\u202f\t]*(?:{s})(?![а-яёa-z])", re.IGNORECASE)
    for v, s in UNITS.items()
}
WORDS = {
    "полтысячи": 500,
    "полляма": 500000,
    "полмиллиона": 500000,
    "тыщу": 1000,
    "тысячу": 1000,
    "пяти": 5,
    "десяти": 10,
    "двух": 2,
    "трех": 3,
    "четырех": 4,
    "семи": 7,
    "восьми": 8,
    "девяти": 9,
    "двадцати": 20,
    "тридцати": 30,
    "сорока": 40,
    "пятидесяти": 50,
    "сотню": 100,
    "сотка": 100,
    "двушку": 2000,
    "трешку": 3000,
    "пятерку": 5000,
    "десятку": 10000,
}
SPOKEN = re.compile(r"\b(?:" + "|".join(WORDS) + r")\b", re.IGNORECASE)
HALF = re.compile(
    rf"\b({NUMBER_WORD}|\d+)\s+с\s+половиной\s+(тыс\w*|миллион\w*|млн|лям\w*)\b",
    re.IGNORECASE,
)
THOUSANDS = re.compile(
    rf"\b({NUMBER_WORD}|\d+)\s*(?:тысяч[иуа]?|тыщ[аи]?|тыс\.?|[тк])\s+((?:{NUMBER_WORD})(?:\s+{NUMBER_WORD}){{0,2}}|\d{{3}})\b",
    re.IGNORECASE,
)
SEPARATOR = re.compile(r"(?<=\d)\s*(?:до|[-–—])\s*$", re.IGNORECASE)
NEGATION = re.compile(
    r"\b(?:не\s+(?:дам|куплю|готов|согласен|буду|потяну|могу)|дорого|откажусь|не устраивает|не подходит|слишком|дороговато)"
)
ACCEPT = re.compile(
    r"устраива|устроит|соглас|по рукам|беру|забер[уе]|подходит|давайте|подойдет|окей|хорошо|договорил"
)
QUESTION = re.compile(
    r"верно|правильно|это цена|что входит|в объявлен|указано|вы написали|вы говорили|реальная цена|актуальна"
)
PER_UNIT = re.compile(
    r"за (?:один|одн[уа]|штук|кажд|пару|час|кг|шт|метр|м2|км|комплект|единиц|выезд)|по \d+ за|/шт"
)
QUANTITY = re.compile(
    r"\d+\s*(?:шт|метр|м2|кв|кг|час|дн|чел|рейс|этаж|тонн|минут|км|см|месяц)"
)
OPERATION = re.compile(
    r"за (?:монтаж|замен|установ|выезд|демонтаж|сборк|диагност|ремонт|подъем|одну|работу)|отдельно|без работ"
)
DELIVERY = re.compile(r"достав|курьер|отправк|транспортировк|пересыл")


def alternatives(row, opts):
    seen = {key(c) for c in opts}

    def add(i, a, b, value):
        text = row.messages[i]["text"][a:b]
        if (
            (i, a, b) not in seen
            and value
            and text == text.strip()
            and not re.search(r"[\r\n?]", text)
        ):
            seen.add((i, a, b))
            yield Candidate(text, i, a, b, value, True)

    for i, msg in enumerate(row.messages):
        if msg["side"]:
            continue
        raw = msg["text"]
        for pattern in (PRICE, SPOKEN):
            for m in pattern.finditer(raw):
                if pattern is SPOKEN:
                    end = m.end()
                    value = WORDS[m[0].lower().replace("ё", "е")]
                    if value >= 100:
                        yield from add(i, m.start(), end, value)
                else:
                    end = m.end("number")
                    value = normalize(m["number"])
                    if m["currency"] and m["scale"]:
                        stop = m.end("scale")
                        yield from add(
                            i, m.start(), stop, normalize(raw[m.start() : stop])
                        )
                if value:
                    for multiple, unit in SUFFIXES.items():
                        match = unit.match(raw[end:])
                        if match:
                            yield from add(
                                i, m.start(), end + match.end(), value * multiple
                            )
        for m in HALF.finditer(raw):
            value = normalize(m[1])
            if value:
                yield from add(
                    i,
                    m.start(),
                    m.end(),
                    (value + 0.5) * (1000 if m[2].lower().startswith("т") else 1000000),
                )
        for m in THOUSANDS.finditer(raw):
            hi, lo = normalize(m[1]), normalize(m[2])
            if hi and lo and lo < 1000:
                yield from add(i, m.start(), m.end(), hi * 1000 + lo)


def extend(batch):
    """Старые границы сохраняются. Новые получают нули у не нашедших их моделей."""
    choices, flags, contexts = [], [], []
    offset = 0
    for row, opts in zip(batch.chats, batch.choices, strict=True):
        end = offset + len(opts)
        old = batch.flags[offset:end]
        extra = list(alternatives(row, opts))
        if not extra:
            choices.append(opts)
            flags.extend(old)
            contexts.extend(batch.snippets[offset:end])
        else:
            primary = [c for c, f in zip(opts, old) if not f["outside_regex"]]
            spans = {c: f["crf"] for c, f in zip(opts, old) if f["crf"] > 0}
            spans.update(dict.fromkeys(extra, 0.0))
            group = []
            for c, f, d in candidate_features(
                row, primary, [f["lr"] for f in old], [f["cb"] for f in old], spans
            ):
                group.append(c)
                flags.append(f)
                contexts.append(d)
            choices.append(group)
        offset = end
    return Batch(batch.chats, choices, contexts, flags)


def signals(text):
    text = clean(text)
    return {
        **topic_labels(text),
        "asks": bool(ASK.search(text)),
        "wants": bool(BID.search(text)),
        "agreement": bool(ACCEPT.search(text)),
        "declines": bool(NEGATION.search(text)),
        "counter": bool(NEGOTIATE.search(text)),
        "clarification": bool(QUESTION.search(text)),
        "unit_rate": bool(RATE.search(text) or PER_UNIT.search(text)),
        "operation": bool(OPERATION.search(text)),
        "quantity": bool(QUANTITY.search(text)),
        "delivery": bool(DELIVERY.search(text)),
        "deal": bool(DEAL.search(text)),
    }


def inferred(c, references):
    """Сравниваем краткую ставку с порядком сумм в диалоге, не меняя её текст."""
    x = c.value or 0
    if x and x < 1000 and re.fullmatch(DIGITS, c.text):
        for factor in (1000, 1000000):
            if any(0.6 * n <= x * factor <= 1.2 * n for n in references):
                return x * factor
    return x


def richer_features(batch):
    features = []
    offset = 0
    for row, opts in zip(batch.chats, batch.choices, strict=True):
        base = batch.flags[offset : offset + len(opts)]
        context = batch.snippets[offset : offset + len(opts)]
        offset += len(opts)
        if not opts:
            continue
        messages = row.messages
        seller = [normalize(m[0]) for t in row.texts(True) for m in PRICE.finditer(t)]
        reference = [
            x
            for x in seller + [c.value for c in opts if not c.alternative]
            if x and 1000 <= x < 1e9
        ]
        amount = [inferred(c, reference) for c in opts]
        first = Counter(c.message for c in opts if not c.alternative)
        for j, (c, f, ctx) in enumerate(zip(opts, base, context, strict=True)):
            i = c.message
            text = messages[i]["text"]
            before, after = text[: c.start], text[c.end :]
            near = before[-65:] + " _ " + after[:65]
            prev = " ".join(
                m["text"] for m in messages[max(0, i - 3) : i] if m["side"]
            )[-135:]
            reply = " ".join(m["text"] for m in messages[i + 1 : i + 4] if m["side"])[
                :135
            ]
            other = [
                k
                for k, o in enumerate(opts)
                if o.message != i or o.end <= c.start or c.end <= o.start
            ]
            x = amount[j]
            same = [
                a for a, o in zip(base, opts) if o.message == i and o.start == c.start
            ]
            features.append(
                {
                    **f,
                    **ctx,
                    **{"near_" + k: v for k, v in signals(near).items()},
                    "prior_question": bool(ASK.search(clean(prev))),
                    "prior_negotiation": bool(NEGOTIATE.search(clean(prev))),
                    "reply_cost": bool(NEGOTIATE.search(clean(reply))),
                    "reply_accept": bool(ACCEPT.search(clean(reply))),
                    "reply_denial": bool(NEGATION.search(clean(reply))),
                    "short_scale": x != (c.value or 0),
                    "near_high": sum(x < amount[k] <= 2 * x for k in other),
                    "near_low": sum(x / 2 <= amount[k] < x for k in other),
                    "order": j / len(opts),
                    "higher_later": max(
                        [
                            base[k]["avg"]
                            for k in other
                            if x < amount[k] <= 2 * x and k > j
                        ],
                        default=0,
                    ),
                    "higher_prior": max(
                        [
                            base[k]["avg"]
                            for k in other
                            if x < amount[k] <= 2 * x and k < j
                        ],
                        default=0,
                    ),
                    "repeated_value": sum(amount[k] == x for k in other),
                    "range_upper": bool(SEPARATOR.search(before)),
                    "range_lower": bool(
                        re.match(r"^\s*(?:до|[-–—])\s*\d", after, re.IGNORECASE)
                    ),
                    "price_count": first[i],
                    "length": len(c.text),
                    "start_crf": max(a["crf"] for a in same),
                    "crf_boundary_gap": max(a["crf"] for a in same) - f["crf"],
                    "unseen": f["outside_regex"] and not f["crf"],
                }
            )
    return features
