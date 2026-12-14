"""Два представления одного фрагмента — контекст для TF-IDF и числовые признаки."""

import math
import re

from .baseline import OFFER, context
from .preprocessing import VERTICALS

LOCAL = {
    "deal": r"договор|давайте|сойд[её]м|устроит|можно|реально|интересн|получится",
    "budget": r"бюджет|макси|рассчитыв|руках|пределах|край|потолок|только",
    "cash": r"налич|\bнал\b|сегодня|сразу|завтра|приед|забр|самовывоз",
    "buy": r"заб[еи]р|возьм|беру|купл|покуп|приобр|сним[уеи]|аренд",
    "sell": r"отда|отд[аеё]те|продад|сдад|продаш|отпуст|сдела[еий]|уступ",
    "suggest": r"предл|рассмотр|рассматр|вариант|соглас|готов|могу|смогу",
    "ask": r"сколько|стоимост|стоит|поч[её]м|расценк|цена|дорог|прайс",
    "other": r"наш[её]л|видел|бра[лв]|покупал|платил|других|уже|продавал",
    "pay": r"заплачу|дам\b|даю\b|оплачу|выйдет|уложи|сможете|потяну",
    "order": r"бюджет|комментарий|подробности|заказ|описание",
}
PATTERNS = {key: re.compile(value) for key, value in LOCAL.items()}


def clean(text):
    return re.sub(r"\d+", "0", " ".join(text.lower().replace("ё", "е").split()))


def features(chat, options):
    messages = chat.messages
    primary = [c for c in options if not c.alternative]
    values = [c.value or 0 for c in primary]
    n = len(primary)
    for c in options:
        i = c.message
        text = messages[i]["text"]
        before = text[: c.start].lower()
        after = text[c.end :].lower()
        prev = messages[i - 1] if i else None
        following = messages[i + 1] if i + 1 < len(messages) else None
        prev_text = clean(prev["text"])[-60:] if prev else ""
        next_text = clean(following["text"])[:70] if following else ""
        left, right = clean(before)[-70:], clean(after)[:70]
        snippet = f"{prev_text} | {left} # {right} | {next_text}"
        value = c.value or 0
        digits = "".join(re.findall(r"\d", c.text))
        flags = context(chat, c)
        flags.update({v: chat.vertical == v for v in VERTICALS})
        for name, pattern in PATTERNS.items():
            flags[name] = bool(pattern.search(left[-35:] + " " + right[:35]))
        flags.update(
            previous_offer=bool(OFFER.search(prev_text)),
            next_offer=bool(OFFER.search(next_text)),
            rejection=bool(
                re.search(r"нет|мал[оа]|не готов|не прод|низк|дешев", next_text)
            ),
            prev_seller=bool(prev and prev["side"]),
            next_seller=bool(following and following["side"]),
            prev_number="0" in prev_text,
            next_number="0" in next_text,
            previous_price=bool(prev and c.text in prev["text"]),
            left_number="0" in left,
            right_number="0" in right,
            starts_offer=bool(re.search(r"\bза\s*$", left)),
            starts_to=bool(re.search(r"\bдо\s*$", left)),
            bad_prefix=bool(re.search(r"\b(на|с|от|в|после|минус)\s*$", left)),
            range_start=bool(re.match(r"^[-–—]?\s*(до |[-–—]\s*)?0", right)),
            letters_touch=before[-1:].isalpha() or after[:1].isalpha(),
            end_question="?" in text,
            alternative=c.alternative,
            words=not digits,
            digits_only=c.text.isdigit(),
            currency=bool(re.search(r"[₽$€]|руб|р\.?$", c.text, re.IGNORECASE)),
            millions=bool(re.search(r"мил|мл|лям", c.text, re.IGNORECASE)),
            decimal="," in c.text or "." in c.text,
            spaced=" " in c.text,
            ends_dot=c.text.endswith("."),
            ndigits=min(len(digits), 10),
            zeroes=min(len(digits) - len(digits.rstrip("0")), 6),
            log_value=math.log10(1 + min(value, 1e12)),
            year=1900 <= value <= 2035,
            round_ten=value % 10 == 0,
            highest=value >= max(values),
            fraction_lower=sum(x < value for x in values) / n,
            candidates=math.log1p(n),
            same_message=math.log1p(sum(x.message == i for x in primary)),
            first=c.message == primary[0].message and c.start == primary[0].start,
            last=c.message == primary[-1].message and c.start == primary[-1].start,
            message_position=i / len(messages),
            chat_length=math.log1p(len(messages)),
            message_length=math.log1p(len(text)),
            position=c.start / len(text),
            left_length=math.log1p(len(left)),
            right_length=math.log1p(len(right)),
        )
        yield snippet, flags
