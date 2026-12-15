"""Признаки переговоров до и после кандидата. Суммы продавца нужны только для сравнения."""

import re

AMOUNT = re.compile(r"(?:\d|миллион|лям|млн)", re.IGNORECASE)
BUDGET = re.compile(r"бюджет|рассчитыв|рассчитан|располага|какую сумму|по деньгам")
ASK = re.compile(r"сколько|поч[её]м|какая цена|стоить|обойд[её]тся|примерная стоимость")
AGREE = re.compile(
    r"устроит|можете|сможете|реально|подойдет|подойдёт|пойдет|пойдёт|"
    r"договор|возможно|сделаете|возьметесь|согласны"
)
LIMIT = re.compile(
    r"бюджет|макс|потолок|не больше|не более|не выше|не дороже|уложи|"
    r"рассчитыва|пределах|готов заплатить|на руках|могу да[тм]|край"
)
REFUSAL = re.compile(
    r"\bнет\b|не готов|не смо|не полу|мало|низк|дешев|миним|меньше|удач|"
    r"не интере|за такие|ниже|сожален|дороже|не рассм"
)
DETAILS = re.compile(
    r"площадь|ширин|высот|длин[ауые]|размер|человек|кв\.?\s*м|килограмм|"
    r"метр|м²|количест|штук|детал|года|врем[яе]|часов"
)
COMPARISON = re.compile(
    r"наш[её]л|предлагают|другие|просили|платил|отдавал|брал|покупал|"
    r"предложили|раньше|у других|заказал|стоило|дешевле"
)
INCIDENTAL = re.compile(
    r"(?:скидк\w*|скин\w*|сбро[сш]\w*|допла[тч]\w*|доставк\w*|пересылк\w*|"
    r"отправк\w*)\s*(?:в|на|за|стоит|будет|заплачу|готов отдать)?\s*$"
)
RATE = re.compile(
    r"за (?:час|день|метр|смену|выезд|работу|услуг|штуку|км|квадрат|"
    r"вс[её])|в час|под ключ|оплат|запла[чт]|заказ"
)


def seller_context(chat, c, seller_values):
    """Контекст в пределах шести реплик и суммы продавца, записанные цифрами."""
    i = c.message
    before = [j for j in range(max(0, i - 6), i) if chat.messages[j]["side"]]
    after = [
        j
        for j in range(i + 1, min(len(chat.messages), i + 6))
        if chat.messages[j]["side"]
    ]
    prev = " ".join(chat.messages[j]["text"] for j in before[-2:]).lower()
    reply = " ".join(chat.messages[j]["text"] for j in after[:2]).lower()
    text = chat.messages[i]["text"].lower()
    left, right = text[: c.start], text[c.end :]
    nearby = left[-45:] + " " + right[:40]
    prior = [n for j in before for n in seller_values[j]]
    later = [n for j in after for n in seller_values[j]]
    x = c.value or 0
    return {
        "seller_budget": bool(BUDGET.search(prev)),
        "seller_asks": bool(ASK.search(prev)),
        "seller_rejects": bool(REFUSAL.search(reply)),
        "seller_details": bool(DETAILS.search(prev)),
        "seller_reply_price": bool(AMOUNT.search(reply)),
        "seller_prev_price": bool(AMOUNT.search(prev)),
        "seller_repeat": x in prior,
        "seller_repeat_after": x in later,
        "seller_higher": any(x < n < x * 2 for n in prior),
        "seller_lower": any(n < x < n * 2 for n in prior),
        "seller_counters": any(x < n < x * 2 for n in later),
        "request_quote": bool(ASK.search(nearby)),
        "request_deal": bool(AGREE.search(nearby)),
        "limit": bool(LIMIT.search(nearby)),
        "details": bool(DETAILS.search(nearby)),
        "buyer_quote": bool(COMPARISON.search(nearby)),
        "cost": bool(
            INCIDENTAL.search(left)
            or re.match(r"^\s*(?:дешевле|за обмен|за отправку)", right)
        ),
        "service_rate": bool(RATE.search(nearby)),
        "service_form": bool(re.search(r"бюджет|задача составлена|комментарий", text)),
        "service_total": bool(
            re.search(r"за вс[её]|итого|вместе|общая|в сумме|под ключ", nearby)
        ),
        "range_top": bool(re.search(r"\bдо\s*$|\d\s*(?:тыс|[тк])?\s*[-–—]\s*$", left)),
        "direct_offer": bool(
            re.search(r"\b(?:за|предлагаю|предложить|дам|даю)\s*$", left)
        ),
        "cash": bool(re.search("налич|нал\\b|сразу|сегодня|быстро", nearby)),
        "budget_line": bool(BUDGET.search(left[-35:])),
    }


def test(pattern, text):
    return bool(re.search(pattern, text))


def negotiation(chat, c, opts, seller):
    """Ближайшие три реплики и сравнение цен на протяжении всего диалога."""
    i = c.message
    msg = chat.messages[i]["text"].lower().replace("ё", "е")
    left = msg[: c.start]
    right = msg[c.end :]
    near = left[-40:] + " ### " + right[:45]
    previous = (
        " ".join(m["text"] for m in chat.messages[max(0, i - 3) : i] if m["side"])
        .lower()
        .replace("ё", "е")
    )
    reply = (
        " ".join(m["text"] for m in chat.messages[i + 1 : i + 4] if m["side"])
        .lower()
        .replace("ё", "е")
    )
    x = c.value or 0
    prev = [a for pos, values in seller.items() if pos < i for a in values]
    post = [a for pos, values in seller.items() if pos > i for a in values]

    # Число может быть указано в рублях или тысячах
    def equivalent(value):
        return x > 0 and value in (x, x * 1000, x / 1000)

    return {
        "offer_signal": test(
            (
                r"давайте|рассчитыв|рассматр|склоня|могу|могли бы|хочется|хотел|хочу|"
                r"дума[лю]|думал|ориентир|примерно|планир|заинтерес|предлаг|смож|"
                r"возмож|получится|готов"
            ),
            near,
        ),
        "seller_request": test(
            (
                r"сколько.{0,30}(?:предл|готов|хот|даете|ваш|плат)|бюджет|какую сумму|"
                r"рассчит|цену пред|предл[оа]|за какую|ваш[аи].{0,6}цен|какие деньги|"
                r"в какую|по деньгам"
            ),
            previous,
        ),
        "seller_refusal": test(
            (
                r"такие деньги|не (?:готов|интерес|могу|возьм|смогу|получ|готовы|"
                r"соглас|устра)|меньше|миним|низк|за так|найдете|откаж|удач|желаю|"
                r"бесплат|сожал|извин|за эту|сумм|маловато|не реально|навряд|вряд ли|"
                r"не буду|дешев|дороже|ниже|\bнет\b"
            ),
            reply,
        ),
        "seller_reply_cost": test(
            (
                r"стоим|цена|составит|руб|наши|прайс|расчет|занят|приезд|скид|за час|"
                r"зависит|плат|работа|выезд|оплат|часа|метр"
            ),
            reply,
        ),
        "willing": test(
            (
                r"обойт|улож|сдела[те]|смож|выполн|устро|реаль|мож[ен]|пойдет|ок\b|"
                r"давайте|возьм|найд|предлож|соглас|если|сделай|договор|по рукам|"
                r"за вс[её]|за кажд|отдам|готов|работать|подойдет"
            ),
            near,
        ),
        "announced": test(
            (
                r"понимаю|вы пис|на сайте|указа|в объяв|у вас|в авито|на авито|"
                r"я видел|видела|получается|правильно|это |что входит|входит|за что|"
                r"озвуч|вы предл|вы сказ|писали|сказали"
            ),
            near,
        ),
        "competitor": test(
            r"наш[её]л|предлагают|другие|просили|платил|отдавал|брал|покупал|"
            "предложили|раньше|у других|заказал|стоило|дешевле|делали|берут|"
            "нашла|нашли|сделали|езжу|покупала|предлагает|стоят|стоит|просят|плачу",
            near,
        ),
        "budget_offer": test(
            r"бюджет|не более|больше.{0,12}не|макси|готов|планир|"
            "давайте|буду рад|в предел|рассчитыв|только|не дороже|на рук|есть|сразу|"
            "улож|соглас|дорого|денег|ориентир",
            near,
        ),
        "dimension": test(
            (
                r"площадь|высот|длин|ширин|размер|потолк|комнат|объем|глубин|"
                r"количество|диаметр|этаж|вес|время|расстояни|откуда"
            ),
            left[-26:],
        ),
        "is_order": test(r"анкете|комментарий|подробности|ваш заказ|составлена", msg),
        "price_question": test(
            (
                r"стоить|сколько стоит|какая цена|сколько будет|вы берете|"
                r"в какую цену|цена за|уточн|правильно|это цена|какая стоимость|"
                r"подскажите|сколько выйдет"
            ),
            near,
        ),
        "ask_amount": test(
            (
                r"рублей|тыс|₽|предлож|какой бюджет|цена|дорого|по стоимости|хотите|"
                r"готовы|сумм"
            ),
            previous,
        ),
        "response_ask": test(
            "за что|за сколько|сколько|у вас|откуда|когда|какой|уточните|"
            "какая|пришлите|фото|куда|когда",
            reply,
        ),
        "seller_before_match": any(equivalent(a) for a in prev),
        "seller_after_match": any(equivalent(a) for a in post),
        "seller_reply_higher": any(x * 1.03 < a < x * 2.5 for a in post),
        "seller_reply_lower": any(a * 1.03 < x < a * 2.5 for a in post),
        "has_space": bool(re.search(r"\s", c.text)),
        "has_other": test("\\d", near),
        "before_budget": test("бюджет|за услугу", left[-55:]),
        "question_after": test(r"^\s*\?", right),
        "starts_only": test(
            r"^\s*(здравствуй\w*|добрый день|привет|приветствую)?[!\s,.-]*$", left
        ),
        "ends_only": len(right) < 3,
        "buyer_repeated": sum(1 for o in opts if o.text == c.text),
        "hundreds": x >= 100 and x % 100 == 0,
        "num_digits": len(re.findall(r"\d", c.text)),
    }
