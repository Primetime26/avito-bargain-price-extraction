"""Локальные признаки переговоров об услугах. В ответ попадают только реплики покупателя."""

import re

from .normalization import PRICE, normalize

TOPICS = {
    "budget": (
        r"бюджет|рассчитыва|ориентирую|рассчитан|потолок|лимит|располагаю|"
        r"в пределах|уложи|не более|не больше|максимум"
    ),
    "labor": r"работ[ауыойе]|услуг|монтаж|демонтаж|установк|ремонт|за труд|выезд|заказ|уборк|под ключ",
    "hourly": (
        r"почасов|за час|в час|час работы|час опла|за \d+ час|\bчас\b|"
        r"\bчаса\b|\bчасов\b|/ч\b|ч/|нормо.?час"
    ),
    "materials": (
        r"материал|расходник|запчаст|детал[иейья]|комплектующ|закуп|с запчаст|"
        r"стоимость зап"
    ),
    "final": (
        r"за вс[ею]|всего|итого|окончател|в сумме|вместе|целиком|под ключ|"
        r"общая (?:цена|сумма|стоимость)|со всем|договорим|выйдет|по рукам|"
        r"сойдем|сойд[её]м"
    ),
}
TOPICS = {k: re.compile(v) for k, v in TOPICS.items()}
BID = re.compile(
    r"предлага|могу (?:дать|предл|заплат|оплат)|заплачу|готов\w* (?:дать|"
    r"предл|оплат|заплат)|\bдам\b|давайте|рассмотр|рассматр|хотел|планир|"
    r"даю\b|ориентир|цена моя|моя цена|хочется|заберу|заказал бы|хотелось"
)
DEAL = re.compile(
    r"можно|можете|смож|реально|возможно|возьмет|сдела|устроит|подойдет|"
    r"пойдет|ок\b|потян|возьме|получится|соглас|догово|нормальн|если|"
    r"по рукам|выйдет"
)
ASK = re.compile(
    r"сколько|почем|как[аоу]я?\s+(?:цена|сумм|стоимост)|подскажите|"
    r"сориентируйте|скажите|по цене|уточн|правильно|какие цены|"
    r"скольк[оа] стоит|от чего|что входит"
)
RATE = re.compile(
    r"\bза (?:день|месяц|смену|сутки|выезд|м[е²2]|кв|км|шт|штук|человек|"
    r"заказ|рейс)|\bв (?:день|месяц|сутки)|за кажд|/(?:день|смену|км|м2|"
    r"шт)"
)
COMPETITOR = re.compile(
    r"други[хем]|уже|раньше|было|предлагали|предложили|сделали|платил|"
    r"отдал|прошлый|обычно|нашел|нашла|нашли|делал|делали|у вас напис|"
    r"объявлени|написано|на сайте|брали|просят|плачу|стоит|предлагают|"
    r"ездил|берут"
)
NEGOTIATE = re.compile(
    r"дорого|дешев|дешевле|малова|\bмало\b|торг|скид|скину|уступ|денег|"
    r"дороговато|дороже|сниз|не потяну|сбро|по цене|невыгодно|"
    r"большая сумма"
)
REQUEST = re.compile(
    r"бюджет|какую сумму|сколько.{0,30}(?:предл|готов|хот|даете|ваш|плат|"
    r"дадите|можете)|вы (?:дадите|даете|предлага)|на (?:что|"
    r"сколько) рассчитыв|ваш[аи]\s+(?:цен|сумм|предлож)|какие деньги|"
    r"в какую сумму|рассчитываете|в какую цену|сколько хотите|"
    r"ваше предложение"
)
REJECT = re.compile(
    r"\bнет\b|не (?:поеду|выйдет|интерес|получ|готов|смогу|могу|беру|"
    r"возьм|бронир|работа|делаю|соглас|рассматр|устро|реаль|выгод)|откаж|"
    r"удач|мало|низк|бесплат|желаю|за такие|за такую|за эту|таких цен|"
    r"дороже|дешев|ниже|меньше|миним|никак|отказ|не актуаль|повезет|"
    r"других|такую сумму|не быва|извините|наряд"
)
QUOTE = re.compile(
    r"руб|стоимость|стоит|цена|выезд|обойдется|составит|прайс|расчет|"
    r"за час|оплата|по цене|тариф|работа|метр"
)
DETAILS = re.compile(
    r"где|когда|адрес|пришлите|фото|какой|уточн|что именно|какая|размер|"
    r"площадь|сколько|куда|откуда|когда|дата|какое время|номер|телефон|"
    r"пишите|звоните"
)
MEASURE = re.compile(
    r"^\s*(?:кг|мм|м\w*|шт|лет|год|час|мин|дн|руб\w*\s+за|кв|км|чел|точк|"
    r"этаж|штук|тонн|см|рейс|месяц|%|[:хx×]\s*\d)"
)
CLOSING = re.compile(
    r"благодар|спасибо|понял|поняла|хорошо|подумаю|ясно|окей|дорого|перезвоню"
)


def clean(text):
    return " ".join(text.lower().replace("ё", "е").split())


def topic_labels(text):
    text = clean(text)
    return {k: bool(p.search(text)) for k, p in TOPICS.items()}


def amounts(text):
    for m in PRICE.finditer(text):
        value = normalize(m[0])
        if value and value > 0:
            yield value


def features_for_chat(row, options):
    messages = row.messages
    texts = [clean(m["text"]) for m in messages]
    values = [list(amounts(t)) for t in texts]
    for c in options:
        pos = c.message
        raw = messages[pos]["text"]
        left, right = clean(raw[: c.start]), clean(raw[c.end :])
        near = left[-65:] + " _ " + right[:65]
        prev = [j for j in range(pos) if messages[j]["side"]]
        post = [j for j in range(pos + 1, len(messages)) if messages[j]["side"]]
        earlier = [j for j in range(pos) if not messages[j]["side"]]
        later = [j for j in range(pos + 1, len(messages)) if not messages[j]["side"]]

        def join(indices):
            return " ".join(texts[j] for j in indices)

        before = join(prev[-2:])[-280:]
        reply = join(post[:2])[:280]
        prior = join(earlier[-2:])[-200:]
        following = join(later[:2])[:200]
        around = prior + " | " + near + " | " + following
        x = c.value or 0

        def compare(indices, x):
            other = [n for j in indices for n in values[j] if n >= 10]
            return (
                any(x == n or x == n * 1000 or x * 1000 == n for n in other),
                any(x < n <= x * 3 for n in other),
                any(x / 3 <= n < x for n in other),
            )

        seen, expensive, cheap = compare(prev[-2:], x)
        repeats, raises, cuts = compare(post[:2], x)
        opened = bool(REQUEST.search(before))
        refusal = bool(REJECT.search(reply))
        bid = bool(BID.search(near))
        budget = bool(TOPICS["budget"].search(near))
        seller_quote = bool(QUOTE.search(before))
        asks = bool(ASK.search(near))
        yield {
            **{"topic_" + k: v for k, v in topic_labels(near).items()},
            **{"surround_" + k: v for k, v in topic_labels(around).items()},
            "rate_unit": bool(RATE.search(near)),
            "form_budget": bool(
                re.search(
                    r"бюджет(?: на услугу)?\s*[:—-]?\s*(?:от|до)?\s*$", left[-40:]
                )
            ),
            "budget_pre": bool(TOPICS["budget"].search(left[-30:])),
            "bid": bid,
            "before_bid": bool(BID.search(left[-35:])),
            "reply_deal": bool(DEAL.search(right[:35])),
            "ask": asks,
            "ask_seller_quote": asks and seen,
            "offer_suggestion": bool(DEAL.search(near)),
            "other_bid": bool(COMPETITOR.search(near)),
            "explicit_refusal": refusal,
            "budget_request": opened,
            "reply_start_no": bool(
                re.match(
                    r"^(нет|за такую|не |боюсь|извин|к сожалению|откаж|увы|дорого)",
                    reply,
                )
            ),
            "mentions_price": seller_quote,
            "response_price": bool(QUOTE.search(reply)),
            "negotiates": bool(NEGOTIATE.search(near)),
            "early_negotiation": bool(NEGOTIATE.search(prior)),
            "early_bid": bool(BID.search(prior)),
            "later_bid": bool(BID.search(following)),
            "after_thanks": bool(CLOSING.search(following)),
            "mentions_reduction": bool(NEGOTIATE.search(reply)),
            "response_specs": bool(DETAILS.search(reply)),
            "response_counter": bool(REQUEST.search(reply)),
            "response_quantity": bool(DETAILS.search(before)),
            "seller_up": raises,
            "seller_down": cuts,
            "seller_matches": repeats,
            "answered": opened and not asks,
            "new_amount": not seen and (expensive or cheap),
            "repeated_quote": seen and seller_quote,
            "both_mentions": seen and repeats,
            "close_raise": expensive and raises,
            "prior_amt": any(values[j] for j in prev[-2:]),
            "after_amt": any(values[j] for j in post[:2]),
            "asked_for_budget": opened and not budget,
            "buyer_final": not later,
            "response_question": "?" in reply,
            "buyer_asks_later": "?" in following,
            "seller_history_size": len(prev),
            "buyer_history_size": len(earlier),
            "next_messages": len(later) + len(post),
            "prior_offer_count": sum(len(values[j]) for j in earlier),
            "later_offer_count": sum(len(values[j]) for j in later),
            "near_unit": bool(MEASURE.search(right)),
            "left_words": len(left.split()),
            "right_words": len(right.split()),
            "reply_words": len(reply.split()),
            "prior_words": len(before.split()),
            "has_thanks": bool(CLOSING.search(near)),
            "short_question": len(near) < 25 and "?" in right,
            "simple_digits": c.text.isdecimal() and x >= 100,
            "small_money": 0 < x < 100,
            "round_money": x >= 50 and x % 50 == 0,
            "multi_number": sum(t.isdigit() for t in near),
        }


def service_features(batch):
    return [
        f
        for row, opts in zip(batch.chats, batch.choices)
        for f in features_for_chat(row, opts)
    ]
