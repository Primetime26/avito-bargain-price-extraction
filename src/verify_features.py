"""Проверяем конкретный срез сообщения покупателя. Признаки не используют target."""

import re
from dataclasses import dataclass

import numpy as np

from .candidates import Candidate
from .expanded import ACCEPT, NEGATION, QUESTION
from .preprocessing import NONE, VERTICALS
from .services import (
    ASK,
    BID,
    QUOTE,
    REJECT,
    REQUEST,
    TOPICS,
    amounts,
    clean,
    features_for_chat,
)

CITATION = re.compile(
    r"объявлен|вы (?:напис|сказ|указ|говорил|назвал)|у вас|прайс|на сайте|"
    r"наш[её]л|предлагал|делали за|купил|платил|в прошл|другие|у других|вчера"
)
PROPOSE = re.compile(
    r"я (?:дам|могу|беру)|предлагаю|заказал бы|взял бы|забрал бы|мой вариант|"
    r"готов\w* (?:за|дать|платить|оплат|купить)|заплачу|потяну|заберу|давайте|"
    r"соглас\w* (?:за|на)|возьму|беру за|мое предложение|располагаю"
)
CHECK = re.compile(
    r"подтверд|это (?:цена|стоимость)|вы имели|за что|верно|правильно|"
    r"указан|входит|условия|актуальн|это с |это за|получается|в смысле"
)
COUNTER = re.compile(
    r"за \S{0,8}\s*(?:отдад|продад|сделае|возьме|можно)|"
    r"устроит|уступите до|если за|пойдет|сойдемся|реально за|договоримся"
)
TOTAL = re.compile(r"итого|за вс[ею]|вместе|в сумме|окончательн|под ключ|со всем")
NON_PRICE = re.compile(
    r"^\s*(?:м²|м2|(?:чел|шт|час[аов]*|км|кг|метр\w*|дн\w*|минут\w*|"
    r"квадрат\w*|точек|рейс\w*|года?|лет|см|этаж\w*)\b|%|[:хx×]\s*\d)"
)
DIGITS = re.compile(r"\d+")


@dataclass
class Leader:
    span: Candidate | None
    score: float
    confidence: dict
    context: dict
    text: str

    @property
    def answer(self):
        return self.span.text if self.span is not None else NONE


def agreement(options, flags, scores, other, j, vertical):
    c = options[j]
    rivals = [k for k, x in enumerate(options) if x.text != c.text]
    distinct = [
        k
        for k in rivals
        if options[k].message != c.message
        or options[k].end <= c.start
        or options[k].start >= c.end
    ]
    top = scores[j]
    next_score = max((scores[k] for k in rivals), default=0)
    stats = {
        **{v: vertical == v for v in VERTICALS},
        "leader": top,
        "second": next_score,
        "margin_text": top - next_score,
        "margin_amount": top - max((scores[k] for k in distinct), default=0),
        "rivals": len(distinct),
        "other_support": other[j],
        "other_max": max(other),
        "other_same_text": c.text == options[int(np.argmax(other))].text,
        "other_margin": other[j] - max((other[k] for k in rivals), default=0),
        "n_competitors": sum(scores[k] >= 0.1 for k in distinct),
    }
    votes = []
    values = []
    for model in ("lr", "cb", "crf"):
        s = flags[j][model]
        competitor = max((flags[k][model] for k in rivals), default=0)
        stats[model] = s
        stats[model + "_margin"] = s - competitor
        votes.append(s > 0 and s >= competitor)
        values.append(s)
    stats.update(
        votes=sum(votes),
        spread=max(values) - min(values),
        minimum=min(values),
        average=sum(values) / 3,
    )
    return stats


def role_features(row, c, f, dialogue):
    """Разные роли могут сочетаться. Вопрос сам по себе не запрещает ставку."""
    i = c.message
    text = row.messages[i]["text"]
    left = clean(text[: c.start])
    right = clean(text[c.end :])
    clause = re.split(r"[.!?;\n]", left)[-1] + " @ " + re.split(r"[.!?;\n]", right)[0]
    quote = bool(CITATION.search(clause) or QUESTION.search(clause))
    propose = bool(PROPOSE.search(clause) or BID.search(clause))
    accept = bool(ACCEPT.search(clause)) and not NEGATION.search(clause)
    budget = bool(TOPICS["budget"].search(clause))
    question = bool(ASK.search(clause) or CHECK.search(clause))
    echo = dialogue["seller_before_match"]
    extra = next(features_for_chat(row, [c]))
    signals = {
        "seller_echo": echo,
        "foreign_quote": quote,
        "quote_query": question,
        "request_only": question and not (propose or budget or accept),
        "echo_without_bid": echo and not (propose or budget or accept),
        "counter_bid": bool(COUNTER.search(clause))
        or (dialogue["seller_higher"] and (propose or f["prefix"])),
        "own_bid": propose,
        "own_budget": budget,
        "acceptance": accept,
        "denial": bool(NEGATION.search(clause)),
        "total": bool(TOTAL.search(clause)),
        "discount": f["discount"],
        "materials": bool(TOPICS["materials"].search(clause)),
        "exchange": f["exchange"],
        "delivery": f["shipping"],
        "non_price": bool(
            f["unit"]
            or f["contact"]
            or dialogue["dimension"]
            or NON_PRICE.search(right)
        ),
        "quote_and_accept": (quote or echo) and accept,
    }
    # Отдельно сопоставляем всю историю обеих сторон до и после указанной суммы.
    for seller in (True, False):
        for earlier in (True, False):
            indices = range(i) if earlier else range(i + 1, len(row.messages))
            lines = [
                clean(row.messages[k]["text"])
                for k in indices
                if row.messages[k]["side"] == seller
            ]
            combined = " ".join(lines)
            prefix = ("seller" if seller else "buyer") + (
                "_before_" if earlier else "_after_"
            )
            for name, pattern in {
                "accept": ACCEPT,
                "reject": REJECT,
                "budget_request": REQUEST,
                "bid": PROPOSE,
                "quote": QUOTE,
                "query": ASK,
            }.items():
                signals[prefix + name] = bool(pattern.search(combined))
            values = [n for line in lines for n in amounts(line)]
            signals[prefix + "count"] = len(values)
            x = c.value or 0
            signals[prefix + "same"] = any(
                x > 0 and n in (x, x * 1000, x / 1000) for n in values
            )
    return {
        **{
            k: f[k]
            for k in (
                "money",
                "currency",
                "alternative",
                "standalone",
                "log_value",
                "prefix",
                "question",
                "position",
                "is_word",
                "offer",
                "outside_regex",
                "len_chat",
            )
        },
        **dialogue,
        **{"local_" + k: v for k, v in extra.items()},
        **signals,
    }


def marked_text(row, c):
    """Выделяем позицию лидера и обозначаем автора каждого сообщения до TF-IDF."""
    pieces = []
    for i, message in enumerate(row.messages):
        text = message["text"]
        if i == c.message:
            text = text[: c.start] + " кандидат " + text[c.end :]
        side = "продавец" if message["side"] else "покупатель"
        zone = "до" if i < c.message else "после" if i > c.message else "здесь"
        words = DIGITS.sub("0", clean(text)).split()
        pieces.append(" ".join(f"{side}_{zone}_{w}" for w in words))
    return " ".join(pieces)


def examples(batch, scores):
    result = {name: [] for name in scores}
    offset = 0
    for row, options in zip(batch.chats, batch.choices, strict=True):
        end = offset + len(options)
        flags = batch.flags[offset:end]
        info = {}
        for base, other in (("v2", "context"), ("context", "v2")):
            local = scores[base][offset:end]
            if not options:
                result[base].append(Leader(None, 0, {}, {}, ""))
                continue
            j = int(np.argmax(local))
            c = options[j]
            if j not in info:
                features = role_features(row, c, flags[j], batch.snippets[offset + j])
                info[j] = (features, marked_text(row, c))
            stats = agreement(
                options, flags, local, scores[other][offset:end], j, row.vertical
            )
            result[base].append(Leader(c, float(local[j]), stats, *info[j]))
        offset = end
    if any(offset != len(v) for v in scores.values()):
        raise ValueError("Число оценок не совпало с количеством кандидатов")
    return result


def build_features(i, j=None):
    """Пары (i, j) соответствуют прогнозам на j без внешней части i."""
    import joblib

    from .verify_oof import STORE, inner, outer

    path = STORE / (f"outer_{i}.joblib" if j is None else f"nested_{i}_{j}.joblib")
    if path.exists():
        return joblib.load(path)
    batch, scores = outer(i) if j is None else inner(i, j)
    pairs = batch.chats, examples(batch, scores)
    joblib.dump(pairs, path, compress=2)
    return pairs


def runners_up(options, scores):
    """Не дублируем лидера и повторные упоминания одной и той же строки."""
    seen = set()
    for j in sorted(range(len(options)), key=scores.__getitem__, reverse=True):
        text = options[j].text
        if scores[j] <= 0 or text in seen:
            continue
        seen.add(text)
        if len(seen) > 1:
            yield j
        if len(seen) == 3:
            break


def alternatives(batch, scores):
    """Индексы диалогов и признаки второго и третьего фрагментов."""
    offset = 0
    for i, (row, opts) in enumerate(zip(batch.chats, batch.choices, strict=True)):
        end = offset + len(opts)
        local = scores["context"][offset:end]
        flags = batch.flags[offset:end]
        for j in runners_up(opts, local):
            c = opts[j]
            stats = agreement(
                opts, flags, local, scores["v2"][offset:end], j, row.vertical
            )
            features = role_features(row, c, flags[j], batch.snippets[offset + j])
            yield i, Leader(c, float(local[j]), stats, features, marked_text(row, c))
        offset = end
