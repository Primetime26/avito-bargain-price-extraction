"""Проверка структуры файла и происхождения каждой непустой цены."""

import argparse
import csv
from pathlib import Path
from zipfile import BadZipFile

from .preprocessing import NONE, ROOT, load, load_test_csv

ANSWER = ROOT / "outputs" / "answer.csv"
INDIVIDUAL_ANSWER = ANSWER.with_name("answer_individual.csv")
FINAL_VERSION = 4
ARCHIVE_SIZE = 3349
HEADER = ["chat_id", "target_price"]


def check_ids(chats, expected_size):
    lookup = {r.chat_id: r for r in chats}
    if not chats or len(chats) != expected_size:
        raise ValueError(f"Неверное количество диалогов в test: {len(chats)}")
    if len(lookup) != len(chats) or any(not key.strip() for key in lookup):
        raise ValueError("Пустой или повторяющийся chat_id в test")
    return lookup


def parse_test_args(parser, argv):
    """Общие аргументы команд предсказания и проверки."""
    parser.epilog = (
        "Без флага используется V4 и каталог outputs/final/. "
        "Явные флаги --v1 … --v5 сохраняют прежние пути в outputs/."
    )
    version = parser.add_mutually_exclusive_group()
    version.add_argument(
        "--v1",
        dest="version",
        action="store_const",
        const=1,
        help="первая версия, исходный путь outputs/answer.csv",
    )
    for number, description in (
        (2, "вторая версия решения"),
        (3, "поправка для Services"),
        (4, "финальная V4 с проверкой лидера"),
        (5, "восстановление отклонённых цен при согласии двух моделей"),
    ):
        version.add_argument(
            f"--v{number}",
            dest="version",
            action="store_const",
            const=number,
            help=f"{description}, добавляет _v{number} к имени ответа",
        )
    parser.add_argument(
        "--input",
        type=Path,
        metavar="CSV",
        help="индивидуальный test.csv (по умолчанию test.csv из архива)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="CSV",
        help="явный путь к файлу ответов вместо стандартного пути версии",
    )
    args = parser.parse_args(argv)
    if args.input is None:
        rows, size, default = load("test"), ARCHIVE_SIZE, ANSWER
    else:
        rows = load_test_csv(args.input)
        size, default = len(rows), INDIVIDUAL_ANSWER
    number = args.version or FINAL_VERSION
    if args.version is None:
        # Исторический outputs/answer.csv принадлежит V1 и остаётся нетронутым.
        default = default.parent / "final" / default.name
    elif number > 1:
        default = default.with_stem(f"{default.stem}_v{number}")
    return rows, args.output or default, size, number


def validate(path, chats, expected_size=ARCHIVE_SIZE):
    lookup = check_ids(chats, expected_size)
    seen = set()
    none_count = 0
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter=",", strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("Ожидается заголовок chat_id,target_price")
        for i, row in enumerate(reader, 2):
            if len(row) != 2 or not all(field.strip() for field in row):
                raise ValueError(f"Строка {i}: ожидаются два непустых поля")
            chat_id, price = row
            if chat_id in seen or chat_id not in lookup:
                raise ValueError(f"Строка {i}: повтор или неизвестный ID")
            seen.add(chat_id)
            if price == NONE:
                none_count += 1
                continue
            if price.upper() == NONE or price.strip() != price or price.endswith("?"):
                raise ValueError(f"Строка {i}: неверное оформление цены")
            if (
                "\n" in price
                or "\r" in price
                or not any(price in text for text in lookup[chat_id].texts())
            ):
                raise ValueError(f"Строка {i}: нет однострочной цены у покупателя")
    if seen != set(lookup):
        raise ValueError("Пропущены идентификаторы")
    return {"rows": len(seen), "none": none_count, "prices": len(seen) - none_count}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Проверить ответы по тестовым диалогам."
    )
    try:
        rows, output, size, _ = parse_test_args(parser, argv)
        print(validate(output, rows, expected_size=size))
    except (OSError, ValueError, csv.Error, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
