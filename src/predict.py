"""Генерация файла для отправки. Загружайте только свои локальные модели."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import joblib

from .ensemble import CRF_PATH, MODEL_PATH, all_scores
from .model import decide
from .rerank import predict_v2
from .service_adjustment import predict_v3
from .v4 import predict_v4
from .v5 import predict_v5
from .validate import FINAL_VERSION, HEADER, check_ids, parse_test_args, validate


def predict_v1(rows):
    model, thresholds = joblib.load(MODEL_PATH)
    for name, batch, scores in all_scores(rows, model, CRF_PATH):
        if name == "filtered":
            return decide(batch, scores, thresholds)
    raise RuntimeError("Итоговая модель отсутствует")


def predict(rows, version=FINAL_VERSION):
    """Без номера версии используется модель четвёртой отправки."""
    models = {1: predict_v1, 2: predict_v2, 3: predict_v3, 4: predict_v4, 5: predict_v5}
    return models[version](rows)


def write_answer(path, rows, predictions):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter=",", lineterminator="\n")
        writer.writerow(HEADER)
        for chat, price in zip(rows, predictions, strict=True):
            writer.writerow([chat.chat_id, price])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Извлечь цены готовой моделью.")
    try:
        rows, output, size, version = parse_test_args(parser, argv)
        check_ids(rows, size)
        # Сначала проверяем весь результат, чтобы не оставить повреждённый CSV.
        with TemporaryDirectory() as folder:
            temp = Path(folder) / "answer.csv"
            write_answer(temp, rows, predict(rows, version))
            stats = validate(temp, rows, expected_size=size)
            content = temp.read_bytes()

        if output.exists():
            if not output.is_file() or output.read_bytes() != content:
                parser.error(f"Файл {output} уже существует. Выберите другой --output.")
        else:
            output.parent.mkdir(exist_ok=True, parents=True)
            with output.open("xb") as file:
                file.write(content)
        print(output, stats)
    except (OSError, ValueError, csv.Error, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
