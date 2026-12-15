"""Сверка переобученной V2 с сохранённым CSV. Только после завершения экспериментов."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from .cv import FOLDS, path_for
from .model import decide
from .predict import write_answer
from .preprocessing import load
from .rerank import final_scores, rank_scores, ranking_data
from .validate import ANSWER, validate


def main():
    directory = path_for(FOLDS, "outer")
    models = joblib.load(directory.parent / "v2.joblib")
    thresholds = joblib.load(directory.parent / "control.joblib")["thresholds"][
        "common"
    ]
    base = joblib.load(directory / "base.joblib")
    rows = load("test")
    batch = ranking_data(rows, base, directory / "tags.crfsuite")
    scores = final_scores(batch, rank_scores(batch, models)[1])
    prediction = decide(batch, scores, thresholds)
    saved = ANSWER.with_name("answer_v2.csv")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "repeated.csv"
        write_answer(path, rows, prediction)
        stats = validate(path, rows)
        if path.read_bytes() != saved.read_bytes():
            raise ValueError("Полученный файл отличается от контрольного")
    print(
        "Совпадение V2",
        stats,
        "SHA-256",
        hashlib.sha256(saved.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
