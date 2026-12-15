"""Обучить автономную V4 на train. Сохранённые модели V1–V3 не нужны."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from .cv import FOLDS, cached, fit_one, tasks
from .model import Batch, fit
from .preprocessing import load
from .sequence import train_crf
from .train_v2 import combine
from .v4 import V4_DIR, fit_ranking, rank_both
from .verify_features import examples
from .verify_train import fit_checks


def train_ranking(fold):
    batch = combine([cached(fold, f"inner{j}") for j in range(4)])
    return fit_ranking(batch)


def held_out(fold):
    """Обе модели ранжирования и базовые модели не видят внешнюю часть."""
    ranking = train_ranking(fold)
    batch = cached(fold, "outer")
    items = examples(batch, rank_both(batch, ranking))["context"]
    print("Готовы лидеры для части", fold + 1, flush=True)
    return batch.chats, items


def train_v4(jobs, dest):
    rows = load("train")
    # В общем плане CV есть одна задача оценки val. Для обучения она не нужна.
    plan = [task for task in tasks(rows) if task[3] is not None]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(fit_one, plan))
        parts = list(pool.map(held_out, range(FOLDS)))
    oof_rows = [row for chats, _ in parts for row in chats]
    expected = [rows[i] for _, name, _, idx in plan if name == "outer" for i in idx]
    if oof_rows != expected or len(oof_rows) != len(rows):
        raise ValueError("Лидеры не соответствуют разбиению train")
    leaders = [c for _, items in parts for c in items]
    print("Обучение проверки на прогнозах вне обучающих групп", flush=True)
    checks = fit_checks(oof_rows, leaders)
    ranking = train_ranking(FOLDS)
    print("Обучение базовых моделей на всём train", flush=True)
    base = fit(Batch.build(rows))
    train_crf(rows, dest / "tags.crfsuite")
    joblib.dump((base, ranking, checks), dest / "pipeline.joblib", compress=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", type=int, default=2, help="Число параллельных процессов"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Нужно хотя бы одно задание")
    if V4_DIR.exists():
        parser.error(f"Сохраните существующий каталог {V4_DIR} под другим именем")
    V4_DIR.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=V4_DIR.parent) as folder:
        dest = Path(folder) / "v4"
        dest.mkdir()
        train_v4(args.jobs, dest)
        dest.rename(V4_DIR)
    print("Модель сохранена", V4_DIR)


if __name__ == "__main__":
    main()
