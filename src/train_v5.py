"""Обучение двух дополнительных моделей V5 исключительно на train."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from .cv import FOLDS, cached, fit_one, tasks
from .joint import fit_joint
from .joint_features import feature_groups
from .preprocessing import load
from .train_v4 import train_ranking
from .v4 import V4_DIR, rank_both
from .v5 import V5_PATH


def held_out(fold):
    ranking = train_ranking(fold)
    batch = cached(fold, "outer")
    groups = feature_groups(batch, rank_both(batch, ranking))
    print("Готовы группы части", fold + 1, flush=True)
    return batch.chats, groups


def train_v5(jobs):
    train = load("train")
    # Четыре внутренних прогноза и один внешний для каждой части, без val.
    plan = [t for t in tasks(train) if t[0] < FOLDS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(fit_one, plan))
        parts = list(pool.map(held_out, range(FOLDS)))
    rows = [r for chats, _ in parts for r in chats]
    expected = [train[k] for _, name, _, idx in plan if name == "outer" for k in idx]
    if rows != expected or len(rows) != len(train):
        raise ValueError("Порядок разбиения train изменился")
    groups = [g for _, options in parts for g in options]
    print("Обучение совместного выбора по прогнозам вне обучения", flush=True)
    return fit_joint(rows, groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", type=int, default=2, help="Число параллельных процессов"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Нужно хотя бы одно задание")
    if not all(
        (V4_DIR / key).is_file() for key in ("pipeline.joblib", "tags.crfsuite")
    ):
        parser.error("Сначала обучите V4 командой python -m src.train_v4")
    if V5_PATH.exists():
        parser.error(f"Сохраните прежнюю модель {V5_PATH} под другим именем")
    models = train_v5(args.jobs)
    V5_PATH.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=V5_PATH.parent) as folder:
        temp = Path(folder) / V5_PATH.name
        joblib.dump(models, temp, compress=3)
        V5_PATH.hardlink_to(temp)
    print("Модели V5 сохранены", V5_PATH)


if __name__ == "__main__":
    main()
