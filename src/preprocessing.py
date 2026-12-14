"""Чтение диалогов из архива или отдельного CSV без изменения текста."""

import csv
import json
from dataclasses import dataclass
from io import TextIOBase, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "Данные_для_кандидатов.zip"
REPORTS = ROOT / "reports"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: list[dict]
    target: str | None = None

    def texts(self, seller=False):
        return [m["text"] for m in self.messages if m["side"] == seller]

    def group(self):
        """Совпадающие после нормализации диалоги попадут в одну группу."""
        return tuple(
            (m["side"], " ".join(m["text"].lower().split())) for m in self.messages
        )


def _read_chats(stream: TextIOBase, split: str) -> list[Chat]:
    rows = csv.DictReader(stream, strict=True)
    fields = ["chat_id", "vertical", "payload"]
    if split != "test":
        fields.append("target")
    if rows.fieldnames != fields:
        raise ValueError(f"{split}: ожидается заголовок {','.join(fields)}")

    chats = []
    for i, row in enumerate(rows, 2):
        if None in row or None in row.values():
            raise ValueError(f"{split}: неверное число полей в строке {i}")
        try:
            messages = json.loads(row["payload"])
        except json.JSONDecodeError:
            raise ValueError(f"{split}: неверный JSON в строке {i}") from None
        if not isinstance(messages, list) or not all(
            isinstance(m, dict)
            and type(m.get("side")) is bool
            and isinstance(m.get("text"), str)
            for m in messages
        ):
            raise ValueError(f"{split}: неверный payload в строке {i}")
        if row["vertical"] not in VERTICALS:
            raise ValueError(f"{split}: неизвестная вертикаль в строке {i}")
        chats.append(Chat(row["chat_id"], row["vertical"], messages, row.get("target")))
    return chats


def load(split: str, archive=ARCHIVE) -> list[Chat]:
    with (
        ZipFile(archive) as data,
        data.open(f"{split}.csv") as raw,
        TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream,
    ):
        return _read_chats(stream, split)


def load_test_csv(path: Path) -> list[Chat]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return _read_chats(stream, "test")


def save_report(name, data):
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
