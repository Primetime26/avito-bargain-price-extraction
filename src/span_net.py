"""Компактная модель начала и конца цены. Никаких предобученных представлений."""

from copy import deepcopy
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from .cv import CACHE, cached, groups, outer_splits
from .metrics import evaluate
from .model import SEED, decide
from .normalization import PRICE
from .preprocessing import VERTICALS, load
from .sequence import TOKEN, align

WIDTH = 32
CHARS = 10
ALPHABET = {
    c: i + 2
    for i, c in enumerate("абвгдеёжзийклмнопрстуфхцчшщъыьэюя0123456789.,+-?!₽$k")
}
ROLES = {"Goods": 1, "Transport": 2, "Realty": 3, "Services": 4}


def windows(rows, training):
    inputs, targets, locations = [], [], []
    for i, row in enumerate(rows):
        for j, m in enumerate(row.messages):
            if m["side"] or not PRICE.search(m["text"]):
                continue
            tokens = list(TOKEN.finditer(m["text"]))
            labels = align(tokens, row.target) if training else ["O"] * len(tokens)
            for start in range(0, len(tokens), WIDTH - 8):
                segment = tokens[start : start + WIDTH]
                if not segment:
                    break
                x = np.zeros((WIDTH, CHARS + 2), np.uint8)
                y = np.full((WIDTH, 2), -1, np.int8)
                loc = []
                for k, t in enumerate(segment):
                    word = t[0].lower()
                    l = start + k
                    for h, c in enumerate(word[:CHARS]):
                        x[k, h] = ALPHABET.get(c, 1)
                    x[k, -2] = ROLES[row.vertical]
                    x[k, -1] = min(len(word), 10) if word.isdigit() else 0
                    y[k, 0] = labels[l] == "B"
                    y[k, 1] = labels[l] != "O" and (
                        l + 1 == len(labels) or labels[l + 1] != "I"
                    )
                    loc.append((i, j, t.start(), t.end()))
                inputs.append(x)
                targets.append(y)
                locations.append(loc)
                if start + WIDTH >= len(tokens):
                    break
    return (
        torch.from_numpy(np.array(inputs)),
        torch.from_numpy(np.array(targets)),
        locations,
    )


class SpanNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.chars = nn.Embedding(len(ALPHABET) + 2, 8, padding_idx=0)
        self.conv = nn.Conv1d(8, 16, kernel_size=3, padding=1)
        self.vertical = nn.Embedding(5, 4, padding_idx=0)
        self.digits = nn.Embedding(11, 4, padding_idx=0)
        self.sequence = nn.LSTM(24, 24, bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(48, 2)

    def forward(self, x):
        x = x.long()
        chars = self.chars(x[:, :, :CHARS].reshape(-1, CHARS))
        vectors = (
            self.conv(chars.transpose(1, 2)).relu().amax(2).reshape(len(x), WIDTH, 16)
        )
        joined = torch.cat(
            [vectors, self.vertical(x[:, :, -2]), self.digits(x[:, :, -1])], dim=2
        )
        encoded, _ = self.sequence(self.dropout(joined))
        return self.output(self.dropout(encoded))


def train(rows):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    a, b = next(split.split(rows, groups=groups(rows)))
    x, y, _ = windows([rows[i] for i in a], True)
    xv, yv, _ = windows([rows[i] for i in b], True)
    model = SpanNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0))

    def objective(inputs, gold):
        mask = gold >= 0
        return loss(model(inputs)[mask], gold[mask].float())

    best = float("inf")
    history = []
    for epoch in range(6):
        model.train()
        for indices in torch.randperm(len(x)).split(192):
            optimizer.zero_grad()
            value = objective(x[indices], y[indices])
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = np.mean(
                [objective(u, v).item() for u, v in zip(xv.split(256), yv.split(256))]
            )
        history.append(float(value))
        print("Эпоха", epoch + 1, "внутренняя потеря", round(value, 5), flush=True)
        if value < best - 1e-4:
            best = value
            state = deepcopy(model.state_dict())
        else:
            break
    model.load_state_dict(state)
    return model, history


@torch.no_grad()
def span_scores(model, batch):
    inputs, _, positions = windows(batch.chats, False)
    proba = torch.cat([model(x).sigmoid() for x in inputs.split(256)]).numpy()
    starts, ends = {}, {}
    for group, p in zip(positions, proba, strict=True):
        for (i, j, l, r), (a, b) in zip(group, p):
            starts[i, j, l] = max(starts.get((i, j, l), 0), a)
            ends[i, j, r] = max(ends.get((i, j, r), 0), b)
    return np.sqrt(
        [
            starts.get((i, c.message, c.start), 0) * ends.get((i, c.message, c.end), 0)
            for i, opts in enumerate(batch.choices)
            for c in opts
        ]
    )


def main():
    train_rows = load("train")
    for fold, (a, _) in enumerate(
        [*outer_splits(train_rows), (np.arange(len(train_rows)), None)]
    ):
        dest = CACHE / f"fold{fold}" / "neural.joblib"
        if dest.exists():
            continue
        started = perf_counter()
        model, history = train([train_rows[i] for i in a])
        elapsed = perf_counter() - started
        batch = cached(fold, "outer")
        scores = span_scores(model, batch)
        pred = decide(batch, scores, dict.fromkeys(VERTICALS, 0.5))
        quality = evaluate(
            batch.chats, pred, [[c.text for c in o] for o in batch.choices]
        )
        joblib.dump((scores, elapsed, history), dest)
        print(fold, round(elapsed, 1), quality["macro"]["f1"], flush=True)


if __name__ == "__main__":
    main()
