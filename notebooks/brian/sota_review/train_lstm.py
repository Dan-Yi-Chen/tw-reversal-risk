"""A Taiwan transfer of Kang's four-layer, hidden-size-8, 100-day OHLCV LSTM."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import CUTOFF, PUBLIC, RUN, dump
from .prepare_comparison import WINDOW

SEEDS = (0, 1, 2)
BATCH_SIZE = 512
MAX_EPOCHS = 10
LEARNING_RATE = 0.003
VALIDATION_START = pd.Timestamp("2023-01-01")
torch.set_num_threads(4)
torch.set_num_interop_threads(1)


class OhclvLSTM(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.encoder = nn.LSTM(5, 8, num_layers=4, batch_first=True)
        self.classifier = nn.Linear(8, n_classes)

    def forward(self, inputs):
        _, (final_state, _) = self.encoder(inputs)
        return self.classifier(final_state[-1])


def matrix(sequences, frame):
    positions = frame.sequence_row.to_numpy(dtype=int)
    inputs = torch.from_numpy(sequences[positions].copy())
    y = torch.from_numpy(frame.y.to_numpy(dtype=np.int64))
    assert inputs.shape == (len(frame), WINDOW, 5)
    return inputs, y


def train_epoch(model, optimizer, x, y, generator):
    model.train()
    for positions in torch.randperm(len(y), generator=generator).split(BATCH_SIZE):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x[positions]), y[positions])
        loss.backward()
        optimizer.step()


def predict(model, inputs):
    model.eval()
    with torch.inference_mode():
        result = [model(rows).softmax(dim=1).numpy() for rows in inputs.split(BATCH_SIZE)]
    return np.concatenate(result).astype(np.float64)


def fit(inputs, y, n_classes, seed, epochs, valid=None, tag=""):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1000)
    model = OhclvLSTM(n_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    validation = []
    for epoch in range(1, epochs + 1):
        train_epoch(model, optimizer, inputs, y, generator)
        if valid is not None:
            xval, yval = valid
            probability = predict(model, xval)
            loss = -np.mean(np.log(np.maximum(probability[np.arange(len(yval)), yval.numpy()], 1e-15)))
            validation.append(float(loss))
            print(f"{tag} development epoch {epoch}: log loss={loss:.6f}", flush=True)
            if len(validation) - int(np.argmin(validation)) >= 4:
                break
        elif epoch == epochs or epoch % 3 == 0:
            print(f"{tag} seed {seed} epoch {epoch}/{epochs}", flush=True)
    return model, validation


def run(task, n_classes):
    data = pd.read_parquet(RUN / f"{task}.parquet", columns=["code", "date", "y", "label_end",
                                                             "train", "sequence_row"])
    train = data.loc[data.train]
    later = data.loc[~data.train]
    assert train.date.lt(CUTOFF).all() and train.label_end.lt(CUTOFF).all()
    sequences = np.load(RUN / "sequences.npy", mmap_mode="r")
    dev_train = train.loc[train.date.lt(VALIDATION_START) & train.label_end.lt(VALIDATION_START)]
    dev_eval = train.loc[train.date.ge(VALIDATION_START)]
    x, y = matrix(sequences, dev_train)
    valid = matrix(sequences, dev_eval)
    _, losses = fit(x, y, n_classes, SEEDS[0], MAX_EPOCHS, valid, task)
    del x, y, valid
    epochs = int(np.argmin(losses)) + 1
    x, y = matrix(sequences, train)
    xlate, _ = matrix(sequences, later)
    probabilities = []
    diag_probs = []
    diagnostic = None
    if task == "kang_daily":
        diagnostic = pd.read_parquet(RUN / "kang_acute_diagnostic.parquet",
                                     columns=["sequence_row", "y", "date", "code"])
        xdiag, _ = matrix(sequences, diagnostic)
    for seed in SEEDS:
        model, _ = fit(x, y, n_classes, seed, epochs, tag=task)
        torch.save(model.state_dict(), RUN / f"{task}_lstm_seed{seed}.pt")
        probabilities.append(predict(model, xlate))
        if diagnostic is not None:
            diag_probs.append(predict(model, xdiag))
    for name, d, probs in [(task, later, probabilities), ("kang_acute_diagnostic", diagnostic, diag_probs)]:
        if d is None:
            continue
        output = d[["code", "date"]].copy()
        for c, p in enumerate(np.mean(probs, axis=0).T):
            output[f"p{c}"] = p
        output.to_parquet(RUN / f"{name}_lstm.parquet", index=False)
    return {"selected_epochs": epochs, "validation_losses": losses, "train_rows": len(train),
            "dev_train_rows": len(dev_train), "dev_validation_rows": len(dev_eval),
            "scoring_rows": len(later)}


if __name__ == "__main__":
    outcome = {
        "pytorch": str(torch.__version__), "seeds": list(SEEDS), "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE, "window": WINDOW, "hidden_size": 8, "layers": 4,
        "epoch_selection_rule": "2023 development log loss from seed 0; refit fixed count on all pre-2024 labels",
        "main_common": run("main_common", 2),
        "kang_daily": run("kang_daily", 3),
    }
    dump(PUBLIC / "lstm_training.json", outcome)
