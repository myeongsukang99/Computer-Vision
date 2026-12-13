"""Evaluate the best checkpoint once. Save predictions for all later analysis."""

import csv
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from train import NAMES, OUT, Scans, files, network
import pandas as pd


def evaluate(root):
    dest = OUT / "predictions.csv"
    if dest.exists():
        raise FileExistsError("Predictions exist. Run report.py to regenerate plots.")
    torch.set_num_threads(8)
    ck = torch.load("best.pt", map_location="cpu", weights_only=True)
    history = pd.read_csv(OUT / "history.csv")
    assert ck["epoch"] == history.val_accuracy.idxmax() + 1
    assert ck["classes"] == NAMES
    model = network()
    model.load_state_dict(ck["weights"])
    model.eval().to(memory_format=torch.channels_last)
    items = files(root / "Testing")
    outputs = []
    with torch.inference_mode():
        for x, _ in DataLoader(Scans(items), 32):
            x = (x.permute(0, 3, 1, 2).float() / 255 - ck["mean"]) / ck["std"]
            outputs.append(model(x).softmax(1))
    probs = torch.cat(outputs).numpy()
    assert np.allclose(probs.sum(1), 1)
    with open(dest, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true", "predicted"] + NAMES)
        for (p, y), row in zip(items, probs):
            writer.writerow(
                [p.relative_to(root).as_posix(), NAMES[y], NAMES[row.argmax()], *row]
            )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
