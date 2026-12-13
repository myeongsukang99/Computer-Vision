"""Build the report from saved predictions without running the test model again."""

import sys
import random
from pathlib import Path
import numpy as np
from train import NAMES, OUT, SEED, split, read, augment
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

root = Path(sys.argv[1])
labels = ["Glioma", "Meningioma", "No tumor", "Pituitary"]
navy, teal = "#162F4B", "#007A76"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": navy,
        "axes.titleweight": "bold",
        "axes.titlecolor": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


tr, va = split(root)
rng = random.Random(SEED)
original = read(next(p for p, y in tr if y == 0))
fig, axes = plt.subplots(2, 4, figsize=(11, 5.9), layout="constrained")
for i, ax in enumerate(axes.flat):
    ax.imshow(original if i == 0 else augment(original, rng))
    ax.set_title("Original" if i == 0 else f"Augmented {i}", fontsize=11)
    ax.axis("off")
save(fig, "augmentation")
if not (OUT / "predictions.csv").exists():
    sys.exit(0)

hist = pd.read_csv(OUT / "history.csv")
best = hist.loc[hist.val_accuracy.idxmax()]
pred = pd.read_csv(OUT / "predictions.csv")
y = pred.true.map(NAMES.index)
p = pred.predicted.map(NAMES.index)
cm = confusion_matrix(y, p, labels=range(4))
accuracy = (y == p).mean()
metrics = np.array(
    precision_recall_fscore_support(y, p, labels=range(4), zero_division=0)[:3]
).T
table = pd.DataFrame(metrics, index=labels, columns=["Precision", "Recall", "F1"])
table.loc["Macro average"] = metrics.mean(axis=0)
table.to_csv(OUT / "metrics.csv", float_format="%.6f")
print(table, accuracy, cm, best)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
for ax, key in zip(axes, ["loss", "accuracy"]):
    for group, color in [("train", navy), ("val", teal)]:
        ax.plot(
            hist.epoch,
            hist[group + "_" + key],
            ".-",
            color=color,
            label="Training" if group == "train" else "Validation",
        )
    ax.axvline(best.epoch, ls=":", color="#BD582A", label="Selected epoch")
    ax.set(xlabel="Epoch", title="Cross-entropy" if key == "loss" else "Accuracy")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
save(fig, "curves")
fig, ax = plt.subplots(figsize=(6.5, 5.4), layout="constrained")
ratios = cm / cm.sum(1, keepdims=True)
ax.imshow(ratios, cmap="Blues", vmin=0, vmax=1)
ax.set(
    xticks=range(4),
    yticks=range(4),
    xticklabels=labels,
    yticklabels=labels,
    xlabel="Predicted class",
    ylabel="True class",
)
for i, j in np.ndindex(cm.shape):
    ax.text(
        j,
        i,
        f"{cm[i, j]}\n{ratios[i, j]:.1%}",
        ha="center",
        va="center",
        color="white" if ratios[i, j] > 0.54 else navy,
        fontsize=12,
    )
save(fig, "confusion")
errors = pred[y != p].copy()
errors["order"] = errors.groupby("true").cumcount()
fig, axes = plt.subplots(2, 4, figsize=(11, 6.2), layout="constrained")
for ax, item in zip(axes.flat, errors.sort_values(["order", "true"]).head(8).itertuples()):
    ax.imshow(read(root / item.file))
    ax.set_title(
        f"True: {labels[NAMES.index(item.true)]}\nPredicted: {labels[NAMES.index(item.predicted)]}",
        fontsize=10,
    )
    ax.axis("off")
save(fig, "errors")
