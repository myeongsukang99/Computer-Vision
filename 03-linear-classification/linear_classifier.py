import argparse
import csv
import pickle
import tarfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def load_test_batch(archive):
    with tarfile.open(archive, "r:*") as tar:
        with tar.extractfile("cifar-10-batches-py/test_batch") as stream:
            batch = pickle.load(stream, encoding="bytes")
    return batch[b"data"], np.array(batch[b"labels"])


def linear_scores(x, W, b):
    # 각 이미지가 한 행이므로 W를 전치해서 곱한다.
    return x @ W.T + b


def svm_loss(scores, labels):
    losses = []
    for row, true_class in zip(scores, labels):
        loss = 0.0
        for j in range(len(row)):
            if j != true_class:
                loss += max(0, 1 + row[j] - row[true_class])
        losses.append(loss)
    return np.array(losses)


def softmax(scores):
    # 지수 계산 전에 가장 큰 점수를 빼서 overflow를 막는다.
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def as_rgb(vector):
    # CIFAR-10의 R, G, B 순서로 저장된 값을 이미지로 바꾼다.
    return vector.reshape(3, 32, 32).transpose(1, 2, 0)


def save_figures(images, labels, predictions, W, output):
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for i, ax in enumerate(axes.flat):
        correct = predictions[i] == labels[i]
        ax.imshow(as_rgb(images[i]), interpolation="nearest")
        ax.set_title(
            f"#{i}  True: {CLASSES[labels[i]]}\nPred: {CLASSES[predictions[i]]}",
            fontsize=10,
            color="darkgreen" if correct else "maroon",
        )
        ax.axis("off")
    fig.suptitle("First ten CIFAR-10 test images")
    fig.tight_layout()
    fig.savefig(output / "predictions.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.6))
    scale = np.abs(W).max()
    for name, weights, ax in zip(CLASSES, W, axes.flat):
        ax.imshow(0.5 + as_rgb(weights) / (2 * scale), interpolation="nearest")
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle("Random class weights (zero maps to mid-gray)")
    fig.tight_layout()
    fig.savefig(output / "weights.png", dpi=160)
    plt.close(fig)


def write_table(path, values, labels, predictions, extra_name, extra_values):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        header = ["test_index", "true_class", "prediction", *CLASSES, extra_name]
        writer.writerow(header)
        print(*header)
        for i, row in enumerate(values):
            numbers = [f"{value:.6f}" for value in row]
            fields = [
                i,
                CLASSES[labels[i]],
                CLASSES[predictions[i]],
                *numbers,
                f"{extra_values[i]:.6f}",
            ]
            writer.writerow(fields)
            print(*fields)


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 linear classification")
    parser.add_argument("archive", type=Path, help="Official CIFAR-10 Python .tar or .tar.gz")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)

    images, labels = load_test_batch(args.archive)
    images, labels = images[:10], labels[:10]
    x = images.astype(np.float64) / 255
    rng = np.random.default_rng(42)
    W = rng.normal(0, 0.01, size=(10, 3072))
    b = np.zeros(10)
    scores = linear_scores(x, W, b)
    predictions = scores.argmax(axis=1)
    losses = svm_loss(scores, labels)
    probs = softmax(scores)
    sums = probs.sum(axis=1)
    assert np.all(abs(sums - 1) < 1e-12)
    assert np.array_equal(probs.argmax(axis=1), predictions)

    print("\nClass scores")
    write_table(args.output / "scores.csv", scores, labels, predictions, "hinge_loss", losses)
    print("\nSoftmax probabilities")
    write_table(
        args.output / "probabilities.csv", probs, labels, predictions, "probability_sum", sums
    )
    print(f"\nCorrect predictions: {np.sum(predictions == labels)}/{len(labels)}")
    print(f"\nAverage multiclass SVM loss: {losses.mean():.6f}")
    save_figures(images, labels, predictions, W, args.output)


if __name__ == "__main__":
    main()
