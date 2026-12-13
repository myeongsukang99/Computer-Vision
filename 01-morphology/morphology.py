from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def windows(image, size):
    # 가장자리에도 같은 크기의 필터를 적용하려고 0으로 패딩한다.
    padded = np.pad(image, size // 2)
    return np.lib.stride_tricks.sliding_window_view(padded, (size, size))


def dilation(image, size=5):
    # 창 안에 흰 픽셀이 하나라도 있으면 255가 된다.
    return windows(image, size).max(axis=(2, 3))


def erosion(image, size=5):
    # 창 안의 픽셀이 전부 흰색이어야 255가 된다.
    return windows(image, size).min(axis=(2, 3))


def opening(image, size=5):
    return dilation(erosion(image, size), size)


def closing(image, size=5):
    return erosion(dilation(image, size), size)


def test_operations():
    single = np.zeros((11, 11), dtype=np.uint8)
    single[5, 5] = 255
    expected = np.zeros_like(single)
    expected[3:8, 3:8] = 255
    assert np.array_equal(dilation(single), expected)
    assert np.array_equal(erosion(expected), single)
    assert not opening(single).any()
    assert np.array_equal(closing(expected), expected)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Direct binary morphology on a flower image")
    parser.add_argument(
        "--image", type=Path, default=Path(__file__).resolve().parent / "flower.webp"
    )
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--kernel", type=int, default=5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 255:
        parser.error("threshold must be between 0 and 255")
    if args.kernel < 1 or args.kernel % 2 == 0:
        parser.error("kernel must be a positive odd integer")
    test_operations()
    out = Path(__file__).resolve().parent / "images"
    out.mkdir(exist_ok=True)
    source = Image.open(args.image).convert("RGB")
    gray = np.array(source.convert("L"))
    # 꽃의 검은 선을 계산할 때만 255로 바꾼다.
    binary = np.where(gray < args.threshold, 255, 0).astype(np.uint8)
    k = args.kernel
    results = {
        "Binary input": binary,
        "Dilation": dilation(binary, k),
        "Erosion": erosion(binary, k),
        "Opening": opening(binary, k),
        "Closing": closing(binary, k),
    }
    d, e, o, c = [results[name] for name in ("Dilation", "Erosion", "Opening", "Closing")]
    assert np.all(d >= binary) and np.all(e <= binary)
    assert np.all(o <= binary)
    # Foreground is well away from the frame in the supplied flower image.
    if not (
        binary[:k].any() or binary[-k:].any() or binary[:, :k].any() or binary[:, -k:].any()
    ):
        assert np.all(c >= binary)
        assert np.array_equal(opening(o, k), o)
        assert np.array_equal(closing(c, k), c)
    source.save(out / "original.png")
    fig, axes = plt.subplots(2, 3, figsize=(12, 9.5), facecolor="white")
    axes[0, 0].imshow(source)
    axes[0, 0].set_title("Original image")
    axes[0, 0].axis("off")
    for ax, (name, array) in zip(list(axes.flat)[1:], results.items()):
        filename = "binary_input" if name == "Binary input" else name.lower()
        # 저장할 때 다시 검은 선으로 되돌린다.
        Image.fromarray(255 - array).save(out / (filename + ".png"))
        ax.imshow(255 - array, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"{name} | foreground: {np.count_nonzero(array):,} px", fontsize=11)
        ax.axis("off")
        print(f"{name}: {np.count_nonzero(array)} foreground pixels")
    fig.suptitle(f"Flower Outline: Binary Morphology ({k} x {k} square kernel)", fontsize=16)
    fig.subplots_adjust(
        left=0.025, right=0.985, bottom=0.025, top=0.91, hspace=0.17, wspace=0.08
    )
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    print("All tests passed. Images saved to", out)


if __name__ == "__main__":
    main()
