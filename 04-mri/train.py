import csv
import sys
import random
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

SEED = 42
NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
OUT = Path("results")
OUT.mkdir(exist_ok=True)


def files(folder):
    return [
        (p, i) for i, name in enumerate(NAMES) for p in sorted((folder / name).glob("*.jpg"))
    ]


def split(root):
    items = files(root / "Training")
    return train_test_split(
        items, test_size=0.15, random_state=SEED, stratify=[i for _, i in items]
    )


def read(path):
    with Image.open(path) as img:
        return img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)


def augment(img, rng):
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    img = img.rotate(
        rng.uniform(-12, 12),
        resample=Image.Resampling.BILINEAR,
        translate=(rng.randint(-6, 6), rng.randint(-6, 6)),
    )
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.9, 1.1))
    return ImageEnhance.Contrast(img).enhance(rng.uniform(0.9, 1.1))


class Scans(Dataset):
    def __init__(self, items, training=False):
        self.data = [(read(p), y) for p, y in items]
        self.training = training

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        im, y = self.data[i]
        if self.training:
            im = augment(im, random)
        return torch.from_numpy(np.array(im)), y


def network():
    layers = []
    channels = 3
    # 각 블록에서 합성곱을 3번 한 뒤 가로, 세로를 절반으로 줄인다.
    for width in (32, 64, 128, 256):
        for _ in range(3):
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                ]
            )
            channels = width
        layers.append(nn.MaxPool2d(2))
    layers.extend(
        [
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(16384, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 4),
        ]
    )
    # 학습할 때는 CrossEntropyLoss에 점수를 그대로 넣고 예측할 때만 softmax를 쓴다.
    return nn.Sequential(*layers)


def one_epoch(model, loader, device, mean, std, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0
    correct = 0
    for x, y in loader:
        x = x.to(device).permute(0, 3, 1, 2).float() / 255
        x = (x - mean) / std
        y = y.to(device)

        with torch.set_grad_enabled(training):
            scores = model(x)
            loss = loss_fn(scores, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(y)
        correct += (scores.argmax(1) == y).sum().item()

    n = len(loader.dataset)
    return total_loss / n, correct / n


def run(root):
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(8)
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, val = split(root)
    tr = Scans(train, True)
    va = Scans(val)
    # 검증, 테스트 영상은 평균과 표준편차 계산에서 제외한다.
    pixels = np.stack([np.asarray(im) for im, _ in tr.data]) / np.float32(255)
    mean = torch.tensor(pixels.mean(dtype=np.float64), device=device, dtype=torch.float32)
    std = torch.tensor(pixels.std(dtype=np.float64), device=device, dtype=torch.float32)
    del pixels
    print(device, len(tr), len(va), mean.item(), std.item(), flush=True)
    train_loader = DataLoader(tr, 32, shuffle=True)
    val_loader = DataLoader(va, 32, shuffle=False)
    model = network().to(device, memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, best_loss, stale = -1, float("inf"), 0
    with open(OUT / "history.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(
            ["epoch", "lr", "train_loss", "train_accuracy", "val_loss", "val_accuracy"]
        )
        for epoch in range(1, 21):
            start = time.time()
            lr = opt.param_groups[0]["lr"]
            train_loss, train_acc = one_epoch(
                model, train_loader, device, mean, std, loss_fn, opt
            )
            val_loss, val_acc = one_epoch(model, val_loader, device, mean, std, loss_fn)
            log.writerow([epoch, lr, train_loss, train_acc, val_loss, val_acc])
            f.flush()
            print(
                f"Epoch {epoch} | train {train_acc:.3f} | val {val_acc:.3f} | {time.time() - start:.1f}s"
            )

            # 모델 저장은 검증 정확도, 학습 중단은 검증 손실을 기준으로 한다.
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(
                    dict(
                        weights=model.state_dict(),
                        epoch=epoch,
                        mean=mean.item(),
                        std=std.item(),
                        classes=NAMES,
                    ),
                    "best.pt",
                )
            if val_loss < best_loss:
                best_loss, stale = val_loss, 0
            else:
                stale += 1
                if stale == 3:
                    opt.param_groups[0]["lr"] *= 0.1
                if stale == 5:
                    break


if __name__ == "__main__":
    run(Path(sys.argv[1]))
