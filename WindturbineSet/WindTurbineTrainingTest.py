"""
ResNet training on the custom grayscale dataset (ratings 0-4).

Expects:
    dataset/train/<0-4>/*.png
    dataset/val/<0-4>/*.png
    dataset/test/<0-4>/*.png
    mean_std.json                (from compute_mean_std.py: mean, std, resize_hw)

- The best epoch is chosen on the VAL set.
- The TEST set is evaluated once, at the very end, with the best checkpoint.
"""

import json
import os
import random

# Workaround for "OMP: Error #15: libiomp5md.dll already initialized" (Windows, mixed pip/conda
# installs). Must be set BEFORE importing torch / numpy / matplotlib. See notes on a proper fix.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torchinfo import summary
from tqdm import tqdm

# ----------------------------- Config -----------------------------
ARCH = "resnet18"        # resnet18, resnet34, resnet50, resnet101, resnet152
NUM_CLASSES = 5          # ratings 0-4
NUM_EPOCHS = 30
BATCH_SIZE = 32
LR = 0.05
WEIGHT_DECAY = 5e-4
NUM_WORKERS = 2
SEED = 42

DATA_DIR = "dataset"
STATS_JSON = "mean_std.json"
HFLIP = True             # random horizontal flip; set False if left/right matters for the rating
RUN_SHAPE_TEST = False   # forward-pass sanity check of all ResNet variants (slow on CPU)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
STATS_JSON = os.path.join(BASE_DIR, "mean_std.json")
# -------------------------------------------------------------------


class BasicBlock(nn.Module):
    """Two 3x3 convs. Used by ResNet18 and ResNet34."""
    expansion = 1

    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.identity_downsample = identity_downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)

        out = out + identity
        return self.relu(out)


class Bottleneck(nn.Module):
    """1x1 -> 3x3 -> 1x1 with 4x channel expansion. Used by ResNet50 and deeper."""
    expansion = 4

    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.identity_downsample = identity_downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)

        out = out + identity
        return self.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, layers, image_channels, num_classes, cifar_stem=False):
        super().__init__()
        self.in_channels = 64

        if cifar_stem:
            self.conv1 = nn.Conv2d(image_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.maxpool = nn.Identity()
        else:
            self.conv1 = nn.Conv2d(image_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(block, layers[0], out_channels=64, stride=1)
        self.layer2 = self._make_layer(block, layers[1], out_channels=128, stride=2)
        self.layer3 = self._make_layer(block, layers[2], out_channels=256, stride=2)
        self.layer4 = self._make_layer(block, layers[3], out_channels=512, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

    def _make_layer(self, block, num_blocks, out_channels, stride):
        identity_downsample = None
        out_ch = out_channels * block.expansion

        if stride != 1 or self.in_channels != out_ch:
            identity_downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

        layers = [block(self.in_channels, out_channels, identity_downsample, stride)]
        self.in_channels = out_ch

        for _ in range(num_blocks - 1):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)


def ResNet18(img_channels=1, num_classes=1000, cifar_stem=False):
    return ResNet(BasicBlock, [2, 2, 2, 2], img_channels, num_classes, cifar_stem)

def ResNet34(img_channels=1, num_classes=1000, cifar_stem=False):
    return ResNet(BasicBlock, [3, 4, 6, 3], img_channels, num_classes, cifar_stem)

def ResNet50(img_channels=1, num_classes=1000, cifar_stem=False):
    return ResNet(Bottleneck, [3, 4, 6, 3], img_channels, num_classes, cifar_stem)

def ResNet101(img_channels=1, num_classes=1000, cifar_stem=False):
    return ResNet(Bottleneck, [3, 4, 23, 3], img_channels, num_classes, cifar_stem)

def ResNet152(img_channels=1, num_classes=1000, cifar_stem=False):
    return ResNet(Bottleneck, [3, 8, 36, 3], img_channels, num_classes, cifar_stem)

ARCHS = {
    "resnet18": ResNet18,
    "resnet34": ResNet34,
    "resnet50": ResNet50,
    "resnet101": ResNet101,
    "resnet152": ResNet152,
}


def shape_test():
    """Quick sanity check: output shape and parameter count for every variant (1-channel input)."""
    for name, fn in ARCHS.items():
        net = fn()
        y = net(torch.randn(2, 1, 224, 224))
        params = sum(p.numel() for p in net.parameters())
        print(f"{name:10s} output {tuple(y.shape)}  params {params:,}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_stats():
    with open(STATS_JSON) as f:
        stats = json.load(f)
    resize_hw = tuple(stats["resize_hw"]) if stats.get("resize_hw") else None
    return stats["mean"], stats["std"], resize_hw


def get_loaders(mean, std, resize_hw):
    base = [transforms.Grayscale(num_output_channels=1)]
    if resize_hw is not None:
        base.append(transforms.Resize(resize_hw))          # (height, width)

    train_tf = transforms.Compose(
        base + ([transforms.RandomHorizontalFlip()] if HFLIP else [])
        + [transforms.ToTensor(), transforms.Normalize((mean,), (std,))]
    )
    eval_tf = transforms.Compose(base + [transforms.ToTensor(), transforms.Normalize((mean,), (std,))])

    sets = {
        "train": datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf),
        "val": datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=eval_tf),
        "test": datasets.ImageFolder(os.path.join(DATA_DIR, "test"), transform=eval_tf),
    }

    # ImageFolder numbers classes by the folders it finds, so a missing rating folder in one
    # split would silently shift the labels. Make sure all splits use the same 0..N-1 mapping.
    expected = [str(i) for i in range(NUM_CLASSES)]
    for name, ds in sets.items():
        if ds.classes != expected:
            raise SystemExit(f"'{name}' split has class folders {ds.classes}, expected {expected}. "
                             f"A rating is missing from this split; re-split the data or merge ratings.")

    for name, ds in sets.items():
        counts = np.bincount(ds.targets, minlength=NUM_CLASSES).tolist()
        print(f"{name:5s}: {len(ds):4d} images, per rating {counts}")

    train_loader = torch.utils.data.DataLoader(
        sets["train"], batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
        pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    val_loader = torch.utils.data.DataLoader(
        sets["val"], batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    test_loader = torch.utils.data.DataLoader(
        sets["test"], batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    return train_loader, val_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, num_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{num_epochs} [train]")
    for inputs, labels in pbar:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix(loss=f"{running_loss / total:.3f}", acc=f"{100.0 * correct / total:.1f}%")

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="[val]"):
    """Returns loss, accuracy (%), and all predictions / labels (for confusion matrix and MAE)."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for inputs, labels in tqdm(loader, desc=f"           {desc} ", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        preds = outputs.argmax(1)

        running_loss += loss.item() * inputs.size(0)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    return (running_loss / total, 100.0 * correct / total,
            torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy())


def print_test_report(preds, labels):
    n = NUM_CLASSES
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1

    print("\nConfusion matrix (rows = true rating, columns = predicted rating):")
    print("      " + " ".join(f"{i:>4d}" for i in range(n)))
    for i in range(n):
        print(f"  {i:>2d}  " + " ".join(f"{v:>4d}" for v in cm[i]))

    mae = np.abs(preds - labels).mean()
    within1 = (np.abs(preds - labels) <= 1).mean() * 100
    print(f"\nMean absolute error (in rating steps): {mae:.3f}")
    print(f"Predictions within +/-1 of the true rating: {within1:.1f}%")


def plot_history(train_losses, val_losses, train_accs, val_accs):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train loss")
    plt.plot(val_losses, label="Val loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train accuracy")
    plt.plot(val_accs, label="Val accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120)
    plt.show()


def main():
    if RUN_SHAPE_TEST:
        shape_test()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training {ARCH} on {device}")

    mean, std, resize_hw = load_stats()
    print(f"Normalization: mean={mean:.4f}, std={std:.4f}, resize (H, W)={resize_hw}")

    model = ARCHS[ARCH](img_channels=1, num_classes=NUM_CLASSES).to(device)
    h, w = resize_hw if resize_hw else (1080, 1920)
    summary(model, input_size=(1, 1, h, w), depth=2)

    train_loader, val_loader, test_loader = get_loaders(mean, std, resize_hw)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_acc = 0.0
    ckpt_path = os.path.join(BASE_DIR, f"{ARCH}_best.pt")

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, NUM_EPOCHS)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device, "[val] ")
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

        print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    print(f"\nBest val accuracy: {best_val_acc:.2f}%")

    # Final, one-time evaluation on the test set with the best (by val) checkpoint
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion, device, "[test]")
    print(f"\nTEST accuracy (best-val checkpoint): {test_acc:.2f}%  | test loss: {test_loss:.4f}")
    print_test_report(preds, labels)

    # Plot last, so a problem with plotting can never cost you the results above
    plot_history(train_losses, val_losses, train_accs, val_accs)


if __name__ == "__main__":
    main()