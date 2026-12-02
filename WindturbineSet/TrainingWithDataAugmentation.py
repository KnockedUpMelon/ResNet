"""
Fine-tuning a pretrained ResNet on the small custom grayscale dataset (ratings 0-4).

Training setup (unchanged):
  - ImageNet-pretrained torchvision ResNet (1-channel adapted, new 5-class head with dropout)
  - differential learning rates (small for the backbone, larger for the new head), AdamW
  - backbone frozen for the first few epochs, then unfrozen
  - label smoothing and class-weighted loss
  - mixed precision on GPU, early stopping
  - checkpoint chosen by validation quadratic weighted kappa (QWK), which respects the 0-4 ordering
  - test set evaluated once at the end: accuracy, QWK, mean absolute error, confusion matrix

Data augmentation (new): random resized crop, flips, rotation, blur, brightness/contrast jitter,
Gaussian noise and random erasing. Applied to the training set only. Several of these are aimed at
stopping the model from latching onto the background.

Expects (next to this script, or edit the paths below):
    dataset/train|val|test/<0-4>/*.png
    mean_std.json                      (from compute_mean_std.py)

Requires torchvision >= 0.19 (v2.GaussianNoise).
Pretrained weights are downloaded once (~45 MB for resnet18).
For a fully offline machine, download the file elsewhere and set WEIGHTS_PATH.
"""

import json
import os
import random

# Workaround for "OMP: Error #15 ... libiomp5md.dll already initialized" (must be set before imports)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.transforms import v2
from PIL import Image
from tqdm import tqdm

# ----------------------------- Config -----------------------------
ARCH = "resnet18"          # resnet18, resnet34, resnet50
NUM_CLASSES = 5            # ratings 0-4
NUM_EPOCHS = 40
BATCH_SIZE = 32
SEED = 44
NUM_WORKERS = 2

PRETRAINED = True          # ImageNet weights (downloaded once)
WEIGHTS_PATH = None        # optional local .pth with torchvision weights, for offline use
FREEZE_EPOCHS = 3          # train only the new head for this many epochs first (0 = never freeze)

LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WEIGHT_DECAY = 1e-2
DROPOUT = 0.3
LABEL_SMOOTHING = 0.1
USE_CLASS_WEIGHTS = True   # weight the loss by inverse class frequency
PATIENCE = 12              # early stopping: epochs without improvement in val QWK
USE_AMP = True             # mixed precision (only active on GPU)

# --- Augmentation (training set only) ---
AUGMENT = True
HFLIP = True               # set False if left/right matters for the rating
VFLIP = True               # set False if up/down matters for the rating
CROP_SCALE = (0.8, 1.0)    # fraction of the image kept by the random crop; raise the lower bound
                           # (e.g. 0.8) if crops start cutting the damage out of the picture
CROP_RATIO = (0.8, 1.25)
ROTATION_DEG = 30
P_ROTATE = 0.5
P_BLUR = 0.3
P_NOISE = 0.3
NOISE_SIGMA = 0.03
P_ERASE = 0.0              # random erasing is OFF: a patch can hide the damage that decides the rating.
                           # If you turn it on, patches are filled with the dataset's mean gray, not black.
ERASE_SCALE = (0.02, 0.10)
BRIGHTNESS = 0.3
CONTRAST = 0.3

# --- Example images that show what the augmentation does (only when AUGMENT = True) ---
SAVE_AUG_EXAMPLES = True   # grid: each row = original image followed by several augmented versions
AUG_GRID_IMAGES = 6        # number of source images (rows) in the grid
AUG_GRID_VERSIONS = 5      # augmented versions per source image
EXPORT_EPOCH_IMAGES = False  # also save every augmented training image of one epoch as its own PNG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
STATS_JSON = os.path.join(BASE_DIR, "mean_std.json")
RUN_TAG = "aug" if AUGMENT else "noaug"     # appended to output file names so runs don't overwrite each other
CKPT_PATH = os.path.join(BASE_DIR, f"{ARCH}_ft_{RUN_TAG}_best.pt")
# -------------------------------------------------------------------

BUILDERS = {"resnet18": models.resnet18, "resnet34": models.resnet34, "resnet50": models.resnet50}


def build_model(pretrained=True):
    """torchvision ResNet with a 1-channel stem and a new NUM_CLASSES head."""
    use_download = pretrained and WEIGHTS_PATH is None
    model = BUILDERS[ARCH](weights="IMAGENET1K_V1" if use_download else None)
    if pretrained and WEIGHTS_PATH is not None:
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))

    # RGB -> 1 channel: sum the three input-channel filters so pretrained edge detectors still work
    old = model.conv1
    new = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                    padding=old.padding, bias=False)
    with torch.no_grad():
        new.weight.copy_(old.weight.sum(dim=1, keepdim=True))
    model.conv1 = new

    model.fc = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(model.fc.in_features, NUM_CLASSES))
    return model


def set_backbone_trainable(model, trainable):
    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad = trainable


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


def build_train_transform(mean, std, resize_hw, out_hw):
    """Training-time augmentation. Output: 1-channel float tensor, normalized with the dataset stats."""
    steps = [v2.Grayscale(num_output_channels=1)]
    if resize_hw is not None:
        steps.append(v2.Resize(resize_hw))                      # (height, width)

    # Random crop varies how much background is visible and where the blade sits in the frame
    steps.append(v2.RandomResizedCrop(out_hw, scale=CROP_SCALE, ratio=CROP_RATIO))
    if HFLIP:
        steps.append(v2.RandomHorizontalFlip())
    if VFLIP:
        steps.append(v2.RandomVerticalFlip())
    steps += [
        # rotation corners are filled with the dataset's mean gray instead of black
        v2.RandomApply([v2.RandomRotation(ROTATION_DEG, fill=int(round(mean * 255)))], p=P_ROTATE),
        v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 2.0))], p=P_BLUR),
        v2.ColorJitter(brightness=BRIGHTNESS, contrast=CONTRAST),   # saturation/hue are irrelevant in grayscale
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.RandomApply([v2.GaussianNoise(sigma=NOISE_SIGMA)], p=P_NOISE),
    ]
    if P_ERASE > 0:                                                 # off by default, see config
        steps.append(v2.RandomErasing(p=P_ERASE, scale=ERASE_SCALE, value=mean))
    steps.append(v2.Normalize((mean,), (std,)))
    return v2.Compose(steps)


def get_output_hw(resize_hw):
    """(height, width) the images have after resizing; read from the first training image if no resize is set."""
    if resize_hw is not None:
        return resize_hw
    probe = datasets.ImageFolder(os.path.join(DATA_DIR, "train"))
    with Image.open(probe.samples[0][0]) as im:
        w, h = im.size
    return (h, w)


def get_loaders(mean, std, resize_hw):
    base = [transforms.Grayscale(num_output_channels=1)]
    if resize_hw is not None:
        base.append(transforms.Resize(resize_hw))              # (height, width)
    norm = [transforms.ToTensor(), transforms.Normalize((mean,), (std,))]

    eval_tf = transforms.Compose(base + norm)
    if AUGMENT:
        train_tf = build_train_transform(mean, std, resize_hw, get_output_hw(resize_hw))
    else:
        train_tf = eval_tf

    sets = {
        "train": datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf),
        "val": datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=eval_tf),
        "test": datasets.ImageFolder(os.path.join(DATA_DIR, "test"), transform=eval_tf),
    }

    expected = [str(i) for i in range(NUM_CLASSES)]
    for name, ds in sets.items():
        if ds.classes != expected:
            raise SystemExit(f"'{name}' split has class folders {ds.classes}, expected {expected}. "
                             f"A rating is missing from this split; re-split the data or merge ratings.")

    split_info = {}
    for name, ds in sets.items():
        counts = np.bincount(ds.targets, minlength=NUM_CLASSES).tolist()
        split_info[name] = counts
        print(f"{name:5s}: {len(ds):4d} images, per rating {counts}")

    kw = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True,
              persistent_workers=NUM_WORKERS > 0)
    loaders = (
        torch.utils.data.DataLoader(sets["train"], shuffle=True, **kw),
        torch.utils.data.DataLoader(sets["val"], shuffle=False, **kw),
        torch.utils.data.DataLoader(sets["test"], shuffle=False, **kw),
    )
    train_counts = np.bincount(sets["train"].targets, minlength=NUM_CLASSES)
    return loaders, train_counts, split_info


def quadratic_weighted_kappa(preds, labels, n=NUM_CLASSES):
    """1 = perfect agreement, 0 = chance level. Large rating mistakes are penalized more."""
    obs = np.zeros((n, n))
    for t, p in zip(labels, preds):
        obs[t, p] += 1
    hist_t, hist_p = obs.sum(axis=1), obs.sum(axis=0)
    expected = np.outer(hist_t, hist_p) / max(obs.sum(), 1)
    idx = np.arange(n)
    weights = (idx[:, None] - idx[None, :]) ** 2 / (n - 1) ** 2
    denom = (weights * expected).sum()
    return 1.0 - (weights * obs).sum() / denom if denom > 0 else 0.0


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp,
                    epoch, num_epochs, frozen):
    model.train()
    if frozen:                                   # keep the frozen backbone's BatchNorm statistics fixed
        for name, m in model.named_children():
            if name != "fc":
                m.eval()
    running_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{num_epochs} [train]{' (backbone frozen)' if frozen else ''}")
    for inputs, labels in pbar:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=use_amp):
            outputs = model(inputs)
        loss = criterion(outputs.float(), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * inputs.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(loss=f"{running_loss / total:.3f}", acc=f"{100.0 * correct / total:.1f}%")

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp, desc="[val]"):
    model.eval()
    running_loss, total = 0.0, 0
    all_preds, all_labels = [], []

    for inputs, labels in tqdm(loader, desc=f"           {desc} ", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device, enabled=use_amp):
            outputs = model(inputs)
        loss = criterion(outputs.float(), labels)

        running_loss += loss.item() * inputs.size(0)
        total += labels.size(0)
        all_preds.append(outputs.argmax(1).cpu())
        all_labels.append(labels.cpu())

    return running_loss / total, torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def summarize(preds, labels):
    acc = 100.0 * (preds == labels).mean()
    mae = np.abs(preds - labels).mean()
    return acc, mae, quadratic_weighted_kappa(preds, labels)


def print_test_report(preds, labels):
    n = NUM_CLASSES
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1

    print("\nConfusion matrix (rows = true rating, columns = predicted rating):")
    print("      " + " ".join(f"{i:>4d}" for i in range(n)))
    for i in range(n):
        print(f"  {i:>2d}  " + " ".join(f"{v:>4d}" for v in cm[i]))

    acc, mae, qwk = summarize(preds, labels)
    within1 = (np.abs(preds - labels) <= 1).mean() * 100
    print(f"\nAccuracy: {acc:.2f}%")
    print(f"Quadratic weighted kappa: {qwk:.3f}")
    print(f"Mean absolute error (rating steps): {mae:.3f}")
    print(f"Predictions within +/-1 of the true rating: {within1:.1f}%")


def save_augmentation_examples(train_ds, mean, std, resize_hw):
    """
    Demonstrates the augmentation using the real training transform.
      - augmentation_examples.png: one row per source image = original, then several augmented versions
      - augmentation_epoch_examples/ (if EXPORT_EPOCH_IMAGES): one augmented version of every training
        image, i.e. exactly what the model sees in one epoch, named <index>_rating<label>.png
    Random state is restored afterwards, so this does not change how training itself runs.
    """
    from torchvision.utils import save_image

    out_hw = get_output_hw(resize_hw)
    orig_tf = transforms.Compose([transforms.Grayscale(num_output_channels=1),
                                  transforms.Resize(out_hw), transforms.ToTensor()])

    def undo_norm(x):
        return (x * std + mean).clamp(0, 1)

    py_state = random.getstate()
    with torch.random.fork_rng():
        torch.manual_seed(0)
        random.seed(0)

        idxs = random.sample(range(len(train_ds)), min(AUG_GRID_IMAGES, len(train_ds)))
        rows = []
        for i in idxs:
            with Image.open(train_ds.samples[i][0]) as im:
                rows.append(orig_tf(im))
            rows.extend(undo_norm(train_ds[i][0]) for _ in range(AUG_GRID_VERSIONS))
        grid_path = os.path.join(BASE_DIR, "augmentation_examples.png")
        save_image(torch.stack(rows), grid_path, nrow=AUG_GRID_VERSIONS + 1, padding=4, pad_value=1.0)
        print(f"Saved augmentation examples to {grid_path} (first column = original)")

        if EXPORT_EPOCH_IMAGES:
            out_dir = os.path.join(BASE_DIR, "augmentation_epoch_examples")
            os.makedirs(out_dir, exist_ok=True)
            for i in range(len(train_ds)):
                x, label = train_ds[i]
                save_image(undo_norm(x), os.path.join(out_dir, f"{i:04d}_rating{label}.png"))
            print(f"Saved {len(train_ds)} augmented images (one epoch) to {out_dir}/")
    random.setstate(py_state)


def save_test_report(preds, labels, test_loss, best_qwk, split_info, class_weights, path):
    """One image with the confusion matrix on the left and all printed numbers/settings on the right."""
    n = NUM_CLASSES
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    acc, mae, qwk = summarize(preds, labels)
    within1 = (np.abs(preds - labels) <= 1).mean() * 100

    fig, (ax_cm, ax_txt) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1, 1.15]})

    ax_cm.imshow(cm, cmap="Blues")
    thresh = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(n):
        for j in range(n):
            ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                       color="white" if cm[i, j] > thresh else "black")
    ax_cm.set_xticks(range(n))
    ax_cm.set_yticks(range(n))
    ax_cm.set_xlabel("Predicted rating")
    ax_cm.set_ylabel("True rating")
    ax_cm.set_title("Test confusion matrix")

    lines = [
        f"TEST RESULTS (best-val checkpoint)",
        f"  Test loss:                  {test_loss:.4f}",
        f"  Accuracy:                   {acc:.2f}%",
        f"  Quadratic weighted kappa:   {qwk:.3f}",
        f"  Mean absolute error:        {mae:.3f} rating steps",
        f"  Within +/-1 of true rating: {within1:.1f}%",
        f"  Best val QWK:               {best_qwk:.3f}",
        "",
        "DATA (images per rating 0-%d)" % (n - 1),
    ]
    for name in ("train", "val", "test"):
        c = split_info[name]
        lines.append(f"  {name:<5s} {sum(c):>4d} total  {c}")
    if class_weights is not None:
        lines.append(f"  class weights: {[round(float(x), 2) for x in class_weights]}")
    lines += [
        "",
        "SETTINGS",
        f"  {ARCH}, pretrained={PRETRAINED}, epochs<={NUM_EPOCHS}, batch={BATCH_SIZE}, seed={SEED}",
        f"  lr backbone/head: {LR_BACKBONE} / {LR_HEAD}, weight decay {WEIGHT_DECAY}",
        f"  frozen epochs {FREEZE_EPOCHS}, dropout {DROPOUT}, label smoothing {LABEL_SMOOTHING}",
        f"  augmentation: {'ON' if AUGMENT else 'OFF'}",
    ]
    if AUGMENT:
        lines += [
            f"    crop scale {CROP_SCALE}, hflip {HFLIP}, vflip {VFLIP}",
            f"    rotation {ROTATION_DEG} deg (p={P_ROTATE}), blur p={P_BLUR}",
            f"    brightness/contrast {BRIGHTNESS}/{CONTRAST}, noise p={P_NOISE}, erase p={P_ERASE}",
        ]
    ax_txt.axis("off")
    ax_txt.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=10)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved test report image to {path}")


def save_epoch_log(history, path):
    """Image of the per-epoch table that is printed during training (best epoch by val QWK highlighted)."""
    cols = ["Epoch", "Train loss", "Train acc %", "Val loss", "Val acc %", "Val MAE", "Val QWK"]
    rows = [[r["epoch"], f"{r['train_loss']:.4f}", f"{r['train_acc']:.2f}", f"{r['val_loss']:.4f}",
             f"{r['val_acc']:.2f}", f"{r['val_mae']:.3f}", f"{r['val_qwk']:.3f}"] for r in history]
    best = int(np.argmax([r["val_qwk"] for r in history]))

    fig, ax = plt.subplots(figsize=(10, 0.32 * (len(rows) + 1) + 1.0))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.3)
    for c in range(len(cols)):
        tbl[0, c].set_facecolor("#dddddd")
        tbl[best + 1, c].set_facecolor("#cfe8cf")
    ax.set_title(f"Training log (green = best val QWK, epoch {history[best]['epoch']})")

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved epoch log image to {path}")


def plot_history(train_losses, val_losses, train_accs, val_accs, val_qwks):
    plt.figure(figsize=(16, 5))

    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label="Train loss")
    plt.plot(val_losses, label="Val loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(train_accs, label="Train accuracy")
    plt.plot(val_accs, label="Val accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(val_qwks, label="Val QWK")
    plt.xlabel("Epochs")
    plt.ylabel("Kappa")
    plt.title("Val quadratic weighted kappa")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, f"training_curves_ft_{RUN_TAG}.png"), dpi=120)
    plt.show()


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = USE_AMP and device == "cuda"
    print(f"Fine-tuning {ARCH} on {device} (pretrained={PRETRAINED}, mixed precision={use_amp})")

    mean, std, resize_hw = load_stats()
    print(f"Normalization: mean={mean:.4f}, std={std:.4f}, resize (H, W)={resize_hw}")

    model = build_model(pretrained=PRETRAINED).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    (train_loader, val_loader, test_loader), train_counts, split_info = get_loaders(mean, std, resize_hw)

    if AUGMENT and SAVE_AUG_EXAMPLES:
        save_augmentation_examples(train_loader.dataset, mean, std, resize_hw)

    weight = None
    w = None
    if USE_CLASS_WEIGHTS:
        w = train_counts.sum() / (NUM_CLASSES * np.maximum(train_counts, 1))
        weight = torch.tensor(w, dtype=torch.float32, device=device)
        print("Class weights:", [round(float(x), 2) for x in w])
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=LABEL_SMOOTHING)

    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("fc.")]
    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": LR_BACKBONE},
        {"params": head_params, "lr": LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    freeze = PRETRAINED and FREEZE_EPOCHS > 0
    if freeze:
        set_backbone_trainable(model, False)

    train_losses, val_losses, train_accs, val_accs, val_qwks = [], [], [], [], []
    history = []
    best_qwk, epochs_without_improvement = -float("inf"), 0

    for epoch in range(NUM_EPOCHS):
        if freeze and epoch == FREEZE_EPOCHS:
            set_backbone_trainable(model, True)
            freeze = False
            print("Backbone unfrozen.")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler,
                                                device, use_amp, epoch, NUM_EPOCHS, freeze)
        val_loss, preds, labels = evaluate(model, val_loader, criterion, device, use_amp, "[val] ")
        val_acc, val_mae, val_qwk = summarize(preds, labels)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        val_qwks.append(val_qwk)
        history.append(dict(epoch=epoch + 1, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc, val_mae=val_mae, val_qwk=val_qwk))

        if val_qwk > best_qwk:
            best_qwk = val_qwk
            epochs_without_improvement = 0
            torch.save(model.state_dict(), CKPT_PATH)
            marker = "  <- best"
        else:
            epochs_without_improvement += 1
            marker = ""

        print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"Val MAE: {val_mae:.3f} | Val QWK: {val_qwk:.3f}{marker}")

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping: no improvement in val QWK for {PATIENCE} epochs.")
            break

    print(f"\nBest val QWK: {best_qwk:.3f}")

    # Final, one-time evaluation on the test set with the best (by val QWK) checkpoint
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    test_loss, preds, labels = evaluate(model, test_loader, criterion, device, use_amp, "[test]")
    print(f"\nTEST results (best-val checkpoint), test loss {test_loss:.4f}")
    print_test_report(preds, labels)

    # Save the printed results as images (before plotting, so a plotting problem can't cost you these)
    save_test_report(preds, labels, test_loss, best_qwk, split_info, w,
                     os.path.join(BASE_DIR, f"test_report_ft_{RUN_TAG}.png"))
    save_epoch_log(history, os.path.join(BASE_DIR, f"epoch_log_ft_{RUN_TAG}.png"))

    # Plot last, so a plotting problem can never cost you the results above
    plot_history(train_losses, val_losses, train_accs, val_accs, val_qwks)


if __name__ == "__main__":
    main()