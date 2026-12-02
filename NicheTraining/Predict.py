"""
Evaluate the trained ResNet on the held-out test split.

Uses the model definition, settings, checkpoint and normalization statistics
from NicheTraining.py.

Outputs:
    predictions.csv  - one row per test image
    predictions.png  - image grid with predicted vs. true ratings

Expected structure:
    project/
        NicheTraining.py
        predict.py
        mean_std.json
        <checkpoint>.pt
        dataset/
            test/
                0/
                1/
                2/
                3/
                4/
"""

import csv
import math
import os
import random

# Same OpenMP workaround as in the training script.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from PIL import Image

# Import the settings and model from the training script.
import NicheTraining as training


# ----------------------------- Config -----------------------------

SPLIT = "test"                  # "test" or "val"
BATCH_SIZE = 32
NUM_WORKERS = 0

N_SHOW = 12                     # Number of images in predictions.png
ONLY_WRONG = False              # True = show only incorrectly predicted images
RANDOM_SEED = 0

CSV_PATH = os.path.join(training.BASE_DIR, f"{SPLIT}_predictions.csv")
IMAGE_PATH = os.path.join(training.BASE_DIR, f"{SPLIT}_predictions.png")

# ------------------------------------------------------------------

NUM_RATINGS = training.NUM_RATINGS
NUM_GROUPS = training.NUM_GROUPS
TRAIN_CLASSES = training.TRAIN_CLASSES
GROUP_NAMES = training.GROUP_NAMES
RATING_TO_GROUP = np.array(training.RATING_TO_GROUP)
CLASSES = [str(i) for i in range(NUM_RATINGS)]

MEAN, STD, RESIZE_HW = training.load_stats()

_steps = [transforms.Grayscale(num_output_channels=1)]
if RESIZE_HW is not None:
    _steps.append(transforms.Resize(RESIZE_HW))

# Same preprocessing as validation/test during training; no augmentation.
transform = transforms.Compose(
    _steps + [
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,))
    ]
)


def load_model(device):
    """Load the selected checkpoint using the original training architecture."""
    model = training.build_model(pretrained=False)
    state = torch.load(training.CKPT_PATH, map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_dataset():
    """Load the requested split without changing the original 0-4 labels."""
    split_dir = os.path.join(training.DATA_DIR, SPLIT)
    ds = datasets.ImageFolder(split_dir, transform=transform)

    if ds.classes != CLASSES:
        raise SystemExit(
            f"'{SPLIT}' split has class folders {ds.classes}, expected {CLASSES}. "
            "A rating folder may be missing."
        )
    return ds


@torch.no_grad()
def predict_all(model, ds, device):
    """
    Predict every image in dataset order.

    Fine mode:
        The model predicts ratings 0-4. Group probabilities are calculated
        by adding the probabilities for ratings 1, 2 and 3.

    Grouped mode:
        The model predicts groups 0, 1-3 and 4 directly.
    """
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    class_probs_all = []
    group_probs_all = []

    for inputs, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        outputs = model(inputs)
        class_probs = torch.softmax(outputs.float(), dim=1).cpu().numpy()

        if TRAIN_CLASSES == "fine":
            group_probs = np.column_stack([
                class_probs[:, 0],
                class_probs[:, 1] + class_probs[:, 2] + class_probs[:, 3],
                class_probs[:, 4]
            ])
        else:
            group_probs = class_probs

        class_probs_all.append(class_probs)
        group_probs_all.append(group_probs)

    class_probs_all = np.concatenate(class_probs_all, axis=0)
    group_probs_all = np.concatenate(group_probs_all, axis=0)

    labels = np.asarray(ds.targets, dtype=int)

    if TRAIN_CLASSES == "fine":
        preds = class_probs_all.argmax(axis=1)
        confs = class_probs_all.max(axis=1)
    else:
        # A grouped model cannot distinguish between ratings 1, 2 and 3.
        preds = None
        confs = group_probs_all.max(axis=1)

    group_preds = group_probs_all.argmax(axis=1)
    group_labels = RATING_TO_GROUP[labels]

    return (
        preds,
        confs,
        labels,
        class_probs_all,
        group_preds,
        group_labels,
        group_probs_all
    )


def quadratic_weighted_kappa(preds, labels, n=NUM_GROUPS):
    """Quadratic weighted kappa: 1 = perfect agreement."""
    obs = np.zeros((n, n), dtype=np.float64)

    for true, pred in zip(labels, preds):
        obs[int(true), int(pred)] += 1

    hist_true = obs.sum(axis=1)
    hist_pred = obs.sum(axis=0)
    expected = np.outer(hist_true, hist_pred) / max(obs.sum(), 1)

    idx = np.arange(n)
    weights = (idx[:, None] - idx[None, :]) ** 2 / (n - 1) ** 2
    denominator = (weights * expected).sum()

    if denominator == 0:
        return 0.0

    return float(1.0 - (weights * obs).sum() / denominator)


def evaluate_testset(
    ds, preds, confs, labels, class_probs,
    group_preds, group_labels, group_probs
):
    """Print metrics and save one CSV row per image."""

    print(f"\nSplit: {SPLIT} ({len(ds)} images)")
    print(f"Training mode: {TRAIN_CLASSES}")

    if TRAIN_CLASSES == "fine":
        total = np.bincount(labels, minlength=NUM_RATINGS)
        correct = np.bincount(
            labels[preds == labels],
            minlength=NUM_RATINGS
        )

        print(f"\nOverall rating accuracy: {100 * correct.sum() / total.sum():.2f}%")
        print("\nPer-rating accuracy:")

        for i, name in enumerate(CLASSES):
            acc = 100 * correct[i] / total[i] if total[i] else float("nan")
            print(f"  rating {name}: {acc:5.1f}% ({correct[i]}/{total[i]})")

    group_correct = group_preds == group_labels
    group_accuracy = 100 * group_correct.mean()
    group_mae = np.abs(group_preds - group_labels).mean()
    group_qwk = quadratic_weighted_kappa(group_preds, group_labels)

    print("\nGroup evaluation (0 | 1-3 | 4):")
    print(f"Group accuracy: {group_accuracy:.2f}%")
    print(f"Quadratic weighted kappa: {group_qwk:.3f}")
    print(f"Mean absolute error: {group_mae:.3f} group steps")

    cm = np.zeros((NUM_GROUPS, NUM_GROUPS), dtype=int)
    for true, pred in zip(group_labels, group_preds):
        cm[true, pred] += 1

    print("\nGroup confusion matrix (rows = true, columns = predicted):")
    print("          " + " ".join(f"{name:>6}" for name in GROUP_NAMES))
    for name, row in zip(GROUP_NAMES, cm):
        print(f"{name:>8}  " + " ".join(f"{value:6d}" for value in row))

    # Save the per-image predictions.
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)

        if TRAIN_CLASSES == "fine":
            writer.writerow([
                "image",
                "true_rating",
                "predicted_rating",
                "confidence",
                "correct",
                "true_group",
                "predicted_group",
                "probability_group_0",
                "probability_group_1_3",
                "probability_group_4"
            ])

            for i, ((path, _), true, pred, conf, gp) in enumerate(
                zip(ds.samples, labels, preds, confs, group_probs)
            ):
                writer.writerow([
                    os.path.basename(path),
                    int(true),
                    int(pred),
                    f"{conf:.4f}",
                    int(true == pred),
                    GROUP_NAMES[int(RATING_TO_GROUP[true])],
                    GROUP_NAMES[int(group_preds[i])],
                    f"{gp[0]:.4f}",
                    f"{gp[1]:.4f}",
                    f"{gp[2]:.4f}"
                ])
        else:
            writer.writerow([
                "image",
                "true_rating",
                "predicted_rating",
                "confidence",
                "true_group",
                "predicted_group",
                "probability_group_0",
                "probability_group_1_3",
                "probability_group_4"
            ])

            for i, ((path, _), true, conf, gp) in enumerate(
                zip(ds.samples, labels, confs, group_probs)
            ):
                writer.writerow([
                    os.path.basename(path),
                    int(true),
                    "",
                    f"{conf:.4f}",
                    GROUP_NAMES[int(RATING_TO_GROUP[true])],
                    GROUP_NAMES[int(group_preds[i])],
                    f"{gp[0]:.4f}",
                    f"{gp[1]:.4f}",
                    f"{gp[2]:.4f}"
                ])

    print(f"\nPer-image results saved to: {CSV_PATH}")


def show_predictions(
    ds, preds, confs, labels, group_preds,
    group_labels, n=N_SHOW, only_wrong=ONLY_WRONG, seed=RANDOM_SEED
):
    """
    Save a grid of test images with predicted vs. true rating.

    Correct predictions are green; incorrect predictions are red.
    Images are selected randomly because ImageFolder sorts by rating.
    """
    if TRAIN_CLASSES == "fine":
        candidates = [
            i for i in range(len(ds))
            if (preds[i] != labels[i] or not only_wrong)
        ]
    else:
        candidates = [
            i for i in range(len(ds))
            if (group_preds[i] != group_labels[i] or not only_wrong)
        ]

    random.Random(seed).shuffle(candidates)
    idx = candidates[:n]

    if not idx:
        print("No images to show.")
        return

    cols = 4
    rows = math.ceil(len(idx) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.2 * rows))
    axes = np.asarray(axes).reshape(-1)

    for k, i in enumerate(idx):
        img, _ = ds[i]
        shown = (img * STD + MEAN).squeeze(0).clamp(0, 1)

        axes[k].imshow(shown, cmap="gray", vmin=0, vmax=1)

        if TRAIN_CLASSES == "fine":
            correct = preds[i] == labels[i]
            title = (
                f"pred: {preds[i]} ({confs[i]:.0%})\n"
                f"true: {labels[i]}"
            )
        else:
            correct = group_preds[i] == group_labels[i]
            title = (
                f"pred group: {GROUP_NAMES[group_preds[i]]} "
                f"({confs[i]:.0%})\n"
                f"true group: {GROUP_NAMES[group_labels[i]]}"
            )

        axes[k].set_title(
            title,
            color="green" if correct else "red",
            fontsize=9
        )
        axes[k].axis("off")

    # Hide unused subplot positions.
    for k in range(len(idx), len(axes)):
        axes[k].axis("off")

    fig.suptitle(f"{SPLIT.capitalize()} predictions", fontsize=14)
    fig.tight_layout()
    fig.savefig(IMAGE_PATH, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print(f"Prediction image saved to: {IMAGE_PATH}")


@torch.no_grad()
def predict_image(model, device, path):
    """Predict one external image using the same preprocessing."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        x = transform(img).unsqueeze(0).to(device)

    probs = torch.softmax(model(x).float(), dim=1)[0].cpu()

    if TRAIN_CLASSES == "fine":
        top = probs.topk(min(3, NUM_RATINGS))
        print(f"\nPredictions for {path}:")
        for probability, rating in zip(top.values, top.indices):
            print(f"  rating {int(rating)}: {float(probability):.1%}")
    else:
        print(f"\nPredictions for {path}:")
        for i, probability in enumerate(probs):
            print(f"  group {GROUP_NAMES[i]}: {float(probability):.1%}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model(device)
    ds = load_dataset()

    (
        preds,
        confs,
        labels,
        class_probs,
        group_preds,
        group_labels,
        group_probs
    ) = predict_all(model, ds, device)

    evaluate_testset(
        ds, preds, confs, labels, class_probs,
        group_preds, group_labels, group_probs
    )

    show_predictions(
        ds, preds, confs, labels,
        group_preds, group_labels
    )

    # Uncomment to predict an individual image:
    # predict_image(model, device, "my_frame.png")


if __name__ == "__main__":
    main()
