"""
Evaluate the trained ResNet on the held-out test split (ratings 0-4).

Reuses the model definitions, settings and normalization stats from train_resnet.py
(rename the import below if your training script has a different file name).
"""

import csv
import math
import os
import random

# Same OpenMP workaround as in the training script; must be set before the imports below.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from PIL import Image

#from WindTurbineTrainingTest import ARCHS, ARCH, NUM_CLASSES, DATA_DIR, load_stats, print_test_report, BASE_DIR, DATA_DIR, STATS_JSON #For own AI
from TrainingWithDataAugmentation import build_model, ARCH, NUM_CLASSES, DATA_DIR, CKPT_PATH, load_stats, print_test_report #from pretrained model



# ----------------------------- Config -----------------------------
SPLIT = "test"                      # "test" (final result) or "val"
#CHECKPOINT = os.path.join(BASE_DIR, f"{ARCH}_bestWTV1.pt") #Name of the trained model checkpoint to load (must match the training script)
CHECKPOINT = CKPT_PATH #for pretrained model
BATCH_SIZE = 32
# -------------------------------------------------------------------

CLASSES = [str(i) for i in range(NUM_CLASSES)]        # ratings 0-4
MEAN, STD, RESIZE_HW = load_stats()

_steps = [transforms.Grayscale(num_output_channels=1)]
if RESIZE_HW is not None:
    _steps.append(transforms.Resize(RESIZE_HW))        # (height, width), same as training
transform = transforms.Compose(_steps + [transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])


#def load_model(device): # For own AI
#    model = ARCHS[ARCH](img_channels=1, num_classes=NUM_CLASSES)
#    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
#    return model.to(device).eval()

def load_model(device): # Load the trained model from disk and return it in evaluation mode. The model is built with the same architecture as used in training, but without downloading pretrained weights (the weights are loaded from the checkpoint instead).
    model = build_model(pretrained=False)      # no download needed when loading your own weights
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    return model.to(device).eval()

def load_dataset():
    ds = datasets.ImageFolder(os.path.join(DATA_DIR, SPLIT), transform=transform)
    if ds.classes != CLASSES:
        raise SystemExit(f"'{SPLIT}' split has class folders {ds.classes}, expected {CLASSES}. "
                         f"A rating is missing from this split.")
    return ds


@torch.no_grad()
def predict_all(model, ds, device):
    """Predicted rating, confidence and true rating for every image in the dataset (in dataset order)."""
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    preds, confs, labels = [], [], []
    for inputs, y in loader:
        probs = torch.softmax(model(inputs.to(device)), dim=1).cpu()
        conf, pred = probs.max(1)
        preds.append(pred)
        confs.append(conf)
        labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(confs).numpy(), torch.cat(labels).numpy()


def evaluate_testset(model, device, ds):
    """Overall and per-rating accuracy, confusion matrix, MAE, and a per-image CSV."""
    preds, confs, labels = predict_all(model, ds, device)

    total = np.bincount(labels, minlength=NUM_CLASSES)
    correct = np.bincount(labels[preds == labels], minlength=NUM_CLASSES)

    print(f"Split: {SPLIT} ({len(ds)} images)")
    print(f"Overall accuracy: {100 * correct.sum() / total.sum():.2f}%\n")
    print("Per-rating accuracy:")
    for i, name in enumerate(CLASSES):
        acc = 100 * correct[i] / total[i] if total[i] else float("nan")
        print(f"  rating {name}: {acc:5.1f}%  ({correct[i]}/{total[i]})")

    print_test_report(preds, labels)

    with open("predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "true_rating", "predicted_rating", "confidence", "correct"])
        for (path, _), t, p, c in zip(ds.samples, labels, preds, confs):
            writer.writerow([os.path.basename(path), t, p, f"{c:.3f}", int(t == p)])
    print("\nPer-image results saved to predictions.csv")
    return preds, confs, labels


def show_predictions(ds, preds, confs, labels, n=12, only_wrong=False, seed=0):
    """Save a grid of images with predicted vs true rating.

    The dataset is sorted by rating, so images are picked at random (not the first n),
    otherwise the grid would show only rating 0.
    """
    idx = [i for i in range(len(ds)) if (preds[i] != labels[i] or not only_wrong)]
    random.Random(seed).shuffle(idx)
    idx = idx[:n]
    if not idx:
        print("No images to show.")
        return

    cols = 4
    rows = math.ceil(len(idx) / cols)
    plt.figure(figsize=(14, 3.2 * rows))
    for k, i in enumerate(idx):
        img, _ = ds[i]
        shown = (img * STD + MEAN).squeeze(0)            # undo normalization
        plt.subplot(rows, cols, k + 1)
        plt.imshow(shown, cmap="gray", vmin=0, vmax=1)
        color = "green" if preds[i] == labels[i] else "red"
        plt.title(f"pred {preds[i]} ({confs[i]:.0%})\ntrue: {labels[i]}", color=color, fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("predictions.png", dpi=120)
    plt.show()


@torch.no_grad()
def predict_image(model, device, path):
    """Rate a single image file. It gets the same grayscale + resize + normalization as training."""
    img = Image.open(path)
    probs = torch.softmax(model(transform(img).unsqueeze(0).to(device)), dim=1)[0]
    top = probs.topk(min(3, NUM_CLASSES))
    for p, idx in zip(top.values, top.indices):
        print(f"  rating {CLASSES[idx]}: {p:.1%}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)
    ds = load_dataset()

    preds, confs, labels = evaluate_testset(model, device, ds)
    show_predictions(ds, preds, confs, labels)                       # random sample
    # show_predictions(ds, preds, confs, labels, only_wrong=True)    # only the mistakes

    # predict_image(model, device, "my_frame.png")   # uncomment to rate your own image


if __name__ == "__main__":
    main()