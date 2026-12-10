"""
Evaluate the trained ResNet at BOTH levels:
    - individual ratings 0-4     (only if the model was trained with TRAIN_CLASSES = "fine")
    - groups 0 | 1-3 | 4         (see GROUP_DECISION for how the winning group is chosen)

Two kinds of data can be evaluated (RUN_MODE):
    "internal"  : the SPLIT (test/val) of the dataset folder from NicheTraining.py, as before
    "external"  : image folders that were never used during development, each with a CSV that holds the
                  true rating of every image (EXTERNAL_SETS below), optionally also all of them combined
    "both"      : both of the above

Every evaluation is repeated N_RUNS times (one run per seed in SEEDS). Every run gets its own folder with
its CSV, report image, prediction pages and runtime.

NOTHING OF THE OLD TESTS IS TOUCHED when RUN_MODE = "external": all external results are written to
<RUN_DIR>/External/<set name>/..., a folder that did not exist before.

Usage:
    python predict_external.py                      evaluate according to RUN_MODE
    python predict_external.py img.png folder/ ...  predict single images / all images in folders

Outputs for RUN_MODE = "external" (inside RUN_DIR):
    External/
        <set name>/
            Run_01_seed_<seed>/
                <set name>_predictions.csv        one row per image: ratings, groups and all probabilities
                <set name>_predictions/           pages of images, predicted vs. true
                <set name>_prediction_report.png  confusion matrices + all metrics as one image
                runtime.txt
            Run_02_seed_<seed>/ ...
            <set name>_runs_summary.csv           one row per run
        Combined/ ...                             all external sets together (COMBINE_EXTERNAL)
        datasets_comparison.csv                   one row per evaluated set: accuracy, kappa, ...
"""

import csv
import glob
import math
import os
import random
import re
import sys
import time
from datetime import datetime

# Same OpenMP workaround as in the training script.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from PIL import Image

# Settings, model and statistics come from the training script.
import NicheTraining as training


# ----------------------------- Config -----------------------------
RUN_MODE = "external"           # "internal" (test/val split), "external" (your new image sets) or "both"

SPLIT = "test"                  # internal split: "test" or "val" (val was used to pick the checkpoint)
RUN_DIR = "/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_Cropped/Seed 61696"
                                # folder of the training run to evaluate. None = the most recent run; or a
                                # folder such as r"Nikolajs modeller\Seed 13491" (relative to this script
                                # or a full path)

# --- External image sets: one entry per folder + CSV ---
#   name       : used for the output folder and file names (letters, digits, - and _ only)
#   image_dir  : folder with the images (sub folders are searched too)
#   csv_path   : CSV with one row per image
#   file_col   : name of the CSV column with the image file name (None = first column)
#   label_col  : name of the CSV column with the TRUE RATING 0-4 (None = second column)
# The script prints the columns it picked, so check that line the first time you run it.
EXTERNAL_SETS = [
    dict(name="Vores Cropped Reshore Billeder", image_dir="/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Vores Cropped Reshore billeder", csv_path="/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Vores Cropped Reshore billeder/Ratings.csv",
         file_col=Name, label_col=Rating),
    dict(name="Vores Originale Reshore Billeder", image_dir="/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Vores Originale Reshore billeder", csv_path="/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Vores Originale Reshore billeder/Ratings.csv",
         file_col=Name, label_col=Rating),
]
COMBINE_EXTERNAL = True         # also evaluate all external sets together as one big set ("Combined")

# --- Repeated runs ---
N_RUNS = 10
SEEDS = list(range(1, N_RUNS + 1))   # one seed per run, e.g. [13491, 61696, ...] also works
assert len(SEEDS) == N_RUNS, "SEEDS must contain exactly N_RUNS seeds"

# --- Memory (Jetson) ---
BATCH_SIZE = 1                  # raise to 2 or 4 if there is memory left (watch tegrastats / jtop)
NUM_WORKERS = 0
USE_FP16 = False                # True = half precision: about half the activation memory and faster on
                                # Jetson. Compare the metrics with an FP32 run before trusting it.

# --- Prediction pages (images with predicted vs. true labels) ---
N_SHOW = 40                     # None = show ALL images of the set; a number = only that many images
IMAGES_PER_PAGE = 20            # images per page; every page is saved as its own PNG (4 columns)
ORDER = "random"                # order of the images:
                                #   "true_rating" : by true rating 0-4, then by file name
                                #   "wrong_first" : incorrectly predicted images first, then the correct ones
                                #   "random"      : random order, different for every seed
ONLY_WRONG = False              # True = show only incorrectly predicted images
WRONG_LEVEL = "rating"          # what "wrong" means for ONLY_WRONG / "wrong_first" in fine mode: "rating" or "group"

# How the group is decided when the model was trained on ratings ("fine"):
#   "sum"        : the group with the highest SUMMED probability (e.g. P(1-3) = P1 + P2 + P3)
#   "top_rating" : the group that the single most likely rating belongs to
GROUP_DECISION = "top_rating"  # "sum" or "top_rating"

assert RUN_MODE in ("internal", "external", "both"), "RUN_MODE must be 'internal', 'external' or 'both'"
assert ORDER in ("true_rating", "wrong_first", "random"), "ORDER must be 'true_rating', 'wrong_first' or 'random'"
assert GROUP_DECISION in ("sum", "top_rating"), "GROUP_DECISION must be 'sum' or 'top_rating'"

if RUN_DIR is None:
    RUN_DIR = training.latest_run_dir()
elif not os.path.isabs(RUN_DIR):
    RUN_DIR = os.path.join(training.BASE_DIR, RUN_DIR)
CKPT_PATH = os.path.join(RUN_DIR, os.path.basename(training.CKPT_PATH))
EXTERNAL_DIR = os.path.join(RUN_DIR, "External")        # all external results live here
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
# ------------------------------------------------------------------

# Never open plot windows: the script runs many times in a row (and often over SSH without a display).
matplotlib.use("Agg")
torch.backends.cudnn.benchmark = False      # benchmark mode can try algorithms with huge workspace buffers

NUM_RATINGS = training.NUM_RATINGS
NUM_GROUPS = training.NUM_GROUPS
TRAIN_CLASSES = training.TRAIN_CLASSES
GROUP_NAMES = training.GROUP_NAMES
RATING_TO_GROUP = np.array(training.RATING_TO_GROUP)
GROUP_MATRIX = np.asarray(training.GROUP_MATRIX, dtype=np.float32)    # (network classes, groups)
FINE = TRAIN_CLASSES == "fine"
RATING_NAMES = [str(i) for i in range(NUM_RATINGS)]

MEAN, STD, RESIZE_HW = training.load_stats()

_steps = [transforms.Grayscale(num_output_channels=1)]
if RESIZE_HW is not None:
    _steps.append(transforms.Resize(RESIZE_HW))

# Same preprocessing as validation/test during training; no augmentation.
transform = transforms.Compose(_steps + [transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])


# ----------------------- Loading and prediction -----------------------
def load_model(device):
    """Load the selected checkpoint using the original training architecture."""
    if not os.path.isfile(CKPT_PATH):
        raise SystemExit(f"Checkpoint not found: {CKPT_PATH}\n"
                         "The file name depends on ARCH, TRAIN_CLASSES and AUGMENT in the training script. "
                         "Train first, set them to match the checkpoint you have, or point RUN_DIR at its folder.")
    model = training.build_model(pretrained=False)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True))
    model = model.to(device).eval()
    if USE_FP16 and device.type == "cuda":
        model = model.half()
    return model


def prepare_input(x, device):
    """Move a batch to the device and cast it to the model's precision."""
    x = x.to(device, non_blocking=True)
    if USE_FP16 and device.type == "cuda":
        x = x.half()
    return x


def load_internal_dataset():
    """The SPLIT of the training dataset folder with the ORIGINAL 0-4 labels (no target mapping)."""
    ds = datasets.ImageFolder(os.path.join(training.DATA_DIR, SPLIT), transform=transform)
    if ds.classes != RATING_NAMES:
        raise SystemExit(f"'{SPLIT}' split has class folders {ds.classes}, expected {RATING_NAMES}. "
                         "A rating folder may be missing.")
    return ds


class CsvImageDataset(torch.utils.data.Dataset):
    """Images with labels from a CSV. Has .samples and .targets like ImageFolder, so the rest of the script
    does not care where the images come from."""

    def __init__(self, samples, tf):
        self.samples = samples                          # list of (path, rating)
        self.targets = [label for _, label in samples]
        self.tf = tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as img:
            return self.tf(img.convert("L")), label


def read_csv_samples(cfg):
    """Match the rows of one CSV to the image files of its folder -> list of (path, rating)."""
    name, image_dir, csv_path = cfg["name"], cfg["image_dir"], cfg["csv_path"]
    if not os.path.isdir(image_dir):
        raise SystemExit(f"[{name}] image folder not found: {image_dir}\nEdit EXTERNAL_SETS in the config.")
    if not os.path.isfile(csv_path):
        raise SystemExit(f"[{name}] CSV not found: {csv_path}\nEdit EXTERNAL_SETS in the config.")

    # Index every image of the folder by file name and by file name without extension.
    by_name, by_stem = {}, {}
    for folder, _, names in os.walk(image_dir):
        for n in sorted(names):
            if n.lower().endswith(IMAGE_EXTENSIONS):
                p = os.path.join(folder, n)
                by_name.setdefault(n.lower(), p)
                by_stem.setdefault(os.path.splitext(n)[0].lower(), p)

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(f, dialect=dialect)
        fields = reader.fieldnames or []
        rows = list(reader)
    if len(fields) < 2:
        raise SystemExit(f"[{name}] the CSV needs at least two columns (file name, rating); found: {fields}")

    file_col = cfg.get("file_col") or fields[0]
    label_col = cfg.get("label_col") or fields[1]
    for col in (file_col, label_col):
        if col not in fields:
            raise SystemExit(f"[{name}] column '{col}' not in the CSV. Columns found: {fields}")
    print(f"[{name}] CSV columns: {fields} -> file name = '{file_col}', rating = '{label_col}'")

    samples, missing, bad_label, used = [], [], 0, set()
    for row in rows:
        raw_name = (row.get(file_col) or "").strip()
        key = os.path.basename(raw_name.replace("\\", "/")).lower()
        path = by_name.get(key) or by_stem.get(os.path.splitext(key)[0])
        if path is None:
            missing.append(raw_name)
            continue
        try:
            label = int(round(float(str(row.get(label_col)).strip().replace(",", "."))))
        except ValueError:
            bad_label += 1
            continue
        if not 0 <= label < NUM_RATINGS:
            bad_label += 1
            continue
        if path in used:                                # same image listed twice: keep the first row
            continue
        used.add(path)
        samples.append((path, label))

    print(f"[{name}] {len(rows)} CSV rows, {len(samples)} matched to images")
    if missing:
        print(f"[{name}] WARNING: {len(missing)} CSV rows have no image in the folder (skipped), "
              f"e.g. {missing[:3]}")
    if bad_label:
        print(f"[{name}] WARNING: {bad_label} CSV rows have a missing or invalid rating (skipped); "
              f"valid ratings are 0-{NUM_RATINGS - 1}")
    unlabeled = len(set(by_name.values()) - used)
    if unlabeled:
        print(f"[{name}] note: {unlabeled} images in the folder are not in the CSV and are not evaluated")
    if not samples:
        raise SystemExit(f"[{name}] no images could be matched to the CSV, nothing to evaluate.")
    return samples


def sort_samples(samples):
    """Same order as ImageFolder: by rating, then by file name."""
    return sorted(samples, key=lambda s: (s[1], os.path.basename(s[0]).lower()))


def make_csv_dataset(samples):
    return CsvImageDataset(sort_samples(samples), transform)


@torch.no_grad()
def predict_probs(model, ds, device):
    """Softmax probabilities of the network for every image, in dataset order: (N, network classes)."""
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                                         num_workers=NUM_WORKERS, pin_memory=False)
    out = []
    for inputs, _ in loader:
        logits = model(prepare_input(inputs, device)).float()
        out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def analyse(class_probs):
    """
    Network probabilities -> predictions at both levels.
    Group probability = sum of the probabilities of the ratings in the group (identity if trained on groups).
    With GROUP_DECISION = "sum" the winning group can differ from the group of the top rating.
    """
    group_probs = class_probs @ GROUP_MATRIX
    res = dict(group_probs=group_probs, group_preds=group_probs.argmax(1),
               group_conf=group_probs.max(1), rating_probs=None, rating_preds=None, rating_conf=None)
    if FINE:
        res.update(rating_probs=class_probs, rating_preds=class_probs.argmax(1), rating_conf=class_probs.max(1))
        if GROUP_DECISION == "top_rating":
            res["group_preds"] = RATING_TO_GROUP[res["rating_preds"]]
            res["group_conf"] = group_probs[np.arange(len(group_probs)), res["group_preds"]]
    return res


# ----------------------- Metrics -----------------------
def confusion(preds, labels, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[int(t), int(p)] += 1
    return cm


def recalls(cm):
    return [100.0 * cm[i, i] / cm[i].sum() if cm[i].sum() else float("nan") for i in range(len(cm))]


def quadratic_weighted_kappa(preds, labels, n):
    """1 = perfect agreement, 0 = chance level; larger mistakes are penalized more."""
    obs = confusion(preds, labels, n).astype(np.float64)
    expected = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / max(obs.sum(), 1)
    idx = np.arange(n)
    weights = (idx[:, None] - idx[None, :]) ** 2 / (n - 1) ** 2
    denom = (weights * expected).sum()
    return float(1.0 - (weights * obs).sum() / denom) if denom > 0 else 0.0


def compute_metrics(res, labels):
    group_labels = RATING_TO_GROUP[labels]
    cm_g = confusion(res["group_preds"], group_labels, NUM_GROUPS)
    m = {"group": dict(
        acc=100.0 * (res["group_preds"] == group_labels).mean(),
        mae=float(np.abs(res["group_preds"] - group_labels).mean()),
        qwk=quadratic_weighted_kappa(res["group_preds"], group_labels, NUM_GROUPS),
        cm=cm_g, recalls=recalls(cm_g))}
    if FINE:
        rp = res["rating_preds"]
        cm_r = confusion(rp, labels, NUM_RATINGS)
        m["rating"] = dict(
            acc=100.0 * (rp == labels).mean(),
            within1=100.0 * (np.abs(rp - labels) <= 1).mean(),
            mae=float(np.abs(rp - labels).mean()),
            qwk=quadratic_weighted_kappa(rp, labels, NUM_RATINGS),
            cm=cm_r, recalls=recalls(cm_r))
    return m


def print_matrix(cm, title, names):
    print(f"\n{title} (rows = true, columns = predicted):")
    print("          " + " ".join(f"{n:>6}" for n in names))
    for name, row in zip(names, cm):
        print(f"{name:>8}  " + " ".join(f"{v:6d}" for v in row))


def print_report(m, n_images, tag):
    print(f"\nSet: {tag} ({n_images} images), model trained on: {TRAIN_CLASSES}")
    if FINE:
        r = m["rating"]
        print("\n=== INDIVIDUAL RATINGS (0-4) ===")
        print(f"Accuracy: {r['acc']:.2f}%   within +/-1 rating: {r['within1']:.2f}%")
        print(f"Mean absolute error: {r['mae']:.3f} rating steps   Quadratic weighted kappa: {r['qwk']:.3f}")
        for name, rec in zip(RATING_NAMES, r["recalls"]):
            print(f"  rating {name}: recall {rec:5.1f}%")
        print_matrix(r["cm"], "Rating confusion matrix", RATING_NAMES)
    else:
        print("\n(The model was trained on groups, so it cannot tell ratings 1, 2 and 3 apart.)")

    g = m["group"]
    print(f"\n=== GROUPS ({' | '.join(GROUP_NAMES)}) ===")
    print(f"Accuracy: {g['acc']:.2f}%")
    print(f"Mean absolute error: {g['mae']:.3f} group steps   Quadratic weighted kappa: {g['qwk']:.3f}")
    for name, rec in zip(GROUP_NAMES, g["recalls"]):
        print(f"  group {name}: recall {rec:5.1f}%")
    print_matrix(g["cm"], "Group confusion matrix", GROUP_NAMES)


# ----------------------- Output files -----------------------
def write_csv(ds, labels, res, path):
    """One row per image with predictions and ALL probabilities at both levels."""
    group_labels = RATING_TO_GROUP[labels]
    header = ["image", "true_rating"]
    if FINE:
        header += ["predicted_rating", "rating_confidence", "rating_correct"]
    header += ["true_group", "predicted_group", "group_confidence", "group_correct"]
    if FINE:
        header += ["rating_and_group_consistent"] + [f"prob_rating_{n}" for n in RATING_NAMES]
    header += [f"prob_group_{n}" for n in GROUP_NAMES]

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, (img_path, _) in enumerate(ds.samples):
            row = [os.path.basename(img_path), int(labels[i])]
            if FINE:
                row += [int(res["rating_preds"][i]), f"{res['rating_conf'][i]:.4f}",
                        int(res["rating_preds"][i] == labels[i])]
            row += [GROUP_NAMES[group_labels[i]], GROUP_NAMES[res["group_preds"][i]],
                    f"{res['group_conf'][i]:.4f}", int(res["group_preds"][i] == group_labels[i])]
            if FINE:
                row += [int(RATING_TO_GROUP[res["rating_preds"][i]] == res["group_preds"][i])]
                row += [f"{p:.4f}" for p in res["rating_probs"][i]]
            row += [f"{p:.4f}" for p in res["group_probs"][i]]
            w.writerow(row)
    print(f"\nPer-image results saved to: {path}")


def _draw_matrix(ax, cm, title, names):
    n = len(names)
    ax.imshow(cm, cmap="Blues")
    thresh = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names)
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)


def save_report(m, n_images, path, tag):
    """All printed metrics and confusion matrices as one image."""
    fig = plt.figure(figsize=(20 if FINE else 14, 6.8))
    gs = fig.add_gridspec(1, 3 if FINE else 2, width_ratios=[1, 1, 1.2] if FINE else [1, 1.2])
    col = 0
    lines = [f"{tag.upper()}: {n_images} images, model trained on '{TRAIN_CLASSES}'", ""]
    if FINE:
        r = m["rating"]
        _draw_matrix(fig.add_subplot(gs[col]), r["cm"], "Individual ratings", RATING_NAMES)
        col += 1
        lines += ["INDIVIDUAL RATINGS (0-4)",
                  f"  Accuracy:              {r['acc']:.2f}%",
                  f"  Within +/-1 rating:    {r['within1']:.2f}%",
                  f"  Mean absolute error:   {r['mae']:.3f} rating steps",
                  f"  Quadratic weighted kappa: {r['qwk']:.3f}",
                  "  Recall per rating:     " + ", ".join(f"{n}: {x:.0f}%" for n, x in zip(RATING_NAMES, r["recalls"])),
                  ""]
    g = m["group"]
    _draw_matrix(fig.add_subplot(gs[col]), g["cm"], f"Groups {' | '.join(GROUP_NAMES)}", GROUP_NAMES)
    lines += [f"GROUPS ({' | '.join(GROUP_NAMES)})",
              f"  Accuracy:              {g['acc']:.2f}%",
              f"  Mean absolute error:   {g['mae']:.3f} group steps",
              f"  Quadratic weighted kappa: {g['qwk']:.3f}",
              "  Recall per group:      " + ", ".join(f"{n}: {x:.0f}%" for n, x in zip(GROUP_NAMES, g["recalls"]))]
    if FINE:
        rule = ("group with the highest summed probability" if GROUP_DECISION == "sum"
                else "group of the most likely rating")
        lines += ["", f"Group decision: {rule}."]
    ax = fig.add_subplot(gs[-1])
    ax.axis("off")
    ax.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=10)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Report image saved to: {path}")


def show_predictions(ds, labels, res, pages_dir, tag, n=N_SHOW, only_wrong=ONLY_WRONG, order=ORDER, seed=None):
    """
    Pages of images with predicted vs. true values at both levels, covering every image of the set
    (or the first n, if N_SHOW is a number). Each page is saved as <pages_dir>/page_XX.png.
    Green = rating and group correct, orange = group correct but rating wrong, red = group wrong
    (even if the top rating is right). A grouped model only has green/red for the group.
    The file name of every image is in its title, so a prediction can be traced back to the file.
    """
    group_labels = RATING_TO_GROUP[labels]
    group_ok = res["group_preds"] == group_labels
    rating_ok = (res["rating_preds"] == labels) if FINE else group_ok
    wrong = ~(rating_ok if (WRONG_LEVEL == "rating" and FINE) else group_ok)

    # The dataset is sorted by rating, then file name = "true_rating" order
    candidates = [i for i in range(len(ds)) if wrong[i] or not only_wrong]
    if order == "random":
        random.Random(seed).shuffle(candidates)
    elif order == "wrong_first":
        candidates.sort(key=lambda i: (0 if wrong[i] else 1, labels[i], i))
    if n is not None:
        candidates = candidates[:n]
    if not candidates:
        print("No images to show.")
        return

    os.makedirs(pages_dir, exist_ok=True)
    for old in glob.glob(os.path.join(pages_dir, "page_*.png")):     # pages left over from an earlier run
        os.remove(old)

    cols = 4
    n_pages = math.ceil(len(candidates) / IMAGES_PER_PAGE)

    for page in range(n_pages):
        idx = candidates[page * IMAGES_PER_PAGE:(page + 1) * IMAGES_PER_PAGE]
        rows = math.ceil(len(idx) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(14, 4.0 * rows), squeeze=False)
        axes = axes.reshape(-1)

        for k, i in enumerate(idx):
            img, _ = ds[i]
            axes[k].imshow((img * STD + MEAN).squeeze(0).clamp(0, 1), cmap="gray", vmin=0, vmax=1)
            gp, gt = GROUP_NAMES[res["group_preds"][i]], GROUP_NAMES[group_labels[i]]
            name = os.path.basename(ds.samples[i][0])
            name = name if len(name) <= 34 else name[:15] + "..." + name[-16:]
            if FINE:
                title = (f"rating: {res['rating_preds'][i]} ({res['rating_conf'][i]:.0%}) | true {labels[i]}\n"
                         f"group: {gp} ({res['group_conf'][i]:.0%}) | true {gt}\n{name}")
                color = "green" if (rating_ok[i] and group_ok[i]) else ("darkorange" if group_ok[i] else "red")
            else:
                title = f"group: {gp} ({res['group_conf'][i]:.0%})\ntrue group: {gt}  (rating {labels[i]})\n{name}"
                color = "green" if group_ok[i] else "red"
            axes[k].set_title(title, color=color, fontsize=8)
            axes[k].axis("off")
        for k in range(len(idx), len(axes)):
            axes[k].axis("off")

        fig.suptitle(f"{tag} predictions, page {page + 1}/{n_pages} "
                     f"({len(candidates)} images, order: {order})", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(pages_dir, f"page_{page + 1:02d}.png"), dpi=120, bbox_inches="tight")
        plt.close(fig)

    print(f"{len(candidates)} prediction images on {n_pages} page(s) saved to: {pages_dir}")


# ----------------------- Single files / folders -----------------------
def collect_images(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for folder, _, names in os.walk(p):
                files += [os.path.join(folder, n) for n in sorted(names) if n.lower().endswith(IMAGE_EXTENSIONS)]
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"WARNING: '{p}' not found, skipped.")
    return files


@torch.no_grad()
def predict_files(model, device, paths):
    """Predict external images with the same preprocessing; prints both levels with all probabilities."""
    files = collect_images(paths)
    if not files:
        raise SystemExit("No images to predict.")
    for path in files:
        try:
            with Image.open(path) as img:
                x = transform(img.convert("L")).unsqueeze(0)
        except Exception as e:                     # damaged or unreadable image
            print(f"\n{path}\n  could not be read: {type(e).__name__}: {e}")
            continue
        logits = model(prepare_input(x, device)).float()
        res = analyse(torch.softmax(logits, dim=1).cpu().numpy())
        print(f"\n{path}")
        if FINE:
            probs = " | ".join(f"{n}: {p:.1%}" for n, p in zip(RATING_NAMES, res["rating_probs"][0]))
            print(f"  rating: {probs}   -> {res['rating_preds'][0]} ({res['rating_conf'][0]:.1%})")
        probs = " | ".join(f"{n}: {p:.1%}" for n, p in zip(GROUP_NAMES, res["group_probs"][0]))
        print(f"  group:  {probs}   -> {GROUP_NAMES[res['group_preds'][0]]} ({res['group_conf'][0]:.1%})")


# ----------------------- One evaluation run -----------------------
def evaluate_once(device, run_idx, seed, tag, out_root, get_dataset):
    """One full evaluation of one image set with its own seed and its own folder inside out_root."""
    out_dir = os.path.join(out_root, f"Run_{run_idx:02d}_seed_{seed}")
    os.makedirs(out_dir, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # ---- timed section: model loading, dataset listing and inference (no CSV / report / pages) ----
    start_stamp = datetime.now()
    t0 = time.perf_counter()
    print(f"Start: {start_stamp:%Y-%m-%d %H:%M:%S}")

    model = load_model(device)
    ds = get_dataset()
    labels = np.asarray(ds.targets, dtype=int)     # original ratings 0-4
    res = analyse(predict_probs(model, ds, device))

    if device.type == "cuda":
        torch.cuda.synchronize()                   # make sure all GPU work is finished before stopping the clock
    elapsed = time.perf_counter() - t0
    end_stamp = datetime.now()
    print(f"End:   {end_stamp:%Y-%m-%d %H:%M:%S}")
    print(f"Runtime: {elapsed:.2f} s for {len(ds)} images")
    # ---- end of timed section ----

    metrics = compute_metrics(res, labels)
    print_report(metrics, len(ds), tag)
    write_csv(ds, labels, res, os.path.join(out_dir, f"{tag}_predictions.csv"))
    save_report(metrics, len(ds), os.path.join(out_dir, f"{tag}_prediction_report.png"), tag)
    show_predictions(ds, labels, res, pages_dir=os.path.join(out_dir, f"{tag}_predictions"), tag=tag, seed=seed)

    with open(os.path.join(out_dir, "runtime.txt"), "w") as f:
        f.write(f"set: {tag}\n"
                f"images: {len(ds)}\n"
                f"run: {run_idx}\n"
                f"seed: {seed}\n"
                f"start: {start_stamp:%Y-%m-%d %H:%M:%S}\n"
                f"end: {end_stamp:%Y-%m-%d %H:%M:%S}\n"
                f"runtime_seconds: {elapsed:.2f}\n"
                f"batch_size: {BATCH_SIZE}\n"
                f"fp16: {USE_FP16}\n")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, elapsed, len(ds)


def evaluate_set(device, tag, out_root, get_dataset):
    """All N_RUNS runs for one image set + its summary CSV. Returns the metrics of the last run."""
    os.makedirs(out_root, exist_ok=True)
    summary, metrics, n_images = [], None, 0
    for run_idx, seed in enumerate(SEEDS, start=1):
        print(f"\n########## {tag}: run {run_idx}/{len(SEEDS)} (seed {seed}) ##########")
        metrics, elapsed, n_images = evaluate_once(device, run_idx, seed, tag, out_root, get_dataset)
        row = {"run": run_idx, "seed": seed, "images": n_images, "runtime_s": round(elapsed, 2),
               "group_acc": round(metrics["group"]["acc"], 2)}
        if FINE:
            row["rating_acc"] = round(metrics["rating"]["acc"], 2)
        summary.append(row)

    summary_path = os.path.join(out_root, f"{tag}_runs_summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nSummary of all runs for {tag} saved to: {summary_path}")

    times = [r["runtime_s"] for r in summary]
    print(f"Runtime over {len(times)} runs: mean {np.mean(times):.2f} s, "
          f"min {min(times):.2f} s, max {max(times):.2f} s")
    if len(times) > 1:
        print(f"Runtime without the first (warm-up) run: mean {np.mean(times[1:]):.2f} s")
    return metrics, n_images


def write_comparison(results, path):
    """One row per evaluated image set, so internal test and external sets can be compared directly."""
    rows = []
    for tag, (m, n) in results.items():
        row = {"set": tag, "images": n}
        if FINE:
            r = m["rating"]
            row.update(rating_acc=round(r["acc"], 2), rating_within1=round(r["within1"], 2),
                       rating_mae=round(r["mae"], 3), rating_qwk=round(r["qwk"], 3))
        g = m["group"]
        row.update(group_acc=round(g["acc"], 2), group_mae=round(g["mae"], 3), group_qwk=round(g["qwk"], 3))
        rows.append(row)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=========== COMPARISON OF ALL EVALUATED SETS ===========")
    print("  ".join(f"{k:>14}" for k in rows[0]))
    for row in rows:
        print("  ".join(f"{str(v):>14}" for v in row.values()))
    print(f"\nComparison saved to: {path}")


# ----------------------- Main -----------------------
def safe_name(name):
    return re.sub(r"[^\w\-]+", "_", str(name)).strip("_") or "set"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Evaluating the run in: {RUN_DIR}")

    if len(sys.argv) > 1:                          # python predict_external.py img.png folder/ ...
        predict_files(load_model(device), device, sys.argv[1:])
        return

    results = {}

    if RUN_MODE in ("external", "both"):
        # Read all CSVs first so a typo in a path or column name fails before any long run starts.
        names = [safe_name(cfg["name"]) for cfg in EXTERNAL_SETS]
        if len(set(names)) != len(names):
            raise SystemExit("The names in EXTERNAL_SETS must be unique.")
        set_samples = {}
        for cfg, name in zip(EXTERNAL_SETS, names):
            set_samples[name] = read_csv_samples(dict(cfg, name=name))

        for name in names:
            samples = set_samples[name]
            results[name] = evaluate_set(device, name, os.path.join(EXTERNAL_DIR, name),
                                         lambda s=samples: make_csv_dataset(s))

        if COMBINE_EXTERNAL and len(names) > 1:
            combined = [s for name in names for s in set_samples[name]]
            results["Combined"] = evaluate_set(device, "Combined", os.path.join(EXTERNAL_DIR, "Combined"),
                                               lambda: make_csv_dataset(combined))

    if RUN_MODE in ("internal", "both"):
        # The internal split keeps writing where the earlier runs of this script wrote, directly in RUN_DIR.
        results[SPLIT] = evaluate_set(device, SPLIT, RUN_DIR, load_internal_dataset)

    if len(results) > 1:
        write_comparison(results, os.path.join(EXTERNAL_DIR, "datasets_comparison.csv"))


if __name__ == "__main__":
    main()