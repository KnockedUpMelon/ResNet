"""
Evaluate the trained ResNet on a held-out split, at BOTH levels:
    - individual ratings 0-4     (only if the model was trained with TRAIN_CLASSES = "fine")
    - groups 0 | 1-3 | 4         (group probability = sum of the probabilities of its ratings;
                                  see GROUP_DECISION for how the winning group is chosen)

The evaluation is repeated N_RUNS times (one run per seed in SEEDS). Every run gets its own folder
inside RUN_DIR with its CSV, report image, prediction pages and runtime. A summary CSV over all runs
is written to RUN_DIR.

Uses the model definition, settings, checkpoint and normalization statistics from NicheTraining.py
(the training script; change the import below if your training file has another name).

Usage:
    python predict.py                      evaluate the SPLIT below N_RUNS times (default: test)
    python predict.py img.png folder/ ...  predict single images / all images in folders

Outputs (in RUN_DIR):
    Run_01_seed_<seed>/
        <split>_predictions.csv        one row per image: ratings, groups and all probabilities
        <split>_predictions/           pages of images, predicted vs. true (rating and group)
        <split>_prediction_report.png  confusion matrices + all metrics as one image
        runtime.txt                    start, end and runtime of this run
    Run_02_seed_<seed>/ ...
    <split>_runs_summary.csv           one row per run: seed, runtime, accuracies
"""

import csv
import glob
import math
import os
import random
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
SPLIT = "test"                  # "test" or "val" (val was used to pick the checkpoint, so it is optimistic)
RUN_DIR = "/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_OGImagesSTD/Seed 96021"
                                # folder of the training run to evaluate. None = the most recent run; or a
                                # folder such as r"Nikolajs modeller\Seed 13491" (relative to this script
                                # or a full path)

# --- Repeated runs ---
N_RUNS = 10
SEEDS = list(range(1, N_RUNS + 1))   # one seed per run, e.g. [13491, 61696, ...] also works
assert len(SEEDS) == N_RUNS, "SEEDS must contain exactly N_RUNS seeds"

# --- Memory (Jetson) ---
BATCH_SIZE = 6                  # raise to 2 or 4 if there is memory left (watch tegrastats / jtop)
NUM_WORKERS = 0
USE_FP16 = False                # True = half precision: about half the activation memory and faster on
                                # Jetson. Compare the metrics with an FP32 run before trusting it.

# --- Prediction pages (images with predicted vs. true labels) ---
N_SHOW = None                     # None = show ALL images of the split; a number = only that many images
IMAGES_PER_PAGE = 20            # images per page; every page is saved as its own PNG (4 columns)
ORDER = "random"                # order of the images:
                                #   "true_rating" : by true rating 0-4, then by file name
                                #   "wrong_first" : incorrectly predicted images first, then the correct ones
                                #   "random"      : random order, different for every seed. With a number in
                                #                   N_SHOW every run shows a different random subset.
ONLY_WRONG = False              # True = show only incorrectly predicted images
WRONG_LEVEL = "rating"          # what "wrong" means for ONLY_WRONG / "wrong_first" in fine mode: "rating" or "group"

# How the group is decided when the model was trained on ratings ("fine"):
#   "sum"        : the group with the highest SUMMED probability (e.g. P(1-3) = P1 + P2 + P3). This is the
#                  statistically correct decision for the group question, but the group can then differ
#                  from the group of the single most likely rating (4 at 45% vs. 1-3 at 55% -> group 1-3).
#   "top_rating" : the group that the single most likely rating belongs to (always consistent with the rating).
GROUP_DECISION = "top_rating"  # "sum" or "top_rating"

assert ORDER in ("true_rating", "wrong_first", "random"), "ORDER must be 'true_rating', 'wrong_first' or 'random'"
assert GROUP_DECISION in ("sum", "top_rating"), "GROUP_DECISION must be 'sum' or 'top_rating'"

if RUN_DIR is None:
    RUN_DIR = training.latest_run_dir()
elif not os.path.isabs(RUN_DIR):
    RUN_DIR = os.path.join(training.BASE_DIR, RUN_DIR)
CKPT_PATH = os.path.join(RUN_DIR, os.path.basename(training.CKPT_PATH))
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


def load_dataset():
    """Load the split with the ORIGINAL 0-4 labels (no target mapping)."""
    ds = datasets.ImageFolder(os.path.join(training.DATA_DIR, SPLIT), transform=transform)
    if ds.classes != RATING_NAMES:
        raise SystemExit(f"'{SPLIT}' split has class folders {ds.classes}, expected {RATING_NAMES}. "
                         "A rating folder may be missing.")
    return ds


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


def print_report(m, n_images):
    print(f"\nSplit: {SPLIT} ({n_images} images), model trained on: {TRAIN_CLASSES}")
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


def save_report(m, n_images, path):
    """All printed metrics and confusion matrices as one image."""
    fig = plt.figure(figsize=(20 if FINE else 14, 6.8))
    gs = fig.add_gridspec(1, 3 if FINE else 2, width_ratios=[1, 1, 1.2] if FINE else [1, 1.2])
    col = 0
    lines = [f"{SPLIT.upper()} SPLIT: {n_images} images, model trained on '{TRAIN_CLASSES}'", ""]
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


def show_predictions(ds, labels, res, pages_dir, n=N_SHOW, only_wrong=ONLY_WRONG, order=ORDER, seed=None):
    """
    Pages of images with predicted vs. true values at both levels, covering every image of the split
    (or the first n, if N_SHOW is a number). Each page is saved as <pages_dir>/page_XX.png.
    Green = rating and group correct, orange = group correct but rating wrong, red = group wrong
    (even if the top rating is right). A grouped model only has green/red for the group.
    The file name of every image is in its title, so a prediction can be traced back to the file.
    """
    group_labels = RATING_TO_GROUP[labels]
    group_ok = res["group_preds"] == group_labels
    rating_ok = (res["rating_preds"] == labels) if FINE else group_ok
    wrong = ~(rating_ok if (WRONG_LEVEL == "rating" and FINE) else group_ok)

    # ImageFolder lists the images sorted by rating folder, then file name = "true_rating" order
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

        fig.suptitle(f"{SPLIT.capitalize()} predictions, page {page + 1}/{n_pages} "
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
def evaluate_once(device, run_idx, seed):
    """One full evaluation with its own seed and its own output folder inside RUN_DIR."""
    out_dir = os.path.join(RUN_DIR, f"Run_{run_idx:02d}_seed_{seed}")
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
    ds = load_dataset()
    labels = np.asarray(ds.targets, dtype=int)     # original ratings 0-4
    res = analyse(predict_probs(model, ds, device))

    if device.type == "cuda":
        torch.cuda.synchronize()                   # make sure all GPU work is finished before stopping the clock
    elapsed = time.perf_counter() - t0
    end_stamp = datetime.now()
    print(f"End:   {end_stamp:%Y-%m-%d %H:%M:%S}")
    print(f"Runtime: {elapsed:.2f} s")
    # ---- end of timed section ----

    metrics = compute_metrics(res, labels)
    print_report(metrics, len(ds))
    write_csv(ds, labels, res, os.path.join(out_dir, f"{SPLIT}_predictions.csv"))
    save_report(metrics, len(ds), os.path.join(out_dir, f"{SPLIT}_prediction_report.png"))
    show_predictions(ds, labels, res, pages_dir=os.path.join(out_dir, f"{SPLIT}_predictions"), seed=seed)

    with open(os.path.join(out_dir, "runtime.txt"), "w") as f:
        f.write(f"run: {run_idx}\n"
                f"seed: {seed}\n"
                f"start: {start_stamp:%Y-%m-%d %H:%M:%S}\n"
                f"end: {end_stamp:%Y-%m-%d %H:%M:%S}\n"
                f"runtime_seconds: {elapsed:.2f}\n"
                f"batch_size: {BATCH_SIZE}\n"
                f"fp16: {USE_FP16}\n")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, elapsed


# ----------------------- Main -----------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Evaluating the run in: {RUN_DIR}")

    if len(sys.argv) > 1:                          # python predict.py img.png folder/ ...
        predict_files(load_model(device), device, sys.argv[1:])
        return

    summary = []
    for run_idx, seed in enumerate(SEEDS, start=1):
        print(f"\n########## Run {run_idx}/{len(SEEDS)} (seed {seed}) ##########")
        metrics, elapsed = evaluate_once(device, run_idx, seed)
        row = {"run": run_idx, "seed": seed, "runtime_s": round(elapsed, 2),
               "group_acc": round(metrics["group"]["acc"], 2)}
        if FINE:
            row["rating_acc"] = round(metrics["rating"]["acc"], 2)
        summary.append(row)

    summary_path = os.path.join(RUN_DIR, f"{SPLIT}_runs_summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\nSummary of all runs saved to: {summary_path}")

    times = [r["runtime_s"] for r in summary]
    print(f"Runtime over {len(times)} runs: mean {np.mean(times):.2f} s, "
          f"min {min(times):.2f} s, max {max(times):.2f} s")
    if len(times) > 1:
        print(f"Runtime without the first (warm-up) run: mean {np.mean(times[1:]):.2f} s")


if __name__ == "__main__":
    main()