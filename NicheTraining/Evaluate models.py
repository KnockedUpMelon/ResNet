"""
Evaluate 8 ResNet-18 models (one directory each) on several image sets.

Everything is written to ONE Excel file (results.xlsx) with these sheets:
  per_image      one row per image per model: all 5 class probabilities,
                 predicted label, confidence, correctness (5-class AND grouped), timing
  summary        per model + dataset: 5-class accuracy, grouped accuracy, speed
  per_class      individual accuracy for labels 0,1,2,3,4
  per_group      accuracy for the groups 0 | 1-3 | 4
  confusion      5x5 confusion counts per model + dataset (long format)
  confusion_grp  3x3 confusion counts for the groups

Dataset layout (folder name = label):
    dataset_root/0/*.jpg   dataset_root/1/*.jpg  ...  dataset_root/4/*.jpg
"""
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms

# ----------------------------- CONFIG ---------------------------------
# 8 directories, one per model. Each must contain a checkpoint file
# (.pth / .pt / .ckpt). If a directory has several, the one with "best"
# in its name is used, otherwise the most recently modified.
MODEL_DIRS = {
    "model_1": "models/model_1", #1080p cropped
    "model_2": "models/model_2", #1080p croppedNorm
    "model_3": "models/model_3", #1080p OGImagesNorm
    "model_4": "models/model_4", #1080p OgImagesSTD
    "model_5": "models/model_5", #cropped
    "model_6": "models/model_6", #croppedNorm
    "model_7": "models/model_7", #OGImagesNorm
    "model_8": "models/model_8", #OGImagesSTD
}

# The models were trained on 4 different splits of the same data.
# Each model may ONLY be tested on the held-out test set of ITS OWN split,
# because the other splits' images were (partly) seen during its training.
# Models 1+5 share split 1, 2+6 share split 2, 3+7 share split 3, 4+8 share split 4.
SPLIT_OF = {
    "model_1": 1, "model_2": 2, "model_3": 3, "model_4": 4,
    "model_5": 1, "model_6": 2, "model_7": 3, "model_8": 4,
}
TEST_SPLITS = {          # split id -> folder with that split's TEST images
    1: "data/split_1/test",
    2: "data/split_2/test",
    3: "data/split_3/test",
    4: "data/split_4/test",
}

# Completely different image sets, safe to test every model on.
OTHER_DATASETS = {
    "other_set_1": "data/other_1",
    "other_set_2": "data/other_2",
}

NUM_CLASSES = 5                                   # labels 0,1,2,3,4
GROUPS = {0: "0", 1: "1-3", 2: "1-3", 3: "1-3", 4: "4"}   # grouped evaluation
GROUP_ORDER = ["0", "1-3", "4"]

OUTPUT_FILE = "results.xlsx"

# Preprocessing must match what each model saw in training.
# None = images are used at their original size (no resize).
# (height, width) = images are resized to exactly that size first.
RESIZE = {
    "model_1": None, "model_2": None, "model_3": None, "model_4": None,
    "model_5": (270, 480), "model_6": (270, 480),
    "model_7": (270, 480), "model_8": (270, 480),
}

# Images are already normalized, so Normalize is switched off.
USE_NORMALIZE = False

# Input channels the models were trained with:
#   3 = standard ResNet-18; the grayscale image is copied into R, G and B
#   1 = you replaced conv1 with a 1-channel convolution
IN_CHANNELS = 3
NORM_MEAN = [0.485, 0.456, 0.406]   # replace with your own values if you used them
NORM_STD = [0.229, 0.224, 0.225]


def make_transform(resize):
    steps = []
    if resize is not None:
        steps.append(transforms.Resize(resize))   # (height, width)
    steps.append(transforms.ToTensor())
    if USE_NORMALIZE:
        steps.append(transforms.Normalize(NORM_MEAN, NORM_STD))
    return transforms.Compose(steps)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WARMUP_ITERS = 20
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CKPT_EXTS = {".pth", ".pt", ".ckpt", ".tar"}
# -----------------------------------------------------------------------


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def find_checkpoint(directory):
    files = [p for p in Path(directory).rglob("*") if p.suffix.lower() in CKPT_EXTS]
    if not files:
        raise FileNotFoundError(f"No checkpoint file found in {directory}")
    best = [p for p in files if "best" in p.name.lower()]
    pool = best or files
    return max(pool, key=lambda p: p.stat().st_mtime)


def load_model(directory):
    ckpt = find_checkpoint(directory)
    print(f"  checkpoint: {ckpt}")
    obj = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    if isinstance(obj, torch.nn.Module):
        model = obj
    else:
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(obj, dict) and key in obj:
                obj = obj[key]
                break
        obj = {k.replace("module.", "", 1): v for k, v in obj.items()}
        model = models.resnet18(num_classes=NUM_CLASSES)
        if IN_CHANNELS == 1:
            model.conv1 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2,
                                          padding=3, bias=False)
        model.load_state_dict(obj)
    return model.to(DEVICE).eval()


def list_images(root):
    """Return [(path, label)] where label comes from the folder name (0-4)."""
    items = []
    for cls_dir in sorted(Path(root).iterdir()):
        if not (cls_dir.is_dir() and cls_dir.name.isdigit()):
            continue
        label = int(cls_dir.name)
        for p in sorted(cls_dir.rglob("*")):
            if p.suffix.lower() in IMG_EXTS:
                items.append((p, label))
    return items


@torch.inference_mode()
def warmup(model, size):
    h, w = size
    dummy = torch.randn(1, IN_CHANNELS, h, w, device=DEVICE)
    for _ in range(WARMUP_ITERS):
        model(dummy)
    sync()


@torch.inference_mode()
def evaluate(model_name, model, ds_name, items, transform):
    rows = []
    for path, label in items:
        # --- preprocessing (disk read + transforms + move to device) ---
        t0 = time.perf_counter()
        img = Image.open(path).convert("L" if IN_CHANNELS == 1 else "RGB")
        x = transform(img).unsqueeze(0).to(DEVICE)
        sync()
        t1 = time.perf_counter()

        # --- model inference (forward + softmax) ---
        probs = torch.softmax(model(x), dim=1)[0]
        sync()
        t2 = time.perf_counter()

        p = probs.cpu().tolist()
        pred = max(range(len(p)), key=p.__getitem__)
        true_group, pred_group = GROUPS[label], GROUPS[pred]
        # confidence that the image belongs to each group = sum of its class probs
        grp_probs = {g: sum(p[i] for i in range(NUM_CLASSES) if GROUPS[i] == g)
                     for g in GROUP_ORDER}

        row = {
            "model": model_name,
            "dataset": ds_name,
            "image": str(path),
            "true_label": label,
            "pred_label": pred,
            "confidence": p[pred],                     # confidence in predicted label
            "confidence_in_true_label": p[label],      # how much it believed the right answer
            "correct": int(pred == label),
            "true_group": true_group,
            "pred_group": pred_group,
            "group_confidence": grp_probs[pred_group],
            "group_confidence_in_true_group": grp_probs[true_group],
            "group_correct": int(pred_group == true_group),
            "preprocess_ms": (t1 - t0) * 1000,
            "inference_ms": (t2 - t1) * 1000,
        }
        for i in range(NUM_CLASSES):
            row[f"prob_{i}"] = p[i]
        for g in GROUP_ORDER:
            row[f"prob_group_{g}"] = grp_probs[g]
        rows.append(row)
    return rows


def build_tables(df):
    keys = ["model", "dataset"]

    # ---- summary ----
    summary = df.groupby(keys).agg(
        n_images=("image", "count"),
        accuracy_5class=("correct", "mean"),
        accuracy_grouped=("group_correct", "mean"),
        mean_inference_ms=("inference_ms", "mean"),
        median_inference_ms=("inference_ms", "median"),
        p95_inference_ms=("inference_ms", lambda s: s.quantile(0.95)),
        mean_preprocess_ms=("preprocess_ms", "mean"),
    )
    summary["images_per_sec"] = 1000 / summary["mean_inference_ms"]
    summary = summary.reset_index()

    # ---- per class (individual labels) ----
    per_class = df.groupby(keys + ["true_label"]).agg(
        n_images=("image", "count"),
        accuracy=("correct", "mean"),
    ).reset_index()

    # ---- per group (0 | 1-3 | 4) ----
    per_group = df.groupby(keys + ["true_group"]).agg(
        n_images=("image", "count"),
        accuracy=("group_correct", "mean"),
    ).reset_index()
    per_group["true_group"] = pd.Categorical(per_group["true_group"], GROUP_ORDER, ordered=True)
    per_group = per_group.sort_values(keys + ["true_group"])

    # ---- confusion matrices (long format) ----
    conf_rows, conf_grp_rows = [], []
    for (m, d), sub in df.groupby(keys):
        ct = pd.crosstab(sub["true_label"], sub["pred_label"]).reindex(
            index=range(NUM_CLASSES), columns=range(NUM_CLASSES), fill_value=0)
        for t in ct.index:
            r = {"model": m, "dataset": d, "true_label": t}
            r.update({f"pred_{c}": ct.loc[t, c] for c in ct.columns})
            conf_rows.append(r)
        cg = pd.crosstab(sub["true_group"], sub["pred_group"]).reindex(
            index=GROUP_ORDER, columns=GROUP_ORDER, fill_value=0)
        for t in cg.index:
            r = {"model": m, "dataset": d, "true_group": t}
            r.update({f"pred_{c}": cg.loc[t, c] for c in cg.columns})
            conf_grp_rows.append(r)

    return summary, per_class, per_group, pd.DataFrame(conf_rows), pd.DataFrame(conf_grp_rows)


def main():
    split_items = {s: list_images(p) for s, p in TEST_SPLITS.items()}
    other_items = {n: list_images(p) for n, p in OTHER_DATASETS.items()}
    for s, items in split_items.items():
        print(f"test split {s}: {len(items)} images")
    for n, items in other_items.items():
        print(f"{n}: {len(items)} images")

    all_rows = []
    for m_name, m_dir in MODEL_DIRS.items():
        print(f"\nLoading {m_name} from {m_dir} (trained on split {SPLIT_OF[m_name]})")
        # own held-out test split (called "test_split" for every model) + the other sets
        datasets = {"test_split": split_items[SPLIT_OF[m_name]], **other_items}
        model = load_model(m_dir)
        transform = make_transform(RESIZE[m_name])
        if RESIZE[m_name] is not None:
            warm_size = RESIZE[m_name]
        else:  # original size: use the size of the first image found
            first = next(iter(datasets.values()))[0][0]
            w0, h0 = Image.open(first).size
            warm_size = (h0, w0)
        warmup(model, warm_size)
        for ds_name, items in datasets.items():
            print(f"  evaluating on {ds_name} ...")
            all_rows += evaluate(m_name, model, ds_name, items, transform)
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(all_rows)
    df.insert(1, "train_split", df["model"].map(SPLIT_OF))
    summary, per_class, per_group, conf, conf_grp = build_tables(df)

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as xw:
        summary.to_excel(xw, "summary", index=False)
        per_class.to_excel(xw, "per_class", index=False)
        per_group.to_excel(xw, "per_group", index=False)
        conf.to_excel(xw, "confusion", index=False)
        conf_grp.to_excel(xw, "confusion_grp", index=False)
        df.to_excel(xw, "per_image", index=False)

    print("\n", summary.round(3).to_string(index=False))
    print(f"\nAll results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()