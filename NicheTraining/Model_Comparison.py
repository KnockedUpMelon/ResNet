"""
Evaluate several trained models on the internal test split AND on external image sets (folder + CSV with the
true ratings), and collect EVERYTHING in one report for your own data analysis:

    Model_Comparison_Report.xlsx   (one workbook, several sheets, see the README sheet inside it)
    + the same tables as CSV files (summary.csv, runs.csv, recalls.csv, confusion.csv, images.csv)

Sheets of the workbook:
    README       settings, models, sets, definitions of every runtime and column
    Summary      one row per model x set: accuracy, within +/-1, MAE, kappa (ratings and groups), runtimes
    Runs         one row per model x set x run: runtime parts, accuracy, check that predictions are identical
    Recalls      recall per rating / group, per model x set
    Confusion    confusion matrices in long format (model, set, level, true, predicted, count)
    Images       one row per model x set x image: true/predicted rating and group, confidences, ALL
                 probabilities and the runtime of that single image

Nothing that already exists is touched: every execution writes into its own new, time-stamped folder
(OUTPUT_ROOT/Report_<date>_<time>). The report is rewritten after every finished model, so you have partial
results if something stops the job halfway.

Usage:
    python compare_models.py
"""

import csv
import math
import os
import random
import re
import sys
import time
from datetime import datetime

# Same OpenMP workaround as in the training script.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from PIL import Image

try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    HAVE_XLSX = True
except ImportError:                                  # the CSV files are still written
    HAVE_XLSX = False

# Settings, model definition and statistics come from the training script.
import NicheTraining as training


# ----------------------------- Config -----------------------------
# --- The models: one entry per trained model ---
#   name     : label used in the report
#   run_dir  : folder of the training run that holds the checkpoint
#   ckpt     : optional full path of the checkpoint file; None = <run_dir>/<checkpoint name from NicheTraining.py>
MODELS = [
    dict(name="Model_1", run_dir="/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_Cropped/Seed 61696", ckpt=None),
    dict(name="Model_2", run_dir="/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_CroppedNorm/Seed 83020", ckpt=None),
    dict(name="Model_3", run_dir="/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_OGImagesNorm/Seed 7017", ckpt=None),
    dict(name="Model_4", run_dir="/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/1080p/ResNet Run 1/ResNet_1080p_OGImagesSTD/Seed 96021", ckpt=None),
]

# --- What to evaluate ---
INCLUDE_INTERNAL = True         # the SPLIT of the training dataset folder (labels from the 0-4 folders)
SPLIT = "test"                  # "test" or "val" (val was used to pick the checkpoint, so it is optimistic)

INCLUDE_EXTERNAL = True         # the image folders with CSVs below
#   name       : label used in the report (letters, digits, - and _ only)
#   image_dir  : folder with the images (sub folders are searched too)
#   csv_path   : CSV with one row per image
#   file_col   : CSV column with the image file name (None = first column)
#   label_col  : CSV column with the TRUE RATING 0-4 (None = second column)
EXTERNAL_SETS = [
    dict(name="Set_A", image_dir="/path/to/folder_A", csv_path="/path/to/folder_A.csv",
         file_col=None, label_col=None),
    dict(name="Set_B", image_dir="/path/to/folder_B", csv_path="/path/to/folder_B.csv",
         file_col=None, label_col=None),
]
COMBINE_EXTERNAL = False         # also report all external sets together as "Combined" (no extra inference)

# --- Repeated runs (every model x set is evaluated N_RUNS times to get stable runtimes) ---
# The predictions do not change between runs (same checkpoint, no randomness); the runs exist for the runtimes.
N_RUNS = 5
SEEDS = list(range(1, N_RUNS + 1))
assert len(SEEDS) == N_RUNS, "SEEDS must contain exactly N_RUNS seeds"

# --- Memory / speed (Jetson) ---
BATCH_SIZE = 6                  # with 1 the per-image runtime is exact; with more it is the batch average
NUM_WORKERS = 0                 # keep 0: with workers the loading overlaps with the GPU and cannot be timed
USE_FP16 = False                # True = half precision (less memory, faster). Compare the metrics with FP32.
WARMUP = True                   # one untimed forward pass after loading each model (CUDA/cuDNN start-up)

# How the group is decided when the model was trained on ratings ("fine"):
#   "sum"        : the group with the highest SUMMED probability (e.g. P(1-3) = P1 + P2 + P3)
#   "top_rating" : the group that the single most likely rating belongs to
GROUP_DECISION = "top_rating"

# --- Output ---
OUTPUT_ROOT = os.path.join(training.BASE_DIR, "Model_Comparison")   # a new time-stamped folder is made in here

assert GROUP_DECISION in ("sum", "top_rating"), "GROUP_DECISION must be 'sum' or 'top_rating'"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
# ------------------------------------------------------------------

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


# ----------------------- Models and data -----------------------
def model_ckpt_path(cfg):
    if cfg.get("ckpt"):
        return cfg["ckpt"]
    run_dir = cfg["run_dir"]
    if not os.path.isabs(run_dir):
        run_dir = os.path.join(training.BASE_DIR, run_dir)
    return os.path.join(run_dir, os.path.basename(training.CKPT_PATH))


def load_model(ckpt_path, device):
    """Load a checkpoint using the original training architecture."""
    model = training.build_model(pretrained=False)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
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
    """Images with labels from a CSV. Has .samples and .targets like ImageFolder."""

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
    return sorted(samples, key=lambda s: (s[1], os.path.basename(s[0]).lower()))


# ----------------------- Prediction with timing -----------------------
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def warmup(model, ds, device):
    """One untimed forward pass so CUDA/cuDNN start-up does not end up in the first timed image."""
    x, _ = ds[0]
    x = x.unsqueeze(0).repeat(BATCH_SIZE, 1, 1, 1)
    for _ in range(2):
        model(prepare_input(x, device))
    sync(device)


@torch.no_grad()
def predict_timed(model, ds, device):
    """
    Softmax probabilities for every image in dataset order, plus the time of every image in milliseconds:
        load_ms  : reading the file, decoding, grayscale, resize, normalisation (the DataLoader)
        infer_ms : copy to the GPU + forward pass + softmax + copy back (GPU finished, synchronised)
    With BATCH_SIZE > 1 these are the batch times divided by the batch size.
    """
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                                         num_workers=NUM_WORKERS, pin_memory=False)
    it = iter(loader)
    probs, load_ms, infer_ms = [], [], []
    while True:
        t0 = time.perf_counter()
        try:
            inputs, _ = next(it)
        except StopIteration:
            break
        t1 = time.perf_counter()
        logits = model(prepare_input(inputs, device)).float()
        p = torch.softmax(logits, dim=1)
        sync(device)
        probs.append(p.cpu().numpy())
        t2 = time.perf_counter()
        n = len(inputs)
        load_ms += [(t1 - t0) * 1000.0 / n] * n
        infer_ms += [(t2 - t1) * 1000.0 / n] * n
    return np.concatenate(probs, axis=0), np.array(load_ms), np.array(infer_ms)


def analyse(class_probs):
    """
    Network probabilities -> predictions at both levels.
    Group probability = sum of the probabilities of the ratings in the group (identity if trained on groups).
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


# ----------------------- Collecting the results -----------------------
def make_combined(results, model_name, ext_names):
    """The 'Combined' set = all external sets of one model put together (no new inference needed)."""
    parts = [results[(model_name, s)] for s in ext_names]
    n_runs = len(parts[0]["probs_runs"])
    return dict(
        labels=np.concatenate([p["labels"] for p in parts]),
        paths=[x for p in parts for x in p["paths"]],
        probs_runs=[np.concatenate([p["probs_runs"][k] for p in parts]) for k in range(n_runs)],
        load_ms=np.concatenate([p["load_ms"] for p in parts], axis=1),
        infer_ms=np.concatenate([p["infer_ms"] for p in parts], axis=1),
        model_load_s=list(parts[0]["model_load_s"]),
        dataset_load_s=[sum(p["dataset_load_s"][k] for p in parts) for k in range(n_runs)],
        is_combined=True)


def run_model(device, model_cfg, set_specs, results):
    """All N_RUNS runs of one model: for every run the model is loaded once and every set is evaluated."""
    name = model_cfg["name"]
    ckpt = model_ckpt_path(model_cfg)
    store = {}
    for run_idx, seed in enumerate(SEEDS, start=1):
        print(f"\n########## {name}: run {run_idx}/{len(SEEDS)} (seed {seed}) ##########")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        t0 = time.perf_counter()
        model = load_model(ckpt, device)
        sync(device)
        model_load_s = time.perf_counter() - t0
        warmed = not WARMUP

        for set_name, factory in set_specs:
            t0 = time.perf_counter()
            ds = factory()
            dataset_load_s = time.perf_counter() - t0
            if not warmed:
                warmup(model, ds, device)
                warmed = True

            probs, load_ms, infer_ms = predict_timed(model, ds, device)
            s = store.setdefault(set_name, dict(
                labels=np.asarray(ds.targets, dtype=int), paths=[p for p, _ in ds.samples],
                probs_runs=[], load_ms=[], infer_ms=[], model_load_s=[], dataset_load_s=[], is_combined=False))
            s["probs_runs"].append(probs)
            s["load_ms"].append(load_ms)
            s["infer_ms"].append(infer_ms)
            s["model_load_s"].append(model_load_s)
            s["dataset_load_s"].append(dataset_load_s)

            res = analyse(probs)
            acc = 100.0 * (res["group_preds"] == RATING_TO_GROUP[s["labels"]]).mean()
            line = f"  {set_name}: {len(ds)} images, group accuracy {acc:.2f}%"
            if FINE:
                line += f", rating accuracy {100.0 * (res['rating_preds'] == s['labels']).mean():.2f}%"
            print(line + f", {load_ms.mean() + infer_ms.mean():.1f} ms/image "
                  f"(load {load_ms.mean():.1f} + inference {infer_ms.mean():.1f})")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for set_name, s in store.items():
        s["load_ms"] = np.stack(s["load_ms"])           # (runs, images)
        s["infer_ms"] = np.stack(s["infer_ms"])
        results[(name, set_name)] = s


def build_tables(results, model_names, set_order):
    """Turn the collected results into flat tables (lists of dicts)."""
    summary, runs, recall_rows, conf_rows, images = [], [], [], [], []

    for model in model_names:
        for set_name in set_order:
            r = results.get((model, set_name))
            if r is None:
                continue
            labels = r["labels"]
            group_labels = RATING_TO_GROUP[labels]
            n = len(labels)
            res_runs = [analyse(p) for p in r["probs_runs"]]
            res = res_runs[0]
            m = compute_metrics(res, labels)

            # ---- runs ----
            totals = []
            for k, rk in enumerate(res_runs):
                pre_s = r["load_ms"][k].sum() / 1000.0
                inf_s = r["infer_ms"][k].sum() / 1000.0
                total_s = r["model_load_s"][k] + r["dataset_load_s"][k] + pre_s + inf_s
                totals.append(total_s)
                row = {"model": model, "set": set_name, "run": k + 1, "seed": SEEDS[k], "images": n,
                       "model_load_s": round(r["model_load_s"][k], 3),
                       "dataset_load_s": round(r["dataset_load_s"][k], 3),
                       "preprocess_s": round(pre_s, 3), "inference_s": round(inf_s, 3),
                       "total_s": round(total_s, 3),
                       "ms_per_image": round((pre_s + inf_s) * 1000.0 / n, 3)}
                if FINE:
                    row["rating_acc_%"] = round(100.0 * (rk["rating_preds"] == labels).mean(), 3)
                row["group_acc_%"] = round(100.0 * (rk["group_preds"] == group_labels).mean(), 3)
                row["same_predictions_as_run_1"] = bool(
                    np.array_equal(r["probs_runs"][k].argmax(1), r["probs_runs"][0].argmax(1)))
                runs.append(row)

            # ---- summary ----
            pre_ms = float(r["load_ms"].mean())
            inf_ms = float(r["infer_ms"].mean())
            row = {"model": model, "set": set_name, "images": n}
            if FINE:
                rt = m["rating"]
                row.update({"rating_acc_%": round(rt["acc"], 3), "rating_within1_%": round(rt["within1"], 3),
                            "rating_mae": round(rt["mae"], 4), "rating_qwk": round(rt["qwk"], 4)})
            g = m["group"]
            row.update({"group_acc_%": round(g["acc"], 3), "group_mae": round(g["mae"], 4),
                        "group_qwk": round(g["qwk"], 4), "runs": len(totals),
                        "runtime_total_mean_s": round(float(np.mean(totals)), 3),
                        "runtime_total_std_s": round(float(np.std(totals)), 3),
                        "runtime_total_min_s": round(float(np.min(totals)), 3),
                        "runtime_total_max_s": round(float(np.max(totals)), 3),
                        "ms_per_image_preprocess": round(pre_ms, 3),
                        "ms_per_image_inference": round(inf_ms, 3),
                        "ms_per_image_total": round(pre_ms + inf_ms, 3),
                        "images_per_second": round(1000.0 / (pre_ms + inf_ms), 3)})
            summary.append(row)

            # ---- recalls and confusion matrices ----
            levels = [("group", GROUP_NAMES, m["group"])]
            if FINE:
                levels.insert(0, ("rating", RATING_NAMES, m["rating"]))
            for level, names, lm in levels:
                cm = lm["cm"]
                for i, cname in enumerate(names):
                    recall_rows.append({"model": model, "set": set_name, "level": level, "class": cname,
                                        "images_true": int(cm[i].sum()), "images_correct": int(cm[i, i]),
                                        "recall_%": round(lm["recalls"][i], 3)})
                    for j, pname in enumerate(names):
                        conf_rows.append({"model": model, "set": set_name, "level": level,
                                          "true": cname, "predicted": pname, "count": int(cm[i, j])})

            # ---- one row per image (the Combined set only repeats the external sets, so it is left out) ----
            if r.get("is_combined"):
                continue
            tot_ms = r["load_ms"] + r["infer_ms"]                   # (runs, images)
            for i, img_path in enumerate(r["paths"]):
                row = {"model": model, "set": set_name, "image": os.path.basename(img_path), "path": img_path,
                       "true_rating": int(labels[i])}
                if FINE:
                    row.update({"predicted_rating": int(res["rating_preds"][i]),
                                "rating_confidence": round(float(res["rating_conf"][i]), 4),
                                "rating_correct": int(res["rating_preds"][i] == labels[i])})
                row.update({"true_group": GROUP_NAMES[group_labels[i]],
                            "predicted_group": GROUP_NAMES[res["group_preds"][i]],
                            "group_confidence": round(float(res["group_conf"][i]), 4),
                            "group_correct": int(res["group_preds"][i] == group_labels[i])})
                if FINE:
                    row["rating_and_group_consistent"] = int(
                        RATING_TO_GROUP[res["rating_preds"][i]] == res["group_preds"][i])
                    for nme, p in zip(RATING_NAMES, res["rating_probs"][i]):
                        row[f"prob_rating_{nme}"] = round(float(p), 4)
                for nme, p in zip(GROUP_NAMES, res["group_probs"][i]):
                    row[f"prob_group_{nme}"] = round(float(p), 4)
                row.update({"preprocess_ms": round(float(r["load_ms"][:, i].mean()), 3),
                            "inference_ms": round(float(r["infer_ms"][:, i].mean()), 3),
                            "total_ms": round(float(tot_ms[:, i].mean()), 3),
                            "total_ms_std_over_runs": round(float(tot_ms[:, i].std()), 3)})
                images.append(row)

    return dict(Summary=summary, Runs=runs, Recalls=recall_rows, Confusion=conf_rows, Images=images)


# ----------------------- Writing the report -----------------------
def clean(v):
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def write_csv_table(path, rows):
    if not rows:
        return
    header = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if clean(r[h]) is None else clean(r[h]) for h in header])


def write_xlsx(path, tables, readme_rows):
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    for k, v in readme_rows:
        ws.append([k, v])
    for row in ws.iter_rows():
        row[0].font = Font(bold=True)
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
        row[0].alignment = Alignment(vertical="top")
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 120

    head_fill = PatternFill("solid", fgColor="DDEBF7")
    for title, rows in tables.items():
        if not rows:
            continue
        header = list(rows[0].keys())
        ws = wb.create_sheet(title[:31])
        ws.append(header)
        for r in rows:
            ws.append([clean(r[h]) for h in header])
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = head_fill
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for ci, h in enumerate(header, start=1):
            longest = max([len(str(h))] + [len(str(clean(r[h]))) for r in rows[:200]])
            ws.column_dimensions[get_column_letter(ci)].width = min(max(10, longest + 2), 45)
    wb.save(path)


def readme_rows(device, results, model_cfgs, set_order, started):
    rows = [("Report created", f"{started:%Y-%m-%d %H:%M:%S}"),
            ("Device", f"{device} ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else str(device)),
            ("PyTorch", torch.__version__),
            ("Model trained on", TRAIN_CLASSES),
            ("Group decision", "group of the most likely rating" if GROUP_DECISION == "top_rating"
             else "group with the highest summed probability"),
            ("Runs per model and set", f"{N_RUNS} (seeds {SEEDS}); predictions are deterministic, the runs are for runtimes"),
            ("Batch size / FP16 / warm-up", f"{BATCH_SIZE} / {USE_FP16} / {WARMUP}"),
            ("", "")]
    for cfg in model_cfgs:
        rows.append((f"Model {cfg['name']}", model_ckpt_path(cfg)))
    rows.append(("", ""))
    for s in set_order:
        any_r = next((r for (m, st), r in results.items() if st == s), None)
        if any_r is not None:
            rows.append((f"Set {s}", f"{len(any_r['labels'])} images"))
    rows += [("", ""),
             ("DEFINITIONS", ""),
             ("preprocess_ms", "Per image: reading the file, decoding, grayscale, resize and normalisation (CPU). "
                               "Mean over the runs."),
             ("inference_ms", "Per image: copy to the GPU, forward pass, softmax and copy back, GPU synchronised. "
                              "Mean over the runs. With batch size > 1 it is the batch time divided by the batch size."),
             ("total_ms / ms_per_image", "preprocess_ms + inference_ms."),
             ("total_s (Runs sheet)", "Model loading + dataset listing + preprocessing + inference of all images of the "
                                      "set in that run. The model is loaded once per run and shared by the sets, so "
                                      "model_load_s repeats in every set's row of that run and must not be added up."),
             ("Warm-up", "If enabled, one untimed forward pass after loading the model, so CUDA start-up is not in the "
                         "timings. The first run can still be slower because the image files are not yet in the disk "
                         "cache; compare run 1 with the later runs in the Runs sheet."),
             ("Combined", "All external sets together; computed from the same predictions (no extra inference). "
                          "Not repeated in the Images sheet."),
             ("same_predictions_as_run_1", "Sanity check: True if the run predicted exactly the same classes as run 1."),
             ("Images sheet", "True/predicted values and probabilities come from run 1; the runtimes are the mean over "
                              "the runs (total_ms_std_over_runs shows the spread).")]
    return rows


def write_report(out_dir, results, model_cfgs, model_names, set_order, device, started):
    tables = build_tables(results, model_names, set_order)
    for title, rows in tables.items():
        write_csv_table(os.path.join(out_dir, f"{title.lower()}.csv"), rows)
    if HAVE_XLSX:
        write_xlsx(os.path.join(out_dir, "Model_Comparison_Report.xlsx"), tables,
                   readme_rows(device, results, [c for c in model_cfgs if c["name"] in model_names], set_order, started))
        print(f"\nReport written: {os.path.join(out_dir, 'Model_Comparison_Report.xlsx')}")
    else:
        print("\nopenpyxl is not installed, so only the CSV files were written (pip install openpyxl for the workbook).")
    print(f"CSV tables written to: {out_dir}")


# ----------------------- Main -----------------------
def safe_name(name):
    return re.sub(r"[^\w\-]+", "_", str(name)).strip("_") or "set"


def main():
    started = datetime.now()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Start: {started:%Y-%m-%d %H:%M:%S}   device: {device}")
    if not (INCLUDE_INTERNAL or INCLUDE_EXTERNAL):
        raise SystemExit("Nothing to evaluate: INCLUDE_INTERNAL and INCLUDE_EXTERNAL are both False.")
    if NUM_WORKERS != 0:
        print("WARNING: NUM_WORKERS != 0, the per-image loading times are not meaningful with worker processes.")

    # Pre-flight checks, so a wrong path fails now and not after hours of running.
    names = [m["name"] for m in MODELS]
    if len(set(names)) != len(names):
        raise SystemExit("The names in MODELS must be unique.")
    for cfg in MODELS:
        ckpt = model_ckpt_path(cfg)
        if not os.path.isfile(ckpt):
            raise SystemExit(f"[{cfg['name']}] checkpoint not found: {ckpt}\nEdit MODELS in the config.")

    set_specs, set_order, ext_names = [], [], []
    if INCLUDE_INTERNAL:
        internal_name = f"Internal_{SPLIT}"
        set_specs.append((internal_name, load_internal_dataset))
        set_order.append(internal_name)
    if INCLUDE_EXTERNAL:
        ext_names = [safe_name(c["name"]) for c in EXTERNAL_SETS]
        if len(set(ext_names)) != len(ext_names):
            raise SystemExit("The names in EXTERNAL_SETS must be unique.")
        for cfg, name in zip(EXTERNAL_SETS, ext_names):
            samples = read_csv_samples(dict(cfg, name=name))
            set_specs.append((name, lambda s=samples: CsvImageDataset(s, transform)))
            set_order.append(name)
    use_combined = INCLUDE_EXTERNAL and COMBINE_EXTERNAL and len(ext_names) > 1
    if use_combined:
        set_order.append("Combined")

    out_dir = os.path.join(OUTPUT_ROOT, f"Report_{started:%Y%m%d_%H%M%S}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Results go to: {out_dir}")

    results, done = {}, []
    for cfg in MODELS:
        run_model(device, cfg, set_specs, results)
        if use_combined:
            results[(cfg["name"], "Combined")] = make_combined(results, cfg["name"], ext_names)
        done.append(cfg["name"])
        write_report(out_dir, results, MODELS, done, set_order, device, started)     # partial report after each model

    print(f"\nAll done. Total time: {(datetime.now() - started).total_seconds() / 60:.1f} min")


if __name__ == "__main__":
    main()