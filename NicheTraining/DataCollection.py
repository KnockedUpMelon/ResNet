"""
Collect EVERYTHING from the runs made by predict.py (the folders Run_01_seed_1, Run_02_seed_2, ...) into one
workbook for your own data analysis. It only reads the files that predict.py already wrote, so it needs no
model, no GPU, no torch and no dataset: it can run on the Jetson or on any other computer.

Reads, for every Run_XX_seed_Y folder inside RUN_DIR:
    runtime.txt                    start, end, runtime, batch size, fp16
    <split>_predictions.csv        every image: true/predicted rating and group, confidences, all probabilities
    <split>_prediction_report.png  the report image (confusion matrices + metrics)
    <split>_predictions/page_XX.png  the pages with images, predicted vs. true
and the <split>_runs_summary.csv in RUN_DIR.

Writes to <RUN_DIR>/All_Runs_Report/ (a new folder; the original run folders are never changed):
    All_Runs_Report.xlsx           the single document, sheets:
        README              what was collected, settings, definitions
        Runs                one row per run: runtime, batch size, accuracy, within +/-1, MAE, kappa, ...
        Statistics          mean / std / min / max over the runs for every runtime and accuracy figure
        Recalls             recall per rating and per group, per run
        Confusion           confusion matrices in long format, per run
        Predictions_All     EVERY prediction of EVERY run (one row per image and run, all CSV columns)
        Image_Consistency   one row per image: the prediction of each run side by side, stable or not,
                            how often it was right, mean confidence and mean probabilities
        Original_Summary    a copy of <split>_runs_summary.csv
        Files               every file of every run with its path
        Report_Images       the report image of every run (embedded)
        Pages               the prediction pages (embedded, only if EMBED_PAGES = True)
    + the same tables as CSV files.

Usage:
    python collect_runs.py                      uses RUN_DIR below
    python collect_runs.py "/path/to/Seed 62649"   uses that folder instead
Needs: numpy, openpyxl (pip install openpyxl) and Pillow for the embedded images.
"""

import csv
import glob
import io
import math
import os
import re
import sys
from datetime import datetime

import numpy as np

try:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    HAVE_XLSX = True
except ImportError:                                  # the CSV files are still written
    HAVE_XLSX = False

try:
    from PIL import Image as PILImage
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False


# ----------------------------- Config -----------------------------
RUN_DIR = "/home/jetson342/Documents/GitHub/ResNet/NicheTraining/Models/OGImagesSTD/Seed 62649"
                                # the folder that CONTAINS the Run_XX_seed_Y folders (the RUN_DIR of predict.py)
SPLIT = "test"                  # the split that predict.py evaluated; None = detect it from the files
OUTPUT_DIR = None               # None = <RUN_DIR>/All_Runs_Report

EMBED_REPORT_IMAGES = True      # put the report image of every run into the workbook
EMBED_PAGES = False             # put ALL prediction pages into the workbook (makes the file large). The pages
                                # are always listed with their paths in the Files sheet.
MAX_IMAGE_WIDTH = 1400          # embedded images are scaled down to this width (pixels)
# ------------------------------------------------------------------

if len(sys.argv) > 1:
    RUN_DIR = sys.argv[1]
OUTPUT_DIR = OUTPUT_DIR or os.path.join(RUN_DIR, "All_Runs_Report")
RUN_FOLDER_RE = re.compile(r"^Run_(\d+)_seed_(.+)$")
NO_CONVERT = {"image", "true_group", "predicted_group"}      # columns that stay text


# ----------------------- Reading the run folders -----------------------
def find_runs(run_dir):
    runs = []
    for name in os.listdir(run_dir):
        m = RUN_FOLDER_RE.match(name)
        path = os.path.join(run_dir, name)
        if m and os.path.isdir(path):
            runs.append((int(m.group(1)), m.group(2), path))
    return sorted(runs)


def detect_split(runs):
    for _, _, folder in runs:
        found = sorted(glob.glob(os.path.join(folder, "*_predictions.csv")))
        if found:
            return os.path.basename(found[0])[:-len("_predictions.csv")]
    return None


def convert(value):
    """'3' -> 3, '0.5' -> 0.5, anything else stays text; empty -> None."""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_runtime(path):
    """runtime.txt has 'key: value' lines."""
    info = {}
    if not os.path.isfile(path):
        return info
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ":" in line:
                k, v = line.strip().split(":", 1)
                info[k.strip()] = convert(v.strip())
    return info


def read_predictions(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = [{k: (v if k in NO_CONVERT else convert(v)) for k, v in r.items()} for r in reader]
    return header, rows


# ----------------------- Metrics (recomputed from the CSVs) -----------------------
def confusion(preds, labels, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[int(t), int(p)] += 1
    return cm


def recalls(cm):
    return [100.0 * cm[i, i] / cm[i].sum() if cm[i].sum() else float("nan") for i in range(len(cm))]


def quadratic_weighted_kappa(preds, labels, n):
    obs = confusion(preds, labels, n).astype(np.float64)
    expected = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / max(obs.sum(), 1)
    idx = np.arange(n)
    weights = (idx[:, None] - idx[None, :]) ** 2 / (n - 1) ** 2
    denom = (weights * expected).sum()
    return float(1.0 - (weights * obs).sum() / denom) if denom > 0 else 0.0


def level_metrics(true_idx, pred_idx, n):
    true_idx, pred_idx = np.asarray(true_idx), np.asarray(pred_idx)
    cm = confusion(pred_idx, true_idx, n)
    return dict(acc=100.0 * (true_idx == pred_idx).mean(),
                within1=100.0 * (np.abs(true_idx - pred_idx) <= 1).mean(),
                mae=float(np.abs(true_idx - pred_idx).mean()),
                qwk=quadratic_weighted_kappa(pred_idx, true_idx, n),
                cm=cm, recalls=recalls(cm))


# ----------------------- Output helpers -----------------------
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
            w.writerow(["" if clean(r.get(h)) is None else clean(r.get(h)) for h in header])


def add_table_sheet(wb, title, rows):
    if not rows:
        return
    header = list(rows[0].keys())
    ws = wb.create_sheet(title[:31])
    ws.append(header)
    for r in rows:
        ws.append([clean(r.get(h)) for h in header])
    fill = PatternFill("solid", fgColor="DDEBF7")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = fill
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for ci, h in enumerate(header, start=1):
        longest = max([len(str(h))] + [len(str(clean(r.get(h)))) for r in rows[:200]])
        ws.column_dimensions[get_column_letter(ci)].width = min(max(10, longest + 2), 45)


def add_images_sheet(wb, title, items, keep):
    """items = list of (label, png path). Images are scaled down and stacked below each other."""
    if not items:
        return
    ws = wb.create_sheet(title)
    ws.column_dimensions["A"].width = 30
    row = 1
    for label, path in items:
        try:
            with PILImage.open(path) as im:
                im = im.convert("RGB")
                if im.width > MAX_IMAGE_WIDTH:
                    im = im.resize((MAX_IMAGE_WIDTH, int(im.height * MAX_IMAGE_WIDTH / im.width)))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                buf.seek(0)
                height = im.height
        except Exception as e:
            ws.cell(row=row, column=1, value=f"{label}: could not be read ({type(e).__name__}: {e})")
            row += 2
            continue
        ws.cell(row=row, column=1, value=label).font = Font(bold=True)
        xl = XLImage(buf)
        xl.anchor = f"A{row + 1}"
        ws.add_image(xl)
        keep.append(buf)                              # the buffers must stay alive until the workbook is saved
        row += int(math.ceil(height / 20.0)) + 3


# ----------------------- Main -----------------------
def main():
    if not os.path.isdir(RUN_DIR):
        raise SystemExit(f"Folder not found: {RUN_DIR}\nEdit RUN_DIR in the config or pass the folder as argument.")
    runs = find_runs(RUN_DIR)
    if not runs:
        raise SystemExit(f"No Run_XX_seed_Y folders found in: {RUN_DIR}")
    split = SPLIT or detect_split(runs)
    if not split:
        raise SystemExit("No *_predictions.csv found in the run folders.")
    print(f"Found {len(runs)} run folders in {RUN_DIR} (split: {split})")

    runs_rows, recall_rows, conf_rows, pred_rows, files_rows = [], [], [], [], []
    per_image = {}                                       # (image, true_rating) -> {run_idx: csv row}
    report_images, page_images, run_ids = [], [], []
    meta = {}                                            # level names etc. from the first CSV that has them
    skipped = []

    for run_idx, seed, folder in runs:
        csv_path = os.path.join(folder, f"{split}_predictions.csv")
        if not os.path.isfile(csv_path):
            skipped.append(f"{os.path.basename(folder)} (no {split}_predictions.csv)")
            continue
        header, rows = read_predictions(csv_path)
        if not rows:
            skipped.append(f"{os.path.basename(folder)} (empty CSV)")
            continue
        run_ids.append(run_idx)

        fine = "predicted_rating" in header
        rating_names = [c[len("prob_rating_"):] for c in header if c.startswith("prob_rating_")]
        group_names = [c[len("prob_group_"):] for c in header if c.startswith("prob_group_")]
        meta.setdefault("fine", fine)
        meta.setdefault("rating_names", rating_names)
        meta.setdefault("group_names", group_names)
        meta.setdefault("csv_header", header)

        info = parse_runtime(os.path.join(folder, "runtime.txt"))
        n = len(rows)

        # ---- metrics ----
        gidx = {g: i for i, g in enumerate(group_names)}
        true_g = [gidx[r["true_group"]] for r in rows]
        pred_g = [gidx[r["predicted_group"]] for r in rows]
        gm = level_metrics(true_g, pred_g, len(group_names))
        row = {"run": run_idx, "seed": seed, "folder": os.path.basename(folder),
               "start": info.get("start"), "end": info.get("end"),
               "runtime_seconds": info.get("runtime_seconds"),
               "batch_size": info.get("batch_size"), "fp16": info.get("fp16"),
               "images": n,
               "ms_per_image_incl_model_loading": (round(info["runtime_seconds"] * 1000.0 / n, 3)
                                                   if isinstance(info.get("runtime_seconds"), (int, float)) else None)}
        levels = [("group", group_names, gm)]
        if fine:
            rm = level_metrics([r["true_rating"] for r in rows], [r["predicted_rating"] for r in rows],
                               len(rating_names))
            levels.insert(0, ("rating", rating_names, rm))
            row.update({"rating_acc_%": round(rm["acc"], 3), "rating_within1_%": round(rm["within1"], 3),
                        "rating_mae": round(rm["mae"], 4), "rating_qwk": round(rm["qwk"], 4)})
        row.update({"group_acc_%": round(gm["acc"], 3), "group_mae": round(gm["mae"], 4),
                    "group_qwk": round(gm["qwk"], 4)})

        pages = sorted(glob.glob(os.path.join(folder, f"{split}_predictions", "page_*.png")))
        report_png = os.path.join(folder, f"{split}_prediction_report.png")
        row["prediction_pages"] = len(pages)
        row["report_image"] = os.path.isfile(report_png)
        runs_rows.append(row)

        for level, names, lm in levels:
            for i, cname in enumerate(names):
                recall_rows.append({"run": run_idx, "seed": seed, "level": level, "class": cname,
                                    "images_true": int(lm["cm"][i].sum()), "images_correct": int(lm["cm"][i, i]),
                                    "recall_%": round(lm["recalls"][i], 3)})
                for j, pname in enumerate(names):
                    conf_rows.append({"run": run_idx, "seed": seed, "level": level, "true": cname,
                                      "predicted": pname, "count": int(lm["cm"][i, j])})

        # ---- all predictions ----
        for r in rows:
            pred_rows.append({"run": run_idx, "seed": seed, **r})
            per_image.setdefault((r["image"], r.get("true_rating")), {})[run_idx] = r

        # ---- files ----
        for kind, paths in (("runtime", [os.path.join(folder, "runtime.txt")]), ("predictions csv", [csv_path]),
                            ("report image", [report_png]), ("page", pages)):
            for p in paths:
                if os.path.isfile(p):
                    files_rows.append({"run": run_idx, "seed": seed, "kind": kind, "file": os.path.basename(p),
                                       "size_kb": round(os.path.getsize(p) / 1024.0, 1), "path": p})
        if os.path.isfile(report_png):
            report_images.append((f"Run {run_idx:02d} (seed {seed})", report_png))
        for k, p in enumerate(pages, start=1):
            page_images.append((f"Run {run_idx:02d} (seed {seed}), page {k}", p))

        print(f"  run {run_idx:02d} seed {seed}: {n} images, "
              + (f"rating acc {rm['acc']:.2f}%, " if fine else "") + f"group acc {gm['acc']:.2f}%, "
              + f"runtime {info.get('runtime_seconds', '?')} s")

    if not runs_rows:
        raise SystemExit("No usable runs found.")
    fine, rating_names, group_names = meta["fine"], meta["rating_names"], meta["group_names"]

    # ---- statistics over the runs ----
    def stat_rows():
        out = []

        def add(name, values):
            v = np.array([x for x in values if isinstance(x, (int, float))], dtype=float)
            if len(v):
                out.append({"metric": name, "runs": len(v), "mean": round(float(v.mean()), 4),
                            "std": round(float(v.std()), 4), "min": round(float(v.min()), 4),
                            "max": round(float(v.max()), 4)})
        cols = [r.get("runtime_seconds") for r in runs_rows]
        add("runtime_seconds (all runs)", cols)
        add("runtime_seconds (without first run)", cols[1:])
        add("ms_per_image_incl_model_loading (all runs)", [r["ms_per_image_incl_model_loading"] for r in runs_rows])
        add("ms_per_image_incl_model_loading (without first run)",
            [r["ms_per_image_incl_model_loading"] for r in runs_rows][1:])
        keys = (["rating_acc_%", "rating_within1_%", "rating_mae", "rating_qwk"] if fine else []) + \
               ["group_acc_%", "group_mae", "group_qwk"]
        for k in keys:
            add(k, [r[k] for r in runs_rows])
        return out
    stats = stat_rows()

    # ---- per image across the runs ----
    consistency = []
    run_cols = sorted(run_ids)
    for (image, true_rating), by_run in sorted(per_image.items(), key=lambda kv: (str(kv[0][1]), kv[0][0])):
        present = [by_run[k] for k in run_cols if k in by_run]
        first = present[0]
        row = {"image": image, "true_rating": true_rating, "true_group": first.get("true_group"),
               "runs_present": len(present)}
        if fine:
            preds = [p["predicted_rating"] for p in present]
            for k in run_cols:
                row[f"pred_rating_run_{k:02d}"] = by_run[k]["predicted_rating"] if k in by_run else None
            row.update({"distinct_rating_predictions": len(set(preds)),
                        "rating_stable": int(len(set(preds)) == 1),
                        "rating_correct_runs": sum(int(p["rating_correct"]) for p in present),
                        "rating_correct_%": round(100.0 * sum(int(p["rating_correct"]) for p in present) / len(present), 1),
                        "mean_rating_confidence": round(float(np.mean([p["rating_confidence"] for p in present])), 4)})
        gpreds = [p["predicted_group"] for p in present]
        for k in run_cols:
            row[f"pred_group_run_{k:02d}"] = by_run[k]["predicted_group"] if k in by_run else None
        row.update({"distinct_group_predictions": len(set(gpreds)),
                    "group_stable": int(len(set(gpreds)) == 1),
                    "group_correct_runs": sum(int(p["group_correct"]) for p in present),
                    "group_correct_%": round(100.0 * sum(int(p["group_correct"]) for p in present) / len(present), 1),
                    "mean_group_confidence": round(float(np.mean([p["group_confidence"] for p in present])), 4)})
        for nme in (rating_names if fine else []):
            row[f"mean_prob_rating_{nme}"] = round(float(np.mean([p[f"prob_rating_{nme}"] for p in present])), 4)
        for nme in group_names:
            row[f"mean_prob_group_{nme}"] = round(float(np.mean([p[f"prob_group_{nme}"] for p in present])), 4)
        consistency.append(row)

    unstable = sum(1 for r in consistency if not r.get("rating_stable", r["group_stable"]))
    print(f"\n{len(consistency)} different images, {unstable} of them with different predictions between runs.")

    # ---- original summary CSV ----
    orig_rows = []
    orig_path = os.path.join(RUN_DIR, f"{split}_runs_summary.csv")
    if os.path.isfile(orig_path):
        with open(orig_path, newline="", encoding="utf-8-sig") as f:
            orig_rows = [{k: convert(v) for k, v in r.items()} for r in csv.DictReader(f)]

    # ---- writing ----
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tables = [("Runs", runs_rows), ("Statistics", stats), ("Recalls", recall_rows), ("Confusion", conf_rows),
              ("Predictions_All", pred_rows), ("Image_Consistency", consistency),
              ("Original_Summary", orig_rows), ("Files", files_rows)]
    for title, rows in tables:
        write_csv_table(os.path.join(OUTPUT_DIR, f"{title.lower()}.csv"), rows)
    print(f"CSV tables written to: {OUTPUT_DIR}")

    if not HAVE_XLSX:
        print("openpyxl is not installed, so only the CSV files were written (pip install openpyxl for the workbook).")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    first = runs_rows[0]
    readme = [
        ("Report created", f"{datetime.now():%Y-%m-%d %H:%M:%S}"),
        ("Collected from", RUN_DIR),
        ("Split", split),
        ("Runs collected", f"{len(runs_rows)} ({', '.join(str(r) for r in sorted(run_ids))})"
                           + (f";  skipped: {', '.join(skipped)}" if skipped else "")),
        ("Images per run", first["images"]),
        ("Batch size / FP16", f"{first.get('batch_size')} / {first.get('fp16')}  (from runtime.txt)"),
        ("Model trained on", "ratings (fine)" if fine else "groups"),
        ("Ratings / groups", f"{', '.join(rating_names) if fine else '-'}  /  {', '.join(group_names)}"),
        ("", ""),
        ("DEFINITIONS", ""),
        ("runtime_seconds", "From runtime.txt: model loading + dataset listing + inference on all images of the split. "
                            "Writing the CSV, report and pages is NOT included."),
        ("ms_per_image_incl_model_loading", "runtime_seconds / images. An average that includes model loading and "
                                            "image reading; predict.py did not record the time of single images."),
        ("Accuracy, within +/-1, MAE, kappa", "Recomputed from the predictions CSV of every run. They match the "
                                              "report image of that run."),
        ("Predictions_All", "One row per image and run: all columns of <split>_predictions.csv plus run and seed."),
        ("Image_Consistency", "One row per image: the prediction of every run side by side. *_stable = 1 means every "
                              "run predicted the same class. With a fixed checkpoint and no randomness all images "
                              "should be stable; differences point to non-determinism (e.g. FP16)."),
        ("Statistics", "Mean, std (population), min and max over the runs. The first run is often slower "
                       "(CUDA/cuDNN start-up and cold disk cache), so the runtime is also given without it."),
        ("Files", "Every file of every run with its full path."),
    ]
    for k, v in readme:
        ws.append([k, v])
    for row in ws.iter_rows():
        row[0].font = Font(bold=True)
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
        row[0].alignment = Alignment(vertical="top")
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 120

    for title, rows in tables:
        add_table_sheet(wb, title, rows)

    keep = []
    if HAVE_PIL:
        if EMBED_REPORT_IMAGES:
            add_images_sheet(wb, "Report_Images", report_images, keep)
        if EMBED_PAGES:
            add_images_sheet(wb, "Pages", page_images, keep)
    elif EMBED_REPORT_IMAGES or EMBED_PAGES:
        print("Pillow is not installed, so no images were embedded (pip install pillow).")

    xlsx_path = os.path.join(OUTPUT_DIR, "All_Runs_Report.xlsx")
    wb.save(xlsx_path)
    print(f"\nWorkbook written: {xlsx_path}")


if __name__ == "__main__":
    main()