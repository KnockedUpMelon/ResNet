"""
Split a labeled image set (listed in a CSV/Excel file) into train / val / test folders.

Variants of the same source frame (frame_000028.png, frame_000028_BV1.png, ...) are kept
together in the same split, to avoid near-duplicate images leaking between train and test.

Output layout (compatible with torchvision.datasets.ImageFolder):

    OUTPUT_DIR/
        train/0/*.png ... train/4/*.png
        val/0/...
        test/0/...
        unlabeled/              (images without a rating)
        split_manifest.csv      (which image went where)

Images that cannot be fully decoded (corrupt files) are detected up front, skipped,
and listed in OUTPUT_DIR/skipped_broken_images.txt.

Requires: pip install pandas pillow   (plus openpyxl only if you use an .xlsx file)
"""

import random
import re
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

# ----------------------------- Config -----------------------------
TABLE_PATH = "/home/knockedupmelon/Documents/GitHub/ResNet/WindturbineSet/frame_predictions.csv" #for viggos laptop
#TABLE_PATH = "C:\\Users\\miaol\\Documents\\reblade-data\\REBLADE_Rated_Images\\REBLADE_Rated_Images\\ratings.csv" #for stationary PC
SHEET_NAME = 0                 # only used for Excel files
HAS_HEADER = True              # True if it has a header row
IMAGE_COL = "frame_file"            # column names (used as names if HAS_HEADER = False)
RATING_COL = "predicted_rating"
IMAGES_DIR = "/home/knockedupmelon/Documents/Backup/Bærbar/reblade-data/BladeVideos/data/" #for viggos laptop
#IMAGES_DIR = "C:\\Users\\miaol\\Documents\\reblade-data\\REBLADE_Rated_Images\\REBLADE_Rated_Images" # for stationary PC
OUTPUT_DIR = "dataset"

# Keep all variants of one frame together. The regex's first group is the frame ID.
GROUP_BY_FRAME = True
GROUP_REGEX = r"^(frame_\d+)"

VALID_RATINGS = {0, 1, 2, 3, 4}
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15
SEED = 42
COPY_UNLABELED = True          # also copy unlabeled images to OUTPUT_DIR/unlabeled
USE_SYMLINKS = False           # True = symlink instead of copy
# -------------------------------------------------------------------


def build_image_index(images_dir: Path):
    by_name, by_stem = {}, {}
    for p in images_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
            by_name[p.name.lower()] = p
            by_stem.setdefault(p.stem.lower(), p)
    return by_name, by_stem


def find_image(name, by_name, by_stem):
    name = str(name).strip()
    return by_name.get(name.lower()) or by_stem.get(Path(name).stem.lower())


def group_key(name):
    if GROUP_BY_FRAME:
        m = re.match(GROUP_REGEX, Path(str(name)).stem, flags=re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return Path(str(name)).stem.lower()


def is_readable(path: Path):
    """Fully decode the image with PIL (what ImageFolder uses). Returns (ok, error message)."""
    try:
        with Image.open(path) as im:
            im.load()
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def place(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if USE_SYMLINKS:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def split_counts(n):
    """Number of val/test groups for a class of n groups; at least 1 each when n >= 3, always >= 1 for train."""
    n_val = round(n * VAL_FRAC)
    n_test = round(n * TEST_FRAC)
    if n >= 3:
        n_val, n_test = max(n_val, 1), max(n_test, 1)
    while n_val + n_test >= n and (n_val > 0 or n_test > 0):
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
    return n_val, n_test


def load_table():
    is_csv = Path(TABLE_PATH).suffix.lower() == ".csv"
    header = 0 if HAS_HEADER else None
    names = None if HAS_HEADER else [IMAGE_COL, RATING_COL]
    if is_csv:
        # sep=None detects comma vs semicolon; utf-8-sig strips Excel's BOM
        df = pd.read_csv(TABLE_PATH, sep=None, engine="python", encoding="utf-8-sig",
                         header=header, names=names)
    else:
        df = pd.read_excel(TABLE_PATH, sheet_name=SHEET_NAME, header=header, names=names)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def main():
    assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9, "Fractions must sum to 1"
    random.seed(SEED)

    images_dir, out_dir = Path(IMAGES_DIR), Path(OUTPUT_DIR)
    by_name, by_stem = build_image_index(images_dir)
    print(f"Found {len(by_name)} image files in '{images_dir}'")

    df = load_table()
    if IMAGE_COL not in df.columns or RATING_COL not in df.columns:
        raise SystemExit(f"Columns not found. Available columns: {list(df.columns)}\n"
                         f"Edit IMAGE_COL / RATING_COL (or HAS_HEADER) at the top of the script.")

    df = df.dropna(subset=[IMAGE_COL])
    df[IMAGE_COL] = df[IMAGE_COL].astype(str).str.strip()
    dupes = df[df.duplicated(IMAGE_COL, keep=False)]
    if len(dupes):
        print(f"WARNING: {dupes[IMAGE_COL].nunique()} image names appear more than once; keeping the first.")
        df = df.drop_duplicates(IMAGE_COL, keep="first")

    df["rating_num"] = pd.to_numeric(df[RATING_COL], errors="coerce")
    labeled = df.dropna(subset=["rating_num"]).copy()
    unlabeled_rows = df[df["rating_num"].isna()]

    bad = labeled[~labeled["rating_num"].isin(VALID_RATINGS)]
    if len(bad):
        print(f"WARNING: skipping {len(bad)} rows with ratings outside {sorted(VALID_RATINGS)}:")
        print(bad[[IMAGE_COL, RATING_COL]].to_string(index=False))
        labeled = labeled[labeled["rating_num"].isin(VALID_RATINGS)]
    labeled["rating_num"] = labeled["rating_num"].astype(int)

    labeled["path"] = labeled[IMAGE_COL].apply(lambda n: find_image(n, by_name, by_stem))
    missing = labeled[labeled["path"].isna()]
    if len(missing):
        print(f"WARNING: {len(missing)} labeled rows have no matching image file (skipped):")
        print(missing[IMAGE_COL].to_string(index=False))
        labeled = labeled.dropna(subset=["path"])

    # Drop images that cannot be decoded, before anything is split or copied
    print("\nChecking that all labeled images can be decoded...")
    broken = []
    for r in labeled.itertuples(index=False):
        ok, err = is_readable(Path(r.path))
        if not ok:
            broken.append((Path(r.path), r.rating_num, err))
    broken_names = {p.name.lower() for p, _, _ in broken}
    if broken:
        print(f"WARNING: skipping {len(broken)} unreadable image(s):")
        for p, rating, err in broken:
            print(f"  {p.name} (rating {rating}): {err}")
        labeled = labeled[~labeled["path"].apply(lambda p: Path(p).name.lower() in broken_names)]
    else:
        print("All labeled images OK.")

    labeled["group"] = labeled[IMAGE_COL].apply(group_key)

    print(f"\nLabeled images: {len(labeled)} | Rows without rating: {len(unlabeled_rows)}")
    print(f"Frame groups: {labeled['group'].nunique()}")
    print("Class counts:", labeled["rating_num"].value_counts().sort_index().to_dict())

    # Group-level stratification: each frame group is labeled by its most common rating
    groups = {}
    for g, sub in labeled.groupby("group"):
        major = Counter(sub["rating_num"]).most_common(1)[0][0]
        groups[g] = (major, sub)

    by_class = {}
    for g, (major, _) in groups.items():
        by_class.setdefault(major, []).append(g)

    if out_dir.exists():
        shutil.rmtree(out_dir)

    manifest = []
    for major, glist in sorted(by_class.items()):
        glist.sort()
        random.shuffle(glist)
        n_val, n_test = split_counts(len(glist))
        if len(glist) < 3:
            print(f"WARNING: rating {major} has only {len(glist)} frame group(s); not present in every split.")
        parts = {
            "test": glist[:n_test],
            "val": glist[n_test:n_test + n_val],
            "train": glist[n_test + n_val:],
        }
        for split, gs in parts.items():
            for g in gs:
                for r in groups[g][1].itertuples(index=False):
                    src = Path(r.path)
                    place(src, out_dir / split / str(r.rating_num) / src.name)
                    manifest.append({"image": src.name, "rating": r.rating_num, "group": g, "split": split})

    if COPY_UNLABELED:
        used = {m["image"].lower() for m in manifest}
        n_unl = 0
        for p in sorted(set(by_name.values())):
            if p.name.lower() in used or p.name.lower() in broken_names:
                continue
            ok, _ = is_readable(p)
            if ok:
                place(p, out_dir / "unlabeled" / p.name)
                n_unl += 1
            else:
                broken.append((p, "unlabeled", "unreadable"))
        print(f"Copied {n_unl} unlabeled images to '{out_dir / 'unlabeled'}'")

    if broken:
        with open(out_dir / "skipped_broken_images.txt", "w") as f:
            for p, rating, err in broken:
                f.write(f"{p.name}\trating={rating}\t{err}\n")
        print(f"Skipped {len(broken)} broken image(s); list saved to skipped_broken_images.txt")

    man = pd.DataFrame(manifest)
    man.to_csv(out_dir / "split_manifest.csv", index=False)

    print("\nSplit summary (rows = split, columns = rating):")
    print(pd.crosstab(man["split"], man["rating"], margins=True))
    print(f"\nDone. Dataset written to '{out_dir}'")


if __name__ == "__main__":
    main()