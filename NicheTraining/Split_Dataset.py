"""
Builds dataset/train|val|test/<class>/<image> from a CSV of image names and damage ratings.
By default each rating keeps its own folder; merging ratings is possible via RATING_TO_CLASS.

Each class is split separately, so every class is divided 80% / 10% / 10%
(rounded to whole images). Images are COPIED, so your originals stay untouched.

Edit the paths/column names in the config block, then run:  python split_dataset.py
"""

import csv
import os
import random
import shutil
import sys
from collections import defaultdict

from PIL import Image

# ----------------------------- Config -----------------------------
CSV_PATH = r"C:\Users\miaol\Documents\reblade-data\REBLADE_Rated_Images\REBLADE_Rated_Images\ratings.csv"        # CSV with one row per image
HAS_HEADER = False             # False = the first row is data, not column names
IMAGE_COL = 0                  # picture name column: position (0 = first column) if no header,
RATING_COL = 1                 # damage rating column (0-4); use the column NAMES if HAS_HEADER = True
DELIMITER = None               # None = auto-detect (, ; or tab); set e.g. ";" to force it
IMAGE_DIR = r"C:\Users\miaol\Documents\reblade-data\REBLADE_Rated_Images\REBLADE_Rated_Images"           # folder containing the pictures
OUT_DIR = "NicheDataset"            # output folder (must not already exist)

TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.8, 0.1, 0.1
# Which original rating ends up in which class folder. By default every rating keeps its own folder
# (0-4), so each rating is split 80/10/10 and the training script can group them (0 | 1-3 | 4) itself.
# To merge ratings in the folders instead, e.g. {0: 0, 1: 1, 2: 1, 3: 1, 4: 2}.
# Ratings missing from this dictionary are skipped as invalid.
RATING_TO_CLASS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
NUM_CLASSES = max(RATING_TO_CLASS.values()) + 1
SEED = 42                      # same seed -> same split every time
EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")   # tried if the CSV name has no extension
# -------------------------------------------------------------------


def read_rows():
    """Returns a list of (image_name, rating_text) pairs, with or without a header row."""
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        if DELIMITER is not None:
            reader = csv.reader(f, delimiter=DELIMITER)
        else:
            try:
                reader = csv.reader(f, dialect=csv.Sniffer().sniff(sample, delimiters=",;\t"))
            except csv.Error:
                reader = csv.reader(f)                # fall back to comma
        rows = [r for r in reader if any(cell.strip() for cell in r)]    # drop blank lines

    if not rows:
        sys.exit(f"{CSV_PATH} is empty.")

    img_i, rat_i = IMAGE_COL, RATING_COL
    if HAS_HEADER:
        header = [h.strip() for h in rows[0]]
        rows = rows[1:]
        try:
            img_i = header.index(IMAGE_COL) if isinstance(IMAGE_COL, str) else IMAGE_COL
            rat_i = header.index(RATING_COL) if isinstance(RATING_COL, str) else RATING_COL
        except ValueError:
            sys.exit(f"Column name not found in {CSV_PATH}. Columns are: {header}")
    elif isinstance(img_i, str) or isinstance(rat_i, str):
        sys.exit("HAS_HEADER is False, so IMAGE_COL and RATING_COL must be column numbers (0 = first column).")

    pairs, short = [], []
    for r in rows:
        if max(img_i, rat_i) >= len(r):
            short.append(r)
            continue
        pairs.append((r[img_i], r[rat_i]))
    if short:
        print(f"WARNING: {len(short)} rows had too few columns and were skipped: {short[:3]}")

    print(f"Read {len(pairs)} rows from {CSV_PATH}. First row: image={pairs[0][0]!r}, rating={pairs[0][1]!r}")
    return pairs


_INDEX = None


def _build_index():
    """Maps lower-case file name -> list of full paths, for every file under IMAGE_DIR (subfolders included)."""
    index = defaultdict(list)
    for folder, _, files in os.walk(IMAGE_DIR):
        for fn in files:
            index[fn.lower()].append(os.path.join(folder, fn))
    return index


def find_image(name):
    """Looks in IMAGE_DIR first, then in all of its subfolders (file name match, case-insensitive)."""
    global _INDEX
    path = os.path.join(IMAGE_DIR, name)
    if os.path.isfile(path):
        return path
    for ext in EXTENSIONS:
        if os.path.isfile(path + ext):
            return path + ext
    if _INDEX is None:
        _INDEX = _build_index()
    base = os.path.basename(name.replace("\\", "/")).lower()
    for candidate in [base] + [base + ext for ext in EXTENSIONS]:
        hits = _INDEX.get(candidate)
        if hits:
            if len(hits) > 1:
                print(f"WARNING: '{name}' exists {len(hits)} times under '{IMAGE_DIR}', using {hits[0]}")
            return hits[0]
    return None


def check_decodable(path):
    """Fully decodes the image (not just the header), so truncated/corrupt files are caught too."""
    try:
        with Image.open(path) as im:
            im.load()
        return None                                   # no error
    except Exception as e:                            # PIL raises many different error types
        return f"{type(e).__name__}: {e}"


def split_counts(n):
    """(train, val, test) image counts for a class with n images."""
    n_val = int(n * VAL_FRAC + 0.5)
    n_test = int(n * TEST_FRAC + 0.5)
    if n >= 3:                                        # make sure val and test are never empty
        n_val, n_test = max(n_val, 1), max(n_test, 1)
    return n - n_val - n_test, n_val, n_test


def main():
    if abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) > 1e-9:
        sys.exit("TRAIN_FRAC + VAL_FRAC + TEST_FRAC must add up to 1.")
    if os.path.exists(OUT_DIR):
        sys.exit(f"'{OUT_DIR}' already exists. Rename or delete the old split first so the two don't get mixed.")

    if not os.path.isdir(IMAGE_DIR):
        sys.exit(f"IMAGE_DIR '{IMAGE_DIR}' does not exist or is not a folder. Fix the path in the config block.")

    # --- read CSV and locate the images ---
    by_rating = defaultdict(list)
    seen, missing, bad = {}, [], []
    corrupt, corrupt_paths = [], set()                # images that exist but cannot be decoded
    for name, rating_text in read_rows():
        name = name.strip()
        try:
            rating = int(round(float(rating_text.strip().replace(",", "."))))
        except ValueError:
            bad.append((name, rating_text))
            continue
        if rating not in RATING_TO_CLASS:
            bad.append((name, rating_text))
            continue
        path = find_image(name)
        if path is None:
            missing.append(name)
            continue
        if path in seen:
            if seen[path] != rating:
                sys.exit(f"'{name}' appears more than once with different ratings ({seen[path]} and {rating}).")
            continue                                  # exact duplicate row, keep one
        if path in corrupt_paths:
            continue                                  # already reported
        error = check_decodable(path)
        if error is not None:
            corrupt.append((name, error))
            corrupt_paths.add(path)
            continue
        seen[path] = rating
        by_rating[RATING_TO_CLASS[rating]].append(path)   # seen[path] keeps the original rating

    if missing:
        print(f"WARNING: {len(missing)} images from the CSV were not found in '{IMAGE_DIR}' (skipped): {missing[:5]}...")
    if bad:
        print(f"WARNING: {len(bad)} rows had an invalid rating (skipped): {bad[:5]}...")
    if corrupt:
        print(f"WARNING: {len(corrupt)} images could not be decoded and were skipped:")
        for name, error in corrupt[:10]:
            print(f"    {name}: {error}")
        if len(corrupt) > 10:
            print(f"    ... and {len(corrupt) - 10} more (all listed in {OUT_DIR}/skipped_images.csv)")

    if not seen:
        found = [os.path.join(d, f) for d, _, fs in os.walk(IMAGE_DIR) for f in fs][:5]
        sys.exit("No usable images found, so nothing was written. Files actually inside IMAGE_DIR "
                 f"(first 5): {found if found else 'NONE, the folder is empty'}. "
                 "Check IMAGE_DIR and that the CSV names match the file names.")

    basenames = [os.path.basename(p) for p in seen]
    if len(set(basenames)) != len(basenames):
        sys.exit("Two different images share the same file name; rename one so they can share a folder.")

    # --- split every class separately ---
    rng = random.Random(SEED)
    assignment = []                                   # (path, rating, split)
    summary = {}
    for rating in range(NUM_CLASSES):
        files = sorted(by_rating.get(rating, []))
        rng.shuffle(files)
        n_train, n_val, n_test = split_counts(len(files))
        if len(files) < 3:
            print(f"WARNING: class {rating} has only {len(files)} image(s); val/test will be empty for it.")
        parts = {"train": files[:n_train],
                 "val": files[n_train:n_train + n_val],
                 "test": files[n_train + n_val:]}
        summary[rating] = {k: len(v) for k, v in parts.items()}
        for split, items in parts.items():
            assignment += [(p, rating, split) for p in items]

    # --- create folders and copy ---
    for split in ("train", "val", "test"):
        for rating in range(NUM_CLASSES):
            os.makedirs(os.path.join(OUT_DIR, split, str(rating)), exist_ok=True)
    for path, rating, split in assignment:
        shutil.copy2(path, os.path.join(OUT_DIR, split, str(rating), os.path.basename(path)))

    with open(os.path.join(OUT_DIR, "split_assignment.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "class", "original_rating", "split"])
        for path, cls, split in sorted(assignment, key=lambda a: (a[1], a[2], a[0])):
            w.writerow([os.path.basename(path), cls, seen[path], split])

    skipped = ([(n, "not found") for n in missing]
               + [(n, f"invalid rating: {r!r}") for n, r in bad]
               + [(n, f"cannot be decoded ({e})") for n, e in corrupt])
    if skipped:
        with open(os.path.join(OUT_DIR, "skipped_images.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "reason"])
            w.writerows(skipped)

    # --- summary ---
    print(f"\n{'class':>6} {'total':>6} {'train':>12} {'val':>10} {'test':>10}")
    totals = {"train": 0, "val": 0, "test": 0}
    for rating in range(NUM_CLASSES):
        s = summary[rating]
        n = sum(s.values())
        pct = lambda k: f"{s[k]} ({100 * s[k] / n:.0f}%)" if n else "0"
        print(f"{rating:>6} {n:>6} {pct('train'):>12} {pct('val'):>10} {pct('test'):>10}")
        for k in totals:
            totals[k] += s[k]
    n_all = sum(totals.values())
    print(f"{'all':>6} {n_all:>6} " + " ".join(f"{totals[k]} ({100 * totals[k] / n_all:.0f}%)".rjust(w)
                                              for k, w in (("train", 12), ("val", 10), ("test", 10))))
    print(f"\nSplit written to '{OUT_DIR}/' (assignment list: {OUT_DIR}/split_assignment.csv)")


if __name__ == "__main__":
    main()