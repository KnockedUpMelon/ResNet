"""
Rebuilds the two original-image (OG) datasets that the OGImagesSTD and OGImagesNorm runs used:

    NicheDataset/      standard split   train 289 / val 37 / test 37
    NicheDatasetNorm/  balanced split   train 75 (15 per rating) / val 37 / test 251

Only the split records are in git, not the images, so this copies the original rated frames
(the REBLADE_Rated_Images folder) back into exactly the same <split>/<rating>/ folders as before:
  - NicheDataset:      NicheDataset/split_assignment.csv
  - NicheDatasetNorm:  the same val images, the 251 test images the OGImagesNorm run was tested on
                       (Models/OGImagesNorm/Seed 62326/test_predictions.csv), everything else in train
These are the same paths that .gitignore lists, so git keeps ignoring the images.

Every source image is fully decoded first; if one is missing or broken, nothing is copied.
Images are COPIED (the originals are untouched). Files already in place are skipped, so rerunning is safe.

Usage (from any folder):
    python Build_OG_Datasets.py "<folder with the original frames>"
e.g. python Build_OG_Datasets.py "C:\\Users\\me\\Documents\\reblade-data\\REBLADE_Rated_Images\\REBLADE_Rated_Images"
"""

import csv
import os
import shutil
import sys
from collections import Counter

from PIL import Image

# ----------------------------- Config -----------------------------
ORIGINALS_DIR = None        # folder with frame_XXXXXX*.png; or pass it as the first command-line argument
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STD_CSV = os.path.join(BASE_DIR, "NicheDataset", "split_assignment.csv")
NORM_TEST_CSV = os.path.join(BASE_DIR, "Models", "OGImagesNorm", "Seed 62326", "test_predictions.csv")
NUM_RATINGS = 5
NORM_TRAIN_PER_RATING = 15
SPLITS = ("train", "val", "test")
EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
# -------------------------------------------------------------------


def read_csv(path):
    if not os.path.isfile(path):
        sys.exit(f"Missing {path}. Pull the repo first.")
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get_layouts():
    """{dataset folder: {image name: (split, rating)}} for both datasets."""
    std = {r["image"]: (r["split"], int(r["class"])) for r in read_csv(STD_CSV)}
    norm_test = {r["image"] for r in read_csv(NORM_TEST_CSV)}

    unknown = norm_test - set(std)
    if unknown:
        sys.exit(f"{len(unknown)} test images of the OGImagesNorm run are not in {STD_CSV}, e.g. {sorted(unknown)[:3]}")
    in_val = {n for n, (s, _) in std.items() if s == "val" and n in norm_test}
    if in_val:
        sys.exit(f"{len(in_val)} OGImagesNorm test images are validation images in the standard split, e.g. {sorted(in_val)[:3]}")

    norm = {}
    for name, (split, rating) in std.items():
        if name in norm_test:
            norm[name] = ("test", rating)
        elif split == "val":
            norm[name] = ("val", rating)
        else:
            norm[name] = ("train", rating)

    per_rating = Counter(r for s, r in norm.values() if s == "train")
    if [per_rating[r] for r in range(NUM_RATINGS)] != [NORM_TRAIN_PER_RATING] * NUM_RATINGS:
        sys.exit(f"The balanced train split came out as {dict(per_rating)}, expected {NORM_TRAIN_PER_RATING} per rating.")
    return {"NicheDataset": std, "NicheDatasetNorm": norm}


def find_originals_dir(src, a_name):
    """Accepts the frames folder itself or the outer folder of the zip (REBLADE_Rated_Images/REBLADE_Rated_Images)."""
    if os.path.isfile(os.path.join(src, a_name)):
        return src
    nested = os.path.join(src, "REBLADE_Rated_Images")
    if os.path.isfile(os.path.join(nested, a_name)):
        return nested
    return src


def check_sources(src, names):
    """Every needed original must exist and decode completely. Returns {name: path}."""
    paths, problems, sizes = {}, [], Counter()
    names = sorted(names)
    for i, name in enumerate(names, 1):
        path = os.path.join(src, name)
        if not os.path.isfile(path):
            problems.append(f"{name}: not found")
        else:
            try:
                with Image.open(path) as im:
                    im.load()                       # full decode, catches truncated files
                    sizes[im.size] += 1
                paths[name] = path
            except Exception as e:                  # PIL raises many different error types
                problems.append(f"{name}: cannot be decoded ({type(e).__name__}: {e})")
        if i % 50 == 0 or i == len(names):
            print(f"  checked {i}/{len(names)}")

    print("Image sizes (W x H): " + ", ".join(f"{w}x{h} ({n} images)" for (w, h), n in sizes.items()))
    if problems:
        print(f"\n{len(problems)} problem(s), so nothing was copied:")
        for p in problems[:20]:
            print("  " + p)
        if len(problems) > 20:
            print(f"  ... and {len(problems) - 20} more")
        sys.exit(1)
    return paths


def build(dataset, layout, paths):
    copied = skipped = 0
    for name, (split, rating) in sorted(layout.items()):
        folder = os.path.join(BASE_DIR, dataset, split, str(rating))
        os.makedirs(folder, exist_ok=True)
        dst = os.path.join(folder, name)
        if os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(paths[name]):
            skipped += 1
            continue
        shutil.copy2(paths[name], dst)
        copied += 1
    return copied, skipped


def verify(dataset, layout):
    """Every image in its expected folder exactly once, nothing extra. Prints the counts."""
    found = {}
    for split in SPLITS:
        for rating in range(NUM_RATINGS):
            folder = os.path.join(BASE_DIR, dataset, split, str(rating))
            if os.path.isdir(folder):
                for f in os.listdir(folder):
                    if f.lower().endswith(EXTENSIONS):
                        found.setdefault(f, []).append((split, rating))

    counts = Counter(layout.values())
    for split in SPLITS:
        c = [counts[(split, r)] for r in range(NUM_RATINGS)]
        print(f"  {split:5s} {sum(c):4d} images, per rating {c}")

    wrong = sorted(n for n, loc in layout.items() if found.get(n) != [loc])
    extra = sorted(n for n in found if n not in layout)
    if wrong or extra:
        print(f"  WARNING: {len(wrong)} image(s) missing or in the wrong place {wrong[:3]}, "
              f"{len(extra)} unexpected image(s) {extra[:3]}")
        return False
    print("  OK: every image is in place, nothing extra")
    return True


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else ORIGINALS_DIR
    if not src or not os.path.isdir(src):
        sys.exit("Give the folder with the original frames, e.g.\n"
                 '  python Build_OG_Datasets.py ".../REBLADE_Rated_Images/REBLADE_Rated_Images"')

    layouts = get_layouts()
    names = set(layouts["NicheDataset"])
    src = find_originals_dir(src, sorted(names)[0])
    print(f"Checking {len(names)} original frames in {src}")
    paths = check_sources(src, names)

    all_ok = True
    for dataset, layout in layouts.items():
        copied, skipped = build(dataset, layout, paths)
        print(f"\n{dataset}: copied {copied}, already in place {skipped}")
        all_ok &= verify(dataset, layout)

    print("\nDone." if all_ok else "\nDone, but see the warnings above.")


if __name__ == "__main__":
    main()
