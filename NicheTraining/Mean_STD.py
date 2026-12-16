"""
Compute the mean and std of a grayscale image set (training split only) with OpenCV.

Values are computed on pixel values scaled to [0, 1], which matches what
torchvision's ToTensor() produces, so they can be passed directly to
transforms.Normalize((MEAN,), (STD,)).

Requires: pip install opencv-python numpy
"""

import json
from pathlib import Path

import cv2
import numpy as np

# ----------------------------- Config -----------------------------
TRAIN_DIR = "C:\\Users\\miaol\\Documents\\GitHub\\ResNet\\NicheTraining\\Cropped_Dataset\\train"    # compute on the training split ONLY (no val/test leakage)
RESIZE_HW = (540, 860)         # (height, width) used in training; None = full resolution
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SAVE_JSON = "mean_std_cropped_halfres.json"
# -------------------------------------------------------------------


def load_gray(path: Path):
    """Load as single-channel float64 in [0, 1]. Handles 8-bit and 16-bit images."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:                      # RGB/BGR(A) file -> grayscale
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    img = img.astype(np.float64) / scale
    if RESIZE_HW is not None:
        h, w = RESIZE_HW
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)   # cv2 takes (width, height)
    return img


def main():
    paths = sorted(p for p in Path(TRAIN_DIR).rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise SystemExit(f"No images found in '{TRAIN_DIR}'")

    # Streaming sums, so memory use stays at one image regardless of dataset size
    pixel_sum, pixel_sq_sum, n_pixels = 0.0, 0.0, 0
    sizes = set()
    skipped = 0

    for i, p in enumerate(paths, 1):
        img = load_gray(p)
        if img is None:
            print(f"WARNING: could not read {p}")
            skipped += 1
            continue
        sizes.add(img.shape)
        pixel_sum += img.sum()
        pixel_sq_sum += np.square(img).sum()
        n_pixels += img.size
        if i % 50 == 0 or i == len(paths):
            print(f"  processed {i}/{len(paths)}")

    mean = pixel_sum / n_pixels
    std = np.sqrt(pixel_sq_sum / n_pixels - mean ** 2)

    print(f"\nImages used: {len(paths) - skipped} (skipped {skipped})")
    print(f"Image size(s) seen (H, W): {sorted(sizes)}")
    print(f"\nMEAN = {mean:.4f}")
    print(f"STD  = {std:.4f}")
    print(f"\nPaste into your training script:")
    print(f"    transforms.Normalize(({mean:.4f},), ({std:.4f},))")

    with open(SAVE_JSON, "w") as f:
        json.dump({"mean": mean, "std": std, "resize_hw": RESIZE_HW, "n_images": len(paths) - skipped}, f, indent=2)
    print(f"\nSaved to {SAVE_JSON}")


if __name__ == "__main__":
    main()