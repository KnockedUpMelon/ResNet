"""
Run the trained model on a folder of unlabeled video frames.

Outputs:
    frame_predictions.csv   one row per frame: predicted rating, confidence, per-rating probabilities
    frame_predictions.png   predicted rating over the video + distribution of predicted ratings

Uses the same preprocessing as training (grayscale, resize, normalization from mean_std.json).
Unreadable images are skipped and reported.
"""

import csv
import os
import re

# Same OpenMP workaround as in the training script; must be set before the imports below.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from train_resnet_ft import build_model, CKPT_PATH, NUM_CLASSES, BASE_DIR, load_stats

# ----------------------------- Config -----------------------------
FRAMES_DIR = os.path.join(r"C:\\Users\\miaol\\Documents\\reblade-data\\BladeVideos", "data2")        # folder with all frames of the video
CHECKPOINT = CKPT_PATH                                # or an explicit path to a .pt file
OUTPUT_CSV = os.path.join(BASE_DIR, "frame_predictions.csv")
OUTPUT_PNG = os.path.join(BASE_DIR, "frame_predictions.png")
BATCH_SIZE = 32
NUM_WORKERS = 2
LOW_CONFIDENCE = 0.5       # frames below this confidence are counted as "uncertain" in the summary
SMOOTH_WINDOW = 9          # moving-median window (in frames) for the smoothed curve; must be odd
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# -------------------------------------------------------------------


def natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def frame_number(name, fallback):
    m = re.search(r"frame_(\d+)", name, flags=re.IGNORECASE)
    return int(m.group(1)) if m else fallback


class FrameDataset(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            with Image.open(self.paths[i]) as im:
                im.load()
                return self.transform(im), i
        except Exception:
            return None, i


def collate(batch):
    good = [(x, i) for x, i in batch if x is not None]
    bad = [i for x, i in batch if x is None]
    if not good:
        return None, [], bad
    return torch.stack([x for x, _ in good]), [i for _, i in good], bad


def moving_median(values, window):
    if window <= 1:
        return values.copy()
    half = window // 2
    padded = np.pad(values, half, mode="edge")
    return np.array([np.median(padded[i:i + window]) for i in range(len(values))])


@torch.no_grad()
def predict_frames(model, paths, transform, device):
    loader = torch.utils.data.DataLoader(
        FrameDataset(paths, transform), batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, collate_fn=collate)
    probs_by_index, failed = {}, []
    done = 0
    for inputs, good_idx, bad_idx in loader:
        failed += bad_idx
        if inputs is not None:
            probs = torch.softmax(model(inputs.to(device)), dim=1).cpu().numpy()
            for i, p in zip(good_idx, probs):
                probs_by_index[i] = p
        done += len(good_idx) + len(bad_idx)
        print(f"  processed {done}/{len(paths)}", end="\r")
    print()
    return probs_by_index, failed


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    paths = sorted((os.path.join(FRAMES_DIR, f) for f in os.listdir(FRAMES_DIR)
                    if os.path.splitext(f)[1].lower() in EXTENSIONS),
                   key=lambda p: natural_key(os.path.basename(p)))
    if not paths:
        raise SystemExit(f"No images found in '{FRAMES_DIR}'")
    print(f"Found {len(paths)} frames in '{FRAMES_DIR}'")

    mean, std, resize_hw = load_stats()
    steps = [transforms.Grayscale(num_output_channels=1)]
    if resize_hw is not None:
        steps.append(transforms.Resize(resize_hw))
    transform = transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize((mean,), (std,))])

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model = model.to(device).eval()
    print(f"Loaded {os.path.basename(CHECKPOINT)} on {device}")

    probs_by_index, failed = predict_frames(model, paths, transform, device)
    if failed:
        print(f"WARNING: {len(failed)} frame(s) could not be read and were skipped:")
        for i in failed[:20]:
            print("  ", os.path.basename(paths[i]))
        if len(failed) > 20:
            print(f"   ... and {len(failed) - 20} more")

    order = sorted(probs_by_index)                      # frame order is preserved
    names = [os.path.basename(paths[i]) for i in order]
    frames = np.array([frame_number(n, k) for k, n in enumerate(names)])
    probs = np.stack([probs_by_index[i] for i in order])
    preds = probs.argmax(1)
    conf = probs.max(1)
    expected = probs @ np.arange(NUM_CLASSES)           # probability-weighted rating, e.g. 2.7
    smoothed = moving_median(preds.astype(float), SMOOTH_WINDOW)

    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_file", "frame_number", "predicted_rating", "confidence",
                    "smoothed_rating", "expected_rating"] + [f"p{c}" for c in range(NUM_CLASSES)])
        for k in range(len(names)):
            w.writerow([names[k], frames[k], preds[k], f"{conf[k]:.3f}", f"{smoothed[k]:.1f}",
                        f"{expected[k]:.2f}"] + [f"{p:.3f}" for p in probs[k]])
    print(f"\nSaved {OUTPUT_CSV}")

    counts = np.bincount(preds, minlength=NUM_CLASSES)
    print(f"\nPredicted ratings over {len(names)} frames:")
    for c in range(NUM_CLASSES):
        print(f"  rating {c}: {counts[c]:5d} frames ({100 * counts[c] / len(names):.1f}%)")
    print(f"Mean confidence: {conf.mean():.2f} | frames below {LOW_CONFIDENCE:.0%} confidence: "
          f"{(conf < LOW_CONFIDENCE).sum()} ({100 * (conf < LOW_CONFIDENCE).mean():.1f}%)")

    # Plot last, so a plotting problem can never cost you the results above
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1.5]})
    ax1.plot(frames, expected, lw=0.8, alpha=0.6, color="tab:blue", label="expected rating (probability-weighted)")
    sc = ax1.scatter(frames, preds, c=conf, cmap="viridis", s=10, vmin=0, vmax=1, label="predicted rating")
    ax1.plot(frames, smoothed, color="black", lw=1.5, label=f"median over {SMOOTH_WINDOW} frames")
    ax1.set_yticks(range(NUM_CLASSES))
    ax1.set_xlabel("Frame number")
    ax1.set_ylabel("Rating")
    ax1.set_title("Predicted rating over the video (dot color = confidence)")
    ax1.legend(loc="upper right", fontsize=8)
    fig.colorbar(sc, ax=ax1, label="Confidence")

    ax2.bar(range(NUM_CLASSES), counts, color="tab:blue")
    ax2.set_xticks(range(NUM_CLASSES))
    ax2.set_xlabel("Predicted rating")
    ax2.set_ylabel("Frames")
    ax2.set_title("Distribution of predicted ratings")

    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=120)
    print(f"Saved {OUTPUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()