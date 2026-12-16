"""
Fine-tuning a pretrained ResNet on the small custom grayscale dataset (damage ratings 0-4).

The question being answered is: is an image a 0, a 1-3, or a 4?  Two ways to get there (TRAIN_CLASSES):
  "fine"    : train on all five ratings, then add up the probabilities of ratings 1, 2 and 3 to get the
              probability of the group "1-3". The model still learns the differences between 1, 2 and 3.
  "grouped" : train directly on the three groups.
Either way every metric (accuracy, QWK, confusion matrix, checkpoint choice) is computed on the three
groups 0 | 1-3 | 4, so the two ways can be compared fairly.

Training setup:
  - ImageNet-pretrained torchvision ResNet (1-channel adapted, new head with dropout)
  - differential learning rates (small for the backbone, larger for the new head), AdamW
  - backbone frozen for the first few epochs, then unfrozen
  - label smoothing, softened class-weighted loss and an optional cost matrix that punishes
    mistakes on groups 0 and 4 harder (USE_COST_LOSS, COST_MATRIX)
  - mixed precision on GPU, early stopping
  - checkpoint chosen on the validation recall averaged over the 3 groups, smoothed over 3 epochs, so one
    lucky epoch cannot win and small groups count as much as large ones (see CHECKPOINT_METRIC)
  - test set evaluated once at the end

Data augmentation: random resized crop, flips, rotation, blur, brightness/contrast jitter and noise,
training set only.

Expects (next to this script, or edit the paths below):
    dataset/train|val|test/<0-4>/*.png     (one folder per original rating, from split_dataset.py)
    mean_std.json                          (from compute_mean_std.py)

Saves everything a run produces (best checkpoint, test report, epoch log, training curves,
augmentation examples) into that run's own folder, see RUNS_FOLDER below:
    <RUNS_FOLDER>/Seed <seed>/

Requires torchvision >= 0.19 (v2.GaussianNoise) and PyTorch >= 2.3.
"""
##################################This is actually V3 but i cant change the name because of the other files that depend on it.####################################

import json
import os
import random

# Workaround for "OMP: Error #15 ... libiomp5md.dll already initialized" (must be set before imports)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.transforms import v2
from PIL import Image
from tqdm import tqdm

# ----------------------------- Config -----------------------------
ARCH = "resnet18"          # resnet18, resnet34, resnet50
NUM_EPOCHS = 60
BATCH_SIZE = 20
SEED = None                  # None = random, or set to an int for reproducibility
NUM_WORKERS = 2

# --- Classes ---
NUM_RATINGS = 5                      # folders dataset/<split>/0 ... 4
RATING_TO_GROUP = [0, 1, 1, 1, 2]    # rating -> group: 0 | 1-3 | 4
GROUP_NAMES = ["0", "1-3", "4"]
TRAIN_CLASSES = "fine"               # "fine" = train on 5 ratings, "grouped" = train on the 3 groups

PRETRAINED = True          # ImageNet weights (downloaded once)
WEIGHTS_PATH = None        # optional local .pth with torchvision weights, for offline use
FREEZE_EPOCHS = 3          # train only the new head for this many epochs first (0 = never freeze)

LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WEIGHT_DECAY = 1e-2
DROPOUT = 0.3
LABEL_SMOOTHING = 0.1
USE_CLASS_WEIGHTS = True
CLASS_WEIGHT_POWER = 0.5   # 1 = full inverse class frequency, 0.5 = square root (softer), 0 = no weighting
                           # Kept soft because the cost matrix below also punishes mistakes on 0 and 4;
                           # stacking strong class weights on top would correct the minority groups twice.
                           # With USE_COST_LOSS = False, 0.75 is a good value for very imbalanced data.

# --- Cost-sensitive loss: punish some group mistakes harder than others ---
# The loss adds COST_LAMBDA * (expected cost of the predicted group probabilities) to the cross-entropy.
# COST_MATRIX[true group][predicted group]: the cost of that mistake (0 on the diagonal). Groups are 0 | 1-3 | 4.
USE_COST_LOSS = True
COST_MATRIX = [[0, 2, 4],    # true 0   : called 1-3 costs 2, called 4 costs 4
               [1, 0, 1],    # true 1-3 : called 0 or 4 costs only 1
               [4, 2, 0]]    # true 4   : called 1-3 costs 2, called 0 costs 4
COST_LAMBDA = 1.0          # weight of the cost term; 0 = plain cross-entropy, larger = stronger punishment
USE_AMP = True             # mixed precision (only active on GPU; may not help on Pascal cards like the GTX 1060)

# --- Checkpoint selection and early stopping ---
# "smoothed_balanced_recall": highest validation recall averaged over the 3 groups (every group counts
#                         equally, however few images it has), further averaged over the last SMOOTH_WINDOW
#                         epochs (recommended for imbalanced data)
# "smoothed_group_loss" : lowest validation group NLL (loss on the 3-group probabilities) averaged over the
#                         last SMOOTH_WINDOW epochs; one lucky epoch cannot win
# "group_loss"          : lowest validation group NLL of a single epoch
# "smoothed_qwk"        : highest validation QWK averaged over the last SMOOTH_WINDOW epochs
# For the smoothed options the saved weights are those of the LAST epoch of the best window.
CHECKPOINT_METRIC = "smoothed_balanced_recall"   # see the list above
SMOOTH_WINDOW = 3
PATIENCE = 40              # early stopping: epochs without improvement of the selection score

# --- Augmentation (training set only) ---
AUGMENT = True
HFLIP = True               # set False if left/right matters for the rating
VFLIP = True               # set False if up/down matters for the rating
CROP_SCALE = (0.8, 1.0)    # fraction of the image kept by the random crop; raise the lower bound
                           # (e.g. 0.8) if crops start cutting the damage out of the picture
CROP_RATIO = (0.8, 1.25)
ROTATION_DEG = 30
P_ROTATE = 0.5
P_BLUR = 0.3
P_NOISE = 0.3
NOISE_SIGMA = 0.03
P_ERASE = 0.0              # random erasing is OFF: a patch can hide the damage that decides the rating.
                           # If you turn it on, patches are filled with the dataset's mean gray, not black.
ERASE_SCALE = (0.02, 0.10)
BRIGHTNESS = 0.3
CONTRAST = 0.3

# --- Example images that show what the augmentation does (only when AUGMENT = True) ---
SAVE_AUG_EXAMPLES = True   # grid: each row = original image followed by several augmented versions
AUG_GRID_IMAGES = 6        # number of source images (rows) in the grid
AUG_GRID_VERSIONS = 5      # augmented versions per source image
EXPORT_EPOCH_IMAGES = False  # also save every augmented training image of one epoch as its own PNG

# --- Where a run's files are saved ---
# Every run gets its own folder "<RUNS_FOLDER>/Seed <seed>" next to this script; a seed that already has a
# folder gets "Seed <seed> (2)", "(3)", ... so nothing is overwritten.
# Set RUNS_FOLDER = None to save next to the script instead (the old behaviour).
RUNS_FOLDER = os.path.join("Models", "FinalConfig")   # None = next to this script, or a folder name relative to this script
 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Cropped_Dataset_Norm")
STATS_JSON = os.path.join(BASE_DIR, "mean_std_cropnorm.json")
RUN_TAG = f"{TRAIN_CLASSES}_{'aug' if AUGMENT else 'noaug'}"   # appended to output names so runs don't overwrite each other
CKPT_PATH = os.path.join(BASE_DIR, f"{ARCH}_ft_{RUN_TAG}_best.pt")
OUT_DIR = BASE_DIR         # main() points this (and CKPT_PATH) at the run's own folder
# -------------------------------------------------------------------

assert TRAIN_CLASSES in ("fine", "grouped"), "TRAIN_CLASSES must be 'fine' or 'grouped'"
assert CHECKPOINT_METRIC in ("smoothed_group_loss", "group_loss", "smoothed_qwk", "smoothed_balanced_recall"), \
    "CHECKPOINT_METRIC must be 'smoothed_group_loss', 'group_loss', 'smoothed_qwk' or 'smoothed_balanced_recall'"
assert len(RATING_TO_GROUP) == NUM_RATINGS

NUM_GROUPS = max(RATING_TO_GROUP) + 1
assert np.asarray(COST_MATRIX).shape == (NUM_GROUPS, NUM_GROUPS), \
    f"COST_MATRIX must be {NUM_GROUPS}x{NUM_GROUPS} (rows = true group, columns = predicted group)"
NUM_CLASSES = NUM_RATINGS if TRAIN_CLASSES == "fine" else NUM_GROUPS     # outputs of the network
# which group each network output class belongs to, and the matrix that adds probabilities up per group
CLASS_TO_GROUP = np.array(RATING_TO_GROUP if TRAIN_CLASSES == "fine" else range(NUM_GROUPS))
GROUP_MATRIX = np.eye(NUM_GROUPS, dtype=np.float32)[CLASS_TO_GROUP]      # (NUM_CLASSES, NUM_GROUPS)
_TARGET_MAP = np.array(RATING_TO_GROUP if TRAIN_CLASSES == "grouped" else range(NUM_RATINGS))

BUILDERS = {"resnet18": models.resnet18, "resnet34": models.resnet34, "resnet50": models.resnet50}


def target_map(rating):
    """Folder rating -> training label (module-level so DataLoader workers on Windows can pickle it)."""
    return int(_TARGET_MAP[rating])


def build_model(pretrained=True):
    """torchvision ResNet with a 1-channel stem and a new NUM_CLASSES head."""
    use_download = pretrained and WEIGHTS_PATH is None
    model = BUILDERS[ARCH](weights="IMAGENET1K_V1" if use_download else None)
    if pretrained and WEIGHTS_PATH is not None:
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))

    # RGB -> 1 channel: sum the three input-channel filters so pretrained edge detectors still work
    old = model.conv1
    new = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size, stride=old.stride,
                    padding=old.padding, bias=False)
    with torch.no_grad():
        new.weight.copy_(old.weight.sum(dim=1, keepdim=True))
    model.conv1 = new

    model.fc = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(model.fc.in_features, NUM_CLASSES))
    return model


def set_backbone_trainable(model, trainable):
    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad = trainable


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_run_dir(seed):
    """Create and return this run's own output folder: RUNS_FOLDER/Seed <seed> (or 'Seed <seed> (2)', ... if taken)."""
    if RUNS_FOLDER is None:
        return BASE_DIR
    base = os.path.join(BASE_DIR, RUNS_FOLDER, f"Seed {seed}")
    path, n = base, 1
    while os.path.exists(path):
        n += 1
        path = f"{base} ({n})"
    os.makedirs(path)
    return path


def latest_run_dir():
    """Folder holding the newest checkpoint for the current settings (a run folder, or next to this script).
    Used by Predict.py to find the run to evaluate."""
    name = os.path.basename(CKPT_PATH)
    candidates = [BASE_DIR]
    if RUNS_FOLDER is not None:
        root = os.path.join(BASE_DIR, RUNS_FOLDER)
        if os.path.isdir(root):
            candidates += [os.path.join(root, d) for d in os.listdir(root)]
    candidates = [d for d in candidates if os.path.isfile(os.path.join(d, name))]
    if not candidates:
        return BASE_DIR
    return max(candidates, key=lambda d: os.path.getmtime(os.path.join(d, name)))


def load_stats():
    with open(STATS_JSON) as f:
        stats = json.load(f)
    resize_hw = tuple(stats["resize_hw"]) if stats.get("resize_hw") else None
    return stats["mean"], stats["std"], resize_hw


def build_train_transform(mean, std, resize_hw, out_hw):
    """Training-time augmentation. Output: 1-channel float tensor, normalized with the dataset stats."""
    steps = [v2.Grayscale(num_output_channels=1)]
    if resize_hw is not None:
        steps.append(v2.Resize(resize_hw))                      # (height, width)

    # Random crop varies how much background is visible and where the blade sits in the frame
    steps.append(v2.RandomResizedCrop(out_hw, scale=CROP_SCALE, ratio=CROP_RATIO))
    if HFLIP:
        steps.append(v2.RandomHorizontalFlip())
    if VFLIP:
        steps.append(v2.RandomVerticalFlip())
    steps += [
        # rotation corners are filled with the dataset's mean gray instead of black
        v2.RandomApply([v2.RandomRotation(ROTATION_DEG, fill=int(round(mean * 255)))], p=P_ROTATE),
        v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 2.0))], p=P_BLUR),
        v2.ColorJitter(brightness=BRIGHTNESS, contrast=CONTRAST),   # saturation/hue are irrelevant in grayscale
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.RandomApply([v2.GaussianNoise(sigma=NOISE_SIGMA)], p=P_NOISE),
    ]
    if P_ERASE > 0:                                                 # off by default, see config
        steps.append(v2.RandomErasing(p=P_ERASE, scale=ERASE_SCALE, value=mean))
    steps.append(v2.Normalize((mean,), (std,)))
    return v2.Compose(steps)


def get_output_hw(resize_hw):
    """(height, width) the images have after resizing; read from the first training image if no resize is set."""
    if resize_hw is not None:
        return resize_hw
    probe = datasets.ImageFolder(os.path.join(DATA_DIR, "train"))
    with Image.open(probe.samples[0][0]) as im:
        w, h = im.size
    return (h, w)


def get_loaders(mean, std, resize_hw):
    base = [transforms.Grayscale(num_output_channels=1)]
    if resize_hw is not None:
        base.append(transforms.Resize(resize_hw))              # (height, width)
    norm = [transforms.ToTensor(), transforms.Normalize((mean,), (std,))]

    eval_tf = transforms.Compose(base + norm)
    if AUGMENT:
        train_tf = build_train_transform(mean, std, resize_hw, get_output_hw(resize_hw))
    else:
        train_tf = eval_tf

    sets = {
        "train": datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf, target_transform=target_map),
        "val": datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=eval_tf, target_transform=target_map),
        "test": datasets.ImageFolder(os.path.join(DATA_DIR, "test"), transform=eval_tf, target_transform=target_map),
    }

    expected = [str(i) for i in range(NUM_RATINGS)]
    for name, ds in sets.items():
        if ds.classes != expected:
            raise SystemExit(f"'{name}' split has class folders {ds.classes}, expected {expected}. "
                             f"Run split_dataset.py again (it keeps one folder per rating 0-{NUM_RATINGS - 1}) "
                             f"or check that every rating is present in every split.")

    split_info = {}
    group_of_rating = np.array(RATING_TO_GROUP)
    for name, ds in sets.items():
        counts = np.bincount(ds.targets, minlength=NUM_RATINGS)    # ds.targets = original folder ratings
        split_info[name] = counts.tolist()
        group_counts = np.bincount(group_of_rating[ds.targets], minlength=NUM_GROUPS).tolist()
        print(f"{name:5s}: {len(ds):4d} images, per rating {counts.tolist()}, per group {group_counts}")

    kw = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True,
              persistent_workers=NUM_WORKERS > 0)
    loaders = (
        # drop_last avoids a final batch of one image, which makes BatchNorm raise an error in training
        torch.utils.data.DataLoader(sets["train"], shuffle=True, drop_last=True, **kw),
        torch.utils.data.DataLoader(sets["val"], shuffle=False, **kw),
        torch.utils.data.DataLoader(sets["test"], shuffle=False, **kw),
    )
    train_targets = np.array([target_map(t) for t in sets["train"].targets])
    train_counts = np.bincount(train_targets, minlength=NUM_CLASSES)     # per network output class
    return loaders, train_counts, split_info


# ----------------------- Metrics (always on the 3 groups) -----------------------
def quadratic_weighted_kappa(preds, labels, n=NUM_GROUPS):
    """1 = perfect agreement, 0 = chance level. Large mistakes are penalized more."""
    obs = np.zeros((n, n))
    for t, p in zip(labels, preds):
        obs[t, p] += 1
    hist_t, hist_p = obs.sum(axis=1), obs.sum(axis=0)
    expected = np.outer(hist_t, hist_p) / max(obs.sum(), 1)
    idx = np.arange(n)
    weights = (idx[:, None] - idx[None, :]) ** 2 / (n - 1) ** 2
    denom = (weights * expected).sum()
    return 1.0 - (weights * obs).sum() / denom if denom > 0 else 0.0


def group_view(probs, labels):
    """Network class probabilities -> (predicted group, true group, group probabilities)."""
    gp = probs @ GROUP_MATRIX                       # probabilities of ratings in a group are added up
    return gp.argmax(1), CLASS_TO_GROUP[labels], gp


def group_nll(gp, group_labels):
    """Average negative log-probability given to the true group (lower is better, unweighted)."""
    p = gp[np.arange(len(group_labels)), group_labels]
    return float(-np.log(np.clip(p, 1e-8, None)).mean())


def summarize(group_preds, group_labels):
    acc = 100.0 * (group_preds == group_labels).mean()
    mae = np.abs(group_preds - group_labels).mean()
    return acc, mae, quadratic_weighted_kappa(group_preds, group_labels)


def confusion(preds, labels, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    return cm


def group_recalls(cm):
    return [100.0 * cm[i, i] / cm[i].sum() if cm[i].sum() else float("nan") for i in range(len(cm))]


def balanced_recall(group_preds, group_labels):
    """Recall averaged over the groups (every group counts equally). Groups without images are ignored."""
    return float(np.nanmean(group_recalls(confusion(group_preds, group_labels, NUM_GROUPS))))


def trailing_mean(values, window=None):
    """Moving average over the last `window` values; None for the first window-1 epochs."""
    window = window or SMOOTH_WINDOW
    return [float(np.mean(values[i - window + 1:i + 1])) if i >= window - 1 else None for i in range(len(values))]


def selection_score(history):
    """Higher is better. Decides which epoch's weights are kept and when early stopping triggers."""
    if CHECKPOINT_METRIC == "group_loss":
        return -history[-1]["val_group_nll"]
    if len(history) < SMOOTH_WINDOW:                # not enough epochs yet to average
        return -float("inf")
    recent = history[-SMOOTH_WINDOW:]
    if CHECKPOINT_METRIC == "smoothed_group_loss":
        return -float(np.mean([h["val_group_nll"] for h in recent]))
    if CHECKPOINT_METRIC == "smoothed_balanced_recall":
        return float(np.mean([h["val_bal_recall"] for h in recent]))
    return float(np.mean([h["val_qwk"] for h in recent]))


# ----------------------- Cost-sensitive loss -----------------------
class CostSensitiveLoss(nn.Module):
    """
    Cross-entropy plus the expected cost of the group probabilities.
    Expected cost of an image = sum over groups g of P(g) * COST_MATRIX[true group][g], where P(g) is the sum
    of the probabilities of the network classes that belong to group g. Mistakes with a high cost therefore
    hurt more, and the cost term works the same whether the model is trained on ratings or on groups.
    """

    def __init__(self, base, group_mat, class_to_group, cost, lam):
        super().__init__()
        self.base = base
        self.group_mat = group_mat              # (network classes, groups)
        self.class_to_group = class_to_group    # (network classes,)
        self.cost = cost                        # (groups, groups): rows = true, columns = predicted
        self.lam = lam

    def forward(self, logits, labels):
        ce = self.base(logits, labels)
        group_probs = torch.softmax(logits, 1) @ self.group_mat                 # (batch, groups)
        expected_cost = (group_probs * self.cost[self.class_to_group[labels]]).sum(1).mean()
        return ce + self.lam * expected_cost


# ----------------------- Training / evaluation loops -----------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp,
                    epoch, num_epochs, frozen, group_mat, class_to_group):
    model.train()
    if frozen:                                   # keep the frozen backbone's BatchNorm statistics fixed
        for name, m in model.named_children():
            if name != "fc":
                m.eval()
    running_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{num_epochs} [train]{' (backbone frozen)' if frozen else ''}")
    for inputs, labels in pbar:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, enabled=use_amp):
            outputs = model(inputs)
        loss = criterion(outputs.float(), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * inputs.size(0)
        with torch.no_grad():                    # training accuracy is measured on the 3 groups, like validation
            pred_g = (torch.softmax(outputs.float(), 1) @ group_mat).argmax(1)
            correct += pred_g.eq(class_to_group[labels]).sum().item()
        total += labels.size(0)
        pbar.set_postfix(loss=f"{running_loss / total:.3f}", acc=f"{100.0 * correct / total:.1f}%")

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp, desc="[val]"):
    """Returns the loss, the class probabilities (N, NUM_CLASSES) and the labels (training labels)."""
    model.eval()
    running_loss, total = 0.0, 0
    all_probs, all_labels = [], []

    for inputs, labels in tqdm(loader, desc=f"           {desc} ", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device, enabled=use_amp):
            outputs = model(inputs)
        loss = criterion(outputs.float(), labels)

        running_loss += loss.item() * inputs.size(0)
        total += labels.size(0)
        all_probs.append(torch.softmax(outputs.float(), 1).cpu())
        all_labels.append(labels.cpu())

    return running_loss / total, torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


# ----------------------- Reports -----------------------
def print_matrix(cm, title, names):
    n = len(names)
    print(f"\n{title} (rows = true, columns = predicted):")
    print("      " + " ".join(f"{nm:>5s}" for nm in names))
    for i in range(n):
        print(f"  {names[i]:>3s} " + " ".join(f"{v:>5d}" for v in cm[i]))


def print_test_report(probs, labels):
    gpred, glab, _ = group_view(probs, labels)
    cm_g = confusion(gpred, glab, NUM_GROUPS)
    print_matrix(cm_g, f"Confusion matrix, groups {' | '.join(GROUP_NAMES)}", GROUP_NAMES)
    if TRAIN_CLASSES == "fine":
        cm_r = confusion(probs.argmax(1), labels, NUM_RATINGS)
        print_matrix(cm_r, "Confusion matrix, individual ratings (for information)",
                     [str(i) for i in range(NUM_RATINGS)])

    acc, mae, qwk = summarize(gpred, glab)
    print(f"\nAccuracy (groups): {acc:.2f}%")
    print(f"Balanced recall (groups): {balanced_recall(gpred, glab):.2f}%")
    print(f"Quadratic weighted kappa (groups): {qwk:.3f}")
    print(f"Mean absolute error (group steps): {mae:.3f}")
    for name, r in zip(GROUP_NAMES, group_recalls(cm_g)):
        print(f"Recall, group {name}: {r:.1f}%")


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


def save_test_report(probs, labels, test_loss, selected, split_info, class_weights, path):
    """One image: confusion matrix/matrices on the left, all printed numbers and settings on the right."""
    gpred, glab, gp = group_view(probs, labels)
    cm_g = confusion(gpred, glab, NUM_GROUPS)
    acc, mae, qwk = summarize(gpred, glab)
    recalls = group_recalls(cm_g)
    fine = TRAIN_CLASSES == "fine"

    fig = plt.figure(figsize=(20 if fine else 15, 6.8))
    gs = fig.add_gridspec(1, 3 if fine else 2, width_ratios=[1, 1.0, 1.5] if fine else [1, 1.4])
    _draw_matrix(fig.add_subplot(gs[0]), cm_g, f"Test confusion matrix, groups", GROUP_NAMES)
    if fine:
        _draw_matrix(fig.add_subplot(gs[1]), confusion(probs.argmax(1), labels, NUM_RATINGS),
                     "Individual ratings (for information)", [str(i) for i in range(NUM_RATINGS)])
    ax_txt = fig.add_subplot(gs[-1])
    ax_txt.axis("off")

    lines = [
        f"TEST RESULTS (checkpoint from epoch {selected['epoch']}, chosen by {CHECKPOINT_METRIC})",
        f"  Groups:                       {' | '.join(GROUP_NAMES)}",
        f"  Accuracy (groups):            {acc:.2f}%",
        f"  Balanced recall (groups):     {balanced_recall(gpred, glab):.2f}%",
        f"  Quadratic weighted kappa:     {qwk:.3f}",
        f"  Mean absolute error:          {mae:.3f} group steps",
        f"  Test loss (training loss):    {test_loss:.4f}",
        f"  Test loss (groups, NLL):      {group_nll(gp, glab):.4f}",
        "  Recall per group:             " + ", ".join(f"{n}: {r:.0f}%" for n, r in zip(GROUP_NAMES, recalls)),
        f"  Validation at that epoch:     balanced recall {selected['val_bal_recall']:.1f}%, "
        f"QWK {selected['val_qwk']:.3f}, group NLL {selected['val_group_nll']:.3f}",
        "",
        "DATA (images per rating 0-%d)" % (NUM_RATINGS - 1),
    ]
    for name in ("train", "val", "test"):
        c = split_info[name]
        gcount = np.bincount(np.array(RATING_TO_GROUP)[np.repeat(np.arange(NUM_RATINGS), c)], minlength=NUM_GROUPS)
        lines.append(f"  {name:<5s} {sum(c):>4d} total  {c}  groups {gcount.tolist()}")
    if class_weights is not None:
        lines.append(f"  class weights (power {CLASS_WEIGHT_POWER}): {[round(float(x), 2) for x in class_weights]}")
    lines += [
        "",
        "SETTINGS",
        f"  {ARCH}, pretrained={PRETRAINED}, epochs<={NUM_EPOCHS}, batch={BATCH_SIZE}, seed={SEED}",
        f"  trained on: {TRAIN_CLASSES} ({NUM_CLASSES} output classes)",
        f"  lr backbone/head: {LR_BACKBONE} / {LR_HEAD}, weight decay {WEIGHT_DECAY}",
        f"  frozen epochs {FREEZE_EPOCHS}, dropout {DROPOUT}, label smoothing {LABEL_SMOOTHING}",
        (f"  cost-sensitive loss: ON, lambda {COST_LAMBDA}, costs {COST_MATRIX}" if USE_COST_LOSS
         else "  cost-sensitive loss: OFF"),
        f"  patience {PATIENCE}, checkpoint metric {CHECKPOINT_METRIC}"
        + (f" (average of {SMOOTH_WINDOW} epochs)" if CHECKPOINT_METRIC.startswith("smoothed") else ""),
        f"  augmentation: {'ON' if AUGMENT else 'OFF'}",
    ]
    if AUGMENT:
        lines += [
            f"    crop scale {CROP_SCALE}, hflip {HFLIP}, vflip {VFLIP}",
            f"    rotation {ROTATION_DEG} deg (p={P_ROTATE}), blur p={P_BLUR}",
            f"    brightness/contrast {BRIGHTNESS}/{CONTRAST}, noise p={P_NOISE}, erase p={P_ERASE}",
        ]
    ax_txt.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved test report image to {path}")


def save_epoch_log(history, best_idx, path):
    """Image of the per-epoch table printed during training (selected epoch highlighted)."""
    avg = trailing_mean([r["val_group_nll"] for r in history])
    cols = ["Epoch", "Train loss", "Train acc %", "Val loss", "Val group NLL", f"NLL avg{SMOOTH_WINDOW}",
            "Val acc %", "Val bal. recall %", "Val MAE", "Val QWK"]
    rows = [[r["epoch"], f"{r['train_loss']:.4f}", f"{r['train_acc']:.2f}", f"{r['val_loss']:.4f}",
             f"{r['val_group_nll']:.4f}", "-" if a is None else f"{a:.4f}",
             f"{r['val_acc']:.2f}", f"{r['val_bal_recall']:.1f}", f"{r['val_mae']:.3f}", f"{r['val_qwk']:.3f}"]
            for r, a in zip(history, avg)]

    fig, ax = plt.subplots(figsize=(13, 0.32 * (len(rows) + 1) + 1.0))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.3)
    for c in range(len(cols)):
        tbl[0, c].set_facecolor("#dddddd")
        tbl[best_idx + 1, c].set_facecolor("#cfe8cf")
    ax.set_title(f"Training log (green = selected checkpoint, epoch {history[best_idx]['epoch']}; "
                 f"accuracy/recall/MAE/QWK on groups {' | '.join(GROUP_NAMES)})")

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved epoch log image to {path}")


def save_augmentation_examples(train_ds, mean, std, resize_hw):
    """
    Demonstrates the augmentation using the real training transform.
      - augmentation_examples.png: one row per source image = original, then several augmented versions
      - augmentation_epoch_examples/ (if EXPORT_EPOCH_IMAGES): one augmented version of every training
        image, i.e. exactly what the model sees in one epoch, named <index>_rating<rating>.png
    Random state is restored afterwards, so this does not change how training itself runs.
    """
    from torchvision.utils import save_image

    out_hw = get_output_hw(resize_hw)
    orig_tf = transforms.Compose([transforms.Grayscale(num_output_channels=1),
                                  transforms.Resize(out_hw), transforms.ToTensor()])

    def undo_norm(x):
        return (x * std + mean).clamp(0, 1)

    py_state = random.getstate()
    with torch.random.fork_rng():
        torch.manual_seed(0)
        random.seed(0)

        idxs = random.sample(range(len(train_ds)), min(AUG_GRID_IMAGES, len(train_ds)))
        rows = []
        for i in idxs:
            with Image.open(train_ds.samples[i][0]) as im:
                rows.append(orig_tf(im))
            rows.extend(undo_norm(train_ds[i][0]) for _ in range(AUG_GRID_VERSIONS))
        grid_path = os.path.join(OUT_DIR, "augmentation_examples.png")
        save_image(torch.stack(rows), grid_path, nrow=AUG_GRID_VERSIONS + 1, padding=4, pad_value=1.0)
        print(f"Saved augmentation examples to {grid_path} (first column = original)")

        if EXPORT_EPOCH_IMAGES:
            out_dir = os.path.join(OUT_DIR, "augmentation_epoch_examples")
            os.makedirs(out_dir, exist_ok=True)
            for i in range(len(train_ds)):
                x, _ = train_ds[i]
                save_image(undo_norm(x), os.path.join(out_dir, f"{i:04d}_rating{train_ds.targets[i]}.png"))
            print(f"Saved {len(train_ds)} augmented images (one epoch) to {out_dir}/")
    random.setstate(py_state)


def plot_history(history, best_idx):
    ep = [h["epoch"] for h in history]
    sel = history[best_idx]["epoch"]
    nll = [h["val_group_nll"] for h in history]
    nll_avg = trailing_mean(nll)
    bal = [h["val_bal_recall"] for h in history]
    bal_avg = trailing_mean(bal)
    plt.figure(figsize=(14, 9))

    plt.subplot(2, 2, 1)
    plt.plot(ep, [h["train_loss"] for h in history], label="Train loss")
    plt.plot(ep, [h["val_loss"] for h in history], label="Val loss (training loss, 5 ratings)" if TRAIN_CLASSES == "fine"
             else "Val loss (training loss)")
    plt.axvline(sel, color="gray", linestyle="--", label="Selected epoch")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()

    plt.subplot(2, 2, 2)                                     # the quantity the checkpoint is chosen on
    if CHECKPOINT_METRIC == "smoothed_balanced_recall":
        plt.plot(ep, bal, color="tab:green", alpha=0.45, label="Val balanced recall (each epoch)")
        avg_pts = [(e, a) for e, a in zip(ep, bal_avg) if a is not None]
        if avg_pts:
            plt.plot(*zip(*avg_pts), color="tab:green", linewidth=2.2, label=f"Average of {SMOOTH_WINDOW} epochs")
        if bal_avg[best_idx] is not None:
            plt.scatter([sel], [bal_avg[best_idx]], color="black", zorder=5)
        plt.ylabel("Balanced recall (%)")
        plt.title(f"Val balanced recall (selection metric: {CHECKPOINT_METRIC})")
    else:
        plt.plot(ep, nll, color="tab:orange", alpha=0.45, label="Val group NLL (each epoch)")
        avg_pts = [(e, a) for e, a in zip(ep, nll_avg) if a is not None]
        if avg_pts:
            plt.plot(*zip(*avg_pts), color="tab:orange", linewidth=2.2, label=f"Average of {SMOOTH_WINDOW} epochs")
        y_sel = {"smoothed_group_loss": nll_avg[best_idx], "group_loss": nll[best_idx]}.get(CHECKPOINT_METRIC)
        if y_sel is not None:
            plt.scatter([sel], [y_sel], color="black", zorder=5)
        plt.ylabel("NLL")
        plt.title(f"Val group NLL (selection metric: {CHECKPOINT_METRIC})")
    plt.axvline(sel, color="gray", linestyle="--", label="Selected epoch")
    plt.xlabel("Epochs")
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(ep, [h["train_acc"] for h in history], label="Train accuracy (groups)")
    plt.plot(ep, [h["val_acc"] for h in history], label="Val accuracy (groups)")
    plt.axvline(sel, color="gray", linestyle="--")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(ep, [h["val_qwk"] for h in history], label="Val QWK")
    plt.axvline(sel, color="gray", linestyle="--")
    plt.xlabel("Epochs")
    plt.ylabel("Kappa")
    plt.title("Val quadratic weighted kappa (groups)")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"training_curves_ft_{RUN_TAG}.png"), dpi=120)
    plt.show()


def main():
    global SEED, OUT_DIR, CKPT_PATH
    if SEED is None:
        SEED = random.randrange(100000)
    print(f"Seed: {SEED}")
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = USE_AMP and device == "cuda"
    print(f"Fine-tuning {ARCH} on {device} (pretrained={PRETRAINED}, mixed precision={use_amp})")
    print(f"Training on: {TRAIN_CLASSES} ({NUM_CLASSES} output classes); evaluating on groups {' | '.join(GROUP_NAMES)}")

    mean, std, resize_hw = load_stats()
    print(f"Normalization: mean={mean:.4f}, std={std:.4f}, resize (H, W)={resize_hw}")

    model = build_model(pretrained=PRETRAINED).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    (train_loader, val_loader, test_loader), train_counts, split_info = get_loaders(mean, std, resize_hw)

    # From here on, everything this run saves goes into its own folder
    OUT_DIR = make_run_dir(SEED)
    CKPT_PATH = os.path.join(OUT_DIR, os.path.basename(CKPT_PATH))
    print(f"Saving this run's files to: {OUT_DIR}")

    if AUGMENT and SAVE_AUG_EXAMPLES:
        save_augmentation_examples(train_loader.dataset, mean, std, resize_hw)

    weight = None
    w = None
    if USE_CLASS_WEIGHTS:
        w = (train_counts.sum() / (NUM_CLASSES * np.maximum(train_counts, 1))) ** CLASS_WEIGHT_POWER
        weight = torch.tensor(w, dtype=torch.float32, device=device)
        print(f"Class weights (power {CLASS_WEIGHT_POWER}):", [round(float(x), 2) for x in w])
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=LABEL_SMOOTHING)

    group_mat = torch.tensor(GROUP_MATRIX, dtype=torch.float32, device=device)
    class_to_group = torch.tensor(CLASS_TO_GROUP, dtype=torch.long, device=device)

    if USE_COST_LOSS:
        cost = torch.tensor(COST_MATRIX, dtype=torch.float32, device=device)
        criterion = CostSensitiveLoss(criterion, group_mat, class_to_group, cost, COST_LAMBDA)
        print(f"Cost-sensitive loss ON (lambda {COST_LAMBDA}), cost matrix (rows = true, columns = predicted): {COST_MATRIX}")

    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("fc.")]
    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": LR_BACKBONE},
        {"params": head_params, "lr": LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    freeze = PRETRAINED and FREEZE_EPOCHS > 0
    if freeze:
        set_backbone_trainable(model, False)

    history = []
    best_score, best_idx, epochs_without_improvement = -float("inf"), 0, 0

    for epoch in range(NUM_EPOCHS):
        if freeze and epoch == FREEZE_EPOCHS:
            set_backbone_trainable(model, True)
            freeze = False
            print("Backbone unfrozen.")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler,
                                                device, use_amp, epoch, NUM_EPOCHS, freeze,
                                                group_mat, class_to_group)
        val_loss, probs, labels = evaluate(model, val_loader, criterion, device, use_amp, "[val] ")
        gpred, glab, gp = group_view(probs, labels)
        val_acc, val_mae, val_qwk = summarize(gpred, glab)
        val_bal_recall = balanced_recall(gpred, glab)
        scheduler.step()

        history.append(dict(epoch=epoch + 1, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_group_nll=group_nll(gp, glab),
                            val_acc=val_acc, val_mae=val_mae, val_qwk=val_qwk,
                            val_bal_recall=val_bal_recall))

        score = selection_score(history)
        if score > best_score:
            best_score, best_idx = score, len(history) - 1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), CKPT_PATH)
            marker = "  <- selected"
        else:
            epochs_without_improvement += 1
            marker = ""

        nll_avg = trailing_mean([h["val_group_nll"] for h in history])[-1]
        nll_avg_txt = "-" if nll_avg is None else f"{nll_avg:.4f}"
        print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Group NLL: {history[-1]['val_group_nll']:.4f} "
              f"(avg{SMOOTH_WINDOW}: {nll_avg_txt}) | "
              f"Val Acc: {val_acc:.2f}% | Val Bal.Recall: {val_bal_recall:.1f}% | "
              f"Val MAE: {val_mae:.3f} | Val QWK: {val_qwk:.3f}{marker}")

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping: no improvement of the selection score ({CHECKPOINT_METRIC}) for {PATIENCE} epochs.")
            break

    selected = history[best_idx]
    print(f"\nSelected checkpoint: epoch {selected['epoch']} "
          f"(val balanced recall {selected['val_bal_recall']:.1f}%, val QWK {selected['val_qwk']:.3f}, "
          f"val group NLL {selected['val_group_nll']:.4f})")

    # Final, one-time evaluation on the test set with the selected checkpoint
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    test_loss, probs, labels = evaluate(model, test_loader, criterion, device, use_amp, "[test]")
    print(f"\nTEST results (selected checkpoint), test loss {test_loss:.4f}")
    print_test_report(probs, labels)

    # Save the printed results as images (before plotting, so a plotting problem can't cost you these)
    save_test_report(probs, labels, test_loss, selected, split_info, w,
                     os.path.join(OUT_DIR, f"test_report_ft_{RUN_TAG}.png"))
    save_epoch_log(history, best_idx, os.path.join(OUT_DIR, f"epoch_log_ft_{RUN_TAG}.png"))

    # Plot last, so a plotting problem can never cost you the results above
    plot_history(history, best_idx)


if __name__ == "__main__":
    main()