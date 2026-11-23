"""
Find out why some images cannot be read.

For every image under DIR it tries OpenCV and PIL, and for failures prints the
file size, the first bytes of the file, and the error message.

Requires: pip install opencv-python numpy pillow
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ----------------------------- Config -----------------------------
DIR = "dataset/train"
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# -------------------------------------------------------------------

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def try_cv2(p):
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED) is not None


def try_imdecode(p):
    try:
        data = np.fromfile(str(p), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_UNCHANGED) is not None
    except Exception:
        return False


def try_pil(p):
    try:
        with Image.open(p) as im:
            im.load()
            return True, f"mode={im.mode}, size={im.size}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main():
    paths = sorted(p for p in Path(DIR).rglob("*") if p.suffix.lower() in EXTENSIONS)
    print(f"Checking {len(paths)} images in '{DIR}'...\n")

    failures = []
    for p in paths:
        ok_cv = try_cv2(p)
        if ok_cv:
            continue
        ok_dec = try_imdecode(p)
        ok_pil, pil_msg = try_pil(p)
        size = p.stat().st_size
        with open(p, "rb") as f:
            head = f.read(8)
        failures.append(p)
        print(p.name)
        print(f"  size on disk : {size:,} bytes{'   <-- EMPTY FILE' if size == 0 else ''}")
        print(f"  first bytes  : {head!r}  (valid PNG header: {head == PNG_SIGNATURE})")
        print(f"  cv2.imread   : fail | cv2.imdecode: {'ok' if ok_dec else 'fail'} | PIL: {'ok' if ok_pil else 'fail'}")
        print(f"  PIL says     : {pil_msg}\n")

    print(f"Summary: {len(failures)} of {len(paths)} images unreadable by cv2.imread")
    if failures:
        bv = sum("_BV" in p.name for p in failures)
        print(f"  of which names contain '_BV': {bv}")


if __name__ == "__main__":
    main()