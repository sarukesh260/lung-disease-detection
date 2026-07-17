"""
check_artifacts.py
===================
DIAGNOSTIC SCRIPT -- not part of the training pipeline, run this manually to
investigate a suspected "shortcut learning" problem: is the model reading
image borders/padding instead of actual lung tissue?

WHY THIS MATTERS: Grad-CAM showed misclassified Normal images getting
attention at the edges/corners instead of the lungs. That's a red flag that
the model may have latched onto irrelevant visual artifacts that happen to
correlate with class labels -- e.g. if all your "Normal" images came from one
hospital/source with slightly different image padding than "Pneumonia"
images from another source, a model can hit high training accuracy by
reading the padding, not the pathology. This is a well-documented failure
mode in medical imaging AI (sometimes called "shortcut learning" or
"dataset bias").

This script measures average brightness in the CORNER regions of images,
grouped by class, to check for a systematic difference.

Usage:
    python check_artifacts.py
"""

import os
import numpy as np
from PIL import Image

import config
from dataset import AutoCropBorders, NormalizeIntensity, FixedMarginCrop

CORNER_SIZE = 20  # pixels; size of the corner patches we sample
_autocrop = AutoCropBorders()
_normalize = NormalizeIntensity()
_fixed_crop = FixedMarginCrop()


def corner_brightness(image_path: str, apply_crop: bool = False, apply_fixed_crop: bool = False) -> float:
    """Average brightness across all 4 corners of the image (0=black, 255=white)."""
    img = Image.open(image_path).convert("L")
    if apply_crop:
        img = _autocrop(img.convert("RGB")).convert("L")
    if apply_fixed_crop:
        img = _fixed_crop(img.convert("RGB")).convert("L")
    arr = np.array(img)
    h, w = arr.shape
    c = CORNER_SIZE
    corners = [
        arr[:c, :c], arr[:c, w - c:], arr[h - c:, :c], arr[h - c:, w - c:]
    ]
    return float(np.mean([corner.mean() for corner in corners]))


def analyze_split(split_dir: str, split_name: str, apply_crop: bool = False, apply_fixed_crop: bool = False):
    if apply_fixed_crop:
        label = f"{split_name} (after FixedMarginCrop)"
    elif apply_crop:
        label = f"{split_name} (after AutoCropBorders)"
    else:
        label = split_name
    print(f"\n=== {label} ===")
    if not os.path.isdir(split_dir):
        print(f"  (folder not found: {split_dir})")
        return

    results = {}
    for class_name in sorted(os.listdir(split_dir)):
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        files = [f for f in os.listdir(class_dir) if not f.startswith(".")]
        # Sample up to 150 images per class for speed
        sample = files[:150]
        brightness_values = []
        for fname in sample:
            try:
                brightness_values.append(
                    corner_brightness(os.path.join(class_dir, fname), apply_crop, apply_fixed_crop)
                )
            except Exception:
                continue
        if brightness_values:
            results[class_name] = brightness_values
            print(f"  {class_name:<15} n={len(brightness_values):<4} "
                  f"mean_corner_brightness={np.mean(brightness_values):6.1f}  "
                  f"std={np.std(brightness_values):5.1f}")

    if len(results) >= 2:
        means = {k: np.mean(v) for k, v in results.items()}
        spread = max(means.values()) - min(means.values())
        print(f"\n  Spread between classes: {spread:.1f} (out of 0-255 scale)")
        if spread > 15:
            print("  ^ LARGE gap -- classes have systematically different corner brightness.")
            print("    This is consistent with the model 'cheating' using borders instead of lung content.")
        else:
            print("  ^ Small gap -- corner brightness alone probably isn't the main issue.")


def whole_image_brightness(image_path: str, apply_normalize: bool = False) -> float:
    """Average brightness across the ENTIRE image, not just corners -- checks
    whether the class difference is a global exposure/contrast issue rather
    than a border-specific padding issue."""
    img = Image.open(image_path).convert("L")
    if apply_normalize:
        img = _normalize(img.convert("RGB")).convert("L")
    return float(np.array(img).mean())


def analyze_whole_image(split_dir: str, split_name: str, apply_normalize: bool = False):
    label = f"{split_name} (after CLAHE NormalizeIntensity)" if apply_normalize else split_name
    print(f"\n=== {label}: WHOLE-IMAGE brightness (checks for global exposure bias) ===")
    if not os.path.isdir(split_dir):
        print(f"  (folder not found: {split_dir})")
        return
    results = {}
    for class_name in sorted(os.listdir(split_dir)):
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        files = [f for f in os.listdir(class_dir) if not f.startswith(".")][:150]
        values = []
        for fname in files:
            try:
                values.append(whole_image_brightness(os.path.join(class_dir, fname), apply_normalize))
            except Exception:
                continue
        if values:
            results[class_name] = values
            print(f"  {class_name:<15} n={len(values):<4} mean_brightness={np.mean(values):6.1f}  std={np.std(values):5.1f}")
    if len(results) >= 2:
        means = {k: np.mean(v) for k, v in results.items()}
        spread = max(means.values()) - min(means.values())
        print(f"\n  Spread between classes: {spread:.1f} (out of 0-255 scale)")


if __name__ == "__main__":
    analyze_split(config.TRAIN_DIR, "TRAIN", apply_crop=False)
    analyze_split(config.TRAIN_DIR, "TRAIN", apply_fixed_crop=True)
    analyze_whole_image(config.TRAIN_DIR, "TRAIN", apply_normalize=False)
    analyze_whole_image(config.TRAIN_DIR, "TRAIN", apply_normalize=True)
