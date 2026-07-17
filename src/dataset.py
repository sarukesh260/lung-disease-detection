"""
dataset.py
==========
Loads chest X-ray images from disk and applies the preprocessing pipeline
described in your paper's Fig.4:  Resize -> Normalize -> Rotate -> Zoom -> Flip

We use torchvision's `ImageFolder`, which automatically:
  - treats each sub-folder name as a class label (e.g. "Normal", "Pneumonia")
  - assigns integer indices to classes alphabetically
  - lazily loads images from disk (memory-efficient for large datasets)

This means you don't write any manual label-parsing code -- just point it at
a folder structured as described in config.py.
"""

import os
import numpy as np
import cv2
import torch
from PIL import Image
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import config


class NormalizeIntensity:
    """
    CUSTOM TRANSFORM: applies CLAHE (Contrast Limited Adaptive Histogram
    Equalization) to normalize brightness/contrast, regardless of which
    source hospital/machine the image came from.

    WHY THIS EXISTS: our diagnostic (check_artifacts.py) found that
    different disease classes in this merged dataset have systematically
    different WHOLE-IMAGE brightness -- almost certainly because each class
    was sourced from a different hospital/scanner with different exposure
    settings, not because of the disease itself. A model can "cheat" by
    learning to read overall image brightness as a proxy for class, instead
    of actual lung pathology.

    CLAHE re-maps each image's intensity histogram to a standardized,
    locally-adaptive contrast range. This doesn't erase real anatomical
    detail (it's used clinically to make X-rays *easier* to read), but it
    does remove the "free" brightness/exposure shortcut a model could
    otherwise exploit. This is a much more targeted fix than cropping
    borders, since our diagnostic showed the bias is global, not
    edge-specific.
    """

    def __init__(self, clip_limit: float = 2.0, tile_grid_size: int = 8):
        # Store only plain numbers here, NOT the cv2.CLAHE object itself.
        # DataLoader worker processes (num_workers > 0) must be able to
        # pickle this transform to hand it to each worker -- cv2.CLAHE is a
        # C++ object under the hood and cannot be pickled. Creating it fresh
        # inside __call__ (below) avoids ever needing to pickle it.
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img: Image.Image) -> Image.Image:
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit,
                                 tileGridSize=(self.tile_grid_size, self.tile_grid_size))
        gray = np.array(img.convert("L"))
        equalized = clahe.apply(gray)
        # Convert back to 3-channel RGB (VGG19 expects 3 input channels,
        # even though X-rays are inherently grayscale).
        rgb = cv2.cvtColor(equalized, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(rgb)


class AutoCropBorders:
    """
    CUSTOM TRANSFORM: detects and removes black (or near-black) borders/
    padding around an X-ray before anything else happens to it.

    WHY THIS EXISTS: chest X-rays pulled from different hospital sources are
    often padded to different aspect ratios with black bars. If one disease
    class happens to come from a source with different padding than another
    class, a model can learn to recognize the PADDING pattern instead of the
    actual lung tissue -- a real, documented failure mode in medical imaging
    AI ("shortcut learning"). This transform finds the bounding box of
    actual (non-black) image content and crops to it, so padding differences
    between classes can no longer leak into the model's decision.
    """

    def __init__(self, threshold: int = 15):
        self.threshold = threshold  # pixel values below this count as "black border"

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = np.array(img.convert("L"))
        mask = gray > self.threshold
        if not mask.any():
            return img  # entirely black image (shouldn't happen) -- don't crop

        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        top, bottom = np.where(rows)[0][[0, -1]]
        left, right = np.where(cols)[0][[0, -1]]

        # Guard against over-aggressive cropping on already-clean images
        # (only crop if there's a meaningful border to remove).
        h, w = gray.shape
        if (bottom - top) < 0.5 * h or (right - left) < 0.5 * w:
            return img

        return img.crop((left, top, right + 1, bottom + 1))


class FixedMarginCrop:
    """
    CUSTOM TRANSFORM: unconditionally discards a fixed percentage margin
    from every side of the image, regardless of its brightness.

    WHY THIS EXISTS (and why AutoCropBorders + NormalizeIntensity weren't
    enough on their own): check_artifacts.py revealed something specific --
    CORNER brightness differs hugely between classes (~61-68 out of 255),
    while WHOLE-IMAGE brightness differs only mildly (~17-19), and CLAHE
    contrast normalization barely changed that gap. That pattern rules out
    both "black padding" (corners aren't actually near-black, avg 26-96) and
    "global exposure differences" (whole image is fairly consistent). What's
    left: an artifact specifically LOCALIZED to the corners/edges -- almost
    certainly each source hospital's X-ray machine has a different
    collimation/vignette pattern near the image edges, a physical scanner
    signature having nothing to do with the patient's lungs.

    Since this artifact isn't reliably identifiable by a brightness
    threshold (unlike literal black bars), the more robust fix is to just
    always throw away a fixed border margin, guaranteeing the model never
    sees that region at all.
    """

    def __init__(self, crop_fraction: float = 0.12):
        self.crop_fraction = crop_fraction

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        left = int(w * self.crop_fraction)
        top = int(h * self.crop_fraction)
        right = int(w * (1 - self.crop_fraction))
        bottom = int(h * (1 - self.crop_fraction))
        return img.crop((left, top, right, bottom))


def build_transforms(train: bool) -> transforms.Compose:
    """
    Build the image preprocessing/augmentation pipeline.

    TRAIN pipeline includes random augmentations (rotation, zoom, flips) so
    the model sees a different slightly-altered version of each image every
    epoch -- this is what your paper's Fig.4 describes, and it fights
    overfitting on a limited medical imaging dataset.

    VAL/TEST pipeline is deterministic (no randomness) -- we want to always
    evaluate on the *same* version of each image for a fair, repeatable score.
    """
    if train:
        return transforms.Compose([
            FixedMarginCrop(),
            NormalizeIntensity(),
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.RandomRotation(config.ROTATION_DEGREES),
            transforms.RandomAffine(degrees=0, scale=(1 - config.ZOOM_RANGE, 1 + config.ZOOM_RANGE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),  # paper mentions up/down flips too
            transforms.ToTensor(),                  # scales pixels to [0, 1]
            transforms.Normalize(config.NORMALIZE_MEAN, config.NORMALIZE_STD),
        ])
    else:
        return transforms.Compose([
            FixedMarginCrop(),
            NormalizeIntensity(),
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(config.NORMALIZE_MEAN, config.NORMALIZE_STD),
        ])


def get_dataloaders():
    """
    Returns (train_loader, val_loader, test_loader, class_names).

    Handles two common folder layouts automatically:
      1. data/train, data/val, data/test  all present -> use as-is
      2. data/train, data/test only (no val)           -> split 85/15 from train
    """
    train_tf = build_transforms(train=True)
    eval_tf = build_transforms(train=False)

    train_dataset = datasets.ImageFolder(config.TRAIN_DIR, transform=train_tf)
    class_names = train_dataset.classes  # e.g. ['COVID19','LungCancer','Normal','Pneumonia','Tuberculosis']

    if os.path.isdir(config.VAL_DIR):
        val_dataset = datasets.ImageFolder(config.VAL_DIR, transform=eval_tf)
    else:
        # Carve a validation split out of the training set.
        n_val = int(0.15 * len(train_dataset))
        n_train = len(train_dataset) - n_val
        generator = torch.Generator().manual_seed(config.SEED)
        train_dataset, val_subset = random_split(train_dataset, [n_train, n_val], generator=generator)
        # The random_split subset still uses train_tf (with augmentation) --
        # swap it for a clean copy with eval_tf so validation isn't randomly
        # augmented (which would make val accuracy noisy/misleading).
        val_dataset_clean = datasets.ImageFolder(config.TRAIN_DIR, transform=eval_tf)
        val_dataset = torch.utils.data.Subset(val_dataset_clean, val_subset.indices)

    test_dataset = datasets.ImageFolder(config.TEST_DIR, transform=eval_tf) \
        if os.path.isdir(config.TEST_DIR) else val_dataset

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True,
                               num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                             num_workers=config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                              num_workers=config.NUM_WORKERS, pin_memory=True)

    return train_loader, val_loader, test_loader, class_names


def compute_class_weights(class_names, train_dir=None):
    """
    Counts images per class and returns INVERSE-FREQUENCY weights.

    WHY: your paper (Section II) flags class imbalance as a known weakness of
    plain CNNs -- e.g. if you have 4000 Pneumonia images but only 500 TB
    images, a model can get 80% accuracy by mostly ignoring TB. Weighting the
    loss function so rare classes count for more forces the model to pay
    attention to them.
    """
    train_dir = train_dir or config.TRAIN_DIR
    counts = []
    for cls in class_names:
        cls_dir = os.path.join(train_dir, cls)
        n = len([f for f in os.listdir(cls_dir) if not f.startswith(".")])
        counts.append(max(n, 1))
    counts = torch.tensor(counts, dtype=torch.float)
    weights = counts.sum() / (len(counts) * counts)  # inverse frequency, normalized
    return weights
