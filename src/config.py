"""
config.py
=========
All the "knobs" of the project live in one place so you never have to hunt
through multiple files to change a hyperparameter. This is good practice in
any real project.
"""

import os
import torch

# ----- Paths -----
# Expected folder layout (standard "ImageFolder" format used by most Kaggle
# chest X-ray datasets):
#
#   data/
#     train/
#       Normal/       *.png / *.jpg
#       Pneumonia/
#       Tuberculosis/
#       COVID19/
#       LungCancer/    (optional -- works with however many class folders you have)
#     val/
#       Normal/ ...
#     test/
#       Normal/ ...
#
# If your download only gives you train/test (no val), the training script
# will automatically carve out a validation split from train/.
# PROJECT_ROOT is computed from this file's own location (src/config.py -> project root
# is one level up), NOT from the current working directory. This means training works
# correctly whether you run `python train.py` from inside src/, or `python src/train.py`
# from the project root -- the data folder is always found correctly either way.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("LUNG_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")

CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")

# ----- Image / preprocessing (matches Fig.4 of your paper) -----
IMAGE_SIZE = 224           # required input size for VGG19
ROTATION_DEGREES = 15      # ± random rotation, as in the paper
ZOOM_RANGE = 0.1           # random zoom/scale jitter
NORMALIZE_MEAN = [0.485, 0.456, 0.406]   # ImageNet stats (VGG19 expects these)
NORMALIZE_STD = [0.229, 0.224, 0.225]

# ----- Model -----
PRIMARY_NUM_CAPS = 32
PRIMARY_CAPS_DIM = 8
DIGIT_CAPS_DIM = 16
NUM_ROUTING_ITERS = 3
USE_RECONSTRUCTION = True   # advanced regularizer, see model.py
FREEZE_UNTIL_LAYER = 19     # freeze first ~3 VGG19 conv blocks, fine-tune the rest

# ----- Training -----
BATCH_SIZE = 16             # capsule routing is memory-hungry; keep this modest
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
RECON_LOSS_WEIGHT = 0.0005  # keep small so reconstruction doesn't dominate margin loss
EARLY_STOP_PATIENCE = 7
USE_CLASS_WEIGHTS = True    # counteracts class imbalance (paper Section II mentions this issue)
USE_MIXED_PRECISION = True  # faster training on GPU, negligible accuracy cost
GRAD_CLIP_NORM = 4.0

# ----- Progressive fine-tuning (Phase 2) -----
# After Phase 1 finishes (using FREEZE_UNTIL_LAYER above), we reload the best
# checkpoint and unfreeze MORE of VGG19 for a second, gentler fine-tuning
# pass at a lower learning rate. This lets the network adapt more of its
# features to chest X-rays specifically, without the instability of
# unfreezing everything from the very first epoch on a small dataset.
USE_PROGRESSIVE_FINETUNING = True
FINE_TUNE_UNFREEZE_LAYER = 10   # unfreeze from this layer onward (lower = more layers trainable)
FINE_TUNE_LR = 2e-5             # smaller LR than phase 1 -- we're making careful adjustments, not big ones
FINE_TUNE_EPOCHS = 10
FINE_TUNE_EARLY_STOP_PATIENCE = 5

# ----- Test-time augmentation (used in evaluate.py / predict.py) -----
# Instead of one prediction per image, average predictions over the image
# plus a few augmented versions (e.g. horizontal flip). This trades a bit of
# extra compute at inference time for a small, close-to-free accuracy/
# robustness boost -- no retraining needed.
USE_TTA = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 4
SEED = 42
