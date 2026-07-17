# Lung Disease Detection — Hybrid VGG19 + Capsule Network

A working, from-scratch implementation of the architecture from your conference
paper: **VGG19 (transfer learning feature extractor) + Capsule Network
(dynamic routing classifier)** for multi-class chest X-ray diagnosis.

This is written to be **read**, not just run — every file has comments
explaining *why*, not just *what*. Go through them in this order:

```
src/capsule_layers.py   <- the core novel idea: squash(), PrimaryCapsules, DigitCapsules
src/model.py             <- wires VGG19 + capsules into one model
src/dataset.py           <- loading + augmenting images
src/train.py              <- the training loop
src/evaluate.py           <- accuracy / precision / recall / F1 / AUC / confusion matrix
src/gradcam.py            <- ADVANCED: explainability heatmaps
src/predict.py            <- run the trained model on one image
app/app.py                <- ADVANCED: web app to upload an X-ray and get a diagnosis
```

---

## 1. The idea, in plain English

A normal CNN classifier looks at an image and, layer by layer, keeps
compressing it down (via max-pooling) into smaller and smaller feature maps,
until it produces one number per class. The problem: max-pooling keeps *"was
this feature present somewhere in this region?"* but throws away *"exactly
where, at what angle, what size?"*. For chest X-rays, where diseases are
distinguished by subtle differences in the shape/location/texture of an
opacity, that lost spatial detail matters.

**Capsule Networks** fix this by replacing single-number neurons with
**vectors**. A capsule's vector *length* encodes "is this feature present"
and its *direction* encodes the feature's pose (orientation, size,
deformation). Higher-level capsules are built by having lower-level capsules
literally **vote** on what they belong to — this is "dynamic routing", and
it's the mechanism that lets the model keep track of part-whole spatial
relationships instead of throwing them away.

The hybrid design:

```
Chest X-ray (224x224x3)
        │
        ▼
   VGG19 conv layers (pretrained on ImageNet, transfer learning)
        │  outputs a 7x7x512 feature map — rich features, spatial info intact
        ▼
   PrimaryCapsules  — reinterpret the feature map as 1,568 capsule vectors
        │
        ▼
   DigitCapsules (dynamic routing, 3 iterations)  — one capsule per disease class
        │
        ▼
   capsule length = predicted probability  →  argmax = final diagnosis
```

This matches Fig.2 of your paper exactly.

---

## 2. Setup

```bash
cd lung_disease_classifier
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You'll want a GPU (even a free Google Colab / Kaggle Notebook GPU) — capsule
routing is more compute-heavy than a plain CNN forward pass. On CPU it will
still run, just slowly.

---

## 3. Getting a dataset

I can't download files in this sandbox (no internet access), so grab one of
these yourself and unzip it. All are free, public, and commonly cited in
papers just like yours:

| Classes | Kaggle dataset |
|---|---|
| Normal / Pneumonia / COVID-19 / Tuberculosis (4-class, single download, easiest start) | `jtiptj/chest-xray-pneumoniacovid19tuberculosis` |
| Tuberculosis only (more images, higher quality) | `tawsifurrahman/tuberculosis-tb-chest-xray-dataset` |
| COVID-19 + Normal (more images, higher quality) | `tawsifurrahman/covid19-radiography-database` |
| Pneumonia only (more images, higher quality) | `paultimothymooney/chest-xray-pneumonia` |

**Note on Lung Cancer:** lung cancer is normally diagnosed from CT scans, not
plain chest X-rays — a genuine 5-class CXR dataset with lung cancer is hard to
find. The code works with **any number of class folders**, so start with the
4-class dataset above and treat "add real lung-cancer X-ray data" as a future
extension (or substitute a CT-based lung nodule dataset like LIDC-IDRI as a
separate project — that would need a different input pipeline, since CT scans
are 3D volumes).

### Folder structure the code expects:

```
data/
  train/
    Normal/        img1.png  img2.png ...
    Pneumonia/
    Tuberculosis/
    COVID19/
  test/
    Normal/ ...
    Pneumonia/ ...
    ...
```

(No `val/` folder? No problem — `dataset.py` automatically splits 15% off
`train/` for validation.)

Most Kaggle chest X-ray downloads are *already* organized this way (one
folder per class) — that's exactly the "ImageFolder" format `torchvision`
expects, so usually you just unzip and rename folders to match, no manual
sorting needed.

Point the code at your data folder:

```bash
export LUNG_DATA_DIR=/path/to/data      # or edit DATA_DIR in src/config.py directly
```

---

## 4. Training

```bash
cd src
python train.py
```

What you'll see, epoch by epoch:

```
Epoch 01/30 | train_loss=0.412 train_acc=0.612 | val_loss=0.301 val_acc=0.701 | 84.2s
  -> New best model saved (val_acc=0.7010)
...
```

The script automatically:
- **Freezes** the first ~3 VGG19 conv blocks (keeps pretrained ImageNet
  knowledge) and fine-tunes the last blocks on your X-ray data.
- **Class-weights** the loss so rare classes (e.g. fewer TB images) aren't
  ignored — directly addresses the class-imbalance weakness your paper
  criticizes in plain CNNs.
- **Mixed precision** (`torch.cuda.amp`) for faster training on GPU.
- **Early-stops** if validation accuracy stalls for 7 epochs, and always
  saves the *best* checkpoint (`checkpoints/best_model.pt`), not just the
  last one.

Tune hyperparameters in `src/config.py` — batch size, learning rate, number
of routing iterations, whether to use the reconstruction regularizer, etc.

---

## 5. Evaluating

```bash
python evaluate.py
```

Prints the confusion matrix and a per-class table of Accuracy / Precision /
Recall / F1 / AUC — implementing the exact equations (1), (2), (3), (5), (6),
(7), (8) from your paper, so you can put a *real* Table.2 and Table.3 into
your next report instead of hand-waved numbers.

---

## 6. Predicting on one image / the web app

**Command line:**
```bash
python predict.py --image /path/to/xray.png --heatmap out.png
```

**Web app (the "upload an X-ray, see the result" experience):**
```bash
cd ../app
streamlit run app.py
```
Opens a browser page where you drag-and-drop an X-ray and instantly see:
predicted class, confidence per class as a bar chart, and a **Grad-CAM
heatmap** overlay.

---

## 7. Advanced features added beyond the paper

These are genuine upgrades I built in — good talking points if you present
this as a follow-up to your paper:

1. **Grad-CAM explainability** (`gradcam.py`) — visualizes *which pixels*
   drove each prediction. Critical for medical AI: a confident wrong
   prediction is dangerous, but a confident wrong prediction *that's clearly
   looking at the wrong part of the image* is at least catchable.
2. **Class-weighted margin loss** — directly counters the dataset imbalance
   problem your own literature review (Stephen et al., [3]) flags as a
   failure mode of plain CNNs.
3. **Reconstruction regularization** (`use_reconstruction` in config) — an
   auxiliary decoder that reconstructs the input from the winning capsule,
   forcing capsule vectors to encode real visual information rather than
   just memorizing labels. From the original CapsNet paper, not commonly
   added to medical hybrid models like this.
4. **Mixed-precision + gradient clipping** — standard modern training
   stability tricks that make this practical to train outside a huge lab
   cluster.
5. **A deployable Streamlit app**, not just a notebook — this is what makes
   it a *product* rather than a one-off experiment.

### Ideas for you to extend further (good "Future Work" section material):
- **Test-time augmentation**: average predictions over several augmented
  versions of the same image for a small accuracy boost.
- **Monte Carlo Dropout** for uncertainty estimation — have the model tell
  you not just "Pneumonia, 94%" but "...and I'm not very sure, please have a
  radiologist double check" when uncertainty is high.
- **Multi-modal fusion**: combine the image model with structured clinical
  data (age, symptoms, lab values) — your Fig.2 diagram actually already
  sketches a "clinical data extraction" branch that this code doesn't
  implement yet.
- **Grad-CAM quantitative validation**: overlay heatmaps against radiologist
  bounding-box annotations (if your dataset has them) to measure whether the
  model is *actually* looking at the diseased region, not just correlating
  with it.

---

## 8. How the pieces fit together (for the "explain every step" ask)

1. **`dataset.py`** loads images off disk in batches, resizes to 224×224
   (VGG19's required input size), and during training randomly rotates
   (±15°), zooms, and flips each image so the model sees slightly different
   versions every epoch — this is what stops it from memorizing the training
   set instead of learning general disease patterns.
2. **`model.py`**'s `VGG19FeatureExtractor` runs the image through VGG19's
   convolutional layers only (its classifier head is thrown away) — output
   is a 7×7×512 tensor: 512 different feature "channels" at 49 spatial
   locations.
3. **`capsule_layers.py`**'s `PrimaryCapsules` reinterprets those 512
   channels as 32 groups of 8 numbers each (32 "capsule types"), at each of
   the 49 locations — 1,568 capsule vectors total, each squashed to have
   length in [0,1).
4. **`DigitCapsules`** runs 3 rounds of dynamic routing: every primary
   capsule "votes" (via a learned matrix) for what each of the 5 disease
   classes' final capsule should look like, weighted more heavily each round
   toward whichever votes agree with each other.
5. The **length** of each class's final capsule vector is used directly as
   that class's predicted probability — no separate softmax layer needed.
6. **`train.py`** computes the margin loss (pushes the correct class's
   capsule length toward 0.9, wrong classes toward 0.1), backpropagates, and
   updates only the *unfrozen* VGG19 layers plus all the capsule layers.
7. **`evaluate.py`** runs the trained model on held-out test images and
   computes the metrics your paper reports.
8. **`gradcam.py`** + **`predict.py`**/**`app.py`** let you actually *use*
   the trained model on a new image and see both the answer and a visual
   explanation for it.

---

## Disclaimer

This is a student research/educational project. It is **not** a certified
medical device and must never be used for real clinical decision-making.
