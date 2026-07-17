"""
evaluate.py
===========
Reproduces the exact evaluation your paper describes in Section V:
  - Confusion matrix (Equations 1-3: TP, FP, TN per class)
  - Accuracy, Precision, Recall, F1-score (Equations 5-8)
  - AUC-ROC per class
  - A per-class breakdown table matching your paper's Table.2

Run after training:
    python evaluate.py
"""

import torch
import numpy as np
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                              roc_auc_score, accuracy_score)

import config
from dataset import get_dataloaders
from model import VGG19CapsNet
from capsule_layers import capsule_lengths


@torch.no_grad()
def get_predictions(model, loader, use_tta: bool = False):
    """
    Runs inference over the whole loader. If use_tta=True, averages each
    image's prediction with its horizontally-flipped version -- chest X-rays
    are roughly left-right symmetric anatomically, so this gives the model
    two "looks" at the same underlying anatomy and averages out some noise,
    at the cost of ~2x inference compute. No retraining required.
    """
    model.eval()
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(config.DEVICE)
        _, probs, _ = model(images)

        if use_tta:
            flipped = torch.flip(images, dims=[-1])  # horizontal flip
            _, probs_flipped, _ = model(flipped)
            probs = (probs + probs_flipped) / 2.0

        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def evaluate():
    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE)
    class_names = checkpoint["class_names"]

    model = VGG19CapsNet(
        num_classes=len(class_names),
        primary_num_caps=config.PRIMARY_NUM_CAPS,
        primary_caps_dim=config.PRIMARY_CAPS_DIM,
        digit_caps_dim=config.DIGIT_CAPS_DIM,
        num_routing=config.NUM_ROUTING_ITERS,
        use_reconstruction=config.USE_RECONSTRUCTION,
        freeze_until_layer=config.FREEZE_UNTIL_LAYER,
        pretrained=False,  # weights come from checkpoint, no need to re-download ImageNet weights
    ).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])

    _, _, test_loader, _ = get_dataloaders()
    if config.USE_TTA:
        print("(Using test-time augmentation: averaging original + horizontal-flip predictions)\n")
    probs, labels = get_predictions(model, test_loader, use_tta=config.USE_TTA)
    preds = probs.argmax(axis=1)

    # ----- Confusion matrix: exactly Equations 1-3 in your paper -----
    # M[a, b] = number of samples with TRUE label a predicted as label b.
    # TP_j = M[j, j]           (diagonal)
    # FP_j = sum_{a != j} M[a, j]   (column sum excluding diagonal)
    # TN_j = everything else
    cm = confusion_matrix(labels, preds)
    print("Confusion Matrix (rows=true, cols=predicted):")
    header = "        " + " ".join(f"{c[:6]:>8}" for c in class_names)
    print(header)
    for i, row in enumerate(cm):
        print(f"{class_names[i][:6]:>8} " + " ".join(f"{v:>8}" for v in row))

    # ----- Per-class precision/recall/F1 (Equations 6, 7, 8) -----
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=range(len(class_names)), zero_division=0
    )

    # ----- Per-class AUC-ROC (one-vs-rest) -----
    try:
        auc_per_class = roc_auc_score(
            np.eye(len(class_names))[labels], probs, average=None, multi_class="ovr"
        )
    except ValueError:
        auc_per_class = [float("nan")] * len(class_names)

    overall_acc = accuracy_score(labels, preds)

    print("\nPer-Class Performance (matches paper Table.2 format):")
    print(f"{'Class':<15}{'Accuracy':>10}{'Precision':>12}{'Recall':>10}{'F1-Score':>12}{'AUC':>8}")
    for i, name in enumerate(class_names):
        class_acc = (cm[i, i] + (cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i])) / cm.sum()
        print(f"{name:<15}{class_acc*100:>9.1f}%{precision[i]*100:>11.1f}%"
              f"{recall[i]*100:>9.1f}%{f1[i]*100:>11.1f}%{auc_per_class[i]*100:>7.1f}")

    print(f"\nOverall Accuracy: {overall_acc*100:.2f}%")
    print(f"Macro F1-Score:   {f1.mean()*100:.2f}%")


if __name__ == "__main__":
    evaluate()
