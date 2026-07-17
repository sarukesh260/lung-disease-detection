"""
error_analysis.py
==================
ADVANCED FEATURE: instead of just knowing your accuracy number, this script
shows you EXACTLY which test images the model got wrong, sorted by class
confusion, with a Grad-CAM heatmap saved for each one.

This is how you actually debug a model rather than just re-running training
and hoping it improves: look at the mistakes themselves.

Usage:
    python error_analysis.py

Output:
    outputs/misclassified/<true_class>_predicted_as_<predicted_class>/
        0001_conf0.87.png   (original image | Grad-CAM heatmap, side by side)
        ...
    outputs/misclassified_summary.csv   (a spreadsheet of every mistake)
"""

import os
import csv

import numpy as np
import torch
from PIL import Image

import config
from model import VGG19CapsNet
from dataset import get_dataloaders
from gradcam import GradCAM, overlay_heatmap

OUTPUT_DIR = os.path.join(config.PROJECT_ROOT, "outputs", "misclassified")
SUMMARY_CSV = os.path.join(config.PROJECT_ROOT, "outputs", "misclassified_summary.csv")


def denormalize(tensor_img: torch.Tensor) -> np.ndarray:
    """Undoes the ImageNet normalization so we can save/display the image normally."""
    mean = torch.tensor(config.NORMALIZE_MEAN).view(3, 1, 1)
    std = torch.tensor(config.NORMALIZE_STD).view(3, 1, 1)
    img = tensor_img.cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


def side_by_side(original: np.ndarray, heatmap_overlay: np.ndarray) -> Image.Image:
    combined = np.concatenate([original, heatmap_overlay], axis=1)
    return Image.fromarray(combined)


def main():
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
        pretrained=False,
    ).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    _, _, test_loader, _ = get_dataloaders()
    cam = GradCAM(model)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = []
    mistake_count = 0
    total_count = 0

    # Process one image at a time (batch size 1) so Grad-CAM's backward pass
    # and the confidence score line up unambiguously with a single image.
    for images, labels in test_loader:
        for i in range(images.size(0)):
            total_count += 1
            image_tensor = images[i:i + 1].to(config.DEVICE)
            true_idx = labels[i].item()

            heatmap, pred_idx, confidence = cam.generate(image_tensor)

            if pred_idx == true_idx:
                continue  # correct prediction, nothing to inspect

            mistake_count += 1
            true_name = class_names[true_idx]
            pred_name = class_names[pred_idx]

            original = denormalize(image_tensor.squeeze(0))
            overlay = overlay_heatmap(original, heatmap)
            combined = side_by_side(original, overlay)

            subfolder = os.path.join(OUTPUT_DIR, f"{true_name}_predicted_as_{pred_name}")
            os.makedirs(subfolder, exist_ok=True)
            filename = f"{mistake_count:04d}_conf{confidence:.2f}.png"
            combined.save(os.path.join(subfolder, filename))

            rows.append({
                "true_class": true_name,
                "predicted_class": pred_name,
                "confidence": round(confidence, 4),
                "saved_image": os.path.join(f"{true_name}_predicted_as_{pred_name}", filename),
            })

    os.makedirs(os.path.dirname(SUMMARY_CSV), exist_ok=True)
    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["true_class", "predicted_class", "confidence", "saved_image"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Analyzed {total_count} test images.")
    print(f"Found {mistake_count} misclassifications ({mistake_count/total_count*100:.1f}%).")
    print(f"\nHeatmaps saved to: {OUTPUT_DIR}")
    print(f"Summary CSV saved to: {SUMMARY_CSV}")
    print("\nEach saved image is [original X-ray | Grad-CAM heatmap] side by side.")
    print("Look through the folders named '<true>_predicted_as_<predicted>' to spot patterns --")
    print("e.g. is the model looking at lung tissue, or at an unrelated part of the image?")


if __name__ == "__main__":
    main()
