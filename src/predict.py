"""
predict.py
==========
Command-line inference on a single chest X-ray image, with an optional
Grad-CAM heatmap saved alongside the prediction.

Usage:
    python predict.py --image path/to/xray.png
    python predict.py --image path/to/xray.png --heatmap out.png
"""

import argparse

import numpy as np
import torch
from PIL import Image

import config
from model import VGG19CapsNet
from dataset import build_transforms
from gradcam import GradCAM, overlay_heatmap


def load_model():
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
    return model, class_names


def predict_image(model, class_names, image_path: str, heatmap_path: str = None):
    pil_image = Image.open(image_path).convert("RGB")
    transform = build_transforms(train=False)
    tensor = transform(pil_image).unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():
        _, probs, _ = model(tensor)
    probs_np = probs.cpu().numpy()[0]

    ranked = sorted(zip(class_names, probs_np), key=lambda x: -x[1])
    print("\nPrediction results:")
    for cls, p in ranked:
        bar = "#" * int(p * 40)
        print(f"  {cls:<15} {p*100:5.1f}%  {bar}")

    top_class, top_conf = ranked[0]
    print(f"\n=> Predicted: {top_class}  (confidence {top_conf*100:.1f}%)")

    if heatmap_path:
        cam = GradCAM(model)
        heatmap, class_idx, _ = cam.generate(tensor)
        resized_original = np.array(pil_image.resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
        overlay = overlay_heatmap(resized_original, heatmap)
        Image.fromarray(overlay).save(heatmap_path)
        print(f"Grad-CAM heatmap saved to: {heatmap_path}")

    return top_class, top_conf, dict(zip(class_names, probs_np.tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to a chest X-ray image")
    parser.add_argument("--heatmap", default=None, help="Optional path to save a Grad-CAM overlay")
    args = parser.parse_args()

    model, class_names = load_model()
    predict_image(model, class_names, args.image, args.heatmap)
