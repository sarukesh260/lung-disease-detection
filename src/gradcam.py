"""
gradcam.py
==========
ADVANCED FEATURE (not in the original paper): Grad-CAM explainability.

WHY THIS MATTERS: your paper's model outputs a class + confidence number, but
gives a doctor no way to check WHERE in the X-ray the model is looking. A
black-box "94% Pneumonia" prediction is not clinically trustworthy or
useful for catching model mistakes (e.g. is it looking at the lungs, or did
it just learn to recognize a hospital's watermark in the corner?).

Grad-CAM (Selvaraju et al., 2017) produces a heatmap showing which pixels
most influenced the prediction, by looking at the gradient of the predicted
class score with respect to the LAST convolutional feature map (here, VGG19's
output, right before it enters the capsule layers).

HOW IT WORKS:
1. Forward pass, keep the VGG19 feature map (call it A, shape C x H x W).
2. Backward pass from the predicted class's capsule LENGTH (our "score").
3. Gradients dScore/dA tell us how important each channel is for this
   prediction -> average-pool them spatially to get per-channel weights.
4. Weighted sum of feature map channels (+ ReLU, we only care about positive
   influence) = a coarse HxW heatmap. Upsample it to the original image size
   and overlay it.
"""

import numpy as np
import torch
import torch.nn.functional as F
import cv2


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None

        # Hook the last conv layer of the VGG19 trunk -- this is the feature
        # map that feeds directly into the capsule layers.
        target_layer = self.model.vgg.features[-1]
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, image_tensor: torch.Tensor, class_idx: int = None):
        """
        Args:
            image_tensor: (1, 3, 224, 224) preprocessed image
            class_idx: which class to explain; defaults to the model's own
                       top prediction.
        Returns:
            heatmap: (224, 224) numpy array, values in [0, 1]
            class_idx: the class index actually used
            confidence: predicted probability for that class
        """
        image_tensor = image_tensor.requires_grad_(False)
        v_j, probs, _ = self.model(image_tensor)

        if class_idx is None:
            class_idx = probs.argmax(dim=1).item()
        confidence = probs[0, class_idx].item()

        # Backprop from the chosen class's capsule LENGTH (our "score"),
        # since capsule length = predicted probability in this architecture.
        self.model.zero_grad()
        score = probs[0, class_idx]
        score.backward(retain_graph=False)

        # gradients/activations shape: (1, 512, 7, 7)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)   # global-avg-pool gradients per channel
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))  # weighted sum + ReLU
        cam = F.interpolate(cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize to [0, 1] for visualization
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam, class_idx, confidence


def overlay_heatmap(original_image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Overlays a Grad-CAM heatmap (values 0-1) onto the original RGB image
    (values 0-255, uint8) using a "jet" colormap -- red = high importance.
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = (alpha * heatmap_color + (1 - alpha) * original_image_rgb).astype(np.uint8)
    return overlay
