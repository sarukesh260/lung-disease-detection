"""
model.py
========
Combines the two halves of your paper's architecture into one model:

  Chest X-ray -> [VGG19 conv layers, transfer learning]  -> feature map
              -> [PrimaryCapsules]                        -> primary capsule vectors
              -> [DigitCapsules, dynamic routing]          -> one capsule per disease class
              -> capsule LENGTH = predicted probability per class

This mirrors Fig.2 (System Architecture) in your paper exactly.

DESIGN DECISIONS (and why):
----------------------------
1. We take VGG19 pretrained on ImageNet and KEEP the early layers frozen.
   Early conv layers learn generic things (edges, blobs, textures) that are
   useful for almost any image, medical or not. Fine-tuning only the later
   layers avoids destroying that pretrained knowledge while still adapting to
   chest X-ray-specific patterns. This is standard transfer learning practice.

2. We cut VGG19 off before its fully-connected classifier layers -- we only
   want the convolutional FEATURE MAP (spatial info intact), because that's
   what feeds the capsules. VGG19's own FC+softmax head is discarded entirely.

3. We add an OPTIONAL reconstruction decoder (an idea from the original
   CapsNet paper, and an "advanced feature" beyond what your paper describes):
   the model tries to reconstruct the input image FROM the winning class
   capsule. This acts as a regularizer -- it forces the capsule vector to
   actually encode meaningful visual information about the image, not just
   memorize a label. You can toggle this on/off.
"""

import torch
import torch.nn as nn
import torchvision.models as models

from capsule_layers import PrimaryCapsules, DigitCapsules, capsule_lengths


class VGG19FeatureExtractor(nn.Module):
    """
    Wraps torchvision's VGG19 and exposes only the convolutional trunk.

    `freeze_until` controls how many of the early VGG19 conv blocks stay
    frozen (weights not updated). VGG19's `features` module has 5 conv
    blocks; we default to freezing the first 3 blocks and fine-tuning the
    last 2, a common transfer-learning compromise between "keep pretrained
    knowledge" and "adapt to our domain".
    """

    def __init__(self, freeze_until_layer: int = 19, pretrained: bool = True):
        super().__init__()
        weights = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = models.vgg19(weights=weights)

        # `features` is the stack of conv/relu/pool layers, indexed 0..36.
        # Layer index 19 is roughly the start of conv block 4 (of 5).
        self.features = vgg.features
        self.set_freeze_until(freeze_until_layer)

        # Output channels of VGG19's final conv block.
        self.out_channels = 512

    def set_freeze_until(self, layer_idx: int):
        """
        Re-applies freezing so only layers with index >= layer_idx are
        trainable. Used for PROGRESSIVE FINE-TUNING: train with most of VGG19
        frozen first (fast, stable, avoids destroying pretrained features on
        a small dataset), then call this with a SMALLER layer_idx to unfreeze
        more of the network for a second, more careful fine-tuning phase at a
        lower learning rate. This is a standard transfer-learning technique
        for getting more accuracy out of a limited medical imaging dataset
        without immediately overfitting.
        """
        for i, layer in enumerate(self.features):
            requires_grad = i >= layer_idx
            for p in layer.parameters():
                p.requires_grad = requires_grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (batch, 3, 224, 224) -> Output: (batch, 512, 7, 7)
        return self.features(x)


class ReconstructionDecoder(nn.Module):
    """
    OPTIONAL regularizer (advanced feature, off by default in config).
    Reconstructs a low-resolution version of the input from the predicted
    class's capsule vector, forcing that vector to carry real visual meaning.
    """

    def __init__(self, capsule_dim: int, num_classes: int, img_size: int = 64):
        super().__init__()
        self.img_size = img_size
        self.decoder = nn.Sequential(
            nn.Linear(capsule_dim * num_classes, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, img_size * img_size),
            nn.Sigmoid(),
        )

    def forward(self, v_j: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Mask out all classes except the true/predicted one before decoding,
        # so the decoder only ever sees the "winning" capsule's information.
        batch_size, num_classes, _ = v_j.shape
        mask = torch.zeros(batch_size, num_classes, device=v_j.device)
        mask.scatter_(1, target.unsqueeze(1), 1.0)
        masked = (v_j * mask.unsqueeze(-1)).view(batch_size, -1)
        recon = self.decoder(masked)
        return recon.view(batch_size, 1, self.img_size, self.img_size)


class VGG19CapsNet(nn.Module):
    """
    The complete hybrid model described in your paper (Section III/IV).
    """

    def __init__(self, num_classes: int, primary_num_caps: int = 32,
                 primary_caps_dim: int = 8, digit_caps_dim: int = 16,
                 num_routing: int = 3, use_reconstruction: bool = False,
                 freeze_until_layer: int = 19, pretrained: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.use_reconstruction = use_reconstruction

        # --- Stage 1: VGG19 feature extraction ---
        self.vgg = VGG19FeatureExtractor(freeze_until_layer, pretrained)

        # --- Stage 2: Primary capsules built from VGG19's feature map ---
        self.primary_caps = PrimaryCapsules(
            in_channels=self.vgg.out_channels,
            num_capsules=primary_num_caps,
            capsule_dim=primary_caps_dim,
            kernel_size=3,
            stride=1,  # VGG19 output is already small (7x7); no need to downsample further
        )

        # Work out how many primary capsules exist so DigitCapsules can size
        # its transformation matrices correctly. With a 224x224 input, VGG19
        # outputs 7x7=49 spatial locations, each producing `primary_num_caps`
        # capsules -> 49 * primary_num_caps total primary capsules.
        spatial = 7  # standard VGG19 output for 224x224 input
        num_primary_capsules = spatial * spatial * primary_num_caps

        # --- Stage 3: Class capsules via dynamic routing ---
        self.digit_caps = DigitCapsules(
            num_capsules_in=num_primary_capsules,
            in_dim=primary_caps_dim,
            num_classes=num_classes,
            out_dim=digit_caps_dim,
            num_routing=num_routing,
        )

        if use_reconstruction:
            self.decoder = ReconstructionDecoder(digit_caps_dim, num_classes)

    def forward(self, x: torch.Tensor, target: torch.Tensor = None):
        """
        Args:
            x: (batch, 3, 224, 224) input chest X-ray batch
            target: (batch,) true labels, ONLY needed if use_reconstruction=True
                    during training (tells the decoder which capsule to decode)
        Returns:
            v_j: (batch, num_classes, digit_caps_dim) class capsule vectors
            probs: (batch, num_classes) predicted class probabilities (capsule lengths)
            recon: reconstructed image, or None if reconstruction disabled
        """
        feat = self.vgg(x)
        primary = self.primary_caps(feat)
        v_j = self.digit_caps(primary)
        probs = capsule_lengths(v_j)

        recon = None
        if self.use_reconstruction:
            # At inference time, decode using the model's own top prediction
            # instead of the (unavailable) ground truth label.
            decode_target = target if target is not None else probs.argmax(dim=1)
            recon = self.decoder(v_j, decode_target)

        return v_j, probs, recon
