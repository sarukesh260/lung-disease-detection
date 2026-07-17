"""
capsule_layers.py
==================
This file implements the CORE IDEA of your paper: Capsule Networks (CapsNet).

WHY CAPSULES INSTEAD OF PLAIN CNN LAYERS?
------------------------------------------
A normal CNN neuron outputs a single scalar number: "how strongly did I detect
this feature, yes/no". It throws away WHERE the feature is, at WHAT angle, and
WHAT SIZE it was. Max-pooling makes this worse -- it literally deletes spatial
detail to save compute.

A capsule is different: instead of one scalar, a capsule outputs a VECTOR
(e.g. 8 or 16 numbers). Convention:
  - The LENGTH of the vector = the probability the feature exists (0 to 1)
  - The DIRECTION of the vector = the "pose": orientation, size, deformation, etc.

Capsules "vote" for what they belong to, and higher-level capsules are formed
by AGREEMENT between many lower-level capsule votes. This voting process is
called "dynamic routing" (Sabour, Frosst & Hinton, 2017 -- reference [7] in
your paper). This file implements that from scratch so you understand every
matrix multiplication instead of importing a black-box library.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def squash(tensor: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """
    The "squash" non-linearity from the CapsNet paper (Equation 1 in Sabour et al.).

    Normal networks use ReLU/sigmoid on scalars. Capsules need a non-linearity
    that acts on VECTORS: it should squash short vectors to near-zero length
    (feature absent) and long vectors to a length just under 1 (feature present),
    WITHOUT changing their direction (the pose information must be preserved).

        squash(s) = ( |s|^2 / (1 + |s|^2) ) * ( s / |s| )

    Args:
        tensor: any shape, with the "vector" dimension at `dim`.
        dim: which dimension holds each capsule's vector.
    Returns:
        Same shape as input, each vector squashed to length in [0, 1).
    """
    squared_norm = (tensor ** 2).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1.0 + squared_norm)
    unit_vector = tensor / torch.sqrt(squared_norm + eps)
    return scale * unit_vector


class PrimaryCapsules(nn.Module):
    """
    Turns a normal CNN feature map (from VGG19) into the FIRST layer of capsules.

    A regular conv layer outputs shape (batch, channels, H, W) -- channels are
    just independent scalar feature maps. We reinterpret groups of channels as
    capsule vectors: `num_capsules` capsule "types", each of dimension
    `capsule_dim`, at every spatial location.

    Concretely: we run a Conv2d that outputs
        (num_capsules * capsule_dim)  channels,
    then reshape so the last dimension is the capsule vector, then squash it.
    """

    def __init__(self, in_channels: int, num_capsules: int = 32,
                 capsule_dim: int = 8, kernel_size: int = 3, stride: int = 2):
        super().__init__()
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        # One big convolution produces all capsule "channels" at once.
        self.conv = nn.Conv2d(
            in_channels,
            out_channels=num_capsules * capsule_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_channels, H, W)  -- this is the VGG19 feature map
        out = self.conv(x)  # (batch, num_capsules*capsule_dim, H', W')
        batch_size = out.size(0)

        # Reshape so every spatial location * capsule-type becomes one capsule
        # vector of length capsule_dim.
        out = out.view(batch_size, self.num_capsules, self.capsule_dim, -1)
        out = out.permute(0, 1, 3, 2).contiguous()          # (b, caps, HW, dim)
        out = out.view(batch_size, -1, self.capsule_dim)     # (b, N_primary, dim)

        return squash(out, dim=-1)


class DigitCapsules(nn.Module):
    """
    The "class capsules" -- one capsule per disease class (Normal, Pneumonia,
    TB, COVID-19, Lung Cancer, ...). Built via DYNAMIC ROUTING from the
    primary capsules below.

    HOW DYNAMIC ROUTING WORKS (routing-by-agreement):
    ---------------------------------------------------
    1. Every primary capsule i makes a "prediction vector" (a vote) for every
       class capsule j, via a learned transformation matrix W_ij:
              u_hat_{j|i} = W_ij @ u_i
    2. Each vote is weighted by a coupling coefficient c_ij (softmax over j),
       and class capsule j's total input is the weighted sum of votes:
              s_j = sum_i ( c_ij * u_hat_{j|i} )
    3. Squash s_j to get output vector v_j.
    4. Increase c_ij for capsules i whose vote u_hat_{j|i} AGREES (high dot
       product) with v_j -- i.e. "capsules that predicted the same output
       get to vote more strongly next round". Repeat for `num_routing` iters.

    This iterative agreement is what lets CapsNets preserve part-whole spatial
    relationships that a CNN's pooling layers destroy -- exactly the
    limitation your paper's Section II complains about in traditional CNNs.
    """

    def __init__(self, num_capsules_in: int, in_dim: int,
                 num_classes: int, out_dim: int = 16, num_routing: int = 3):
        super().__init__()
        self.num_routing = num_routing
        self.num_classes = num_classes

        # Learnable transformation matrices W_ij, one per (input capsule, class)
        # Shape: (1, num_capsules_in, num_classes, out_dim, in_dim)
        self.W = nn.Parameter(
            0.01 * torch.randn(1, num_capsules_in, num_classes, out_dim, in_dim)
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (batch, num_capsules_in, in_dim)  -- output of PrimaryCapsules
        batch_size, num_caps_in, _ = u.shape

        # Step 1: compute all votes u_hat_{j|i} for every input capsule / class pair.
        u = u.unsqueeze(2).unsqueeze(-1)                       # (b, N_in, 1, in_dim, 1)
        W = self.W.expand(batch_size, -1, -1, -1, -1)          # (b, N_in, classes, out_dim, in_dim)
        u_hat = torch.matmul(W, u).squeeze(-1)                 # (b, N_in, classes, out_dim)

        # Routing logits b_ij start at zero (no prior preference).
        b_ij = torch.zeros(batch_size, num_caps_in, self.num_classes, 1,
                            device=u.device, dtype=u.dtype)

        # Detach votes for the routing loop (agreement is computed without
        # backprop through it every iteration -- standard trick from the paper)
        u_hat_detached = u_hat.detach()

        for r in range(self.num_routing):
            c_ij = F.softmax(b_ij, dim=2)  # coupling coeffs, softmax over classes

            if r == self.num_routing - 1:
                # Last iteration: use real (gradient-carrying) votes.
                s_j = (c_ij * u_hat).sum(dim=1)          # (b, classes, out_dim)
                v_j = squash(s_j, dim=-1)
            else:
                s_j = (c_ij * u_hat_detached).sum(dim=1)
                v_j = squash(s_j, dim=-1)
                # Agreement = dot product between each vote and the resulting output.
                agreement = (u_hat_detached * v_j.unsqueeze(1)).sum(dim=-1, keepdim=True)
                b_ij = b_ij + agreement

        return v_j  # (batch, num_classes, out_dim) -- the final class capsules


def capsule_lengths(v_j: torch.Tensor) -> torch.Tensor:
    """
    The predicted class probability for class j = the LENGTH of its capsule
    vector. This replaces the usual softmax(logits) of a normal classifier.
    """
    return torch.sqrt((v_j ** 2).sum(dim=-1) + 1e-8)


def margin_loss(v_j: torch.Tensor, target: torch.Tensor,
                 m_pos: float = 0.9, m_neg: float = 0.1, lam: float = 0.5) -> torch.Tensor:
    """
    The margin loss from the CapsNet paper, used INSTEAD of standard
    cross-entropy. It directly supervises the capsule *lengths*:

        L_j = T_j * max(0, m+ - |v_j|)^2 + lam * (1-T_j) * max(0, |v_j| - m-)^2

    - For the CORRECT class (T_j=1): push length above m_pos (0.9)
    - For WRONG classes (T_j=0): push length below m_neg (0.1), but down-weighted
      by `lam` so absent classes don't dominate the loss early in training.

    Args:
        v_j: (batch, num_classes, out_dim) class capsules
        target: (batch,) integer class labels
    """
    lengths = capsule_lengths(v_j)  # (batch, num_classes)
    T = F.one_hot(target, num_classes=v_j.size(1)).float()

    pos_term = T * torch.clamp(m_pos - lengths, min=0) ** 2
    neg_term = lam * (1 - T) * torch.clamp(lengths - m_neg, min=0) ** 2
    return (pos_term + neg_term).sum(dim=1).mean()
