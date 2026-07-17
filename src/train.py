"""
train.py
========
The main training loop. Run this after your dataset is downloaded and placed
under the folder structure described in config.py.

    python train.py

WHAT HAPPENS EACH EPOCH:
--------------------------
1. TRAIN phase: for every batch of images,
     a. forward pass through VGG19 -> capsules -> class capsule vectors
     b. compute margin loss (+ optional reconstruction loss)
     c. backprop and update weights
2. VALIDATION phase: same forward pass, NO weight updates, just measure
   accuracy/loss on held-out data to check for overfitting.
3. If validation accuracy improved, save the model. If it hasn't improved for
   `EARLY_STOP_PATIENCE` epochs in a row, stop early (saves time, avoids
   overfitting further).
"""

import os
import time
import copy

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

import config
from dataset import get_dataloaders, compute_class_weights
from model import VGG19CapsNet
from capsule_layers import margin_loss


def set_seed(seed: int):
    """Makes results reproducible: same seed -> same random augmentations,
    weight init, etc. Good practice for any experiment you'll report on."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, scaler, class_weights, train: bool):
    """
    Runs one full pass over `loader`. Shared by both train and validation --
    the only difference is whether we call optimizer.step() and whether
    torch.no_grad() is active.
    """
    model.train() if train else model.eval()

    use_amp = config.USE_MIXED_PRECISION and config.DEVICE.type == "cuda"
    total_loss, total_correct, total_samples = 0.0, 0, 0
    recon_criterion = nn.MSELoss()

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(config.DEVICE, non_blocking=True)
            labels = labels.to(config.DEVICE, non_blocking=True)

            if train:
                optimizer.zero_grad()

            with autocast(device_type=config.DEVICE.type, enabled=use_amp):
                v_j, probs, recon = model(images, target=labels if train else None)

                # --- Margin loss (per-class weighted for imbalance) ---
                loss = weighted_margin_loss(v_j, labels, class_weights)

                # --- Optional reconstruction regularizer ---
                if config.USE_RECONSTRUCTION and recon is not None:
                    # Downscale the input to match the decoder's output size
                    # and average the 3 RGB channels to grayscale for comparison.
                    target_img = nn.functional.interpolate(
                        images.mean(dim=1, keepdim=True), size=recon.shape[-2:]
                    )
                    # Undo normalization roughly so the reconstruction target is in [0,1]
                    target_img = (target_img - target_img.min()) / (target_img.max() - target_img.min() + 1e-8)
                    loss = loss + config.RECON_LOSS_WEIGHT * recon_criterion(recon, target_img)

            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()

            preds = probs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            total_loss += loss.item() * labels.size(0)

    return total_loss / total_samples, total_correct / total_samples


def weighted_margin_loss(v_j, target, class_weights):
    """
    Same margin loss as capsule_layers.margin_loss, but scales each sample's
    loss by its class weight before averaging -- this is how the
    inverse-frequency class weights actually fight imbalance during training.
    """
    from capsule_layers import capsule_lengths
    import torch.nn.functional as F

    lengths = capsule_lengths(v_j)
    T = F.one_hot(target, num_classes=v_j.size(1)).float()
    pos = T * torch.clamp(0.9 - lengths, min=0) ** 2
    neg = 0.5 * (1 - T) * torch.clamp(lengths - 0.1, min=0) ** 2
    per_sample_loss = (pos + neg).sum(dim=1)

    if class_weights is not None:
        w = class_weights.to(v_j.device)[target]
        per_sample_loss = per_sample_loss * w

    return per_sample_loss.mean()


def run_training_phase(model, train_loader, val_loader, class_weights, class_names,
                        num_epochs, learning_rate, patience, phase_name,
                        best_val_acc=0.0, best_state=None):
    """
    Runs one full training phase (a sequence of epochs sharing one optimizer
    and learning rate). Used twice: once for Phase 1 (mostly-frozen VGG19),
    once for Phase 2 (more layers unfrozen, lower LR). Keeps tracking the
    single best checkpoint across BOTH phases via best_val_acc/best_state.
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"\n=== {phase_name} === ({n_trainable:,} trainable parameters, lr={learning_rate})")

    optimizer = torch.optim.Adam(trainable_params, lr=learning_rate, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    scaler = GradScaler(device="cuda", enabled=(config.USE_MIXED_PRECISION and config.DEVICE.type == "cuda"))

    patience_counter = 0

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, scaler, class_weights, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, scaler, class_weights, train=False)
        scheduler.step(val_acc)
        dt = time.time() - t0

        print(f"[{phase_name}] Epoch {epoch:02d}/{num_epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | {dt:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            torch.save({
                "model_state": best_state,
                "class_names": class_names,
                "config": {k: v for k, v in vars(config).items() if k.isupper()},
            }, config.BEST_MODEL_PATH)
            print(f"  -> New best model saved (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[{phase_name}] Early stopping: no improvement for {patience} epochs.")
                break

    return best_val_acc, best_state


def main():
    set_seed(config.SEED)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    print(f"Device: {config.DEVICE}")
    train_loader, val_loader, _, class_names = get_dataloaders()
    print(f"Classes found: {class_names}")

    class_weights = compute_class_weights(class_names) if config.USE_CLASS_WEIGHTS else None
    if class_weights is not None:
        print(f"Class weights (inverse frequency): {class_weights.tolist()}")

    model = VGG19CapsNet(
        num_classes=len(class_names),
        primary_num_caps=config.PRIMARY_NUM_CAPS,
        primary_caps_dim=config.PRIMARY_CAPS_DIM,
        digit_caps_dim=config.DIGIT_CAPS_DIM,
        num_routing=config.NUM_ROUTING_ITERS,
        use_reconstruction=config.USE_RECONSTRUCTION,
        freeze_until_layer=config.FREEZE_UNTIL_LAYER,
        pretrained=True,
    ).to(config.DEVICE)

    # ---- Phase 1: mostly-frozen VGG19 (fast, stable) ----
    best_val_acc, best_state = run_training_phase(
        model, train_loader, val_loader, class_weights, class_names,
        num_epochs=config.NUM_EPOCHS, learning_rate=config.LEARNING_RATE,
        patience=config.EARLY_STOP_PATIENCE, phase_name="Phase 1 (frozen backbone)",
    )

    # ---- Phase 2: unfreeze more of VGG19, fine-tune gently at a lower LR ----
    if config.USE_PROGRESSIVE_FINETUNING:
        print(f"\nLoading Phase 1 best model (val_acc={best_val_acc:.4f}) before unfreezing more layers...")
        model.load_state_dict(best_state)
        model.vgg.set_freeze_until(config.FINE_TUNE_UNFREEZE_LAYER)

        best_val_acc, best_state = run_training_phase(
            model, train_loader, val_loader, class_weights, class_names,
            num_epochs=config.FINE_TUNE_EPOCHS, learning_rate=config.FINE_TUNE_LR,
            patience=config.FINE_TUNE_EARLY_STOP_PATIENCE, phase_name="Phase 2 (fine-tuning)",
            best_val_acc=best_val_acc, best_state=best_state,
        )

    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved to: {config.BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
