# train.py
# Full training loop with validation and model checkpointing

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np

from config import cfg
from models.unet import UNet
from utils.dataset import SolarPanelDataset
from utils.transforms import get_train_transforms, get_val_transforms
from utils.metrics import iou_score, dice_score


def train():
    print(f"Training on: {cfg.DEVICE}")

    # ── Dataset & DataLoaders ─────────────────────────
    full_dataset = SolarPanelDataset(
        cfg.IMAGE_DIR, cfg.MASK_DIR, transform=get_train_transforms(cfg.IMAGE_SIZE)
    )

    n_train = int(len(full_dataset) * cfg.TRAIN_SPLIT)
    n_val   = len(full_dataset) - n_train
    train_set, val_set = random_split(full_dataset, [n_train, n_val])

    # Val set should use val transforms (no augmentation)
    val_set.dataset.transform = get_val_transforms(cfg.IMAGE_SIZE)

    train_loader = DataLoader(train_set, batch_size=cfg.BATCH_SIZE,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_set, batch_size=cfg.BATCH_SIZE,
                              shuffle=False, num_workers=2, pin_memory=True)

    # ── Model, Loss, Optimizer ────────────────────────
    model     = UNet(cfg.IN_CHANNELS, cfg.OUT_CHANNELS).to(cfg.DEVICE)
    criterion = nn.BCEWithLogitsLoss()   # combines sigmoid + BCE, numerically stable
    optimizer = Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

    best_iou = 0.0

    for epoch in range(1, cfg.EPOCHS + 1):
        # ── Training phase ────────────────────────────
        model.train()
        train_loss = 0.0

        for images, masks in train_loader:
            images = images.to(cfg.DEVICE)
            masks  = masks.to(cfg.DEVICE)

            optimizer.zero_grad()
            preds = model(images)           # raw logits
            loss  = criterion(preds, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # ── Validation phase ──────────────────────────
        model.eval()
        val_iou, val_dice = [], []

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(cfg.DEVICE)
                masks  = masks.to(cfg.DEVICE)

                preds = torch.sigmoid(model(images))   # convert logits → probs
                preds_bin = (preds > 0.5).float()      # threshold at 0.5

                val_iou.append(iou_score(preds_bin, masks))
                val_dice.append(dice_score(preds_bin, masks))

        mean_iou  = np.mean(val_iou)
        mean_dice = np.mean(val_dice)
        avg_loss  = train_loss / len(train_loader)

        scheduler.step(mean_iou)

        print(f"Epoch {epoch:03d}/{cfg.EPOCHS} | "
              f"Loss: {avg_loss:.4f} | IoU: {mean_iou:.4f} | Dice: {mean_dice:.4f}")

        # Save the best model
        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(model.state_dict(), cfg.MODEL_SAVE)
            print(f"  ✓ Best model saved (IoU: {best_iou:.4f})")

    print("Training complete.")


if __name__ == "__main__":
    train()