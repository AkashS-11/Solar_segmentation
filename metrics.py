# utils/metrics.py
# IoU, Dice coefficient, and pixel accuracy — all computed on batches

import torch

def iou_score(preds, targets, eps=1e-6):
    """
    Intersection over Union.
    preds, targets: binary tensors of the same shape.
    Returns a float averaged over the batch.
    """
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union        = (preds + targets - preds * targets).sum(dim=(1, 2, 3))
    iou          = (intersection + eps) / (union + eps)
    return iou.mean().item()


def dice_score(preds, targets, eps=1e-6):
    """
    Dice coefficient (F1 score for segmentation).
    Range: 0 (no overlap) to 1 (perfect match).
    """
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    dice         = (2 * intersection + eps) / (
                       preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + eps
                   )
    return dice.mean().item()


def pixel_accuracy(preds, targets):
    """
    Fraction of correctly classified pixels.
    Simple but can be misleading if background dominates.
    """
    correct = (preds == targets).float().sum()
    total   = targets.numel()
    return (correct / total).item()