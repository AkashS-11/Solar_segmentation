# predict.py

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

from config import cfg
from models.unet import UNet
from utils.transforms import get_val_transforms
from utils.gradcam import GradCAM, apply_heatmap


def load_model():
    model = UNet(cfg.IN_CHANNELS, cfg.OUT_CHANNELS).to(cfg.DEVICE)
    model.load_state_dict(
        torch.load(cfg.MODEL_SAVE, map_location=cfg.DEVICE)
    )
    model.eval()
    return model


def predict_image(image_path, model):
    """
    Works with any image format: .bmp, .jpg, .png
    """
    # Load image — cv2.imread handles .bmp natively
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = image_rgb.shape[:2]

    # Preprocess
    transform = get_val_transforms(cfg.IMAGE_SIZE)
    tensor = transform(image=image_rgb)["image"].unsqueeze(0).to(cfg.DEVICE)

    # Segmentation
    with torch.no_grad():
        logits = model(tensor)
    prob_mask = torch.sigmoid(logits).squeeze().cpu().numpy()
    pred_mask = (prob_mask > 0.5).astype(np.uint8) * 255

    # Resize mask back to original size
    pred_mask_full = cv2.resize(
        pred_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
    )

    # Grad-CAM
    target_layer = model.bottleneck.block[-3]
    gcam = GradCAM(model, target_layer)
    tensor.requires_grad_(True)
    cam = gcam(tensor)
    cam_full = cv2.resize(cam, (orig_w, orig_h))
    gradcam_overlay = apply_heatmap(image_rgb, cam_full)

    return image_rgb, pred_mask_full, gradcam_overlay


def visualize(image_rgb, mask, gradcam_overlay, save_path=None):
    overlay = image_rgb.copy()
    overlay[mask > 0] = (0, 200, 80)
    blended = cv2.addWeighted(image_rgb, 0.6, overlay, 0.4, 0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image_rgb);       axes[0].set_title("Original image")
    axes[1].imshow(blended);         axes[1].set_title("Segmentation overlay")
    axes[2].imshow(gradcam_overlay); axes[2].set_title("Grad-CAM heatmap")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# Run directly: python predict.py --image data/images/Cropland_PV03_325600_1198770.bmp
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input .bmp image")
    args = parser.parse_args()

    model = load_model()
    image_rgb, mask, gradcam = predict_image(args.image, model)
    visualize(image_rgb, mask, gradcam)