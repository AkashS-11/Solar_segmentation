# utils/dataset.py

import os
import cv2
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset

class SolarPanelDataset(Dataset):
    """
    Loads .bmp drone images and corresponding .png binary masks.
    Image: Cropland_PV03_325600_1198770.bmp
    Mask:  Cropland_PV03_325600_1198770.png  (same stem, .png extension)
    """
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir  = mask_dir
        self.transform = transform

        # Collect all .bmp image files (masks are .png, excluded automatically)
        self.images = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith('.bmp')
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        # Load image as RGB (OpenCV reads BMP fine)
        img_path = os.path.join(self.image_dir, img_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Mask has same stem but .png extension
        mask_name = Path(img_name).stem + ".png"
        mask_path = os.path.join(self.mask_dir, mask_name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        # Binarize: 255 → 1.0 (panel), 0 → 0.0 (background)
        mask = (mask > 127).astype(np.float32)

        # Apply albumentations transforms
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask  = augmented["mask"]

        # Add channel dim: (H, W) → (1, H, W)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        return image, mask
    