# create_small_dataset.py
# Creates a balanced smaller dataset from all PV03_* folders
# Picks equal samples from each environment type for variety
# Run this INSTEAD of prepare_dataset.py

import os
import shutil
import random
import cv2
import numpy as np
from pathlib import Path

# ── CONFIG ────────────────────────────────────────────────────────────────────
SAMPLES_PER_FOLDER = 30        # 30 x 6 folders = 180 total pairs
                               # change to 20 for faster, 50 for more data
RANDOM_SEED        = 42        # fixed seed = reproducible selection
OUTPUT_DIR         = "small_dataset"   # new folder created in project root

PV03_FOLDERS = [
    "PV03_Ground_Cropland",
    "PV03_Ground_Grassland",
    "PV03_Ground_SalineAlkali",
    "PV03_Ground_Shrubwood",
    "PV03_Ground_WaterSurface",
    "PV03_Rooftop",
]

# ── SETUP ─────────────────────────────────────────────────────────────────────
random.seed(RANDOM_SEED)

output_images = Path(OUTPUT_DIR) / "images"
output_masks  = Path(OUTPUT_DIR) / "masks"
output_images.mkdir(parents=True, exist_ok=True)
output_masks.mkdir(parents=True, exist_ok=True)

total_copied = 0
summary      = {}

print("=" * 55)
print("  Creating small balanced dataset")
print("=" * 55)

for folder_name in PV03_FOLDERS:
    folder_path = Path(folder_name)

    if not folder_path.exists():
        print(f"\n  SKIP: {folder_name} not found")
        continue

    # Get all image files (exclude _label files)
    all_images = sorted([
        f for f in folder_path.glob("*.bmp")
        if "_label" not in f.name
    ])

    if len(all_images) == 0:
        print(f"\n  SKIP: No .bmp images found in {folder_name}")
        continue

    # Only keep images that HAVE a matching label file
    valid_pairs = []
    for img_path in all_images:
        label_path = img_path.parent / (img_path.stem + "_label.bmp")
        if label_path.exists():
            valid_pairs.append((img_path, label_path))

    # How many to sample (can't exceed what's available)
    n = min(SAMPLES_PER_FOLDER, len(valid_pairs))
    selected = random.sample(valid_pairs, n)

    # Short readable prefix
    prefix = (folder_name
              .replace("PV03_Ground_", "")
              .replace("PV03_", ""))

    copied_this_folder = 0

    for img_path, label_path in selected:
        new_stem = f"{prefix}_{img_path.stem}"

        # ── Copy image ────────────────────────────────
        dest_img = output_images / f"{new_stem}.bmp"
        shutil.copy2(img_path, dest_img)

        # ── Convert mask BMP → PNG (grayscale binary) ─
        mask = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
        mask_bin = (mask > 0).astype(np.uint8) * 255
        dest_mask = output_masks / f"{new_stem}.png"
        cv2.imwrite(str(dest_mask), mask_bin)

        copied_this_folder += 1

    summary[prefix] = copied_this_folder
    total_copied    += copied_this_folder
    print(f"\n  {prefix:<20} → {copied_this_folder} pairs copied")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print(f"  Output folder  : {OUTPUT_DIR}/")
print(f"  Total pairs    : {total_copied}")
print(f"  Images folder  : {output_images}  ({len(list(output_images.iterdir()))} files)")
print(f"  Masks folder   : {output_masks}   ({len(list(output_masks.iterdir()))} files)")
print("=" * 55)

# ── QUICK VERIFY: check 2 random pairs ────────────────────────────────────────
print("\n  Quick verification (2 random pairs):")
sample_imgs = random.sample(list(output_images.iterdir()), 2)

for img_path in sample_imgs:
    mask_path = output_masks / (img_path.stem + ".png")
    img  = cv2.imread(str(img_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if img is None or mask is None:
        print(f"  ERROR loading pair: {img_path.name}")
        continue

    panel_pct = (mask > 0).sum() / mask.size * 100
    print(f"\n  {img_path.name}")
    print(f"    Image : {img.shape}")
    print(f"    Mask  : {mask.shape}, values={np.unique(mask).tolist()}")
    print(f"    Panel : {panel_pct:.1f}% of image")

print("\n  Done! Update config.py to point to small_dataset/")