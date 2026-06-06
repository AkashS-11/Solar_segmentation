# run this after prepare_dataset.py to confirm everything looks right

import cv2, os, numpy as np

img_dir  = "data/images"
mask_dir = "data/masks"

imgs  = sorted(os.listdir(img_dir))
masks = sorted(os.listdir(mask_dir))

print(f"Images: {len(imgs)}")
print(f"Masks:  {len(masks)}")

# Check first 3 pairs
for img_name in imgs[:3]:
    stem = os.path.splitext(img_name)[0]
    mask_name = stem + ".png"

    img  = cv2.imread(os.path.join(img_dir, img_name))
    mask = cv2.imread(os.path.join(mask_dir, mask_name), cv2.IMREAD_GRAYSCALE)

    print(f"\n{img_name}")
    print(f"  Image shape : {img.shape}")
    print(f"  Mask shape  : {mask.shape}")
    print(f"  Mask values : {np.unique(mask)}")   # should be [0, 255] or [0]
    print(f"  Panel pixels: {(mask>0).sum()} / {mask.size}")