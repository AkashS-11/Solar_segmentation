# utils/transforms.py
# Albumentations augmentation pipelines for train and validation

import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_train_transforms(image_size=256):
    """
    Training transforms: geometric augmentations + color jitter + normalize.
    These help the model generalize to different lighting and panel orientations.
    """
    return A.Compose([
        A.Resize(image_size, image_size),          # standardize size
        A.HorizontalFlip(p=0.5),                   # random mirror
        A.VerticalFlip(p=0.3),                     # useful for aerial images
        A.RandomRotate90(p=0.5),                   # 90-degree rotations
        A.ShiftScaleRotate(shift_limit=0.05,       # slight translate/scale
                           scale_limit=0.1,
                           rotate_limit=15, p=0.4),
        A.ColorJitter(brightness=0.2,              # simulate different lighting
                      contrast=0.2,
                      saturation=0.1, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406],    # ImageNet mean/std
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2(),                              # numpy → PyTorch tensor
    ])

def get_val_transforms(image_size=256):
    """
    Validation transforms: only resize and normalize — no augmentation.
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])