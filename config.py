# config.py — CPU friendly settings

class Config:
    IMAGE_DIR  = "small_dataset/images/"
    MASK_DIR   = "small_dataset/masks/"
    MODEL_SAVE = "models/best_model.pth"

    IMAGE_SIZE    = 128     # ← changed from 256 (4x faster, still works well)
    IN_CHANNELS   = 3
    OUT_CHANNELS  = 1
    BATCH_SIZE    = 4       # ← changed from 8 (less RAM usage on CPU)
    EPOCHS        = 15      # ← changed from 30 (enough to see good results)
    LEARNING_RATE = 1e-4
    TRAIN_SPLIT   = 0.8
    IMAGE_EXT     = ".bmp"

    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

cfg = Config()