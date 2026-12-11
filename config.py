"""
Configuration for GeoCLIP training with Hugging Face streaming dataset
"""
import os
import torch

# Hugging Face Dataset
HF_DATASET_NAME = "josefbednar/world-streetview-500k"
HF_STREAMING = True  # Use streaming to avoid downloading 198 GB
HF_SPLIT_TRAIN = "train"
HF_SPLIT_VAL = "val"
HF_NUM_TRAIN_SAMPLES = 2_000_000  # Approximate
HF_NUM_VAL_SAMPLES = 3_000

# Model
MODEL_NAME = "openai/clip-vit-base-patch32"
FREEZE_BACKBONE = True
HIDDEN_DIM = 512
DROPOUT = 0.3

# Training
BATCH_SIZE = 32
NUM_WORKERS = 4
LR = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 50
WARMUP_EPOCHS = 3
GRAD_CLIP = 1.0

# Streaming buffer size (samples to buffer for shuffling)
STREAM_BUFFER_SIZE = 10000

# Augmentation
IMG_SIZE = 224
RANDOM_CROP_SCALE = (0.8, 1.0)
COLOR_JITTER = 0.4
GAUSSIAN_BLUR_PROB = 0.1

# Loss
USE_HAVERSINE = True

# Output
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# Device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# Validation split (fraction of streamed data)
VAL_SPLIT = 0.001  # ~0.1% for validation from stream
RANDOM_SEED = 42

# HF Dataset column names
HF_LAT_COL = "latitude"
HF_LON_COL = "longitude"
HF_IMAGE_COL = "image"
HF_COUNTRY_COL = "country_code"