"""
Configuration for GeoCLIP v2 (StreetCLIP + Contrastive Location Encoder).
"""
import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.environ.get("GEOCLIP_OUTPUT_DIR", os.path.join(BASE_DIR, "outputs"))
EMBED_DIR = os.path.join(OUTPUT_DIR, "embeddings")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# Dataset
HF_DATASET_NAME = "josefbednar/world-streetview-500k"
HF_SPLIT_TRAIN = "train"
HF_SPLIT_VAL = "val"
HF_IMAGE_COL = "image"
HF_LAT_COL = "latitude"
HF_LON_COL = "longitude"

# Vision Backbone (pre-trained on global street-level imagery at 336x336)
BACKBONE_NAME = "geolocal/StreetCLIP"
BACKBONE_DIM = 768
IMAGE_SIZE = 336

# Embedding Extraction
EXTRACT_BATCH_SIZE = 128
SHARD_SIZE = 25_000
MAX_TRAIN_SAMPLES = 600_000  # Fits comfortably in a 5-hour GPU budget (~3h extract + ~10m train)
MAX_VAL_SAMPLES = 3_000

# Contrastive GeoCLIP Model
EMBED_DIM = 512
RFF_SIGMAS = (1.0, 16.0, 256.0)  # Multi-scale Random Fourier Features (global -> regional -> local)
RFF_DIM = 256  # Per-scale Fourier encoding output dim (must be even)
QUEUE_SIZE = 4096  # Negative GPS queue size during contrastive training

# Training (on pre-extracted embeddings -> seconds per epoch)
TRAIN_BATCH_SIZE = 512
EPOCHS = 40
LR = 3e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 2
GRAD_CLIP = 1.0

# Gallery for Evaluation / Inference
GALLERY_SIZE = 100_000

# Device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"
