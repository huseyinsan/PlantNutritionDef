"""
config.py — Central configuration for the plant nutrient deficiency classifier.

All hyperparameters, paths, and environment settings live here so that
every other module imports a single source of truth.
"""

import os
import torch

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")

WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")
BEST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "best_model.pth")

# ──────────────────────────────────────────────
# Image / DataLoader
# ──────────────────────────────────────────────
IMAGE_SIZE = 224            # ResNet-50 default input size
BATCH_SIZE = 16             # Safe for 4 GB VRAM with FP16
NUM_WORKERS = 4             # Parallel data-loading threads

# ──────────────────────────────────────────────
# Training hyper-parameters
# ──────────────────────────────────────────────
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 30
EARLY_STOPPING_PATIENCE = 7

# ──────────────────────────────────────────────
# LR Scheduler (ReduceLROnPlateau)
# ──────────────────────────────────────────────
LR_SCHEDULER_FACTOR = 0.1
LR_SCHEDULER_PATIENCE = 3
LR_SCHEDULER_MIN_LR = 1e-7

# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────
FREEZE_BACKBONE = True      # Freeze ResNet-50 convolutional layers
DROPOUT_RATE = 0.5          # Dropout in the classification head

# ──────────────────────────────────────────────
# ImageNet normalisation statistics
# ──────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ──────────────────────────────────────────────
# Device selection  (CUDA → MPS → CPU)
# ──────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda:0")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# ──────────────────────────────────────────────
# Mixed-precision flag
#   • Fully supported on CUDA
#   • MPS / CPU fall back to FP32 automatically
# ──────────────────────────────────────────────
USE_AMP = DEVICE.type == "cuda"

# ──────────────────────────────────────────────
# Random seed for reproducibility
# ──────────────────────────────────────────────
SEED = 42