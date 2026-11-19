"""
src/config.py
Kontrak Bersama Proyek Klasifikasi Bentuk Wajah (Face Shape Classification) CNN.
Digunakan oleh semua anggota tim untuk memastikan konsistensi parameter pipeline dan modeling.
"""

from pathlib import Path

# ==========================================
# 1. DIRECTORY PATHS
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
DOCS_DIR = BASE_DIR / "docs"

# Sub-direktori data (setelah diekstrak)
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

# ==========================================
# 2. DATASET CONFIGURATION
# ==========================================
# 5 Kelas Bentuk Wajah
CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]
NUM_CLASSES = len(CLASSES)

# Dimensi Citra
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, CHANNELS)

# ==========================================
# 3. TRAINING HYPERPARAMETERS
# ==========================================
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
RANDOM_SEED = 42

# Pembagian data (Train / Validation / Test)
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
