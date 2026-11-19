"""
src/data_pipeline.py
Pipeline pemuatan data dan augmentasi citra sesuai kontrak di src/config.py.
"""

import os
from pathlib import Path
import tensorflow as tf
from src.config import DATA_DIR, IMG_SIZE, BATCH_SIZE, RANDOM_SEED


def load_dataset(data_dir: Path = DATA_DIR, img_size: tuple = IMG_SIZE, batch_size: int = BATCH_SIZE):
    """
    Memuat dataset menggunakan image_dataset_from_directory.
    """
    # Placeholder: Implementasi pemuatan data dan pembagian train/val/test
    pass


if __name__ == "__main__":
    print(f"Data directory: {DATA_DIR}")
