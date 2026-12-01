"""
src/train_cnn_variations.py  --  Anggota C

Eksperimen variasi arsitektur CNN dari nol (augmentasi aktif):
    cnn_3blok_128 : 3 blok konvolusi (32, 64, 128), input 128x128x3
    cnn_4blok_96  : 4 blok konvolusi (32, 64, 128, 256), input 96x96x3
    cnn_3blok_96  : 3 blok konvolusi (32, 64, 128), input 96x96x3

Pengaturan lain (augmentasi, Adam lr=1e-3, callbacks, batch_size=32, seed=42)
dibuat identik dengan baseline cnn_scratch_aug di src/train_cnn_scratch.py
agar perbandingan adil.

Jalankan dari ROOT repo:
    python -m src.train_cnn_variations --data_root "<folder dataset>"
    python -m src.train_cnn_variations --variant required --data_root "<folder dataset>"

Keluaran sesuai kontrak:
    models/<nama>.keras
    results/<nama>_history.csv
    results/<nama>_metrics.json
    results/<nama>_cm.png
    results/<nama>_curves.png

PENTING: test_ds hanya dipakai SEKALI di akhir oleh evaluate() untuk tiap model.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.data_pipeline import CLASSES, SEED, get_datasets
from src.evaluate import evaluate
from src.train_cnn_scratch import (
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    MODELS_DIR,
    RESULTS_DIR,
    make_callbacks,
    plot_curves,
)

FILTER_SCHEDULE = (32, 64, 128, 256)

EXPERIMENTS = {
    "cnn_3blok_128": {"blocks": 3, "img_size": 128},
    "cnn_4blok_96": {"blocks": 4, "img_size": 96},
    "cnn_3blok_96": {"blocks": 3, "img_size": 96},
}
REQUIRED_VARIANTS = ("cnn_3blok_128", "cnn_4blok_96")


def build_variation_model(img_size: int, n_blocks: int, name: str) -> keras.Model:
    """Bangun CNN dari nol dengan jumlah blok dan ukuran input bervariasi.

    Normalisasi dan augmentasi ditempatkan DI DALAM model agar model menerima
    piksel mentah float32 rentang 0-255 sesuai kontrak bersama.
    """
    if not 1 <= n_blocks <= len(FILTER_SCHEDULE):
        raise ValueError(f"n_blocks harus antara 1 dan {len(FILTER_SCHEDULE)}, dapat: {n_blocks}")

    inp = layers.Input((img_size, img_size, 3), name="pixel_0_255")
    x = inp
    x = layers.RandomFlip("horizontal", seed=SEED)(x)
    x = layers.RandomRotation(0.03, seed=SEED)(x)
    x = layers.RandomZoom(0.1, seed=SEED)(x)
    x = layers.RandomContrast(0.2, seed=SEED)(x)
    x = layers.Rescaling(1.0 / 255.0, name="normalisasi")(x)

    for filters in FILTER_SCHEDULE[:n_blocks]:
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inp, out, name=name)


def train_and_evaluate(name: str, cfg: dict, data_root: str | None,
                       epochs: int, force: bool) -> None:
    """Latih satu variasi model lalu evaluasi SEKALI di testing_set."""
    model_path = MODELS_DIR / f"{name}.keras"
    metrics_path = RESULTS_DIR / f"{name}_metrics.json"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if metrics_path.exists() and not force:
        raise SystemExit(
            f"{metrics_path.name} sudah ada. testing_set hanya boleh dipakai "
            f"sekali untuk evaluasi final. Gunakan --force hanya jika training "
            f"sebelumnya gagal/bug.")

    img_size = cfg["img_size"]
    n_blocks = cfg["blocks"]

    print(f"\n{'=' * 60}\nMODEL: {name} ({n_blocks} blok, input {img_size}x{img_size})\n{'=' * 60}")
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    train_ds, val_ds, test_ds = get_datasets(
        img_size, BATCH_SIZE, data_root=data_root, cache=True)

    model = build_variation_model(img_size, n_blocks, name=name)
    model.summary()
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=make_callbacks(model_path),
        verbose=2,
    )

    hist = pd.DataFrame(history.history)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    hist.to_csv(RESULTS_DIR / f"{name}_history.csv", index=False)
    best_epoch = int(hist["val_loss"].idxmin()) + 1
    print(f"Epoch terbaik (val_loss terendah): {best_epoch} dari {len(hist)}")

    plot_curves(hist, name, RESULTS_DIR / f"{name}_curves.png")
    evaluate(model_path, test_ds, name, results_dir=RESULTS_DIR)


def _resolve_variants(choice: str) -> list[str]:
    if choice == "all":
        return list(EXPERIMENTS.keys())
    if choice == "required":
        return list(REQUIRED_VARIANTS)
    return [choice]


def main() -> None:
    choices = ["all", "required", *EXPERIMENTS.keys()]
    ap = argparse.ArgumentParser(
        description="Latih eksperimen variasi arsitektur CNN dari nol (Anggota C).")
    ap.add_argument("--variant", choices=choices, default="all",
                    help="pilih variasi model (default: all)")
    ap.add_argument("--data_root",
                    default=os.environ.get("FACE_DATA_ROOT", "data/raw"),
                    help="folder dataset (default: env FACE_DATA_ROOT atau data/raw)")
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS,
                    help=f"maksimum epoch (default: {MAX_EPOCHS})")
    ap.add_argument("--force", action="store_true",
                    help="timpa hasil lama jika sudah ada")
    args = ap.parse_args()

    for name in _resolve_variants(args.variant):
        train_and_evaluate(name, EXPERIMENTS[name], args.data_root,
                           args.epochs, args.force)


if __name__ == "__main__":
    main()

