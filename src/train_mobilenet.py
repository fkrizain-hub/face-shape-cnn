"""
src/train_mobilenet.py  --  milik Anggota B

Transfer learning MobileNetV2 (bobot ImageNet), dua tahap:
  Tahap 1 (frozen)  : backbone dibekukan, latih kepala saja, lr 1e-3
  Tahap 2 (finetune): buka ~30 lapisan teratas backbone, lr 1e-5

Preprocessing ada DI DALAM model: Rescaling(1/127.5, offset=-1),
jadi model menerima piksel mentah float32 0-255 (sesuai kontrak).

Output:
  models/mobilenetv2_frozen.keras    + results/mobilenetv2_frozen_history.csv
  models/mobilenetv2_finetune.keras  + results/mobilenetv2_finetune_history.csv

Jalankan dari root repo:
    python -m src.train_mobilenet --data_root /content/data

Evaluasi di testing_set dilakukan TERPISAH lewat src/evaluate.py (sekali saja).
"""
import argparse
import os

import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

from src.config import MODELS_DIR, RESULTS_DIR
from src.data_pipeline import CLASSES, SEED, get_datasets

N_UNFREEZE = 30  # jumlah lapisan teratas backbone yang dibuka saat fine-tuning


def build_model(img_size):
    """Bangun model; kembalikan (model, backbone)."""
    inputs = layers.Input(shape=(img_size, img_size, 3), dtype="float32")
    x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)  # 0..255 -> -1..1

    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet",
        input_shape=(img_size, img_size, 3))
    base.trainable = False

    x = base(x, training=False)  # BatchNorm tetap mode inferensi
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def make_callbacks(name, patience, lr_patience):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=lr_patience, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODELS_DIR / f"{name}.keras"), monitor="val_loss",
            save_best_only=True),
    ]


def save_history(history, name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history.history)
    df.insert(0, "epoch", range(1, len(df) + 1))
    df.to_csv(RESULTS_DIR / f"{name}_history.csv", index=False)


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.environ.get("FACE_DATA_ROOT", "data/raw"))
    ap.add_argument("--img_size", type=int, default=224)  # 160 bila terlalu berat
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs_frozen", type=int, default=30)
    ap.add_argument("--epochs_ft", type=int, default=30)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    train_ds, val_ds, _ = get_datasets(  # test_ds sengaja tidak dipakai di sini
        args.img_size, args.batch_size, data_root=args.data_root)

    model, base = build_model(args.img_size)
    model.summary()

    # ---------------- Tahap 1: backbone beku ----------------
    print("\n=== TAHAP 1: backbone dibekukan, latih kepala (lr 1e-3) ===")
    compile_model(model, 1e-3)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_frozen,
                   callbacks=make_callbacks("mobilenetv2_frozen", 8, 3))
    save_history(h1, "mobilenetv2_frozen")
    print("Tersimpan: models/mobilenetv2_frozen.keras")

    # ---------------- Tahap 2: fine-tuning ----------------
    print(f"\n=== TAHAP 2: fine-tuning {N_UNFREEZE} lapisan teratas (lr 1e-5) ===")
    base.trainable = True
    for layer in base.layers[:-N_UNFREEZE]:
        layer.trainable = False
    for layer in base.layers[-N_UNFREEZE:]:
        # BatchNorm tetap beku: praktik umum agar fine-tuning stabil
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    n_trainable = sum(int(tf.size(w)) for w in model.trainable_weights)
    print(f"Parameter yang dilatih sekarang: {n_trainable:,}")

    compile_model(model, 1e-5)  # WAJIB compile ulang setelah ubah trainable
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_ft,
                   callbacks=make_callbacks("mobilenetv2_finetune", 8, 3))
    save_history(h2, "mobilenetv2_finetune")
    print("Tersimpan: models/mobilenetv2_finetune.keras")


if __name__ == "__main__":
    main()