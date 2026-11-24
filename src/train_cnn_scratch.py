"""
src/train_cnn_scratch.py  --  Anggota A

Melatih CNN dari nol dalam dua versi:
    cnn_scratch_noaug  (tanpa augmentasi)
    cnn_scratch_aug    (dengan augmentasi: flip horizontal, rotasi kecil,
                        zoom, kontras; TANPA flip vertikal)

Jalankan dari ROOT repo (bukan dari folder src):
    python -m src.train_cnn_scratch --variant both --data_root "<folder dataset>"

Keluaran sesuai kontrak:
    models/<nama>.keras
    results/<nama>_history.csv
    results/<nama>_metrics.json
Tambahan (untuk jurnal): results/<nama>_confusion_matrix.png, <nama>_curves.png

PENTING: testing_set hanya dipakai SEKALI, di akhir, pada fungsi
evaluate_on_test(). Training dan pemilihan model memakai validation set saja.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from tensorflow import keras
from tensorflow.keras import layers

from src.data_pipeline import CLASSES, SEED, get_datasets

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"

IMG_SIZE = 128        # input 128x128x3 (ukuran input boleh beda per model)
BATCH_SIZE = 32
MAX_EPOCHS = 60       # batas atas; biasanya berhenti lebih awal (EarlyStopping)
LEARNING_RATE = 1e-3  # Adam, sesuai tugas A


# ----------------------------------------------------------------------
# 1. Arsitektur
# ----------------------------------------------------------------------
def build_model(img_size, augment, name):
    """4 blok (Conv + BatchNorm + ReLU + MaxPool) -> GAP -> Dense128
    -> Dropout 0.5 -> softmax 5.

    Normalisasi (bagi 255) ada DI DALAM model, jadi model menerima piksel
    mentah 0-255. Layer augmentasi hanya aktif saat training; saat
    prediksi/inferensi layer itu otomatis "mati".
    """
    inp = layers.Input((img_size, img_size, 3), name="pixel_0_255")
    x = inp

    if augment:
        x = layers.RandomFlip("horizontal", seed=SEED)(x)      # tanpa flip vertikal
        x = layers.RandomRotation(0.03, seed=SEED)(x)          # +-0.03 x 360 = +-10.8 derajat
        x = layers.RandomZoom(0.1, seed=SEED)(x)               # zoom +-10%
        x = layers.RandomContrast(0.2, seed=SEED)(x)           # kontras +-20%

    x = layers.Rescaling(1.0 / 255.0, name="normalisasi")(x)

    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inp, out, name=name)


def make_callbacks(model_path):
    return [
        # berhenti jika val_loss tidak membaik 10 epoch; kembalikan bobot terbaik
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                      restore_best_weights=True, verbose=1),
        # kecilkan learning rate setengahnya jika val_loss macet 4 epoch
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=4, min_lr=1e-5, verbose=1),
        # simpan model dengan val_loss terbaik ke models/<nama>.keras
        keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_loss",
                                        save_best_only=True, verbose=1),
    ]


# ----------------------------------------------------------------------
# 2. Evaluasi akhir pada testing_set (SEKALI SAJA)
# ----------------------------------------------------------------------
def evaluate_on_test(model, test_ds):
    y_true, y_pred = [], []
    for x, y in test_ds:
        probs = model.predict_on_batch(x)
        y_pred.append(np.argmax(probs, axis=1))
        y_true.append(y.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def measure_inference_ms(model_path, img_size, n_runs=100):
    """Rata-rata waktu prediksi 1 gambar (ms) di CPU.
    Memakai CPU agar sebanding antar anggota dan mendekati server
    PythonAnywhere (yang tidak punya GPU)."""
    with tf.device("/CPU:0"):
        model = keras.models.load_model(model_path)
        x = np.random.uniform(0, 255, (1, img_size, img_size, 3)).astype("float32")
        for _ in range(10):                      # pemanasan
            model(x, training=False)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model(x, training=False)
        return (time.perf_counter() - t0) / n_runs * 1000.0


# ----------------------------------------------------------------------
# 3. Gambar untuk jurnal
# ----------------------------------------------------------------------
def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(title)
    thr = cm.max() / 2
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_curves(hist, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(hist["epoch"], hist["loss"], label="train")
    axes[0].plot(hist["epoch"], hist["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(hist["epoch"], hist["accuracy"], label="train")
    axes[1].plot(hist["epoch"], hist["val_accuracy"], label="val")
    axes[1].set_title("Akurasi"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------
# 4. Satu kali training + evaluasi
# ----------------------------------------------------------------------
def train_one(variant, data_root, force):
    name = f"cnn_scratch_{variant}"
    model_path = MODELS_DIR / f"{name}.keras"
    metrics_path = RESULTS_DIR / f"{name}_metrics.json"
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    if metrics_path.exists() and not force:
        raise SystemExit(
            f"{metrics_path.name} sudah ada. testing_set hanya boleh dipakai "
            f"sekali untuk evaluasi final. Pakai --force HANYA jika training "
            f"sebelumnya gagal/bug, bukan untuk mencari hasil yang lebih bagus.")

    print(f"\n{'=' * 60}\nMODEL: {name}\n{'=' * 60}")
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    train_ds, val_ds, test_ds = get_datasets(
        IMG_SIZE, BATCH_SIZE, data_root=data_root, cache=True)

    model = build_model(IMG_SIZE, augment=(variant == "aug"), name=name)
    model.summary()
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss="sparse_categorical_crossentropy",   # label berupa integer
        metrics=["accuracy"])

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=MAX_EPOCHS,
        callbacks=make_callbacks(model_path), verbose=2)

    # --- riwayat training ---
    hist = pd.DataFrame(history.history)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    hist.to_csv(RESULTS_DIR / f"{name}_history.csv", index=False)
    best_epoch = int(hist["val_loss"].idxmin()) + 1
    print(f"Epoch terbaik (val_loss terendah): {best_epoch} dari {len(hist)}")

    # --- evaluasi final pada testing_set (SEKALI) ---
    best_model = keras.models.load_model(model_path)
    y_true, y_pred = evaluate_on_test(best_model, test_ds)
    labels = list(range(len(CLASSES)))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "model_name": name,
        "input_size": IMG_SIZE,
        "params": int(best_model.count_params()),
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
        "inference_ms": round(measure_inference_ms(model_path, IMG_SIZE), 2),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "per_class": {
            cls: {"precision": float(prec[i]), "recall": float(rec[i]),
                  "f1": float(f1[i])}
            for i, cls in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    plot_confusion(cm, f"Confusion matrix - {name}",
                   RESULTS_DIR / f"{name}_confusion_matrix.png")
    plot_curves(hist, name, RESULTS_DIR / f"{name}_curves.png")

    print(f"\nHASIL TEST {name}: accuracy={metrics['accuracy']:.4f}  "
          f"macro_f1={metrics['macro_f1']:.4f}  params={metrics['params']:,}  "
          f"size={metrics['size_mb']} MB  inferensi={metrics['inference_ms']} ms (CPU)")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3))
    print("Confusion matrix:\n", cm)


def main():
    ap = argparse.ArgumentParser(description="Latih CNN dari nol (Anggota A).")
    ap.add_argument("--variant", choices=["noaug", "aug", "both"], default="both")
    ap.add_argument("--data_root", default=None,
                    help="folder dataset (default: env FACE_DATA_ROOT)")
    ap.add_argument("--force", action="store_true",
                    help="timpa hasil lama (lihat peringatan di kode)")
    args = ap.parse_args()

    variants = ["noaug", "aug"] if args.variant == "both" else [args.variant]
    for v in variants:
        train_one(v, args.data_root, args.force)


if __name__ == "__main__":
    main()
