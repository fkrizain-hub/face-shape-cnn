"""
src/evaluate.py  --  milik Anggota B

Fungsi utama:
    evaluate(model_path, test_ds, nama)

Menghasilkan (sesuai KONTRAK BERSAMA):
    results/<nama>_metrics.json   kunci: model_name, input_size, params, size_mb,
                                  inference_ms, accuracy, macro_f1,
                                  per_class (precision/recall/f1), confusion_matrix
    results/<nama>_cm.png         gambar confusion matrix

PERINGATAN: test_ds hanya boleh dipakai SEKALI di akhir untuk tiap model.

Pakai dari CLI (jalankan dari root repo):
    python -m src.evaluate --model models/cnn_scratch_noaug.keras \
        --name cnn_scratch_noaug --data_root /content/data
"""
import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # tanpa layar, aman di Colab/server
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.config import RESULTS_DIR
from src.data_pipeline import CLASSES

N_WARMUP = 10     # prediksi pemanasan (tidak dihitung)
N_TIMED = 100     # prediksi yang dirata-ratakan


def get_input_size(model_path):
    """Ambil sisi gambar masukan (mis. 128 / 224) dari model."""
    model = tf.keras.models.load_model(model_path, compile=False)
    return int(model.input_shape[1])


def _collect_predictions(model, test_ds):
    """Jalankan model pada seluruh test_ds -> (label asli, label prediksi)."""
    y_true, y_pred = [], []
    for x, y in test_ds:
        probs = model(x, training=False).numpy()
        y_pred.append(np.argmax(probs, axis=1))
        y_true.append(y.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def _measure_inference_ms(model_path, test_ds):
    """Rata-rata waktu prediksi SATU citra di CPU (ms),
    setelah N_WARMUP pemanasan, dirata-ratakan N_TIMED kali.

    Model dimuat ULANG di dalam tf.device("/CPU:0") agar bobotnya benar-benar
    berada di CPU. (Memaksa model yang sudah di GPU lewat tf.device bisa
    menyebabkan error 'resource located in device GPU from device CPU'.)"""
    x, _ = next(iter(test_ds))
    one = x[:1].numpy()
    with tf.device("/CPU:0"):
        cpu_model = tf.keras.models.load_model(model_path, compile=False)
        for _ in range(N_WARMUP):
            cpu_model.predict(one, verbose=0)
        t0 = time.perf_counter()
        for _ in range(N_TIMED):
            cpu_model.predict(one, verbose=0)
        t1 = time.perf_counter()
    return (t1 - t0) / N_TIMED * 1000.0


def _save_cm_png(cm, nama, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(f"Confusion matrix: {nama}")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(model_path, test_ds, nama, results_dir=RESULTS_DIR):
    """Evaluasi satu model, simpan metrics JSON + gambar CM, kembalikan dict."""
    model_path = Path(model_path)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(model_path, compile=False)
    input_size = int(model.input_shape[1])

    y_true, y_pred = _collect_predictions(model, test_ds)
    labels = list(range(len(CLASSES)))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels,
                              average="macro", zero_division=0))
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "model_name": nama,
        "input_size": input_size,
        "params": int(model.count_params()),
        "size_mb": round(os.path.getsize(model_path) / (1024 * 1024), 3),
        "inference_ms": round(_measure_inference_ms(model_path, test_ds), 2),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": {
            cls: {"precision": round(float(p[i]), 4),
                  "recall": round(float(r[i]), 4),
                  "f1": round(float(f1[i]), 4)}
            for i, cls in enumerate(CLASSES)
        },
        "confusion_matrix": cm.tolist(),
    }

    json_path = results_dir / f"{nama}_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    _save_cm_png(cm, nama, results_dir / f"{nama}_cm.png")

    print(f"[{nama}] akurasi={acc:.4f}  macro-F1={macro_f1:.4f}  "
          f"params={metrics['params']:,}  ukuran={metrics['size_mb']} MB  "
          f"inferensi={metrics['inference_ms']} ms")
    print(f"Tersimpan: {json_path}")
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Evaluasi model pada testing_set.")
    ap.add_argument("--model", required=True, help="path file .keras")
    ap.add_argument("--name", required=True, help="nama model, mis. mobilenetv2_finetune")
    ap.add_argument("--data_root", default=os.environ.get("FACE_DATA_ROOT", "data/raw"))
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    from src.data_pipeline import get_datasets
    size = get_input_size(args.model)
    _, _, test_ds = get_datasets(size, args.batch_size, data_root=args.data_root)
    evaluate(args.model, test_ds, args.name)


if __name__ == "__main__":
    main()