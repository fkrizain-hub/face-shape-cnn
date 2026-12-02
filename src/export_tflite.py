"""
src/export_tflite.py  --  Anggota C

Mengonversi model Keras (models/*.keras) menjadi TensorFlow Lite (models/*.tflite)
agar ukuran berkas kecil dan bisa dijalankan memakai tflite-runtime / ai-edge-litert
di server PythonAnywhere gratis (kuota disk terbatas ~512 MB).

Jalankan dari ROOT repo:
    python -m src.export_tflite                        # ekspor semua *.keras di models/
    python -m src.export_tflite --model cnn_4blok_96   # ekspor satu model tertentu
    python -m src.export_tflite --quantize float16     # opsional: kompresi bobot float16
"""
import argparse
import os
import tempfile
from pathlib import Path

# Hindari error akses ~/.keras di lingkungan terbatas tanpa mengotori repo.
REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "keras_cache"))

import numpy as np
import tensorflow as tf

MODELS_DIR = REPO_ROOT / "models"


def _load_tflite_interpreter(tflite_bytes: bytes):
    """Buat interpreter TFLite dari bytes untuk verifikasi hasil ekspor."""
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
    except ImportError:
        Interpreter = tf.lite.Interpreter
    return Interpreter(model_content=tflite_bytes)


def export_one(keras_path: Path, output_dir: Path, quantize: str = "none",
               force: bool = False) -> dict:
    """Konversi satu berkas .keras -> .tflite lalu verifikasi keluaran terhadap model asli."""
    keras_path = Path(keras_path).resolve()
    out_path = Path(output_dir) / f"{keras_path.stem}.tflite"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not force:
        keras_mb = keras_path.stat().st_size / (1024 * 1024)
        tflite_mb = out_path.stat().st_size / (1024 * 1024)
        return {
            "model": keras_path.stem,
            "status": "skipped",
            "keras_mb": round(keras_mb, 3),
            "tflite_mb": round(tflite_mb, 3),
            "max_diff": None,
            "path": out_path,
        }

    model = tf.keras.models.load_model(keras_path, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if quantize == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif quantize == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

    tflite_bytes = converter.convert()
    out_path.write_bytes(tflite_bytes)

    # Verifikasi: pastikan prediksi .tflite cocok dengan .keras pada input acak 0-255.
    img_size = int(model.input_shape[1])
    sample = np.random.RandomState(42).uniform(
        0.0, 255.0, size=(1, img_size, img_size, 3)
    ).astype(np.float32)

    keras_probs = model(sample, training=False).numpy()

    interp = _load_tflite_interpreter(tflite_bytes)
    interp.allocate_tensors()
    in_idx = interp.get_input_details()[0]["index"]
    out_idx = interp.get_output_details()[0]["index"]
    interp.set_tensor(in_idx, sample)
    interp.invoke()
    tflite_probs = interp.get_tensor(out_idx)

    max_diff = float(np.max(np.abs(keras_probs - tflite_probs)))
    keras_mb = keras_path.stat().st_size / (1024 * 1024)
    tflite_mb = out_path.stat().st_size / (1024 * 1024)

    return {
        "model": keras_path.stem,
        "status": "exported",
        "keras_mb": round(keras_mb, 3),
        "tflite_mb": round(tflite_mb, 3),
        "max_diff": max_diff,
        "path": out_path,
    }


def _resolve_targets(models_arg: list[str] | None, models_dir: Path) -> list[Path]:
    if not models_arg:
        paths = sorted(models_dir.glob("*.keras"))
        if not paths:
            raise SystemExit(f"Tidak ada berkas .keras di {models_dir}")
        return paths

    targets = []
    for item in models_arg:
        p = Path(item)
        if not p.is_file():
            candidate = models_dir / (item if item.endswith(".keras") else f"{item}.keras")
            if not candidate.is_file():
                raise SystemExit(f"Model tidak ditemukan: {item}")
            p = candidate
        targets.append(p)
    return targets


def main() -> None:
    ap = argparse.ArgumentParser(description="Ekspor model .keras ke .tflite.")
    ap.add_argument("--model", nargs="*", default=None,
                    help="nama atau path model .keras (default: semua *.keras di models/)")
    ap.add_argument("--models_dir", default=str(MODELS_DIR))
    ap.add_argument("--output_dir", default=None,
                    help="folder keluaran .tflite (default: sama dengan models_dir)")
    ap.add_argument("--quantize", choices=["none", "float16", "dynamic"], default="none",
                    help="mode kuantisasi TFLite (default: none / float32 presisi penuh)")
    ap.add_argument("--force", action="store_true",
                    help="timpa berkas .tflite yang sudah ada")
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir) if args.output_dir else models_dir
    targets = _resolve_targets(args.model, models_dir)

    print(f"Mengekspor {len(targets)} model (quantize={args.quantize})...")
    for path in targets:
        info = export_one(path, output_dir, quantize=args.quantize, force=args.force)
        if info["status"] == "skipped":
            print(f"  [SKIP] {info['model']}.tflite sudah ada ({info['tflite_mb']:.2f} MB). Pakai --force untuk menimpa.")
        else:
            ratio = (1.0 - info["tflite_mb"] / info["keras_mb"]) * 100 if info["keras_mb"] else 0.0
            print(
                f"  [OK]   {info['model']}: {info['keras_mb']:.2f} MB (.keras) -> "
                f"{info['tflite_mb']:.2f} MB (.tflite, hemat {ratio:.1f}%), "
                f"max_diff={info['max_diff']:.2e}"
            )


if __name__ == "__main__":
    main()
