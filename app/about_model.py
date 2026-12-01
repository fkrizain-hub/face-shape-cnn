"""
app/about_model.py  --  Anggota A

Halaman "Tentang Model": membaca SEMUA results/*_metrics.json lalu
menampilkan perbandingan model (akurasi, macro-F1, ukuran, kecepatan),
metrik per kelas, dan confusion matrix. Tidak butuh TensorFlow.

Cara memasang di app.py (dua baris):
    try:
        from app.about_model import bp as about_model_bp
    except ImportError:                      # jika app.py dijalankan langsung
        from about_model import bp as about_model_bp
    app.register_blueprint(about_model_bp)

Uji cepat tanpa app utama (dari ROOT repo):
    python -m app.about_model      ->  buka http://127.0.0.1:5001/tentang-model
"""
import json
from pathlib import Path

from flask import Blueprint, render_template

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
AUDIT_PATH = BASE_DIR / "data" / "splits" / "data_audit.json"

CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]
REQUIRED_KEYS = {
    "model_name", "input_size", "params", "size_mb", "inference_ms",
    "accuracy", "macro_f1", "per_class", "confusion_matrix",
}

bp = Blueprint("about_model", __name__)

# Nama PNG berbeda antar anggota; kedua pola diterima.
IMG_PATTERNS = {
    "cm": ["{n}_confusion_matrix.png", "{n}_cm.png"],
    "curve": ["{n}_curves.png", "{n}_curve.png"],
}


def _find_img(names, kind, results_dir):
    """Cari PNG yang ada di results/ untuk sebuah model. None jika tidak ada."""
    for n in names:
        for pat in IMG_PATTERNS[kind]:
            f = pat.format(n=n)
            if (Path(results_dir) / f).is_file():
                return f
    return None


def _check_and_enrich(m):
    """Validasi kontrak JSON. Kembalikan (model_siap_tampil, pesan_error)."""
    missing = REQUIRED_KEYS - set(m)
    if missing:
        return None, f"kunci hilang: {', '.join(sorted(missing))}"

    cm = m["confusion_matrix"]
    if len(cm) != len(CLASSES) or any(len(r) != len(CLASSES) for r in cm):
        return None, "confusion_matrix bukan 5x5"
    if any(c not in m["per_class"] for c in CLASSES):
        return None, "per_class tidak memuat kelima kelas"

    rows = []
    for i, row in enumerate(cm):
        total = sum(row) or 1
        rows.append({
            "label": CLASSES[i],
            "total": sum(row),
            "cells": [{"n": n, "frac": n / total, "diag": i == j}
                      for j, n in enumerate(row)],
        })
    m["cm_rows"] = rows
    m["acc_pct"] = round(m["accuracy"] * 100, 1)
    m["f1_pct"] = round(m["macro_f1"] * 100, 1)
    m["n_test"] = sum(sum(r) for r in cm)
    return m, None


def load_all_metrics(results_dir=RESULTS_DIR):
    """Baca semua *_metrics.json. Urut dari macro-F1 tertinggi.
    File yang rusak/tidak sesuai kontrak dilewati dan dicatat di warnings."""
    models, warnings = [], []
    for path in sorted(Path(results_dir).glob("*_metrics.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            warnings.append(f"{path.name}: tidak bisa dibaca ({e})")
            continue
        model, err = _check_and_enrich(raw)
        if err:
            warnings.append(f"{path.name}: {err}")
        else:
            stem = path.name.removesuffix("_metrics.json")
            names = [stem, model["model_name"]]
            model["cm_img"] = _find_img(names, "cm", results_dir)
            model["curve_img"] = _find_img(names, "curve", results_dir)
            models.append(model)
    models.sort(key=lambda x: x["macro_f1"], reverse=True)
    for i, m in enumerate(models):
        m["is_best"] = i == 0
    return models, warnings


def load_audit():
    """Info dataset (opsional) dari data/splits/data_audit.json."""
    try:
        return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


@bp.route("/tentang-model")
def about_model():
    models, warnings = load_all_metrics()
    return render_template("about_model.html", models=models,
                           warnings=warnings, classes=CLASSES,
                           audit=load_audit())


def create_demo_app():
    from flask import Flask
    return_app = Flask(__name__,
                       template_folder=str(Path(__file__).parent / "templates"))
    return_app.register_blueprint(bp)
    return return_app


if __name__ == "__main__":
    create_demo_app().run(debug=True, port=5001)