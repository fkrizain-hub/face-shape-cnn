"""
app/app.py
Aplikasi Web Flask untuk inferensi model klasifikasi bentuk wajah (Face Shape CNN).
"""

from flask import Flask, render_template, request, jsonify, send_from_directory, abort
import sys
from pathlib import Path

# Menambahkan root project ke sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.config import CLASSES, IMG_SIZE

try:
    from about_model import load_all_metrics, RESULTS_DIR      # python app/app.py
    from model_loader import predict_image, scan_models
except ImportError:
    from app.about_model import load_all_metrics, RESULTS_DIR  # WSGI / flask --app app.app
    from app.model_loader import predict_image, scan_models

MAX_IMAGE_BYTES = 5 * 1024 * 1024

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html", models=scan_models())


@app.route("/tentang-model")
def about():
    models, _ = load_all_metrics()       # membaca results/*_metrics.json
    return render_template("about.html", models=models)


@app.route("/panduan")
def guide():
    return render_template("guide.html")


@app.route("/hasil/<path:filename>")
def result_file(filename):
    if not filename.lower().endswith(".png"):
        abort(404)
    return send_from_directory(RESULTS_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    image_file = request.files.get("image")
    if not image_file:
        return jsonify(error="format", message="Tidak ada gambar yang diunggah."), 400

    raw_bytes = image_file.read()
    if not raw_bytes:
        return jsonify(error="format", message="Berkas gambar kosong."), 400
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        return jsonify(error="size", message="File terlalu besar. Maksimal 5 MB."), 400

    model_name = (request.form.get("model") or "").strip()
    if not model_name:
        available = scan_models()
        if not available:
            return jsonify(error="model", message="Belum ada model .tflite atau .keras di folder models/."), 400
        model_name = available[0]["id"]

    try:
        result = predict_image(raw_bytes, model_name)
    except KeyError:
        return jsonify(error="model", message="Model yang dipilih tidak ditemukan."), 400
    except RuntimeError as exc:
        return jsonify(error="server", message=str(exc)), 500
    except (ValueError, OSError):
        return jsonify(error="format", message="Gambar tidak dapat dibaca. Gunakan JPG atau PNG yang valid."), 400

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
