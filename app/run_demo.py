"""Menjalankan antarmuka secara lokal (letakkan di folder app/).
    pip install flask
    python app/run_demo.py        # dari ROOT repo
Buka http://127.0.0.1:5000  (kamera hanya jalan di localhost/HTTPS).
Halaman Tentang Model membaca results/*_metrics.json dan PNG di results/."""
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

try:                                   # dijalankan sebagai: python app/run_demo.py
    from about_model import RESULTS_DIR, load_all_metrics
except ImportError:
    try:                               # dijalankan sebagai package
        from app.about_model import RESULTS_DIR, load_all_metrics
    except ImportError:                # about_model.py belum ada -> data contoh
        load_all_metrics = None
        RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/tentang-model")
def about():
    models = load_all_metrics()[0] if load_all_metrics else None
    return render_template("about.html", models=models)


@app.route("/panduan")
def guide():
    return render_template("guide.html")


@app.route("/hasil/<path:filename>")   # menyajikan PNG dari results/
def result_file(filename):
    if not filename.lower().endswith(".png"):
        abort(404)
    return send_from_directory(RESULTS_DIR, filename)


@app.route("/predict", methods=["POST"])   # respons palsu; ganti dengan model asli
def predict():
    if not request.files.get("image"):
        return jsonify(error="no_image", message="Tidak ada gambar."), 400
    return jsonify(label="Oval", confidence=0.87, low_confidence=False,
                   probs={"Oval": .87, "Round": .05, "Oblong": .04, "Heart": .03, "Square": .01})


if __name__ == "__main__":
    app.run(debug=True)