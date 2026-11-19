"""
app/app.py
Aplikasi Web Flask untuk inferensi model klasifikasi bentuk wajah (Face Shape CNN).
"""

from flask import Flask, render_template, request, jsonify
import sys
from pathlib import Path

# Menambahkan root project ke sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.config import CLASSES, IMG_SIZE

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Placeholder: Inferensi model dari input gambar pengguna
    return jsonify({"status": "success", "message": "Prediction endpoint ready"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
