"""
app/model_loader.py
Pemindaian berkas models/*.tflite dan models/*.keras, validasi whitelist nama model,
preprocessing ringan berbasis Pillow/NumPy (tanpa TensorFlow), lazy loading,
dan LRU cache maksimal 2 model di memori.
"""

from collections import OrderedDict
import io
import json
import os
from pathlib import Path
import tempfile
import threading

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import CLASSES

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MAX_CACHED_MODELS = 2
LOW_CONFIDENCE_THRESHOLD = 0.5

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: OrderedDict[str, tuple[object, int]] = OrderedDict()


class _TFLiteRunner:
    """Pembungkus thread-safe untuk TFLite Interpreter agar antarmukanya seragam."""

    def __init__(self, model_path: Path):
        Interpreter = _import_tflite_interpreter()
        self._interpreter = Interpreter(model_path=str(model_path))
        self._interpreter.allocate_tensors()
        in_detail = self._interpreter.get_input_details()[0]
        out_detail = self._interpreter.get_output_details()[0]
        self._in_index = in_detail["index"]
        self._out_index = out_detail["index"]
        self.input_size = int(in_detail["shape"][1])
        self._lock = threading.Lock()

    def predict_probs(self, batch: np.ndarray) -> np.ndarray:
        """Jalankan inferensi 1 gambar float32 (1, H, W, 3) -> vektor probabilitas (5,)."""
        with self._lock:
            self._interpreter.set_tensor(self._in_index, batch)
            self._interpreter.invoke()
            return self._interpreter.get_tensor(self._out_index)[0].copy()


def _import_tf():
    """Impor TensorFlow dengan fallback KERAS_HOME bila ~/.keras tidak dapat diakses."""
    if "KERAS_HOME" not in os.environ:
        default_keras = Path.home() / ".keras"
        try:
            probe = default_keras / "keras.json"
            if probe.exists():
                probe.read_bytes()
        except OSError:
            os.environ["KERAS_HOME"] = str(Path(tempfile.gettempdir()) / "keras_cache")
    import tensorflow as tf  # type: ignore
    return tf


def _import_tflite_interpreter():
    """Muat Interpreter TFLite ringan (ai_edge_litert / tflite_runtime), fallback ke TF."""
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore
        return Interpreter
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore
        return Interpreter
    except ImportError:
        pass
    try:
        return _import_tf().lite.Interpreter
    except ImportError as exc:
        raise RuntimeError(
            "Runtime TFLite tidak ditemukan. Pasang tflite-runtime atau ai-edge-litert."
        ) from exc


def preprocess_bytes(raw_bytes: bytes, img_size: int) -> np.ndarray:
    """bytes -> orientasi EXIF benar -> RGB -> center-crop persegi -> resize -> float32 0-255."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if w <= 0 or h <= 0:
                raise ValueError("Dimensi gambar tidak valid.")
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            im = im.crop((left, top, left + side, top + side))
            im = im.resize((img_size, img_size), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.float32)
    except UnidentifiedImageError as exc:
        raise ValueError("Berkas bukan gambar JPG/PNG yang valid.") from exc
    return arr[None, ...]


def _get_whitelist(models_dir: Path = MODELS_DIR) -> dict[str, Path]:
    """Kembalikan peta {nama_model: path_absolut}. Jika ada .tflite dan .keras, pilih .tflite."""
    directory = Path(models_dir)
    if not directory.is_dir():
        return {}
    whitelist: dict[str, Path] = {}
    for pattern in ("*.keras", "*.tflite"):
        for path in sorted(directory.glob(pattern)):
            if path.is_file():
                whitelist[path.stem] = path.resolve()
    return dict(sorted(whitelist.items()))


def _read_model_meta(model_id: str, results_dir: Path = RESULTS_DIR) -> dict:
    """Ambil ringkasan metrik opsional dari results/<model_id>_metrics.json."""
    metrics_path = Path(results_dir) / f"{model_id}_metrics.json"
    if not metrics_path.is_file():
        return {}
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}

    meta = {}
    if isinstance(data.get("macro_f1"), (int, float)):
        meta["macro_f1"] = float(data["macro_f1"])
        meta["f1_pct"] = round(meta["macro_f1"] * 100, 1)
    if isinstance(data.get("accuracy"), (int, float)):
        meta["acc_pct"] = round(float(data["accuracy"]) * 100, 1)
    if isinstance(data.get("input_size"), int):
        meta["input_size"] = data["input_size"]
    return meta


def scan_models(
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> list[dict]:
    """Pindai models/*.tflite dan models/*.keras lalu kembalikan metadata untuk dropdown UI."""
    whitelist = _get_whitelist(models_dir)
    items = []
    for model_id, path in whitelist.items():
        meta = _read_model_meta(model_id, results_dir)
        items.append({
            "id": model_id,
            "filename": path.name,
            "format": path.suffix.lstrip("."),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "macro_f1": meta.get("macro_f1", -1.0),
            "f1_pct": meta.get("f1_pct"),
            "acc_pct": meta.get("acc_pct"),
            "input_size": meta.get("input_size"),
        })

    # Urutkan model dengan macro_f1 tertinggi di atas, sisanya alfabetis.
    items.sort(key=lambda item: (-item["macro_f1"], item["id"]))
    return items


def get_cached_model_names() -> list[str]:
    """Daftar nama model yang sedang tersimpan di memori (urutan LRU -> MRU)."""
    with _CACHE_LOCK:
        return list(_MODEL_CACHE.keys())


def clear_model_cache() -> None:
    """Kosongkan cache model di memori (berguna untuk pengujian)."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _load_model_artifact(model_path: Path) -> tuple[object, int]:
    """Muat model .tflite (tanpa TensorFlow penuh) atau .keras (fallback lokal)."""
    if model_path.suffix == ".tflite":
        runner = _TFLiteRunner(model_path)
        return runner, runner.input_size

    tf = _import_tf()
    loaded_model = tf.keras.models.load_model(model_path, compile=False)
    input_size = int(loaded_model.input_shape[1])
    return loaded_model, input_size


def get_model(model_name: str, models_dir: Path = MODELS_DIR) -> tuple[object, int]:
    """Muat model berdasarkan whitelist. Maksimal MAX_CACHED_MODELS di memori."""
    whitelist = _get_whitelist(models_dir)
    if not isinstance(model_name, str) or model_name not in whitelist:
        raise KeyError(f"Model tidak ditemukan dalam daftar: {model_name!r}")

    model_path = whitelist[model_name]

    with _CACHE_LOCK:
        if model_name in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(model_name)
            return _MODEL_CACHE[model_name]

    loaded_model, input_size = _load_model_artifact(model_path)

    with _CACHE_LOCK:
        if model_name in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(model_name)
            return _MODEL_CACHE[model_name]

        while len(_MODEL_CACHE) >= MAX_CACHED_MODELS:
            _MODEL_CACHE.popitem(last=False)

        _MODEL_CACHE[model_name] = (loaded_model, input_size)
        return loaded_model, input_size


def predict_image(
    raw_bytes: bytes,
    model_name: str,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """Jalankan inferensi citra dengan model terpilih dan kembalikan dict hasil."""
    model, input_size = get_model(model_name, models_dir=models_dir)

    batch = preprocess_bytes(raw_bytes, input_size)
    if isinstance(model, _TFLiteRunner):
        probs_arr = model.predict_probs(batch)
    else:
        probs_arr = model(batch, training=False).numpy()[0]

    probs = {cls: float(prob) for cls, prob in zip(CLASSES, probs_arr)}
    best_idx = int(probs_arr.argmax())
    label = CLASSES[best_idx]
    confidence = float(probs_arr[best_idx])

    return {
        "model": model_name,
        "label": label,
        "confidence": confidence,
        "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
        "probs": probs,
    }
