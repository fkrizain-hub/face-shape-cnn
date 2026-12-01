"""
app/model_loader.py
Pemindaian berkas models/*.keras, validasi whitelist nama model,
lazy loading, dan LRU cache maksimal 2 model di memori.
"""

from collections import OrderedDict
import json
from pathlib import Path
import threading

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MAX_CACHED_MODELS = 2
LOW_CONFIDENCE_THRESHOLD = 0.5

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: OrderedDict[str, tuple[object, int]] = OrderedDict()


def _get_whitelist(models_dir: Path = MODELS_DIR) -> dict[str, Path]:
    """Kembalikan peta {nama_model: path_absolut} khusus berkas *.keras."""
    directory = Path(models_dir)
    if not directory.is_dir():
        return {}
    return {
        path.stem: path.resolve()
        for path in sorted(directory.glob("*.keras"))
        if path.is_file()
    }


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
    """Pindai models/*.keras dan kembalikan daftar metadata untuk dropdown UI."""
    whitelist = _get_whitelist(models_dir)
    items = []
    for model_id, path in whitelist.items():
        meta = _read_model_meta(model_id, results_dir)
        items.append({
            "id": model_id,
            "filename": path.name,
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

    # Impor TensorFlow secara lazy agar startup Flask cepat jika model belum dipakai.
    import tensorflow as tf

    loaded_model = tf.keras.models.load_model(model_path, compile=False)
    input_size = int(loaded_model.input_shape[1])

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

    from src.data_pipeline import CLASSES, preprocess_bytes

    batch = preprocess_bytes(raw_bytes, input_size)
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
