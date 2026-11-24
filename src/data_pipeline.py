"""
src/data_pipeline.py  --  milik Anggota A (dipakai SEMUA anggota)

Tugas file ini:
  (a) memeriksa mode warna semua gambar (RGB / L / RGBA / ... / RUSAK)
  (b) mendeteksi & mengeluarkan JPEG rusak dari daftar pakai
  (c) membagi training_set -> train/val = 85/15, stratified, DETERMINISTIK
  (d) menyediakan get_datasets(img_size, batch_size) -> tf.data train/val/test

Cara pakai dari CLI (sekali saja, lalu commit hasilnya ke GitHub):
    python src/data_pipeline.py --data_root /path/ke/dataset

Cara pakai dari kode lain:
    from src.data_pipeline import get_datasets, CLASSES
    train_ds, val_ds, test_ds = get_datasets(img_size=128, batch_size=32)

PERINGATAN: test_ds hanya boleh dipakai SEKALI di akhir untuk evaluasi final.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

# ----------------------------------------------------------------------
# KONTRAK BERSAMA (jangan diubah sepihak)
# ----------------------------------------------------------------------
CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]  # urutan alfabet
SEED = 42
VAL_FRACTION = 0.15

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = REPO_ROOT / "data" / "splits"   # manifest dicommit ke GitHub
SPLITS = ("training_set", "testing_set")


# ----------------------------------------------------------------------
# 1. Mencari folder dataset
# ----------------------------------------------------------------------
def find_data_root(base):
    """Cari folder yang berisi training_set dan testing_set.
    (Dataset Kaggle kadang punya folder bersarang 'FaceShape Dataset'.)"""
    for dirpath, dirnames, _ in os.walk(str(base)):
        if "training_set" in dirnames and "testing_set" in dirnames:
            return Path(dirpath)
    raise FileNotFoundError(
        f"training_set/testing_set tidak ditemukan di bawah: {base}")


# ----------------------------------------------------------------------
# 2. Cek mode warna + deteksi file rusak
# ----------------------------------------------------------------------
def check_image(path):
    """Kembalikan mode warna PIL ('RGB','L','RGBA',...) atau 'RUSAK'.

    Dua lapis pemeriksaan:
      1) PIL: buka dan DECODE penuh (im.load()) -> file terpotong ketahuan.
      2) TensorFlow: decode dengan cara yang sama seperti saat training,
         supaya file yang lolos PIL tapi gagal di TF juga ikut tersaring.
    """
    try:
        with Image.open(path) as im:
            mode = im.mode
            im.load()
    except Exception:
        return "RUSAK"
    try:
        raw = tf.io.read_file(str(path))
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        if img.shape[0] == 0 or img.shape[1] == 0:
            return "RUSAK"
    except Exception:
        return "RUSAK"
    return mode


def scan_split(root, split):
    """Periksa semua gambar pada satu split. Hasil: list dict(path, cls, mode).
    path = RELATIF terhadap root (pakai '/'), supaya sama di semua komputer."""
    records = []
    split_dir = Path(root) / split
    found = sorted(d.name for d in split_dir.iterdir() if d.is_dir())
    if found != sorted(CLASSES):
        raise ValueError(
            f"Folder kelas di {split_dir} = {found}, "
            f"tidak cocok dengan CLASSES = {CLASSES}")
    for cls in CLASSES:
        files = sorted(
            p for p in (split_dir / cls).iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXT)
        for i, p in enumerate(files, 1):
            records.append({
                "path": p.relative_to(root).as_posix(),
                "cls": cls,
                "mode": check_image(p),
            })
            if i % 500 == 0:
                print(f"  {split}/{cls}: {i}/{len(files)} diperiksa", flush=True)
    return records


# ----------------------------------------------------------------------
# 3. Membagi train/val secara deterministik
# ----------------------------------------------------------------------
def _rank(rel_path):
    """Skor acak-tapi-tetap untuk sebuah file, dari SHA-256("SEED:path").
    Tidak bergantung versi Python/NumPy/sklearn -> hasil identik di mana saja."""
    return hashlib.sha256(f"{SEED}:{rel_path}".encode("utf-8")).hexdigest()


def split_train_val(clean_train_records):
    """Stratified: dilakukan terpisah untuk TIAP kelas.
    Urutkan file menurut skor hash, 15% pertama jadi val, sisanya train."""
    train, val = [], []
    for cls in CLASSES:
        paths = [r["path"] for r in clean_train_records if r["cls"] == cls]
        ordered = sorted(paths, key=_rank)
        n_val = round(VAL_FRACTION * len(ordered))
        val += [(p, cls) for p in ordered[:n_val]]
        train += [(p, cls) for p in ordered[n_val:]]
    return sorted(train), sorted(val)


# ----------------------------------------------------------------------
# 4. Membuat & membaca manifest (CSV)
# ----------------------------------------------------------------------
def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")  # "\n" agar sama di Windows/Linux
        w.writerow(["path", "label", "class"])
        for p, cls in rows:
            w.writerow([p, CLASSES.index(cls), cls])


def _fingerprint(split_dir):
    h = hashlib.sha256()
    for name in ("train.csv", "val.csv", "test.csv"):
        h.update((Path(split_dir) / name).read_bytes())
    return h.hexdigest()


def build_manifests(root, split_dir=SPLIT_DIR):
    """Audit dataset lalu tulis train.csv, val.csv, test.csv,
    broken_files.txt, data_audit.json ke split_dir."""
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    mode_counts, broken, clean = {}, [], {}
    for split in SPLITS:
        print(f"Memeriksa {split} ...", flush=True)
        recs = scan_split(root, split)
        mode_counts[split] = dict(Counter(r["mode"] for r in recs))
        broken += [r["path"] for r in recs if r["mode"] == "RUSAK"]
        clean[split] = [r for r in recs if r["mode"] != "RUSAK"]

    train, val = split_train_val(clean["training_set"])
    test = sorted((r["path"], r["cls"]) for r in clean["testing_set"])

    _write_csv(split_dir / "train.csv", train)
    _write_csv(split_dir / "val.csv", val)
    _write_csv(split_dir / "test.csv", test)
    (split_dir / "broken_files.txt").write_text(
        "\n".join(sorted(broken)) + ("\n" if broken else ""), encoding="utf-8")

    def per_class(rows):
        c = Counter(cls for _, cls in rows)
        return {k: c.get(k, 0) for k in CLASSES}

    audit = {
        "seed": SEED,
        "val_fraction": VAL_FRACTION,
        "classes": CLASSES,
        "mode_counts": mode_counts,
        "n_broken": len(broken),
        "broken_files": sorted(broken),
        "counts_per_class": {
            "train": per_class(train), "val": per_class(val), "test": per_class(test)},
        "totals": {"train": len(train), "val": len(val), "test": len(test)},
        "fingerprint_sha256": _fingerprint(split_dir),
    }
    (split_dir / "data_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def _load_manifest(split_dir, name):
    paths, labels = [], []
    with open(Path(split_dir) / f"{name}.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            paths.append(row["path"])
            labels.append(int(row["label"]))
    return paths, labels


# ----------------------------------------------------------------------
# 5. Preprocessing gambar (DIPAKAI JUGA OLEH APLIKASI FLASK)
# ----------------------------------------------------------------------
def _decode_and_resize(raw_bytes, img_size):
    """bytes -> RGB -> center-crop persegi -> resize -> float32 0-255.
    Normalisasi (/255, dsb.) TIDAK dilakukan di sini, tapi di dalam model."""
    img = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    s = tf.minimum(h, w)
    img = tf.image.crop_to_bounding_box(img, (h - s) // 2, (w - s) // 2, s, s)
    img = tf.image.resize(img, [img_size, img_size], method="bilinear",
                          antialias=True)
    return tf.clip_by_value(tf.cast(img, tf.float32), 0.0, 255.0)


def preprocess_bytes(raw_bytes, img_size):
    """Untuk aplikasi Flask: bytes gambar -> array (1, H, W, 3) float32 0-255."""
    return _decode_and_resize(tf.constant(raw_bytes), img_size).numpy()[None, ...]


# ----------------------------------------------------------------------
# 6. get_datasets
# ----------------------------------------------------------------------
def get_datasets(img_size, batch_size, data_root=None, split_dir=SPLIT_DIR,
                 cache=False):
    """Kembalikan (train_ds, val_ds, test_ds).

    Tiap elemen: (gambar float32 [B,img_size,img_size,3] rentang 0-255,
                  label int32 [B]  -> pakai sparse_categorical_crossentropy).
    Hanya train_ds yang di-shuffle (seed 42).
    """
    data_root = data_root or os.environ.get("FACE_DATA_ROOT", "data/raw")
    root = find_data_root(data_root)
    split_dir = Path(split_dir)
    if not (split_dir / "train.csv").exists():
        print("Manifest belum ada, membuat dulu ...")
        build_manifests(root, split_dir)

    def make(name, shuffle):
        rel, labels = _load_manifest(split_dir, name)
        paths = [str(root / p) for p in rel]
        ds = tf.data.Dataset.from_tensor_slices(
            (paths, np.array(labels, dtype=np.int32)))

        def _map(path, label):
            return _decode_and_resize(tf.io.read_file(path), img_size), label

        ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
        if cache:
            ds = ds.cache()
        if shuffle:
            ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return make("train", True), make("val", False), make("test", False)


# ----------------------------------------------------------------------
# CLI: audit + buat manifest + uji cepat
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Audit dataset & buat split.")
    ap.add_argument("--data_root",
                    default=os.environ.get("FACE_DATA_ROOT", "data/raw"),
                    help="folder yang memuat training_set & testing_set "
                         "(boleh folder induknya)")
    ap.add_argument("--split_dir", default=str(SPLIT_DIR))
    args = ap.parse_args()

    root = find_data_root(args.data_root)
    print(f"Dataset root: {root}")
    audit = build_manifests(root, args.split_dir)

    print("\n=== BUKTI MODE WARNA (hitungan per mode) ===")
    for split, counts in audit["mode_counts"].items():
        total = sum(counts.values())
        txt = "  ".join(f"{m}={n}" for m, n in sorted(counts.items()))
        print(f"{split:13s}: {txt}   (total {total})")
    print("Catatan: semua gambar non-RGB dipaksa jadi 3 kanal RGB saat dimuat.")

    print(f"\n=== FILE RUSAK: {audit['n_broken']} ===")
    for p in audit["broken_files"]:
        print("  ", p)

    print("\n=== HASIL SPLIT (per kelas) ===")
    for name, d in audit["counts_per_class"].items():
        print(f"{name:5s}: {d}  total={audit['totals'][name]}")
    print(f"\nFingerprint split (HARUS sama di semua anggota):\n  "
          f"{audit['fingerprint_sha256']}")

    print("\n=== UJI get_datasets(128, 32) ===")
    tr, va, te = get_datasets(128, 32, data_root=root, split_dir=args.split_dir)
    x, y = next(iter(tr))
    print("batch x:", x.shape, x.dtype, "min/max =",
          float(tf.reduce_min(x)), float(tf.reduce_max(x)))
    print("batch y:", y.shape, y.dtype, "contoh:", y[:8].numpy())
    print("OK.")


if __name__ == "__main__":
    main()
