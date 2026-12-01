# Face Shape Classification using Convolutional Neural Network (CNN)

Proyek klasifikasi bentuk wajah (Heart, Oblong, Oval, Round, Square) menggunakan arsitektur deep learning Convolutional Neural Network (CNN) dan deployment aplikasi interaktif berbasis web (Flask).

---

## Tim Pengembang

| No | Nama Anggota | NIM | GitHub Username | Peran / Tanggung Jawab |
|---|---|---|---|---|
| 1 | Fikri Zaini | 224443031 | [@fkrizain-hub](https://github.com/fkrizain-hub) | Pemilik Repo / Lead Researcher & Modeler |
| 2 | Muhamad Ariyq Naufal Rafif | 224443035 | @ryqflll | Data Pipeline & Eksperimen Arsitektur |
| 3 | Muhammad Kaisar Wibawa Utama | 224443037 | `@username-c` | Evaluasi Metrik & Deployment Flask |

---

## Struktur Direktori

```text
face-shape-cnn/
├── README.md           # Deskripsi proyek, cara menjalankan, tabel anggota
├── CONTRIBUTING.md     # Panduan kontribusi, aturan branch, commit, dan PR
├── requirements.txt    # Daftar dependensi pustaka Python
├── .gitignore          # Daftar berkas/direktori yang diabaikan oleh Git
├── data/               # Direktori dataset lokal (TIDAK di-commit, ada di Google Drive)
├── notebooks/          # Jupyter Notebook untuk eksperimen & exploratory data analysis
├── src/                # Modul kode sumber utama
│   ├── config.py       # Kontrak bersama (path, hiperparameter, label kelas)
│   ├── data_pipeline.py# Modul pemuatan data dan augmentasi citra
│   └── evaluate.py     # Modul evaluasi performa model dan visualisasi
├── models/             # Artefak model terlatih (.keras / .tflite)
├── results/            # Hasil evaluasi (metrics JSON, confusion matrix, loss plot)
├── app/                # Aplikasi web Flask
│   ├── app.py          # Skrip backend Flask
│   ├── static/         # Aset statis (CSS, JS, gambar)
│   └── templates/      # Template halaman HTML (Jinja2)
└── docs/               # Laporan, draf jurnal, dan presentasi proyek
```

---

## Cara Menjalankan

### 1. Kloning Repositori
```bash
git clone https://github.com/fkrizain-hub/face-shape-cnn.git
cd face-shape-cnn
```

### 2. Membuat Virtual Environment (Opsional namun Disarankan)
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Menginstal Dependensi
```bash
pip install -r requirements.txt
```

### 4. Menyiapkan Dataset
1. Unduh dataset dari Google Drive bersama yang dibagikan oleh tim.
2. Ekstrak dataset ke dalam folder `data/` dengan struktur:
   ```text
   data/
   ├── Heart/
   ├── Oblong/
   ├── Oval/
   ├── Round/
   └── Square/
   ```

### 5. Menjalankan Aplikasi Web Flask
```bash
python app/app.py
```
Akses antarmuka web di peramban pada alamat `http://127.0.0.1:5000`.

---

## Kontrak Konfigurasi Bersama
Semua anggota tim wajib merujuk ke [src/config.py](file:///d:/Semester5/Teori/AI/face-shape-cnn/src/config.py) untuk memastikan standardisasi:
- Ukuran Citra: `224 x 224 x 3`
- Batch Size: `32`
- Label Kelas: `Heart`, `Oblong`, `Oval`, `Round`, `Square`
- Random Seed: `42`
