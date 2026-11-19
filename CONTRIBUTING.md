# Panduan Kontribusi Proyek Face Shape CNN

Selamat datang di proyek **Face Shape CNN**! Dokumen ini memuat aturan bersama terkait alur kerja Git, percabangan (branching), penamaan commit, dan Pull Request (PR) agar kolaborasi tim berjalan rapi dan terstruktur.

---

## 1. Aturan Percabangan (Branching)

> **PENTING:** Dilarang melakukan push langsung (`direct push`) ke branch `main`.

Semua perubahan kode atau eksperimen harus dikerjakan pada branch terpisah dan digabungkan ke `main` melalui **Pull Request (PR)**.

### Konvensi Penamaan Branch
Format: `<tipe>/<deskripsi-singkat>`

Contoh:
- `feat/data-augmentation` : Menambahkan fitur pipeline augmentasi data
- `feat/flask-ui` : Membangun antarmuka web Flask
- `exp/mobilenetv2` : Eksperimen transfer learning MobileNetV2
- `exp/custom-cnn` : Eksperimen arsitektur baseline CNN
- `fix/config-paths` : Memperbaiki path pada file konfigurasi
- `docs/update-readme` : Memperbarui dokumentasi proyek

---

## 2. Standar Pesan Commit (Conventional Commits)

Format: `<tipe>: <deskripsi ringkas dalam bentuk imperatif>`

Tipe yang diperbolehkan:
- `feat`: Penambahan fitur baru (misal: pipeline baru, arsitektur model baru)
- `fix`: Perbaikan bug atau eror
- `exp`: Kode eksperimen notebook atau tuning hiperparameter
- `chore`: Perubahan konfigurasi, dependensi, atau struktur folder
- `docs`: Perubahan atau penambahan dokumentasi (README, draf jurnal)
- `refactor`: Refaktorisasi kode tanpa mengubah fungsionalitas

Contoh commit:
```bash
git commit -m "feat: tambahkan fungsi augmentasi citra di data_pipeline"
git commit -m "exp: implementasi baseline cnn 3 layer konvolusi"
git commit -m "chore: perbarui requirements.txt"
```

---

## 3. Alur Kerja Pull Request (PR)

1. Pastikan branch lokal Anda sinkron dengan `main` terbaru:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b <nama-branch-anda>
   ```
2. Kerjakan kode dan lakukan commit secara berkala.
3. Push branch ke GitHub remote:
   ```bash
   git push origin <nama-branch-anda>
   ```
4. Buka repositori di GitHub, lalu buat **New Pull Request** menuju branch `main`.
5. Jelaskan perubahan yang dilakukan pada deskripsi PR.
6. Minta minimal **1 anggota tim** untuk mereview dan memberikan *Approval*.
7. Setelah disetujui, lakukan **Merge** (disarankan *Squash and Merge* atau *Rebase* sesuai kesepakatan).

---

## 4. Manajemen Dataset & File Berukuran Besar

- **Dataset TIDAK boleh di-commit ke Git!** Letakkan dataset di Google Drive bersama.
- File model `.keras` atau `.tflite` berukuran kecil (di bawah 50 MB) diperbolehkan di-commit ke folder `models/`. File di atas 100 MB akan ditolak otomatis oleh GitHub.
- Pastikan file `.env` atau kredensial rahasia tidak pernah di-commit.
