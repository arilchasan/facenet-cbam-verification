---
title: Verifikasi Wajah Dokumen vs Swafoto
emoji: 🪪
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Verifikasi Wajah Dokumen Identitas vs Swafoto (FaceNet + CBAM + Cosine)

Prototipe web untuk verifikasi wajah 1:1, yaitu membandingkan foto wajah pada **dokumen identitas** (KTP, ijazah, SIM, dll.) dengan **swafoto** pengguna. Aplikasi menjalankan dua model sekaligus agar hasilnya bisa dibandingkan:

| Di aplikasi | Di naskah | Arsitektur | Metrik | Threshold default |
|---|---|---|---|---|
| **Model 1** | **M4** (usulan) | FaceNet hingga Mixed_7a + CBAM, embedding 128-d (L2) | Jarak Cosine | 0,64 |
| **Model 2** | **M1** (pembanding) | FaceNet standar, embedding 512-d | Jarak Euclidean | 1,00 |

Pasangan foto dinyatakan **cocok** jika jaraknya **di bawah** threshold.

---

## Fitur

- Upload atau ambil foto dokumen dan swafoto langsung dari kamera HP.
- Deteksi dan crop wajah otomatis dengan **MTCNN** (margin 5%), lalu diubah ke 160 × 160 piksel.
- Skenario degradasi sintetis pada foto dokumen: Normal, Gaussian Blur, Salt & Pepper 0,03, dan Salt & Pepper 0,05.
- Threshold tiap model bisa diatur dari antarmuka.
- Menampilkan hasil crop wajah, jarak, skor kemiripan, keputusan, dan latensi untuk kedua model.
- Log semua pengujian dan **ekspor ke CSV**.

---

## Struktur Folder

```
ktp-face-verification/
├── app/
│   ├── main.py            # Server FastAPI & endpoint /api/verify
│   ├── model_loader.py    # Arsitektur model, MTCNN, degradasi, verifikasi
│   └── static/
│       └── index.html     # Antarmuka web
├── weights/
│   ├── model1_facenet_cbam_cosine.weights.h5     # ±57 MB
│   └── model2_facenet_std_euclidean.weights.h5   # ±95 MB
├── requirements.txt
├── Dockerfile         # Untuk deploy ke Hugging Face Spaces
├── jalankan.bat           # Shortcut menjalankan server di Windows
└── README.md
```

---

## Persyaratan

- **Python 3.11 – 3.12** (NumPy 2.4 butuh ≥ 3.11; TensorFlow belum mendukung 3.13).
- RAM minimal ±4 GB, karena dua model dimuat sekaligus.
- Koneksi internet saat **pertama kali** dijalankan. `keras-facenet` akan mengunduh bobot FaceNet pre-trained (±90 MB) ke folder `~/.keras-facenet`.

---

## Instalasi

```bash
# 1. Clone repositori
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>

# 2. (Disarankan) buat virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. Pasang dependensi
pip install -r requirements.txt
```

---

## Menjalankan Aplikasi

**Windows:** klik dua kali `jalankan.bat`, atau jalankan:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Tunggu sampai muncul `Application startup complete`. Pemuatan model butuh beberapa puluh detik. Setelah itu buka browser:

> **http://localhost:8000**

> ⚠️ Jangan membuka `http://0.0.0.0:8000`. Alamat itu hanya alamat untuk *mendengarkan* koneksi dan tidak bisa dibuka di browser Windows.

**Akses dari HP (satu jaringan WiFi):** jalankan dengan `--host 0.0.0.0`, lalu buka `http://<IP-laptop>:8000` di HP. IP laptop bisa dilihat dengan `ipconfig`. Izinkan Python di Windows Firewall bila diminta.

Tekan `Ctrl + C` di terminal untuk menghentikan server.

---

## Cara Menggunakan

1. **Upload foto dokumen.** Klik **Pilih / Ambil Foto Dokumen**. Pastikan wajah pada dokumen terlihat jelas, tidak silau, dan tidak terpotong.
2. **Upload swafoto.** Klik **Pilih / Ambil Foto Selfie**. Gunakan foto wajah menghadap depan dengan cahaya cukup.
3. **Pilih skenario degradasi** (opsional). Pilih *Normal* untuk kondisi asli. Pilih *Blur* atau *Salt & Pepper* untuk menguji ketahanan model terhadap foto dokumen yang rusak. Degradasi hanya dikenakan pada foto dokumen.
4. **Atur threshold** (opsional). Default: Model 1 = **0,64**, Model 2 = **1,00**.
5. **Klik Proses Verifikasi (Model 1 & 2)** dan tunggu hasilnya.
6. **Baca hasil:**
   - **Hasil crop wajah** (160 × 160) dari dokumen dan swafoto, untuk memastikan wajah yang terdeteksi sudah benar.
   - **Jarak**: semakin kecil, semakin mirip.
   - **Selisih threshold**: positif berarti di bawah threshold (cocok), negatif berarti di atas threshold (tidak cocok).
   - **Keputusan** (Diterima / Ditolak) dan **latensi** inferensi tiap model.
7. **Ekspor CSV.** Setiap pengujian masuk ke tabel log. Klik **Unduh Log Pengujian (.CSV)** untuk mengunduh `hasil_pengujian_model1_vs_model2.csv`.

### Tips agar hasil akurat

- Foto dokumen sebaiknya diambil tegak lurus, tidak miring, dan tanpa pantulan cahaya pada laminasi kartu.
- Jika muncul error *wajah tidak terdeteksi*, dekatkan kamera ke area foto pada dokumen atau gunakan foto beresolusi lebih tinggi.
- Threshold default mengikuti eksperimen dataset LFW (Cosine 0,64 untuk Model 1, Euclidean 1,00 untuk Model 2). Pada uji fungsional dengan foto KTP, threshold 0,64 tetap tepat untuk Model 1, sedangkan 1,00 terlalu ketat untuk Model 2 (hampir semua pasangan orang yang sama ditolak). Untuk penerapan nyata, threshold kedua model tetap perlu **dikalibrasi ulang** dengan data dari kondisi sebenarnya.

---

## API

Selain lewat antarmuka web, verifikasi bisa dipanggil langsung:

```
POST /api/verify   (multipart/form-data)
```

| Field | Tipe | Default | Keterangan |
|---|---|---|---|
| `ktp_file` | file | wajib | Foto dokumen identitas |
| `selfie_file` | file | wajib | Swafoto |
| `degradation_mode` | string | `normal` | `normal`, `blur`, `sp_003`, `sp_005` |
| `threshold_m1` | float | `0.64` | Threshold Model 1 (Cosine) |
| `threshold_m2` | float | `1.0` | Threshold Model 2 (Euclidean) |

Contoh:

```bash
curl -X POST http://localhost:8000/api/verify \
  -F "ktp_file=@ktp.jpg" \
  -F "selfie_file=@selfie.jpg" \
  -F "degradation_mode=normal"
```

Dokumentasi interaktif (Swagger) tersedia di **http://localhost:8000/docs**.

---

## Troubleshooting

| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError` | Jalankan `pip install -r requirements.txt` di environment yang aktif. |
| `File '...weights.h5' tidak ditemukan` | Pastikan kedua file bobot ada di folder `weights/`. |
| `address already in use` | Port 8000 sedang dipakai. Tutup server lama atau ganti ke `--port 8001`. |
| Browser tidak bisa membuka halaman | Gunakan `http://localhost:8000`, bukan `0.0.0.0`. |
| Error saat memuat bobot model | Pastikan versi library sama persis dengan `requirements.txt` (TensorFlow 2.21, Keras 3.15). |
| Startup lama sekali pertama kali | Normal. Bobot FaceNet sedang diunduh (±90 MB). |

---

## Deploy ke Hugging Face Spaces

Aplikasi ini **tidak bisa** di-deploy ke Vercel karena ukuran TensorFlow (±1,5 GB) melebihi batas fungsi serverless. Gunakan **Hugging Face Spaces** (gratis, CPU 2 vCPU, RAM 16 GB):

1. Buat akun di [huggingface.co](https://huggingface.co), lalu klik **New Space**.
2. Isi nama Space, pilih **SDK: Docker** (template *Blank*), hardware **CPU basic (free)**, dan visibilitas **Public** atau **Private**.
3. Upload file project ke Space, lewat salah satu cara:
   - **Web:** tab *Files* → *Add file* → *Upload files*. Upload `Dockerfile`, `README.md`, `requirements.txt`, `.dockerignore`, folder `app/`, dan folder `weights/`.
   - **Git:**
     ```bash
     git lfs install
     git clone https://huggingface.co/spaces/<username>/<nama-space>
     # salin isi project ke folder hasil clone, lalu:
     git add .
     git commit -m "Deploy aplikasi"
     git push
     ```
     Saat diminta password, gunakan **Access Token** (Settings → Access Tokens, izin *write*), bukan password akun.
4. Tunggu proses build di tab **Logs** (±10–15 menit untuk pertama kali, karena memasang TensorFlow).
5. Setelah status **Running**, aplikasi bisa dibuka di `https://<username>-<nama-space>.hf.space`.

> Space gratis akan *tidur* setelah ±48 jam tanpa pengunjung dan otomatis bangun lagi saat dibuka (butuh ±1–2 menit).

---

## Privasi Data

Aplikasi ini memproses **data biometrik**. Foto hanya diproses di memori server dan **tidak disimpan**. Jika menguji dengan foto dokumen asli:

- Gunakan hanya foto milik sendiri atau foto orang yang sudah memberi persetujuan.
- Tutup NIK dan data pribadi lain pada dokumen sebelum difoto.
- **Jangan meng-commit foto KTP/swafoto ke repositori.** Folder data uji sudah dimasukkan ke `.gitignore`.

---

## Dataset & Lisensi

Model dilatih dengan dataset publik **Labeled Faces in the Wild (LFW)** (Huang et al., 2007), versi *deep-funneled*, yang diunduh dari Kaggle:

> **https://www.kaggle.com/datasets/jessicali9530/lfw-dataset**

Hanya identitas dengan minimal dua foto yang digunakan (1.680 identitas). Backbone menggunakan bobot FaceNet pre-trained dari [`keras-facenet`](https://github.com/nyoki-mtl/keras-facenet).
