# 🌱 SDG Text Classifier Dashboard

> Dashboard interaktif berbasis **Streamlit** untuk klasifikasi pernyataan keberlanjutan ke **SDG 2 (Zero Hunger)** dan **SDG 15 (Life on Land)** menggunakan Decision Tree + TF-IDF, BERT, dan DistilBERT.

<br>

**Tugas Besar — Pemrosesan Bahasa Alami**  
Tengku Rabbani Fitrah Jayakaton
Informatika · Universitas Muhammadiyah Malang

---

## 📋 Daftar Isi

- [Tentang Proyek](#tentang-proyek)
- [Halaman Dashboard](#halaman-dashboard)
- [Struktur Proyek](#struktur-proyek)
- [Dataset](#dataset)
- [Model & Hyperparameter](#model--hyperparameter)
- [Instalasi & Menjalankan](#instalasi--menjalankan)
- [Menghubungkan Hasil Notebook](#menghubungkan-hasil-notebook)

---

## Tentang Proyek

Proyek ini membangun sistem klasifikasi teks otomatis untuk mengidentifikasi apakah sebuah pernyataan keberlanjutan (*sustainability statement*) termasuk dalam:

| Label | SDG | Deskripsi |
|-------|-----|-----------|
| 🌿 **SDG 2** | Zero Hunger | Ketahanan pangan, pertanian berkelanjutan, nutrisi |
| 🌳 **SDG 15** | Life on Land | Ekosistem darat, keanekaragaman hayati, konservasi |

Tiga model dibandingkan: baseline klasik (TF-IDF + Decision Tree) vs dua model Transformer (BERT dan DistilBERT) yang di-*fine-tune* pada dataset OSDG Community Data.

---

## Halaman Dashboard

Dashboard terdiri dari **4 halaman** yang dapat diakses melalui sidebar navigasi.

---

### 🔍 Prediksi Teks — *Real-time Classification*

Halaman utama untuk melakukan klasifikasi teks secara langsung.

**Fitur:**
- Input teks bebas (*paste* dari laporan keberlanjutan, dokumen riset, dll.)
- 3 tombol **contoh teks** siap pakai (SDG 2, SDG 15, dan kasus ambigu)
- Pilih model yang digunakan: Decision Tree, BERT, atau DistilBERT
- Informasi preprocessing otomatis — jumlah kata & estimasi token
- Hasil prediksi ditampilkan beserta **confidence score** dan progress bar
- **Bar chart distribusi probabilitas** SDG 2 vs SDG 15
- Expand untuk melihat teks setelah preprocessing

```
Input teks → Preprocessing → Model Inference → Label + Probabilitas
```

---

### 📊 Hasil Evaluasi — *Per-Model Evaluation*

Halaman evaluasi performa masing-masing model pada **test set (10%)** yang tidak pernah dilihat model selama training.

**Fitur:**
- Tab terpisah untuk setiap model (Decision Tree · BERT · DistilBERT)
- **4 Metric Cards** per model:
  - Accuracy (keseluruhan)
  - F1-Score SDG 2
  - F1-Score SDG 15
  - F1-Macro (rata-rata)
- **Classification Report** — tabel Precision, Recall, F1 per kelas + Macro Avg
- **Accuracy bar** visual
- **Confusion Matrix** — heatmap interaktif dengan warna per model
- Badge 🏆 otomatis untuk model dengan F1-Macro tertinggi

---

### 📈 Training History — *Loss Curve & Epoch Detail*

Visualisasi proses fine-tuning BERT dan DistilBERT.

**Fitur:**
- **Grafik Training & Validation Loss** — BERT vs DistilBERT dalam satu plot
- **Grafik Validation Accuracy (%)** per epoch
- Tabel **detail per epoch** — Train Loss · Val Loss · Val Acc
  - Highlight otomatis pada epoch dengan val loss terbaik (badge `best`)
- Panduan membaca loss curve:
  - ✅ Kondisi ideal
  - ⚠️ Overfitting
  - 🛑 Early Stopping

> Data diambil dari `data/training.json` (export notebook) atau fallback ke mock data di `config.py`.

---

### ⚖️ Perbandingan Model — *Final Comparison*

Halaman ringkasan akhir untuk membandingkan ketiga model secara berdampingan.

**Fitur:**
- **Highlight card** model terbaik — F1-Macro + Accuracy + peningkatan vs baseline (dalam poin dan %)
- **Grouped bar chart** F1-Score (SDG 2 · SDG 15 · Macro) semua model
  - Garis putus-putus baseline Decision Tree sebagai referensi
- **Tabel ringkasan lengkap** — semua metrik dalam satu tampilan
- **Analisis otomatis** siap baca saat presentasi:
  - Narasi Baseline vs BERT
  - Narasi BERT vs DistilBERT (trade-off ukuran model vs performa)

---

## Struktur Proyek

```
sdg_dashboard/
├── app.py                  # Entry point — konfigurasi, sidebar, routing
├── config.py               # Hyperparameter, mock data, label info, CSS global
├── requirements.txt        # Dependensi Python
│
├── data/
│   ├── results.json        # Export metrik evaluasi dari notebook  
│   └── training.json       # Export history training dari notebook  
│
├── models/
│   ├── best_bert.pt        # Model BERT fine-tuned (hasil dari ipynb)
│   └── best_distilbert.pt  # Model DistilBERT fine-tuned (hasil dari ipynb)
│
├── utils/
│   ├── data_loader.py      # Load JSON atau fallback ke mock data
│   ├── preprocessing.py    # clean_text, predict_text (keyword / PyTorch)
│   ├── plotting.py         # Semua fungsi visualisasi matplotlib & seaborn
│   └── components.py       # HTML reusable — cards, tables, badges
│
└── pages/
    ├── prediksi.py         # Halaman prediksi real-time
    ├── evaluasi.py         # Halaman evaluasi per model
    ├── training.py         # Halaman loss curve & epoch detail
    └── perbandingan.py     # Halaman perbandingan akhir semua model
```

---

## Dataset

| Properti | Nilai |
|----------|-------|
| Nama | OSDG Community Dataset |
| Sumber | [Zenodo 2024](https://zenodo.org) |
| Total sampel | ~42.630 baris |
| Filter | Agreement score ≥ 0.60 |
| Kelas target | SDG 2 & SDG 15 |
| Split | 80% train / 10% val / 10% test |

---

## Model & Hyperparameter

| Hyperparameter | Nilai |
|----------------|-------|
| BERT base | `bert-base-uncased` |
| DistilBERT base | `distilbert-base-uncased` |
| Max token length | 128 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Max epochs | 5 |
| Early stopping patience | 2 |
| Seed | 42 |

**Tiga model yang dibandingkan:**

| Model | Keterangan |
|-------|------------|
| 🌿 Decision Tree + TF-IDF | Baseline klasik — cepat, interpretable |
| ⚡ BERT | Transformer bidirectional — akurasi tertinggi |
| 🚀 DistilBERT | Versi distilasi BERT — 40% lebih kecil, performa kompetitif |

---

## Instalasi & Menjalankan
### Langkah 1: Clone repository
 
```bash
git clone https://github.com/USERNAME/sdg-text-classifier.git
cd sdg-text-classifier
```
 
---
 
### Langkah 2: Buat virtual environment (opsional tapi disarankan)
 
```bash
# Windows
python -m venv venv
venv\Scripts\activate
 
# Mac / Linux
python -m venv venv
source venv/bin/activate
```
 
---
 
### Langkah 3: Install dependensi
 
```bash
pip install -r requirements.txt
```
 
Jika tidak pakai GPU (hanya CPU):
 
```bash
# Install torch versi CPU yang lebih ringan
pip install torch --index-url https://download.pytorch.org/whl/cpu
 
# Lalu install sisanya
pip install -r requirements.txt
```
 
---
 
### Langkah 4: Download model dari Google Drive
 
Karena file `.pt` tidak di-push ke GitHub, download manual dari Google Drive
dan taruh di folder `models/`:

Berikut Link Drive:
```
(https://drive.google.com/drive/folders/1nmFt2LJOvz9ohKXbGhdB-CuXynYkSMUt?usp=sharing)
```
 Taruh kedua file di folder `sdg_dashboard/models/`. Setelah itu halaman **Prediksi** akan otomatis menggunakan model nyata untuk inferensi.

> Jika file model tidak ditemukan, dashboard otomatis fallback ke prediksi berbasis keyword scoring.


> Jika folder `models/` belum ada, buat dulu:
> ```bash
> mkdir models
> ```
 
---
 
### Langkah 5: Jalankan dashboard
 
```bash
streamlit run app.py
```

## Menghubungkan Hasil Notebook

Dashboard dapat berjalan dengan **mock data** secara default. Untuk menampilkan hasil nyata dari notebook:

---

## Ringkasan Perintah Git (untuk update project)
 
Setiap kali ada perubahan file, lakukan ini:
 
```bash
# Cek file apa yang berubah
git status
 
# Tambahkan semua perubahan
git add .
 
# Commit dengan pesan yang jelas
git commit -m "update: deskripsi perubahan kamu"
 
# Push ke GitHub
git push
```
 
---
