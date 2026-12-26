# Prediksi Keinginan Pindah Kerja Peserta Pelatihan

Proyek **UAS Bengkel Koding (Data Science)** untuk memprediksi apakah peserta pelatihan memiliki keinginan pindah kerja (`ingin_pindah_kerja`: `0` = Tidak Pindah, `1` = Ingin Pindah). Proyek ini mencakup eksperimen pemodelan di Jupyter Notebook, utilitas preprocessing bersama, ekspor artifact model tervalidasi, serta aplikasi web **Streamlit** yang dapat memilih model secara dinamis dari **Hugging Face Hub**.

---

## 📊 Dataset

- **Sumber:** [Kaggle — Prediksi Pindah Kerja](https://www.kaggle.com/datasets/muhaldo/prediksi-pindah-kerja)
- **Ukuran awal:** `25.000` baris × `27` kolom (target `ingin_pindah_kerja`: `74,95%` kelas `0` vs `25,05%` kelas `1`).
- **Setelah pembersihan & deduplikasi:** `19.158` baris × `29` fitur prediktor (`5.842` baris duplikat dihapus, `0` konflik label; `id_peserta` dan kolom *leakage* `sudah_ajukan_resign` dikecualikan).
- Letakkan file CSV pada `dataset/UAS_DS_BENGKOD.csv` sebelum menjalankan notebook.

---

## 📁 Struktur Proyek

```text
.
├── app.py                                 # Aplikasi web Streamlit (memilih & menjalankan model dari HF Hub)
├── model_utils.py                         # IQRCapper kustom & prepare_input() bersama (training & inference)
├── my-uas_fix.ipynb                       # Eksperimen tanpa resampling (class_weight & priors)
├── my-uas-random-oversampling_fix.ipynb   # Eksperimen dengan Random Oversampling
├── my-uas-smotenc_fix.ipynb               # Eksperimen dengan SMOTENC + snapping fitur integer
├── my-uas-smotenc-tomek_fix.ipynb         # Eksperimen dengan SMOTENC + Tomek Links
├── requirements.txt                       # Daftar versi dependensi Python untuk deployment
├── conda-environment.yml                  # Konfigurasi environment Conda (jlab2)
├── dataset.txt                            # Tautan sumber dataset Kaggle
├── dataset/                               # Lokasi file UAS_DS_BENGKOD.csv (diabaikan Git)
└── artifacts/                             # Hasil ekspor .joblib, models.json, input_schema.json (diabaikan Git)
```

---

## 🧪 Perbandingan Notebook Eksperimen

Keempat notebook mengikuti urutan evaluasi yang sama (**EDA → Direct Modeling → Preprocessing → Hyperparameter Tuning → Perbandingan & Interpretasi → Ekspor Deployment**) dengan tiga model:
- **Logistic Regression** (model linear/konvensional)
- **Random Forest** (ensemble bagging)
- **Soft Voting Classifier** (`LogisticRegression` + `DecisionTreeClassifier` + `GaussianNB`)

| Notebook | Strategi Ketidakseimbangan Kelas | Catatan Utama |
|---|---|---|
| `my-uas_fix.ipynb` | Tanpa resampling | Menggunakan `class_weight` (LR/RF/DT) dan `priors` (GaussianNB) |
| `my-uas-random-oversampling_fix.ipynb` | Random Oversampling | `FunctionSampler` di dalam `ImbPipeline` (rasio 1:1 pada fold latih) |
| `my-uas-smotenc_fix.ipynb` | SMOTENC | Biner & nominal masuk `categorical_features`; fitur integer di-*snap* ke bilangan bulat |
| `my-uas-smotenc-tomek_fix.ipynb` | SMOTENC + Tomek Links | `TomekLinks(sampling_strategy="all")` dijalankan **setelah** `OneHotEncoder` |

---

## ⚙️ Metodologi & Pencegahan *Data Leakage*

1. **Pra-split (deterministik, per baris):**
   - Normalisasi teks ke huruf kecil dan konversi placeholder (termasuk `"tidak diisi"`) ke `NaN`.
   - Koreksi kategori (`"oct-49"` → `"10-49"` pada `ukuran_perusahaan`), penyeragaman `lama_pengalaman_thn`, dan pemecahan `kode_departemen_asal` menjadi `department_group` & `department_region`.
   - Pembuatan fitur biner `education_missing` langsung dari kolom `pendidikan`.
   - Mapping ordinal tetap, ekstraksi komponen `tanggal_daftar`, validasi rentang logis (`valid_ranges`), deduplikasi tanpa ID, dan penghapusan `id_peserta` serta `sudah_ajukan_resign`.
2. **Pasca-split (di dalam `Pipeline`/`ImbPipeline`):**
   - Seluruh statistik (imputasi, `IQRCapper`, `RobustScaler`, encoding, dan resampling) dipelajari hanya dari data latih.
   - Pada notebook SMOTENC & SMOTENC+Tomek:
     - `binary_indicators` (`education_missing`) diimputasi modus tanpa scaling dan diperlakukan sebagai kategori oleh `SMOTENC` (selalu `{0, 1}`).
     - Fitur integer dengan outlier ekstrem (`jam_pelatihan`, `jarak_rumah_ke_kantor_km`) memakai `IQRCapper(multiplier=1.5, round_bounds=True)` agar batas clipping tetap bilangan bulat.
     - Fitur diskret/ordinal/kalender (`jumlah_modul_selesai`, dll.) di-*snap* ke nilai bulat valid terdekat pada skala `RobustScaler`.
     - `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` menghasilkan array *dense* (kompatibel dengan `GaussianNB`).
3. **Pemilihan Model & Ekspor:**
   - Model terbaik dipilih berdasarkan **CV F1-score** tertinggi (bukan *test set*) agar evaluasi akhir tetap objektif.
   - Cell ekspor otomatis mengekspor seluruh model hasil tuning ke `artifacts/*.joblib`, `models.json`, dan `input_schema.json` menggunakan *atomic write*, melepas semua *sampler* saat *inference*, memvalidasi kesetaraan prediksi/probabilitas, dan memastikan tidak ada kelas dari `__main__`.

---

## 📈 Hasil Eksperimen (`my-uas-smotenc-tomek_fix.ipynb`)

Hasil dari `artifacts/models.json` dan eksekusi terakhir `my-uas-smotenc-tomek_fix.ipynb` (`TUNING_ITERATIONS = 60`, `CV_FOLDS = 5`):

| Model (Hyperparameter Tuning) | CV F1-score | Test Accuracy | Test Precision | Test Recall | Test F1-score |
|---|---:|---:|---:|---:|---:|
| **Random Forest** ⭐ *(default)* | **0.7001** | 0.8413 | 0.6608 | 0.7466 | **0.7011** |
| Logistic Regression | 0.6850 | 0.8223 | 0.6130 | 0.7780 | 0.6857 |
| Soft Voting Classifier | 0.6610 | 0.8121 | 0.5951 | 0.7696 | 0.6712 |

Fitur paling berpengaruh (*permutation importance*) pada model terbaik: `akses_lamaran_linkedin`, `kode_kota`, `skor_kepuasan_kerja`, `tipe_perusahaan`, `indeks_pembangunan_kota`, dan `persentase_kenaikan_gaji`.

---

## 🚀 Instalasi & Penggunaan

### 1. Siapkan Environment

Menggunakan **Conda**:
```bash
conda env create -f conda-environment.yml
conda activate jlab2
```

Atau menggunakan **pip** (untuk menjalankan aplikasi Streamlit):
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Jalankan Notebook & Ekspor Artifact

1. Pastikan file dataset tersedia di `dataset/UAS_DS_BENGKOD.csv`.
2. Buka salah satu notebook `*_fix.ipynb` di JupyterLab / VS Code dengan kernel `jlab2`.
3. Pilih **Restart Kernel and Run All Cells**.
4. File hasil ekspor akan tersimpan di folder `artifacts/`:
   - `random_forest.joblib`
   - `logistic_regression.joblib`
   - `soft_voting.joblib`
   - `models.json`
   - `input_schema.json`

### 3. Jalankan Aplikasi Streamlit

```bash
streamlit run app.py
```

### 4. Sinkronisasi Model ke Hugging Face Hub

Aplikasi `app.py` memuat daftar model, schema input, dan file `.joblib` dari repositori Hugging Face yang dikonfigurasi pada:

```python
HF_REPO_ID = "fajarilham/job_change_model"
HF_REVISION = "<commit-hash-terbaru>"
```

Setelah melatih ulang dan mengekspor artifact baru, unggah seluruh isi `artifacts/` (`.joblib`, `models.json`, `input_schema.json`) ke repositori Hugging Face tersebut, lalu perbarui nilai `HF_REVISION` di [app.py](app.py).
