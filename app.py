"""
Aplikasi web Streamlit untuk memprediksi keinginan pindah kerja peserta pelatihan.

Alur utama aplikasi:
1. Mengunduh daftar model (`models.json`) dan skema input (`input_schema.json`)
   dari repositori Hugging Face.
2. Memberi pengguna pilihan model di sidebar (default = CV F1-score tertinggi).
3. Menampilkan form input yang ramah pengguna (kolom teknis seperti
   `education_missing` tidak perlu diisi manual karena dihitung otomatis).
4. Memproses input melalui `model_utils.prepare_input()` lalu menampilkan
   prediksi kelas dan probabilitas ingin pindah kerja.
"""

import json
from datetime import date

import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

# IQRCapper tetap diimpor agar joblib dapat menemukan kelas `model_utils.IQRCapper`
# saat memuat file model `.joblib`.
from model_utils import IQRCapper, prepare_input


# =====================================================================
# 1. KONFIGURASI HALAMAN DAN REPOSITORI HUGGING FACE
# =====================================================================

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="💼",
    layout="centered",
)

# Lokasi repositori dan commit spesifik (revision) tempat artifact model disimpan.
# Perbarui HF_REVISION setelah mengunggah artifact terbaru hasil training ulang.
HF_REPO_ID = "fajarilham/job_change_model"
HF_REVISION = "126bf6767cd7f23a14500f4c97d9684198e9477e"


# =====================================================================
# 2. FUNGSI PEMUAT ARTIFACT & SCHEMA (DENGAN CACHE)
# =====================================================================

@st.cache_data
def load_model_manifest():
    """Mengunduh dan membaca file `models.json` (daftar model yang tersedia)."""
    manifest_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="models.json",
        revision=HF_REVISION,
    )
    with open(manifest_path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_artifact(artifact_filename):
    """Mengunduh dan menyimpan model `.joblib` ke cache resource Streamlit."""
    artifact_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=artifact_filename,
        revision=HF_REVISION,
    )
    return joblib.load(artifact_path)


@st.cache_data
def load_input_schema():
    """Mengunduh dan membaca `input_schema.json` (pilihan kategori dan rentang angka)."""
    schema_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="input_schema.json",
        revision=HF_REVISION,
    )
    with open(schema_path, "r", encoding="utf-8") as file:
        return json.load(file)


# =====================================================================
# 3. FUNGSI BANTU PILIHAN & FORMAT INPUT
# =====================================================================

def get_categorical_options(schema, column, allow_not_filled=False):
    """Mengambil daftar opsi kategori nominal dari schema; opsional menambah 'tidak diisi'."""
    options = list(schema["categorical_options"].get(column, []))
    if allow_not_filled and "tidak diisi" not in options:
        options.append("tidak diisi")
    return options


def get_ordinal_options(schema, column, allow_not_filled=False):
    """Mengambil daftar opsi kategori bertingkat dari schema; opsional menambah 'tidak diisi'."""
    options = list(schema["ordinal_options"].get(column, []))
    if allow_not_filled and "tidak diisi" not in options:
        options.append("tidak diisi")
    return options


def get_numeric_range(schema, column):
    """Mengambil batas minimum dan maksimum fitur numerik dari schema."""
    return schema["numeric_ranges"].get(
        column,
        {"min_value": None, "max_value": None},
    )


def format_option(value):
    """Mempercantik label opsi di dropdown (mis. 's1' -> 'S1', 'tidak diisi' -> 'Tidak diisi')."""
    if value == "tidak diisi":
        return "Tidak diisi"
    if value in {"sd", "sma", "s1", "s2", "s3"}:
        return value.upper()
    return value


# =====================================================================
# 4. MEMUAT DAFTAR MODEL, SIDEBAR PEMILIHAN MODEL, DAN SCHEMA
# =====================================================================

manifest = load_model_manifest()
available_models = manifest["models"]

if not available_models:
    st.error("Tidak ada model yang tersedia.")
    st.stop()

model_names = [item["name"] for item in available_models]

# Cari nama model default berdasarkan ID di `models.json`; fallback ke model pertama
default_model_name = next(
    (
        item["name"]
        for item in available_models
        if item["id"] == manifest["default_model"]
    ),
    model_names[0],
)

# Sidebar untuk memilih model prediksi yang ingin digunakan pengguna
with st.sidebar:
    st.header("Pengaturan Prediksi")
    selected_model_name = st.selectbox(
        "Pilih Model",
        options=model_names,
        index=model_names.index(default_model_name),
    )

# Ambil metadata entry model yang dipilih di dropdown sidebar
selected_model = next(
    item
    for item in available_models
    if item["name"] == selected_model_name
)

# Muat file artifact model sesuai pilihan pengguna serta schema input
try:
    artifact = load_artifact(selected_model["artifact"])
    input_schema = load_input_schema()
except Exception as error:
    st.error(f"Gagal memuat model atau schema: {error}")
    st.stop()

model = artifact["model"]

# Tampilkan ringkasan performa validasi silang (CV) model aktif di sidebar
with st.sidebar:
    cv_score = artifact.get("best_cv_score", selected_model.get("best_cv_score"))
    if cv_score is not None:
        st.caption(f"CV F1-score: **{cv_score:.4f}**")
    if selected_model.get("id") == manifest.get("default_model"):
        st.caption("⭐ Model default (CV F1-score tertinggi)")


# =====================================================================
# 5. JUDUL HALAMAN & FORM INPUT PESERTA
# =====================================================================

st.title("💼 Prediksi Keinginan Pindah Kerja")
st.caption(
    f"Model: {artifact['model_name']} | "
    f"Skenario: {artifact['scenario']}"
)
st.write(
    "Masukkan informasi peserta untuk memperkirakan keinginan pindah kerja."
)

# Menggunakan `st.form` agar prediksi hanya dijalankan ketika tombol "Prediksi" ditekan
with st.form("prediction_form"):
    st.caption("Kolom dengan tanda * wajib diisi.")

    # --- Bagian A: Profil Peserta ---
    st.subheader("Profil Peserta")
    profile_left_column, profile_right_column = st.columns(2)

    with profile_left_column:
        city_code = st.selectbox(
            "Kode Kota *",
            options=get_categorical_options(input_schema, "kode_kota"),
            index=None,
            placeholder="Pilih atau cari kode kota",
            help="Pilih salah satu kode kota yang tersedia pada data pelatihan.",
        )

        # Ambil rentang indeks pembangunan kota (0-1) dari schema
        cdi_range = get_numeric_range(input_schema, "indeks_pembangunan_kota")
        city_development_index = st.number_input(
            "Indeks Pembangunan Kota *",
            min_value=float(cdi_range["min_value"]),
            max_value=float(cdi_range["max_value"]),
            value=0.75,
            step=0.01,
            help="Rentang valid 0 sampai 1. Contoh: 0.75.",
        )

        # Kolom dengan kemungkinan missing di data latih disediakan opsi "Tidak diisi"
        gender = st.selectbox(
            "Jenis Kelamin *",
            options=get_categorical_options(
                input_schema,
                "jenis_kelamin",
                allow_not_filled=True,
            ),
            index=None,
            format_func=format_option,
            placeholder="Pilih jenis kelamin",
        )

        # Memilih "Tidak diisi" di sini otomatis menghasilkan `education_missing = 1`
        # di dalam fungsi `model_utils.prepare_input()`.
        education = st.selectbox(
            "Pendidikan *",
            options=get_ordinal_options(
                input_schema,
                "pendidikan",
                allow_not_filled=True,
            ),
            index=None,
            format_func=format_option,
            placeholder="Pilih pendidikan terakhir",
            help="Pilih 'Tidak diisi' bila tidak tersedia; sistem otomatis menandai fitur education_missing.",
        )

        major = st.selectbox(
            "Jurusan *",
            options=get_categorical_options(
                input_schema,
                "jurusan",
                allow_not_filled=True,
            ),
            index=None,
            format_func=format_option,
            placeholder="Pilih jurusan",
        )

    with profile_right_column:
        relevant_experience = st.selectbox(
            "Pengalaman Relevan *",
            options=get_categorical_options(input_schema, "pengalaman_relevan"),
            index=None,
            placeholder="Pilih status pengalaman",
        )

        experience_years = st.selectbox(
            "Lama Pengalaman Kerja *",
            options=get_ordinal_options(input_schema, "lama_pengalaman_thn"),
            index=None,
            placeholder="Pilih lama pengalaman",
        )

        study_status = st.selectbox(
            "Status Kuliah *",
            options=get_categorical_options(input_schema, "status_kuliah"),
            index=None,
            placeholder="Pilih status kuliah",
        )

        extracurricular_activity = st.selectbox(
            "Kegiatan Ekstrakurikuler *",
            options=get_categorical_options(input_schema, "kegiatan_ekstrakurikuler"),
            index=None,
            placeholder="Pilih kegiatan ekstrakurikuler",
        )

    # --- Bagian B: Pekerjaan dan Pelatihan ---
    st.subheader("Pekerjaan dan Pelatihan")
    work_left_column, work_right_column = st.columns(2)

    with work_left_column:
        company_size = st.selectbox(
            "Ukuran Perusahaan *",
            options=get_ordinal_options(input_schema, "ukuran_perusahaan"),
            index=None,
            placeholder="Pilih ukuran perusahaan",
        )

        company_type = st.selectbox(
            "Tipe Perusahaan *",
            options=get_categorical_options(
                input_schema,
                "tipe_perusahaan",
                allow_not_filled=True,
            ),
            index=None,
            format_func=format_option,
            placeholder="Pilih tipe perusahaan",
        )

        # Pengguna mengisi kelompok & wilayah secara terpisah (lebih mudah dibanding kode unik)
        department_group = st.selectbox(
            "Kelompok Departemen *",
            options=get_categorical_options(input_schema, "department_group"),
            index=None,
            placeholder="Contoh: fin, mkt, atau ops",
            help="Pengganti kode departemen asal yang lebih mudah diisi.",
        )

        department_region = st.selectbox(
            "Wilayah Departemen *",
            options=get_categorical_options(input_schema, "department_region"),
            index=None,
            placeholder="Contoh: dki, jbr, atau jtm",
        )

        job_change_gap = st.selectbox(
            "Jeda Pindah Kerja (Tahun) *",
            options=get_ordinal_options(input_schema, "jeda_pindah_kerja_thn"),
            index=None,
            placeholder="Pilih jeda pindah kerja",
        )

    with work_right_column:
        training_hours = st.number_input(
            "Jam Pelatihan *",
            min_value=0.0,
            value=30.0,
            step=1.0,
            help="Minimum 0 jam. Contoh: 30.",
        )

        completed_modules = st.number_input(
            "Jumlah Modul Selesai *",
            min_value=0,
            value=5,
            step=1,
            help="Minimum 0 modul. Contoh: 5.",
        )

        initial_test_score = st.number_input(
            "Skor Tes Awal *",
            min_value=0.0,
            max_value=100.0,
            value=60.0,
            step=0.1,
            help="Rentang valid 0 sampai 100. Contoh: 60.",
        )

        information_source = st.selectbox(
            "Sumber Informasi *",
            options=get_categorical_options(
                input_schema,
                "sumber_info",
                allow_not_filled=True,
            ),
            index=None,
            format_func=format_option,
            placeholder="Pilih sumber informasi",
        )

        linkedin_application_access = st.selectbox(
            "Akses Lamaran LinkedIn *",
            options=get_ordinal_options(input_schema, "akses_lamaran_linkedin"),
            index=None,
            placeholder="Pilih frekuensi akses",
        )

        it_certification = st.selectbox(
            "Sertifikasi IT *",
            options=get_categorical_options(input_schema, "sertifikasi_it"),
            index=None,
            placeholder="Pilih sertifikasi IT",
        )

    # --- Bagian C: Kondisi dan Tanggal Pendaftaran ---
    st.subheader("Kondisi dan Tanggal")
    condition_left_column, condition_right_column = st.columns(2)

    with condition_left_column:
        satisfaction_score = st.number_input(
            "Skor Kepuasan Kerja *",
            min_value=0.0,
            max_value=100.0,
            value=60.0,
            step=0.1,
            help="Rentang valid 0 sampai 100. Contoh: 60.",
        )

        salary_increase_percentage = st.number_input(
            "Persentase Kenaikan Gaji *",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=0.1,
            help="Rentang valid 0 sampai 100. Contoh: 5.0.",
        )

        home_office_distance = st.number_input(
            "Jarak Rumah ke Kantor (km) *",
            min_value=0.0,
            value=10.0,
            step=1.0,
            help="Minimum 0 km. Contoh: 10.",
        )

    with condition_right_column:
        salary_estimate = st.number_input(
            "Estimasi Gaji Bulanan (Juta) *",
            min_value=0.0,
            value=10.0,
            step=0.1,
            help="Minimum 0 juta. Contoh: 10.0.",
        )

        registration_date = st.date_input(
            "Tanggal Daftar *",
            value=date(2024, 1, 1),
            min_value=date(2020, 1, 1),
            max_value=date.today(),
            help="Contoh: 01/01/2024.",
        )

    submitted = st.form_submit_button("Prediksi")


# =====================================================================
# 6. VALIDASI INPUT, PREPROCESSING, DAN EKSEKUSI PREDIKSI
# =====================================================================

if submitted:
    # Pastikan seluruh dropdown wajib sudah dipilih (opsi "Tidak diisi" tetap dianggap valid)
    required_fields = {
        "Kode Kota": city_code,
        "Jenis Kelamin": gender,
        "Pengalaman Relevan": relevant_experience,
        "Status Kuliah": study_status,
        "Pendidikan": education,
        "Jurusan": major,
        "Lama Pengalaman Kerja": experience_years,
        "Ukuran Perusahaan": company_size,
        "Tipe Perusahaan": company_type,
        "Kelompok Departemen": department_group,
        "Wilayah Departemen": department_region,
        "Jeda Pindah Kerja": job_change_gap,
        "Sumber Informasi": information_source,
        "Kegiatan Ekstrakurikuler": extracurricular_activity,
        "Akses Lamaran LinkedIn": linkedin_application_access,
        "Sertifikasi IT": it_certification,
    }

    missing_fields = [
        label for label, value in required_fields.items() if value is None
    ]

    if missing_fields:
        st.error("Lengkapi input wajib berikut: " + ", ".join(missing_fields))
        st.stop()

    # Bentuk satu baris DataFrame dengan nama kolom yang cocok dengan pipeline training
    raw_input = pd.DataFrame(
        [
            {
                "kode_kota": city_code,
                "indeks_pembangunan_kota": city_development_index,
                "jenis_kelamin": gender,
                "pengalaman_relevan": relevant_experience,
                "status_kuliah": study_status,
                "pendidikan": education,
                "jurusan": major,
                "lama_pengalaman_thn": experience_years,
                "ukuran_perusahaan": company_size,
                "tipe_perusahaan": company_type,
                "jeda_pindah_kerja_thn": job_change_gap,
                "jam_pelatihan": training_hours,
                # Format MM/DD/YYYY agar sesuai parser tanggal di prepare_input()
                "tanggal_daftar": registration_date.strftime("%m/%d/%Y"),
                "sumber_info": information_source,
                "skor_tes_awal": initial_test_score,
                "jumlah_modul_selesai": completed_modules,
                "skor_kepuasan_kerja": satisfaction_score,
                "persentase_kenaikan_gaji": salary_increase_percentage,
                "jarak_rumah_ke_kantor_km": home_office_distance,
                "kegiatan_ekstrakurikuler": extracurricular_activity,
                "akses_lamaran_linkedin": linkedin_application_access,
                "estimasi_gaji_bulanan_juta": salary_estimate,
                "department_group": department_group,
                "department_region": department_region,
                "sertifikasi_it": it_certification,
            }
        ]
    )

    # Ubah input mentah menjadi format fitur yang dipahami model
    # (termasuk menurunkan `education_missing`, mapping ordinal, dan memecah tanggal)
    prepared_input = prepare_input(raw_input, artifact)

    # Jalankan prediksi label (0/1) dan probabilitas kelas positif (ingin pindah = 1)
    prediction = model.predict(prepared_input)[0]
    probability = model.predict_proba(prepared_input)[0, 1]

    # Tampilkan hasil prediksi ke pengguna
    st.divider()

    if prediction == 1:
        st.warning("Prediksi: Peserta berpotensi ingin pindah kerja.")
    else:
        st.success("Prediksi: Peserta cenderung tidak ingin pindah kerja.")

    st.metric(
        "Probabilitas ingin pindah kerja",
        f"{probability:.2%}",
    )

    # Ringkasan cara kerja model dan metrik uji yang disimpan di artifact
    with st.expander("Informasi model"):
        st.write(
            "Model memproses missing value (termasuk indikator `education_missing` "
            "dari kolom pendidikan), outlier, scaling, dan encoding secara otomatis "
            "melalui pipeline."
        )
        test_metrics = artifact.get("test_metrics", {})
        if test_metrics:
            metric_cols = st.columns(len(test_metrics))
            for col, (label, val) in zip(metric_cols, test_metrics.items()):
                col.metric(label.replace("_", " ").title(), f"{val:.4f}")
