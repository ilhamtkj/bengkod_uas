import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from huggingface_hub import hf_hub_download

from model_utils import IQRCapper, prepare_input


st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="💼",
    layout="centered",
)

# Hugging Face configuration

HF_REPO_ID = "fajarilham/job_change_model"
HF_REVISION = "4293c75f7720eee008e3284f58c1fe0cf8af9e80"

@st.cache_data
def load_model_manifest():
    manifest_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="models.json",
        revision=HF_REVISION,
    )

    with open(manifest_path, "r", encoding="utf-8") as file:
        return json.load(file)


manifest = load_model_manifest()
available_models = manifest["models"]

if not available_models:
    st.error("Tidak ada model yang tersedia.")
    st.stop()

model_names = [
    item["name"]
    for item in available_models
]

default_model_name = next(
    (
        item["name"]
        for item in available_models
        if item["id"] == manifest["default_model"]
    ),
    model_names[0],
)


@st.cache_resource
def load_artifact():
    artifact_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="job_change_model.joblib",
        revision=HF_REVISION,
    )

    return joblib.load(artifact_path)


@st.cache_data
def load_input_schema():
    schema_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="input_schema.json",
        revision=HF_REVISION,
    )

    with open(schema_path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_categorical_options(schema, column):
    return schema["categorical_options"].get(column, [])


def get_ordinal_options(schema, column):
    return schema["ordinal_options"].get(column, [])


def get_numeric_range(schema, column):
    return schema["numeric_ranges"].get(
        column,
        {"min_value": None, "max_value": None},
    )


with st.sidebar:
    st.header("Pengaturan Prediksi")

    selected_model_name = st.selectbox(
        "Pilih Model",
        options=model_names,
        index=model_names.index(default_model_name),
    )

selected_model = next(
    item
    for item in available_models
    if item["name"] == selected_model_name
)

artifact = load_artifact(selected_model["artifact"])
model = artifact["model"]

try:
    input_schema = load_input_schema()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

st.title("💼 Prediksi Keinginan Pindah Kerja")
st.caption(
    f"Model: {artifact['model_name']} | "
    f"Skenario: {artifact['scenario']}"
)

st.write(
    "Masukkan informasi peserta untuk memperkirakan "
    "keinginan pindah kerja."
)

with st.form("prediction_form"):
    st.caption("Kolom dengan tanda * wajib diisi.")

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

        city_development_index = st.number_input(
            "Indeks Pembangunan Kota *",
            min_value=float(get_numeric_range(input_schema, "indeks_pembangunan_kota")["min_value"]),
            max_value=float(get_numeric_range(input_schema, "indeks_pembangunan_kota")["max_value"]),
            value=0.75,
            step=0.01,
            help="Rentang valid 0 sampai 1. Contoh: 0.75.",
        )

        gender = st.selectbox(
            "Jenis Kelamin *",
            options=get_categorical_options(input_schema, "jenis_kelamin"),
            index=None,
            placeholder="Pilih jenis kelamin",
        )

        education = st.selectbox(
            "Pendidikan *",
            options=get_ordinal_options(input_schema, "pendidikan"),
            index=None,
            placeholder="Pilih pendidikan terakhir",
        )

        major = st.selectbox(
            "Jurusan *",
            options=get_categorical_options(input_schema, "jurusan"),
            index=None,
            placeholder="Pilih jurusan",
        )

    with profile_right_column:
        relevant_experience = st.selectbox(
            "Pengalaman Relevan *",
            options=get_categorical_options(
                input_schema,
                "pengalaman_relevan",
            ),
            index=None,
            placeholder="Pilih status pengalaman",
        )

        experience_years = st.selectbox(
            "Lama Pengalaman Kerja *",
            options=get_ordinal_options(
                input_schema,
                "lama_pengalaman_thn",
            ),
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
            options=get_categorical_options(
                input_schema,
                "kegiatan_ekstrakurikuler",
            ),
            index=None,
            placeholder="Pilih kegiatan ekstrakurikuler",
        )

    st.subheader("Pekerjaan dan Pelatihan")
    work_left_column, work_right_column = st.columns(2)

    with work_left_column:
        company_size = st.selectbox(
            "Ukuran Perusahaan *",
            options=get_ordinal_options(
                input_schema,
                "ukuran_perusahaan",
            ),
            index=None,
            placeholder="Pilih ukuran perusahaan",
        )

        company_type = st.selectbox(
            "Tipe Perusahaan *",
            options=get_categorical_options(
                input_schema,
                "tipe_perusahaan",
            ),
            index=None,
            placeholder="Pilih tipe perusahaan",
        )

        department_group = st.selectbox(
            "Kelompok Departemen *",
            options=get_categorical_options(
                input_schema,
                "department_group",
            ),
            index=None,
            placeholder="Contoh: fin, mkt, atau ops",
            help="Pengganti kode departemen asal yang lebih mudah diisi.",
        )

        department_region = st.selectbox(
            "Wilayah Departemen *",
            options=get_categorical_options(
                input_schema,
                "department_region",
            ),
            index=None,
            placeholder="Contoh: dki, jbr, atau jtm",
        )

        job_change_gap = st.selectbox(
            "Jeda Pindah Kerja (Tahun) *",
            options=get_ordinal_options(
                input_schema,
                "jeda_pindah_kerja_thn",
            ),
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
            ),
            index=None,
            placeholder="Pilih sumber informasi",
        )

        linkedin_application_access = st.selectbox(
            "Akses Lamaran LinkedIn *",
            options=get_ordinal_options(
                input_schema,
                "akses_lamaran_linkedin",
            ),
            index=None,
            placeholder="Pilih frekuensi akses",
        )

        it_certification = st.selectbox(
            "Sertifikasi IT *",
            options=get_categorical_options(
                input_schema,
                "sertifikasi_it",
            ),
            index=None,
            placeholder="Pilih sertifikasi IT",
        )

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

if submitted:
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
        label
        for label, value in required_fields.items()
        if value is None
    ]

    if missing_fields:
        st.error(
            "Lengkapi input wajib berikut: "
            + ", ".join(missing_fields)
        )
        st.stop()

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

    prepared_input = prepare_input(
        raw_input,
        artifact,
    )

    prediction = model.predict(prepared_input)[0]
    probability = model.predict_proba(prepared_input)[0, 1]

    st.divider()

    if prediction == 1:
        st.warning("Prediksi: Peserta berpotensi ingin pindah kerja.")
    else:
        st.success("Prediksi: Peserta cenderung tidak ingin pindah kerja.")

    st.metric(
        "Probabilitas ingin pindah kerja",
        f"{probability:.2%}",
    )

    with st.expander("Informasi model"):
        st.write(
            "Model memproses missing value, outlier, "
            "scaling, dan encoding secara otomatis melalui pipeline."
        )
