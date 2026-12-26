"""
Utilitas preprocessing bersama untuk notebook pelatihan dan aplikasi Streamlit.

Modul ini sengaja dipisahkan agar:
1. Transformer kustom `IQRCapper` disimpan dengan referensi modul `model_utils.IQRCapper`
   (bukan `__main__.IQRCapper`), sehingga file model `.joblib` dapat dimuat ulang dengan
   aman di aplikasi deployment.
2. Transformasi data mentah saat prediksi (`prepare_input`) identik dengan tahap
   pembersihan data di notebook pelatihan.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class IQRCapper(BaseEstimator, TransformerMixin):
    """
    Transformer pembatas nilai ekstrem (outlier capping) berbasis metode IQR.

    Batas bawah dan batas atas dihitung hanya saat `fit()` (dari data latih),
    lalu diterapkan saat `transform()` sehingga tidak menimbulkan kebocoran data
    dari data uji.
    """

    def __init__(self, multiplier=1.5, round_bounds=False):
        # Pengali IQR standar (1.5 = batas outlier Tukey)
        # `round_bounds=True` membulatkan batas ke dalam (ceil/floor) agar fitur integer
        # tidak berubah menjadi pecahan (mis. 190.5 -> 190) saat clipping.
        self.multiplier = multiplier
        self.round_bounds = round_bounds

    def fit(self, X, y=None):
        """Menghitung kuartil (Q1, Q3) dan batas bawah/atas dari data latih."""
        X_array = np.asarray(X, dtype=float)

        # Abaikan nilai NaN saat menghitung kuartil tiap kolom
        first_quartile = np.nanpercentile(X_array, 25, axis=0)
        third_quartile = np.nanpercentile(X_array, 75, axis=0)
        interquartile_range = third_quartile - first_quartile

        # Simpan batas bawah dan atas dengan akhiran `_` sesuai konvensi scikit-learn
        lower_bounds = first_quartile - self.multiplier * interquartile_range
        upper_bounds = third_quartile + self.multiplier * interquartile_range

        if self.round_bounds:
            # Pembulatan ke dalam agar tetap dalam pagar IQR sekaligus bernilai bulat
            lower_bounds = np.ceil(lower_bounds)
            upper_bounds = np.floor(upper_bounds)

        self.lower_bounds_ = lower_bounds
        self.upper_bounds_ = upper_bounds

        return self

    def transform(self, X):
        """Memotong nilai yang melewati batas bawah/atas agar tetap dalam rentang."""
        X_array = np.asarray(X, dtype=float)
        return np.clip(X_array, self.lower_bounds_, self.upper_bounds_)


def prepare_input(raw_input, artifact):
    """
    Menyiapkan satu atau lebih baris input mentah agar sesuai format fitur model.

    Parameter:
        raw_input (pd.DataFrame): Data input mentah dari pengguna atau dataset.
        artifact (dict): Isi file `.joblib` yang menyimpan metadata preprocessing
            (`category_corrections`, `ordinal_mappings`, `valid_ranges`, dan
            urutan `feature_columns`).

    Return:
        pd.DataFrame: Data yang sudah bersih, memiliki indikator `education_missing`,
            terurut sesuai `feature_columns`, dan siap dimasukkan ke `model.predict()`.
    """
    # Salin DataFrame agar data asli pemanggil tidak ikut berubah
    prepared_input = raw_input.copy()

    # 1. Seragamkan nama kolom: hapus spasi tepi, huruf kecil, spasi jadi underscore
    prepared_input.columns = (
        prepared_input.columns
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    # 2. Normalisasi kolom teks dan ubah teks placeholder menjadi nilai kosong (NaN)
    #    Termasuk "tidak diisi" agar seragam dengan missing value hasil imputasi.
    text_columns = prepared_input.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    placeholder_values = {
        "",
        " ",
        "na",
        "n/a",
        "nan",
        "none",
        "null",
        "unknown",
        "tidak diketahui",
        "tidak diisi",
        "-",
        "?",
    }

    for column in text_columns:
        prepared_input[column] = (
            prepared_input[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )
        prepared_input.loc[
            prepared_input[column].isin(placeholder_values),
            column,
        ] = np.nan

    # 3. Perbaiki salah ketik / inkonsistensi kategori berdasarkan aturan training
    #    (contoh: "oct-49" -> "10-49" pada ukuran_perusahaan)
    for column, correction_map in artifact["category_corrections"].items():
        if column in prepared_input.columns:
            prepared_input[column] = prepared_input[column].replace(correction_map)

    # 4. Seragamkan format teks lama pengalaman kerja ("5 tahun" -> "5", "< 1" -> "<1")
    if "lama_pengalaman_thn" in prepared_input.columns:
        prepared_input["lama_pengalaman_thn"] = (
            prepared_input["lama_pengalaman_thn"]
            .astype("string")
            .str.replace(r"^(\d+)\s+tahun$", r"\1", regex=True)
            .str.replace(r"^<\s*1$", "<1", regex=True)
            .str.replace(r"^>\s*20$", ">20", regex=True)
        )

    # 5. Jika input masih membawa kode departemen gabungan (mis. "fin_jtm_194"),
    #    pecah menjadi department_group dan department_region lalu buang kode uniknya.
    department_code_column = "kode_departemen_asal"

    if department_code_column in prepared_input.columns:
        prepared_input[department_code_column] = (
            prepared_input[department_code_column]
            .astype("string")
            .str.replace("_", "-", regex=False)
            .str.replace(r"\s*-\s*", "-", regex=True)
        )

        department_parts = prepared_input[department_code_column].str.split(
            "-", expand=True
        )

        if department_parts.shape[1] == 3:
            prepared_input["department_group"] = department_parts[0]
            prepared_input["department_region"] = department_parts[1]
            prepared_input["department_unit_code"] = department_parts[2]

        prepared_input = prepared_input.drop(
            columns=department_code_column,
            errors="ignore",
        )

    # Kode unit departemen diabaikan karena berperan sebagai identifier, bukan fitur
    prepared_input = prepared_input.drop(
        columns="department_unit_code",
        errors="ignore",
    )

    # 6. Ekstrak komponen numerik dari tanggal pendaftaran (format MM/DD/YYYY)
    if "tanggal_daftar" in prepared_input.columns:
        prepared_input["tanggal_daftar"] = pd.to_datetime(
            prepared_input["tanggal_daftar"],
            format="%m/%d/%Y",
            errors="coerce",
        )

        prepared_input["registration_year"] = prepared_input["tanggal_daftar"].dt.year
        prepared_input["registration_month"] = prepared_input["tanggal_daftar"].dt.month
        prepared_input["registration_day"] = prepared_input["tanggal_daftar"].dt.day
        prepared_input["registration_dayofweek"] = (
            prepared_input["tanggal_daftar"].dt.day_of_week
        )

        prepared_input = prepared_input.drop(columns="tanggal_daftar")

    # 7. Buat indikator `education_missing` langsung dari kolom `pendidikan`
    #    Nilai 1 jika pendidikan kosong / "tidak diisi", nilai 0 jika pendidikan tersedia.
    #    `.fillna(False)` mencegah error konversi boolean saat pandas menggunakan `pd.NA`.
    if "pendidikan" in prepared_input.columns:
        education_missing_mask = (
            prepared_input["pendidikan"].isna()
            | prepared_input["pendidikan"].eq("tidak diisi").fillna(False)
        )
        prepared_input["education_missing"] = education_missing_mask.astype(int)
        prepared_input.loc[education_missing_mask, "pendidikan"] = np.nan
    else:
        prepared_input["education_missing"] = 1

    # 8. Ubah kategori bertingkat (ordinal) menjadi angka sesuai mapping saat training
    for column, mapping in artifact["ordinal_mappings"].items():
        if column in prepared_input.columns:
            prepared_input[column] = prepared_input[column].map(mapping)

    # 9. Validasi rentang logis fitur numerik; nilai di luar rentang diubah ke NaN
    #    agar kemudian diisi median oleh imputer di dalam pipeline model.
    for column, (minimum_value, maximum_value) in artifact["valid_ranges"].items():
        if column in prepared_input.columns:
            prepared_input[column] = pd.to_numeric(
                prepared_input[column],
                errors="coerce",
            )

            invalid_mask = prepared_input[column] < minimum_value
            if maximum_value is not None:
                invalid_mask |= prepared_input[column] > maximum_value

            prepared_input.loc[invalid_mask, column] = np.nan

    # 10. Pastikan kolom output dan urutannya sama persis dengan saat model dilatih
    result = prepared_input.reindex(columns=artifact["feature_columns"])

    # 11. Konversi kolom teks/kategorikal ke dtype `object` dengan `np.nan`
    #     agar kompatibel dengan `SimpleImputer` pada scikit-learn dan pandas terbaru.
    remaining_categorical_columns = result.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    if len(remaining_categorical_columns) > 0:
        result[remaining_categorical_columns] = (
            result[remaining_categorical_columns]
            .astype(object)
            .where(result[remaining_categorical_columns].notna(), np.nan)
        )

    return result
