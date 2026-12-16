import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class IQRCapper(BaseEstimator, TransformerMixin):
    def __init__(self, multiplier=1.5):
        self.multiplier = multiplier

    def fit(self, X, y=None):
        X_array = np.asarray(X, dtype=float)

        first_quartile = np.nanpercentile(X_array, 25, axis=0)
        third_quartile = np.nanpercentile(X_array, 75, axis=0)
        interquartile_range = third_quartile - first_quartile

        self.lower_bounds_ = (
            first_quartile - self.multiplier * interquartile_range
        )
        self.upper_bounds_ = (
            third_quartile + self.multiplier * interquartile_range
        )

        return self

    def transform(self, X):
        X_array = np.asarray(X, dtype=float)

        return np.clip(
            X_array,
            self.lower_bounds_,
            self.upper_bounds_,
        )


def prepare_input(raw_input, artifact):
    prepared_input = raw_input.copy()

    prepared_input.columns = (
        prepared_input.columns
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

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

    for column, correction_map in artifact["category_corrections"].items():
        if column in prepared_input.columns:
            prepared_input[column] = prepared_input[column].replace(
                correction_map
            )

    if "lama_pengalaman_thn" in prepared_input.columns:
        prepared_input["lama_pengalaman_thn"] = (
            prepared_input["lama_pengalaman_thn"]
            .astype("string")
            .str.replace(r"^(\d+)\s+tahun$", r"\1", regex=True)
            .str.replace(r"^<\s*1$", "<1", regex=True)
            .str.replace(r"^>\s*20$", ">20", regex=True)
        )

    department_code_column = "kode_departemen_asal"

    if department_code_column in prepared_input.columns:
        prepared_input[department_code_column] = (
            prepared_input[department_code_column]
            .astype("string")
            .str.replace("_", "-", regex=False)
            .str.replace(r"\s*-\s*", "-", regex=True)
        )

        department_parts = prepared_input[
            department_code_column
        ].str.split("-", expand=True)

        if department_parts.shape[1] == 3:
            prepared_input["department_group"] = department_parts[0]
            prepared_input["department_region"] = department_parts[1]
            prepared_input["department_unit_code"] = department_parts[2]

        prepared_input = prepared_input.drop(
            columns=department_code_column,
            errors="ignore",
        )

    prepared_input = prepared_input.drop(
        columns="department_unit_code",
        errors="ignore",
    )

    if "tanggal_daftar" in prepared_input.columns:
        prepared_input["tanggal_daftar"] = pd.to_datetime(
            prepared_input["tanggal_daftar"],
            format="%m/%d/%Y",
            errors="coerce",
        )

        prepared_input["registration_year"] = (
            prepared_input["tanggal_daftar"].dt.year
        )
        prepared_input["registration_month"] = (
            prepared_input["tanggal_daftar"].dt.month
        )
        prepared_input["registration_day"] = (
            prepared_input["tanggal_daftar"].dt.day
        )
        prepared_input["registration_dayofweek"] = (
            prepared_input["tanggal_daftar"].dt.day_of_week
        )

        prepared_input = prepared_input.drop(
            columns="tanggal_daftar"
        )

    for column, mapping in artifact["ordinal_mappings"].items():
        if column in prepared_input.columns:
            prepared_input[column] = prepared_input[column].map(mapping)

    for column, (minimum_value, maximum_value) in artifact[
        "valid_ranges"
    ].items():
        if column in prepared_input.columns:
            prepared_input[column] = pd.to_numeric(
                prepared_input[column],
                errors="coerce",
            )

            invalid_mask = prepared_input[column] < minimum_value

            if maximum_value is not None:
                invalid_mask |= (
                    prepared_input[column] > maximum_value
                )

            prepared_input.loc[invalid_mask, column] = np.nan

    return prepared_input.reindex(
        columns=artifact["feature_columns"]
    )
