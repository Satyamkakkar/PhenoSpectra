from __future__ import annotations

from pathlib import Path

import pandas as pd


KNOWN_HSI_SUFFIXES = {
    ".hdr",
    ".raw",
    ".img",
    ".dat",
    ".bil",
    ".bip",
    ".bsq",
    ".csv",
    ".envi"
}


def load_labels_csv(path: str | Path) -> pd.DataFrame:
    """
    Load a label/target CSV file.
    """
    path = Path(path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(f"Label CSV not found: {path}")

    return pd.read_csv(path)


def standardize_sample_id(value) -> str:
    """
    Standardize sample IDs for matching.

    Handles:
    - 118_M_1_01_VIEW1
    - 118_M_1_01_VIEW1.ENVI
    - /folder/118_M_1_01_VIEW1.ENVI/frame.hdr
    - Windows paths like E:\\folder\\118_M_1_01_VIEW1.ENVI
    """
    if pd.isna(value):
        return ""

    text = str(value).strip().replace("\\", "/")
    path = Path(text)

    name = path.name.strip()
    stem = path.stem.strip()

    generic_file_names = {
        "frame",
        "capture",
        "raw",
        "image",
        "data",
    }

    # If the value is something like:
    # 118_M_1_01_VIEW1.ENVI/frame.hdr
    # use the parent folder name instead of "frame".
    if stem.lower() in generic_file_names:
        parent_name = path.parent.name.strip()

        if parent_name.lower().endswith(".envi"):
            parent_name = parent_name[:-5]

        return parent_name

    # If the value itself is:
    # 118_M_1_01_VIEW1.ENVI
    if name.lower().endswith(".envi"):
        name = name[:-5]

    # Remove normal file suffixes if present.
    suffix = Path(name).suffix.lower()

    if suffix in KNOWN_HSI_SUFFIXES:
        name = Path(name).stem

    return name.strip()


def merge_features_with_labels(
    master_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    feature_id_column: str = "sample_id",
    label_id_column: str = "sample_id",
    target_columns: list[str] | None = None,
    clean_ids: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Merge master feature table with target labels.

    Returns:
        merged_df, merge_report
    """
    if feature_id_column not in master_df.columns:
        raise ValueError(f"Feature ID column not found: {feature_id_column}")

    if label_id_column not in labels_df.columns:
        raise ValueError(f"Label ID column not found: {label_id_column}")

    if target_columns is None:
        target_columns = [
            col for col in labels_df.columns if col != label_id_column
        ]

    if len(target_columns) == 0:
        raise ValueError("No target columns selected.")

    missing_targets = [
        col for col in target_columns if col not in labels_df.columns
    ]

    if missing_targets:
        raise ValueError(f"Target columns not found: {missing_targets}")

    features = master_df.copy()
    labels = labels_df.copy()

    if clean_ids:
        features["__merge_id"] = features[feature_id_column].apply(standardize_sample_id)
        labels["__merge_id"] = labels[label_id_column].apply(standardize_sample_id)
    else:
        features["__merge_id"] = features[feature_id_column].astype(str)
        labels["__merge_id"] = labels[label_id_column].astype(str)

    duplicate_label_ids = (
        labels["__merge_id"]
        .value_counts()
        .loc[lambda x: x > 1]
        .index
        .tolist()
    )

    labels_small = labels[["__merge_id"] + target_columns].drop_duplicates(
        subset=["__merge_id"],
        keep="first",
    )

    feature_ids = set(features["__merge_id"].dropna())
    label_ids = set(labels_small["__merge_id"].dropna())

    matched_ids = sorted(feature_ids.intersection(label_ids))
    feature_without_label = sorted(feature_ids.difference(label_ids))
    label_without_feature = sorted(label_ids.difference(feature_ids))

    merged = features.merge(
        labels_small,
        on="__merge_id",
        how="left",
    )

    merged = merged.drop(columns=["__merge_id"])

    merge_report = {
        "feature_rows": int(len(features)),
        "label_rows": int(len(labels)),
        "matched_samples": int(len(matched_ids)),
        "features_without_labels": int(len(feature_without_label)),
        "labels_without_features": int(len(label_without_feature)),
        "duplicate_label_ids": duplicate_label_ids,
        "feature_ids_without_labels": feature_without_label,
        "label_ids_without_features": label_without_feature,
        "target_columns": target_columns,
    }

    return merged, merge_report


def summarize_targets(
    merged_df: pd.DataFrame,
    target_columns: list[str],
) -> pd.DataFrame:
    """
    Create a simple target summary table.
    """
    rows = []

    for col in target_columns:
        if col not in merged_df.columns:
            continue

        series = merged_df[col]
        non_missing = series.dropna()

        row = {
            "target": col,
            "dtype": str(series.dtype),
            "non_missing": int(non_missing.shape[0]),
            "missing": int(series.isna().sum()),
            "unique_values": int(non_missing.nunique()),
        }

        if pd.api.types.is_numeric_dtype(series):
            row["min"] = float(non_missing.min()) if len(non_missing) else None
            row["max"] = float(non_missing.max()) if len(non_missing) else None
            row["mean"] = float(non_missing.mean()) if len(non_missing) else None
            row["suggested_task"] = "regression or numeric classification"
        else:
            row["min"] = None
            row["max"] = None
            row["mean"] = None
            row["suggested_task"] = "classification"

        rows.append(row)

    return pd.DataFrame(rows)


def save_modeling_dataset(
    merged_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """
    Save merged modeling dataset.
    """
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(output_path, index=False)
    return output_path