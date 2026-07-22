from __future__ import annotations

from pathlib import Path

import pandas as pd


ID_COLUMNS_PRIORITY = [
    "sample_id",
    "sample_hdr",
    "tuber_id",
    "view",
    "class_label",
    "target",
]


STAT_NAMES = [
    "mean",
    "std",
    "median",
    "p10",
    "p25",
    "p75",
    "p90",
    "min",
    "max",
    "range",
]


def get_id_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in ID_COLUMNS_PRIORITY if col in df.columns]


def get_stat_columns(df: pd.DataFrame, stat_name: str) -> list[str]:
    prefixes = [
        f"{stat_name}_wl_",
        f"{stat_name}_band_",
    ]

    return [
        col for col in df.columns
        if any(col.startswith(prefix) for prefix in prefixes)
    ]


def get_index_columns(df: pd.DataFrame) -> list[str]:
    """
    Collect vegetation/spectral/custom index columns.

    Current backend mostly uses columns like:
    vi_NDVI
    vi_GNDVI
    vi_NDRE
    vi_PRI
    vi_SR_NIR_RED

    This also supports possible future custom/index prefixes.
    """
    prefixes = [
        "vi_",
        "index_",
        "custom_",
        "custom_index_",
    ]

    return [
        col for col in df.columns
        if any(col.startswith(prefix) for prefix in prefixes)
    ]


def make_table(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    id_columns = get_id_columns(df)

    ordered_columns = id_columns + [
        col for col in feature_columns
        if col in df.columns and col not in id_columns
    ]

    return df[ordered_columns].copy()


def build_feature_export_tables(engineered_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Split engineered_features.csv into cleaner feature CSV tables.

    Returns dictionary:
    {
        "features_mean.csv": DataFrame,
        "features_std.csv": DataFrame,
        ...
    }
    """
    export_tables = {}

    # Individual statistic tables
    for stat_name in STAT_NAMES:
        stat_columns = get_stat_columns(engineered_df, stat_name)

        if len(stat_columns) > 0:
            export_tables[f"features_{stat_name}.csv"] = make_table(
                engineered_df,
                stat_columns,
            )

    # Useful grouped statistic tables
    mean_std_columns = (
        get_stat_columns(engineered_df, "mean")
        + get_stat_columns(engineered_df, "std")
    )

    if len(mean_std_columns) > 0:
        export_tables["features_mean_std.csv"] = make_table(
            engineered_df,
            mean_std_columns,
        )

    percentile_columns = []

    for stat_name in ["p10", "p25", "p75", "p90"]:
        percentile_columns.extend(get_stat_columns(engineered_df, stat_name))

    if len(percentile_columns) > 0:
        export_tables["features_percentiles.csv"] = make_table(
            engineered_df,
            percentile_columns,
        )

    min_max_range_columns = []

    for stat_name in ["min", "max", "range"]:
        min_max_range_columns.extend(get_stat_columns(engineered_df, stat_name))

    if len(min_max_range_columns) > 0:
        export_tables["features_min_max_range.csv"] = make_table(
            engineered_df,
            min_max_range_columns,
        )

    # Vegetation/spectral/custom index table
    index_columns = get_index_columns(engineered_df)

    if len(index_columns) > 0:
        export_tables["features_indices.csv"] = make_table(
            engineered_df,
            index_columns,
        )

        # Alias name because VI is easy to understand
        export_tables["features_vi.csv"] = make_table(
            engineered_df,
            index_columns,
        )

    # All selected engineered features
    id_columns = get_id_columns(engineered_df)

    all_feature_columns = [
        col for col in engineered_df.columns
        if col not in id_columns
    ]

    if len(all_feature_columns) > 0:
        export_tables["features_all_selected.csv"] = make_table(
            engineered_df,
            all_feature_columns,
        )

    return export_tables


def save_feature_export_tables(
    export_tables: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> dict[str, Path]:
    """
    Save feature export tables to:
    output_dir/feature_tables/
    """
    output_dir = Path(output_dir).expanduser().resolve()
    feature_dir = output_dir / "feature_tables"
    feature_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = {}

    for filename, table in export_tables.items():
        output_path = feature_dir / filename
        table.to_csv(output_path, index=False)
        saved_paths[filename] = output_path

    return saved_paths