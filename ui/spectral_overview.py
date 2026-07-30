from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _parse_wavelength_from_mean_col(col: str) -> float | None:
    """
    Convert mean_wl_860_83 -> 860.83
    """
    if not col.startswith("mean_wl_"):
        return None

    value = col.replace("mean_wl_", "")

    try:
        return float(value.replace("_", "."))
    except Exception:
        return None


def _find_features_mean_table() -> pd.DataFrame | None:
    """
    Try to find features_mean.csv or equivalent table from session state.
    """
    tables = st.session_state.get("feature_export_tables", {})

    if isinstance(tables, dict):
        for key in ["features_mean", "features_mean.csv", "mean"]:
            if key in tables and isinstance(tables[key], pd.DataFrame):
                return tables[key]

        for key, value in tables.items():
            if "features_mean" in str(key) and isinstance(value, pd.DataFrame):
                return value

    paths = st.session_state.get("feature_export_paths", {})

    if isinstance(paths, dict):
        for key, value in paths.items():
            if "features_mean" in str(key):
                path = Path(value)
                if path.exists():
                    return pd.read_csv(path)

    possible_dirs = []

    for key in [
        "batch_output_dir",
        "output_dir",
        "latest_output_dir",
        "results_output_dir",
    ]:
        value = st.session_state.get(key)
        if value:
            possible_dirs.append(Path(value))

    for root in possible_dirs:
        if root.exists():
            matches = sorted(root.rglob("features_mean.csv"))
            if matches:
                return pd.read_csv(matches[0])

    return None


def _get_label_dataframe() -> pd.DataFrame | None:
    """
    Try to find labels/modeling dataset for class-wise spectra.
    """
    modeling_df = st.session_state.get("modeling_dataset_df")

    if isinstance(modeling_df, pd.DataFrame):
        return modeling_df

    label_csv_path = st.session_state.get("label_csv_path")

    if label_csv_path:
        path = Path(label_csv_path)
        if path.exists():
            return pd.read_csv(path)

    return None


def _detect_label_column(label_df: pd.DataFrame) -> str | None:
    preferred = [
        "class_label",
        "label",
        "target",
        "species",
        "crop",
        "treatment",
        "severity_class",
    ]

    for col in preferred:
        if col in label_df.columns:
            return col

    modeling_targets = st.session_state.get("modeling_target_columns", [])

    if isinstance(modeling_targets, list):
        for col in modeling_targets:
            if col in label_df.columns:
                return col

    return None


def render_dataset_spectral_overview() -> None:
    """
    Render all-sample spectra, dataset mean spectrum, and optional class means.
    """
    st.header("Dataset Spectral Overview")

    mean_df = _find_features_mean_table()

    if mean_df is None:
        st.info(
            "Run Batch Processing with mean spectral features first. "
            "After `features_mean.csv` is created, this section will show all-sample spectra."
        )
        return

    if "sample_id" not in mean_df.columns:
        st.warning("The mean feature table does not contain a `sample_id` column.")
        return

    mean_cols = [col for col in mean_df.columns if col.startswith("mean_wl_")]

    if len(mean_cols) == 0:
        st.warning("No `mean_wl_` spectral columns were found in the mean feature table.")
        return

    wavelength_pairs = []

    for col in mean_cols:
        wl = _parse_wavelength_from_mean_col(col)
        if wl is not None:
            wavelength_pairs.append((wl, col))

    if len(wavelength_pairs) == 0:
        st.warning("Could not read wavelengths from `mean_wl_` columns.")
        return

    wavelength_pairs = sorted(wavelength_pairs, key=lambda x: x[0])

    wavelengths = np.array([item[0] for item in wavelength_pairs], dtype=float)
    ordered_cols = [item[1] for item in wavelength_pairs]

    spectra = mean_df[ordered_cols].astype(float)

    dataset_mean = spectra.mean(axis=0)
    dataset_std = spectra.std(axis=0)

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric("Samples", mean_df.shape[0])
    metric_col2.metric("Spectral bands", len(ordered_cols))
    metric_col3.metric(
        "Wavelength range",
        f"{wavelengths.min():.1f}–{wavelengths.max():.1f} nm",
    )

    plot_mode = st.radio(
        "Spectral plot mode",
        options=[
            "Dataset mean only",
            "All sample spectra + dataset mean",
            "Class mean spectra",
        ],
        horizontal=True,
    )

    fig = go.Figure()

    if plot_mode == "Dataset mean only":
        fig.add_trace(
            go.Scatter(
                x=wavelengths,
                y=dataset_mean,
                mode="lines",
                name="Dataset mean",
                line=dict(width=4),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=np.concatenate([wavelengths, wavelengths[::-1]]),
                y=np.concatenate(
                    [
                        dataset_mean + dataset_std,
                        (dataset_mean - dataset_std)[::-1],
                    ]
                ),
                fill="toself",
                mode="lines",
                name="Mean ± SD",
                line=dict(width=0),
                opacity=0.25,
            )
        )

    elif plot_mode == "All sample spectra + dataset mean":
        max_samples = st.slider(
            "Maximum sample spectra to display",
            min_value=5,
            max_value=min(300, mean_df.shape[0]),
            value=min(50, mean_df.shape[0]),
            step=5,
        )

        display_df = mean_df.head(max_samples)

        for _, row in display_df.iterrows():
            fig.add_trace(
                go.Scatter(
                    x=wavelengths,
                    y=row[ordered_cols].astype(float),
                    mode="lines",
                    name=str(row["sample_id"]),
                    opacity=0.22,
                    line=dict(width=1),
                    showlegend=False,
                )
            )

        fig.add_trace(
            go.Scatter(
                x=wavelengths,
                y=dataset_mean,
                mode="lines",
                name="Dataset mean",
                line=dict(width=4),
            )
        )

    else:
        label_df = _get_label_dataframe()

        if label_df is None:
            st.warning(
                "No label table/modeling dataset found yet. "
                "After Label Manager, this plot can show class mean spectra."
            )
            return

        label_col = _detect_label_column(label_df)

        if label_col is None:
            st.warning("Could not detect a label column for class mean spectra.")
            return

        if "sample_id" not in label_df.columns:
            st.warning("The label table does not contain `sample_id`, so class means cannot be merged.")
            return

        merged = mean_df.merge(
            label_df[["sample_id", label_col]].drop_duplicates(),
            on="sample_id",
            how="inner",
        )

        if merged.empty:
            st.warning("No matching sample IDs found between spectra and labels.")
            return

        class_counts = merged[label_col].value_counts()

        st.caption(f"Class label used: `{label_col}`")

        for class_name, group_df in merged.groupby(label_col):
            class_mean = group_df[ordered_cols].astype(float).mean(axis=0)

            fig.add_trace(
                go.Scatter(
                    x=wavelengths,
                    y=class_mean,
                    mode="lines",
                    name=f"{class_name} (n={class_counts[class_name]})",
                    line=dict(width=3),
                )
            )

    fig.update_layout(
        title="Mean spectral response across prepared samples",
        xaxis_title="Wavelength (nm)",
        yaxis_title="Mean reflectance / intensity",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=560,
        legend_title_text="Spectrum",
        margin=dict(l=20, r=20, t=70, b=40),
    )

    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Show spectral feature table", expanded=False):
        st.dataframe(mean_df.head(100), use_container_width=True)

    st.download_button(
        label="Download mean spectra table",
        data=mean_df.to_csv(index=False).encode("utf-8"),
        file_name="features_mean.csv",
        mime="text/csv",
        key="download_dataset_spectral_overview_mean_features",
    )