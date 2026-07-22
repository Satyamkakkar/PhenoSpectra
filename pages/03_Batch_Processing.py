from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from spectraflow.batch import run_batch_dataset_builder
from spectraflow.feature_engineering import (
    COMMON_INDEX_DEFINITIONS,
)

from ui.feature_table_exports import (
    build_feature_export_tables,
    save_feature_export_tables,
)

from ui.helpers import (
    dataframe_to_csv_bytes,
    require_session_keys,
)


st.set_page_config(
    page_title="Batch Processing",
    page_icon="⚙️",
    layout="wide",
)

st.title("⚙️ 3. Batch Processing + Feature Engineering")

st.markdown(
    """
    Apply the preview settings to the selected dataset and create feature tables.
    """
)

st.divider()

require_session_keys(
    required_keys=[
        "dataset_root",
        "batch_mode",
        "max_samples_to_use",
        "clip_output",
        "selected_band",
        "segmentation_settings_ready",
    ],
    message="Load a dataset and tune segmentation first.",
)

dataset_root_path = Path(st.session_state["dataset_root"])
batch_mode = st.session_state["batch_mode"]
max_samples_to_use = int(st.session_state["max_samples_to_use"])
clip_output = bool(st.session_state["clip_output"])

selected_band = int(st.session_state["selected_band"])
batch_segmentation_method = st.session_state.get("batch_segmentation_method", "otsu")
manual_threshold = float(st.session_state.get("manual_threshold", 0.5))
invert_mask = bool(st.session_state.get("invert_mask", False))
left_border_cols = int(st.session_state.get("left_border_cols", 80))
right_border_cols = int(st.session_state.get("right_border_cols", 140))
min_size = int(st.session_state.get("min_size", 500))
fill_holes = bool(st.session_state.get("fill_holes", True))
keep_largest = bool(st.session_state.get("keep_largest", True))

savgol_window = int(st.session_state.get("savgol_window", 11))
savgol_polyorder = int(st.session_state.get("savgol_polyorder", 2))

# ---------------------------------------------------------------------
# 1. REVIEW SETTINGS
# ---------------------------------------------------------------------

st.header("1. Review Batch Settings")

settings_df = pd.DataFrame(
    {
        "setting": [
            "dataset_root",
            "mode",
            "max_samples",
            "segmentation_band",
            "segmentation_method",
            "manual_threshold",
            "invert_mask",
            "left_border",
            "right_border",
            "min_size",
            "fill_holes",
            "keep_largest",
            "clip_output",
        ],
        "value": [
            str(dataset_root_path),
            batch_mode,
            max_samples_to_use,
            selected_band,
            batch_segmentation_method,
            manual_threshold,
            invert_mask,
            left_border_cols,
            right_border_cols,
            min_size,
            fill_holes,
            keep_largest,
            clip_output,
        ],
    }
)

st.dataframe(settings_df, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------
# 2. PREPROCESSING FOR MASTER SPECTRUM TABLE
# ---------------------------------------------------------------------

st.header("2. Preprocessing for Master Spectrum Table")

st.markdown(
    """
    This controls `master_features_<method>.csv`, which is based on the masked mean spectrum.
    """
)

batch_pre_col1, batch_pre_col2, batch_pre_col3 = st.columns(3)

with batch_pre_col1:
    batch_preprocess = st.selectbox(
        "Preprocessing method",
        options=[
            "raw",
            "savgol",
            "snv",
            "msc",
            "first_derivative",
            "second_derivative",
            "minmax",
            "area",
        ],
        index=0,
    )

with batch_pre_col2:
    batch_window_length = st.slider(
        "SavGol window length",
        min_value=5,
        max_value=51,
        value=savgol_window,
        step=2,
    )

with batch_pre_col3:
    batch_polyorder = st.slider(
        "SavGol polyorder",
        min_value=1,
        max_value=5,
        value=savgol_polyorder,
        step=1,
    )

st.divider()

# ---------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------------------

st.header("3. Feature Engineering Studio")

st.markdown(
    """
    Select engineered features to create in `engineered_features.csv`.

    This includes all currently supported backend feature options.
    """
)

stat_label_map = {
    "Mean": "mean",
    "Standard deviation": "std",
    "Median": "median",
    "10th percentile": "p10",
    "25th percentile": "p25",
    "75th percentile": "p75",
    "90th percentile": "p90",
    "Minimum": "min",
    "Maximum": "max",
    "Range": "range",
}

selected_stat_labels = st.multiselect(
    "Band-level statistics",
    options=list(stat_label_map.keys()),
    default=["Mean"],
    help="Each selected statistic creates one feature per wavelength/band.",
)

feature_statistics = [stat_label_map[label] for label in selected_stat_labels]

if len(feature_statistics) == 0:
    st.warning("Select at least one band-level statistic. Defaulting to mean.")
    feature_statistics = ["mean"]

common_index_options = [definition["name"] for definition in COMMON_INDEX_DEFINITIONS]

selected_common_indices = st.multiselect(
    "Common spectral / vegetation indices",
    options=common_index_options,
    default=common_index_options,
    help="Indices are calculated using the nearest available wavelengths.",
)

include_common_indices = len(selected_common_indices) > 0

with st.expander("Show common index definitions"):
    common_index_df = pd.DataFrame(COMMON_INDEX_DEFINITIONS)
    st.dataframe(common_index_df, use_container_width=True)

st.subheader("Custom Two-Band Index")

use_custom_index = st.checkbox(
    "Add custom two-band index",
    value=False,
)

custom_indices = []

if use_custom_index:
    custom_col1, custom_col2, custom_col3, custom_col4 = st.columns(4)

    with custom_col1:
        custom_index_name = st.text_input(
            "Custom index name",
            value="custom_index_1",
        )

    with custom_col2:
        custom_a_nm = st.number_input(
            "A wavelength (nm)",
            min_value=0.0,
            max_value=3000.0,
            value=670.0,
            step=1.0,
        )

    with custom_col3:
        custom_b_nm = st.number_input(
            "B wavelength (nm)",
            min_value=0.0,
            max_value=3000.0,
            value=800.0,
            step=1.0,
        )

    with custom_col4:
        custom_formula_label = st.selectbox(
            "Formula",
            options=[
                "Normalized difference: (B - A) / (B + A)",
                "Ratio: B / A",
                "Difference: B - A",
                "Sum: B + A",
                "Product: B * A",
            ],
        )

    formula_map = {
        "Normalized difference: (B - A) / (B + A)": "normalized_difference",
        "Ratio: B / A": "ratio",
        "Difference: B - A": "difference",
        "Sum: B + A": "sum",
        "Product: B * A": "product",
    }

    custom_indices.append(
        {
            "name": custom_index_name,
            "formula": formula_map[custom_formula_label],
            "a_nm": float(custom_a_nm),
            "b_nm": float(custom_b_nm),
        }
    )

    st.info(
        f"Custom index will use nearest available bands to "
        f"{custom_a_nm:.1f} nm and {custom_b_nm:.1f} nm."
    )

st.divider()

# ---------------------------------------------------------------------
# 4. OUTPUT DIRECTORY
# ---------------------------------------------------------------------

st.header("4. Output Directory")

if "batch_output_dir" not in st.session_state:
    st.session_state["batch_output_dir"] = str(
        Path("data")
        / "outputs"
        / f"batch_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

batch_output_dir = st.text_input(
    "Batch output directory",
    value=st.session_state["batch_output_dir"],
)

st.session_state["batch_output_dir"] = batch_output_dir

with st.expander("Review feature settings"):
    feature_settings_df = pd.DataFrame(
        {
            "setting": [
                "master_preprocessing",
                "feature_statistics",
                "common_indices",
                "custom_indices",
            ],
            "value": [
                batch_preprocess,
                ", ".join(feature_statistics),
                ", ".join(selected_common_indices) if selected_common_indices else "None",
                str(custom_indices) if custom_indices else "None",
            ],
        }
    )
    st.dataframe(feature_settings_df, use_container_width=True)

# ---------------------------------------------------------------------
# 5. RUN
# ---------------------------------------------------------------------

run_batch = st.button("Run batch processing", type="primary")

if run_batch:
    try:
        with st.spinner("Processing batch dataset..."):
            batch_result = run_batch_dataset_builder(
                root=dataset_root_path,
                output_dir=batch_output_dir,
                mode=batch_mode,
                max_samples=max_samples_to_use,
                segmentation_band=selected_band,
                segmentation_method=batch_segmentation_method,
                manual_threshold=manual_threshold,
                invert=invert_mask,
                left_border=left_border_cols,
                right_border=right_border_cols,
                min_size=min_size,
                fill_holes=fill_holes,
                keep_largest=keep_largest,
                preprocess=batch_preprocess,
                window_length=int(batch_window_length),
                polyorder=int(batch_polyorder),
                clip_output=clip_output,
                feature_statistics=feature_statistics,
                include_common_indices=include_common_indices,
                common_index_names=selected_common_indices,
                custom_indices=custom_indices,
            )

        st.session_state["batch_result"] = batch_result
        st.session_state["batch_preprocess"] = batch_preprocess

        st.success(
            f"Batch completed: {batch_result['successful_count']} successful, "
            f"{batch_result['failed_count']} failed."
        )

    except Exception as error:
        st.error("Batch processing failed.")
        st.exception(error)

if "batch_result" in st.session_state:
    batch_result = st.session_state["batch_result"]

    st.divider()
    st.header("5. Batch Results Preview")

    st.write(f"Output folder: `{batch_result['output_dir']}`")
    st.write(f"Batch summary: `{batch_result['summary_csv']}`")
    st.write(f"Master feature table: `{batch_result['master_csv']}`")

    if "engineered_csv" in batch_result:
        st.write(f"Engineered feature table: `{batch_result['engineered_csv']}`")

    if batch_result["failed_csv"] is not None:
        st.warning(f"Some samples failed. See: `{batch_result['failed_csv']}`")

    summary_df = batch_result["summary_df"]
    master_df = batch_result["master_df"]

    st.subheader("Batch Summary")
    st.dataframe(summary_df, use_container_width=True)

    st.subheader("Master Feature Table Preview")
    st.dataframe(master_df.head(), use_container_width=True)

    if "engineered_df" in batch_result:
        st.subheader("Engineered Feature Table Preview")
        st.dataframe(batch_result["engineered_df"].head(), use_container_width=True)

        st.subheader("Separate Feature CSV Tables")

    engineered_df = batch_result["engineered_df"]

    feature_export_tables = build_feature_export_tables(engineered_df)

    feature_export_paths = save_feature_export_tables(
        export_tables=feature_export_tables,
        output_dir=batch_result["output_dir"],
    )

    st.session_state["feature_export_tables"] = feature_export_tables
    st.session_state["feature_export_paths"] = {
        filename: str(path)
        for filename, path in feature_export_paths.items()
    }

    st.write(
        f"Saved separate feature tables to: "
        f"`{Path(batch_result['output_dir']) / 'feature_tables'}`"
    )

    feature_file_names = list(feature_export_tables.keys())

    selected_feature_file = st.selectbox(
        "Preview separate feature table",
        options=feature_file_names,
    )

    selected_feature_df = feature_export_tables[selected_feature_file]

    st.dataframe(
        selected_feature_df.head(),
        use_container_width=True,
    )

    st.caption(
        f"{selected_feature_file}: "
        f"{selected_feature_df.shape[0]} rows × {selected_feature_df.shape[1]} columns"
    )

    st.download_button(
        label=f"Download {selected_feature_file}",
        data=dataframe_to_csv_bytes(selected_feature_df),
        file_name=selected_feature_file,
        mime="text/csv",
    )

    with st.expander("Download all separate feature CSVs"):
        for filename, table in feature_export_tables.items():
            st.download_button(
                label=f"Download {filename}",
                data=dataframe_to_csv_bytes(table),
                file_name=filename,
                mime="text/csv",
                key=f"download_{filename}",
            )

    dl_col1, dl_col2, dl_col3 = st.columns(3)

    with dl_col1:
        st.download_button(
            label="Download batch summary CSV",
            data=dataframe_to_csv_bytes(summary_df),
            file_name="batch_summary.csv",
            mime="text/csv",
        )

    with dl_col2:
        st.download_button(
            label="Download master features CSV",
            data=dataframe_to_csv_bytes(master_df),
            file_name=f"master_features_{batch_preprocess}.csv",
            mime="text/csv",
        )

    with dl_col3:
        if "engineered_df" in batch_result:
            st.download_button(
                label="Download engineered features CSV",
                data=dataframe_to_csv_bytes(batch_result["engineered_df"]),
                file_name="engineered_features.csv",
                mime="text/csv",
            )

st.divider()

nav_col1, nav_col2 = st.columns(2)

with nav_col1:
    st.page_link(
        "pages/02_Preview_and_Segmentation.py",
        label="Back: Preview and Segmentation",
        icon="⬅️",
    )

with nav_col2:
    st.page_link(
        "pages/04_Label_Manager.py",
        label="Next: Label Manager",
        icon="➡️",
    )