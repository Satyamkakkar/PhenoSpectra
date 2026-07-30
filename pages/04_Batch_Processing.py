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

from ui.theme import apply_theme, page_header


st.set_page_config(
    page_title="Batch Processing",
    page_icon="",
    layout="wide",
)

apply_theme()

page_header(
    title="Batch Processing",
    subtitle=(
        "Process all prepared samples using the selected mask, preprocessing, "
        "and feature extraction settings."
    ),
)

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

st.header("2. Spectral Preprocessing")

st.markdown(
    "Choose how spectra should be cleaned before extracting features from each sample. "
    "These settings will be applied consistently across the full dataset."
)

batch_pre_col1, batch_pre_col2 = st.columns([1.1, 2])

with batch_pre_col1:
    batch_preprocess = st.selectbox(
        "Spectral preprocessing method",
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
        help=(
            "This selected method will be applied to each sample spectrum before "
            "creating the feature tables for modeling."
        ),
    )

with batch_pre_col2:
    if batch_preprocess == "savgol":
        sg_col1, sg_col2 = st.columns(2)

        with sg_col1:
            batch_window_length = st.slider(
                "SavGol window length",
                min_value=5,
                max_value=51,
                value=int(savgol_window),
                step=2,
                help="Smoothing window size. This must be an odd number.",
            )

        max_polyorder = min(5, int(batch_window_length) - 1)
        default_polyorder = min(int(savgol_polyorder), max_polyorder)

        with sg_col2:
            batch_polyorder = st.slider(
                "SavGol polyorder",
                min_value=1,
                max_value=max_polyorder,
                value=default_polyorder,
                step=1,
                help="Polynomial order used inside the Savitzky-Golay smoothing window.",
            )

    else:
        # These values are still defined because downstream functions may expect them,
        # but they are only used when SavGol is selected.
        batch_window_length = int(savgol_window)
        batch_polyorder = int(savgol_polyorder)

        method_descriptions = {
            "raw": "No spectral correction will be applied before feature extraction.",
            "snv": "SNV correction will be applied before feature extraction.",
            "msc": "MSC correction will be applied before feature extraction.",
            "first_derivative": "First derivative spectra will be used for feature extraction.",
            "second_derivative": "Second derivative spectra will be used for feature extraction.",
            "minmax": "Each spectrum will be scaled using min-max normalization before feature extraction.",
            "area": "Each spectrum will be area-normalized before feature extraction.",
        }

        st.caption(method_descriptions.get(batch_preprocess, "Selected preprocessing method will be applied."))

st.caption(
    f"Feature tables generated in this batch run will use `{batch_preprocess}`-processed spectra."
)

st.divider()

# ---------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------------------

st.header("3. Feature Engineering")

st.markdown(
    "Select the spectral summaries and index-based features you want to generate for modeling."
)

st.markdown(
    "For a first run, start with mean and standard deviation. Add vegetation or spectral indices "
    "when they are relevant to the sensor range and biological question."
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

run_batch = st.button("Process Dataset", type="primary")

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
    st.header("5. Batch Results")

    summary_df = batch_result["summary_df"]
    master_df = batch_result["master_df"]
    engineered_df = batch_result.get("engineered_df")

    # Build and save separate feature tables, but do not display paths/tables by default.
    if engineered_df is not None:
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
    else:
        feature_export_tables = {}
        feature_export_paths = {}

    processed_samples = int(batch_result.get("successful_count", 0))
    failed_samples = int(batch_result.get("failed_count", 0))

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric("Processed samples", processed_samples)
    metric_col2.metric(
        "Master feature table",
        "Ready" if isinstance(master_df, pd.DataFrame) else "Not found",
    )
    metric_col3.metric(
        "Engineered features",
        "Ready" if isinstance(engineered_df, pd.DataFrame) else "Not found",
    )

    if failed_samples == 0:
        st.success("Batch processing completed successfully.")
    else:
        st.warning(
            f"Batch processing completed, but {failed_samples} sample(s) failed. "
            "Open File locations or Batch summary for details."
        )

    overview_tab, download_tab, table_tab, separate_table_tab, location_tab = st.tabs(
        [
            "Overview",
            "Download files",
            "Show tables",
            "Separate feature tables",
            "File locations",
        ]
    )

    with overview_tab:
        st.markdown(
            """
            Batch processing has generated the feature tables needed for label merging,
            feature selection, modeling, and final result export.
            """
        )

        st.page_link(
            "pages/05_Label_Manager.py",
            label="Next: Label Manager",
        )

    with download_tab:
        st.markdown("Download the main batch output tables.")

        dl_col1, dl_col2, dl_col3 = st.columns(3)

        with dl_col1:
            st.download_button(
                label="Download batch summary",
                data=dataframe_to_csv_bytes(summary_df),
                file_name="batch_summary.csv",
                mime="text/csv",
                key="download_batch_summary_clean",
            )

        with dl_col2:
            st.download_button(
                label="Download master feature table",
                data=dataframe_to_csv_bytes(master_df),
                file_name=f"master_features_{batch_preprocess}.csv",
                mime="text/csv",
                key="download_master_features_clean",
            )

        with dl_col3:
            if isinstance(engineered_df, pd.DataFrame):
                st.download_button(
                    label="Download engineered features",
                    data=dataframe_to_csv_bytes(engineered_df),
                    file_name="engineered_features.csv",
                    mime="text/csv",
                    key="download_engineered_features_clean",
                )

    with table_tab:
        st.markdown("Preview generated tables only when needed.")

        table_choice = st.selectbox(
            "Choose table to preview",
            options=[
                "Batch summary",
                "Master feature table",
                "Engineered feature table",
            ],
            key="batch_results_table_choice_clean",
        )

        if table_choice == "Batch summary":
            compact_summary_df = summary_df.drop(
                columns=[
                    col for col in summary_df.columns
                    if "path" in col.lower()
                    or "folder" in col.lower()
                    or "csv" in col.lower()
                    or "hdr" in col.lower()
                ],
                errors="ignore",
            )

            st.dataframe(
                compact_summary_df.head(50),
                use_container_width=True,
            )

            with st.expander("Show full batch summary with file paths", expanded=False):
                st.dataframe(summary_df.head(50), use_container_width=True)

        elif table_choice == "Master feature table":
            compact_master_df = master_df.drop(
                columns=[
                    col for col in master_df.columns
                    if "path" in col.lower()
                    or "folder" in col.lower()
                    or "hdr" in col.lower()
                ],
                errors="ignore",
            )

            st.dataframe(
                compact_master_df.head(20),
                use_container_width=True,
            )

            with st.expander("Show full master feature table", expanded=False):
                st.dataframe(master_df.head(20), use_container_width=True)

        else:
            if isinstance(engineered_df, pd.DataFrame):
                st.dataframe(
                    engineered_df.head(20),
                    use_container_width=True,
                )
            else:
                st.info("Engineered feature table is not available.")

    with separate_table_tab:
        if not isinstance(feature_export_tables, dict) or len(feature_export_tables) == 0:
            st.info("Separate feature tables are not available for this batch run.")
        else:
            st.markdown(
                "Preview or download individual feature groups such as mean spectra, "
                "standard deviation spectra, indices, or selected feature tables."
            )

            feature_file_names = sorted(feature_export_tables.keys())

            selected_feature_file = st.selectbox(
                "Choose separate feature table",
                options=feature_file_names,
                key="selected_separate_feature_table_clean",
            )

            selected_feature_df = feature_export_tables[selected_feature_file]

            st.dataframe(
                selected_feature_df.head(20),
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
                key=f"download_selected_feature_table_{selected_feature_file}",
            )

            with st.expander("Download all separate feature tables", expanded=False):
                for filename, table in feature_export_tables.items():
                    st.download_button(
                        label=f"Download {filename}",
                        data=dataframe_to_csv_bytes(table),
                        file_name=filename,
                        mime="text/csv",
                        key=f"download_all_feature_table_{filename}",
                    )

            with st.expander("Show selected feature table file location", expanded=False):
                selected_path = st.session_state.get("feature_export_paths", {}).get(
                    selected_feature_file
                )

                if selected_path:
                    st.code(selected_path, language="text")
                else:
                    st.info("File location is not available.")

    with location_tab:
        st.markdown("Internal output locations for this batch run.")

        st.code(
            f"Output folder:\n{batch_result['output_dir']}",
            language="text",
        )

        st.code(
            f"Batch summary CSV:\n{batch_result['summary_csv']}",
            language="text",
        )

        st.code(
            f"Master feature table:\n{batch_result['master_csv']}",
            language="text",
        )

        if "engineered_csv" in batch_result:
            st.code(
                f"Engineered feature table:\n{batch_result['engineered_csv']}",
                language="text",
            )

        if batch_result["failed_csv"] is not None:
            st.code(
                f"Failed samples CSV:\n{batch_result['failed_csv']}",
                language="text",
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
        "pages/05_Label_Manager.py",
        label="Next: Label Manager",
        icon="➡️",
    )