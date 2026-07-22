from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from spectraflow.labels import (
    load_labels_csv,
    merge_features_with_labels,
    summarize_targets,
    save_modeling_dataset,
)
from ui.helpers import (
    dataframe_to_csv_bytes,
    require_session_keys,
)
from ui.feature_table_exports import (
    build_feature_export_tables,
    save_feature_export_tables,
)


st.set_page_config(
    page_title="Label Manager",
    page_icon="🏷️",
    layout="wide",
)

st.title("🏷️ 4. Label Manager")

st.markdown(
    """
    Select a feature table and merge it with a label/target CSV.

    This creates a clean `modeling_dataset.csv` for feature selection and modeling.
    """
)

st.divider()

require_session_keys(
    required_keys=["batch_result"],
    message="Run Batch Processing first.",
)

batch_result = st.session_state["batch_result"]
output_dir = Path(batch_result["output_dir"])

# ---------------------------------------------------------------------
# 1. SELECT FEATURE TABLE
# ---------------------------------------------------------------------

st.header("1. Select Feature Table")

feature_table_options = {}

# Rebuild separate feature tables if available from engineered features
if "feature_export_tables" not in st.session_state:
    if "engineered_df" in batch_result:
        feature_export_tables = build_feature_export_tables(batch_result["engineered_df"])

        feature_export_paths = save_feature_export_tables(
            export_tables=feature_export_tables,
            output_dir=output_dir,
        )

        st.session_state["feature_export_tables"] = feature_export_tables
        st.session_state["feature_export_paths"] = {
            filename: str(path)
            for filename, path in feature_export_paths.items()
        }

if "feature_export_tables" in st.session_state:
    for filename, table in st.session_state["feature_export_tables"].items():
        feature_table_options[f"Separate table: {filename}"] = table

if "engineered_df" in batch_result:
    feature_table_options["Full engineered_features.csv"] = batch_result["engineered_df"]

if "master_df" in batch_result:
    feature_table_options["Master spectrum feature table"] = batch_result["master_df"]

if len(feature_table_options) == 0:
    st.error("No feature tables found. Run Batch Processing first.")
    st.stop()

selected_feature_table_label = st.selectbox(
    "Choose feature table for label merging",
    options=list(feature_table_options.keys()),
)

feature_df = feature_table_options[selected_feature_table_label]

st.session_state["selected_feature_table_label"] = selected_feature_table_label
st.session_state["selected_feature_df"] = feature_df

st.write(
    f"Selected feature table: `{selected_feature_table_label}` "
    f"({feature_df.shape[0]} rows × {feature_df.shape[1]} columns)"
)

st.dataframe(feature_df.head(), use_container_width=True)

st.download_button(
    label="Download selected feature table",
    data=dataframe_to_csv_bytes(feature_df),
    file_name=selected_feature_table_label.replace("Separate table: ", "").replace(" ", "_") + ".csv",
    mime="text/csv",
)

st.divider()

# ---------------------------------------------------------------------
# 2. LOAD LABEL CSV
# ---------------------------------------------------------------------

st.header("2. Load Label / Target CSV")

label_source = st.radio(
    "How do you want to provide labels?",
    options=[
        "Use local CSV path",
        "Upload CSV file",
    ],
    horizontal=True,
)

labels_df = None

if label_source == "Use local CSV path":
    label_csv_path = st.text_input(
        "Label CSV path",
        value=st.session_state.get("label_csv_path", ""),
        placeholder="/Users/satyamkakkar/.../labels.csv",
    )

    load_labels_button = st.button("Load label CSV")

    if load_labels_button:
        if not label_csv_path:
            st.warning("Enter a label CSV path first.")
        else:
            try:
                labels_df = load_labels_csv(label_csv_path)
                st.session_state["label_csv_path"] = label_csv_path
                st.session_state["labels_df"] = labels_df
                st.success("Label CSV loaded.")
            except Exception as error:
                st.error("Could not load label CSV.")
                st.exception(error)

else:
    uploaded_label_file = st.file_uploader(
        "Upload label CSV",
        type=["csv"],
    )

    if uploaded_label_file is not None:
        try:
            labels_df = pd.read_csv(uploaded_label_file)
            st.session_state["labels_df"] = labels_df
            st.success("Uploaded label CSV loaded.")
        except Exception as error:
            st.error("Could not read uploaded label CSV.")
            st.exception(error)

if "labels_df" in st.session_state:
    labels_df = st.session_state["labels_df"]

if labels_df is None:
    st.info("Load a label CSV to continue.")
    st.stop()

st.subheader("Label CSV Preview")

st.write(f"Labels table: {labels_df.shape[0]} rows × {labels_df.shape[1]} columns")
st.dataframe(labels_df.head(), use_container_width=True)

st.divider()

# ---------------------------------------------------------------------
# 3. MERGE SETTINGS
# ---------------------------------------------------------------------

st.header("3. Merge Settings")

merge_col1, merge_col2 = st.columns(2)

with merge_col1:
    if "sample_id" in feature_df.columns:
        default_feature_id_index = list(feature_df.columns).index("sample_id")
    else:
        default_feature_id_index = 0

    feature_id_column = st.selectbox(
        "Feature table sample ID column",
        options=list(feature_df.columns),
        index=default_feature_id_index,
    )

with merge_col2:
    if "sample_id" in labels_df.columns:
        default_label_id_index = list(labels_df.columns).index("sample_id")
    else:
        default_label_id_index = 0

    label_id_column = st.selectbox(
        "Label table sample ID column",
        options=list(labels_df.columns),
        index=default_label_id_index,
    )

possible_target_columns = [
    col for col in labels_df.columns
    if col != label_id_column
]

target_columns = st.multiselect(
    "Target / label columns to include",
    options=possible_target_columns,
    default=possible_target_columns[:1] if len(possible_target_columns) > 0 else [],
)

clean_ids = st.checkbox(
    "Clean/standardize sample IDs before merging",
    value=True,
    help="Recommended for files like 118_M_1_01_VIEW1.ENVI/frame.hdr.",
)

if len(target_columns) == 0:
    st.warning("Select at least one target column.")

merge_button = st.button("Merge features with labels", type="primary")

if merge_button:
    if len(target_columns) == 0:
        st.warning("Select at least one target column first.")
    else:
        try:
            merged_df, merge_report = merge_features_with_labels(
                master_df=feature_df,
                labels_df=labels_df,
                feature_id_column=feature_id_column,
                label_id_column=label_id_column,
                target_columns=target_columns,
                clean_ids=clean_ids,
            )

            safe_feature_name = (
                selected_feature_table_label
                .replace("Separate table: ", "")
                .replace(".csv", "")
                .replace(" ", "_")
                .replace("/", "_")
            )

            modeling_output_path = output_dir / f"modeling_dataset_{safe_feature_name}.csv"

            save_modeling_dataset(
                merged_df=merged_df,
                output_path=modeling_output_path,
            )

            st.session_state["modeling_dataset_df"] = merged_df
            st.session_state["modeling_target_columns"] = target_columns
            st.session_state["modeling_output_path"] = str(modeling_output_path)
            st.session_state["label_merge_report"] = merge_report
            st.session_state["modeling_feature_source"] = selected_feature_table_label

            st.success("Features and labels merged successfully.")

        except Exception as error:
            st.error("Could not merge features with labels.")
            st.exception(error)

# ---------------------------------------------------------------------
# 4. MERGE RESULTS
# ---------------------------------------------------------------------

if "modeling_dataset_df" in st.session_state:
    merged_df = st.session_state["modeling_dataset_df"]
    merge_report = st.session_state["label_merge_report"]
    modeling_output_path = st.session_state["modeling_output_path"]
    modeling_target_columns = st.session_state["modeling_target_columns"]

    st.divider()
    st.header("4. Modeling Dataset")

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    metric_col1.metric("Feature rows", merge_report["feature_rows"])
    metric_col2.metric("Label rows", merge_report["label_rows"])
    metric_col3.metric("Matched samples", merge_report["matched_samples"])
    metric_col4.metric("Unmatched features", merge_report["features_without_labels"])

    st.write(f"Feature source: `{st.session_state.get('modeling_feature_source', 'unknown')}`")
    st.write(f"Saved modeling dataset: `{modeling_output_path}`")

    with st.expander("Show full merge report"):
        st.json(merge_report)

    if merge_report["features_without_labels"] > 0:
        with st.expander("Feature IDs without labels"):
            st.write(merge_report["feature_ids_without_labels"])

    if merge_report["labels_without_features"] > 0:
        with st.expander("Label IDs without matching features"):
            st.write(merge_report["label_ids_without_features"])

    st.subheader("Target Summary")

    try:
        target_summary_df = summarize_targets(
            merged_df=merged_df,
            target_columns=modeling_target_columns,
        )

        st.dataframe(target_summary_df, use_container_width=True)

    except Exception as error:
        st.warning("Could not summarize target columns.")
        st.exception(error)

    st.subheader("Modeling Dataset Preview")

    st.write(f"{merged_df.shape[0]} rows × {merged_df.shape[1]} columns")
    st.dataframe(merged_df.head(), use_container_width=True)

    st.download_button(
        label="Download modeling dataset CSV",
        data=dataframe_to_csv_bytes(merged_df),
        file_name=Path(modeling_output_path).name,
        mime="text/csv",
    )

    st.subheader("Target Distribution")

    selected_target_for_plot = st.selectbox(
        "Choose target to visualize",
        options=modeling_target_columns,
    )

    plot_df = merged_df.dropna(subset=[selected_target_for_plot]).copy()

    if plot_df.empty:
        st.warning("No non-missing values for this target.")
    else:
        if pd.api.types.is_numeric_dtype(plot_df[selected_target_for_plot]):
            fig_target = px.histogram(
                plot_df,
                x=selected_target_for_plot,
                title=f"Distribution of {selected_target_for_plot}",
            )
        else:
            counts_df = (
                plot_df[selected_target_for_plot]
                .astype(str)
                .value_counts()
                .reset_index()
            )
            counts_df.columns = [selected_target_for_plot, "count"]

            fig_target = px.bar(
                counts_df,
                x=selected_target_for_plot,
                y="count",
                title=f"Class counts for {selected_target_for_plot}",
            )

        st.plotly_chart(fig_target, use_container_width=True)

st.divider()

nav_col1, nav_col2 = st.columns(2)

with nav_col1:
    st.page_link(
        "pages/03_Batch_Processing.py",
        label="Back: Batch Processing",
        icon="⬅️",
    )

with nav_col2:
    st.page_link(
        "pages/05_Feature_Selection.py",
        label="Next: Feature Selection",
        icon="➡️",
    )