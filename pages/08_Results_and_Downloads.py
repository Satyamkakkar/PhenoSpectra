from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.helpers import (
    dataframe_to_csv_bytes,
    require_session_keys,
)

from ui.spectral_overview import render_dataset_spectral_overview

st.set_page_config(
    page_title="Results and Downloads",
    page_icon="📦",
    layout="wide",
)

st.title("📦 7. Results and Downloads")

st.markdown(
    """
    Review generated outputs, inspect processed samples, and download important result files.
    """
)


st.divider()

render_dataset_spectral_overview()

st.divider()

require_session_keys(
    required_keys=["batch_result"],
    message="Run Batch Processing first.",
)

batch_result = st.session_state["batch_result"]
output_dir = Path(batch_result["output_dir"]).expanduser().resolve()


# ---------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------

def read_file_bytes(path: str | Path) -> bytes:
    path = Path(path)
    return path.read_bytes()


def file_size_kb(path: str | Path) -> float:
    path = Path(path)
    return path.stat().st_size / 1024


def safe_read_csv(path: str | Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def make_widget_key(prefix: str, value: str | Path) -> str:
    """
    Streamlit needs unique keys when multiple widgets have similar labels/data.
    This helper makes safe widget keys from paths or filenames.
    """
    safe_value = (
        str(value)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(".", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .replace("(", "_")
        .replace(")", "_")
        .replace("[", "_")
        .replace("]", "_")
    )
    return f"{prefix}_{safe_value}"


# ---------------------------------------------------------------------
# 1. OUTPUT SUMMARY
# ---------------------------------------------------------------------

st.header("1. Output Folder Summary")

summary_col1, summary_col2, summary_col3 = st.columns(3)

summary_col1.metric("Successful samples", batch_result.get("successful_count", "NA"))
summary_col2.metric("Failed samples", batch_result.get("failed_count", "NA"))
summary_col3.metric("Output exists", output_dir.exists())

st.write(f"Output folder: `{output_dir}`")

if not output_dir.exists():
    st.error("Output folder does not exist.")
    st.stop()

st.divider()


# ---------------------------------------------------------------------
# 2. IMPORTANT DOWNLOADS
# ---------------------------------------------------------------------

st.header("2. Important Downloads")

important_files = {}

if batch_result.get("summary_csv") is not None:
    important_files["batch_summary.csv"] = Path(batch_result["summary_csv"])

if batch_result.get("master_csv") is not None:
    important_files[Path(batch_result["master_csv"]).name] = Path(
        batch_result["master_csv"]
    )

if batch_result.get("engineered_csv") is not None:
    important_files["engineered_features.csv"] = Path(batch_result["engineered_csv"])

if batch_result.get("failed_csv") is not None:
    important_files["failed_samples.csv"] = Path(batch_result["failed_csv"])

if "modeling_output_path" in st.session_state:
    important_files[Path(st.session_state["modeling_output_path"]).name] = Path(
        st.session_state["modeling_output_path"]
    )

if "feature_ranking_output_path" in st.session_state:
    important_files[Path(st.session_state["feature_ranking_output_path"]).name] = Path(
        st.session_state["feature_ranking_output_path"]
    )

if "modeling_saved_paths" in st.session_state:
    modeling_saved_paths = st.session_state["modeling_saved_paths"]

    for key, path in modeling_saved_paths.items():
        if path is not None:
            important_files[Path(path).name] = Path(path)

if "feature_export_paths" in st.session_state:
    for filename, path in st.session_state["feature_export_paths"].items():
        important_files[filename] = Path(path)

if len(important_files) == 0:
    st.info("No important files found yet.")
else:
    download_rows = []

    for filename, path in important_files.items():
        path = Path(path)

        download_rows.append(
            {
                "file": filename,
                "exists": path.exists(),
                "size_kb": round(file_size_kb(path), 2) if path.exists() else None,
                "path": str(path),
            }
        )

    important_df = pd.DataFrame(download_rows)
    st.dataframe(important_df, use_container_width=True)

    st.subheader("Download Selected Important File")

    existing_files = {
        filename: path
        for filename, path in important_files.items()
        if Path(path).exists()
    }

    if len(existing_files) > 0:
        selected_important_file = st.selectbox(
            "Choose important file",
            options=list(existing_files.keys()),
            key="select_important_file",
        )

        selected_path = existing_files[selected_important_file]

        st.download_button(
            label=f"Download {selected_important_file}",
            data=read_file_bytes(selected_path),
            file_name=selected_important_file,
            mime=(
                "text/csv"
                if selected_important_file.endswith(".csv")
                else "application/octet-stream"
            ),
            key=make_widget_key("download_important", selected_important_file),
        )

        if selected_important_file.endswith(".csv"):
            preview_df = safe_read_csv(selected_path)

            if preview_df is not None:
                st.subheader("Selected File Preview")
                st.write(f"{preview_df.shape[0]} rows × {preview_df.shape[1]} columns")
                st.dataframe(preview_df.head(20), use_container_width=True)

st.divider()


# ---------------------------------------------------------------------
# 3. SEPARATE FEATURE TABLES
# ---------------------------------------------------------------------

st.header("3. Separate Feature Tables")

if "feature_export_tables" in st.session_state:
    feature_export_tables = st.session_state["feature_export_tables"]

    feature_file = st.selectbox(
        "Choose feature table to inspect",
        options=list(feature_export_tables.keys()),
        key="select_feature_export_table",
    )

    feature_df = feature_export_tables[feature_file]

    st.write(
        f"`{feature_file}`: {feature_df.shape[0]} rows × {feature_df.shape[1]} columns"
    )

    st.dataframe(feature_df.head(20), use_container_width=True)

    st.download_button(
        label=f"Download {feature_file}",
        data=dataframe_to_csv_bytes(feature_df),
        file_name=feature_file,
        mime="text/csv",
        key=make_widget_key("download_feature_table_selected", feature_file),
    )

    with st.expander("Download all separate feature tables"):
        for filename, table in feature_export_tables.items():
            st.download_button(
                label=f"Download {filename}",
                data=dataframe_to_csv_bytes(table),
                file_name=filename,
                mime="text/csv",
                key=make_widget_key("download_all_feature_tables", filename),
            )

else:
    feature_tables_dir = output_dir / "feature_tables"

    if feature_tables_dir.exists():
        feature_csvs = sorted(feature_tables_dir.glob("*.csv"))

        if len(feature_csvs) > 0:
            selected_feature_csv = st.selectbox(
                "Choose saved feature table",
                options=[path.name for path in feature_csvs],
                key="select_saved_feature_table",
            )

            selected_path = feature_tables_dir / selected_feature_csv
            selected_df = pd.read_csv(selected_path)

            st.write(
                f"`{selected_feature_csv}`: "
                f"{selected_df.shape[0]} rows × {selected_df.shape[1]} columns"
            )

            st.dataframe(selected_df.head(20), use_container_width=True)

            st.download_button(
                label=f"Download {selected_feature_csv}",
                data=read_file_bytes(selected_path),
                file_name=selected_feature_csv,
                mime="text/csv",
                key=make_widget_key("download_saved_feature_table", selected_feature_csv),
            )
        else:
            st.info("No separate feature table CSVs found.")
    else:
        st.info("No separate feature tables found yet.")

st.divider()


# ---------------------------------------------------------------------
# 4. INSPECT PROCESSED SAMPLE
# ---------------------------------------------------------------------

st.header("4. Inspect Processed Sample")

summary_df = batch_result.get("summary_df")

if summary_df is None:
    summary_path = batch_result.get("summary_csv")

    if summary_path is not None and Path(summary_path).exists():
        summary_df = pd.read_csv(summary_path)

if summary_df is None or summary_df.empty:
    st.info("No batch summary available.")
else:
    sample_options = summary_df["sample_id"].astype(str).tolist()

    selected_sample_id = st.selectbox(
        "Choose processed sample",
        options=sample_options,
        key="select_processed_sample",
    )

    selected_row = summary_df[
        summary_df["sample_id"].astype(str) == selected_sample_id
    ].iloc[0]

    st.write(f"Selected sample: `{selected_sample_id}`")

    with st.expander("Show sample processing summary"):
        st.write(selected_row.to_frame("value"))

    spectrum_csv = selected_row.get("spectrum_csv", None)

    if spectrum_csv is not None and pd.notna(spectrum_csv):
        sample_output_dir = Path(spectrum_csv).expanduser().resolve().parent
    else:
        sample_output_dir = output_dir / selected_sample_id

    st.write(f"Sample output folder: `{sample_output_dir}`")

    image_paths = {
        "Segmentation band": sample_output_dir / "segmentation_band.png",
        "Mask": sample_output_dir / "mask.png",
        "Overlay": sample_output_dir / "overlay.png",
    }

    image_col1, image_col2, image_col3 = st.columns(3)

    for col, (label, image_path) in zip(
        [image_col1, image_col2, image_col3],
        image_paths.items(),
    ):
        with col:
            if image_path.exists():
                st.image(
                    str(image_path),
                    caption=label,
                    use_container_width=True,
                )

                st.download_button(
                    label=f"Download {label}",
                    data=read_file_bytes(image_path),
                    file_name=image_path.name,
                    mime="application/octet-stream",
                    key=make_widget_key(
                        f"download_sample_image_{label}",
                        f"{selected_sample_id}_{image_path.name}",
                    ),
                )
            else:
                st.warning(f"{label} image not found.")

    if spectrum_csv is not None and pd.notna(spectrum_csv):
        spectrum_path = Path(spectrum_csv)

        if spectrum_path.exists():
            spectrum_df = pd.read_csv(spectrum_path)

            st.subheader("Mean Spectrum")

            if "wavelength_nm" in spectrum_df.columns:
                x_col = "wavelength_nm"
                x_label = "Wavelength (nm)"
            else:
                x_col = "band_index"
                x_label = "Band index"

            y_col = (
                "mean_intensity"
                if "mean_intensity" in spectrum_df.columns
                else spectrum_df.columns[-1]
            )

            fig_spectrum = px.line(
                spectrum_df,
                x=x_col,
                y=y_col,
                title=f"Mean spectrum — {selected_sample_id}",
                labels={
                    x_col: x_label,
                    y_col: "Mean intensity / reflectance",
                },
            )

            st.plotly_chart(fig_spectrum, use_container_width=True)

            st.download_button(
                label="Download this sample mean spectrum CSV",
                data=read_file_bytes(spectrum_path),
                file_name=f"{selected_sample_id}_mean_spectrum.csv",
                mime="text/csv",
                key=make_widget_key(
                    "download_sample_mean_spectrum",
                    f"{selected_sample_id}_{spectrum_path.name}",
                ),
            )

            with st.expander("Show spectrum table"):
                st.dataframe(spectrum_df, use_container_width=True)
        else:
            st.warning("Spectrum CSV not found for this sample.")

st.divider()


# ---------------------------------------------------------------------
# 5. ALL GENERATED FILES
# ---------------------------------------------------------------------

st.header("5. All Generated Files")

all_files = sorted(
    [
        path
        for path in output_dir.rglob("*")
        if path.is_file()
    ]
)

if len(all_files) == 0:
    st.info("No files found in output folder.")
else:
    file_rows = []

    for path in all_files:
        file_rows.append(
            {
                "file": path.name,
                "extension": path.suffix,
                "size_kb": round(file_size_kb(path), 2),
                "relative_path": str(path.relative_to(output_dir)),
                "full_path": str(path),
            }
        )

    all_files_df = pd.DataFrame(file_rows)

    st.dataframe(all_files_df, use_container_width=True)

    selected_generated_file = st.selectbox(
        "Preview/download generated file",
        options=all_files_df["relative_path"].tolist(),
        key="select_generated_file",
    )

    selected_generated_path = output_dir / selected_generated_file

    if selected_generated_path.suffix.lower() == ".csv":
        selected_generated_df = pd.read_csv(selected_generated_path)

        st.write(
            f"`{selected_generated_file}`: "
            f"{selected_generated_df.shape[0]} rows × {selected_generated_df.shape[1]} columns"
        )

        st.dataframe(selected_generated_df.head(20), use_container_width=True)

        st.download_button(
            label=f"Download {selected_generated_path.name}",
            data=read_file_bytes(selected_generated_path),
            file_name=selected_generated_path.name,
            mime="text/csv",
            key=make_widget_key("download_generated_csv", selected_generated_file),
        )

    elif selected_generated_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
        st.image(
            str(selected_generated_path),
            caption=selected_generated_file,
            use_container_width=True,
        )

        st.download_button(
            label=f"Download {selected_generated_path.name}",
            data=read_file_bytes(selected_generated_path),
            file_name=selected_generated_path.name,
            mime="application/octet-stream",
            key=make_widget_key("download_generated_image", selected_generated_file),
        )

    else:
        st.download_button(
            label=f"Download {selected_generated_path.name}",
            data=read_file_bytes(selected_generated_path),
            file_name=selected_generated_path.name,
            mime="application/octet-stream",
            key=make_widget_key("download_generated_other", selected_generated_file),
        )

st.divider()


# ---------------------------------------------------------------------
# NAVIGATION
# ---------------------------------------------------------------------

nav_col1, nav_col2 = st.columns(2)

with nav_col1:
    st.page_link(
        "pages/07_Modeling_Studio.py",
        label="Back: Modeling Studio",
        icon="⬅️",
    )

with nav_col2:
    st.page_link(
        "pages/01_Dataset_Loader.py",
        label="Start New Workflow",
        icon="🔁",
    )