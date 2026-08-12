from __future__ import annotations

from ui.theme import apply_theme, page_header

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from spectraflow.batch import find_sample_hdrs, sample_id_from_path
from spectraflow.dataset_importer import (
    find_supported_files,
    import_dataset_to_spectraflow,
)
from ui.helpers import resolve_batch_mode


st.set_page_config(
    page_title="Dataset Setup",
    page_icon="",
    layout="wide",
)

apply_theme()

page_header(
    title="Dataset Setup",
    subtitle=(
        "Prepare hyperspectral datasets for the PhenoSpectra workflow. "
        "Use ENVI files directly, or standardize NumPy and MATLAB arrays into the working format."
    ),
)

st.divider()


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def parse_extensions(value: str):
    extensions = set()

    for item in value.split(","):
        item = item.strip().lower()

        if not item:
            continue

        if not item.startswith("."):
            item = f".{item}"

        extensions.add(item)

    return extensions


def make_default_output_folder() -> str:
    return str(
        Path("data")
        / "outputs"
        / f"standardized_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )


def scan_and_store_hdr_dataset(
    dataset_root_path: Path,
    batch_mode: str,
    data_mode: str,
    max_samples_to_use: int,
    clip_output: bool,
):
    all_sample_hdrs = find_sample_hdrs(dataset_root_path)

    if len(all_sample_hdrs) == 0:
        raise FileNotFoundError("No sample `.hdr` files found.")

    sample_hdrs = all_sample_hdrs[: int(max_samples_to_use)]

    st.session_state["dataset_root"] = str(dataset_root_path)
    st.session_state["batch_mode"] = batch_mode
    st.session_state["data_mode"] = data_mode
    st.session_state["max_samples_to_use"] = int(max_samples_to_use)
    st.session_state["clip_output"] = bool(clip_output)
    st.session_state["all_sample_hdrs"] = [str(p) for p in all_sample_hdrs]
    st.session_state["sample_hdrs"] = [str(p) for p in sample_hdrs]

def store_import_result_and_scan(
    import_result: dict,
    max_samples_to_use: int,
):
    """
    Store standardization result, verify converted .hdr files exist,
    then scan the standardized ENVI folder.
    """
    st.session_state["import_result"] = import_result
    st.session_state["label_csv_path"] = str(import_result["labels_path"])

    converted_count = int(import_result.get("converted_count", 0))
    failed_count = int(import_result.get("failed_count", 0))

    if converted_count == 0:
        st.error(
            "Dataset standardization finished, but zero files were converted. "
            "So no `.hdr` files were created."
        )

        st.write(f"Failed files: `{failed_count}`")
        st.write(f"Summary CSV: `{import_result['summary_path']}`")

        if "summary_df" in import_result:
            st.subheader("Standardization Error Summary")
            st.dataframe(import_result["summary_df"], use_container_width=True)

        st.stop()

    envi_root = Path(import_result["envi_samples_root"]).expanduser().resolve()

    hdr_files = sorted(envi_root.rglob("*.hdr")) + sorted(envi_root.rglob("*.HDR"))

    if len(hdr_files) == 0:
        st.error(
            "Files were marked as converted, but no `.hdr` files were found "
            "inside the standardized ENVI folder."
        )

        st.write(f"Expected ENVI folder: `{envi_root}`")

        if "summary_df" in import_result:
            st.subheader("Standardization Summary")
            st.dataframe(import_result["summary_df"], use_container_width=True)

        st.stop()

    scan_and_store_hdr_dataset(
        dataset_root_path=envi_root,
        batch_mode="calibrated",
        data_mode="Already calibrated cube",
        max_samples_to_use=int(max_samples_to_use),
        clip_output=True,
    )


# ---------------------------------------------------------------------
# 1. DATASET SOURCE
# ---------------------------------------------------------------------

st.header("1. Dataset Source")

source_root = st.text_input(
    "Dataset source folder",
    value=st.session_state.get("source_root", st.session_state.get("dataset_root", "")),
    placeholder="/Users/satyamkakkar/.../dataset_folder",
)

format_choice = st.selectbox(
    "Current dataset format",
    options=[
        "Auto-detect supported format",
        "ENVI / SpectraFlow-ready (.hdr)",
        "NumPy array files (.npy)",
        "Compressed NumPy files (.npz)",
        "MATLAB files (.mat)",
    ],
    index=0,
)

max_samples_to_use = st.number_input(
    "Max samples/files to prepare",
    min_value=1,
    max_value=10000,
    value=int(st.session_state.get("max_samples_to_use", 10)),
    step=1,
    help="Use a small number first for testing. Increase when the workflow looks correct.",
)

st.divider()


# ---------------------------------------------------------------------
# 2. DATASET MODE / STANDARDIZATION SETTINGS
# ---------------------------------------------------------------------

st.header("2. Preparation Settings")

is_hdr_mode = format_choice == "ENVI / SpectraFlow-ready (.hdr)"

if is_hdr_mode:
    st.subheader("ENVI Dataset Settings")

    data_mode = st.radio(
        "Data mode",
        options=[
            "Already calibrated cube",
            "Raw cube with white/dark references",
        ],
        horizontal=True,
        index=1 if st.session_state.get("batch_mode") == "raw" else 0,
    )

    batch_mode = resolve_batch_mode(data_mode)

    clip_output = st.checkbox(
        "Clip calibrated reflectance to 0–1",
        value=bool(st.session_state.get("clip_output", True)),
    )

    st.info(
        "This dataset is already in the standard working format. No conversion will be done."
    )

else:
    st.subheader("Standardization Settings")

    st.info(
        "These files will be standardized into SpectraFlow-compatible ENVI `.hdr` files. "
        "After that, all downstream pages will work the same way."
    )

    data_mode = "Already calibrated cube"
    batch_mode = "calibrated"
    clip_output = True

    if "standardized_output_root" not in st.session_state:
        st.session_state["standardized_output_root"] = make_default_output_folder()

    standardized_output_root = st.text_input(
        "Standardized output folder",
        value=st.session_state["standardized_output_root"],
    )

    st.session_state["standardized_output_root"] = standardized_output_root

    if format_choice == "Auto-detect supported format":
        default_extensions = ".npy,.npz,.mat"
    elif format_choice == "NumPy array files (.npy)":
        default_extensions = ".npy"
    elif format_choice == "Compressed NumPy files (.npz)":
        default_extensions = ".npz"
    elif format_choice == "MATLAB files (.mat)":
        default_extensions = ".mat"
    else:
        default_extensions = ".npy,.npz,.mat"

    with st.expander("Advanced standardization settings"):
        extensions_text = st.text_input(
            "File extensions to standardize",
            value=default_extensions,
            help="Comma-separated extensions.",
        )

        std_col1, std_col2, std_col3 = st.columns(3)

        with std_col1:
            spectral_axis = st.selectbox(
                "Spectral axis",
                options=["auto", "first", "middle", "last"],
                index=0,
                help="Use auto first. If preview looks wrong, rerun with manual axis.",
            )

        with std_col2:
            expected_bands_value = st.text_input(
                "Expected bands",
                value="",
                placeholder="Example: 224",
                help="Optional. Helps identify the spectral dimension.",
            )

        with std_col3:
            array_key = st.text_input(
                "Array key for .npz/.mat",
                value="",
                help="Optional. Leave blank to auto-detect the first 3D array.",
            )
        allow_pickle = st.checkbox(
            "Allow trusted pickled NumPy files",
            value=False,
            help=(
                "Only enable this for datasets you trust. Some public datasets store .npy files "
                "as Python object/pickled arrays. This allows SpectraFlow to extract the actual 3D cube."
            ),
        )

        wave_col1, wave_col2, wave_col3 = st.columns(3)

        with wave_col1:
            wavelength_start_text = st.text_input(
                "Wavelength start nm",
                value="",
                placeholder="Example: 400",
            )

        with wave_col2:
            wavelength_end_text = st.text_input(
                "Wavelength end nm",
                value="",
                placeholder="Example: 1000",
            )

        with wave_col3:
            wavelength_file = st.text_input(
                "Wavelength file path",
                value="",
                placeholder="Optional CSV/TXT wavelength list",
            )

        label_col1, label_col2 = st.columns(2)

        with label_col1:
            label_from_parent = st.checkbox(
                "Infer class label from parent folder",
                value=True,
                help="Useful when folders are class names like soybean/, kochia/, healthy/, diseased/.",
            )

        with label_col2:
            label_parent_level = st.number_input(
                "Label parent level",
                min_value=1,
                max_value=5,
                value=1,
                step=1,
                help="1 = immediate parent folder, 2 = grandparent folder.",
            )

        overwrite_standardized = st.checkbox(
            "Overwrite existing standardized files",
            value=True,
        )

st.divider()


# ---------------------------------------------------------------------
# 3. PREPARE DATASET
# ---------------------------------------------------------------------

st.header("3. Prepare Dataset")

prepare_button = st.button("Prepare dataset for PhenoSpectra", type="primary")

if prepare_button:
    if not source_root:
        st.warning("Enter a dataset source folder first.")
        st.stop()

    try:
        source_root_path = Path(source_root).expanduser().resolve()

        if not source_root_path.exists():
            st.error("Dataset source folder does not exist.")
            st.stop()

        st.session_state["source_root"] = str(source_root_path)
        st.session_state["source_format_choice"] = format_choice

        # -------------------------------------------------------------
        # Case 1: ENVI/SpectraFlow-ready dataset
        # -------------------------------------------------------------
        if format_choice == "ENVI / SpectraFlow-ready (.hdr)":
            with st.spinner("Scanning ENVI dataset..."):
                scan_and_store_hdr_dataset(
                    dataset_root_path=source_root_path,
                    batch_mode=batch_mode,
                    data_mode=data_mode,
                    max_samples_to_use=int(max_samples_to_use),
                    clip_output=bool(clip_output),
                )

            st.success("ENVI dataset prepared successfully.")

        # -------------------------------------------------------------
        # Case 2: Auto-detect
        # -------------------------------------------------------------
        elif format_choice == "Auto-detect supported format":
            hdr_files = find_sample_hdrs(source_root_path)
            array_files = find_supported_files(
                input_root=source_root_path,
                extensions=parse_extensions(extensions_text),
            )

            if len(hdr_files) > 0 and len(array_files) == 0:
                with st.spinner("Detected ENVI files. Scanning directly..."):
                    scan_and_store_hdr_dataset(
                        dataset_root_path=source_root_path,
                        batch_mode="calibrated",
                        data_mode="Already calibrated cube",
                        max_samples_to_use=int(max_samples_to_use),
                        clip_output=True,
                    )

                st.success("Detected and prepared ENVI dataset.")

            elif len(array_files) > 0:
                expected_bands = (
                    int(expected_bands_value)
                    if expected_bands_value.strip() != ""
                    else None
                )

                wavelength_start = (
                    float(wavelength_start_text)
                    if wavelength_start_text.strip() != ""
                    else None
                )

                wavelength_end = (
                    float(wavelength_end_text)
                    if wavelength_end_text.strip() != ""
                    else None
                )

                wavelength_file_value = (
                    wavelength_file
                    if wavelength_file.strip() != ""
                    else None
                )

                array_key_value = (
                    array_key
                    if array_key.strip() != ""
                    else None
                )

                with st.spinner("Standardizing dataset to SpectraFlow ENVI format..."):
                    import_result = import_dataset_to_spectraflow(
                        input_root=source_root_path,
                        output_root=standardized_output_root,
                        extensions=parse_extensions(extensions_text),
                        max_files=int(max_samples_to_use),
                        spectral_axis=spectral_axis,
                        expected_bands=expected_bands,
                        wavelength_start=wavelength_start,
                        wavelength_end=wavelength_end,
                        wavelength_file=wavelength_file_value,
                        array_key=array_key_value,
                        label_from_parent=bool(label_from_parent),
                        label_parent_level=int(label_parent_level),
                        overwrite=bool(overwrite_standardized),
                        allow_pickle=bool(allow_pickle),
                    )

                store_import_result_and_scan(
                    import_result=import_result,
                    max_samples_to_use=int(max_samples_to_use),
                )
                st.success("Dataset standardized and prepared successfully.")

            else:
                st.error(
                    "No supported `.hdr`, `.npy`, `.npz`, or `.mat` files were found."
                )

        # -------------------------------------------------------------
        # Case 3: User selected array format directly
        # -------------------------------------------------------------
        else:
            expected_bands = (
                int(expected_bands_value)
                if expected_bands_value.strip() != ""
                else None
            )

            wavelength_start = (
                float(wavelength_start_text)
                if wavelength_start_text.strip() != ""
                else None
            )

            wavelength_end = (
                float(wavelength_end_text)
                if wavelength_end_text.strip() != ""
                else None
            )

            wavelength_file_value = (
                wavelength_file
                if wavelength_file.strip() != ""
                else None
            )

            array_key_value = (
                array_key
                if array_key.strip() != ""
                else None
            )

            with st.spinner("Standardizing dataset to SpectraFlow ENVI format..."):
                import_result = import_dataset_to_spectraflow(
                    input_root=source_root_path,
                    output_root=standardized_output_root,
                    extensions=parse_extensions(extensions_text),
                    max_files=int(max_samples_to_use),
                    spectral_axis=spectral_axis,
                    expected_bands=expected_bands,
                    wavelength_start=wavelength_start,
                    wavelength_end=wavelength_end,
                    wavelength_file=wavelength_file_value,
                    array_key=array_key_value,
                    label_from_parent=bool(label_from_parent),
                    label_parent_level=int(label_parent_level),
                    overwrite=bool(overwrite_standardized),
                    allow_pickle=bool(allow_pickle),
                )

            store_import_result_and_scan(
                import_result=import_result,
                max_samples_to_use=int(max_samples_to_use),
            )

            st.success("Dataset standardized and prepared successfully.")

    except Exception as error:
        st.error("Dataset preparation failed.")
        st.exception(error)


# ---------------------------------------------------------------------
# 4. STANDARDIZATION SUMMARY
# ---------------------------------------------------------------------

if "import_result" in st.session_state:
    import_result = st.session_state["import_result"]

    st.divider()
    st.header("4. Standardization Summary")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric("Total files found", import_result["total_files"])
    metric_col2.metric("Standardized", import_result["converted_count"])
    metric_col3.metric("Failed", import_result["failed_count"])

    if int(import_result["failed_count"]) == 0:
        st.success("Dataset standardization completed successfully.")
    else:
        st.warning(
            "Dataset standardization completed, but some files failed. "
            "Open the summary table to inspect the errors."
        )

    std_download_tab, std_table_tab, std_location_tab = st.tabs(
        [
            "Download files",
            "Show summary table",
            "File locations",
        ]
    )

    with std_download_tab:
        st.markdown("Download the generated standardization files.")

        dl_col1, dl_col2 = st.columns(2)

        with dl_col1:
            st.download_button(
                label="Download standardization summary CSV",
                data=import_result["summary_df"].to_csv(index=False).encode("utf-8"),
                file_name="spectraflow_import_summary.csv",
                mime="text/csv",
                key="download_standardization_summary_csv",
            )

        with dl_col2:
            st.download_button(
                label="Download generated labels CSV",
                data=import_result["labels_df"].to_csv(index=False).encode("utf-8"),
                file_name="spectraflow_import_labels.csv",
                mime="text/csv",
                key="download_standardization_labels_csv",
            )

    with std_table_tab:
        st.markdown("Preview the standardization summary table.")

        st.dataframe(
            import_result["summary_df"].head(50),
            use_container_width=True,
        )

    with std_location_tab:
        st.markdown("Internal file locations for this standardized dataset.")

        st.code(
            f"Standardized ENVI folder:\n{import_result['envi_samples_root']}",
            language="text",
        )

        st.code(
            f"Generated labels CSV:\n{import_result['labels_path']}",
            language="text",
        )

        st.code(
            f"Standardization summary CSV:\n{import_result['summary_path']}",
            language="text",
        )


# ---------------------------------------------------------------------
# 5. PREPARED DATASET PREVIEW
# ---------------------------------------------------------------------

st.divider()

if "sample_hdrs" in st.session_state:
    sample_hdrs = [Path(p) for p in st.session_state["sample_hdrs"]]
    all_count = len(st.session_state.get("all_sample_hdrs", sample_hdrs))

    st.header("5. Prepared Dataset Preview")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric("Total HDR files", all_count)
    metric_col2.metric("Samples selected", len(sample_hdrs))
    metric_col3.metric("Mode", st.session_state.get("batch_mode", "unknown"))

    detected_df = pd.DataFrame(
        {
            "sample_index": list(range(1, len(sample_hdrs) + 1)),
            "sample_id": [sample_id_from_path(p) for p in sample_hdrs],
            "hdr_path": [str(p) for p in sample_hdrs],
        }
    )

    st.success("Dataset is ready for the next workflow step.")

    preview_continue_tab, preview_table_tab, preview_download_tab, preview_location_tab = st.tabs(
        [
            "Continue",
            "Show sample table",
            "Download sample table",
            "File locations",
        ]
    )

    with preview_continue_tab:
        st.markdown(
            """
            The dataset has been prepared and selected samples are ready for preview,
            segmentation, heatmaps, and downstream modeling.
            """
        )

        st.page_link(
            "pages/02_Preview_and_Segmentation.py",
            label="Next: Preview and Segmentation",
        )

    with preview_table_tab:
        st.markdown("Preview the selected samples.")

        st.dataframe(
            detected_df,
            use_container_width=True,
        )

    with preview_download_tab:
        st.markdown("Download the prepared sample list.")

        st.download_button(
            label="Download prepared sample table CSV",
            data=detected_df.to_csv(index=False).encode("utf-8"),
            file_name="prepared_dataset_samples.csv",
            mime="text/csv",
            key="download_prepared_dataset_samples_csv",
        )

    with preview_location_tab:
        st.markdown("Internal working folder used by downstream pages.")

        st.code(
            f"Working dataset root:\n{st.session_state['dataset_root']}",
            language="text",
        )

else:
    st.info("Choose a dataset source folder and click **Prepare dataset for PhenoSpectra**.")