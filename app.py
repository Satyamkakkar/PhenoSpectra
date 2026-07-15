from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from spectraflow.io import (
    open_hsi,
    cube_summary,
    choose_default_rgb_bands,
    read_band,
)
from spectraflow.visualization import normalize_for_display, make_pseudo_rgb
from spectraflow.calibration import (
    calibration_summary,
    check_calibration_compatibility,
    calibrate_cube_band,
)
from spectraflow.segmentation import (
    segment_manual_threshold,
    segment_otsu,
    clean_mask,
    keep_largest_component,
    exclude_border_columns,
    make_mask_overlay,
    mask_summary,
)
from spectraflow.features import (
    extract_masked_mean_spectrum,
    extract_calibrated_masked_mean_spectrum,
    spectrum_to_dataframe,
)
from spectraflow.preprocessing import preprocess_spectrum_dataframe
from spectraflow.batch import (
    find_sample_hdrs,
    find_reference_hdr,
    run_batch_dataset_builder,
)


st.set_page_config(
    page_title="SpectraFlow AI",
    page_icon="🌈",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_cube_cached(hdr_path: str):
    return open_hsi(hdr_path)


def make_calibrated_pseudo_rgb(
    sample_cube,
    white_cube,
    dark_cube,
    rgb_bands: tuple[int, int, int],
    clip_output: bool = True,
) -> np.ndarray:
    r_idx, g_idx, b_idx = rgb_bands

    r = calibrate_cube_band(
        sample_cube, white_cube, dark_cube, r_idx, clip_output=clip_output
    )
    g = calibrate_cube_band(
        sample_cube, white_cube, dark_cube, g_idx, clip_output=clip_output
    )
    b = calibrate_cube_band(
        sample_cube, white_cube, dark_cube, b_idx, clip_output=clip_output
    )

    r = normalize_for_display(r)
    g = normalize_for_display(g)
    b = normalize_for_display(b)

    return np.dstack([r, g, b]).astype(np.float32)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def make_sample_label(index: int, hdr_path: Path) -> str:
    return f"{index + 1}. {hdr_path.stem}  —  {hdr_path.parent.name}"


def resolve_batch_mode(data_mode_label: str) -> str:
    if data_mode_label == "Raw cube with white/dark references":
        return "raw"
    return "calibrated"


# ---------------------------------------------------------------------
# TITLE
# ---------------------------------------------------------------------

st.title("🌈 SpectraFlow AI")
st.subheader("Dataset-first HSI Workflow Prototype")

st.markdown(
    """
    Load a dataset folder first, choose one cube for preview/tuning, then apply the same
    calibration, segmentation, and preprocessing settings to the full batch.
    """
)

st.divider()

# ---------------------------------------------------------------------
# 1. LOAD DATASET FOLDER
# ---------------------------------------------------------------------

st.header("1. Load Dataset Folder")

data_mode = st.radio(
    "Choose dataset mode",
    options=[
        "Already calibrated cube",
        "Raw cube with white/dark references",
    ],
    horizontal=True,
)

batch_mode = resolve_batch_mode(data_mode)

dataset_root = st.text_input(
    "Dataset root folder",
    placeholder="/Users/satyamkakkar/.../folder_containing_hsi_samples",
)

load_col1, load_col2, load_col3 = st.columns(3)

with load_col1:
    max_samples_to_use = st.number_input(
        "Max samples to use",
        min_value=1,
        max_value=500,
        value=10,
        step=1,
        help="Start with 10 samples. Increase gradually after confirming the workflow.",
    )

with load_col2:
    clip_output = st.checkbox(
        "Clip calibrated reflectance to 0–1",
        value=True,
        help="Usually keep this on for reflectance visualization.",
    )

with load_col3:
    scan_button = st.button("Scan dataset folder")

if not dataset_root:
    st.info("Enter a dataset root folder to begin.")
    st.stop()

try:
    dataset_root_path = Path(dataset_root).expanduser().resolve()

    if not dataset_root_path.exists():
        st.error("Dataset root folder does not exist.")
        st.stop()

    all_sample_hdrs = find_sample_hdrs(dataset_root_path)

    if len(all_sample_hdrs) == 0:
        st.error("No sample `.hdr` files found in this folder.")
        st.stop()

    sample_hdrs = all_sample_hdrs[: int(max_samples_to_use)]

except Exception as error:
    st.error("Could not scan dataset folder.")
    st.exception(error)
    st.stop()

st.success(
    f"Found {len(all_sample_hdrs)} sample HDR files. "
    f"Using first {len(sample_hdrs)} sample(s)."
)

with st.expander("Show detected sample HDR files"):
    detected_df = pd.DataFrame(
        {
            "sample_index": list(range(1, len(sample_hdrs) + 1)),
            "sample_id": [p.stem for p in sample_hdrs],
            "hdr_path": [str(p) for p in sample_hdrs],
        }
    )
    st.dataframe(detected_df, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------
# 2. SELECT PREVIEW CUBE
# ---------------------------------------------------------------------

st.header("2. Select Preview Cube")

sample_labels = {
    make_sample_label(i, hdr): hdr for i, hdr in enumerate(sample_hdrs)
}

selected_label = st.selectbox(
    "Choose preview cube",
    options=list(sample_labels.keys()),
)

selected_hdr = sample_labels[selected_label]

st.write(f"Preview HDR: `{selected_hdr}`")

try:
    sample_cube = load_cube_cached(str(selected_hdr))
except Exception as error:
    st.error("Could not open selected preview cube.")
    st.exception(error)
    st.stop()

white_cube = None
dark_cube = None
white_hdr = None
dark_hdr = None
is_raw_mode = batch_mode == "raw"

if is_raw_mode:
    try:
        white_hdr = find_reference_hdr(selected_hdr, "white")
        dark_hdr = find_reference_hdr(selected_hdr, "dark")

        if white_hdr is None or dark_hdr is None:
            st.error(
                "Could not automatically find white/dark references for the selected preview cube."
            )
            st.stop()

        white_cube = load_cube_cached(str(white_hdr))
        dark_cube = load_cube_cached(str(dark_hdr))

        check_calibration_compatibility(sample_cube, white_cube, dark_cube)

    except Exception as error:
        st.error("Preview calibration references could not be opened or are incompatible.")
        st.exception(error)
        st.stop()

summary = cube_summary(sample_cube)
rows, cols, bands = sample_cube.shape

meta_col1, meta_col2, meta_col3, meta_col4 = st.columns(4)
meta_col1.metric("Rows", rows)
meta_col2.metric("Columns", cols)
meta_col3.metric("Bands", bands)
meta_col4.metric(
    "Estimated float32 size",
    f"{summary['estimated_float32_full_cube_mb']:.1f} MB",
)

with st.expander("Show preview cube metadata"):
    st.json(summary)

if is_raw_mode:
    st.subheader("Preview calibration references")

    cal_summary = calibration_summary(sample_cube, white_cube, dark_cube)

    ref_col1, ref_col2 = st.columns(2)
    ref_col1.write(f"White reference: `{white_hdr}`")
    ref_col2.write(f"Dark reference: `{dark_hdr}`")

    cal_col1, cal_col2, cal_col3 = st.columns(3)
    cal_col1.write(f"Sample shape: `{cal_summary['sample_shape']}`")
    cal_col2.write(f"White shape: `{cal_summary['white_shape']}`")
    cal_col3.write(f"Dark shape: `{cal_summary['dark_shape']}`")

    if cal_summary["same_band_count"] and cal_summary["same_columns"]:
        st.success("Preview calibration inputs look compatible.")
    else:
        st.error("Preview calibration inputs may not be compatible.")

st.divider()

# ---------------------------------------------------------------------
# 3. BAND / CALIBRATION PREVIEW
# ---------------------------------------------------------------------

st.header("3. Band / Calibration Preview")

selected_band = st.slider(
    "Segmentation / preview band index",
    min_value=0,
    max_value=bands - 1,
    value=bands // 2,
    step=1,
)

if sample_cube.wavelengths is not None:
    wavelength_text = f" | Wavelength: {sample_cube.wavelengths[selected_band]:.2f} nm"
else:
    wavelength_text = ""

raw_band = read_band(sample_cube, selected_band)
raw_band_display = normalize_for_display(raw_band)

if is_raw_mode:
    calibrated_band = calibrate_cube_band(
        sample_cube=sample_cube,
        white_cube=white_cube,
        dark_cube=dark_cube,
        band_index=int(selected_band),
        clip_output=clip_output,
    )
    calibrated_band_display = normalize_for_display(calibrated_band)

    band_col1, band_col2 = st.columns(2)

    with band_col1:
        st.image(
            raw_band_display,
            caption=f"Raw band {selected_band}{wavelength_text}",
            use_container_width=True,
        )

    with band_col2:
        st.image(
            calibrated_band_display,
            caption=f"Calibrated band {selected_band}{wavelength_text}",
            use_container_width=True,
        )

    segmentation_band_image = calibrated_band_display
    segmentation_caption = f"Calibrated segmentation band {selected_band}{wavelength_text}"

else:
    st.image(
        raw_band_display,
        caption=f"Band {selected_band}{wavelength_text}",
        use_container_width=True,
    )

    segmentation_band_image = raw_band_display
    segmentation_caption = f"Segmentation band {selected_band}{wavelength_text}"

with st.expander("Pseudo-RGB preview for selected cube"):
    default_r, default_g, default_b = choose_default_rgb_bands(sample_cube)

    rgb_col1, rgb_col2, rgb_col3 = st.columns(3)

    with rgb_col1:
        r_band = st.number_input(
            "R band",
            min_value=0,
            max_value=bands - 1,
            value=int(default_r),
            step=1,
        )

    with rgb_col2:
        g_band = st.number_input(
            "G band",
            min_value=0,
            max_value=bands - 1,
            value=int(default_g),
            step=1,
        )

    with rgb_col3:
        b_band = st.number_input(
            "B band",
            min_value=0,
            max_value=bands - 1,
            value=int(default_b),
            step=1,
        )

    if is_raw_mode:
        rgb = make_calibrated_pseudo_rgb(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            rgb_bands=(int(r_band), int(g_band), int(b_band)),
            clip_output=clip_output,
        )
        rgb_caption = (
            f"Calibrated pseudo-RGB using bands R={r_band}, G={g_band}, B={b_band}"
        )
    else:
        rgb = make_pseudo_rgb(sample_cube, (int(r_band), int(g_band), int(b_band)))
        rgb_caption = f"Pseudo-RGB using bands R={r_band}, G={g_band}, B={b_band}"

    st.image(rgb, caption=rgb_caption, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------
# 4. SEGMENTATION PREVIEW
# ---------------------------------------------------------------------

st.header("4. Segmentation Preview")

st.markdown(
    """
    Tune segmentation settings on the selected preview cube.  
    These same settings will later be applied to the full batch.
    """
)

seg_col1, seg_col2, seg_col3 = st.columns(3)

with seg_col1:
    segmentation_method_label = st.selectbox(
        "Segmentation method",
        options=["Otsu", "Manual threshold"],
    )

with seg_col2:
    invert_mask = st.checkbox(
        "Invert mask",
        value=False,
        help="Use this if background is selected instead of object.",
    )

with seg_col3:
    min_size = st.number_input(
        "Minimum object size",
        min_value=0,
        max_value=100000,
        value=500,
        step=100,
    )

manual_threshold = 0.5

if segmentation_method_label == "Manual threshold":
    manual_threshold = st.slider(
        "Manual threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
    )

border_col1, border_col2, border_col3 = st.columns(3)

with border_col1:
    left_border_cols = st.number_input(
        "Exclude left border columns",
        min_value=0,
        max_value=cols // 2,
        value=80,
        step=10,
    )

with border_col2:
    right_border_cols = st.number_input(
        "Exclude right border columns",
        min_value=0,
        max_value=cols // 2,
        value=140,
        step=10,
    )

with border_col3:
    fill_holes = st.checkbox("Fill holes", value=True)

keep_largest = st.checkbox(
    "Keep largest object only",
    value=True,
    help="Usually useful when one main tuber/seed/sample is present.",
)

if segmentation_method_label == "Otsu":
    raw_mask, threshold_used = segment_otsu(
        segmentation_band_image,
        invert=invert_mask,
    )
    batch_segmentation_method = "otsu"
else:
    raw_mask = segment_manual_threshold(
        segmentation_band_image,
        threshold=float(manual_threshold),
        invert=invert_mask,
    )
    threshold_used = float(manual_threshold)
    batch_segmentation_method = "manual"

mask = exclude_border_columns(
    raw_mask,
    left_cols=int(left_border_cols),
    right_cols=int(right_border_cols),
)

mask = clean_mask(
    mask,
    remove_small=True,
    min_size=int(min_size),
    fill_holes=bool(fill_holes),
)

if keep_largest:
    mask = keep_largest_component(mask)

overlay = make_mask_overlay(segmentation_band_image, mask)
seg_summary = mask_summary(mask)

st.write(f"Threshold used: `{threshold_used:.4f}`")

mask_metric1, mask_metric2, mask_metric3 = st.columns(3)
mask_metric1.metric("Total pixels", seg_summary["total_pixels"])
mask_metric2.metric("Masked pixels", seg_summary["masked_pixels"])
mask_metric3.metric("Mask %", f"{seg_summary['mask_percentage']:.2f}%")

seg_view_col1, seg_view_col2, seg_view_col3 = st.columns(3)

with seg_view_col1:
    st.image(
        segmentation_band_image,
        caption=segmentation_caption,
        use_container_width=True,
    )

with seg_view_col2:
    st.image(
        mask.astype(float),
        caption="Clean mask",
        use_container_width=True,
    )

with seg_view_col3:
    st.image(
        overlay,
        caption="Mask overlay",
        use_container_width=True,
    )

st.divider()

# ---------------------------------------------------------------------
# 5. SPECTRUM + PREPROCESSING PREVIEW
# ---------------------------------------------------------------------

st.header("5. Spectrum + Preprocessing Preview")

extract_preview_spectrum = st.checkbox(
    "Extract masked mean spectrum for preview cube",
    value=False,
    help="This reads one band at a time. It may take a few seconds.",
)

spectrum_df = None
processed_df = None

if extract_preview_spectrum:
    try:
        with st.spinner("Extracting masked mean spectrum from preview cube..."):
            if is_raw_mode:
                mean_spectrum = extract_calibrated_masked_mean_spectrum(
                    sample_cube=sample_cube,
                    white_cube=white_cube,
                    dark_cube=dark_cube,
                    mask=mask,
                    clip_output=clip_output,
                )
            else:
                mean_spectrum = extract_masked_mean_spectrum(
                    cube=sample_cube,
                    mask=mask,
                )

            spectrum_df = spectrum_to_dataframe(
                cube=sample_cube,
                mean_spectrum=mean_spectrum,
            )

        if "wavelength_nm" in spectrum_df.columns:
            x_col_mean = "wavelength_nm"
            x_label_mean = "Wavelength (nm)"
        else:
            x_col_mean = "band_index"
            x_label_mean = "Band index"

        fig_mean = px.line(
            spectrum_df,
            x=x_col_mean,
            y="mean_intensity",
            labels={
                x_col_mean: x_label_mean,
                "mean_intensity": "Mean intensity / reflectance",
            },
            title=f"Masked mean spectrum — {selected_hdr.stem}",
        )

        st.plotly_chart(fig_mean, use_container_width=True)

        download_col1, download_col2 = st.columns(2)

        with download_col1:
            st.download_button(
                label="Download preview mean spectrum CSV",
                data=dataframe_to_csv_bytes(spectrum_df),
                file_name=f"{selected_hdr.stem}_mean_spectrum.csv",
                mime="text/csv",
            )

        with st.expander("Show preview mean spectrum table"):
            st.dataframe(spectrum_df, use_container_width=True)

        st.subheader("Preprocessing Preview")

        method_options = {
            "Raw": "raw",
            "Savitzky-Golay smoothing": "savgol",
            "SNV": "snv",
            "MSC": "msc",
            "First derivative": "first_derivative",
            "Second derivative": "second_derivative",
            "Min-max normalization": "minmax",
            "Area normalization": "area",
        }

        selected_method_labels = st.multiselect(
            "Choose preprocessing methods to compare",
            options=list(method_options.keys()),
            default=["Raw", "Savitzky-Golay smoothing", "SNV", "MSC"],
        )

        pre_col1, pre_col2 = st.columns(2)

        with pre_col1:
            savgol_window = st.slider(
                "Savitzky-Golay window length",
                min_value=5,
                max_value=51,
                value=11,
                step=2,
            )

        with pre_col2:
            savgol_polyorder = st.slider(
                "Savitzky-Golay polynomial order",
                min_value=1,
                max_value=5,
                value=2,
                step=1,
            )

        selected_methods = [method_options[label] for label in selected_method_labels]

        if len(selected_methods) == 0:
            st.warning("Select at least one preprocessing method.")
        else:
            processed_df = preprocess_spectrum_dataframe(
                df=spectrum_df,
                intensity_column="mean_intensity",
                methods=selected_methods,
                window_length=int(savgol_window),
                polyorder=int(savgol_polyorder),
            )

            if "wavelength_nm" in processed_df.columns:
                x_col_pre = "wavelength_nm"
                x_label_pre = "Wavelength (nm)"
            else:
                x_col_pre = "band_index"
                x_label_pre = "Band index"

            fig_pre = go.Figure()

            for label in selected_method_labels:
                method_key = method_options[label]

                if method_key in processed_df.columns:
                    fig_pre.add_trace(
                        go.Scatter(
                            x=processed_df[x_col_pre],
                            y=processed_df[method_key],
                            mode="lines",
                            name=label,
                        )
                    )

            fig_pre.update_layout(
                title=f"Preprocessed spectrum comparison — {selected_hdr.stem}",
                xaxis_title=x_label_pre,
                yaxis_title="Preprocessed value",
                height=500,
            )

            st.plotly_chart(fig_pre, use_container_width=True)

            st.download_button(
                label="Download preview preprocessed spectrum CSV",
                data=dataframe_to_csv_bytes(processed_df),
                file_name=f"{selected_hdr.stem}_preprocessed_spectrum.csv",
                mime="text/csv",
            )

            with st.expander("Show preview preprocessed spectrum table"):
                st.dataframe(processed_df, use_container_width=True)

            if "MSC" in selected_method_labels:
                st.info(
                    "MSC is included for preview, but it becomes more meaningful in batch mode "
                    "when the reference spectrum is calculated from multiple samples."
                )

    except Exception as error:
        st.error("Could not extract or preprocess preview spectrum.")
        st.exception(error)

else:
    savgol_window = 11
    savgol_polyorder = 2

st.divider()

# ---------------------------------------------------------------------
# 6. RUN BATCH PROCESSING
# ---------------------------------------------------------------------

st.header("6. Run Batch Processing")

st.markdown(
    """
    Apply the current preview settings to all selected samples in the dataset.
    """
)

batch_pre_col1, batch_pre_col2, batch_pre_col3 = st.columns(3)

with batch_pre_col1:
    batch_preprocess = st.selectbox(
        "Preprocessing method for master feature table",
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
        "Batch SavGol window length",
        min_value=5,
        max_value=51,
        value=int(savgol_window),
        step=2,
    )

with batch_pre_col3:
    batch_polyorder = st.slider(
        "Batch SavGol polyorder",
        min_value=1,
        max_value=5,
        value=int(savgol_polyorder),
        step=1,
    )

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

with st.expander("Review batch settings before running"):
    settings_df = pd.DataFrame(
        {
            "setting": [
                "dataset_root",
                "mode",
                "max_samples",
                "segmentation_band",
                "segmentation_method",
                "threshold",
                "invert",
                "left_border",
                "right_border",
                "min_size",
                "fill_holes",
                "keep_largest",
                "preprocess",
                "window_length",
                "polyorder",
                "clip_output",
            ],
            "value": [
                str(dataset_root_path),
                batch_mode,
                int(max_samples_to_use),
                int(selected_band),
                batch_segmentation_method,
                float(threshold_used),
                bool(invert_mask),
                int(left_border_cols),
                int(right_border_cols),
                int(min_size),
                bool(fill_holes),
                bool(keep_largest),
                batch_preprocess,
                int(batch_window_length),
                int(batch_polyorder),
                bool(clip_output),
            ],
        }
    )
    st.dataframe(settings_df, use_container_width=True)

run_batch = st.button("Run batch processing", type="primary")

if run_batch:
    try:
        with st.spinner("Processing batch dataset... Start with 10 samples. This may take time."):
            batch_result = run_batch_dataset_builder(
                root=dataset_root_path,
                output_dir=batch_output_dir,
                mode=batch_mode,
                max_samples=int(max_samples_to_use),
                segmentation_band=int(selected_band),
                segmentation_method=batch_segmentation_method,
                manual_threshold=float(manual_threshold),
                invert=bool(invert_mask),
                left_border=int(left_border_cols),
                right_border=int(right_border_cols),
                min_size=int(min_size),
                fill_holes=bool(fill_holes),
                keep_largest=bool(keep_largest),
                preprocess=batch_preprocess,
                window_length=int(batch_window_length),
                polyorder=int(batch_polyorder),
                clip_output=bool(clip_output),
            )

        st.session_state["batch_result"] = batch_result

        st.success(
            f"Batch completed: {batch_result['successful_count']} successful, "
            f"{batch_result['failed_count']} failed."
        )

    except Exception as error:
        st.error("Batch processing failed.")
        st.exception(error)

st.divider()

# ---------------------------------------------------------------------
# 7. RESULTS BROWSER
# ---------------------------------------------------------------------

st.header("7. Results Browser")

if "batch_result" not in st.session_state:
    st.info("Run batch processing first to browse results.")
    st.stop()

batch_result = st.session_state["batch_result"]

st.write(f"Output folder: `{batch_result['output_dir']}`")
st.write(f"Master feature table: `{batch_result['master_csv']}`")
st.write(f"Batch summary: `{batch_result['summary_csv']}`")

if batch_result["failed_csv"] is not None:
    st.warning(f"Some samples failed. See: `{batch_result['failed_csv']}`")

summary_df = batch_result["summary_df"]
master_df = batch_result["master_df"]

result_col1, result_col2 = st.columns(2)

with result_col1:
    st.download_button(
        label="Download batch summary CSV",
        data=dataframe_to_csv_bytes(summary_df),
        file_name="batch_summary.csv",
        mime="text/csv",
    )

with result_col2:
    st.download_button(
        label="Download master feature table CSV",
        data=dataframe_to_csv_bytes(master_df),
        file_name=f"master_features_{batch_preprocess}.csv",
        mime="text/csv",
    )

st.subheader("Batch Summary Table")
st.dataframe(summary_df, use_container_width=True)

st.subheader("Master Feature Table Preview")
st.dataframe(master_df.head(), use_container_width=True)

st.subheader("Inspect Processed Sample")

processed_sample_ids = summary_df["sample_id"].tolist()

selected_processed_sample = st.selectbox(
    "Choose processed sample",
    options=processed_sample_ids,
)

processed_output_dir = Path(batch_result["output_dir"]) / "per_sample" / selected_processed_sample

processed_band_path = processed_output_dir / "segmentation_band.png"
processed_mask_path = processed_output_dir / "mask.png"
processed_overlay_path = processed_output_dir / "overlay.png"
processed_spectrum_path = processed_output_dir / "mean_spectrum.csv"

out_col1, out_col2, out_col3 = st.columns(3)

with out_col1:
    if processed_band_path.exists():
        st.image(str(processed_band_path), caption="Segmentation band", use_container_width=True)
    else:
        st.warning("Segmentation band image not found.")

with out_col2:
    if processed_mask_path.exists():
        st.image(str(processed_mask_path), caption="Mask", use_container_width=True)
    else:
        st.warning("Mask image not found.")

with out_col3:
    if processed_overlay_path.exists():
        st.image(str(processed_overlay_path), caption="Overlay", use_container_width=True)
    else:
        st.warning("Overlay image not found.")

if processed_spectrum_path.exists():
    processed_spectrum_df = pd.read_csv(processed_spectrum_path)

    if "wavelength_nm" in processed_spectrum_df.columns:
        x_col_processed = "wavelength_nm"
        x_label_processed = "Wavelength (nm)"
    else:
        x_col_processed = "band_index"
        x_label_processed = "Band index"

    fig_processed = px.line(
        processed_spectrum_df,
        x=x_col_processed,
        y="mean_intensity",
        labels={
            x_col_processed: x_label_processed,
            "mean_intensity": "Mean intensity / reflectance",
        },
        title=f"Mean spectrum — {selected_processed_sample}",
    )

    st.plotly_chart(fig_processed, use_container_width=True)

    st.download_button(
        label="Download selected sample mean spectrum CSV",
        data=dataframe_to_csv_bytes(processed_spectrum_df),
        file_name=f"{selected_processed_sample}_mean_spectrum.csv",
        mime="text/csv",
    )

    with st.expander("Show selected sample spectrum table"):
        st.dataframe(processed_spectrum_df, use_container_width=True)
else:
    st.warning("Mean spectrum CSV not found for selected processed sample.")