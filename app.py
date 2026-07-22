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
    sample_id_from_path, 
    run_batch_dataset_builder,
)

from spectraflow.labels import (
    load_labels_csv,
    merge_features_with_labels,
    summarize_targets,
    save_modeling_dataset,
)

from spectraflow.feature_engineering import (
    SUPPORTED_STATISTICS,
    COMMON_INDEX_DEFINITIONS,
)

from spectraflow.feature_selection import (
    rank_features,
    save_feature_ranking,
)

from spectraflow.modeling import (
    infer_modeling_task_type,
    run_modeling_experiment,
    save_modeling_outputs,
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
    sample_id = sample_id_from_path(hdr_path)
    return f"{index + 1}. {sample_id}  —  {hdr_path.parent.name}"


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
            "sample_id": [sample_id_from_path(p) for p in sample_hdrs],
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

st.subheader("Feature Engineering Studio")

st.markdown(
    """
    Choose which engineered features should be created for each masked sample.
    These features will be saved in `engineered_features.csv`.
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

feature_statistics = [
    stat_label_map[label] for label in selected_stat_labels
]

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

st.markdown("### Custom Two-Band Index")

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
                "feature_statistics",
                "common_indices",
                "custom_indices",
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
                ", ".join(feature_statistics),
                ", ".join(selected_common_indices) if selected_common_indices else "None",
                str(custom_indices) if custom_indices else "None",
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
                include_common_indices=include_common_indices,
                common_index_names=selected_common_indices,
                custom_indices=custom_indices,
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

if "engineered_csv" in batch_result:
    st.write(f"Engineered feature table: `{batch_result['engineered_csv']}`")

if batch_result["failed_csv"] is not None:
    st.warning(f"Some samples failed. See: `{batch_result['failed_csv']}`")

summary_df = batch_result["summary_df"]
master_df = batch_result["master_df"]

result_col1, result_col2, result_col3 = st.columns(3)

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

with result_col3:
    if "engineered_df" in batch_result:
        st.download_button(
            label="Download engineered features CSV",
            data=dataframe_to_csv_bytes(batch_result["engineered_df"]),
            file_name="engineered_features.csv",
            mime="text/csv",
        )

st.subheader("Batch Summary Table")
st.dataframe(summary_df, use_container_width=True)

st.subheader("Master Feature Table Preview")
st.dataframe(master_df.head(), use_container_width=True)
if "engineered_df" in batch_result:
    st.subheader("Engineered Feature Table Preview")
    st.dataframe(batch_result["engineered_df"].head(), use_container_width=True)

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

st.divider()

# ---------------------------------------------------------------------
# 8. LABEL / TARGET MANAGER
# ---------------------------------------------------------------------

st.header("8. Label / Target Manager")

st.markdown(
    """
    Merge the batch feature table with a label/target CSV.

    This creates the final `modeling_dataset.csv` that will be used for
    classification or regression in the next phase.
    """
)

feature_table_choice = st.radio(
    "Feature table to merge with labels",
    options=[
        "Engineered features",
        "Master spectrum features",
    ],
    horizontal=True,
)

if feature_table_choice == "Engineered features" and "engineered_df" in batch_result:
    master_df_for_labels = batch_result["engineered_df"]
    st.info("Using engineered feature table for label merge.")
else:
    master_df_for_labels = batch_result["master_df"]
    st.info("Using master spectrum feature table for label merge.")

label_input_mode = st.radio(
    "Label CSV input method",
    options=["Local CSV path", "Upload CSV"],
    horizontal=True,
)

labels_df = None

if label_input_mode == "Local CSV path":
    label_csv_path = st.text_input(
        "Label CSV path",
        placeholder="/Users/satyamkakkar/.../labels.csv",
    )

    if label_csv_path:
        try:
            labels_df = load_labels_csv(label_csv_path)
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
        except Exception as error:
            st.error("Could not read uploaded label CSV.")
            st.exception(error)

if labels_df is not None:
    st.success(f"Loaded label table with {len(labels_df)} rows.")

    with st.expander("Show label table preview"):
        st.dataframe(labels_df.head(), use_container_width=True)

    label_columns = labels_df.columns.tolist()

    default_label_id_index = (
        label_columns.index("sample_id")
        if "sample_id" in label_columns
        else 0
    )

    label_id_column = st.selectbox(
        "Column in label CSV that identifies the sample",
        options=label_columns,
        index=default_label_id_index,
    )

    possible_target_columns = [
        col for col in label_columns if col != label_id_column
    ]

    target_columns = st.multiselect(
        "Select target/label columns",
        options=possible_target_columns,
        default=possible_target_columns[:1] if possible_target_columns else [],
    )

    clean_ids = st.checkbox(
        "Clean sample IDs before matching",
        value=True,
        help="Recommended. This helps match IDs like sample_01.hdr to sample_01.",
    )

    if st.button("Merge features with labels", type="primary"):
        if len(target_columns) == 0:
            st.warning("Select at least one target column.")
        else:
            try:
                merged_df, merge_report = merge_features_with_labels(
                    master_df=master_df_for_labels,
                    labels_df=labels_df,
                    feature_id_column="sample_id",
                    label_id_column=label_id_column,
                    target_columns=target_columns,
                    clean_ids=clean_ids,
                )

                modeling_output_path = (
                    Path(batch_result["output_dir"]) / "modeling_dataset.csv"
                )

                save_modeling_dataset(
                    merged_df=merged_df,
                    output_path=modeling_output_path,
                )

                st.session_state["modeling_dataset_df"] = merged_df
                st.session_state["modeling_target_columns"] = target_columns
                st.session_state["modeling_output_path"] = modeling_output_path
                st.session_state["label_merge_report"] = merge_report

                st.success("Features and labels merged successfully.")
                st.write(f"Saved modeling dataset: `{modeling_output_path}`")

            except Exception as error:
                st.error("Could not merge labels with feature table.")
                st.exception(error)

if "modeling_dataset_df" in st.session_state:
    merged_df = st.session_state["modeling_dataset_df"]
    target_columns = st.session_state["modeling_target_columns"]
    modeling_output_path = st.session_state["modeling_output_path"]
    merge_report = st.session_state["label_merge_report"]

    st.subheader("Merge Report")

    report_col1, report_col2, report_col3 = st.columns(3)
    report_col1.metric("Feature rows", merge_report["feature_rows"])
    report_col2.metric("Label rows", merge_report["label_rows"])
    report_col3.metric("Matched samples", merge_report["matched_samples"])

    report_col4, report_col5 = st.columns(2)
    report_col4.metric(
        "Features without labels",
        merge_report["features_without_labels"],
    )
    report_col5.metric(
        "Labels without features",
        merge_report["labels_without_features"],
    )

    if merge_report["features_without_labels"] > 0:
        with st.expander("Show feature IDs without labels"):
            st.write(merge_report["feature_ids_without_labels"])

    if merge_report["labels_without_features"] > 0:
        with st.expander("Show label IDs without matching features"):
            st.write(merge_report["label_ids_without_features"])

    if len(merge_report["duplicate_label_ids"]) > 0:
        with st.expander("Show duplicate label IDs"):
            st.write(merge_report["duplicate_label_ids"])

    st.subheader("Target Summary")

    target_summary_df = summarize_targets(
        merged_df=merged_df,
        target_columns=target_columns,
    )

    st.dataframe(target_summary_df, use_container_width=True)

    st.subheader("Modeling Dataset Preview")

    st.dataframe(merged_df.head(), use_container_width=True)

    st.download_button(
        label="Download modeling dataset CSV",
        data=dataframe_to_csv_bytes(merged_df),
        file_name="modeling_dataset.csv",
        mime="text/csv",
    )

    st.write(f"Local saved file: `{modeling_output_path}`")

    st.subheader("Target Distribution Preview")

    selected_target_for_plot = st.selectbox(
        "Choose target to inspect",
        options=target_columns,
    )

    if selected_target_for_plot in merged_df.columns:
        if pd.api.types.is_numeric_dtype(merged_df[selected_target_for_plot]):
            fig_target = px.histogram(
                merged_df,
                x=selected_target_for_plot,
                title=f"Distribution of {selected_target_for_plot}",
            )
            st.plotly_chart(fig_target, use_container_width=True)
        else:
            counts_df = (
                merged_df[selected_target_for_plot]
                .value_counts(dropna=False)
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

# ---------------------------------------------------------------------
# 9. FEATURE SELECTION STUDIO
# ---------------------------------------------------------------------

st.header("9. Feature Selection Studio")

st.markdown(
    """
    Rank wavelengths and engineered features based on how informative they are
    for a selected target column.
    """
)

if "modeling_dataset_df" not in st.session_state:
    st.info("Create a modeling dataset in the Label / Target Manager first.")
else:
    modeling_df = st.session_state["modeling_dataset_df"]
    available_targets = st.session_state.get("modeling_target_columns", [])

    if len(available_targets) == 0:
        st.warning("No target columns found. Merge labels first.")
    else:
        fs_col1, fs_col2, fs_col3 = st.columns(3)

        with fs_col1:
            fs_target = st.selectbox(
                "Target column",
                options=available_targets,
            )

        with fs_col2:
            fs_task_type = st.selectbox(
                "Task type",
                options=["auto", "classification", "regression"],
                index=0,
            )

        with fs_col3:
            fs_top_k = st.number_input(
                "Top features to show",
                min_value=5,
                max_value=500,
                value=30,
                step=5,
            )

        if fs_task_type == "classification":
            method_options = ["anova", "mutual_info"]
            default_methods = ["anova", "mutual_info"]
        elif fs_task_type == "regression":
            method_options = ["f_regression", "mutual_info", "correlation"]
            default_methods = ["f_regression", "mutual_info", "correlation"]
        else:
            method_options = [
                "anova",
                "f_regression",
                "mutual_info",
                "correlation",
            ]
            default_methods = ["mutual_info"]

        fs_methods = st.multiselect(
            "Feature ranking methods",
            options=method_options,
            default=default_methods,
        )

        st.info(
            "This ranking is exploratory. In final modeling, feature selection should be inside cross-validation."
        )

        if st.button("Rank features", type="primary"):
            if len(fs_methods) == 0:
                st.warning("Select at least one ranking method.")
            else:
                try:
                    with st.spinner("Ranking features..."):
                        ranking_df, ranking_report = rank_features(
                            df=modeling_df,
                            target_column=fs_target,
                            task_type=fs_task_type,
                            methods=fs_methods,
                            top_k=int(fs_top_k),
                        )

                        ranking_output_path = (
                            Path(batch_result["output_dir"])
                            / f"feature_ranking_{fs_target}.csv"
                        )

                        save_feature_ranking(
                            ranking_df=ranking_df,
                            output_path=ranking_output_path,
                        )

                        st.session_state["feature_ranking_df"] = ranking_df
                        st.session_state["feature_ranking_report"] = ranking_report
                        st.session_state["feature_ranking_output_path"] = ranking_output_path

                    st.success("Feature ranking completed.")
                    st.write(f"Saved ranking table: `{ranking_output_path}`")

                except Exception as error:
                    st.error("Feature ranking failed.")
                    st.exception(error)

        if "feature_ranking_df" in st.session_state:
            ranking_df = st.session_state["feature_ranking_df"]
            ranking_report = st.session_state["feature_ranking_report"]
            ranking_output_path = st.session_state["feature_ranking_output_path"]

            st.subheader("Feature Ranking Report")

            fs_m1, fs_m2, fs_m3 = st.columns(3)
            fs_m1.metric("Samples used", ranking_report["n_samples_used"])
            fs_m2.metric("Features available", ranking_report["n_features_available"])
            fs_m3.metric("Features returned", ranking_report["n_features_returned"])

            st.write(f"Task type: `{ranking_report['task_type']}`")
            st.write(f"Methods: `{', '.join(ranking_report['methods'])}`")

            st.subheader("Top Ranked Features")

            st.dataframe(ranking_df, use_container_width=True)

            st.download_button(
                label="Download feature ranking CSV",
                data=dataframe_to_csv_bytes(ranking_df),
                file_name=f"feature_ranking_{ranking_report['target_column']}.csv",
                mime="text/csv",
            )

            score_columns = [
                col
                for col in ranking_df.columns
                if col not in ["feature", "rank"]
                and "p_value" not in col
            ]

            plot_score_col = st.selectbox(
                "Score column to plot",
                options=score_columns,
            )

            plot_df = ranking_df.head(30).copy()

            fig_rank = px.bar(
                plot_df.sort_values(plot_score_col, ascending=True),
                x=plot_score_col,
                y="feature",
                orientation="h",
                title=f"Top features by {plot_score_col}",
            )

            st.plotly_chart(fig_rank, use_container_width=True)

            st.write(f"Local saved file: `{ranking_output_path}`")

st.divider()

# ---------------------------------------------------------------------
# 10. MODELING STUDIO
# ---------------------------------------------------------------------

st.header("10. Modeling Studio")

st.markdown(
    """
    Train baseline classification or regression models using the merged modeling dataset.
    """
)

if "modeling_dataset_df" not in st.session_state:
    st.info("Create a modeling dataset in the Label / Target Manager first.")
else:
    modeling_df = st.session_state["modeling_dataset_df"]
    available_targets = st.session_state.get("modeling_target_columns", [])

    if len(available_targets) == 0:
        st.warning("No target columns found. Merge labels first.")
    else:
        model_col1, model_col2, model_col3 = st.columns(3)

        with model_col1:
            model_target = st.selectbox(
                "Model target column",
                options=available_targets,
            )

        inferred_task = infer_modeling_task_type(modeling_df[model_target])

        with model_col2:
            model_task_type = st.selectbox(
                "Modeling task type",
                options=["auto", "classification", "regression"],
                index=0,
            )

        resolved_task_type = (
            inferred_task if model_task_type == "auto" else model_task_type
        )

        with model_col3:
            st.metric("Resolved task", resolved_task_type)

        if resolved_task_type == "classification":
            model_options = [
                "Logistic Regression",
                "SVM RBF",
                "Random Forest",
                "kNN",
            ]
            default_models = ["Logistic Regression", "Random Forest", "SVM RBF"]
        else:
            model_options = [
                "Ridge Regression",
                "Random Forest Regressor",
                "SVR RBF",
                "PLS Regression",
            ]
            default_models = ["Ridge Regression", "Random Forest Regressor", "PLS Regression"]

        selected_models = st.multiselect(
            "Models to train",
            options=model_options,
            default=default_models,
        )

        split_col1, split_col2, split_col3 = st.columns(3)

        with split_col1:
            test_size = st.slider(
                "Test size",
                min_value=0.10,
                max_value=0.50,
                value=0.25,
                step=0.05,
            )

        with split_col2:
            cv_folds = st.number_input(
                "Cross-validation folds",
                min_value=0,
                max_value=10,
                value=5,
                step=1,
                help="Use 0 or 1 to disable cross-validation.",
            )

        with split_col3:
            random_state = st.number_input(
                "Random state",
                min_value=0,
                max_value=9999,
                value=42,
                step=1,
            )

        use_top_ranked_features = False
        top_feature_columns = None

        if "feature_ranking_df" in st.session_state:
            ranking_df_for_modeling = st.session_state["feature_ranking_df"]
            ranking_report_for_modeling = st.session_state.get(
                "feature_ranking_report",
                {},
            )

            st.subheader("Optional: Use Top Ranked Features")

            ranking_target = ranking_report_for_modeling.get("target_column", "unknown")

            if ranking_target != model_target:
                st.warning(
                    f"The current feature ranking was created for `{ranking_target}`, "
                    f"but the selected modeling target is `{model_target}`."
                )

            use_top_ranked_features = st.checkbox(
                "Use top features from Feature Selection Studio",
                value=False,
            )

            if use_top_ranked_features:
                top_k_for_modeling = st.number_input(
                    "Number of top ranked features to use",
                    min_value=1,
                    max_value=int(len(ranking_df_for_modeling)),
                    value=min(30, int(len(ranking_df_for_modeling))),
                    step=1,
                )

                top_feature_columns = (
                    ranking_df_for_modeling["feature"]
                    .head(int(top_k_for_modeling))
                    .tolist()
                )

                st.write(
                    f"Using top {len(top_feature_columns)} features from ranking table."
                )

        if resolved_task_type == "regression":
            pls_components = st.slider(
                "PLS components",
                min_value=1,
                max_value=20,
                value=5,
                step=1,
            )
        else:
            pls_components = 5

        st.info(
            "For very small datasets, the app may skip holdout or cross-validation. "
            "Training-data metrics are only for software testing, not final scientific reporting."
        )

        if st.button("Train baseline models", type="primary"):
            if len(selected_models) == 0:
                st.warning("Select at least one model.")
            else:
                try:
                    with st.spinner("Training baseline models..."):
                        modeling_result = run_modeling_experiment(
                            df=modeling_df,
                            target_column=model_target,
                            task_type=model_task_type,
                            model_names=selected_models,
                            test_size=float(test_size),
                            cv_folds=int(cv_folds),
                            random_state=int(random_state),
                            target_columns_to_exclude=available_targets,
                            top_feature_columns=top_feature_columns,
                            pls_components=int(pls_components),
                        )

                        modeling_output_dir = (
                            Path(batch_result["output_dir"])
                            / "modeling_outputs"
                        )

                        saved_paths = save_modeling_outputs(
                            comparison_df=modeling_result["comparison_df"],
                            predictions_df=modeling_result["predictions_df"],
                            confusion_df=modeling_result["confusion_df"],
                            output_dir=modeling_output_dir,
                            target_column=model_target,
                        )

                        st.session_state["modeling_result"] = modeling_result
                        st.session_state["modeling_saved_paths"] = saved_paths

                    st.success("Modeling completed.")

                except Exception as error:
                    st.error("Modeling failed.")
                    st.exception(error)

        if "modeling_result" in st.session_state:
            modeling_result = st.session_state["modeling_result"]
            saved_paths = st.session_state["modeling_saved_paths"]

            report = modeling_result["report"]
            comparison_df = modeling_result["comparison_df"]
            predictions_df = modeling_result["predictions_df"]
            confusion_df = modeling_result["confusion_df"]

            st.subheader("Modeling Report")

            rep_col1, rep_col2, rep_col3 = st.columns(3)
            rep_col1.metric("Best model", report["best_model_name"])
            rep_col2.metric("Samples used", report["n_samples_used"])
            rep_col3.metric("Features used", report["n_features_used"])

            st.write(f"Task type: `{report['task_type']}`")
            st.write(f"Evaluation mode: `{report['evaluation_mode']}`")

            if len(report["warnings"]) > 0:
                for warning in report["warnings"]:
                    st.warning(warning)

            st.subheader("Model Comparison")

            st.dataframe(comparison_df, use_container_width=True)

            st.download_button(
                label="Download model comparison CSV",
                data=dataframe_to_csv_bytes(comparison_df),
                file_name=f"model_comparison_{report['target_column']}.csv",
                mime="text/csv",
            )

            st.subheader("Predictions")

            st.dataframe(predictions_df, use_container_width=True)

            st.download_button(
                label="Download predictions CSV",
                data=dataframe_to_csv_bytes(predictions_df),
                file_name=f"predictions_{report['target_column']}.csv",
                mime="text/csv",
            )

            if report["task_type"] == "classification" and confusion_df is not None:
                st.subheader("Confusion Matrix")

                st.dataframe(confusion_df, use_container_width=True)

                fig_cm = px.imshow(
                    confusion_df,
                    text_auto=True,
                    title=f"Confusion Matrix — {report['best_model_name']}",
                )

                st.plotly_chart(fig_cm, use_container_width=True)

                if saved_paths["confusion_path"] is not None:
                    st.write(f"Saved confusion matrix: `{saved_paths['confusion_path']}`")

            if report["task_type"] == "regression":
                st.subheader("Actual vs Predicted")

                fig_reg = px.scatter(
                    predictions_df,
                    x="actual",
                    y="predicted",
                    hover_data=["sample_id"],
                    title=f"Actual vs Predicted — {report['best_model_name']}",
                )

                min_val = min(
                    predictions_df["actual"].min(),
                    predictions_df["predicted"].min(),
                )
                max_val = max(
                    predictions_df["actual"].max(),
                    predictions_df["predicted"].max(),
                )

                fig_reg.add_trace(
                    go.Scatter(
                        x=[min_val, max_val],
                        y=[min_val, max_val],
                        mode="lines",
                        name="Ideal prediction",
                    )
                )

                st.plotly_chart(fig_reg, use_container_width=True)

            st.write(f"Saved model comparison: `{saved_paths['comparison_path']}`")
            st.write(f"Saved predictions: `{saved_paths['predictions_path']}`")