from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from datetime import datetime

from spectraflow.io import (
    open_hsi,
    cube_summary,
    choose_default_rgb_bands,
    read_band,
    read_pixel_spectrum,
)
from spectraflow.visualization import normalize_for_display, make_pseudo_rgb
from spectraflow.calibration import (
    calibration_summary,
    check_calibration_compatibility,
    calibrate_cube_band,
    calibrate_pixel_spectrum,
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

from spectraflow.batch import run_batch_dataset_builder

st.set_page_config(
    page_title="SpectraFlow AI",
    page_icon="🌈",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_cube_cached(hdr_path: str):
    """
    Cached cube loader.

    Streamlit reruns the app whenever a slider changes.
    This prevents reopening the same cube again and again.
    """
    return open_hsi(hdr_path)


def make_calibrated_pseudo_rgb(
    sample_cube,
    white_cube,
    dark_cube,
    rgb_bands: tuple[int, int, int],
    clip_output: bool = True,
) -> np.ndarray:
    """
    Creates pseudo-RGB from calibrated bands.

    It calibrates only the selected three bands, not the full cube.
    """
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

    rgb = np.dstack([r, g, b])
    return rgb.astype(np.float32)


st.title("🌈 SpectraFlow AI")
st.subheader("Phase 1.5: HSI Viewer + Calibration Studio")

st.markdown(
    """
    This version supports two modes:

    **Already calibrated cube** — use this for reflectance/exported data.  
    **Raw cube with white/dark references** — use this for raw Specim-style data.
    """
)

st.divider()

# ---------------------------------------------------------------------
# 1. DATA LOADING MODE
# ---------------------------------------------------------------------

st.header("1. Load HSI Data")

data_mode = st.radio(
    "Choose data mode",
    options=[
        "Already calibrated cube",
        "Raw cube with white/dark references",
    ],
    horizontal=True,
)

sample_hdr_path = st.text_input(
    "Sample / main cube .hdr path",
    placeholder="/Users/satyamkakkar/.../capture/sample.hdr",
)

white_hdr_path = None
dark_hdr_path = None

if data_mode == "Raw cube with white/dark references":
    col_w, col_d = st.columns(2)

    with col_w:
        white_hdr_path = st.text_input(
            "White reference .hdr path",
            placeholder="/Users/satyamkakkar/.../capture/WHITEREF_xxx.hdr",
        )

    with col_d:
        dark_hdr_path = st.text_input(
            "Dark reference .hdr path",
            placeholder="/Users/satyamkakkar/.../capture/DARKREF_xxx.hdr",
        )

clip_output = st.checkbox(
    "Clip calibrated reflectance to 0–1",
    value=True,
    help="Usually keep this on for normal reflectance visualization.",
)

if not sample_hdr_path:
    st.info("Enter a sample `.hdr` path to begin.")
    st.stop()

try:
    sample_cube = load_cube_cached(sample_hdr_path)
except Exception as error:
    st.error("Could not open sample cube.")
    st.exception(error)
    st.stop()

white_cube = None
dark_cube = None
is_raw_mode = data_mode == "Raw cube with white/dark references"

if is_raw_mode:
    if not white_hdr_path or not dark_hdr_path:
        st.warning("Raw mode requires both white reference and dark reference `.hdr` paths.")
        st.stop()

    try:
        white_cube = load_cube_cached(white_hdr_path)
        dark_cube = load_cube_cached(dark_hdr_path)

        check_calibration_compatibility(sample_cube, white_cube, dark_cube)

    except Exception as error:
        st.error("Calibration inputs could not be opened or are incompatible.")
        st.exception(error)
        st.stop()

st.success("Cube loaded successfully.")

# ---------------------------------------------------------------------
# 2. METADATA
# ---------------------------------------------------------------------

st.header("2. Cube Metadata")

summary = cube_summary(sample_cube)
rows, cols, bands = sample_cube.shape

m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows", rows)
m2.metric("Columns", cols)
m3.metric("Bands", bands)
m4.metric(
    "Estimated float32 size",
    f"{summary['estimated_float32_full_cube_mb']:.1f} MB",
)

with st.expander("Show sample cube metadata summary"):
    st.json(summary)

if is_raw_mode:
    st.subheader("Calibration compatibility")

    cal_summary = calibration_summary(sample_cube, white_cube, dark_cube)

    c1, c2, c3 = st.columns(3)
    c1.write(f"Sample shape: `{cal_summary['sample_shape']}`")
    c2.write(f"White shape: `{cal_summary['white_shape']}`")
    c3.write(f"Dark shape: `{cal_summary['dark_shape']}`")

    if cal_summary["same_band_count"] and cal_summary["same_columns"]:
        st.success("Calibration inputs look compatible.")
    else:
        st.error("Calibration inputs may not be compatible.")

st.divider()

# ---------------------------------------------------------------------
# 3. BAND VIEWER
# ---------------------------------------------------------------------

st.header("3. Band Viewer")

selected_band = st.slider(
    "Select band index",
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
        band_index=selected_band,
        clip_output=clip_output,
    )
    calibrated_band_display = normalize_for_display(calibrated_band)

    col_raw, col_cal = st.columns(2)

    with col_raw:
        st.image(
            raw_band_display,
            caption=f"Raw band {selected_band}{wavelength_text}",
            use_container_width=True,
        )

    with col_cal:
        st.image(
            calibrated_band_display,
            caption=f"Calibrated band {selected_band}{wavelength_text}",
            use_container_width=True,
        )

else:
    st.image(
        raw_band_display,
        caption=f"Band {selected_band}{wavelength_text}",
        use_container_width=True,
    )

st.divider()

# ---------------------------------------------------------------------
# 4. SEGMENTATION STUDIO
# ---------------------------------------------------------------------

st.header("4. Segmentation Studio")

st.markdown(
    """
    This section creates an object mask from the selected band.

    In raw mode, segmentation uses the **calibrated selected band**.  
    In already-calibrated mode, segmentation uses the selected band directly.
    """
)

if is_raw_mode:
    segmentation_band = calibrated_band
    segmentation_band_display = calibrated_band_display
    segmentation_caption = f"Calibrated segmentation band {selected_band}{wavelength_text}"
else:
    segmentation_band = raw_band
    segmentation_band_display = raw_band_display
    segmentation_caption = f"Segmentation band {selected_band}{wavelength_text}"

seg_col1, seg_col2, seg_col3 = st.columns(3)

with seg_col1:
    segmentation_method = st.selectbox(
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

if segmentation_method == "Manual threshold":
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

if segmentation_method == "Otsu":
    raw_mask, threshold_used = segment_otsu(
        segmentation_band_display,
        invert=invert_mask,
    )
else:
    raw_mask = segment_manual_threshold(
        segmentation_band_display,
        threshold=manual_threshold,
        invert=invert_mask,
    )
    threshold_used = manual_threshold

mask = exclude_border_columns(
    raw_mask,
    left_cols=int(left_border_cols),
    right_cols=int(right_border_cols),
)

mask = clean_mask(
    mask,
    remove_small=True,
    min_size=int(min_size),
    fill_holes=fill_holes,
)

if keep_largest:
    mask = keep_largest_component(mask)

overlay = make_mask_overlay(segmentation_band_display, mask)
summary = mask_summary(mask)

st.write(f"Threshold used: `{threshold_used:.4f}`")

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Total pixels", summary["total_pixels"])
metric2.metric("Masked pixels", summary["masked_pixels"])
metric3.metric("Mask %", f"{summary['mask_percentage']:.2f}%")

view_col1, view_col2, view_col3 = st.columns(3)

with view_col1:
    st.image(
        segmentation_band_display,
        caption=segmentation_caption,
        use_container_width=True,
    )

with view_col2:
    st.image(
        mask.astype(float),
        caption="Clean mask",
        use_container_width=True,
    )

with view_col3:
    st.image(
        overlay,
        caption="Mask overlay",
        use_container_width=True,
    )

st.subheader("Masked Mean Spectrum")

extract_mean = st.checkbox(
    "Extract masked mean spectrum",
    value=False,
    help="This reads one band at a time. It may take a few seconds.",
)

if extract_mean:
    try:
        with st.spinner("Extracting masked mean spectrum..."):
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
            title="Masked mean spectrum",
    )

        st.plotly_chart(fig_mean, use_container_width=True)

        with st.expander("Show masked mean spectrum table"):
            st.dataframe(spectrum_df, use_container_width=True)

        st.divider()

        # -------------------------------------------------------------
        # PREPROCESSING STUDIO
        # -------------------------------------------------------------

        st.subheader("Preprocessing Studio")

        st.markdown(
            """
            Select one or more preprocessing methods to compare on the masked mean spectrum.
            """
        )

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
            "Choose preprocessing methods",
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
                help="Must be odd. Larger values create smoother spectra.",
            )

        with pre_col2:
            savgol_polyorder = st.slider(
                "Savitzky-Golay polynomial order",
                min_value=1,
                max_value=5,
                value=2,
                step=1,
                help="Polynomial order must be smaller than window length.",
            )

        selected_methods = [
            method_options[label] for label in selected_method_labels
        ]

        if len(selected_methods) == 0:
            st.warning("Select at least one preprocessing method.")
        else:
            try:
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
                    title="Preprocessed spectrum comparison",
                    xaxis_title=x_label_pre,
                    yaxis_title="Preprocessed value",
                    height=500,
                )

                st.plotly_chart(fig_pre, use_container_width=True)

                with st.expander("Show preprocessed spectrum table"):
                    st.dataframe(processed_df, use_container_width=True)

                if "MSC" in selected_method_labels:
                    st.info(
                        "MSC is included for preview, but it becomes more meaningful in batch mode "
                        "when the reference spectrum is calculated from multiple samples."
                    )

            except Exception as error:
                st.error("Could not apply preprocessing.")
                st.exception(error)

    except Exception as error:
        st.error("Could not extract masked mean spectrum.")
        st.exception(error)

st.divider()

# ---------------------------------------------------------------------
# 5. PSEUDO-RGB
# ---------------------------------------------------------------------

st.header("5. Pseudo-RGB Preview")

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

st.image(
    rgb,
    caption=rgb_caption,
    use_container_width=True,
)

st.divider()

# ---------------------------------------------------------------------
# 6. PIXEL SPECTRUM
# ---------------------------------------------------------------------

st.header("6. Pixel Spectrum")

pixel_col1, pixel_col2 = st.columns(2)

with pixel_col1:
    row = st.slider(
        "Pixel row",
        min_value=0,
        max_value=rows - 1,
        value=rows // 2,
        step=1,
    )

with pixel_col2:
    col = st.slider(
        "Pixel column",
        min_value=0,
        max_value=cols - 1,
        value=cols // 2,
        step=1,
    )

raw_spectrum = read_pixel_spectrum(sample_cube, row, col)

if sample_cube.wavelengths is not None and len(sample_cube.wavelengths) == len(raw_spectrum):
    x_values = sample_cube.wavelengths
    x_label = "Wavelength (nm)"
else:
    x_values = np.arange(len(raw_spectrum))
    x_label = "Band index"

if is_raw_mode:
    compute_calibrated_spectrum = st.checkbox(
        "Compute calibrated spectrum for this pixel",
        value=False,
        help="This reads/calibrates one band at a time. It may take a few seconds.",
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=raw_spectrum,
            mode="lines",
            name="Raw intensity",
        )
    )

    if compute_calibrated_spectrum:
        calibrated_spectrum = calibrate_pixel_spectrum(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            row=row,
            col=col,
            clip_output=clip_output,
        )

        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=calibrated_spectrum,
                mode="lines",
                name="Calibrated reflectance",
            )
        )

    fig.update_layout(
        title=f"Pixel spectrum at row={row}, col={col}",
        xaxis_title=x_label,
        yaxis_title="Value",
        height=450,
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    fig = px.line(
        x=x_values,
        y=raw_spectrum,
        labels={"x": x_label, "y": "Intensity / reflectance"},
        title=f"Pixel spectrum at row={row}, col={col}",
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------
# 7. BATCH DATASET BUILDER
# ---------------------------------------------------------------------

st.header("7. Batch Dataset Builder")

st.markdown(
    """
    This section processes multiple HSI samples from a folder using the same
    calibration, segmentation, and preprocessing logic.

    Start small with 5–10 samples, then increase gradually.
    """
)

batch_root = st.text_input(
    "Root folder containing sample `.hdr` files",
    placeholder="/Users/satyamkakkar/.../potato_raw/FX10/Russets/raw",
)

batch_col1, batch_col2, batch_col3 = st.columns(3)

with batch_col1:
    batch_mode_label = st.selectbox(
        "Batch data mode",
        options=["calibrated", "raw"],
        index=1 if is_raw_mode else 0,
        help="Use raw if each sample folder contains white/dark references.",
    )

with batch_col2:
    max_samples = st.number_input(
        "Max samples to process",
        min_value=1,
        max_value=100,
        value=10,
        step=1,
    )

with batch_col3:
    batch_segmentation_band = st.number_input(
        "Segmentation band",
        min_value=0,
        max_value=bands - 1,
        value=int(selected_band),
        step=1,
    )

batch_seg_col1, batch_seg_col2, batch_seg_col3 = st.columns(3)

with batch_seg_col1:
    batch_method_label = st.selectbox(
        "Batch segmentation method",
        options=["otsu", "manual"],
        index=0,
    )

with batch_seg_col2:
    batch_manual_threshold = st.slider(
        "Batch manual threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(manual_threshold) if "manual_threshold" in locals() else 0.5,
        step=0.01,
    )

with batch_seg_col3:
    batch_invert = st.checkbox(
        "Batch invert mask",
        value=bool(invert_mask) if "invert_mask" in locals() else False,
    )

batch_border_col1, batch_border_col2, batch_border_col3 = st.columns(3)

with batch_border_col1:
    batch_left_border = st.number_input(
        "Batch exclude left border",
        min_value=0,
        max_value=cols // 2,
        value=int(left_border_cols) if "left_border_cols" in locals() else 80,
        step=10,
    )

with batch_border_col2:
    batch_right_border = st.number_input(
        "Batch exclude right border",
        min_value=0,
        max_value=cols // 2,
        value=int(right_border_cols) if "right_border_cols" in locals() else 140,
        step=10,
    )

with batch_border_col3:
    batch_min_size = st.number_input(
        "Batch minimum object size",
        min_value=0,
        max_value=100000,
        value=int(min_size) if "min_size" in locals() else 500,
        step=100,
    )

batch_option_col1, batch_option_col2 = st.columns(2)

with batch_option_col1:
    batch_fill_holes = st.checkbox(
        "Batch fill holes",
        value=bool(fill_holes) if "fill_holes" in locals() else True,
    )

with batch_option_col2:
    batch_keep_largest = st.checkbox(
        "Batch keep largest object only",
        value=bool(keep_largest) if "keep_largest" in locals() else True,
    )

batch_pre_col1, batch_pre_col2, batch_pre_col3 = st.columns(3)

with batch_pre_col1:
    batch_preprocess = st.selectbox(
        "Batch preprocessing method",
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
        value=11,
        step=2,
    )

with batch_pre_col3:
    batch_polyorder = st.slider(
        "Batch SavGol polyorder",
        min_value=1,
        max_value=5,
        value=2,
        step=1,
    )

default_batch_output = (
    Path("data")
    / "outputs"
    / f"batch_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
)

batch_output_dir = st.text_input(
    "Batch output directory",
    value=str(default_batch_output),
)

if st.button("Run batch dataset builder"):
    if not batch_root:
        st.warning("Enter a root folder first.")
    else:
        try:
            with st.spinner("Processing batch dataset... This may take a while."):
                batch_result = run_batch_dataset_builder(
                    root=batch_root,
                    output_dir=batch_output_dir,
                    mode=batch_mode_label,
                    max_samples=int(max_samples),
                    segmentation_band=int(batch_segmentation_band),
                    segmentation_method=batch_method_label,
                    manual_threshold=float(batch_manual_threshold),
                    invert=bool(batch_invert),
                    left_border=int(batch_left_border),
                    right_border=int(batch_right_border),
                    min_size=int(batch_min_size),
                    fill_holes=bool(batch_fill_holes),
                    keep_largest=bool(batch_keep_largest),
                    preprocess=batch_preprocess,
                    window_length=int(batch_window_length),
                    polyorder=int(batch_polyorder),
                    clip_output=clip_output,
                )

            st.success(
                f"Batch completed: {batch_result['successful_count']} successful, "
                f"{batch_result['failed_count']} failed."
            )

            st.write(f"Output folder: `{batch_result['output_dir']}`")
            st.write(f"Master feature table: `{batch_result['master_csv']}`")
            st.write(f"Batch summary: `{batch_result['summary_csv']}`")

            if batch_result["failed_csv"] is not None:
                st.warning(f"Some samples failed. See: `{batch_result['failed_csv']}`")

            st.subheader("Batch summary preview")
            st.dataframe(batch_result["summary_df"], use_container_width=True)

            st.subheader("Master feature table preview")
            st.dataframe(batch_result["master_df"].head(), use_container_width=True)

        except Exception as error:
            st.error("Batch dataset builder failed.")
            st.exception(error)