from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from spectraflow.io import (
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
from spectraflow.batch import find_reference_hdr
from ui.helpers import (
    load_cube_cached,
    dataframe_to_csv_bytes,
    make_sample_label,
    make_calibrated_pseudo_rgb,
    require_session_keys,
)

def normalize_trace_for_display(values):
    """
    Normalize one curve only for plotting comparison.
    This does not change saved CSV values.
    """
    arr = np.asarray(values, dtype=float)
    out = arr.copy()

    finite = np.isfinite(arr)

    if finite.sum() == 0:
        return out

    mean = np.nanmean(arr[finite])
    std = np.nanstd(arr[finite])

    if std < 1e-12:
        out[finite] = arr[finite] - mean
    else:
        out[finite] = (arr[finite] - mean) / std

    return out


st.set_page_config(
    page_title="Preview and Segmentation",
    page_icon="🧪",
    layout="wide",
)

st.title("🧪 2. Preview and Segmentation")

st.markdown(
    """
    Select one cube from the loaded dataset and tune calibration, band selection,
    segmentation, spectrum extraction, and preprocessing preview.

    These settings will be used later for batch processing.
    """
)

st.divider()

require_session_keys(
    required_keys=["sample_hdrs", "batch_mode", "clip_output"],
    message="Load a dataset first from the Dataset Loader page.",
)

sample_hdrs = [Path(p) for p in st.session_state["sample_hdrs"]]
batch_mode = st.session_state["batch_mode"]
clip_output = bool(st.session_state["clip_output"])
is_raw_mode = batch_mode == "raw"

# ---------------------------------------------------------------------
# 1. SELECT PREVIEW CUBE
# ---------------------------------------------------------------------

st.header("1. Select Preview Cube")

sample_labels = {
    make_sample_label(i, hdr): hdr for i, hdr in enumerate(sample_hdrs)
}

selected_label = st.selectbox(
    "Choose preview cube",
    options=list(sample_labels.keys()),
)

selected_hdr = sample_labels[selected_label]
st.session_state["selected_preview_hdr"] = str(selected_hdr)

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
    st.subheader("Preview Calibration References")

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
# 2. BAND / CALIBRATION PREVIEW
# ---------------------------------------------------------------------

st.header("2. Band / Calibration Preview")

default_band = int(st.session_state.get("selected_band", bands // 2))

if default_band > bands - 1:
    default_band = bands // 2

selected_band = st.slider(
    "Segmentation / preview band index",
    min_value=0,
    max_value=bands - 1,
    value=default_band,
    step=1,
)

st.session_state["selected_band"] = int(selected_band)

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
# 3. SEGMENTATION PREVIEW
# ---------------------------------------------------------------------

st.header("3. Segmentation Preview")

st.markdown(
    """
    Tune segmentation settings on the selected preview cube.
    These same settings will be used later for batch processing.
    """
)

seg_col1, seg_col2, seg_col3 = st.columns(3)

with seg_col1:
    segmentation_method_label = st.selectbox(
        "Segmentation method",
        options=["Otsu", "Manual threshold"],
        index=0,
    )

with seg_col2:
    invert_mask = st.checkbox(
        "Invert mask",
        value=bool(st.session_state.get("invert_mask", False)),
        help="Use this if background is selected instead of object.",
    )

with seg_col3:
    min_size = st.number_input(
        "Minimum object size",
        min_value=0,
        max_value=100000,
        value=int(st.session_state.get("min_size", 500)),
        step=100,
    )

manual_threshold = 0.5

if segmentation_method_label == "Manual threshold":
    manual_threshold = st.slider(
        "Manual threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(st.session_state.get("manual_threshold", 0.5)),
        step=0.01,
    )

border_col1, border_col2, border_col3 = st.columns(3)

with border_col1:
    left_border_cols = st.number_input(
        "Exclude left border columns",
        min_value=0,
        max_value=cols // 2,
        value=int(st.session_state.get("left_border_cols", 80)),
        step=10,
    )

with border_col2:
    right_border_cols = st.number_input(
        "Exclude right border columns",
        min_value=0,
        max_value=cols // 2,
        value=int(st.session_state.get("right_border_cols", 140)),
        step=10,
    )

with border_col3:
    fill_holes = st.checkbox(
        "Fill holes",
        value=bool(st.session_state.get("fill_holes", True)),
    )

keep_largest = st.checkbox(
    "Keep largest object only",
    value=bool(st.session_state.get("keep_largest", True)),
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

st.session_state["batch_segmentation_method"] = batch_segmentation_method
st.session_state["manual_threshold"] = float(manual_threshold)
st.session_state["threshold_used"] = float(threshold_used)
st.session_state["invert_mask"] = bool(invert_mask)
st.session_state["left_border_cols"] = int(left_border_cols)
st.session_state["right_border_cols"] = int(right_border_cols)
st.session_state["min_size"] = int(min_size)
st.session_state["fill_holes"] = bool(fill_holes)
st.session_state["keep_largest"] = bool(keep_largest)
st.session_state["segmentation_settings_ready"] = True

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
# 4. SPECTRUM + PREPROCESSING PREVIEW
# ---------------------------------------------------------------------

st.header("4. Spectrum + Preprocessing Preview")

extract_preview_spectrum = st.checkbox(
    "Extract masked mean spectrum for preview cube",
    value=False,
    help="This reads one band at a time. It may take a few seconds.",
)

savgol_window = int(st.session_state.get("savgol_window", 11))
savgol_polyorder = int(st.session_state.get("savgol_polyorder", 2))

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
                value=savgol_window,
                step=2,
            )

        with pre_col2:
            savgol_polyorder = st.slider(
                "Savitzky-Golay polynomial order",
                min_value=1,
                max_value=5,
                value=savgol_polyorder,
                step=1,
            )

        st.session_state["savgol_window"] = int(savgol_window)
        st.session_state["savgol_polyorder"] = int(savgol_polyorder)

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

            plot_display_mode = st.radio(
                "Preprocessing plot display mode",
                options=[
                    "Actual values",
                    "Normalize each curve for visual comparison",
                ],
                index=1 if len(selected_methods) > 1 else 0,
                horizontal=True,
                help=(
                    "Actual values shows the real transformed values. "
                    "Normalize each curve only changes the plot display so methods with different scales "
                    "can be compared visually."
                ),
            )

            fig_pre = go.Figure()

            for label in selected_method_labels:
                method_key = method_options[label]

                if method_key in processed_df.columns:
                    y_values = processed_df[method_key].to_numpy(dtype=float)

                    if plot_display_mode == "Normalize each curve for visual comparison":
                        y_plot = normalize_trace_for_display(y_values)
                    else:
                        y_plot = y_values

                    fig_pre.add_trace(
                        go.Scatter(
                            x=processed_df[x_col_pre],
                            y=y_plot,
                            mode="lines",
                            name=label,
                        )
                    )

            if plot_display_mode == "Normalize each curve for visual comparison":
                y_axis_title = "Display-normalized value"
                plot_title_suffix = "display-normalized"
            else:
                y_axis_title = "Preprocessed value"
                plot_title_suffix = "actual values"

            fig_pre.update_layout(
                title=f"Preprocessed spectrum comparison — {selected_hdr.stem} ({plot_title_suffix})",
                xaxis_title=x_label_pre,
                yaxis_title=y_axis_title,
                height=500,
            )

            st.plotly_chart(fig_pre, use_container_width=True)

            if plot_display_mode == "Normalize each curve for visual comparison":
                st.caption(
                    "Only the plot is normalized for visibility. Downloaded CSV values remain the true preprocessing outputs."
                )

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
    st.session_state["savgol_window"] = savgol_window
    st.session_state["savgol_polyorder"] = savgol_polyorder

st.divider()

nav_col1, nav_col2 = st.columns(2)

with nav_col1:
    st.page_link(
        "pages/01_Dataset_Loader.py",
        label="Back: Dataset Loader",
        icon="⬅️",
    )

with nav_col2:
    st.page_link(
        "pages/03_Heatmap_Studio.py",
        label="Next: Heatmap Studio",
        icon="➡️",
    )