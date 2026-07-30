from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from spectraflow.batch import (
    find_reference_hdr,
    sample_id_from_path,
)
from spectraflow.calibration import (
    calibrate_cube_band,
    check_calibration_compatibility,
)
from spectraflow.heatmaps import (
    INDEX_MAP_DEFINITIONS,
    check_index_availability,
    make_index_map,
    percentile_limits,
    save_heatmap_csv,
    save_heatmap_png,
)
from spectraflow.io import read_band
from spectraflow.segmentation import (
    clean_mask,
    exclude_border_columns,
    keep_largest_component,
    mask_summary,
    segment_manual_threshold,
    segment_otsu,
)
from spectraflow.visualization import normalize_for_display
from ui.helpers import (
    dataframe_to_csv_bytes,
    load_cube_cached,
    make_sample_label,
    require_session_keys,
)
from ui.theme import apply_theme, page_header

st.set_page_config(
    page_title="Heatmap Studio",
    page_icon="",
    layout="wide",
)

apply_theme()

page_header(
    title="Heatmap Studio",
    subtitle=(
        "Generate spectral index maps from prepared hyperspectral cubes using available "
        "or standardized wavelength information."
    ),
)

st.divider()

require_session_keys(
    required_keys=[
        "sample_hdrs",
        "batch_mode",
        "clip_output",
        "selected_band",
        "segmentation_settings_ready",
    ],
    message="Load a dataset and tune segmentation first.",
)

sample_hdrs = [Path(p) for p in st.session_state["sample_hdrs"]]
batch_mode = st.session_state["batch_mode"]
clip_output = bool(st.session_state["clip_output"])
is_raw_mode = batch_mode == "raw"

selected_band = int(st.session_state["selected_band"])
batch_segmentation_method = st.session_state.get("batch_segmentation_method", "otsu")
manual_threshold = float(st.session_state.get("manual_threshold", 0.5))
invert_mask = bool(st.session_state.get("invert_mask", False))
left_border_cols = int(st.session_state.get("left_border_cols", 80))
right_border_cols = int(st.session_state.get("right_border_cols", 140))
min_size = int(st.session_state.get("min_size", 500))
fill_holes = bool(st.session_state.get("fill_holes", True))
keep_largest = bool(st.session_state.get("keep_largest", True))


# ---------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------

def make_widget_key(prefix: str, value: str | Path) -> str:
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


def load_references_for_sample(sample_hdr: Path, sample_cube):
    if not is_raw_mode:
        return None, None, None, None

    white_hdr = find_reference_hdr(sample_hdr, "white")
    dark_hdr = find_reference_hdr(sample_hdr, "dark")

    if white_hdr is None or dark_hdr is None:
        raise FileNotFoundError(
            f"Could not find white/dark references for {sample_hdr}"
        )

    white_cube = load_cube_cached(str(white_hdr))
    dark_cube = load_cube_cached(str(dark_hdr))

    check_calibration_compatibility(sample_cube, white_cube, dark_cube)

    return white_hdr, dark_hdr, white_cube, dark_cube


def build_mask_for_cube(
    sample_cube,
    white_cube=None,
    dark_cube=None,
) -> tuple[np.ndarray, np.ndarray, float]:
    raw_band = read_band(sample_cube, selected_band)

    if is_raw_mode:
        calibrated_band = calibrate_cube_band(
            sample_cube=sample_cube,
            white_cube=white_cube,
            dark_cube=dark_cube,
            band_index=selected_band,
            clip_output=clip_output,
        )

        segmentation_band_image = normalize_for_display(calibrated_band)
    else:
        segmentation_band_image = normalize_for_display(raw_band)

    if batch_segmentation_method == "otsu":
        raw_mask, threshold_used = segment_otsu(
            segmentation_band_image,
            invert=invert_mask,
        )
    else:
        raw_mask = segment_manual_threshold(
            segmentation_band_image,
            threshold=manual_threshold,
            invert=invert_mask,
        )
        threshold_used = manual_threshold

    mask = exclude_border_columns(
        raw_mask,
        left_cols=left_border_cols,
        right_cols=right_border_cols,
    )

    mask = clean_mask(
        mask,
        remove_small=True,
        min_size=min_size,
        fill_holes=fill_holes,
    )

    if keep_largest:
        mask = keep_largest_component(mask)

    return mask, segmentation_band_image, float(threshold_used)


def render_heatmap_plot(
    heatmap: np.ndarray,
    title: str,
):
    vmin, vmax = percentile_limits(heatmap)

    fig = px.imshow(
        heatmap,
        color_continuous_scale="Viridis",
        zmin=vmin,
        zmax=vmax,
        title=title,
    )

    fig.update_layout(
        height=650,
        xaxis_title="Column",
        yaxis_title="Row",
    )

    return fig


index_lookup = {
    definition["name"]: definition
    for definition in INDEX_MAP_DEFINITIONS
}


# ---------------------------------------------------------------------
# 1. SELECT SAMPLE
# ---------------------------------------------------------------------

st.header("1. Select Sample for Heatmap Preview")

sample_labels = {
    make_sample_label(i, hdr): hdr for i, hdr in enumerate(sample_hdrs)
}

default_preview_hdr = st.session_state.get("selected_preview_hdr", None)

default_index = 0

if default_preview_hdr is not None:
    for i, hdr in enumerate(sample_hdrs):
        if str(hdr) == str(default_preview_hdr):
            default_index = i
            break

selected_label = st.selectbox(
    "Choose sample",
    options=list(sample_labels.keys()),
    index=default_index,
)

selected_hdr = sample_labels[selected_label]
sample_id = sample_id_from_path(selected_hdr)

st.write(f"Selected sample: `{sample_id}`")
with st.expander("Show selected cube file details", expanded=False):
    st.code(str(selected_hdr), language="text")

try:
    sample_cube = load_cube_cached(str(selected_hdr))
    white_hdr, dark_hdr, white_cube, dark_cube = load_references_for_sample(
        selected_hdr,
        sample_cube,
    )
except Exception as error:
    st.error("Could not open sample or references.")
    st.exception(error)
    st.stop()

if sample_cube.wavelengths is None:
    st.error(
        "This cube does not contain wavelength metadata. "
        "Index heatmaps require wavelength information."
    )
    st.stop()

if is_raw_mode:
    with st.expander("Show calibration references"):
        st.write(f"White reference: `{white_hdr}`")
        st.write(f"Dark reference: `{dark_hdr}`")

st.divider()


# ---------------------------------------------------------------------
# 2. INDEX AVAILABILITY
# ---------------------------------------------------------------------

st.header("2. Available Heatmap Indices")

max_distance_nm = st.slider(
    "Maximum allowed wavelength mismatch (nm)",
    min_value=5.0,
    max_value=80.0,
    value=30.0,
    step=5.0,
)

availability_df = check_index_availability(
    wavelengths=sample_cube.wavelengths,
    max_distance_nm=float(max_distance_nm),
)

st.dataframe(availability_df, use_container_width=True)

available_index_names = (
    availability_df[availability_df["available"] == True]["index_name"]
    .astype(str)
    .tolist()
)

if len(available_index_names) == 0:
    st.warning("No predefined indices are available for this sensor/wavelength range.")
else:
    selected_indices = st.multiselect(
        "Choose heatmaps to create",
        options=available_index_names,
        default=available_index_names[: min(3, len(available_index_names))],
    )

st.info(
    "NDVI/GNDVI/NDRE are originally vegetation indices. For tubers, use them mainly "
    "as contrast maps unless validated against disease or biochemical measurements."
)

st.divider()


# ---------------------------------------------------------------------
# 3. MASK PREVIEW
# ---------------------------------------------------------------------

st.header("3. Mask Used for Heatmaps")

apply_mask = st.checkbox(
    "Apply segmentation mask to heatmaps",
    value=True,
    help="Recommended. Pixels outside the object will be set to blank/NaN.",
)

try:
    mask, segmentation_band_image, threshold_used = build_mask_for_cube(
        sample_cube=sample_cube,
        white_cube=white_cube,
        dark_cube=dark_cube,
    )

    seg_summary = mask_summary(mask)

    mask_col1, mask_col2, mask_col3 = st.columns(3)

    mask_col1.metric("Threshold used", f"{threshold_used:.4f}")
    mask_col2.metric("Masked pixels", seg_summary["masked_pixels"])
    mask_col3.metric("Mask %", f"{seg_summary['mask_percentage']:.2f}%")

    preview_col1, preview_col2 = st.columns(2)

    with preview_col1:
        st.image(
            segmentation_band_image,
            caption="Segmentation band used for mask",
            use_container_width=True,
        )

    with preview_col2:
        st.image(
            mask.astype(float),
            caption="Mask",
            use_container_width=True,
        )

except Exception as error:
    st.error("Could not rebuild segmentation mask from saved settings.")
    st.exception(error)
    st.stop()

st.divider()


# ---------------------------------------------------------------------
# 4. CREATE HEATMAPS
# ---------------------------------------------------------------------

st.header("4. Create Heatmap Preview")

if len(available_index_names) == 0:
    st.stop()

save_matrix_csv = st.checkbox(
    "Also save heatmap matrix CSV",
    value=False,
    help="CSV matrices can be large. PNG heatmaps are usually enough for visual inspection.",
)

if "heatmap_output_dir" not in st.session_state:
    default_heatmap_dir = Path("data") / "outputs" / "heatmaps"
    st.session_state["heatmap_output_dir"] = str(default_heatmap_dir)

heatmap_output_dir = Path(
    st.text_input(
        "Heatmap output directory",
        value=st.session_state["heatmap_output_dir"],
    )
).expanduser()

st.session_state["heatmap_output_dir"] = str(heatmap_output_dir)

generate_preview = st.button("Generate selected heatmaps", type="primary")

if generate_preview:
    if len(selected_indices) == 0:
        st.warning("Select at least one heatmap index.")
    else:
        heatmap_results = {}
        heatmap_rows = []

        sample_heatmap_dir = heatmap_output_dir / sample_id
        sample_heatmap_dir.mkdir(parents=True, exist_ok=True)

        for index_name in selected_indices:
            definition = index_lookup[index_name]

            try:
                result = make_index_map(
                    cube=sample_cube,
                    index_definition=definition,
                    white_cube=white_cube,
                    dark_cube=dark_cube,
                    mask=mask if apply_mask else None,
                    clip_output=clip_output,
                    max_distance_nm=float(max_distance_nm),
                )

                heatmap = result["heatmap"]

                png_path = sample_heatmap_dir / f"{sample_id}_{index_name}.png"

                save_heatmap_png(
                    heatmap=heatmap,
                    output_path=png_path,
                    title=f"{index_name} — {sample_id}",
                )

                csv_path = None

                if save_matrix_csv:
                    csv_path = sample_heatmap_dir / f"{sample_id}_{index_name}_matrix.csv"

                    save_heatmap_csv(
                        heatmap=heatmap,
                        output_path=csv_path,
                    )

                heatmap_results[index_name] = {
                    "result": result,
                    "png_path": png_path,
                    "csv_path": csv_path,
                }

                heatmap_rows.append(
                    {
                        "sample_id": sample_id,
                        "index_name": index_name,
                        "a_target_nm": result["a_target_nm"],
                        "b_target_nm": result["b_target_nm"],
                        "a_actual_nm": result["a_actual_nm"],
                        "b_actual_nm": result["b_actual_nm"],
                        "a_band_index": result["a_band_index"],
                        "b_band_index": result["b_band_index"],
                        "png_path": str(png_path),
                        "csv_path": str(csv_path) if csv_path is not None else None,
                    }
                )

            except Exception as error:
                heatmap_rows.append(
                    {
                        "sample_id": sample_id,
                        "index_name": index_name,
                        "error": str(error),
                    }
                )

        heatmap_summary_df = pd.DataFrame(heatmap_rows)
        heatmap_summary_path = sample_heatmap_dir / f"{sample_id}_heatmap_summary.csv"
        heatmap_summary_df.to_csv(heatmap_summary_path, index=False)

        st.session_state["heatmap_results"] = heatmap_results
        st.session_state["heatmap_summary_df"] = heatmap_summary_df
        st.session_state["heatmap_summary_path"] = str(heatmap_summary_path)

        st.success("Heatmaps generated.")

if "heatmap_results" in st.session_state:
    st.divider()
    st.header("5. Heatmap Results")

    heatmap_results = st.session_state["heatmap_results"]
    heatmap_summary_df = st.session_state["heatmap_summary_df"]

    st.write(f"Heatmap summary: `{st.session_state['heatmap_summary_path']}`")
    st.dataframe(heatmap_summary_df, use_container_width=True)

    st.download_button(
        label="Download heatmap summary CSV",
        data=dataframe_to_csv_bytes(heatmap_summary_df),
        file_name="heatmap_summary.csv",
        mime="text/csv",
        key="download_heatmap_summary_csv",
    )

    selected_result_index = st.selectbox(
        "Choose heatmap to inspect",
        options=list(heatmap_results.keys()),
        key="select_heatmap_result",
    )

    selected_result = heatmap_results[selected_result_index]
    result = selected_result["result"]
    heatmap = result["heatmap"]

    st.write(
        f"`{selected_result_index}` uses "
        f"{result['a_actual_nm']:.2f} nm and {result['b_actual_nm']:.2f} nm."
    )

    fig = render_heatmap_plot(
        heatmap=heatmap,
        title=f"{selected_result_index} heatmap — {sample_id}",
    )

    st.plotly_chart(fig, use_container_width=True)

    png_path = selected_result["png_path"]

    st.download_button(
        label=f"Download {selected_result_index} PNG",
        data=Path(png_path).read_bytes(),
        file_name=Path(png_path).name,
        mime="image/png",
        key=make_widget_key("download_heatmap_png", png_path),
    )

    if selected_result["csv_path"] is not None:
        csv_path = selected_result["csv_path"]

        st.download_button(
            label=f"Download {selected_result_index} matrix CSV",
            data=Path(csv_path).read_bytes(),
            file_name=Path(csv_path).name,
            mime="text/csv",
            key=make_widget_key("download_heatmap_csv", csv_path),
        )

st.divider()


# ---------------------------------------------------------------------
# 6. OPTIONAL BATCH HEATMAP EXPORT
# ---------------------------------------------------------------------

st.header("6. Optional Batch Heatmap Export")

st.markdown(
    """
    Export heatmap PNGs for all currently loaded samples using the same segmentation settings.
    """
)

run_batch_heatmaps = st.button("Export selected heatmaps for loaded samples")

if run_batch_heatmaps:
    if len(selected_indices) == 0:
        st.warning("Select at least one heatmap index.")
    else:
        rows = []
        progress = st.progress(0)

        batch_heatmap_root = heatmap_output_dir / "batch_heatmaps"
        batch_heatmap_root.mkdir(parents=True, exist_ok=True)

        for i, hdr in enumerate(sample_hdrs):
            current_sample_id = sample_id_from_path(hdr)

            try:
                current_cube = load_cube_cached(str(hdr))

                current_white_hdr, current_dark_hdr, current_white_cube, current_dark_cube = (
                    load_references_for_sample(hdr, current_cube)
                )

                current_mask, _, _ = build_mask_for_cube(
                    sample_cube=current_cube,
                    white_cube=current_white_cube,
                    dark_cube=current_dark_cube,
                )

                current_sample_dir = batch_heatmap_root / current_sample_id
                current_sample_dir.mkdir(parents=True, exist_ok=True)

                for index_name in selected_indices:
                    definition = index_lookup[index_name]

                    result = make_index_map(
                        cube=current_cube,
                        index_definition=definition,
                        white_cube=current_white_cube,
                        dark_cube=current_dark_cube,
                        mask=current_mask if apply_mask else None,
                        clip_output=clip_output,
                        max_distance_nm=float(max_distance_nm),
                    )

                    png_path = current_sample_dir / f"{current_sample_id}_{index_name}.png"

                    save_heatmap_png(
                        heatmap=result["heatmap"],
                        output_path=png_path,
                        title=f"{index_name} — {current_sample_id}",
                    )

                    rows.append(
                        {
                            "sample_id": current_sample_id,
                            "index_name": index_name,
                            "a_actual_nm": result["a_actual_nm"],
                            "b_actual_nm": result["b_actual_nm"],
                            "a_band_index": result["a_band_index"],
                            "b_band_index": result["b_band_index"],
                            "png_path": str(png_path),
                            "status": "success",
                            "error": None,
                        }
                    )

            except Exception as error:
                rows.append(
                    {
                        "sample_id": current_sample_id,
                        "index_name": None,
                        "status": "failed",
                        "error": str(error),
                    }
                )

            progress.progress((i + 1) / len(sample_hdrs))

        batch_heatmap_summary_df = pd.DataFrame(rows)
        batch_heatmap_summary_path = batch_heatmap_root / "batch_heatmap_summary.csv"
        batch_heatmap_summary_df.to_csv(batch_heatmap_summary_path, index=False)

        st.session_state["batch_heatmap_summary_df"] = batch_heatmap_summary_df
        st.session_state["batch_heatmap_summary_path"] = str(batch_heatmap_summary_path)

        st.success("Batch heatmap export completed.")

if "batch_heatmap_summary_df" in st.session_state:
    st.subheader("Batch Heatmap Export Summary")

    batch_heatmap_summary_df = st.session_state["batch_heatmap_summary_df"]

    st.write(f"Saved summary: `{st.session_state['batch_heatmap_summary_path']}`")
    st.dataframe(batch_heatmap_summary_df, use_container_width=True)

    st.download_button(
        label="Download batch heatmap summary CSV",
        data=dataframe_to_csv_bytes(batch_heatmap_summary_df),
        file_name="batch_heatmap_summary.csv",
        mime="text/csv",
        key="download_batch_heatmap_summary_csv",
    )

st.divider()


# ---------------------------------------------------------------------
# NAVIGATION
# ---------------------------------------------------------------------

nav_col1, nav_col2 = st.columns(2)

with nav_col1:
    st.page_link(
        "pages/02_Preview_and_Segmentation.py",
        label="Back: Preview and Segmentation",
        icon="⬅️",
    )

with nav_col2:
    st.page_link(
        "pages/04_Batch_Processing.py",
        label="Next: Batch Processing",
        icon="➡️",
    )