from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.express as px
import streamlit as st

from spectraflow.io import (
    open_hsi,
    cube_summary,
    choose_default_rgb_bands,
    read_band,
    read_pixel_spectrum,
)
from spectraflow.visualization import normalize_for_display, make_pseudo_rgb


st.set_page_config(
    page_title="SpectraFlow AI",
    page_icon="🌈",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_cube_cached(hdr_path: str):
    return open_hsi(hdr_path)


st.title("🌈 SpectraFlow AI")
st.subheader("Phase 1: Hyperspectral Cube Viewer")

st.markdown(
    """
    This is the first safe version of SpectraFlow AI.

    It does **not** load the full cube unnecessarily.  
    It opens the ENVI header, reads selected bands, creates pseudo-RGB previews,
    and plots single-pixel spectra.
    """
)

hdr_path = st.text_input(
    "Enter full path to your ENVI .hdr file",
    placeholder="/Users/satyam/Desktop/sample_cube/capture/frame.hdr",
)

if hdr_path:
    try:
        cube = load_cube_cached(hdr_path)
        summary = cube_summary(cube)

        rows, cols, bands = cube.shape

        st.success("Cube opened successfully.")

        st.header("1. Cube Metadata")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", rows)
        col2.metric("Columns", cols)
        col3.metric("Bands", bands)
        col4.metric(
            "Estimated float32 size",
            f"{summary['estimated_float32_full_cube_mb']:.1f} MB",
        )

        with st.expander("Show full metadata summary"):
            st.json(summary)

        st.header("2. Band Viewer")

        selected_band = st.slider(
            "Select band index",
            min_value=0,
            max_value=bands - 1,
            value=bands // 2,
            step=1,
        )

        band = read_band(cube, selected_band)
        band_norm = normalize_for_display(band)

        if cube.wavelengths is not None:
            wavelength_text = f" | Wavelength: {cube.wavelengths[selected_band]:.2f} nm"
        else:
            wavelength_text = ""

        st.image(
            band_norm,
            caption=f"Band {selected_band}{wavelength_text}",
            use_container_width=True,
        )

        st.header("3. Pseudo-RGB Preview")

        default_r, default_g, default_b = choose_default_rgb_bands(cube)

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

        rgb = make_pseudo_rgb(cube, (int(r_band), int(g_band), int(b_band)))

        st.image(
            rgb,
            caption=f"Pseudo-RGB using bands R={r_band}, G={g_band}, B={b_band}",
            use_container_width=True,
        )

        st.header("4. Pixel Spectrum")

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

        spectrum = read_pixel_spectrum(cube, row, col)

        if cube.wavelengths is not None and len(cube.wavelengths) == len(spectrum):
            x_values = cube.wavelengths
            x_label = "Wavelength (nm)"
        else:
            x_values = np.arange(len(spectrum))
            x_label = "Band index"

        fig = px.line(
            x=x_values,
            y=spectrum,
            labels={"x": x_label, "y": "Intensity"},
            title=f"Pixel spectrum at row={row}, col={col}",
        )

        st.plotly_chart(fig, use_container_width=True)

    except Exception as error:
        st.error("Something went wrong while opening or displaying the cube.")
        st.exception(error)

else:
    st.info("Enter a local `.hdr` file path to begin.")