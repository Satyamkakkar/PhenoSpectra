from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from spectraflow.batch import find_sample_hdrs, sample_id_from_path
from ui.helpers import resolve_batch_mode


st.set_page_config(
    page_title="Dataset Loader",
    page_icon="📁",
    layout="wide",
)

st.title("📁 1. Dataset Loader")

st.markdown(
    """
    Load the dataset folder first.  
    The app will scan for sample `.hdr` files and store them for the next pages.
    """
)

st.divider()

data_mode = st.radio(
    "Choose dataset mode",
    options=[
        "Already calibrated cube",
        "Raw cube with white/dark references",
    ],
    horizontal=True,
    index=1 if st.session_state.get("batch_mode") == "raw" else 0,
)

batch_mode = resolve_batch_mode(data_mode)

dataset_root = st.text_input(
    "Dataset root folder",
    value=st.session_state.get("dataset_root", ""),
    placeholder="/Users/satyamkakkar/.../folder_containing_hsi_samples",
)

col1, col2 = st.columns(2)

with col1:
    max_samples_to_use = st.number_input(
        "Max samples to use",
        min_value=1,
        max_value=1000,
        value=int(st.session_state.get("max_samples_to_use", 10)),
        step=1,
    )

with col2:
    clip_output = st.checkbox(
        "Clip calibrated reflectance to 0–1",
        value=bool(st.session_state.get("clip_output", True)),
    )

scan = st.button("Scan dataset folder", type="primary")

if scan:
    if not dataset_root:
        st.warning("Enter a dataset root folder first.")
        st.stop()

    try:
        dataset_root_path = Path(dataset_root).expanduser().resolve()

        if not dataset_root_path.exists():
            st.error("Dataset root folder does not exist.")
            st.stop()

        all_sample_hdrs = find_sample_hdrs(dataset_root_path)

        if len(all_sample_hdrs) == 0:
            st.error("No sample `.hdr` files found.")
            st.stop()

        sample_hdrs = all_sample_hdrs[: int(max_samples_to_use)]

        st.session_state["dataset_root"] = str(dataset_root_path)
        st.session_state["batch_mode"] = batch_mode
        st.session_state["data_mode"] = data_mode
        st.session_state["max_samples_to_use"] = int(max_samples_to_use)
        st.session_state["clip_output"] = bool(clip_output)
        st.session_state["all_sample_hdrs"] = [str(p) for p in all_sample_hdrs]
        st.session_state["sample_hdrs"] = [str(p) for p in sample_hdrs]

    except Exception as error:
        st.error("Could not scan dataset folder.")
        st.exception(error)

if "sample_hdrs" in st.session_state:
    sample_hdrs = [Path(p) for p in st.session_state["sample_hdrs"]]
    all_count = len(st.session_state.get("all_sample_hdrs", sample_hdrs))

    st.success(
        f"Found {all_count} sample HDR files. "
        f"Using first {len(sample_hdrs)} sample(s)."
    )

    st.subheader("Detected Samples")

    detected_df = pd.DataFrame(
        {
            "sample_index": list(range(1, len(sample_hdrs) + 1)),
            "sample_id": [sample_id_from_path(p) for p in sample_hdrs],
            "hdr_path": [str(p) for p in sample_hdrs],
        }
    )

    st.dataframe(detected_df, use_container_width=True)

    st.success("Dataset is loaded. Continue to the next step.")

    nav_col1, nav_col2 = st.columns([1, 2])

    with nav_col1:
        st.page_link(
            "pages/02_Preview_and_Segmentation.py",
            label="Next: Preview and Segmentation",
            icon="➡️",
        )

    with nav_col2:
        st.caption(
            "You can also use the left sidebar to jump between workflow pages."
        )
else:
    st.info("Enter a dataset folder and click **Scan dataset folder**.")