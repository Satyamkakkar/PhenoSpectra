from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from spectraflow.io import open_hsi
from spectraflow.visualization import normalize_for_display
from spectraflow.calibration import calibrate_cube_band
from spectraflow.batch import sample_id_from_path


@st.cache_resource(show_spinner=False)
def load_cube_cached(hdr_path: str):
    return open_hsi(hdr_path)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def resolve_batch_mode(data_mode_label: str) -> str:
    if data_mode_label == "Raw cube with white/dark references":
        return "raw"
    return "calibrated"


def make_sample_label(index: int, hdr_path: Path) -> str:
    sample_id = sample_id_from_path(hdr_path)
    return f"{index + 1}. {sample_id}  —  {hdr_path.parent.name}"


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


def require_session_keys(required_keys: list[str], message: str):
    missing = [key for key in required_keys if key not in st.session_state]

    if missing:
        st.warning(message)
        st.stop()