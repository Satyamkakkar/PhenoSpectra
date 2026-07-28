from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="SpectraFlow AI",
    page_icon="🌈",
    layout="wide",
)

st.title("🌈 SpectraFlow AI")
st.subheader("Dataset-first hyperspectral imaging workflow")

st.markdown(
    """
    SpectraFlow AI is organized as a step-by-step workflow.

    Use the sidebar to move through the app.
    """
)

st.divider()

st.header("Workflow")

st.markdown(
    """
    **1. Dataset Loader**  
    Load a folder of hyperspectral cubes.

    **2. Preview and Segmentation**  
    Select one cube, tune calibration, band selection, and segmentation.

    **3. Batch Processing + Feature Engineering**  
    Apply the selected settings to the full dataset and create feature tables.

    **4. Label Manager**  
    Merge feature tables with labels or targets.

    **5. Feature Selection**  
    Rank wavelengths and engineered features using ANOVA, mutual information, etc.

    **6. Modeling Studio**  
    Train classification or regression models.

    **7. Results and Downloads**  
    Inspect and download generated files.
    """
)

st.info(
    "Start from the Dataset Loader page in the left sidebar."
)