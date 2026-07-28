from __future__ import annotations

from textwrap import dedent

import streamlit as st


st.set_page_config(
    page_title="PhenoSpectra Documentation",
    layout="wide",
)


st.markdown(
    dedent(
        """
        <style>
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(37, 99, 235, 0.12), transparent 32%),
                    radial-gradient(circle at top right, rgba(22, 163, 74, 0.12), transparent 30%),
                    linear-gradient(135deg, #f8fafc 0%, #eef2ff 45%, #f0fdf4 100%);
            }

            .doc-shell {
                max-width: 1120px;
                margin: 0 auto;
                padding: 2.5rem 1rem 4rem 1rem;
            }

            .doc-header {
                padding: 2rem;
                border-radius: 28px;
                background: rgba(255,255,255,0.76);
                border: 1px solid rgba(226,232,240,0.9);
                box-shadow: 0 20px 60px rgba(15,23,42,0.08);
                margin-bottom: 1.5rem;
            }

            .doc-title {
                font-size: 2.6rem;
                font-weight: 900;
                letter-spacing: -0.04em;
                color: #0f172a;
                margin-bottom: 0.4rem;
            }

            .doc-subtitle {
                color: #64748b;
                font-size: 1.08rem;
                line-height: 1.7;
            }

            .doc-card {
                padding: 1.35rem;
                border-radius: 22px;
                background: rgba(255,255,255,0.74);
                border: 1px solid rgba(226,232,240,0.9);
                box-shadow: 0 14px 40px rgba(15,23,42,0.06);
                min-height: 160px;
                margin-bottom: 1rem;
            }

            .doc-card-title {
                font-size: 1.12rem;
                font-weight: 850;
                color: #0f172a;
                margin-bottom: 0.5rem;
            }

            .doc-card-text {
                color: #475569;
                line-height: 1.65;
                font-size: 0.98rem;
            }

            .doc-pill {
                display: inline-block;
                padding: 0.36rem 0.7rem;
                border-radius: 999px;
                background: rgba(37,99,235,0.09);
                color: #1d4ed8;
                font-weight: 800;
                font-size: 0.78rem;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                margin-bottom: 0.75rem;
            }
        </style>
        """
    ),
    unsafe_allow_html=True,
)


st.markdown(
    dedent(
        """
        <div class="doc-shell">
            <div class="doc-header">
                <div class="doc-title">PhenoSpectra Documentation</div>
                <div class="doc-subtitle">
                    PhenoSpectra is a modular hyperspectral workflow platform for agricultural
                    datasets. This page summarizes the current workflow, supported formats, and
                    validation status.
                </div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)


col1, col2 = st.columns(2)

with col1:
    st.markdown(
        dedent(
            """
            <div class="doc-card">
                <div class="doc-pill">Workflow</div>
                <div class="doc-card-title">Core pipeline</div>
                <div class="doc-card-text">
                    Dataset setup, standardization, preview, segmentation, heatmaps,
                    batch feature extraction, label merging, feature selection, modeling,
                    and result export.
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        dedent(
            """
            <div class="doc-card">
                <div class="doc-pill">Formats</div>
                <div class="doc-card-title">Dataset preparation</div>
                <div class="doc-card-text">
                    Downstream analysis uses ENVI-style hyperspectral files. Current
                    standardization supports .hdr, .npy, .npz, and .mat datasets.
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        dedent(
            """
            <div class="doc-card">
                <div class="doc-pill">Analysis</div>
                <div class="doc-card-title">Modeling tasks</div>
                <div class="doc-card-text">
                    PhenoSpectra supports both classification and regression depending on the
                    selected label column, including public crop/weed classification and
                    severity-style prediction workflows.
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        dedent(
            """
            <div class="doc-card">
                <div class="doc-pill">Validation</div>
                <div class="doc-card-title">Current validation status</div>
                <div class="doc-card-text">
                    The workflow has been tested on internal potato hyperspectral data and
                    a public WeedCube hyperspectral classification dataset, including
                    standardization, segmentation, heatmaps, features, labels, and modeling.
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


st.divider()

st.page_link(
    "app.py",
    label="Back to PhenoSpectra Home",
)