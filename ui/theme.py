from __future__ import annotations

import base64
from html import escape
from pathlib import Path
from textwrap import dedent

import streamlit as st


BRAND_NAME = "PhenoSpectra"

ASSETS_DIR = Path("assets")
ICON_FILE = ASSETS_DIR / "PhenoSpectra_icon_transparent.png"
WORDMARK_FILE = ASSETS_DIR / "PhenoSpectra_wordmark.png"


def _image_to_base64(path: Path) -> str | None:
    try:
        if not path.exists():
            return None

        return base64.b64encode(path.read_bytes()).decode("utf-8")
    except Exception:
        return None


def apply_theme() -> None:
    st.markdown(
        dedent(
            """
            <style>
            :root {
                --ps-bg-1: #10213A;
                --ps-bg-2: #1B2F4A;
                --ps-panel: rgba(255, 255, 255, 0.085);
                --ps-panel-strong: rgba(255, 255, 255, 0.12);
                --ps-border: rgba(255, 255, 255, 0.15);
                --ps-border-soft: rgba(255, 255, 255, 0.11);
                --ps-text: #EAF2FF;
                --ps-muted: #AFC2D8;
                --ps-teal: #0EA5A4;
                --ps-green: #A3E635;
                --ps-blue: #2563EB;
                --ps-purple: #6D28D9;
            }

            .stApp {
                background:
                    radial-gradient(circle at 14% 8%, rgba(37, 99, 235, 0.22), transparent 28%),
                    radial-gradient(circle at 88% 10%, rgba(109, 40, 217, 0.16), transparent 24%),
                    radial-gradient(circle at 50% 96%, rgba(34, 197, 94, 0.13), transparent 34%),
                    linear-gradient(135deg, var(--ps-bg-1), var(--ps-bg-2));
                color: var(--ps-text);
            }

            [data-testid="stSidebar"] {
                background:
                    linear-gradient(180deg, rgba(16, 33, 58, 0.98), rgba(27, 47, 74, 0.98));
                border-right: 1px solid rgba(255, 255, 255, 0.12);
            }

            [data-testid="stSidebar"] * {
                color: #DCEBFF;
            }

            h1, h2, h3 {
                color: #EAF2FF !important;
                letter-spacing: -0.02em;
            }

            p, label, span, div {
                color: inherit;
            }

            hr {
                border-color: rgba(255, 255, 255, 0.14) !important;
            }

            .ps-page-hero {
                width: 100%;
                border-radius: 26px;
                padding: 34px 36px;
                margin: 0 0 34px 0;
                background:
                    linear-gradient(135deg, rgba(255, 255, 255, 0.12), rgba(255, 255, 255, 0.045)),
                    radial-gradient(circle at 10% 20%, rgba(14, 165, 164, 0.20), transparent 32%),
                    radial-gradient(circle at 90% 12%, rgba(109, 40, 217, 0.16), transparent 32%);
                border: 1px solid rgba(255, 255, 255, 0.14);
                box-shadow:
                    0 18px 50px rgba(0, 0, 0, 0.24),
                    inset 0 1px 0 rgba(255, 255, 255, 0.12);
                position: relative;
                overflow: hidden;
            }

            .ps-page-hero::before {
                content: "";
                position: absolute;
                top: 0;
                left: 24px;
                right: 24px;
                height: 5px;
                border-radius: 999px;
                background: linear-gradient(
                    90deg,
                    #6D28D9,
                    #2563EB,
                    #0EA5A4,
                    #22C55E,
                    #A3E635
                );
            }

            .ps-brand-row {
                display: flex;
                align-items: center;
                gap: 18px;
                margin-bottom: 26px;
            }

            .ps-brand-icon {
                width: 76px;
                height: 76px;
                border-radius: 20px;
                filter: drop-shadow(0 12px 24px rgba(0, 0, 0, 0.32));
            }

            .ps-brand-wordmark {
                height: 72px;
                width: auto;
                max-width: 460px;
                object-fit: contain;
            }

            .ps-brand-text {
                font-size: 1.75rem;
                font-weight: 800;
                color: #F4FAFF;
                letter-spacing: -0.03em;
            }

            .ps-page-title {
                font-size: clamp(2.2rem, 4vw, 4.2rem);
                line-height: 1.0;
                font-weight: 850;
                color: #F4FAFF;
                letter-spacing: -0.055em;
                margin-bottom: 14px;
            }

            .ps-page-subtitle {
                font-size: 1.08rem;
                line-height: 1.65;
                color: #BFD1E6;
                max-width: 900px;
            }

            div[data-testid="stMetric"] {
                background: rgba(255, 255, 255, 0.075);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 18px;
                padding: 18px 20px;
                box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
            }

            div[data-testid="stMetric"] label {
                color: #AFC2D8 !important;
            }

            div[data-testid="stMetricValue"] {
                color: #F4FAFF !important;
            }

            .stButton > button,
            .stDownloadButton > button,
            [data-testid="stPageLink"] a {
                border-radius: 12px !important;
                border: 1px solid rgba(255, 255, 255, 0.18) !important;
                background: rgba(255, 255, 255, 0.075) !important;
                color: #EAF2FF !important;
                transition: all 0.18s ease;
            }

            .stButton > button:hover,
            .stDownloadButton > button:hover,
            [data-testid="stPageLink"] a:hover {
                border-color: rgba(14, 165, 164, 0.75) !important;
                box-shadow: 0 0 0 3px rgba(14, 165, 164, 0.14);
                transform: translateY(-1px);
            }

            div[data-baseweb="select"] > div,
            div[data-baseweb="input"] > div,
            textarea,
            input {
                background-color: rgba(255, 255, 255, 0.075) !important;
                border-color: rgba(255, 255, 255, 0.12) !important;
                color: #EAF2FF !important;
                border-radius: 12px !important;
            }

            div[data-testid="stDataFrame"] {
                border-radius: 14px;
                overflow: hidden;
                border: 1px solid rgba(255, 255, 255, 0.10);
            }

            code {
                color: #67E28E !important;
                background: rgba(0, 0, 0, 0.30) !important;
                border-radius: 6px;
                padding: 2px 6px;
            }

            .stAlert {
                border-radius: 14px !important;
            }

            button[kind="primary"] {
                background: linear-gradient(90deg, #0EA5A4, #22C55E) !important;
                color: #062018 !important;
                font-weight: 800 !important;
                border: none !important;
            }
            </style>
            """
        ),
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str | None = None) -> None:
    safe_title = escape(str(title))
    safe_subtitle = escape(str(subtitle)) if subtitle else ""

    icon_b64 = _image_to_base64(ICON_FILE)
    wordmark_b64 = _image_to_base64(WORDMARK_FILE)

    if icon_b64 is not None:
        icon_html = (
            f'<img class="ps-brand-icon" '
            f'src="data:image/png;base64,{icon_b64}" '
            f'alt="{BRAND_NAME} icon" />'
        )
    else:
        icon_html = '<div class="ps-brand-icon"></div>'

    if wordmark_b64 is not None:
        brand_html = (
            f'<img class="ps-brand-wordmark" '
            f'src="data:image/png;base64,{wordmark_b64}" '
            f'alt="{BRAND_NAME}" />'
        )
    else:
        brand_html = f'<div class="ps-brand-text">{BRAND_NAME}</div>'

    subtitle_html = (
        f'<div class="ps-page-subtitle">{safe_subtitle}</div>'
        if safe_subtitle
        else ""
    )

    st.markdown(
        dedent(
            f"""
            <div class="ps-page-hero">
                <div class="ps-brand-row">
                    {icon_html}
                    {brand_html}
                </div>
                <div class="ps-page-title">{safe_title}</div>
                {subtitle_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )