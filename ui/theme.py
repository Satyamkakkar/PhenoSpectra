from __future__ import annotations

import base64
from pathlib import Path
from textwrap import dedent

import streamlit as st


BRAND_NAME = "PhenoSpectra"

ASSETS_DIR = Path("assets")
ICON_FILE = ASSETS_DIR / "PhenoSpectra_icon_transparent.png"
WORDMARK_FILE = ASSETS_DIR / "PhenoSpectra_wordmark.png"


def _image_to_base64(path: Path) -> str | None:
    if not path.exists():
        return None

    try:
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"
    except Exception:
        return None


def apply_theme() -> None:
    """
    Apply the shared PhenoSpectra visual theme.

    Styling only. No data processing, callbacks, or widget behavior is changed.
    """
    st.markdown(
        dedent(
            """
            <style>
                @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Space+Grotesk:wght@500;600;700&display=swap');

                :root {
                    --ps-bg-1: #10213A;
                    --ps-bg-2: #1B2F4A;
                    --ps-panel: rgba(255, 255, 255, 0.085);
                    --ps-panel-strong: rgba(255, 255, 255, 0.12);
                    --ps-border: rgba(255, 255, 255, 0.15);
                    --ps-border-soft: rgba(255, 255, 255, 0.11);
                    --ps-text: #EAF2FF;
                    --ps-muted: #A7B7D1;
                    --ps-muted-2: #7F91AE;
                    --ps-violet: #6D28D9;
                    --ps-blue: #2563EB;
                    --ps-teal: #0EA5A4;
                    --ps-green: #22C55E;
                    --ps-lime: #A3E635;
                    --ps-radius-lg: 28px;
                    --ps-radius-md: 18px;
                    --ps-shadow: 0 24px 70px rgba(0, 0, 0, 0.28);
                    --ps-shadow-soft: 0 14px 38px rgba(0, 0, 0, 0.20);
                    --ps-gradient: linear-gradient(90deg, #6D28D9, #2563EB, #0EA5A4, #22C55E, #A3E635);
                }

                html, body, [class*="css"] {
                    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                }

                .stApp {
                    background:
                        radial-gradient(circle at 14% 8%, rgba(37, 99, 235, 0.22), transparent 28%),
                        radial-gradient(circle at 88% 10%, rgba(109, 40, 217, 0.16), transparent 24%),
                        radial-gradient(circle at 50% 96%, rgba(34, 197, 94, 0.13), transparent 34%),
                        linear-gradient(135deg, var(--ps-bg-1), var(--ps-bg-2));
                    color: var(--ps-text);
                }

                section.main > div {
                    padding-top: 1.1rem;
                    padding-bottom: 3rem;
                }

                /* Sidebar */
                [data-testid="stSidebar"] {
                    background:
                        linear-gradient(180deg, rgba(16, 33, 58, 0.98), rgba(27, 47, 74, 0.98));
                    border-right: 1px solid rgba(255, 255, 255, 0.12);
                }

                [data-testid="stSidebar"] * {
                    color: #DCE8FA;
                }

                [data-testid="stSidebar"] [data-testid="stPageLink"] a {
                    border-radius: 14px;
                    margin: 0.12rem 0.35rem;
                    padding: 0.55rem 0.65rem;
                    color: #DCE8FA !important;
                    font-weight: 600;
                }

                [data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {
                    background: rgba(255, 255, 255, 0.08);
                }

                /* Main text */
                h1, h2, h3 {
                    font-family: "Space Grotesk", "Inter", sans-serif !important;
                    color: var(--ps-text) !important;
                    letter-spacing: -0.045em;
                }

                h4, h5, h6, p, label, span, div {
                    color: inherit;
                }

                /* Remove header anchor icons */
                h1 a, h2 a, h3 a {
                    display: none !important;
                }

                /* Page header */
                .ps-page-header {
                    position: relative;
                    overflow: hidden;
                    border-radius: var(--ps-radius-lg);
                    padding: 1.45rem 1.65rem;
                    margin-bottom: 1.4rem;
                    background:
                        linear-gradient(180deg, rgba(255,255,255,0.085), rgba(255,255,255,0.045));
                    border: 1px solid var(--ps-border);
                    box-shadow: var(--ps-shadow-soft);
                }

                .ps-page-header::before {
                    content: "";
                    position: absolute;
                    top: 0;
                    left: 0;
                    right: 0;
                    height: 5px;
                    background: var(--ps-gradient);
                    opacity: 0.95;
                }

                .ps-page-header-inner {
                    display: flex;
                    align-items: center;
                    justify-content: space-between;
                    gap: 1.2rem;
                    position: relative;
                    z-index: 2;
                }

                .ps-page-brand {
                    display: flex;
                    align-items: center;
                    gap: 0.9rem;
                    min-width: 230px;
                }

                .ps-logo-img {
                    width: 48px;
                    height: 48px;
                    object-fit: contain;
                    filter: drop-shadow(0 10px 18px rgba(0,0,0,0.32));
                }

                .ps-logo-fallback {
                    width: 48px;
                    height: 48px;
                    border-radius: 16px;
                    background:
                        linear-gradient(135deg, #6D28D9, #2563EB 35%, #0EA5A4 58%, #22C55E 80%, #A3E635);
                    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28);
                    position: relative;
                    flex-shrink: 0;
                }

                .ps-logo-fallback::after {
                    content: "";
                    position: absolute;
                    left: 10px;
                    right: 10px;
                    top: 23px;
                    height: 3px;
                    border-radius: 999px;
                    background: rgba(255, 255, 255, 0.92);
                    transform: rotate(-23deg);
                    box-shadow: 0 8px 0 rgba(255,255,255,0.55);
                }

                .ps-wordmark-img {
                    height: 34px;
                    width: auto;
                    object-fit: contain;
                    filter: drop-shadow(0 8px 16px rgba(0,0,0,0.26));
                }

                .ps-wordmark-fallback {
                    font-family: "Space Grotesk", "Inter", sans-serif;
                    font-weight: 700;
                    letter-spacing: -0.055em;
                    font-size: 1.45rem;
                    color: #F8FBFF;
                    line-height: 1;
                }

                .ps-page-title-wrap {
                    flex: 1;
                    text-align: right;
                }

                .ps-page-title {
                    font-family: "Space Grotesk", "Inter", sans-serif;
                    font-size: clamp(1.8rem, 3vw, 2.65rem);
                    font-weight: 700;
                    letter-spacing: -0.055em;
                    line-height: 1.05;
                    color: #F8FBFF;
                    margin: 0;
                }

                .ps-page-subtitle {
                    max-width: 720px;
                    margin: 0.55rem 0 0 auto;
                    color: var(--ps-muted);
                    font-size: 0.98rem;
                    line-height: 1.58;
                    font-weight: 400;
                }

                /* Generic glass panels/cards */
                .stAlert,
                div[data-testid="stExpander"],
                div[data-testid="stDataFrame"],
                div[data-testid="stMetric"],
                div[data-testid="stForm"] {
                    border-radius: var(--ps-radius-md) !important;
                }

                div[data-testid="stExpander"] {
                    background: rgba(255,255,255,0.052);
                    border: 1px solid var(--ps-border-soft);
                    box-shadow: 0 12px 34px rgba(0,0,0,0.14);
                }

                div[data-testid="stMetric"] {
                    background: rgba(255,255,255,0.060);
                    border: 1px solid var(--ps-border-soft);
                    padding: 1rem;
                    box-shadow: 0 12px 30px rgba(0,0,0,0.16);
                }

                div[data-testid="stMetric"] label {
                    color: var(--ps-muted) !important;
                }

                div[data-testid="stMetricValue"] {
                    font-family: "Space Grotesk", "Inter", sans-serif;
                    color: #F8FBFF !important;
                    letter-spacing: -0.04em;
                }

                /* Inputs */
                div[data-baseweb="input"] > div,
                div[data-baseweb="select"] > div,
                div[data-baseweb="textarea"] > div,
                div[data-baseweb="base-input"] {
                    background: rgba(255,255,255,0.075) !important;
                    border: 1px solid rgba(255,255,255,0.13) !important;
                    border-radius: 14px !important;
                    color: #F8FBFF !important;
                }

                input, textarea {
                    color: #F8FBFF !important;
                }

                input::placeholder, textarea::placeholder {
                    color: rgba(220,232,250,0.48) !important;
                }

                label, .stMarkdown, .stText {
                    color: #DCE8FA;
                }

                /* Buttons */
                .stButton > button,
                .stDownloadButton > button {
                    border-radius: 999px !important;
                    border: 1px solid rgba(255,255,255,0.12) !important;
                    background:
                        linear-gradient(135deg, rgba(37,99,235,0.95), rgba(14,165,164,0.90)) !important;
                    color: white !important;
                    font-weight: 800 !important;
                    letter-spacing: -0.01em;
                    box-shadow: 0 14px 34px rgba(37,99,235,0.26);
                    transition: all 0.18s ease;
                }

                .stButton > button:hover,
                .stDownloadButton > button:hover {
                    transform: translateY(-1px);
                    box-shadow: 0 18px 44px rgba(37,99,235,0.34);
                    border-color: rgba(163,230,53,0.35) !important;
                }

                /* Page links */
                div[data-testid="stPageLink"] a {
                    border-radius: 999px;
                    background: rgba(255,255,255,0.070);
                    border: 1px solid rgba(255,255,255,0.12);
                    color: #EAF2FF !important;
                    font-weight: 750;
                    box-shadow: 0 12px 30px rgba(0,0,0,0.16);
                }

                div[data-testid="stPageLink"] a:hover {
                    background: rgba(255,255,255,0.12);
                }

                /* Tabs */
                div[data-baseweb="tab-list"] {
                    gap: 0.35rem;
                    background: rgba(255,255,255,0.045);
                    padding: 0.35rem;
                    border-radius: 999px;
                    border: 1px solid rgba(255,255,255,0.09);
                    box-shadow: 0 10px 28px rgba(0,0,0,0.14);
                }

                button[data-baseweb="tab"] {
                    border-radius: 999px !important;
                    padding: 0.45rem 1rem !important;
                    color: var(--ps-muted) !important;
                    font-weight: 750 !important;
                }

                button[data-baseweb="tab"][aria-selected="true"] {
                    background: linear-gradient(135deg, rgba(37,99,235,0.95), rgba(14,165,164,0.86)) !important;
                    color: #FFFFFF !important;
                }

                button[data-baseweb="tab"] p {
                    color: inherit !important;
                }

                /* Radio / checkbox polish */
                [data-testid="stRadio"] label,
                [data-testid="stCheckbox"] label {
                    color: #DCE8FA !important;
                }

                /* Sliders */
                div[data-testid="stSlider"] div {
                    color: #DCE8FA;
                }

                /* Dividers */
                hr {
                    border: none;
                    height: 1px;
                    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.16), transparent);
                    margin: 1.4rem 0;
                }

                /* Dataframe container */
                div[data-testid="stDataFrame"] {
                    background: rgba(255,255,255,0.05);
                    border: 1px solid rgba(255,255,255,0.08);
                    overflow: hidden;
                }

                /* Captions */
                .stCaption, caption, small {
                    color: var(--ps-muted-2) !important;
                }

                /* Code blocks */
                code, pre {
                    background: rgba(255,255,255,0.075) !important;
                    color: #DCE8FA !important;
                    border-radius: 12px !important;
                }

                /* Responsive header */
                @media (max-width: 850px) {
                    .ps-page-header-inner {
                        flex-direction: column;
                        align-items: flex-start;
                    }

                    .ps-page-title-wrap {
                        text-align: left;
                    }

                    .ps-page-subtitle {
                        margin-left: 0;
                        margin-right: 0;
                    }
                }
            </style>
            """
        ),
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str | None = None) -> None:
    """
    Render a consistent branded page header.
    """
    icon_src = _image_to_base64(ICON_FILE)
    wordmark_src = _image_to_base64(WORDMARK_FILE)

    if icon_src:
        logo_html = f'<img class="ps-logo-img" src="{icon_src}" alt="PhenoSpectra logo" />'
    else:
        logo_html = '<div class="ps-logo-fallback"></div>'

    if wordmark_src:
        wordmark_html = f'<img class="ps-wordmark-img" src="{wordmark_src}" alt="PhenoSpectra wordmark" />'
    else:
        wordmark_html = '<div class="ps-wordmark-fallback">PhenoSpectra</div>'

    subtitle_html = ""
    if subtitle:
        subtitle_html = f'<div class="ps-page-subtitle">{subtitle}</div>'

    st.markdown(
        dedent(
            f"""
            <div class="ps-page-header">
                <div class="ps-page-header-inner">
                    <div class="ps-page-brand">
                        {logo_html}
                        {wordmark_html}
                    </div>

                    <div class="ps-page-title-wrap">
                        <div class="ps-page-title">{title}</div>
                        {subtitle_html}
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )