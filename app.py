from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components


st.set_page_config(
    page_title="PhenoSpectra",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
        .stApp {
            background:
                radial-gradient(circle at 20% 10%, rgba(59,130,246,0.14), transparent 28%),
                radial-gradient(circle at 82% 15%, rgba(168,85,247,0.10), transparent 22%),
                linear-gradient(180deg, #050812 0%, #08111f 48%, #0a1220 100%);
        }

        section.main > div {
            padding-top: 0.35rem;
        }

        div[data-testid="stPageLink"] {
            text-align: center;
            margin-top: -0.8rem;
        }

        div[data-testid="stPageLink"] a {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            padding: 0.78rem 1.45rem;
            background: linear-gradient(135deg, #2563eb, #06b6d4);
            color: white !important;
            font-weight: 800;
            border: none;
            box-shadow: 0 16px 36px rgba(37, 99, 235, 0.30);
            text-decoration: none;
        }

        div[data-testid="stPageLink"] a:hover {
            transform: translateY(-1px);
            box-shadow: 0 20px 46px rgba(37, 99, 235, 0.38);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


landing_html = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />

<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    html, body {
        margin: 0;
        padding: 0;
        background:
            radial-gradient(circle at 12% 14%, rgba(59,130,246,0.12), transparent 26%),
            radial-gradient(circle at 86% 12%, rgba(168,85,247,0.10), transparent 20%),
            radial-gradient(circle at 50% 105%, rgba(20,184,166,0.10), transparent 32%),
            linear-gradient(180deg, #050812 0%, #08111f 46%, #0a1220 100%);
        color: #eaf2ff;
        overflow-x: hidden;
        font-family: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    .app-shell {
        max-width: 1280px;
        margin: 0 auto;
        padding: 26px 28px 40px 28px;
    }

    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 18px;
        margin-bottom: 24px;
        opacity: 0;
        animation: fadeDown 0.9s ease-out 0.15s forwards;
    }

    .brand-wrap {
        display: inline-flex;
        align-items: center;
        gap: 13px;
        padding: 9px 17px 9px 10px;
        border-radius: 999px;
        background: rgba(255,255,255,0.055);
        border: 1px solid rgba(255,255,255,0.10);
        box-shadow: 0 16px 34px rgba(0,0,0,0.24);
        backdrop-filter: blur(16px);
    }

    .mini-logo {
        width: 42px;
        height: 42px;
        display: block;
    }

    .brand-name {
        font-family: "Space Grotesk", sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #f8fbff;
        letter-spacing: -0.045em;
        line-height: 1;
    }

    .doc-link {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 12px 18px;
        border-radius: 999px;
        background: rgba(255,255,255,0.055);
        color: #f8fbff;
        border: 1px solid rgba(255,255,255,0.10);
        text-decoration: none;
        font-weight: 600;
        font-size: 0.94rem;
        letter-spacing: -0.01em;
        backdrop-filter: blur(16px);
        transition: 0.2s ease;
    }

    .doc-link:hover {
        transform: translateY(-1px);
        background: rgba(255,255,255,0.10);
    }

    .hero-card {
        position: relative;
        overflow: hidden;
        border-radius: 36px;
        min-height: 700px;
        background:
            linear-gradient(180deg, rgba(255,255,255,0.070), rgba(255,255,255,0.040));
        border: 1px solid rgba(255,255,255,0.09);
        box-shadow:
            0 30px 90px rgba(0,0,0,0.34),
            inset 0 1px 0 rgba(255,255,255,0.06);
    }

    .hero-card::before {
        content: "";
        position: absolute;
        inset: 0;
        background:
            radial-gradient(circle at 20% 28%, rgba(37,99,235,0.16), transparent 28%),
            radial-gradient(circle at 78% 24%, rgba(16,185,129,0.08), transparent 24%);
        pointer-events: none;
    }

    .spectral-strip {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 9px;
        background: linear-gradient(
            90deg,
            #6d28d9 0%,
            #4f46e5 14%,
            #2563eb 28%,
            #06b6d4 43%,
            #22c55e 58%,
            #a3e635 70%,
            #f59e0b 84%,
            #ef4444 100%
        );
        box-shadow: 0 0 34px rgba(96,165,250,0.38);
        transform: scaleX(0);
        transform-origin: left;
        animation: spectralReveal 1.25s ease-out 0.35s forwards;
    }

    .hero-inner {
        position: relative;
        z-index: 2;
        padding: 86px 54px 48px 54px;
        text-align: center;
    }

    .eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 7px 13px;
        border-radius: 999px;
        background: rgba(255,255,255,0.060);
        color: #a9b9d2;
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.155em;
        font-weight: 700;
        opacity: 0;
        transform: translateY(12px);
        animation: fadeUp 0.85s ease-out 0.65s forwards;
    }

    .eyebrow-dot {
        width: 7px;
        height: 7px;
        border-radius: 999px;
        background: #22c55e;
        box-shadow: 0 0 0 0 rgba(34,197,94,0.55);
        animation: pulse 1.8s infinite;
    }

    .intro {
        margin-top: 26px;
        color: #8fa2c0;
        font-size: 0.92rem;
        text-transform: uppercase;
        letter-spacing: 0.24em;
        font-weight: 500;
        opacity: 0;
        transform: translateY(14px);
        animation: fadeUp 0.85s ease-out 1.35s forwards;
    }

    .title {
        margin-top: 10px;
        font-family: "Space Grotesk", sans-serif;
        font-size: clamp(4.6rem, 8vw, 8rem);
        line-height: 0.94;
        font-weight: 700;
        letter-spacing: -0.075em;
        color: #f8fbff;
        opacity: 0;
        transform: translateY(18px);
        animation: fadeUp 0.95s ease-out 1.65s forwards;
    }

    .title-gradient {
        background: linear-gradient(
            90deg,
            #f7fbff 0%,
            #9fc1ff 20%,
            #4f8dff 38%,
            #22d3ee 56%,
            #5ee2a0 78%,
            #d6f7a1 100%
        );
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }

    .logo-stage {
        margin: 34px auto 0 auto;
        width: 156px;
        height: 156px;
        opacity: 0;
        transform: translateY(16px) scale(0.92);
        animation: logoReveal 1.05s cubic-bezier(.2,.9,.2,1) 2.35s forwards;
    }

    .main-logo {
        width: 156px;
        height: 156px;
        display: block;
        filter: drop-shadow(0 22px 34px rgba(0,0,0,0.35));
    }

    .tagline {
        margin-top: 24px;
        font-family: "Space Grotesk", sans-serif;
        color: #f8fbff;
        font-size: clamp(1.55rem, 2.5vw, 2.28rem);
        font-weight: 600;
        letter-spacing: -0.035em;
        opacity: 0;
        transform: translateY(14px);
        animation: fadeUp 0.8s ease-out 3.05s forwards;
    }

    .tagline-gradient {
        background: linear-gradient(
            90deg,
            #9fc1ff,
            #22d3ee,
            #5ee2a0,
            #facc15,
            #fb7185
        );
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }

    .quiet-line {
        width: min(360px, 76%);
        height: 3px;
        margin: 22px auto 0 auto;
        border-radius: 999px;
        background: linear-gradient(
            90deg,
            transparent,
            #4f46e5,
            #06b6d4,
            #22c55e,
            #f59e0b,
            transparent
        );
        opacity: 0;
        transform: scaleX(0.35);
        animation: lineReveal 0.9s ease-out 3.25s forwards;
    }

    .subtitle {
        max-width: 700px;
        margin: 24px auto 0 auto;
        color: #b4c3d8;
        font-size: 1.08rem;
        font-weight: 300;
        line-height: 1.72;
        letter-spacing: -0.005em;
        opacity: 0;
        transform: translateY(14px);
        animation: fadeUp 0.9s ease-out 3.45s forwards;
    }

    .bottom-note {
        margin-top: 30px;
        color: #7f91ae;
        font-size: 0.82rem;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        font-weight: 500;
        opacity: 0;
        animation: softIn 0.9s ease-out 3.9s forwards;
    }

    @keyframes spectralReveal {
        from { transform: scaleX(0); }
        to { transform: scaleX(1); }
    }

    @keyframes fadeDown {
        from {
            opacity: 0;
            transform: translateY(-12px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes fadeUp {
        from {
            opacity: 0;
            transform: translateY(16px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes logoReveal {
        0% {
            opacity: 0;
            transform: translateY(18px) scale(0.9) rotate(-2deg);
        }
        60% {
            opacity: 1;
            transform: translateY(0) scale(1.035) rotate(0deg);
        }
        100% {
            opacity: 1;
            transform: translateY(0) scale(1) rotate(0deg);
        }
    }

    @keyframes lineReveal {
        from {
            opacity: 0;
            transform: scaleX(0.35);
        }
        to {
            opacity: 0.95;
            transform: scaleX(1);
        }
    }

    @keyframes softIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }

    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(34,197,94,0.50); }
        70% { box-shadow: 0 0 0 10px rgba(34,197,94,0); }
        100% { box-shadow: 0 0 0 0 rgba(34,197,94,0); }
    }
</style>
</head>

<body>
    <div class="app-shell">
        <div class="topbar">
            <div class="brand-wrap">
                <svg class="mini-logo" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <linearGradient id="miniGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                            <stop offset="0%" stop-color="#4f46e5"/>
                            <stop offset="28%" stop-color="#2563eb"/>
                            <stop offset="52%" stop-color="#06b6d4"/>
                            <stop offset="74%" stop-color="#22c55e"/>
                            <stop offset="100%" stop-color="#f59e0b"/>
                        </linearGradient>
                    </defs>
                    <rect x="14" y="14" width="92" height="92" rx="28" fill="#08111f" stroke="rgba(255,255,255,0.16)" stroke-width="2"/>
                    <path d="M30 72 C43 51, 58 45, 88 34" fill="none" stroke="url(#miniGrad)" stroke-width="8" stroke-linecap="round"/>
                    <path d="M34 88 L48 80 L62 86 L78 72 L92 76" fill="none" stroke="rgba(255,255,255,0.70)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
                    <circle cx="88" cy="34" r="5" fill="#22c55e"/>
                </svg>
                <div class="brand-name">PhenoSpectra</div>
            </div>

            <a class="doc-link" href="/Documentation" target="_parent">Documentation</a>
        </div>

        <div class="hero-card">
            <div class="spectral-strip"></div>

            <div class="hero-inner">
                <div class="eyebrow">
                    <span class="eyebrow-dot"></span>
                    Agricultural hyperspectral intelligence
                </div>

                <div class="intro">Introducing</div>

                <div class="title">
                    <span class="title-gradient">PhenoSpectra</span>
                </div>

                <div class="logo-stage">
                    <svg class="main-logo" viewBox="0 0 180 180" xmlns="http://www.w3.org/2000/svg" aria-label="PhenoSpectra logo">
                        <defs>
                            <linearGradient id="orbGrad" x1="10%" y1="5%" x2="90%" y2="95%">
                                <stop offset="0%" stop-color="#6d28d9"/>
                                <stop offset="22%" stop-color="#2563eb"/>
                                <stop offset="45%" stop-color="#06b6d4"/>
                                <stop offset="66%" stop-color="#22c55e"/>
                                <stop offset="82%" stop-color="#f59e0b"/>
                                <stop offset="100%" stop-color="#ef4444"/>
                            </linearGradient>

                            <linearGradient id="bandGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                                <stop offset="0%" stop-color="#8b5cf6"/>
                                <stop offset="20%" stop-color="#3b82f6"/>
                                <stop offset="42%" stop-color="#06b6d4"/>
                                <stop offset="62%" stop-color="#22c55e"/>
                                <stop offset="78%" stop-color="#facc15"/>
                                <stop offset="100%" stop-color="#ef4444"/>
                            </linearGradient>

                            <filter id="logoGlow" x="-35%" y="-35%" width="170%" height="170%">
                                <feGaussianBlur stdDeviation="5" result="blur"/>
                                <feColorMatrix in="blur" type="matrix"
                                  values="0 0 0 0 0.20
                                          0 0 0 0 0.55
                                          0 0 0 0 1.00
                                          0 0 0 0.45 0"/>
                                <feMerge>
                                    <feMergeNode/>
                                    <feMergeNode in="SourceGraphic"/>
                                </feMerge>
                            </filter>
                        </defs>

                        <circle cx="90" cy="90" r="74" fill="#07101f" stroke="rgba(255,255,255,0.14)" stroke-width="2"/>
                        <circle cx="90" cy="90" r="62" fill="rgba(255,255,255,0.035)" stroke="rgba(255,255,255,0.08)" stroke-width="1"/>

                        <g filter="url(#logoGlow)">
                            <path d="M42 104 C58 68, 82 55, 134 38" fill="none" stroke="url(#bandGrad)" stroke-width="10" stroke-linecap="round"/>
                            <path d="M45 123 C68 96, 92 92, 137 78" fill="none" stroke="rgba(255,255,255,0.58)" stroke-width="5" stroke-linecap="round"/>
                            <path d="M58 47 C78 38, 102 42, 116 60 C95 67, 72 62, 58 47Z" fill="url(#orbGrad)" opacity="0.95"/>
                            <circle cx="42" cy="104" r="5.5" fill="#eaf2ff"/>
                            <circle cx="134" cy="38" r="5.5" fill="#22c55e"/>
                        </g>

                        <g opacity="0.38">
                            <line x1="64" y1="130" x2="118" y2="130" stroke="white" stroke-width="2" stroke-linecap="round"/>
                            <line x1="72" y1="140" x2="108" y2="140" stroke="white" stroke-width="2" stroke-linecap="round"/>
                        </g>
                    </svg>
                </div>

                <div class="tagline">
                    <span class="tagline-gradient">Reflectance to Results</span>
                </div>

                <div class="quiet-line"></div>

                <div class="subtitle">
                    A focused workspace for agricultural hyperspectral phenotyping —
                    built to move cleanly from image cubes to spectra, models, and decisions.
                </div>

                <div class="bottom-note">
                    Research workflow · Visual analytics · Machine learning
                </div>
            </div>
        </div>
    </div>
</body>
</html>
"""


components.html(
    landing_html,
    height=860,
    scrolling=False,
)


_, center_col, _ = st.columns([2, 1.2, 2])

with center_col:
    st.page_link(
        "pages/01_Dataset_Loader.py",
        label="Start workflow",
    )