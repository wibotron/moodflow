"""Minimalist dark-studio typography, spacing tokens, and micro-components for MoodFlow.

Uses Plus Jakarta Sans (with crisp system sans-serif fallback when offline) for
calm, high-legibility reading across both UI controls and embedded charts.
"""

from __future__ import annotations

import html
from typing import Sequence

import streamlit as st

from app.core.config import APP_NAME, APP_TAGLINE, MOOD_COLORS, MOOD_DISPLAY_NAMES, MOOD_ORDER

UI_FONT_STACK: str = '"Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea {
    font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
    -webkit-font-smoothing: antialiased;
}

/* Clean breathing room around main canvas */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Calm, well-paced sidebar rhythm */
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
    padding-left: 1.15rem;
    padding-right: 1.15rem;
}
.mf-step-label {
    font-size: 0.72rem;
    font-weight: 650;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #7D8590;
    margin: 0.15rem 0 0.45rem 0;
}
.mf-helper-note {
    font-size: 0.80rem;
    line-height: 1.45;
    color: #8B949E;
    margin: 0.25rem 0 0.6rem 0;
}

/* Minimal top header */
.mf-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
    padding-bottom: 0.9rem;
    margin-bottom: 0.85rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.mf-title {
    font-size: 1.60rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #F0F6FC;
    margin: 0;
}
.mf-subtitle {
    font-size: 0.88rem;
    color: #8B949E;
    margin: 0.18rem 0 0 0;
}
.mf-status-chip {
    font-size: 0.75rem;
    font-weight: 500;
    color: #9CA3AF;
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.08);
    padding: 0.26rem 0.7rem;
    border-radius: 999px;
    white-space: nowrap;
}

/* Card & chart headings (rendered outside Plotly so titles never collide with legends) */
.mf-card-title {
    font-size: 0.95rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #F0F6FC;
    margin: 0 0 0.15rem 0;
}
.mf-card-caption {
    font-size: 0.79rem;
    color: #8B949E;
    margin: 0 0 0.4rem 0;
    line-height: 1.4;
}

/* Semantic pills & micro badges */
.mf-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.74rem;
    font-weight: 550;
    padding: 0.16rem 0.56rem;
    border-radius: 999px;
    line-height: 1.4;
    white-space: nowrap;
}
.mf-rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 1.95rem;
    height: 1.65rem;
    padding: 0 0.48rem;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.10);
    color: #E6EDF3;
    font-size: 0.77rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}
.mf-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}
.mf-card-badges {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.mf-card-score {
    font-size: 0.79rem;
    color: #9CA3AF;
    font-variant-numeric: tabular-nums;
}
.mf-card-score strong {
    color: #E6EDF3;
    font-weight: 600;
}

/* Compact 4D mood bar strip inside track cards */
.mf-mood-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.7rem;
    margin-top: 0.5rem;
}
.mf-mood-item-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: #8B949E;
    margin-bottom: 0.22rem;
    font-variant-numeric: tabular-nums;
}
.mf-mood-track {
    width: 100%;
    height: 5px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.07);
    overflow: hidden;
}
.mf-mood-fill {
    height: 100%;
    border-radius: 999px;
}

/* Subtle audio feature footnote inside track cards */
.mf-feature-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem;
    margin-top: 0.5rem;
    font-size: 0.74rem;
    color: #7D8590;
    font-variant-numeric: tabular-nums;
}
.mf-feature-row a {
    color: #22C55E;
    text-decoration: none;
    font-weight: 500;
}
.mf-feature-row a:hover {
    text-decoration: underline;
}

/* Clean KPI metric containers */
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.075);
    border-radius: 11px;
    padding: 0.78rem 0.95rem;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.78rem;
    color: #8B949E;
}
div[data-testid="stMetricValue"] {
    font-size: 1.38rem;
    font-weight: 650;
    letter-spacing: -0.02em;
}

/* Section headings */
.mf-section-title {
    font-size: 1.02rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #F0F6FC;
    margin: 0.25rem 0 0.15rem 0;
}
.mf-section-caption {
    font-size: 0.82rem;
    color: #8B949E;
    margin: 0 0 0.65rem 0;
}

@media (max-width: 640px) {
    .mf-mood-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""


def inject_minimal_styles() -> None:
    """Inject the minimalist dark-studio CSS tokens and font stack once per render."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_app_header(catalog_size: int, load_time_s: float) -> None:
    """Render a calm, compact top header showing MoodFlow branding and catalog status."""
    safe_name = html.escape(APP_NAME)
    safe_tagline = html.escape(APP_TAGLINE)
    header_html = f"""
    <div class="mf-header">
        <div>
            <h1 class="mf-title">{safe_name}</h1>
            <p class="mf-subtitle">{safe_tagline}</p>
        </div>
        <span class="mf-status-chip">
            Zero-Order Sugeno Fuzzy Engine &middot; {catalog_size:,} tracks ready ({load_time_s:.2f}s)
        </span>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)


def render_step_label(text: str) -> None:
    """Render a subtle uppercase step label inside the sidebar for clear doorway flow."""
    st.markdown(f'<div class="mf-step-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_helper_note(text: str) -> None:
    """Render a quiet, readable helper note."""
    st.markdown(f'<div class="mf-helper-note">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_card_header(title: str, caption: str = "") -> None:
    """Render a clean chart or panel title above Plotly figures to guarantee zero overlap.

    When ``caption`` contains inline LaTeX (``$...$``), it is rendered through
    native ``st.caption`` so KaTeX parses all mathematical notation cleanly.
    """
    safe_title = html.escape(title)
    if caption and "$" in caption:
        st.markdown(f'<div class="mf-card-title">{safe_title}</div>', unsafe_allow_html=True)
        st.caption(caption)
    else:
        cap_html = f'<div class="mf-card-caption">{html.escape(caption)}</div>' if caption else ""
        st.markdown(f'<div class="mf-card-title">{safe_title}</div>{cap_html}', unsafe_allow_html=True)


def make_pill_html(text: str, hex_color: str) -> str:
    """Return a soft tinted pill badge matching a semantic hex color."""
    safe_text = html.escape(text)
    return (
        f'<span class="mf-pill" '
        f'style="color:{hex_color}; background:{hex_color}1A; border:1px solid {hex_color}44;">'
        f"{safe_text}</span>"
    )


def make_mood_bars_html(mu_vector: Sequence[float]) -> str:
    """Render a compact 4-column horizontal membership bar strip for [H, E, C, S]."""
    items: list[str] = []
    for mood_key, val in zip(MOOD_ORDER, mu_vector):
        score = max(0.0, min(1.0, float(val)))
        pct = score * 100.0
        color = MOOD_COLORS[mood_key]
        label = MOOD_DISPLAY_NAMES[mood_key]
        items.append(
            f'<div>'
            f'  <div class="mf-mood-item-head">'
            f'    <span>{label}</span><span>{score:.2f}</span>'
            f'  </div>'
            f'  <div class="mf-mood-track">'
            f'    <div class="mf-mood-fill" style="width:{pct:.1f}%; background:{color};"></div>'
            f'  </div>'
            f'</div>'
        )
    return f'<div class="mf-mood-grid">{"".join(items)}</div>'


def render_section_heading(title: str, caption: str = "") -> None:
    """Render a clean, lightweight subsection heading with optional LaTeX caption."""
    safe_title = html.escape(title)
    if caption and "$" in caption:
        st.markdown(f'<div class="mf-section-title">{safe_title}</div>', unsafe_allow_html=True)
        st.caption(caption)
    else:
        cap_html = f'<p class="mf-section-caption">{html.escape(caption)}</p>' if caption else ""
        st.markdown(
            f'<div class="mf-section-title">{safe_title}</div>{cap_html}',
            unsafe_allow_html=True,
        )
