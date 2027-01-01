"""MoodFlow — Streamlit Application Entry Point.

Launch from repository root:
    streamlit run app/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is on sys.path whether invoked from repo root or app/
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from app.cache import get_catalog_bundle, get_evaluation_artifacts, get_fis_config
from app.core.config import APP_NAME
from app.ui.benchmarks_view import render_benchmarks_tab
from app.ui.glossary_view import render_glossary_tab
from app.ui.inspector_view import render_inspector_tab
from app.ui.playlist_view import render_playlist_tab
from app.ui.sidebar import render_sidebar
from app.ui.styles import inject_minimal_styles, render_app_header


def main() -> None:
    """Configure MoodFlow page layout, load cached artifacts, and render the 4-tab UI."""
    st.set_page_config(
        page_title=f"{APP_NAME} — Fuzzy Music Recommender",
        page_icon=":material/graphic_eq:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_minimal_styles()

    # Load pre-computed Sugeno catalog & FIS configuration with graceful error message
    try:
        bundle = get_catalog_bundle()
        fis_config = get_fis_config()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    render_app_header(catalog_size=len(bundle.df), load_time_s=bundle.load_time_s)

    # Sidebar drives Tab 1 recommendations (and feeds Tab 2 track picker)
    sidebar_state = render_sidebar()

    # Minimalist 4-tab workspace
    tab_rec, tab_inspect, tab_bench, tab_glossary = st.tabs(
        [
            "Playlist Recommender",
            "Fuzzy Glass-Box Inspector",
            "Research & Benchmarks",
            "Glossary & Formulas",
        ]
    )

    with tab_rec:
        render_playlist_tab(bundle=bundle, state=sidebar_state)

    with tab_inspect:
        render_inspector_tab(bundle=bundle, fis_config=fis_config)

    with tab_bench:
        eval_data = get_evaluation_artifacts()
        render_benchmarks_tab(eval_data=eval_data)

    with tab_glossary:
        render_glossary_tab()


if __name__ == "__main__":
    main()
