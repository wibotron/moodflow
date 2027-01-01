"""Streamlit caching boundary wrapping the pure ``app.core.data_loader`` functions.

Keeping ``@st.cache_resource`` and ``@st.cache_data`` isolated in this thin
adapter ensures ``app.core`` remains 100% framework-independent and reusable
across notebooks, CLI scripts, and unit tests without Streamlit runtime warnings.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.core.data_loader import (
    CatalogBundle,
    load_catalog_bundle as _load_catalog_bundle,
    load_evaluation_artifacts as _load_evaluation_artifacts,
    load_fis_config as _load_fis_config,
    load_preprocessing_metadata as _load_preprocessing_metadata,
)


@st.cache_resource(show_spinner=False)
def get_catalog_bundle() -> CatalogBundle:
    """Return the cached full-catalog fuzzy retrieval bundle."""
    return _load_catalog_bundle()


@st.cache_data(show_spinner=False)
def get_fis_config() -> dict[str, Any]:
    """Return the cached Dual-Engine FIS configuration dictionary."""
    return _load_fis_config()


@st.cache_data(show_spinner=False)
def get_preprocessing_metadata() -> dict[str, Any] | None:
    """Return cached preprocessing & arousal calibration metadata if available."""
    return _load_preprocessing_metadata()


@st.cache_data(show_spinner=False)
def get_evaluation_artifacts() -> dict[str, Any]:
    """Return cached Ablation 1–4 summaries, tables, and figure paths."""
    return _load_evaluation_artifacts()
