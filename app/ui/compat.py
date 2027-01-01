"""Cross-version Streamlit UI helpers (compatible with Streamlit 1.37 through 1.54+).

Allows MoodFlow to use modern Streamlit APIs (``st.segmented_control``,
``width="stretch"``, ``type="tertiary"``) when running in newer environments
like ``ai_work`` (Streamlit 1.54), while falling back cleanly in older
environments such as base Anaconda (Streamlit 1.37) with zero warnings.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_HAS_SEGMENTED_CONTROL: bool = hasattr(st, "segmented_control")
_PLOTLY_USES_WIDTH: bool = "width" in inspect.signature(st.plotly_chart).parameters
_BUTTON_USES_WIDTH: bool = "width" in inspect.signature(st.button).parameters
_DOWNLOAD_USES_WIDTH: bool = "width" in inspect.signature(st.download_button).parameters
_POPOVER_USES_WIDTH: bool = "width" in inspect.signature(st.popover).parameters
_DF_WIDTH_IS_STR: bool = "Literal" in str(inspect.signature(st.dataframe).parameters["width"].annotation) or (
    "Width" in str(inspect.signature(st.dataframe).parameters["width"].annotation)
)
_BUTTON_HAS_TERTIARY: bool = "tertiary" in str(inspect.signature(st.button).parameters["type"].annotation)


def segmented_selector(
    label: str,
    options: Sequence[str],
    key: str,
    default: str | None = None,
    disabled: bool = False,
    help: str | None = None,
    label_visibility: str = "visible",
) -> str:
    """Render a single-choice segmented control (or horizontal radio on Streamlit < 1.40)."""
    fallback = default if default is not None else options[0]
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = fallback

    if _HAS_SEGMENTED_CONTROL:
        selected = st.segmented_control(
            label=label,
            options=list(options),
            selection_mode="single",
            key=key,
            disabled=disabled,
            help=help,
            label_visibility=label_visibility,
        )
        return str(selected) if selected in options else str(fallback)

    selected = st.radio(
        label=label,
        options=list(options),
        horizontal=True,
        key=key,
        disabled=disabled,
        help=help,
        label_visibility=label_visibility,
    )
    return str(selected) if selected in options else str(fallback)


def render_plotly(fig: go.Figure, config: dict[str, Any] | None = None) -> None:
    """Render a full-width Plotly figure without deprecation warnings across versions."""
    if _PLOTLY_USES_WIDTH:
        st.plotly_chart(fig, width="stretch", config=config)
    else:
        st.plotly_chart(fig, use_container_width=True, config=config)


def render_dataframe(
    df: pd.DataFrame,
    hide_index: bool = True,
    height: int | None = None,
    column_config: dict[str, Any] | None = None,
) -> None:
    """Render a full-width Streamlit dataframe across Streamlit 1.37–1.54+."""
    kwargs: dict[str, Any] = {"hide_index": hide_index}
    if height is not None:
        kwargs["height"] = height
    if column_config is not None:
        kwargs["column_config"] = column_config

    if _DF_WIDTH_IS_STR:
        st.dataframe(df, width="stretch", **kwargs)
    else:
        st.dataframe(df, use_container_width=True, **kwargs)


def render_button(
    label: str,
    *,
    container: Any = None,
    key: str | None = None,
    on_click: Callable[..., Any] | None = None,
    args: tuple[Any, ...] | None = None,
    type: str = "secondary",
    help: str | None = None,
    stretch: bool = True,
) -> bool:
    """Render a button with automatic width and ``tertiary`` fallback compatibility."""
    target = container if container is not None else st
    safe_type = type if (type != "tertiary" or _BUTTON_HAS_TERTIARY) else "secondary"

    kwargs: dict[str, Any] = {
        "key": key,
        "on_click": on_click,
        "args": args,
        "type": safe_type,
        "help": help,
    }
    if stretch:
        if _BUTTON_USES_WIDTH:
            kwargs["width"] = "stretch"
        else:
            kwargs["use_container_width"] = True
    return bool(target.button(label, **kwargs))


def render_download_button(
    label: str,
    data: bytes | str,
    file_name: str,
    mime: str = "text/csv",
    stretch: bool = True,
) -> bool:
    """Render a download button cleanly across Streamlit 1.37–1.54+."""
    kwargs: dict[str, Any] = {"file_name": file_name, "mime": mime}
    if stretch:
        if _DOWNLOAD_USES_WIDTH:
            kwargs["width"] = "stretch"
        else:
            kwargs["use_container_width"] = True
    return bool(st.download_button(label, data=data, **kwargs))


def render_popover(
    label: str,
    *,
    help: str | None = None,
    stretch: bool = True,
) -> Any:
    """Render a compact popover container cleanly across Streamlit 1.37–1.54+."""
    kwargs: dict[str, Any] = {"help": help}
    if stretch:
        if _POPOVER_USES_WIDTH:
            kwargs["width"] = "stretch"
        else:
            kwargs["use_container_width"] = True
    return st.popover(label, **kwargs)
