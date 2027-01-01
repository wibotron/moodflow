"""Guided, minimalist sidebar control flow for MoodFlow.

Organized as a calm step-by-step doorway so the user always knows where they are:
  1. Listening Mode   (Static Mood vs. Mood Transition)
  2. Starting Scenario (optional mode-filtered dropdown, never cluttered buttons)
  3. Mood Profile      (Current Mood, plus Target Mood in Transition mode)
  4. Sound Texture     (optional Organic to Synthetic conditioning)
  5. Playlist Length & Advanced Settings (collapsed by default)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import streamlit as st

from app.core.config import (
    CUSTOM_SCENARIO,
    DEFAULT_ETA,
    DEFAULT_GAMMA,
    DEFAULT_TOP_K,
    MODE_DESCRIPTIONS,
    MODE_STATIC,
    MODE_TRANSITION,
    MOOD_DESCRIPTIONS,
    MOOD_DISPLAY_NAMES,
    MOOD_ORDER,
    SCENARIOS_BY_MODE,
)
from app.core.formatters import describe_texture
from app.ui.compat import render_button, segmented_selector
from app.ui.styles import render_helper_note, render_step_label


@dataclass(frozen=True)
class SidebarState:
    """Validated user configuration captured from the sidebar controls."""

    mode: str                    # MODE_STATIC or MODE_TRANSITION
    m_start: np.ndarray          # shape (4,) in [0, 1]
    m_target: np.ndarray         # shape (4,) in [0, 1]
    use_texture: bool
    texture_mode: str            # "Constant" or "Transition"
    t_start: float | None
    t_target: float | None
    gamma: float
    pacing: str                  # "linear" or "cosine"
    eta: float
    n_tracks: int
    diversity_mode: bool
    diversity_seed: int
    show_spotify_players: bool
    active_scenario: str


def _apply_scenario_values(mode: str, scenario_name: str) -> None:
    """Load a mode-scoped scenario into session state slider keys."""
    mode_scenarios = SCENARIOS_BY_MODE.get(mode, {})
    if scenario_name not in mode_scenarios:
        return
    cfg = mode_scenarios[scenario_name]
    for m in MOOD_ORDER:
        st.session_state[f"ctrl_start_{m}"] = float(cfg["start_mood"][m])
        st.session_state[f"ctrl_target_{m}"] = float(cfg["target_mood"][m])
    st.session_state["ctrl_use_texture"] = bool(cfg["use_texture"])
    st.session_state["ctrl_texture_mode"] = cfg["texture_mode"]
    st.session_state["ctrl_t_start"] = float(cfg["t_start"])
    st.session_state["ctrl_t_target"] = float(cfg["t_target"])
    st.session_state["ctrl_gamma"] = float(cfg["gamma"])
    st.session_state["ctrl_pacing"] = cfg["pacing"]
    st.session_state["ctrl_eta"] = float(cfg["eta"])
    st.session_state["ctrl_n_tracks"] = int(cfg["n_tracks"])


def _init_session_defaults() -> None:
    """Populate clean initial defaults on first app load."""
    if "ctrl_initialized" in st.session_state:
        return

    default_mode = MODE_STATIC
    default_scenario = next(iter(SCENARIOS_BY_MODE[default_mode].keys()))

    st.session_state["ctrl_mode"] = default_mode
    st.session_state["ctrl_prev_mode"] = default_mode
    st.session_state["ctrl_scenario"] = default_scenario
    st.session_state["ctrl_gamma"] = DEFAULT_GAMMA
    st.session_state["ctrl_pacing"] = "Linear"
    st.session_state["ctrl_eta"] = DEFAULT_ETA
    st.session_state["ctrl_n_tracks"] = DEFAULT_TOP_K
    st.session_state["ctrl_diversity_mode"] = False
    st.session_state["ctrl_diversity_seed"] = 42
    st.session_state["ctrl_show_players"] = True

    _apply_scenario_values(default_mode, default_scenario)
    st.session_state["ctrl_initialized"] = True


def _on_scenario_change() -> None:
    """Apply newly chosen scenario cleanly when the user selects from the dropdown."""
    mode = str(st.session_state.get("ctrl_mode", MODE_STATIC))
    scenario = str(st.session_state.get("ctrl_scenario", CUSTOM_SCENARIO))
    if scenario != CUSTOM_SCENARIO:
        _apply_scenario_values(mode, scenario)


def _mark_custom_scenario() -> None:
    """Switch scenario indicator to Custom whenever the user manually adjusts a slider."""
    st.session_state["ctrl_scenario"] = CUSTOM_SCENARIO


def _bump_shuffle_seed() -> None:
    """Increment the diversity sampling seed so the user gets fresh tracks."""
    st.session_state["ctrl_diversity_seed"] = int(st.session_state.get("ctrl_diversity_seed", 42)) + 1


def _render_mood_sliders(prefix: str, step_title: str) -> np.ndarray:
    """Render 4 clean [0, 1] sliders for a 4D mood vector."""
    render_step_label(step_title)
    values: list[float] = []
    for mood_key in MOOD_ORDER:
        val = st.slider(
            label=MOOD_DISPLAY_NAMES[mood_key],
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key=f"ctrl_{prefix}_{mood_key}",
            on_change=_mark_custom_scenario,
            help=MOOD_DESCRIPTIONS[mood_key],
        )
        values.append(float(val))
    return np.asarray(values, dtype=np.float64)


def render_sidebar() -> SidebarState:
    """Render the calm, step-by-step MoodFlow sidebar and return SidebarState."""
    _init_session_defaults()

    with st.sidebar:
        # 1. Doorway: Choose Listening Mode
        render_step_label("1. Listening Mode")
        mode = segmented_selector(
            label="Listening Mode",
            options=[MODE_STATIC, MODE_TRANSITION],
            default=MODE_STATIC,
            key="ctrl_mode",
            label_visibility="collapsed",
        )
        render_helper_note(MODE_DESCRIPTIONS[mode])

        # Sync starting scenario smoothly whenever the user enters a different mode
        prev_mode = st.session_state.get("ctrl_prev_mode", MODE_STATIC)
        mode_scenarios = SCENARIOS_BY_MODE[mode]
        scenario_options = [CUSTOM_SCENARIO, *mode_scenarios.keys()]

        if mode != prev_mode:
            first_scenario = next(iter(mode_scenarios.keys()))
            st.session_state["ctrl_prev_mode"] = mode
            st.session_state["ctrl_scenario"] = first_scenario
            _apply_scenario_values(mode, first_scenario)
        elif st.session_state.get("ctrl_scenario") not in scenario_options:
            st.session_state["ctrl_scenario"] = CUSTOM_SCENARIO

        # 2. Optional Starting Scenario (Clean Dropdown, mode-filtered)
        render_step_label("2. Starting Scenario")
        active_scenario = st.selectbox(
            label="Starting Scenario",
            options=scenario_options,
            key="ctrl_scenario",
            on_change=_on_scenario_change,
            label_visibility="collapsed",
            help="Pick a curated example for this mode, or choose Custom to shape sliders freely.",
        )
        if active_scenario in mode_scenarios:
            render_helper_note(mode_scenarios[active_scenario]["description"])

        st.divider()

        # 3. Mood Profile Sliders
        start_step_title = "3. Current Mood (Start)" if mode == MODE_TRANSITION else "3. Mood Blend"
        m_start = _render_mood_sliders("start", start_step_title)

        if mode == MODE_TRANSITION:
            st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
            m_target = _render_mood_sliders("target", "Target Mood (Destination)")
        else:
            m_target = np.asarray(
                [float(st.session_state[f"ctrl_target_{m}"]) for m in MOOD_ORDER],
                dtype=np.float64,
            )

        st.divider()

        # 4. Optional Sound Texture Preference
        render_step_label("4. Sound Texture")
        use_texture = st.toggle(
            "Filter by Acoustic Texture",
            key="ctrl_use_texture",
            on_change=_mark_custom_scenario,
            help=(
                "Guide production timbre from Organic (acoustic and live, 0.0) "
                "to Synthetic (electronic studio synthesis, 1.0)."
            ),
        )

        t_start: float | None = None
        t_target: float | None = None
        texture_mode = "Constant"

        if use_texture:
            if mode == MODE_TRANSITION:
                texture_mode = segmented_selector(
                    label="Texture Progression",
                    options=["Constant", "Transition"],
                    default="Constant",
                    key="ctrl_texture_mode",
                )

            t_start = float(
                st.slider(
                    r"Start Texture ($T_{\text{start}}$)"
                    if (mode == MODE_TRANSITION and texture_mode == "Transition")
                    else r"Texture Preference ($T_{\text{pref}}$)",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    key="ctrl_t_start",
                    on_change=_mark_custom_scenario,
                    help=r"Texture Music Index $T \in [0, 1]$: $0.00$ = Very Organic, $0.50$ = Hybrid, $1.00$ = Very Synthetic.",
                )
            )
            lbl_s, _ = describe_texture(t_start)
            st.caption(rf"Selected timbre: **{lbl_s}** ($T = {t_start:.2f}$)")

            if mode == MODE_TRANSITION and texture_mode == "Transition":
                t_target = float(
                    st.slider(
                        r"Destination Texture ($T_{\text{target}}$)",
                        min_value=0.0,
                        max_value=1.0,
                        step=0.05,
                        key="ctrl_t_target",
                        on_change=_mark_custom_scenario,
                    )
                )
                lbl_t, _ = describe_texture(t_target)
                st.caption(rf"Destination timbre: **{lbl_t}** ($T = {t_target:.2f}$)")

        # 5. Playlist Length & Collapsed Advanced Controls
        st.divider()
        render_step_label("5. Playlist Size")
        n_tracks = int(
            st.slider(
                r"Playlist Length ($N$)",
                min_value=5,
                max_value=20,
                step=1,
                key="ctrl_n_tracks",
            )
        )

        with st.expander("Advanced Settings", expanded=False):
            gamma = float(
                st.slider(
                    r"Mood Weight ($\gamma$)",
                    min_value=0.50,
                    max_value=1.00,
                    step=0.05,
                    key="ctrl_gamma",
                    disabled=not use_texture,
                    help=r"Balances mood alignment ($\gamma$) against texture proximity ($1 - \gamma$). Default: $\gamma = 0.75$.",
                )
            )

            pacing_label = segmented_selector(
                label="Transition Pacing",
                options=["Linear", "Cosine Easing"],
                default="Linear",
                key="ctrl_pacing",
                disabled=(mode != MODE_TRANSITION),
                help=r"Controls waypoint schedule $\lambda_t \in [0, 1]$: Linear moves evenly; Cosine Easing softens onset and arrival.",
            )
            pacing = "cosine" if pacing_label == "Cosine Easing" else "linear"

            eta = float(
                st.slider(
                    r"Continuity Penalty ($\eta$)",
                    min_value=0.00,
                    max_value=0.40,
                    step=0.05,
                    key="ctrl_eta",
                    disabled=(mode != MODE_TRANSITION),
                    help=r"Penalizes large $L_2$ mood jumps between consecutive tracks. Default: $\eta = 0.15$.",
                )
            )

            diversity_mode = st.toggle(
                "Soft Exploration (Shuffle)",
                key="ctrl_diversity_mode",
                help="Sample from the tightest top-scoring pool instead of fixed deterministic top-1.",
            )
            if diversity_mode:
                render_button(
                    "Shuffle Variation",
                    on_click=_bump_shuffle_seed,
                )

            show_players = st.toggle(
                "Spotify Audio Players",
                key="ctrl_show_players",
                help="Embed official Spotify preview players inside track cards (requires internet).",
            )

    return SidebarState(
        mode=mode,
        m_start=m_start,
        m_target=m_target,
        use_texture=use_texture,
        texture_mode=texture_mode,
        t_start=t_start,
        t_target=t_target,
        gamma=gamma if use_texture else 1.0,
        pacing=pacing,
        eta=eta,
        n_tracks=n_tracks,
        diversity_mode=bool(diversity_mode),
        diversity_seed=int(st.session_state["ctrl_diversity_seed"]),
        show_spotify_players=bool(show_players),
        active_scenario=str(active_scenario),
    )
