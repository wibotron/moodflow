"""Tab 1 — Playlist Recommender View (Static Mode & Iso-Principle Transition).

Handles zero-vector validation, real-time retrieval against the pre-computed
277,848-track Sugeno catalog, interactive Plotly summaries, Spotify Embed track
cards, compact table toggle, and CSV playlist export.
"""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app.core.config import EXPORT_PLAYLIST_FILENAME, MODE_TRANSITION, MOOD_ORDER
from app.core.data_loader import CatalogBundle
from app.core.formatters import describe_texture, dominant_mood_of, format_mood_summary
from app.core.recommender import (
    IsoTransitionResult,
    StaticRecommendationResult,
    build_playlist_dataframe,
    recommend_iso_transition,
    recommend_static,
)
from app.core.spotify import (
    build_spotify_embed_url,
    build_spotify_url,
    extract_track_id,
)
from app.ui.charts import (
    PLOTLY_CONFIG,
    plot_iso_trajectory,
    plot_russell_circumplex,
    plot_static_mood_alignment,
)
from app.ui.compat import (
    render_button,
    render_dataframe,
    render_download_button,
    render_plotly,
    render_popover,
    segmented_selector,
)
from app.ui.sidebar import SidebarState
from app.ui.styles import (
    make_mood_bars_html,
    make_pill_html,
    render_card_header,
    render_section_heading,
)


def _select_track_for_inspector(position_idx: int) -> None:
    """Store chosen playlist position so Tab 2 opens directly on this track."""
    st.session_state["inspector_source_mode"] = "Current Playlist Track"
    st.session_state["inspector_playlist_pos"] = int(position_idx)
    st.toast(f"Track #{position_idx + 1} loaded in the Fuzzy Glass-Box Inspector tab.")


def _render_static_kpis(
    res: StaticRecommendationResult,
    state: SidebarState,
) -> None:
    """Render 4 compact KPI metrics for Static Mood mode."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Mood Alignment (Cosine)",
        f"{res.mean_cos:.3f}",
        help=r"Mean cosine similarity $\cos(\mathbf{m}_{\text{user}}, \mathbf{v}_{\text{mood}, i})$ across top-$N$ tracks.",
    )
    if res.mae_texture is not None:
        c2.metric(
            r"Texture Mean Absolute Error ($\text{MAE}_T$)",
            f"{res.mae_texture:.3f}",
            help=r"Mean absolute deviation $|T_{\text{pref}} - T_{\text{track}, i}|$ from requested Texture Music Index.",
        )
    else:
        c2.metric(
            "Intra-List Diversity (ILD)",
            f"{res.ild:.3f}",
            help="Mean pairwise Euclidean distance across 4D audio features within the playlist.",
        )
    c3.metric(
        "Query Focus",
        format_mood_summary(state.m_start),
        help="Dominant normalized mood direction requested by the listener.",
    )
    c4.metric(
        "Query Latency",
        f"{res.latency_ms:.1f} ms",
        help="Live vectorized search time across all 277,848 pre-computed fuzzy profiles.",
    )


def _render_iso_kpis(res: IsoTransitionResult) -> None:
    """Render 4 compact KPI metrics for Iso-Principle Mood Transition mode."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Trajectory Adherence Error (TAE)",
        f"{res.tae:.3f}",
        help=r"Mean $1 - \cos(\mathbf{m}^{(t)}, \mathbf{v}_{\text{mood}, i_t})$ across all $N$ steps (lower is tighter).",
    )
    c2.metric(
        "Transition Smoothness (TS)",
        f"{res.ts:.3f}",
        help=r"Mean consecutive $L_2$ step size $\|\mathbf{v}_t - \mathbf{v}_{t-1}\|_2$ between adjacent songs (lower is smoother).",
    )
    c3.metric(
        r"Directional Monotonicity ($\rho$)",
        f"{res.monotonicity:.3f}",
        help=(
            rf"Spearman rank progression $\rho$ toward destination mood. "
            rf"Initial empathy gap $= {res.init_gap:.3f}$."
        ),
    )
    c4.metric(
        "Query Latency",
        f"{res.latency_ms:.1f} ms",
        help=r"Live $N$-step greedy no-duplicate synthesis across 277,848 tracks.",
    )


def _render_track_card(
    pos: int,
    row: pd.Series,
    is_transition: bool,
    show_player: bool,
    sim_to_target: float | None = None,
) -> None:
    """Render a minimalist bordered card for one recommended song."""
    mu_vec = [float(row[f"mu_{m}"]) for m in MOOD_ORDER]
    _, dom_name, _, dom_color = dominant_mood_of(mu_vec)
    tex_val = float(row["Texture_Index"])
    tex_label, tex_color = describe_texture(tex_val)

    uri = str(row["URI"])
    spotify_url = build_spotify_url(uri)
    track_id = extract_track_id(uri)

    prefix = f"Step {pos + 1}" if is_transition else f"#{pos + 1}"
    score_bits = f"Match Score <strong>{float(row['Match_Score']):.3f}</strong>"
    if is_transition and sim_to_target is not None:
        score_bits += f" &middot; Target Similarity <strong>{sim_to_target:.2f}</strong>"

    with st.container(border=True):
        top_html = (
            f'<div class="mf-card-top">'
            f'  <div class="mf-card-badges">'
            f'    <span class="mf-rank-badge">{html.escape(prefix)}</span>'
            f'    {make_pill_html(dom_name, dom_color)}'
            f'    {make_pill_html(f"{tex_label} ({tex_val:.2f})", tex_color)}'
            f'  </div>'
            f'  <div class="mf-card-score">{score_bits}</div>'
            f'</div>'
        )
        st.markdown(top_html, unsafe_allow_html=True)

        if show_player:
            embed_url = build_spotify_embed_url(uri, dark_theme=True)
            components.iframe(embed_url, height=80, scrolling=False)

        st.markdown(make_mood_bars_html(mu_vec), unsafe_allow_html=True)

        col_meta, col_btn = st.columns([4, 1], vertical_alignment="center")
        with col_meta:
            feat_html = (
                f'<div class="mf-feature-row">'
                f'  <span>Valence {float(row["valence"]):.2f}</span>'
                f'  <span>Arousal {float(row["arousal"]):.2f}</span>'
                f'  <span>Acousticness {float(row["acousticness"]):.2f}</span>'
                f'  <span>Danceability {float(row["danceability"]):.2f}</span>'
                f'  <span>Track ID: <code>{html.escape(track_id)}</code></span>'
                f'  <a href="{html.escape(spotify_url)}" target="_blank">Open in Spotify &#8599;</a>'
                f'</div>'
            )
            st.markdown(feat_html, unsafe_allow_html=True)
        with col_btn:
            render_button(
                "Inspect Trace",
                key=f"btn_trace_{pos}_{track_id}",
                on_click=_select_track_for_inspector,
                args=(pos,),
                type="tertiary",
                help="Load this track into the Fuzzy Glass-Box Inspector tab.",
            )


def render_playlist_tab(bundle: CatalogBundle, state: SidebarState) -> None:
    """Render Tab 1 (Static Mood or Iso-Principle Mood Transition)."""
    is_transition = state.mode == MODE_TRANSITION

    # Zero-vector mathematical guard (prevents undefined cosine direction)
    if float(np.linalg.norm(state.m_start)) <= 0.0:
        st.info(
            r"**Zero-vector guard active** ($\|\mathbf{m}_{\text{start}}\|_2 > 0$ required): "
            "raise at least one **Current Mood** slider above `0.00` (or pick a Starting Scenario "
            "in the sidebar) to generate recommendations."
        )
        return

    if is_transition and float(np.linalg.norm(state.m_target)) <= 0.0:
        st.info(
            r"**Zero-vector guard active** ($\|\mathbf{m}_{\text{target}}\|_2 > 0$ required): "
            r"Mood Transition requires at least one **Target Mood** slider above `0.00` so every "
            r"interpolated waypoint $\mathbf{m}^{(t)}$ has strictly positive norm."
        )
        return

    # Gentle guidance if start and target mood directions are virtually identical
    if is_transition:
        u_s = state.m_start / np.linalg.norm(state.m_start)
        u_t = state.m_target / np.linalg.norm(state.m_target)
        if float(np.dot(u_s, u_t)) > 0.995:
            st.caption(
                "Note: Current Mood and Target Mood have nearly identical directions. "
                "Pick a contrasting Target Mood (for example, Sad to Happy) to experience a full emotional shift."
            )

    # Execute vectorized recommendation engine
    if is_transition:
        t_target = state.t_target if (state.use_texture and state.texture_mode == "Transition") else None
        iso_res = recommend_iso_transition(
            bundle=bundle,
            m_start=state.m_start,
            m_target=state.m_target,
            n_tracks=state.n_tracks,
            pacing=state.pacing,
            eta=state.eta,
            gamma=state.gamma,
            t_start=state.t_start if state.use_texture else None,
            t_target=t_target,
            diversity_mode=state.diversity_mode,
            seed=state.diversity_seed,
        )
        playlist_df = build_playlist_dataframe(
            bundle=bundle,
            indices=iso_res.indices,
            scores=iso_res.scores,
            is_transition=True,
            sim_to_target=iso_res.sim_to_target,
        )
        active_indices = iso_res.indices
        _render_iso_kpis(iso_res)
    else:
        static_res = recommend_static(
            bundle=bundle,
            m_user=state.m_start,
            top_k=state.n_tracks,
            gamma=state.gamma,
            t_pref=state.t_start if state.use_texture else None,
            diversity_mode=state.diversity_mode,
            seed=state.diversity_seed,
        )
        playlist_df = build_playlist_dataframe(
            bundle=bundle,
            indices=static_res.indices,
            scores=static_res.scores,
            is_transition=False,
        )
        active_indices = static_res.indices
        _render_static_kpis(static_res, state)

    # Share active playlist with Tab 2 (Fuzzy Glass-Box Inspector)
    st.session_state["last_playlist_indices"] = active_indices.tolist()
    st.session_state["last_playlist_df"] = playlist_df
    st.session_state["last_playlist_is_transition"] = is_transition

    # Visual Overview (2 balanced columns with clean external card titles)
    st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            if is_transition:
                render_card_header(
                    "Iso-Principle Trajectory",
                    "Dotted lines trace target waypoints; solid lines track selected songs.",
                )
                fig_left = plot_iso_trajectory(iso_res, playlist_df)
            else:
                render_card_header(
                    "4D Mood Alignment",
                    "Normalized directional weight: requested blend versus playlist mean.",
                )
                mean_vec = bundle.v_mood[active_indices].mean(axis=0)
                fig_left = plot_static_mood_alignment(state.m_start, mean_vec)
            render_plotly(fig_left, config=PLOTLY_CONFIG)

    with col_right:
        with st.container(border=True):
            if is_transition:
                render_card_header(
                    "Circumplex Path",
                    "Step-by-step track movement across Russell's Valence and Arousal space.",
                )
            else:
                render_card_header(
                    "Russell Circumplex Footprint",
                    "Selected track positions across Valence and Calibrated Arousal.",
                )
            fig_right = plot_russell_circumplex(playlist_df, is_transition=is_transition)
            render_plotly(fig_right, config=PLOTLY_CONFIG)

    # Playlist Section Toolbar (View Switcher + Copy to Spotify Popover + CSV Download)
    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    hdr_col, view_col, spotify_col, dl_col = st.columns(
        [2.5, 1.55, 1.15, 0.95], vertical_alignment="center"
    )
    with hdr_col:
        subtitle = (
            f"Gradual {state.pacing} transition from {format_mood_summary(state.m_start)} to "
            f"{format_mood_summary(state.m_target)}"
            if is_transition
            else f"Top {state.n_tracks} catalog matches for {format_mood_summary(state.m_start)}"
        )
        if state.use_texture and state.t_start is not None:
            tex_lbl, _ = describe_texture(state.t_start)
            if is_transition and state.texture_mode == "Transition" and state.t_target is not None:
                tex_lbl_t, _ = describe_texture(state.t_target)
                subtitle += f" · Texture: {tex_lbl} to {tex_lbl_t}"
            else:
                subtitle += f" · Texture: {tex_lbl}"
        render_section_heading("Recommended Playlist", subtitle)

    with view_col:
        layout_mode = segmented_selector(
            label="View",
            options=["Track Cards", "Compact Table"],
            default="Track Cards",
            label_visibility="collapsed",
            key="playlist_view_mode",
        )

    with spotify_col:
        ordered_urls = "\n".join(playlist_df["Spotify_URL"].astype(str).tolist())
        with render_popover(
            "Play in Spotify",
            help="Copy all track links in sequence for continuous auto-play in Spotify Desktop.",
        ):
            render_card_header(
                "Continuous Playback in Spotify",
                f"Copy all {len(playlist_df)} ordered links at once and paste into any Spotify Desktop playlist.",
            )
            st.markdown(
                "1. Click the **Copy** icon in the top-right corner of the link box below.\n"
                "2. Open the **Spotify Desktop** app and select or create a playlist.\n"
                "3. Click inside the playlist track area and press **`Ctrl + V`** "
                "(*`Cmd + V`* on macOS) to add every song in exact sequential order."
            )
            st.code(ordered_urls, language="text")
            st.caption(
                "Embedded preview players inside the browser play one track at a time due to "
                "cross-origin iframe isolation; pasting into Spotify Desktop enables seamless auto-advance."
            )

    with dl_col:
        csv_bytes = playlist_df.to_csv(index=False).encode("utf-8")
        render_download_button(
            label="Export CSV",
            data=csv_bytes,
            file_name=EXPORT_PLAYLIST_FILENAME,
            mime="text/csv",
        )

    # Playlist Content
    if layout_mode == "Compact Table":
        display_cols = [
            "Step" if is_transition else "Rank",
            "Dominant_Mood",
            "Texture_Band",
            "Texture_Index",
            "Match_Score",
            "mu_happy",
            "mu_energetic",
            "mu_calm",
            "mu_sad",
            "valence",
            "arousal",
            "Spotify_URL",
        ]
        if is_transition and "Sim_to_Target" in playlist_df.columns:
            display_cols.insert(5, "Sim_to_Target")

        render_dataframe(
            playlist_df[display_cols],
            hide_index=True,
            column_config={
                "Spotify_URL": st.column_config.LinkColumn("Spotify", display_text="Open"),
                "Match_Score": st.column_config.ProgressColumn("Match", min_value=0.0, max_value=1.0, format="%.3f"),
                "Texture_Index": st.column_config.NumberColumn("Texture", format="%.2f"),
            },
        )
    else:
        for pos in range(len(playlist_df)):
            row = playlist_df.iloc[pos]
            sim_t = float(iso_res.sim_to_target[pos]) if is_transition else None
            _render_track_card(
                pos=pos,
                row=row,
                is_transition=is_transition,
                show_player=state.show_spotify_players,
                sim_to_target=sim_t,
            )
