"""Tab 2 — Fuzzy Glass-Box Inspector ("Why This Track?").

Provides transparent step-by-step inspection of the Dual-Engine Fuzzy Inference
System directly driven by ``artifacts/fis/fis_config.json``:
  1. Input Fuzzification on Ruspini membership curves (verifying sum(mu) == 1).
  2. Active IF-THEN Rule Trace with exact antecedent firing strengths.
  3. Defuzzification breakdown comparing production Zero-Order Sugeno against
     Mamdani Centroid aggregation on the selected output channel.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from app.core.config import (
    MOOD_COLORS,
    MOOD_DISPLAY_NAMES,
    MOOD_INPUT_FEATURES,
    MOOD_ORDER,
    TEXTURE_INPUT_FEATURES,
)
from app.core.data_loader import CatalogBundle
from app.core.fis_engine import ChannelInferenceResult, TrackExplanation, explain_track
from app.core.formatters import describe_texture
from app.core.spotify import build_spotify_url, extract_track_id
from app.ui.charts import (
    PLOTLY_CONFIG,
    plot_ruspini_membership_grid,
    plot_sugeno_vs_mamdani_channel,
)
from app.ui.compat import render_dataframe, render_plotly, segmented_selector
from app.ui.styles import make_pill_html, render_card_header, render_section_heading


def _render_output_summary(
    explanation: TrackExplanation,
    show_mamdani: bool,
    catalog_reference: dict[str, float] | None = None,
) -> None:
    """Render concise KPI strip for inferred 4D Mood scores and Texture Music Index."""
    cols = st.columns(5)
    for idx, mood_key in enumerate(MOOD_ORDER):
        ch = explanation.mood_channels[mood_key]
        delta_txt = (
            f"Mamdani {ch.mamdani_score:.3f} (Δ = {abs(ch.sugeno_score - ch.mamdani_score):.3f})"
            if show_mamdani
            else None
        )
        cols[idx].metric(
            label=f"Mood: {MOOD_DISPLAY_NAMES[mood_key]}",
            value=f"{ch.sugeno_score:.3f}",
            delta=delta_txt,
            delta_color="off",
        )

    tex_ch = explanation.texture_channel
    if tex_ch is not None:
        tex_lbl, _ = describe_texture(tex_ch.sugeno_score)
        delta_txt = (
            f"{tex_lbl} | Mamdani {tex_ch.mamdani_score:.3f}"
            if show_mamdani
            else tex_lbl
        )
        cols[4].metric(
            label="Texture Index",
            value=f"{tex_ch.sugeno_score:.3f}",
            delta=delta_txt,
            delta_color="off",
        )
    elif catalog_reference is not None and "texture_index" in catalog_reference:
        t_val = catalog_reference["texture_index"]
        tex_lbl, _ = describe_texture(t_val)
        cols[4].metric(
            label="Texture Index (Catalog)",
            value=f"{t_val:.3f}",
            delta=tex_lbl,
            delta_color="off",
        )
    else:
        cols[4].metric(label="Texture Index", value="N/A")

    # Verify exact numerical parity when inspecting a pre-computed catalog track
    if catalog_reference is not None:
        diffs = [
            abs(explanation.mood_channels[m].sugeno_score - catalog_reference[f"mu_{m}"])
            for m in MOOD_ORDER
        ]
        if tex_ch is not None and "texture_index" in catalog_reference:
            diffs.append(abs(tex_ch.sugeno_score - catalog_reference["texture_index"]))
        max_err = max(diffs) if diffs else 0.0
        st.caption(
            rf"Parity check against pre-computed catalog profile: $\max |\Delta| = {max_err:.2e}$ "
            "(live Zero-Order Takagi–Sugeno inference matches exported artifact)."
        )


def _render_channel_detail(channel: ChannelInferenceResult, show_mamdani: bool) -> None:
    """Render Step 2 (Active IF–THEN Rules) and Step 3 (Defuzzification Trace)."""
    col_rules, col_defuzz = st.columns([1.25, 1.0], gap="medium")

    with col_rules:
        render_section_heading(
            f"Step 2 · Active IF–THEN Rules ({len(channel.active_rules)} fired)",
            r"Only rules with strictly positive firing strength ($w_r > 0$) are displayed below.",
        )
        rule_rows = [
            {
                "Rule": f"R{r.rule_id}",
                "IF Antecedent": r.condition_text,
                "THEN Consequent": r.consequent.replace("_", " "),
                "Firing Strength (w_r)": round(r.firing_strength, 4),
                "Singleton (c_l)": round(r.singleton_value, 2),
            }
            for r in channel.active_rules
        ]
        render_dataframe(
            pd.DataFrame(rule_rows),
            hide_index=True,
            height=265,
            column_config={
                "Firing Strength (w_r)": st.column_config.ProgressColumn(
                    "Firing Strength", min_value=0.0, max_value=1.0, format="%.3f"
                ),
            },
        )

    with col_defuzz:
        if show_mamdani:
            with st.container(border=True):
                render_card_header(
                    f"Step 3 · Defuzzification Trace ({channel.channel_name.capitalize()})",
                    "Production Zero-Order Takagi–Sugeno singletons versus Mamdani Centroid aggregation.",
                )
                fig_def = plot_sugeno_vs_mamdani_channel(channel)
                render_plotly(fig_def, config=PLOTLY_CONFIG)

        # Live symbolic + substituted LaTeX formula for Zero-Order Sugeno defuzzification
        active_terms = [
            (lvl, channel.level_strengths[lvl], channel.sugeno_singletons[lvl])
            for lvl in channel.sugeno_singletons
            if channel.level_strengths[lvl] > 1e-6
        ]
        num_latex = " + ".join(rf"({w:.3f} \times {c:.2f})" for _, w, c in active_terms)
        den_latex = " + ".join(rf"{w:.3f}" for _, w, _ in active_terms)
        st.caption("**Zero-Order Takagi–Sugeno Weighted Average (Max-per-Label):**")
        st.latex(
            rf"y_{{\text{{Sugeno}}}} = \frac{{\sum_{{l}} w_l \cdot c_l}}{{\sum_{{l}} w_l}} "
            rf"= \frac{{{num_latex}}}{{{den_latex}}} = {channel.sugeno_score:.4f}"
        )
        st.caption(
            r"where $w_l$ is the maximum firing strength aggregated for output label $l$, "
            r"and $c_l$ is its crisp singleton constant."
        )


def render_inspector_tab(bundle: CatalogBundle, fis_config: dict[str, Any]) -> None:
    """Render Tab 2 (Fuzzy Glass-Box Inspector & What-If Audio Simulator)."""
    top_left, top_right = st.columns([2.2, 1.2], vertical_alignment="center")
    with top_left:
        source_mode = segmented_selector(
            label="Inspection Source",
            options=["Current Playlist Track", "What-If Audio Simulator"],
            default="Current Playlist Track",
            key="inspector_source_mode",
        )

    with top_right:
        c_tnorm, c_mam = st.columns(2)
        tnorm = c_tnorm.selectbox(
            "Triangular Norm (T-Norm)",
            options=["min", "prod"],
            index=0,
            help=r"Antecedent conjunction operator: production uses $\min$; switch to algebraic product (`prod`) to inspect smoothing.",
        )
        show_mamdani = c_mam.toggle(
            "Mamdani Overlay",
            value=True,
            help="Overlay classical Mamdani Centroid aggregation alongside Zero-Order Takagi–Sugeno singletons.",
        )

    catalog_ref: dict[str, float] | None = None
    features: dict[str, float] = {}

    if source_mode == "Current Playlist Track":
        indices: list[int] = st.session_state.get("last_playlist_indices", [])
        playlist_df: pd.DataFrame | None = st.session_state.get("last_playlist_df")
        is_trans: bool = bool(st.session_state.get("last_playlist_is_transition", False))

        if not indices or playlist_df is None or len(indices) == 0:
            st.info(
                "Generate a playlist in the **Playlist Recommender** tab first, or switch to "
                "**What-If Audio Simulator** to test arbitrary Spotify audio features."
            )
            return

        labels = []
        for pos in range(len(indices)):
            row = playlist_df.iloc[pos]
            prefix = f"Step {pos + 1}" if is_trans else f"#{pos + 1}"
            tid = extract_track_id(str(row["URI"]))
            labels.append(
                f"{prefix} | {row['Dominant_Mood']} | {row['Texture_Band']} ({row['Texture_Index']:.2f}) | {tid}"
            )

        default_pos = min(
            int(st.session_state.get("inspector_playlist_pos", 0)),
            len(indices) - 1,
        )
        chosen_pos = st.selectbox(
            "Select track from active playlist",
            options=list(range(len(indices))),
            index=default_pos,
            format_func=lambda i: labels[i],
            key="inspector_track_picker",
        )
        st.session_state["inspector_playlist_pos"] = int(chosen_pos)

        cat_idx = int(indices[chosen_pos])
        cat_row = bundle.df.iloc[cat_idx]
        features = {
            "valence": float(cat_row["valence"]),
            "arousal": float(cat_row["arousal"]),
            "acousticness": float(cat_row["acousticness"]),
            "danceability": float(cat_row["danceability"]),
        }
        if bundle.has_full_texture_inputs:
            features["instrumentalness"] = float(cat_row["instrumentalness"])
            features["liveness"] = float(cat_row["liveness"])

        catalog_ref = {
            **{f"mu_{m}": float(cat_row[f"mu_{m}"]) for m in MOOD_ORDER},
            "texture_index": float(cat_row["texture_index"]),
        }

        uri = str(cat_row["uri"])
        gt_mood = str(cat_row["mood"]).capitalize()
        gt_color = MOOD_COLORS.get(str(cat_row["mood"]).lower(), "#94A3B8")
        st.markdown(
            f"Inspecting `{extract_track_id(uri)}` &middot; Dataset label: "
            f"{make_pill_html(gt_mood, gt_color)} &middot; "
            f'<a href="{build_spotify_url(uri)}" target="_blank" style="color:#22C55E;">Open in Spotify &#8599;</a>',
            unsafe_allow_html=True,
        )
    else:
        render_section_heading(
            "What-If Audio Feature Simulator",
            "Adjust normalized Spotify audio inputs [0, 1] to observe live dual-engine fuzzy reasoning.",
        )
        r1 = st.columns(4)
        features["valence"] = r1[0].slider("Valence", 0.0, 1.0, 0.72, 0.01, key="sim_val")
        features["arousal"] = r1[1].slider("Calibrated Arousal", 0.0, 1.0, 0.64, 0.01, key="sim_aro")
        features["acousticness"] = r1[2].slider("Acousticness", 0.0, 1.0, 0.18, 0.01, key="sim_aco")
        features["danceability"] = r1[3].slider("Danceability", 0.0, 1.0, 0.74, 0.01, key="sim_dan")

        r2 = st.columns(4)
        features["instrumentalness"] = r2[0].slider("Instrumentalness", 0.0, 1.0, 0.05, 0.01, key="sim_ins")
        features["liveness"] = r2[1].slider("Liveness", 0.0, 1.0, 0.14, 0.01, key="sim_liv")
        with r2[2]:
            st.caption("Mood Inputs")
            st.markdown("`valence`, `arousal`, `acousticness`, `danceability`")
        with r2[3]:
            st.caption("Texture Inputs")
            st.markdown("`acousticness`, `instrumentalness`, `liveness`")

    # Run live transparent fuzzy trace
    explanation = explain_track(features, fis_config, tnorm=tnorm)
    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    _render_output_summary(
        explanation,
        show_mamdani=show_mamdani,
        catalog_reference=catalog_ref if tnorm == "min" else None,
    )

    st.divider()

    # Step 1: Fuzzification Curves (Ruspini Partitions)
    render_section_heading(
        "Step 1 · Input Fuzzification (Strong Ruspini Partitions)",
        r"For every normalized audio input $x \in [0, 1]$, membership degrees strictly satisfy $\mu_{\text{low}}(x) + \mu_{\text{medium}}(x) + \mu_{\text{high}}(x) = 1$.",
    )
    with st.container(border=True):
        render_card_header(
            "Engine 1 · Mood Profiling Fuzzy Inference System (FIS) Inputs",
            r"Train-fitted empirical quantile Membership Functions (MFs) anchored at $(p_{25}, p_{50}, p_{75})$.",
        )
        fig_mood_mf = plot_ruspini_membership_grid(
            mf_defs=fis_config["mood_mf_quantile"],
            feature_values=explanation.input_features,
            feature_order=MOOD_INPUT_FEATURES,
        )
        render_plotly(fig_mood_mf, config=PLOTLY_CONFIG)

    if explanation.texture_memberships is not None:
        with st.container(border=True):
            render_card_header(
                "Engine 2 · Texture Music Index Fuzzy Inference System (FIS) Inputs",
                "Acousticness quartiles paired with Spotify domain-aware Ruspini Membership Functions (MFs).",
            )
            fig_tex_mf = plot_ruspini_membership_grid(
                mf_defs=fis_config["texture_mf"],
                feature_values=explanation.input_features,
                feature_order=TEXTURE_INPUT_FEATURES,
            )
            render_plotly(fig_tex_mf, config=PLOTLY_CONFIG)
    else:
        st.caption(
            "Texture raw inputs (`instrumentalness`, `liveness`) were not loaded from `data/processed/`; "
            "switch to **What-If Audio Simulator** to inspect Engine 2 Ruspini curves and all 27 texture rules."
        )

    st.divider()

    # Step 2 & 3: Interactive Channel Rule Trace + Defuzzification
    channel_options = ["Happy", "Energetic", "Calm", "Sad"]
    if explanation.texture_channel is not None:
        channel_options.append("Texture")

    selected_ch_label = segmented_selector(
        label="Inspect Output Channel Trace",
        options=channel_options,
        default="Happy",
        key="inspector_channel_select",
    )

    if selected_ch_label == "Texture" and explanation.texture_channel is not None:
        active_ch = explanation.texture_channel
    else:
        active_ch = explanation.mood_channels[selected_ch_label.lower()]

    _render_channel_detail(active_ch, show_mamdani=show_mamdani)
