"""Minimalist, overlap-free Plotly figure builders for MoodFlow.

Design guarantees:
  - Titles are rendered cleanly by the enclosing card header (``render_card_header``),
    NOT inside Plotly SVG headers, so legends can never collide with titles.
  - Legends sit calmly below the x-axis with generous bottom padding.
  - Clustered markers on the Russell Circumplex use collision-aware radial label
    placement so step numbers remain readable even on dense landing clusters.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.core.config import (
    MF_TERM_COLORS,
    MOOD_COLORS,
    MOOD_DISPLAY_NAMES,
    MOOD_ORDER,
)
from app.core.fis_engine import ChannelInferenceResult, eval_mf
from app.core.formatters import describe_texture, dominant_mood_of
from app.core.recommender import IsoTransitionResult
from app.ui.styles import UI_FONT_STACK

PLOTLY_CONFIG: dict[str, Any] = {"displayModeBar": False, "responsive": True}


def _apply_minimal_layout(
    fig: go.Figure,
    height: int = 320,
    show_legend: bool = True,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Apply cohesive dark-studio typography, transparent canvas, and bottom legend."""
    default_margin = dict(l=46, r=18, t=14, b=76 if show_legend else 44)
    fig.update_layout(
        height=height,
        showlegend=show_legend,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=UI_FONT_STACK, size=12, color="#9CA3AF"),
        margin=margin or default_margin,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#C9D1D9"),
            itemsizing="constant",
            tracegroupgap=10,
        ),
        hoverlabel=dict(
            bgcolor="#161B22",
            bordercolor="rgba(255,255,255,0.14)",
            font=dict(family=UI_FONT_STACK, size=12, color="#F0F6FC"),
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.12)",
        title_font=dict(size=12, color="#9CA3AF"),
        tickfont=dict(size=11, color="#8B949E"),
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.12)",
        title_font=dict(size=12, color="#9CA3AF"),
        tickfont=dict(size=11, color="#8B949E"),
    )
    return fig


def _compute_non_overlapping_positions(xs: np.ndarray, ys: np.ndarray) -> list[str]:
    """Choose a clean Plotly ``textposition`` per point minimizing neighbor overlap."""
    candidates: tuple[tuple[str, float, float], ...] = (
        ("top center", 0.0, 0.065),
        ("bottom center", 0.0, -0.065),
        ("middle right", 0.065, 0.0),
        ("middle left", -0.065, 0.0),
        ("top right", 0.055, 0.055),
        ("top left", -0.055, 0.055),
        ("bottom right", 0.055, -0.055),
        ("bottom left", -0.055, -0.055),
    )

    placed_labels: list[tuple[float, float]] = []
    positions: list[str] = []

    for i in range(len(xs)):
        px, py = float(xs[i]), float(ys[i])
        best_pos = "top center"
        best_score = -1e9

        for pos_name, dx, dy in candidates:
            lx, ly = px + dx, py + dy
            # Penalize leaving the [0.02, 0.98] visible quadrant box
            edge_clearance = min(lx - 0.02, 0.98 - lx, ly - 0.02, 0.98 - ly)
            edge_penalty = 0.0 if edge_clearance >= 0.0 else edge_clearance * 4.0

            # Distance to all other markers
            other_dists = [
                np.hypot(lx - float(xs[j]), ly - float(ys[j]))
                for j in range(len(xs))
                if j != i
            ]
            min_pt_dist = min(other_dists) if other_dists else 1.0

            # Distance to already-placed label anchors
            lbl_dists = [np.hypot(lx - ax, ly - ay) for ax, ay in placed_labels]
            min_lbl_dist = min(lbl_dists) if lbl_dists else 1.0

            score = min(min_pt_dist, min_lbl_dist) + edge_penalty
            if score > best_score:
                best_score = score
                best_pos = pos_name
                best_anchor = (lx, ly)

        positions.append(best_pos)
        placed_labels.append(best_anchor)

    return positions


# ==============================================================================
#  TAB 1 CHARTS — PLAYLIST & ISO-PRINCIPLE VISUALS
# ==============================================================================


def plot_static_mood_alignment(
    user_vec: Sequence[float],
    playlist_mean_vec: Sequence[float],
) -> go.Figure:
    """Compare L2-normalized target mood blend vs mean playlist 4D mood profile."""
    u_arr = np.asarray(user_vec, dtype=float)
    p_arr = np.asarray(playlist_mean_vec, dtype=float)
    u_norm = u_arr / max(float(np.linalg.norm(u_arr)), 1e-9)
    p_norm = p_arr / max(float(np.linalg.norm(p_arr)), 1e-9)

    labels = [MOOD_DISPLAY_NAMES[m] for m in MOOD_ORDER]
    colors = [MOOD_COLORS[m] for m in MOOD_ORDER]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Target Query",
            y=labels,
            x=u_norm,
            orientation="h",
            marker=dict(color="rgba(230, 237, 243, 0.22)", line=dict(color="#CBD5E1", width=1)),
            hovertemplate="%{y}: %{x:.3f}<extra>Target</extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Playlist Mean",
            y=labels,
            x=p_norm,
            orientation="h",
            marker=dict(color=colors, opacity=0.92),
            hovertemplate="%{y}: %{x:.3f}<extra>Playlist Mean</extra>",
        )
    )

    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.10)
    fig.update_xaxes(range=[0, 1.05], title="Normalized Weight")
    fig.update_yaxes(autorange="reversed")
    return _apply_minimal_layout(fig, height=300, show_legend=True)


def plot_russell_circumplex(
    playlist_df: pd.DataFrame,
    is_transition: bool = False,
) -> go.Figure:
    """Plot recommended tracks on Russell's 2D Valence-Arousal circumplex plane."""
    fig = go.Figure()

    # Subtle quadrant dividers at midpoint 0.50
    fig.add_hline(y=0.5, line_dash="dot", line_color="rgba(255,255,255,0.16)", line_width=1)
    fig.add_vline(x=0.5, line_dash="dot", line_color="rgba(255,255,255,0.16)", line_width=1)

    # Discreet corner quadrant labels
    quad_labels = [
        (0.97, 0.97, "Happy · Q1", "right", "top"),
        (0.03, 0.97, "Energetic · Q2", "left", "top"),
        (0.03, 0.03, "Sad · Q3", "left", "bottom"),
        (0.97, 0.03, "Calm · Q4", "right", "bottom"),
    ]
    for qx, qy, qtext, xanchor, yanchor in quad_labels:
        fig.add_annotation(
            x=qx,
            y=qy,
            text=qtext,
            showarrow=False,
            xanchor=xanchor,
            yanchor=yanchor,
            font=dict(size=10, color="rgba(156, 163, 175, 0.55)"),
        )

    vals = playlist_df["valence"].to_numpy(dtype=float)
    aros = playlist_df["arousal"].to_numpy(dtype=float)
    pos_col = "Step" if is_transition else "Rank"
    steps = playlist_df[pos_col].to_numpy()
    text_positions = _compute_non_overlapping_positions(vals, aros)

    point_colors = []
    hover_texts = []
    for i in range(len(playlist_df)):
        row = playlist_df.iloc[i]
        mu_vec = [row["mu_happy"], row["mu_energetic"], row["mu_calm"], row["mu_sad"]]
        _, dom_name, _, dom_col = dominant_mood_of(mu_vec)
        tex_lbl, _ = describe_texture(float(row["Texture_Index"]))
        point_colors.append(dom_col)
        hover_texts.append(
            f"<b>#{int(steps[i])} · {dom_name}</b><br>"
            f"Valence: {vals[i]:.2f} | Arousal: {aros[i]:.2f}<br>"
            f"Texture: {row['Texture_Index']:.2f} ({tex_lbl})<br>"
            f"Match: {row['Match_Score']:.3f}"
        )

    if is_transition:
        fig.add_trace(
            go.Scatter(
                x=vals,
                y=aros,
                mode="lines",
                line=dict(color="rgba(230, 237, 243, 0.36)", width=2),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=vals,
            y=aros,
            mode="markers+text",
            text=[str(int(s)) for s in steps],
            textposition=text_positions,
            textfont=dict(size=10, color="#E6EDF3"),
            marker=dict(
                size=11,
                color=point_colors,
                line=dict(color="#0D1117", width=1.5),
            ),
            hovertext=hover_texts,
            hovertemplate="%{hovertext}<extra></extra>",
            showlegend=False,
        )
    )

    fig.update_xaxes(range=[-0.04, 1.04], title="Valence (Negative to Positive)")
    fig.update_yaxes(range=[-0.04, 1.04], title="Calibrated Arousal (Low to High)")
    return _apply_minimal_layout(
        fig,
        height=300,
        show_legend=False,
        margin=dict(l=48, r=18, t=12, b=46),
    )


def plot_iso_trajectory(
    iso_result: IsoTransitionResult,
    playlist_df: pd.DataFrame,
) -> go.Figure:
    """Plot active 4D mood transition waypoints (dotted) vs selected tracks (solid).

    Filters strictly to channels active in the transition waypoints so the plot
    and legend stay clean and uncluttered (typically 2 moods / 4 legend entries).
    """
    steps = np.arange(1, len(playlist_df) + 1)
    sel_moods = playlist_df[["mu_happy", "mu_energetic", "mu_calm", "mu_sad"]].to_numpy(dtype=float)
    sel_unit = sel_moods / np.maximum(np.linalg.norm(sel_moods, axis=1, keepdims=True), 1e-9)

    fig = go.Figure()

    for idx, mood_key in enumerate(MOOD_ORDER):
        wp_series = iso_result.waypoints_unit[:, idx]
        act_series = sel_unit[:, idx]
        if float(np.max(wp_series)) < 0.05:
            continue

        color = MOOD_COLORS[mood_key]
        label = MOOD_DISPLAY_NAMES[mood_key]

        fig.add_trace(
            go.Scatter(
                x=steps,
                y=wp_series,
                mode="lines",
                name=f"{label} Target",
                line=dict(color=color, width=1.6, dash="dot"),
                opacity=0.68,
                hovertemplate=f"Step %{{x}} · {label} Target: %{{y:.2f}}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=act_series,
                mode="lines+markers",
                name=f"{label} Track",
                line=dict(color=color, width=2.4),
                marker=dict(size=6.5, color=color, line=dict(color="#0D1117", width=1)),
                hovertemplate=f"Step %{{x}} · {label} Track: %{{y:.2f}}<extra></extra>",
            )
        )

    fig.update_xaxes(dtick=1, title="Playlist Step")
    fig.update_yaxes(range=[-0.05, 1.08], title="Unit Mood Weight")
    return _apply_minimal_layout(
        fig,
        height=300,
        show_legend=True,
        margin=dict(l=48, r=18, t=12, b=78),
    )


# ==============================================================================
#  TAB 2 CHARTS — FUZZY GLASS-BOX INSPECTOR
# ==============================================================================


def plot_ruspini_membership_grid(
    mf_defs: Mapping[str, Mapping[str, Sequence[Any]]],
    feature_values: Mapping[str, float],
    feature_order: Sequence[str],
) -> go.Figure:
    """Plot Ruspini input MF curves with vertical markers at the inspected track's values."""
    n_cols = len(feature_order)
    fig = make_subplots(
        rows=1,
        cols=n_cols,
        subplot_titles=[f"{feat.capitalize()} = {feature_values[feat]:.3f}" for feat in feature_order],
        horizontal_spacing=0.06,
    )

    xs = np.linspace(0.0, 1.0, 220)
    for col_idx, feat in enumerate(feature_order, start=1):
        val = float(feature_values[feat])
        for term in ("low", "medium", "high"):
            ys = eval_mf(xs, mf_defs[feat][term])
            mu_val = float(eval_mf(val, mf_defs[feat][term]))
            color = MF_TERM_COLORS[term]

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=term.capitalize(),
                    legendgroup=term,
                    showlegend=(col_idx == 1),
                    line=dict(color=color, width=1.9),
                    hovertemplate=f"{feat.capitalize()} ({term}): x=%{{x:.2f}}, μ=%{{y:.2f}}<extra></extra>",
                ),
                row=1,
                col=col_idx,
            )

            if mu_val > 0.005:
                fig.add_trace(
                    go.Scatter(
                        x=[val],
                        y=[mu_val],
                        mode="markers",
                        showlegend=False,
                        marker=dict(size=8, color=color, line=dict(color="#0D1117", width=1.2)),
                        hovertemplate=f"{term.capitalize()}: μ = {mu_val:.3f}<extra></extra>",
                    ),
                    row=1,
                    col=col_idx,
                )

        fig.add_vline(
            x=val,
            line_dash="dash",
            line_color="rgba(230,237,243,0.65)",
            line_width=1.2,
            row=1,
            col=col_idx,
        )
        fig.update_xaxes(range=[0.0, 1.0], dtick=0.25, row=1, col=col_idx)
        fig.update_yaxes(range=[-0.05, 1.12], dtick=0.5, row=1, col=col_idx)

    fig.update_yaxes(title_text="Membership (μ)", row=1, col=1)
    fig.update_annotations(font=dict(size=12, color="#E6EDF3"))
    return _apply_minimal_layout(
        fig,
        height=245,
        show_legend=True,
        margin=dict(l=48, r=16, t=34, b=66),
    )


def plot_sugeno_vs_mamdani_channel(channel: ChannelInferenceResult) -> go.Figure:
    """Visualize Zero-Order Sugeno singletons vs Mamdani aggregated output curve."""
    fig = go.Figure()

    # Shaded Mamdani aggregated area
    fig.add_trace(
        go.Scatter(
            x=channel.mamdani_x,
            y=channel.mamdani_agg,
            mode="lines",
            name="Mamdani Area",
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.18)",
            line=dict(color="#38BDF8", width=2.0),
            hovertemplate="Output=%{x:.2f}, μ=%{y:.3f}<extra>Mamdani</extra>",
        )
    )

    # Zero-order Sugeno singleton stems (single combined legend entry to keep legend tidy)
    first_stem = True
    for lvl, crisp_val in channel.sugeno_singletons.items():
        w = channel.level_strengths[lvl]
        fig.add_trace(
            go.Scatter(
                x=[crisp_val, crisp_val],
                y=[0.0, w],
                mode="lines+markers",
                name="Sugeno Singletons",
                showlegend=first_stem,
                line=dict(color="#F59E0B", width=2.5),
                marker=dict(size=[0, 9], color="#F59E0B"),
                hovertemplate=f"{lvl.replace('_', ' ')}: c={crisp_val:.2f}, w={w:.3f}<extra>Sugeno</extra>",
            )
        )
        first_stem = False

    # Position Sugeno & Mamdani callouts on opposite sides so they never overlap
    sug_right = channel.sugeno_score < 0.72
    fig.add_vline(
        x=channel.sugeno_score,
        line_color="#22C55E",
        line_width=2.2,
        annotation_text=f"Sugeno {channel.sugeno_score:.3f}",
        annotation_position="top right" if sug_right else "top left",
        annotation_font=dict(color="#22C55E", size=11),
    )
    fig.add_vline(
        x=channel.mamdani_score,
        line_color="#38BDF8",
        line_dash="dot",
        line_width=2.0,
        annotation_text=f"Mamdani {channel.mamdani_score:.3f}",
        annotation_position="bottom left" if sug_right else "bottom right",
        annotation_font=dict(color="#38BDF8", size=11),
    )

    fig.update_xaxes(range=[0.0, 1.0], title="Defuzzified Output [0, 1]")
    fig.update_yaxes(range=[-0.05, 1.14], title="Firing Strength")
    return _apply_minimal_layout(
        fig,
        height=280,
        show_legend=True,
        margin=dict(l=48, r=18, t=20, b=72),
    )


# ==============================================================================
#  TAB 3 CHARTS — RESEARCH & BENCHMARK DASHBOARD
# ==============================================================================


def plot_ablation1_top_candidates(df_master: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Plot Stage 1 (S1) vs Stage 2 (S2) composite scores for top arousal candidates."""
    df_top = df_master.sort_values("S2", ascending=False).head(top_n).copy().iloc[::-1]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Stage 1 (S1)",
            y=df_top["candidate"],
            x=df_top["S1"],
            orientation="h",
            marker=dict(color="rgba(148, 163, 184, 0.42)"),
            hovertemplate="%{y}<br>S1 = %{x:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Stage 2 (S2 Final)",
            y=df_top["candidate"],
            x=df_top["S2"],
            orientation="h",
            marker=dict(color="#22C55E"),
            hovertemplate="%{y}<br>S2 = %{x:.4f}<extra></extra>",
        )
    )

    fig.update_layout(barmode="group", bargap=0.22)
    fig.update_xaxes(range=[0, 0.85], title="Composite Score")
    return _apply_minimal_layout(
        fig,
        height=340,
        show_legend=True,
        margin=dict(l=215, r=18, t=14, b=74),
    )


def plot_ablation2_mood_configs(df_mood_ab: pd.DataFrame) -> go.Figure:
    """Compare the 6 Mood FIS architectures across Balanced Accuracy, OvR AUC, and KW η²."""
    fig = go.Figure()
    metrics = [
        ("Mean_OvR_AUC", "One-vs-Rest ROC-AUC", "#38BDF8"),
        ("Top1_Bal_Acc", "Top-1 Balanced Accuracy", "#22C55E"),
        ("Mean_KW_EtaSq", "Kruskal-Wallis η²", "#F59E0B"),
    ]
    for col, label, color in metrics:
        fig.add_trace(
            go.Bar(
                name=label,
                x=df_mood_ab["FIS_Configuration"],
                y=df_mood_ab[col],
                marker=dict(color=color),
                hovertemplate=f"%{{x}}<br>{label} = %{{y:.4f}}<extra></extra>",
            )
        )

    fig.update_layout(barmode="group", bargap=0.22)
    fig.update_yaxes(range=[0, 1.0], title="Metric Value")
    fig.update_xaxes(tickangle=-18)
    return _apply_minimal_layout(
        fig,
        height=345,
        show_legend=True,
        margin=dict(l=48, r=18, t=14, b=108),
    )


def plot_ablation2_mean_profile_heatmap(df_profile: pd.DataFrame) -> go.Figure:
    """Render interactive heatmap of mean 4D fuzzy mood vectors per ground-truth class."""
    df_clean = (
        df_profile.set_index(df_profile.columns[0])
        if df_profile.columns[0].startswith("Unnamed")
        else df_profile
    )
    z_vals = df_clean.to_numpy(dtype=float)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(df_clean.columns),
            y=list(df_clean.index),
            colorscale=[[0.0, "#161B22"], [0.5, "#0EA5E9"], [1.0, "#22C55E"]],
            zmin=0.10,
            zmax=0.85,
            text=[[f"{v:.2f}" for v in row] for row in z_vals],
            texttemplate="%{text}",
            textfont=dict(size=12, color="#F0F6FC"),
            hovertemplate="Ground Truth: %{y}<br>FIS Channel: %{x}<br>Mean μ: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", title="Ground-Truth Mood")
    fig.update_xaxes(title="FIS Output Channel")
    return _apply_minimal_layout(
        fig,
        height=345,
        show_legend=False,
        margin=dict(l=80, r=18, t=14, b=52),
    )


def plot_ablation3_gamma_pareto(df_gamma: pd.DataFrame) -> go.Figure:
    """Render dual-axis trade-off between Mood Cosine Alignment and Texture MAE across γ."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=df_gamma["gamma"],
            y=df_gamma["Mean_Cos"],
            mode="lines+markers",
            name="Mood Cosine Similarity",
            line=dict(color="#38BDF8", width=2.4),
            marker=dict(size=7),
            hovertemplate="γ=%{x:.2f}<br>Mean Cos=%{y:.4f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df_gamma["gamma"],
            y=df_gamma["MAE_T"],
            mode="lines+markers",
            name="Texture Mean Absolute Error (MAE)",
            line=dict(color="#EF4444", width=2.2, dash="dash"),
            marker=dict(size=7, symbol="square"),
            hovertemplate="γ=%{x:.2f}<br>Texture MAE=%{y:.4f}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_vline(x=0.75, line_dash="dot", line_color="#22C55E", line_width=1.4)

    fig.update_xaxes(title_text="Mood Weight γ (Default = 0.75)")
    fig.update_yaxes(title_text="Mood Cosine Similarity", secondary_y=False)
    fig.update_yaxes(title_text="Texture Mean Absolute Error (MAE)", secondary_y=True)
    return _apply_minimal_layout(
        fig,
        height=310,
        show_legend=True,
        margin=dict(l=52, r=52, t=14, b=76),
    )


def plot_ablation4_runtime(runtime_dict: Mapping[str, float]) -> go.Figure:
    """Compare full-catalog (277,848 tracks) wall-clock inference time: Sugeno vs Mamdani."""
    engines = ["Mood Profiling FIS", "Texture Index FIS"]
    sug_times = [
        float(runtime_dict["full_catalog_mood_sugeno_s"]),
        float(runtime_dict["full_catalog_tex_sugeno_s"]),
    ]
    mam_times = [
        float(runtime_dict["full_catalog_mood_mamdani_s"]),
        float(runtime_dict["full_catalog_tex_mamdani_s"]),
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Zero-Order Sugeno (Production)",
            x=engines,
            y=sug_times,
            marker=dict(color="#22C55E"),
            text=[f"{t:.2f}s" for t in sug_times],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Mamdani Centroid",
            x=engines,
            y=mam_times,
            marker=dict(color="#64748B"),
            text=[f"{t:.2f}s" for t in mam_times],
            textposition="outside",
        )
    )

    fig.update_layout(barmode="group", bargap=0.36)
    fig.update_yaxes(title="Full-Catalog Runtime (s)", range=[0, max(mam_times) * 1.18])
    return _apply_minimal_layout(
        fig,
        height=310,
        show_legend=True,
        margin=dict(l=50, r=18, t=14, b=76),
    )
