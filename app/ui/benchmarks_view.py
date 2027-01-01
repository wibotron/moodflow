"""Tab 3 — Research & Evaluation Benchmarks Dashboard for MoodFlow.

Reads pre-computed Ablation 1–4 summaries and tables directly from
``artifacts/evaluation/`` with zero heavy recomputation so reviewers,
lecturers, or portfolio visitors can audit every empirical claim interactively.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.ui.charts import (
    PLOTLY_CONFIG,
    plot_ablation1_top_candidates,
    plot_ablation2_mean_profile_heatmap,
    plot_ablation2_mood_configs,
    plot_ablation3_gamma_pareto,
    plot_ablation4_runtime,
)
from app.ui.compat import render_dataframe, render_plotly, segmented_selector
from app.ui.styles import render_card_header, render_section_heading


def _render_ablation1_view(eval_data: dict[str, Any]) -> None:
    """Render Ablation 1 — Arousal Proxy Engineering & 2-Stage Composite Robustness."""
    s1 = eval_data.get("summary_ablation1")
    tables: dict[str, pd.DataFrame] = eval_data.get("tables", {})

    if s1 is None:
        st.info("Ablation 1 summary not found. Run `notebooks/01_eda.ipynb` to generate it.")
        return

    cal = s1["stage2_calibrated"]
    top_dir = s1["dirichlet_top_candidate"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        r"Stage 1 Signal Score ($S_1$)",
        f"{cal['S1']:.4f}",
        help=r"Threshold-free 3-pillar geometric mean ($M_{\text{pol}}, M_{\text{sep}}, M_{\text{geom,data}}$) before scale calibration.",
    )
    c2.metric(
        r"Stage 2 Composite Score ($S_2$)",
        f"{cal['S2']:.4f}",
        help=r"Final non-compensatory 4-pillar geometric mean adding theoretical circumplex geometry and calibration readiness.",
    )
    c3.metric(
        r"Scale Calibration Readiness ($M_{\text{cal}}$)",
        f"{cal['M_cal']:.4f}",
        delta=f"κ = {s1['kappa']:.3f}",
        delta_color="off",
        help=r"Measures alignment of the optimal high-versus-low arousal threshold $\tau_{\text{train}}$ with $0.50$.",
    )
    c4.metric(
        "Dirichlet Win Rate",
        f"{top_dir['Dirichlet_WinRate (%)']:.1f}%",
        delta=f"Mean Rank {top_dir['Dirichlet_MeanRank']:.2f}",
        delta_color="off",
        help="Win frequency across 10,000 random simplex weight vectors verifying robustness against weight choices.",
    )

    st.caption(
        rf"Selected arousal proxy: **{cal['candidate']}** "
        rf"(fitted on {s1['train_filtered_tracks']:,} tracks; loudness lower-tail cap $P_1 = {s1['loudness_p1_db']:.2f}$ dB)."
    )

    if "ablation1_master_candidates" in tables:
        with st.container(border=True):
            render_card_header(
                "Ablation 1 · Top Arousal Proxy Candidates",
                r"Comparing Stage 1 Signal Score ($S_1$) against calibrated Stage 2 Composite Score ($S_2$).",
            )
            fig = plot_ablation1_top_candidates(tables["ablation1_master_candidates"], top_n=8)
            render_plotly(fig, config=PLOTLY_CONFIG)

    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        if "ablation1_stage2_calibration" in tables:
            render_section_heading(
                "Stage 2 Power Calibration Impact",
                r"Comparison before and after monotonic exponent alignment ($A_{\text{final}} = A_{\text{raw}}^{\kappa}$).",
            )
            render_dataframe(tables["ablation1_stage2_calibration"].round(4), hide_index=True)
    with col_b:
        if "ablation1_dirichlet_lomo" in tables:
            render_section_heading(
                "Weight Sensitivity · Dirichlet & Leave-One-Metric-Out (LOMO)",
                "Rank stability across 10,000 random weight draws and single-pillar ablations.",
            )
            render_dataframe(tables["ablation1_dirichlet_lomo"].round(3), hide_index=True)

    if "ablation1_master_candidates" in tables:
        with st.expander("Full Ablation 1 Candidate Table", expanded=False):
            cols = ["candidate", "M_pol", "M_sep", "M_geom_data", "M_geom_theo", "M_cal", "S1", "S2"]
            avail = [c for c in cols if c in tables["ablation1_master_candidates"].columns]
            render_dataframe(
                tables["ablation1_master_candidates"][avail].sort_values("S2", ascending=False).round(4),
                hide_index=True,
            )


def _render_ablation2_view(eval_data: dict[str, Any]) -> None:
    """Render Ablation 2 — Dual-Engine FIS Architecture, Rule Audit & Mamdani Fidelity."""
    bb = eval_data.get("summary_backbone")
    tables: dict[str, pd.DataFrame] = eval_data.get("tables", {})

    if bb is None:
        st.info("Backbone evaluation summary not found. Run `notebooks/03_backbone_development.ipynb` first.")
        return

    mood_rows = bb["ablation2_mood_fis"]
    prod_row = next(r for r in mood_rows if "4-input Quantile Sugeno (min)" in r["FIS_Configuration"])
    base_row = next(r for r in mood_rows if "2-input Baseline" in r["FIS_Configuration"])
    tex_info = bb["ablation2_texture"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "4-Input Balanced Accuracy",
        f"{prod_row['Top1_Bal_Acc']:.4f}",
        delta=f"+{(prod_row['Top1_Bal_Acc'] - base_row['Top1_Bal_Acc']):.4f} vs 2-Input",
    )
    c2.metric(
        "Calm Class Recall",
        f"{prod_row['Calm_Recall (%)']:.1f}%",
        delta=f"+{(prod_row['Calm_Recall (%)'] - base_row['Calm_Recall (%)']):.1f} pp vs 2-Input",
    )
    c3.metric(
        "Rule Base Coverage Audit",
        "81 / 81",
        delta="0 conflicts | 0 fallback",
        delta_color="off",
        help=r"Exhaustive check across all $3^4 = 81$ discrete input cells of the 4-input Mood Fuzzy Inference System (FIS).",
    )
    c4.metric(
        r"Texture Fidelity ($\rho$)",
        f"{tex_info['mamdani_vs_sugeno_rho']:.4f}",
        delta=f"Entropy {tex_info['normalized_shannon_entropy']:.3f}",
        delta_color="off",
        help=r"Spearman rank correlation $\rho$ between Mamdani Centroid and production Zero-Order Takagi–Sugeno Texture outputs.",
    )

    col_left, col_right = st.columns([1.35, 1.0], gap="medium")
    with col_left:
        if "ablation2_mood_fis" in tables:
            with st.container(border=True):
                render_card_header(
                    "Ablation 2 · Mood Fuzzy Inference System (FIS) Architectures",
                    r"Held-out test comparison across One-vs-Rest ROC-AUC, Balanced Accuracy, and Kruskal-Wallis $\eta^2_H$.",
                )
                fig = plot_ablation2_mood_configs(tables["ablation2_mood_fis"])
                render_plotly(fig, config=PLOTLY_CONFIG)
    with col_right:
        if "ablation2_mean_4d_mood_profile" in tables:
            with st.container(border=True):
                render_card_header(
                    "Mean 4D Fuzzy Mood Profile Matrix",
                    "Average output membership per ground-truth mood class on the held-out test split.",
                )
                fig_hm = plot_ablation2_mean_profile_heatmap(tables["ablation2_mean_4d_mood_profile"])
                render_plotly(fig_hm, config=PLOTLY_CONFIG)

    col_f1, col_f2 = st.columns(2, gap="medium")
    with col_f1:
        if "ablation2_mamdani_vs_sugeno_fidelity" in tables:
            render_section_heading(
                "Mamdani vs. Sugeno Channel Fidelity",
                r"Held-out test Spearman rank correlation ($\rho$) and Mean Absolute Difference (MAD).",
            )
            render_dataframe(tables["ablation2_mamdani_vs_sugeno_fidelity"].round(4), hide_index=True)
    with col_f2:
        if "ablation2_texture_by_mood" in tables:
            render_section_heading(
                "Texture Music Index Spread per Mood",
                "Verifies mood-versus-texture orthogonality across all four emotional categories.",
            )
            render_dataframe(tables["ablation2_texture_by_mood"].round(4), hide_index=True)

    if "ablation2_mood_fis" in tables:
        with st.expander("Full Ablation 2 Mood Fuzzy Inference System (FIS) Table", expanded=False):
            render_dataframe(tables["ablation2_mood_fis"].round(4), hide_index=True)


def _render_ablation34_view(eval_data: dict[str, Any]) -> None:
    """Render Ablation 3 & 4 — Recommender Pareto Trade-Off, Iso-Principle & Scalability."""
    bb = eval_data.get("summary_backbone")
    tables: dict[str, pd.DataFrame] = eval_data.get("tables", {})

    if bb is None:
        st.info("Backbone evaluation summary not found. Run `notebooks/03_backbone_development.ipynb` first.")
        return

    rt = bb["ablation4_runtime"]
    iso_rows = bb["ablation3_iso_transitions"]
    abrupt = next(r for r in iso_rows if "Abrupt" in r["Transition_Strategy"])
    iso_cos = next(r for r in iso_rows if "Iso-Cosine" in r["Transition_Strategy"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Static Mean Query Latency",
        f"{bb['ablation3_static_mean_latency_ms']:.2f} ms",
        help="Mean vectorized top-10 retrieval latency on the held-out catalog.",
    )
    c2.metric(
        "Iso-Cosine Trajectory Error (TAE)",
        f"{iso_cos['TAE']:.4f}",
        delta=f"-{(abrupt['TAE'] - iso_cos['TAE']):.4f} vs Abrupt",
        delta_color="inverse",
        help="Trajectory Adherence Error (TAE): lower values indicate closer adherence to stepwise Iso-Principle waypoints.",
    )
    c3.metric(
        "Mood Engine Speedup",
        f"{rt['mood_speedup_x']:.1f}x",
        delta=f"{rt['full_catalog_mood_sugeno_s']:.2f}s vs {rt['full_catalog_mood_mamdani_s']:.2f}s",
        delta_color="off",
        help="Full-catalog speedup of Zero-Order Takagi–Sugeno over Mamdani Centroid on the Mood Fuzzy Inference System (FIS).",
    )
    c4.metric(
        "Texture Engine Speedup",
        f"{rt['texture_speedup_x']:.1f}x",
        delta=f"{rt['full_catalog_tex_sugeno_s']:.2f}s vs {rt['full_catalog_tex_mamdani_s']:.2f}s",
        delta_color="off",
        help="Full-catalog speedup of Zero-Order Takagi–Sugeno over Mamdani Centroid on the Texture Fuzzy Inference System (FIS).",
    )

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        if "ablation3_static_gamma_sweep" in tables:
            with st.container(border=True):
                render_card_header(
                    "Ablation 3 · Static Mode Mood vs. Texture Pareto Sweep",
                    r"Cosine alignment and Texture Mean Absolute Error ($\text{MAE}_T$) trade-off across mood weight $\gamma$.",
                )
                fig_g = plot_ablation3_gamma_pareto(tables["ablation3_static_gamma_sweep"])
                render_plotly(fig_g, config=PLOTLY_CONFIG)
    with col_right:
        with st.container(border=True):
            render_card_header(
                "Ablation 4 · Full-Catalog Batch Inference Speed",
                "Wall-clock runtime across all 277,848 tracks (Zero-Order Takagi–Sugeno versus Mamdani Centroid).",
            )
            fig_rt = plot_ablation4_runtime(rt)
            render_plotly(fig_rt, config=PLOTLY_CONFIG)

    if "ablation3_iso_transitions" in tables:
        render_section_heading(
            "Iso-Principle Transition Strategies (6 Canonical Emotional Journeys)",
            "Comparison against Abrupt Non-Iso retrieval on Trajectory Adherence Error (TAE), Transition Smoothness (TS), Initial Gap, and Monotonicity.",
        )
        render_dataframe(tables["ablation3_iso_transitions"].round(4), hide_index=True)

    if "ablation3_static_gamma_sweep" in tables:
        with st.expander(r"Static Mode Mood Weight ($\gamma$) Sweep Table", expanded=False):
            render_dataframe(tables["ablation3_static_gamma_sweep"].round(4), hide_index=True)


def render_benchmarks_tab(eval_data: dict[str, Any]) -> None:
    """Render Tab 3 (Research & Evaluation Benchmarks)."""
    section = segmented_selector(
        label="Benchmark Suite",
        options=[
            "Ablation 1: Arousal Proxy",
            "Ablation 2: Dual-Engine Fuzzy System",
            "Ablation 3 & 4: Recommender & Cost",
        ],
        default="Ablation 2: Dual-Engine Fuzzy System",
        key="benchmarks_section_picker",
    )
    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    if section == "Ablation 1: Arousal Proxy":
        _render_ablation1_view(eval_data)
    elif section == "Ablation 2: Dual-Engine Fuzzy System":
        _render_ablation2_view(eval_data)
    else:
        _render_ablation34_view(eval_data)
