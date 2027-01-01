"""Tab 4 — Glossary, Mathematical Formulas, and Variable Reference for MoodFlow.

Provides an uncluttered, searchable reference so both domain specialists and
first-time listeners can understand every abbreviation, audio input feature,
evaluation metric, and LaTeX equation used across the application.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.ui.compat import render_dataframe, segmented_selector
from app.ui.styles import render_card_header, render_section_heading

# ==============================================================================
#  STRUCTURED GLOSSARY DATA
# ==============================================================================

CORE_CONCEPTS: tuple[dict[str, str], ...] = (
    {
        "term": "Fuzzy Inference System (FIS)",
        "category": "Architecture",
        "meaning": (
            "A rule-based reasoning framework that maps continuous numerical inputs to soft, "
            "graded degrees of membership rather than rigid binary thresholds."
        ),
    },
    {
        "term": "Zero-Order Takagi–Sugeno Fuzzy Inference System (Sugeno FIS)",
        "category": "Architecture",
        "meaning": (
            "Production engine used in MoodFlow. Each rule consequent is a crisp constant singleton, "
            "and defuzzification is a fast weighted average—6x to 10x faster than Mamdani while "
            "preserving near-identical rankings."
        ),
    },
    {
        "term": "Mamdani Centroid Inference",
        "category": "Architecture",
        "meaning": (
            "Classical fuzzy engine whose consequents are fuzzy sets aggregated into an area and "
            "defuzzified via Center of Gravity (centroid). Shown as a visual benchmark in the Inspector."
        ),
    },
    {
        "term": "Membership Function (MF) & Strong Ruspini Partition",
        "category": "Fuzzification",
        "meaning": (
            "Curves defining how strongly a feature value belongs to linguistic sets (low, medium, high). "
            "Under a strong Ruspini partition, memberships always sum strictly to 1 at every point, "
            "preventing dead zones and zero-firing tracks."
        ),
    },
    {
        "term": "Russell's Circumplex Model of Affect",
        "category": "Psychology",
        "meaning": (
            "A 2D psychological space mapping emotions along Valence (negative to positive pleasure) "
            "and Arousal (low to high activation), organizing Happy, Energetic, Sad, and Calm."
        ),
    },
    {
        "term": "Texture Music Index (T_track)",
        "category": "Representation",
        "meaning": (
            "An orthogonal scalar in [0, 1] produced by Engine 2 measuring production timbre: "
            "values near 0 represent organic/acoustic/live tracks, 0.5 hybrid electro-acoustic, "
            "and values near 1 synthetic/studio-electronic soundscapes."
        ),
    },
    {
        "term": "Iso-Principle (Clinical Mood Regulation)",
        "category": "Music Therapy",
        "meaning": (
            "A clinical music-therapy principle that first matches a listener's current emotional "
            "state before gradually guiding them through intermediate steps toward a target mood, "
            "avoiding abrupt emotional whiplash."
        ),
    },
    {
        "term": "Glass-Box Explainability",
        "category": "Explainability",
        "meaning": (
            "Intrinsic model transparency where every recommendation score can be traced directly "
            "from raw audio features through membership degrees, fired IF–THEN rules, and exact "
            "defuzzification arithmetic without black-box approximations."
        ),
    },
)

AUDIO_FEATURES: tuple[dict[str, str], ...] = (
    {
        "Feature": "Valence",
        "Range": "[0, 1]",
        "Engine": "Engine 1 (Mood)",
        "Meaning": "Musical positiveness conveyed by a track (0 = dark, sad, tense; 1 = cheerful, bright, euphoric).",
    },
    {
        "Feature": "Calibrated Arousal",
        "Range": "[0, 1]",
        "Engine": "Engine 1 (Mood)",
        "Meaning": "Engineered activation axis fusing energy and P1-winsorized loudness via Power Interaction + Stage 2 power calibration.",
    },
    {
        "Feature": "Acousticness",
        "Range": "[0, 1]",
        "Engine": "Engine 1 & Engine 2",
        "Meaning": "Confidence that the track is acoustic/unplugged; resolves Calm vs. Sad overlap and anchors organic production timbre.",
    },
    {
        "Feature": "Danceability",
        "Range": "[0, 1]",
        "Engine": "Engine 1 (Mood)",
        "Meaning": "Rhythmic stability, beat strength, and groove; distinguishes groovy Happy tracks from aggressive Energetic tracks.",
    },
    {
        "Feature": "Instrumentalness",
        "Range": "[0, 1]",
        "Engine": "Engine 2 (Texture)",
        "Meaning": "Likelihood of containing no vocals (> 0.5 strongly instrumental); separates solo acoustic pieces from pure electronic instrumentals.",
    },
    {
        "Feature": "Liveness",
        "Range": "[0, 1]",
        "Engine": "Engine 2 (Texture)",
        "Meaning": "Presence of live audience/room acoustics (> 0.8 strong live performance), shifting perceived texture toward organic.",
    },
)

EVALUATION_METRICS: tuple[dict[str, str], ...] = (
    {
        "Metric": "Stage 1 Signal Score (S1)",
        "Scope": "Ablation 1",
        "Direction": "Higher is better",
        "Meaning": "Threshold-free 3-pillar geometric mean (polarity, separability, data-centered circumplex geometry) before scale calibration.",
    },
    {
        "Metric": "Stage 2 Composite Score (S2)",
        "Scope": "Ablation 1",
        "Direction": "Higher is better",
        "Meaning": "Final non-compensatory 4-pillar geometric mean adding theoretical circumplex geometry and Youden scale calibration readiness.",
    },
    {
        "Metric": "Scale Calibration Readiness (M_cal)",
        "Scope": "Ablation 1",
        "Direction": "Higher is better (max 1.0)",
        "Meaning": "Measures how closely the optimal high-vs-low arousal split aligns with the theoretical 0.50 midpoint.",
    },
    {
        "Metric": "Criteria Importance Through Intercriteria Correlation (CRITIC)",
        "Scope": "Ablation 1",
        "Direction": "Diagnostic",
        "Meaning": "Objective data-driven weighting method verifying that the winning arousal proxy does not depend on arbitrary equal weights.",
    },
    {
        "Metric": "Leave-One-Metric-Out (LOMO) & Dirichlet Sensitivity",
        "Scope": "Ablation 1",
        "Direction": "Higher win rate",
        "Meaning": "Tests candidate ranking stability across 10,000 random Dirichlet weight vectors and single-pillar removals.",
    },
    {
        "Metric": "Kruskal-Wallis Effect Size (η²_H)",
        "Scope": "Ablation 1 & 2",
        "Direction": "Higher is better",
        "Meaning": "Non-parametric proportion of rank variance explained by ground-truth mood classes (robust to skewed distributions).",
    },
    {
        "Metric": "One-vs-Rest Area Under the ROC Curve (OvR AUC)",
        "Scope": "Ablation 2",
        "Direction": "Higher is better",
        "Meaning": "Measures continuous ranking quality of each fuzzy mood channel against its corresponding ground-truth mood class.",
    },
    {
        "Metric": "Spearman Rank Correlation (ρ) & Mean Absolute Difference (MAD)",
        "Scope": "Ablation 2",
        "Direction": "Higher ρ, lower MAD",
        "Meaning": "Quantifies rank and numerical fidelity between production Zero-Order Sugeno and classical Mamdani Centroid outputs.",
    },
    {
        "Metric": "Mood Cosine Similarity",
        "Scope": "Tab 1 & Ablation 3",
        "Direction": "Higher is better (max 1.0)",
        "Meaning": "Directional alignment between requested 4D mood composition and track mood profile, invariant to global slider scale.",
    },
    {
        "Metric": "Texture Mean Absolute Error (MAE_T)",
        "Scope": "Tab 1 & Ablation 3",
        "Direction": "Lower is better (min 0.0)",
        "Meaning": "Average absolute deviation between desired texture preference and the texture index of recommended tracks.",
    },
    {
        "Metric": "Intra-List Diversity (ILD)",
        "Scope": "Tab 1 & Ablation 3",
        "Direction": "Balanced",
        "Meaning": "Mean pairwise Euclidean distance across 4D audio features within a playlist, quantifying acoustic variety.",
    },
    {
        "Metric": "Trajectory Adherence Error (TAE)",
        "Scope": "Tab 1 & Ablation 3",
        "Direction": "Lower is better",
        "Meaning": "Mean cosine deviation between each Iso-Principle target waypoint and the track chosen at that step.",
    },
    {
        "Metric": "Transition Smoothness (TS)",
        "Scope": "Tab 1 & Ablation 3",
        "Direction": "Lower is smoother",
        "Meaning": "Mean L2 jump between mood vectors of consecutive tracks; detects abrupt emotional whiplash.",
    },
    {
        "Metric": "Directional Monotonicity (ρ)",
        "Scope": "Tab 1 & Ablation 3",
        "Direction": "Higher is better (max 1.0)",
        "Meaning": "Spearman rank correlation between playlist step index and cosine similarity toward the destination mood.",
    },
)

FORMULAS: tuple[dict[str, Any], ...] = (
    {
        "title": "1. Calibrated Arousal Proxy (Power Interaction + Power Calibration)",
        "latex": r"A_{\text{raw}} = \text{MinMax}\!\left(E^{\alpha} \cdot L_{\text{norm}}^{\beta}\right), \qquad A_{\text{final}} = \left(A_{\text{raw}}\right)^{\kappa}",
        "variables": [
            r"$E \in [0, 1]$: Spotify track energy.",
            r"$L_{\text{norm}} \in [0, 1]$: $P_1$-winsorized and Min-Max scaled loudness.",
            r"$\alpha = 0.8,\; \beta = 0.6$: power interaction exponents selected in Ablation 1.",
            r"$\kappa = \frac{\ln(0.5)}{\ln(\tau_{\text{train}})} \approx 1.029$: monotonic calibration exponent aligning the optimal split $\tau_{\text{train}}$ to $0.50$.",
        ],
    },
    {
        "title": "2. Strong Ruspini Membership Partition",
        "latex": r"\mu_{\text{low}}(x) + \mu_{\text{medium}}(x) + \mu_{\text{high}}(x) = 1, \quad \forall x \in [0, 1]",
        "variables": [
            r"$x \in [0, 1]$: any normalized audio feature input.",
            r"$\mu_{\text{low}}(x),\; \mu_{\text{medium}}(x),\; \mu_{\text{high}}(x)$: trapezoidal–triangular–trapezoidal membership degrees sharing strict anchors $0 < p_{25} < p_{50} < p_{75} < 1$.",
        ],
    },
    {
        "title": "3. Zero-Order Takagi–Sugeno Defuzzification (Production Engine)",
        "latex": r"y_{\text{Sugeno}} = \frac{\sum_{l} w_l \cdot c_l}{\sum_{l} w_l}, \qquad w_l = \max_{r \,:\, \text{cons}(r) = l} w_r",
        "variables": [
            r"$w_r$: firing strength of rule $r$ via antecedent t-norm ($\min$ in production).",
            r"$w_l$: aggregated firing strength for output linguistic label $l$ via $\max$ s-norm.",
            r"$c_l$: crisp singleton constant (Mood: $\{0.15, 0.50, 0.85\}$; Texture: $\{0.10, 0.30, 0.50, 0.70, 0.90\}$).",
        ],
    },
    {
        "title": "4. Static Mode Recommendation Scoring",
        "latex": r"\text{Score}(i) = \gamma \cdot \frac{\mathbf{m}_{\text{user}} \cdot \mathbf{v}_{\text{mood}, i}}{\|\mathbf{m}_{\text{user}}\|_2 \, \|\mathbf{v}_{\text{mood}, i}\|_2} + (1 - \gamma) \cdot \left(1 - \left|T_{\text{pref}} - T_{\text{track}, i}\right|\right)",
        "variables": [
            r"$\mathbf{m}_{\text{user}} \in [0, 1]^4$: user's requested mood blend (enforces zero-vector guard $\|\mathbf{m}_{\text{user}}\|_2 > 0$).",
            r"$\mathbf{v}_{\text{mood}, i} \in [0, 1]^4$: pre-computed 4D fuzzy mood vector of track $i$.",
            r"$T_{\text{pref}},\, T_{\text{track}, i} \in [0, 1]$: requested texture preference and track Texture Music Index.",
            r"$\gamma \in [0, 1]$: mood-versus-texture balance weight (default $\gamma = 0.75$; set to $1.0$ when texture filter is off).",
        ],
    },
    {
        "title": "5. Iso-Principle Waypoint Interpolation & Sequential Scoring",
        "latex": (
            r"\mathbf{m}^{(t)} = (1 - \lambda_t)\,\mathbf{m}_{\text{start}} + \lambda_t\,\mathbf{m}_{\text{target}}, \qquad "
            r"\lambda_t = \begin{cases} \frac{t}{N - 1} & \text{(Linear)} \\[4pt] \frac{1 - \cos(\pi t / (N - 1))}{2} & \text{(Cosine Easing)} \end{cases}"
        ),
        "secondary_latex": (
            r"\text{Score}(i, t) = \gamma \cdot \cos\!\left(\mathbf{m}^{(t)}, \mathbf{v}_{\text{mood}, i}\right) "
            r"+ (1 - \gamma) \cdot \left(1 - \left|T^{(t)} - T_{\text{track}, i}\right|\right) "
            r"- \eta \cdot \mathbf{1}_{t > 0}\,\left\|\mathbf{v}_{\text{mood}, i} - \mathbf{v}_{\text{mood}, i_{t-1}}\right\|_2"
        ),
        "variables": [
            r"$t \in \{0, 1, \dots, N - 1\}$: playlist step index for playlist length $N \ge 2$.",
            r"$\mathbf{m}_{\text{start}},\, \mathbf{m}_{\text{target}} \in [0, 1]^4$: starting and destination mood vectors (both guarded with $\|\mathbf{m}\|_2 > 0$).",
            r"$\lambda_t \in [0, 1]$: transition progress factor at step $t$.",
            r"$T^{(t)}$: constant texture preference $T_{\text{pref}}$ or interpolated $(1-\lambda_t)T_{\text{start}} + \lambda_t T_{\text{target}}$.",
            r"$\eta \ge 0$: step-continuity regularization weight penalizing large $L_2$ jumps from the previous track $i_{t-1}$ (default $\eta = 0.15$).",
        ],
    },
)


def _matches_query(query: str, *fields: str) -> bool:
    """Case-insensitive substring filter across glossary entry fields."""
    if not query:
        return True
    q = query.strip().lower()
    return any(q in field.lower() for field in fields)


def render_glossary_tab() -> None:
    """Render Tab 4 (Glossary, Mathematical Formulas, and Audio Feature Reference)."""
    render_section_heading(
        "Glossary & Mathematical Reference",
        "Complete definitions of every abbreviation, variable, equation, and metric used in MoodFlow.",
    )

    c_cat, c_search = st.columns([2.2, 1.3], vertical_alignment="center")
    with c_cat:
        category = segmented_selector(
            label="Category",
            options=["All", "Core Concepts", "Mathematical Formulas", "Evaluation Metrics", "Audio Features"],
            default="All",
            key="glossary_category_picker",
            label_visibility="collapsed",
        )
    with c_search:
        search_q = st.text_input(
            label="Search glossary",
            placeholder="Filter term, symbol, or metric...",
            label_visibility="collapsed",
            key="glossary_search_input",
        )

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    # 1. Core Concepts & Abbreviations
    if category in ("All", "Core Concepts"):
        filtered_concepts = [
            c for c in CORE_CONCEPTS if _matches_query(search_q, c["term"], c["category"], c["meaning"])
        ]
        if filtered_concepts:
            render_section_heading("Core Concepts & Abbreviations")
            cols = st.columns(2, gap="medium")
            for idx, item in enumerate(filtered_concepts):
                with cols[idx % 2]:
                    with st.container(border=True):
                        render_card_header(item["term"], item["category"])
                        st.markdown(item["meaning"])

    # 2. Mathematical Formulas (Full KaTeX LaTeX + Variable Legends)
    if category in ("All", "Mathematical Formulas"):
        filtered_formulas = [
            f
            for f in FORMULAS
            if _matches_query(search_q, f["title"], f["latex"], " ".join(f["variables"]))
        ]
        if filtered_formulas:
            if category == "All":
                st.divider()
            render_section_heading(
                "Mathematical Formulas & Variable Definitions",
                "All symbolic expressions follow the formal specification in docs/02-project-abstraction.md.",
            )
            for item in filtered_formulas:
                with st.container(border=True):
                    render_card_header(item["title"])
                    st.latex(item["latex"])
                    if "secondary_latex" in item:
                        st.latex(item["secondary_latex"])
                    st.markdown("\n".join(f"- {var_desc}" for var_desc in item["variables"]))

    # 3. Evaluation Metrics
    if category in ("All", "Evaluation Metrics"):
        filtered_metrics = [
            m
            for m in EVALUATION_METRICS
            if _matches_query(search_q, m["Metric"], m["Scope"], m["Meaning"])
        ]
        if filtered_metrics:
            if category == "All":
                st.divider()
            render_section_heading(
                "Evaluation Metrics & Statistical Symbols",
                "Full names, abbreviations, optimization directions, and intuitive interpretations.",
            )
            render_dataframe(pd.DataFrame(filtered_metrics), hide_index=True)

    # 4. Audio Features
    if category in ("All", "Audio Features"):
        filtered_feats = [
            f
            for f in AUDIO_FEATURES
            if _matches_query(search_q, f["Feature"], f["Engine"], f["Meaning"])
        ]
        if filtered_feats:
            if category == "All":
                st.divider()
            render_section_heading(
                "Spotify Audio Input Features",
                "Normalized continuous descriptors consumed by the Dual-Engine Fuzzy Inference System (FIS).",
            )
            render_dataframe(pd.DataFrame(filtered_feats), hide_index=True)
