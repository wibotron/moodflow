"""Pure-NumPy Dual-Engine Fuzzy Inference System and Glass-Box Rule Tracer.

Reads membership functions, IF-THEN rule bases, and crisp singletons directly
from ``artifacts/fis/fis_config.json`` (zero duplicate hardcoded rules).

Supports:
  - Production **Zero-Order Takagi-Sugeno** inference (weighted average over
    max-aggregated output linguistic labels).
  - **Mamdani Centroid** inference (on-demand for single-track side-by-side
    educational inspection in the Glass-Box Inspector tab).
  - Detailed per-rule firing trace showing exactly *why* any track received its
    4D mood membership vector and organic-to-synthetic Texture Music Index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from app.core.config import (
    MOOD_INPUT_FEATURES,
    MOOD_ORDER,
    MOOD_OUT_MAMDANI,
    TEXTURE_INPUT_FEATURES,
    TEXTURE_OUT_MAMDANI,
)


# ==============================================================================
#  MEMBERSHIP FUNCTION PRIMITIVES
# ==============================================================================


def trimf(x: np.ndarray | float, a: float, b: float, c: float) -> np.ndarray:
    """Evaluate a vectorized triangular membership function ``trimf(x; a, b, c)``."""
    arr = np.asarray(x, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    if b > a:
        rise = (arr > a) & (arr < b)
        out[rise] = (arr[rise] - a) / (b - a)
    if c > b:
        fall = (arr > b) & (arr < c)
        out[fall] = (c - arr[fall]) / (c - b)
    out[arr == b] = 1.0
    return np.clip(out, 0.0, 1.0)


def trapmf(x: np.ndarray | float, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Evaluate a vectorized trapezoidal membership function ``trapmf(x; a, b, c, d)``."""
    arr = np.asarray(x, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    if b > a:
        rise = (arr > a) & (arr < b)
        out[rise] = (arr[rise] - a) / (b - a)
    out[(arr >= b) & (arr <= c)] = 1.0
    if d > c:
        fall = (arr > c) & (arr < d)
        out[fall] = (d - arr[fall]) / (d - c)
    return np.clip(out, 0.0, 1.0)


def eval_mf(x: np.ndarray | float, spec: Sequence[Any]) -> np.ndarray:
    """Dispatch membership function evaluation from a ``[kind, params]`` config pair."""
    kind, params = spec[0], spec[1]
    if kind == "trap":
        return trapmf(x, *params)
    return trimf(x, *params)


# ==============================================================================
#  STRUCTURED EXPLANATION DATACLASSES
# ==============================================================================


@dataclass(frozen=True)
class RuleTrace:
    """Single IF-THEN rule activation record for transparent glass-box display."""

    rule_id: int
    antecedents: dict[str, str]
    consequent: str
    firing_strength: float
    singleton_value: float

    @property
    def condition_text(self) -> str:
        """Render the antecedent clause in readable IF-THEN notation."""
        return " AND ".join(f"{feat} is {term}" for feat, term in self.antecedents.items())


@dataclass(frozen=True)
class ChannelInferenceResult:
    """Complete single-channel FIS trace (Sugeno + Mamdani + fired rules)."""

    channel_name: str
    sugeno_score: float
    mamdani_score: float
    level_strengths: dict[str, float]
    sugeno_singletons: dict[str, float]
    active_rules: list[RuleTrace]
    mamdani_x: np.ndarray
    mamdani_agg: np.ndarray


@dataclass(frozen=True)
class TrackExplanation:
    """Full dual-engine fuzzy trace for one track or What-If audio configuration."""

    input_features: dict[str, float]
    mood_memberships: dict[str, dict[str, float]]
    mood_channels: dict[str, ChannelInferenceResult]
    mood_vector_sugeno: np.ndarray
    mood_vector_mamdani: np.ndarray
    texture_memberships: dict[str, dict[str, float]] | None
    texture_channel: ChannelInferenceResult | None


# ==============================================================================
#  SINGLE-SAMPLE FUZZIFICATION & RULE TRACING
# ==============================================================================


def fuzzify_point(
    features: Mapping[str, float],
    mf_defs: Mapping[str, Mapping[str, Sequence[Any]]],
) -> dict[str, dict[str, float]]:
    """Compute scalar linguistic memberships for a single track across given inputs."""
    memberships: dict[str, dict[str, float]] = {}
    for feat, sets in mf_defs.items():
        val = float(np.clip(features[feat], 0.0, 1.0))
        memberships[feat] = {
            term: float(eval_mf(val, spec))
            for term, spec in sets.items()
        }
    return memberships


def evaluate_channel_trace(
    channel_name: str,
    memberships: Mapping[str, Mapping[str, float]],
    rules: Sequence[Mapping[str, Any]],
    sugeno_singletons: Mapping[str, float],
    mamdani_mfs: Mapping[str, Sequence[Any]],
    tnorm: str = "min",
    n_grid: int = 201,
) -> ChannelInferenceResult:
    """Run one FIS channel on a single point and capture its complete audit trace.

    Uses the exact same aggregation semantics as ``03_backbone_development.ipynb``:
      1. Combine antecedents via ``min`` (or ``prod``) t-norm.
      2. Aggregate rules sharing an output label via ``max`` s-norm.
      3. Defuzzify via zero-order Sugeno weighted average AND Mamdani centroid.
    """
    level_strengths: dict[str, float] = {lvl: 0.0 for lvl in sugeno_singletons}
    active_rules: list[RuleTrace] = []

    for rule_idx, rule in enumerate(rules, start=1):
        antecedents: dict[str, str] = dict(rule["if"])
        consequent: str = str(rule["then"])
        term_degrees = [float(memberships[feat][term]) for feat, term in antecedents.items()]

        if tnorm == "prod":
            firing = float(np.prod(term_degrees))
        else:
            firing = float(np.min(term_degrees))

        if firing > level_strengths[consequent]:
            level_strengths[consequent] = firing

        if firing > 1e-9:
            active_rules.append(
                RuleTrace(
                    rule_id=rule_idx,
                    antecedents=antecedents,
                    consequent=consequent,
                    firing_strength=firing,
                    singleton_value=float(sugeno_singletons[consequent]),
                )
            )

    active_rules.sort(key=lambda r: r.firing_strength, reverse=True)

    # Zero-order Takagi-Sugeno weighted average
    num = sum(level_strengths[lvl] * float(c_val) for lvl, c_val in sugeno_singletons.items())
    den = sum(level_strengths.values())
    sugeno_score = float(num / den) if den > 0.0 else 0.5

    # Mamdani centroid over discretized [0, 1] grid
    x_grid = np.linspace(0.0, 1.0, n_grid)
    agg = np.zeros(n_grid, dtype=float)
    for lvl, spec in mamdani_mfs.items():
        w = level_strengths[lvl]
        if w > 0.0:
            basis = eval_mf(x_grid, spec)
            agg = np.maximum(agg, np.minimum(w, basis))

    area = float(np.sum(agg))
    mamdani_score = float(np.sum(agg * x_grid) / area) if area > 0.0 else 0.5

    return ChannelInferenceResult(
        channel_name=channel_name,
        sugeno_score=sugeno_score,
        mamdani_score=mamdani_score,
        level_strengths=level_strengths,
        sugeno_singletons={k: float(v) for k, v in sugeno_singletons.items()},
        active_rules=active_rules,
        mamdani_x=x_grid,
        mamdani_agg=agg,
    )


def explain_track(
    features: Mapping[str, float],
    fis_config: Mapping[str, Any],
    tnorm: str = "min",
) -> TrackExplanation:
    """Compute a complete Dual-Engine FIS glass-box explanation for one track.

    Parameters
    ----------
    features : Mapping[str, float]
        Must include ``valence``, ``arousal``, ``acousticness``, ``danceability``.
        If ``instrumentalness`` and ``liveness`` are also provided, Engine 2
        (Texture Music Index FIS) is traced in full as well.
    fis_config : Mapping[str, Any]
        Loaded configuration from ``artifacts/fis/fis_config.json``.
    tnorm : str, default="min"
        Antecedent conjunction operator (``"min"`` or ``"prod"``).
    """
    mood_inputs = {f: float(np.clip(features[f], 0.0, 1.0)) for f in MOOD_INPUT_FEATURES}
    mood_memberships = fuzzify_point(mood_inputs, fis_config["mood_mf_quantile"])

    mood_channels: dict[str, ChannelInferenceResult] = {}
    for ch in MOOD_ORDER:
        mood_channels[ch] = evaluate_channel_trace(
            channel_name=ch,
            memberships=mood_memberships,
            rules=fis_config["mood_rules_4input"][ch],
            sugeno_singletons=fis_config["mood_sugeno_singletons"],
            mamdani_mfs=MOOD_OUT_MAMDANI,
            tnorm=tnorm,
        )

    mood_vec_sug = np.array([mood_channels[m].sugeno_score for m in MOOD_ORDER], dtype=float)
    mood_vec_mam = np.array([mood_channels[m].mamdani_score for m in MOOD_ORDER], dtype=float)

    # Engine 2 — Texture Music Index FIS (when all 3 inputs are available)
    has_texture = all(f in features and features[f] is not None for f in TEXTURE_INPUT_FEATURES)
    texture_memberships: dict[str, dict[str, float]] | None = None
    texture_channel: ChannelInferenceResult | None = None

    clean_features = dict(mood_inputs)
    if has_texture:
        tex_inputs = {f: float(np.clip(features[f], 0.0, 1.0)) for f in TEXTURE_INPUT_FEATURES}
        clean_features.update(tex_inputs)
        texture_memberships = fuzzify_point(tex_inputs, fis_config["texture_mf"])
        texture_channel = evaluate_channel_trace(
            channel_name="texture",
            memberships=texture_memberships,
            rules=fis_config["texture_rules_27"],
            sugeno_singletons=fis_config["texture_sugeno_singletons"],
            mamdani_mfs=TEXTURE_OUT_MAMDANI,
            tnorm=tnorm,
        )

    return TrackExplanation(
        input_features=clean_features,
        mood_memberships=mood_memberships,
        mood_channels=mood_channels,
        mood_vector_sugeno=mood_vec_sug,
        mood_vector_mamdani=mood_vec_mam,
        texture_memberships=texture_memberships,
        texture_channel=texture_channel,
    )
