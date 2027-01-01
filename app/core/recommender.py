"""Context-Aware Song Recommender Engine (Static Mode & Iso-Principle Mode).

Mathematically aligned 1-to-1 with ``docs/02-project-abstraction.md`` and
``notebooks/03_backbone_development.ipynb``:

1. **Static Mode**
   Ranks catalog tracks by cosine mood similarity optionally blended with L1
   Texture Music Index proximity via tunable weight ``gamma`` in [0, 1]:
       Score(i) = gamma * cos(m_user, v_mood_i) + (1 - gamma) * (1 - |T_pref - T_track_i|)

2. **Iso-Principle Mood Transition Mode**
   Generates N non-duplicate songs following stepwise 4D mood waypoints from
   ``m_start`` to ``m_target`` (linear or smooth cosine easing), optionally
   conditioning texture (constant or transitioning) and penalizing abrupt jumps
   between consecutive tracks via continuity weight ``eta`` >= 0.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from app.core.config import DEFAULT_ETA, DEFAULT_GAMMA, DEFAULT_TOP_K, EPS, MOOD_ORDER
from app.core.data_loader import CatalogBundle
from app.core.formatters import describe_texture, dominant_mood_of
from app.core.spotify import build_spotify_url


# ==============================================================================
#  RESULT DATACLASSES
# ==============================================================================


@dataclass(frozen=True)
class StaticRecommendationResult:
    """Ranked playlist and quantitative quality diagnostics for Static Mode."""

    indices: np.ndarray
    scores: np.ndarray
    mood_cosines: np.ndarray
    texture_scores: np.ndarray | None
    mean_cos: float
    mae_texture: float | None
    ild: float
    latency_ms: float


@dataclass(frozen=True)
class IsoTransitionResult:
    """Ordered playlist and trajectory diagnostics for Iso-Principle Mode."""

    indices: np.ndarray
    scores: np.ndarray
    waypoints_unit: np.ndarray        # shape (N, 4) — active pacing waypoints (L2-unit)
    texture_waypoints: np.ndarray | None
    sim_to_waypoint: np.ndarray       # shape (N,)   — cos(waypoint_t, v_mood_t)
    sim_to_target: np.ndarray         # shape (N,)   — cos(m_target, v_mood_t)
    tae: float                        # Trajectory Adherence Error (lower is better)
    ts: float                         # Transition Smoothness L2 step size (lower is smoother)
    init_gap: float                   # Initial Empathy Gap 1 - cos(m_start, v_mood_0)
    monotonicity: float               # Spearman rho(step, sim_to_target)
    uniqueness: float                 # Fraction of unique tracks (always 1.0)
    mae_texture: float | None
    latency_ms: float


# ==============================================================================
#  INTERNAL HELPERS
# ==============================================================================


def compute_pacing_lambda(step: int, n_tracks: int, pacing: str = "linear") -> float:
    """Compute interpolation progress ``lambda_t`` in [0, 1] for step ``t``."""
    progress = step / (n_tracks - 1)
    if pacing == "cosine":
        return float(0.5 * (1.0 - np.cos(np.pi * progress)))
    return float(progress)


def _compute_ild(audio_subset: np.ndarray) -> float:
    """Compute Intra-List Diversity (mean pairwise Euclidean distance in 4D audio space)."""
    n = len(audio_subset)
    if n < 2:
        return 0.0
    pts = audio_subset.astype(np.float64)
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    return float(dmat[np.triu_indices(n, k=1)].mean())


def _select_with_optional_diversity(
    scores: np.ndarray,
    top_k: int,
    diversity_mode: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Select ``top_k`` indices deterministically or via tight top-pool sampling.

    When ``diversity_mode`` is enabled, samples without replacement from the
    highest-scoring ``min(len(scores), max(top_k * 6, 40))`` tracks using
    temperature-sharpened softmax weights so playlists feel fresh on regenerate
    while staying tightly aligned with the requested mood and texture.
    """
    if not diversity_mode:
        top_idx = np.argpartition(-scores, top_k)[:top_k]
        return top_idx[np.argsort(-scores[top_idx])]

    pool_k = min(len(scores), max(top_k * 6, 40))
    pool_idx = np.argpartition(-scores, pool_k)[:pool_k]
    pool_scores = scores[pool_idx].astype(np.float64)

    # Sharp softmax preserves high-alignment priority while breaking near-ties
    shifted = (pool_scores - np.max(pool_scores)) / 0.015
    probs = np.exp(np.clip(shifted, -50.0, 0.0))
    probs /= np.sum(probs)

    rng = np.random.default_rng(seed)
    chosen = rng.choice(pool_idx, size=top_k, replace=False, p=probs)
    return chosen[np.argsort(-scores[chosen])]


# ==============================================================================
#  MODE 1 — STATIC MOOD (& OPTIONAL TEXTURE) RECOMMENDER
# ==============================================================================


def recommend_static(
    bundle: CatalogBundle,
    m_user: Sequence[float],
    top_k: int = DEFAULT_TOP_K,
    gamma: float = DEFAULT_GAMMA,
    t_pref: float | None = None,
    diversity_mode: bool = False,
    seed: int = 42,
) -> StaticRecommendationResult:
    """Rank top-K songs matching a target 4D mood vector and optional texture preference.

    Raises
    ------
    ValueError
        If ``||m_user||_2 == 0`` (enforces the zero-vector guard).
    """
    m_vec = np.asarray(m_user, dtype=np.float32)
    m_norm = float(np.linalg.norm(m_vec))
    if m_norm <= 0.0:
        raise ValueError("Zero-vector guard: set at least one current mood slider above 0.")

    t0 = time.perf_counter()
    m_unit = m_vec / np.float32(m_norm)
    cos_sim = bundle.v_unit @ m_unit

    use_tex = t_pref is not None and gamma < 1.0
    if use_tex:
        tex_sim = 1.0 - np.abs(np.float32(t_pref) - bundle.texture)
        scores = np.float32(gamma) * cos_sim + np.float32(1.0 - gamma) * tex_sim
    else:
        tex_sim = None
        scores = cos_sim

    top_idx = _select_with_optional_diversity(
        scores, top_k=top_k, diversity_mode=diversity_mode, seed=seed
    )
    latency_ms = float((time.perf_counter() - t0) * 1000.0)

    sel_cos = cos_sim[top_idx].astype(np.float64)
    sel_scores = scores[top_idx].astype(np.float64)
    sel_tex_scores = tex_sim[top_idx].astype(np.float64) if tex_sim is not None else None
    mae_tex = (
        float(np.mean(np.abs(float(t_pref) - bundle.texture[top_idx])))
        if t_pref is not None
        else None
    )

    return StaticRecommendationResult(
        indices=top_idx,
        scores=sel_scores,
        mood_cosines=sel_cos,
        texture_scores=sel_tex_scores,
        mean_cos=float(np.mean(sel_cos)),
        mae_texture=mae_tex,
        ild=_compute_ild(bundle.audio_features[top_idx]),
        latency_ms=latency_ms,
    )


# ==============================================================================
#  MODE 2 — ISO-PRINCIPLE MOOD TRANSITION RECOMMENDER
# ==============================================================================


def recommend_iso_transition(
    bundle: CatalogBundle,
    m_start: Sequence[float],
    m_target: Sequence[float],
    n_tracks: int = DEFAULT_TOP_K,
    pacing: str = "linear",
    eta: float = DEFAULT_ETA,
    gamma: float = DEFAULT_GAMMA,
    t_start: float | None = None,
    t_target: float | None = None,
    diversity_mode: bool = False,
    seed: int = 42,
) -> IsoTransitionResult:
    """Synthesize a gradual N-track Iso-Principle mood-transition playlist.

    Enforces zero-vector guards on BOTH ``m_start`` and ``m_target``, guaranteeing
    strictly positive norm on every non-negative intermediate waypoint ``m^(t)``.
    """
    if n_tracks < 2:
        raise ValueError("Iso-Principle transition mode requires at least 2 tracks.")

    m_s = np.asarray(m_start, dtype=np.float32)
    m_t = np.asarray(m_target, dtype=np.float32)
    norm_s = float(np.linalg.norm(m_s))
    norm_t = float(np.linalg.norm(m_t))
    if norm_s <= 0.0 or norm_t <= 0.0:
        raise ValueError(
            "Zero-vector guard: both Current Mood and Target Mood must have at least one slider > 0."
        )

    t0 = time.perf_counter()
    v_cat = bundle.v_mood
    v_unit = bundle.v_unit
    t_cat = bundle.texture

    use_tex = t_start is not None and gamma < 1.0
    rng = np.random.default_rng(seed)

    selected: list[int] = []
    step_scores: list[float] = []
    active_waypoints: list[np.ndarray] = []
    tex_waypoints: list[float] = []
    used = np.zeros(len(v_cat), dtype=bool)

    for step in range(n_tracks):
        lam = compute_pacing_lambda(step, n_tracks, pacing=pacing)
        wp = np.float32(1.0 - lam) * m_s + np.float32(lam) * m_t
        wp_unit = wp / np.float32(max(float(np.linalg.norm(wp)), EPS))
        active_waypoints.append(wp_unit.astype(np.float64))

        score = v_unit @ wp_unit

        if use_tex:
            t_cur = (
                float(t_start)
                if t_target is None
                else (1.0 - lam) * float(t_start) + lam * float(t_target)
            )
            tex_waypoints.append(t_cur)
            score = np.float32(gamma) * score + np.float32(1.0 - gamma) * (
                1.0 - np.abs(np.float32(t_cur) - t_cat)
            )

        if step > 0 and eta > 0.0:
            diff = v_cat - v_cat[selected[-1]][None, :]
            step_jump = np.sqrt(np.sum(diff * diff, axis=1))
            score = score - np.float32(eta) * step_jump

        score = score.copy()
        score[used] = np.float32(-1e9)

        if diversity_mode:
            pool_k = min(15, len(score) - step)
            pool_idx = np.argpartition(-score, pool_k)[:pool_k]
            pool_s = score[pool_idx].astype(np.float64)
            shifted = (pool_s - np.max(pool_s)) / 0.012
            probs = np.exp(np.clip(shifted, -50.0, 0.0))
            probs /= np.sum(probs)
            best_i = int(rng.choice(pool_idx, p=probs))
        else:
            best_i = int(np.argmax(score))

        used[best_i] = True
        selected.append(best_i)
        step_scores.append(float(score[best_i]))

    latency_ms = float((time.perf_counter() - t0) * 1000.0)

    sel_idx = np.asarray(selected, dtype=int)
    sel_v = v_cat[sel_idx].astype(np.float64)
    sel_u = v_unit[sel_idx].astype(np.float64)
    wp_arr = np.asarray(active_waypoints, dtype=np.float64)

    # Evaluate TAE against canonical linear reference trajectory (consistent with Ablation 3B)
    lin_wps = np.asarray(
        [
            (
                ((1.0 - s / (n_tracks - 1)) * m_s + (s / (n_tracks - 1)) * m_t)
                / max(
                    float(
                        np.linalg.norm(
                            (1.0 - s / (n_tracks - 1)) * m_s + (s / (n_tracks - 1)) * m_t
                        )
                    ),
                    EPS,
                )
            )
            for s in range(n_tracks)
        ],
        dtype=np.float64,
    )

    sim_to_wp = np.sum(wp_arr * sel_u, axis=1)
    tae = float(np.mean(1.0 - np.sum(lin_wps * sel_u, axis=1)))
    ts = float(np.mean(np.linalg.norm(sel_v[1:] - sel_v[:-1], axis=1)))

    m_s_unit = (m_s / np.float32(norm_s)).astype(np.float64)
    m_t_unit = (m_t / np.float32(norm_t)).astype(np.float64)
    init_gap = float(1.0 - float(np.dot(m_s_unit, sel_u[0])))
    sim_to_target = sel_u @ m_t_unit

    mono_raw = float(spearmanr(np.arange(n_tracks), sim_to_target).statistic)
    monotonicity = 0.0 if np.isnan(mono_raw) else mono_raw

    tex_wp_arr = np.asarray(tex_waypoints, dtype=np.float64) if use_tex else None
    mae_tex = (
        float(np.mean(np.abs(tex_wp_arr - t_cat[sel_idx])))
        if tex_wp_arr is not None
        else None
    )

    return IsoTransitionResult(
        indices=sel_idx,
        scores=np.asarray(step_scores, dtype=np.float64),
        waypoints_unit=wp_arr,
        texture_waypoints=tex_wp_arr,
        sim_to_waypoint=sim_to_wp,
        sim_to_target=sim_to_target,
        tae=tae,
        ts=ts,
        init_gap=init_gap,
        monotonicity=monotonicity,
        uniqueness=float(len(set(selected)) / n_tracks),
        mae_texture=mae_tex,
        latency_ms=latency_ms,
    )


# ==============================================================================
#  PLAYLIST TABLE & EXPORT FORMATTER
# ==============================================================================


def build_playlist_dataframe(
    bundle: CatalogBundle,
    indices: np.ndarray,
    scores: np.ndarray,
    is_transition: bool = False,
    sim_to_target: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build a clean, user-facing & CSV-exportable DataFrame for a recommended playlist."""
    sub = bundle.df.iloc[indices].reset_index(drop=True)
    rows: list[dict[str, object]] = []

    for pos in range(len(sub)):
        row = sub.iloc[pos]
        mu_vec = [float(row[f"mu_{m}"]) for m in MOOD_ORDER]
        _, dom_label, dom_score, _ = dominant_mood_of(mu_vec)
        tex_val = float(row["texture_index"])
        tex_label, _ = describe_texture(tex_val)

        entry: dict[str, object] = {
            "Step" if is_transition else "Rank": pos + 1,
            "Dominant_Mood": dom_label,
            "Dataset_Label": str(row["mood"]).capitalize(),
            "Match_Score": round(float(scores[pos]), 4),
            "Texture_Index": round(tex_val, 3),
            "Texture_Band": tex_label,
            "mu_happy": round(mu_vec[0], 3),
            "mu_energetic": round(mu_vec[1], 3),
            "mu_calm": round(mu_vec[2], 3),
            "mu_sad": round(mu_vec[3], 3),
            "valence": round(float(row["valence"]), 3),
            "arousal": round(float(row["arousal"]), 3),
            "acousticness": round(float(row["acousticness"]), 3),
            "danceability": round(float(row["danceability"]), 3),
            "Spotify_URL": build_spotify_url(str(row["uri"])),
            "URI": str(row["uri"]),
        }
        if is_transition and sim_to_target is not None:
            entry["Sim_to_Target"] = round(float(sim_to_target[pos]), 4)
        rows.append(entry)

    return pd.DataFrame(rows)
