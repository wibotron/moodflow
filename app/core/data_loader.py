"""Pure-Python loaders for pre-computed fuzzy catalog, FIS config, and eval artifacts.

Framework-independent by design (zero Streamlit imports). Streamlit caching is
applied cleanly at the UI boundary in ``app/cache.py``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import (
    CATALOG_PATH,
    EPS,
    EVAL_DIR,
    EVAL_FIG_DIR,
    EVAL_TABLE_DIR,
    FIS_CONFIG_PATH,
    MOOD_ORDER,
    PREPROC_META_PATH,
    TEST_PROCESSED_PATH,
    TRAIN_PROCESSED_PATH,
)


@dataclass(frozen=True)
class CatalogBundle:
    """Immutable in-memory bundle for low-latency vectorized playlist retrieval."""

    df: pd.DataFrame
    v_mood: np.ndarray            # shape (N, 4), float32 — Sugeno 4D mood vectors
    v_unit: np.ndarray            # shape (N, 4), float32 — L2-normalized mood vectors
    texture: np.ndarray           # shape (N,), float32   — Texture Music Index in [0, 1]
    audio_features: np.ndarray    # shape (N, 4), float32 — [valence, arousal, acousticness, danceability]
    has_full_texture_inputs: bool
    load_time_s: float


def _read_csv_fast(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """Read a CSV file with PyArrow acceleration, falling back cleanly to C engine."""
    try:
        return pd.read_csv(path, usecols=usecols, engine="pyarrow")
    except Exception:
        return pd.read_csv(path, usecols=usecols)


def load_catalog_bundle() -> CatalogBundle:
    """Load the pre-computed fuzzy catalog and build vectorized retrieval matrices.

    Raises
    ------
    FileNotFoundError
        If ``artifacts/fis/catalog_fuzzy_profiles.csv`` has not been generated yet.
    """
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(
            f"Pre-computed fuzzy catalog not found at '{CATALOG_PATH}'. "
            "Run notebooks/03_backbone_development.ipynb first to export artifacts/fis/."
        )

    t0 = time.perf_counter()
    df = _read_csv_fast(CATALOG_PATH)

    # Optionally attach raw instrumentalness & liveness for complete Texture FIS inspection
    has_full_texture_inputs = False
    if TRAIN_PROCESSED_PATH.exists() and TEST_PROCESSED_PATH.exists():
        try:
            tex_cols = ["uri", "instrumentalness", "liveness"]
            df_tr = _read_csv_fast(TRAIN_PROCESSED_PATH, usecols=tex_cols)
            df_te = _read_csv_fast(TEST_PROCESSED_PATH, usecols=tex_cols)
            df_tex = pd.concat([df_tr, df_te], ignore_index=True)

            if len(df_tex) == len(df) and np.array_equal(df["uri"].values, df_tex["uri"].values):
                df["instrumentalness"] = df_tex["instrumentalness"].astype(np.float32).values
                df["liveness"] = df_tex["liveness"].astype(np.float32).values
                has_full_texture_inputs = True
        except Exception:
            has_full_texture_inputs = False

    mood_cols = [f"mu_{m}" for m in MOOD_ORDER]
    v_mood = df[mood_cols].to_numpy(dtype=np.float32, copy=True)
    norms = np.linalg.norm(v_mood, axis=1, keepdims=True)
    v_unit = v_mood / np.maximum(norms, np.float32(EPS))

    texture = df["texture_index"].to_numpy(dtype=np.float32, copy=True)
    audio_features = df[["valence", "arousal", "acousticness", "danceability"]].to_numpy(
        dtype=np.float32, copy=True
    )

    return CatalogBundle(
        df=df,
        v_mood=v_mood,
        v_unit=v_unit,
        texture=texture,
        audio_features=audio_features,
        has_full_texture_inputs=has_full_texture_inputs,
        load_time_s=float(time.perf_counter() - t0),
    )


def load_fis_config() -> dict[str, Any]:
    """Load the exported Dual-Engine FIS configuration JSON."""
    if not FIS_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"FIS configuration JSON not found at '{FIS_CONFIG_PATH}'. "
            "Run notebooks/03_backbone_development.ipynb to export artifacts/fis/."
        )
    with FIS_CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_preprocessing_metadata() -> dict[str, Any] | None:
    """Load preprocessing metadata JSON (arousal formula & calibration kappa) if present."""
    if not PREPROC_META_PATH.exists():
        return None
    with PREPROC_META_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_evaluation_artifacts() -> dict[str, Any]:
    """Load exported Ablation 1–4 JSON summaries, CSV tables, and figure paths safely."""
    summary_ab1_path = EVAL_DIR / "evaluation_summary_ablation1.json"
    summary_bb_path = EVAL_DIR / "evaluation_summary_backbone.json"

    summary_ab1 = (
        json.loads(summary_ab1_path.read_text(encoding="utf-8"))
        if summary_ab1_path.exists()
        else None
    )
    summary_bb = (
        json.loads(summary_bb_path.read_text(encoding="utf-8"))
        if summary_bb_path.exists()
        else None
    )

    table_names = (
        "ablation1_feature_separability",
        "ablation1_master_candidates",
        "ablation1_stage2_calibration",
        "ablation1_critic_pareto",
        "ablation1_dirichlet_lomo",
        "ablation1_additive_vs_s2",
        "ablation2_mood_fis",
        "ablation2_mamdani_vs_sugeno_fidelity",
        "ablation2_mean_4d_mood_profile",
        "ablation2_texture_by_mood",
        "ablation3_static_gamma_sweep",
        "ablation3_iso_transitions",
        "case_study_a1_calm_organic",
        "case_study_a2_calm_synthetic",
        "case_study_b_iso_sad_to_happy",
    )

    tables: dict[str, pd.DataFrame] = {}
    for name in table_names:
        csv_path = EVAL_TABLE_DIR / f"{name}.csv"
        if csv_path.exists():
            tables[name] = pd.read_csv(csv_path)

    figures: dict[str, Path] = {}
    if EVAL_FIG_DIR.exists():
        for png_path in sorted(EVAL_FIG_DIR.glob("*.png")):
            figures[png_path.stem] = png_path

    return {
        "summary_ablation1": summary_ab1,
        "summary_backbone": summary_bb,
        "tables": tables,
        "figures": figures,
    }
