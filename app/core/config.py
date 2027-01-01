"""MoodFlow configuration: paths, domain constants, visual palettes, and scenarios.

All file paths are resolved relative to the repository root so MoodFlow runs
identically regardless of the working directory used to launch Streamlit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# ==============================================================================
#  APPLICATION BRANDING
# ==============================================================================

APP_NAME: str = "MoodFlow"
APP_TAGLINE: str = (
    "Explainable Dual-Engine Fuzzy Music Recommender & Iso-Principle Mood Transition"
)
EXPORT_PLAYLIST_FILENAME: str = "moodflow_playlist.csv"

# ==============================================================================
#  REPOSITORY & ARTIFACT PATHS
# ==============================================================================

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
FIS_DIR: Path = ARTIFACTS_DIR / "fis"
SCALERS_DIR: Path = ARTIFACTS_DIR / "scalers"
EVAL_DIR: Path = ARTIFACTS_DIR / "evaluation"
EVAL_TABLE_DIR: Path = EVAL_DIR / "tables"
EVAL_FIG_DIR: Path = EVAL_DIR / "figures"
PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"

CATALOG_PATH: Path = FIS_DIR / "catalog_fuzzy_profiles.csv"
FIS_CONFIG_PATH: Path = FIS_DIR / "fis_config.json"
PREPROC_META_PATH: Path = SCALERS_DIR / "preprocessing_metadata.json"
TRAIN_PROCESSED_PATH: Path = PROCESSED_DIR / "train_preprocessed.csv"
TEST_PROCESSED_PATH: Path = PROCESSED_DIR / "test_preprocessed.csv"

# ==============================================================================
#  DOMAIN & NUMERICAL CONSTANTS
# ==============================================================================

EPS: float = 1e-6

# Canonical 4D mood vector ordering across notebooks, exported artifacts, and UI
MOOD_ORDER: tuple[str, ...] = ("happy", "energetic", "calm", "sad")
MOOD_DISPLAY_NAMES: dict[str, str] = {
    "happy": "Happy",
    "energetic": "Energetic",
    "calm": "Calm",
    "sad": "Sad",
}
MOOD_DESCRIPTIONS: dict[str, str] = {
    "happy": "Upbeat, bright, high-valence positive energy",
    "energetic": "High-arousal, driving, intense rhythm or timbre",
    "calm": "Low-arousal, acoustic, serene, restful atmosphere",
    "sad": "Low-valence, melancholic, reflective emotional tone",
}

MOOD_INPUT_FEATURES: tuple[str, ...] = (
    "valence",
    "arousal",
    "acousticness",
    "danceability",
)
TEXTURE_INPUT_FEATURES: tuple[str, ...] = (
    "acousticness",
    "instrumentalness",
    "liveness",
)

# Output Mamdani membership definitions (aligned with Notebook 03 & Abstraction Doc)
# Used exclusively for optional live Sugeno vs. Mamdani comparison in Inspector.
MOOD_OUT_MAMDANI: dict[str, tuple[str, tuple[float, ...]]] = {
    "low": ("trap", (0.0, 0.0, 0.20, 0.45)),
    "medium": ("tri", (0.25, 0.50, 0.75)),
    "high": ("trap", (0.55, 0.80, 1.0, 1.0)),
}
TEXTURE_OUT_MAMDANI: dict[str, tuple[str, tuple[float, ...]]] = {
    "very_organic": ("trap", (0.0, 0.0, 0.10, 0.25)),
    "organic": ("tri", (0.10, 0.30, 0.50)),
    "hybrid": ("tri", (0.30, 0.50, 0.70)),
    "synthetic": ("tri", (0.50, 0.70, 0.90)),
    "very_synthetic": ("trap", (0.75, 0.90, 1.0, 1.0)),
}

# Recommender defaults (empirically validated in Ablation 3)
DEFAULT_TOP_K: int = 10
DEFAULT_GAMMA: float = 0.75
DEFAULT_ETA: float = 0.15

# ==============================================================================
#  MINIMALIST VISUAL PALETTE
# ==============================================================================

MOOD_COLORS: dict[str, str] = {
    "happy": "#F59E0B",      # Warm amber
    "energetic": "#EF4444",  # Coral red
    "calm": "#38BDF8",       # Serene sky blue
    "sad": "#8B5CF6",        # Soft violet
}

MF_TERM_COLORS: dict[str, str] = {
    "low": "#38BDF8",
    "medium": "#F59E0B",
    "high": "#EF4444",
}

TEXTURE_BANDS: tuple[tuple[float, str, str], ...] = (
    (0.20, "Very Organic", "#10B981"),
    (0.40, "Organic", "#34D399"),
    (0.60, "Hybrid", "#94A3B8"),
    (0.80, "Synthetic", "#F472B6"),
    (1.01, "Very Synthetic", "#EC4899"),
)

# ==============================================================================
#  MODE-SCOPED STARTING SCENARIOS (CLEAN FLOW BY DOORWAY)
# ==============================================================================

MODE_STATIC: str = "Static Mood"
MODE_TRANSITION: str = "Mood Transition"
CUSTOM_SCENARIO: str = "Custom"

MODE_DESCRIPTIONS: dict[str, str] = {
    MODE_STATIC: "Match tracks closely to a single emotional blend and optional sound texture.",
    MODE_TRANSITION: "Guide listening gradually from a starting mood to a target mood via the Iso-Principle.",
}

SCENARIOS_BY_MODE: dict[str, dict[str, dict[str, Any]]] = {
    MODE_STATIC: {
        "Upbeat Blend": {
            "description": "Bright Happy and Energetic blend with balanced natural texture.",
            "start_mood": {"happy": 0.85, "energetic": 0.50, "calm": 0.0, "sad": 0.0},
            "target_mood": {"happy": 0.85, "energetic": 0.50, "calm": 0.0, "sad": 0.0},
            "use_texture": False,
            "texture_mode": "Constant",
            "t_start": 0.50,
            "t_target": 0.50,
            "gamma": 0.75,
            "pacing": "Linear",
            "eta": 0.15,
            "n_tracks": 10,
        },
        "Calm Acoustic (Organic)": {
            "description": "Case Study A1: unplugged, acoustic calm tracks (T = 0.10).",
            "start_mood": {"happy": 0.0, "energetic": 0.0, "calm": 1.0, "sad": 0.0},
            "target_mood": {"happy": 0.0, "energetic": 0.0, "calm": 1.0, "sad": 0.0},
            "use_texture": True,
            "texture_mode": "Constant",
            "t_start": 0.10,
            "t_target": 0.10,
            "gamma": 0.75,
            "pacing": "Linear",
            "eta": 0.15,
            "n_tracks": 10,
        },
        "Calm Ambient (Synthetic)": {
            "description": "Case Study A2: atmospheric electronic calm soundscapes (T = 0.85).",
            "start_mood": {"happy": 0.0, "energetic": 0.0, "calm": 1.0, "sad": 0.0},
            "target_mood": {"happy": 0.0, "energetic": 0.0, "calm": 1.0, "sad": 0.0},
            "use_texture": True,
            "texture_mode": "Constant",
            "t_start": 0.85,
            "t_target": 0.85,
            "gamma": 0.75,
            "pacing": "Linear",
            "eta": 0.15,
            "n_tracks": 10,
        },
    },
    MODE_TRANSITION: {
        "Gentle Uplift (Sad to Happy)": {
            "description": "Case Study B: stepwise emotional uplift validating low mood before brightening.",
            "start_mood": {"happy": 0.0, "energetic": 0.0, "calm": 0.0, "sad": 1.0},
            "target_mood": {"happy": 1.0, "energetic": 0.0, "calm": 0.0, "sad": 0.0},
            "use_texture": False,
            "texture_mode": "Constant",
            "t_start": 0.50,
            "t_target": 0.50,
            "gamma": 0.75,
            "pacing": "Linear",
            "eta": 0.15,
            "n_tracks": 10,
        },
        "Evening Wind-Down (Energetic to Calm)": {
            "description": "Smooth cosine easing from high-energy synthetic tracks to calm organic acoustics.",
            "start_mood": {"happy": 0.0, "energetic": 1.0, "calm": 0.0, "sad": 0.0},
            "target_mood": {"happy": 0.0, "energetic": 0.0, "calm": 1.0, "sad": 0.0},
            "use_texture": True,
            "texture_mode": "Transition",
            "t_start": 0.75,
            "t_target": 0.15,
            "gamma": 0.75,
            "pacing": "Cosine Easing",
            "eta": 0.15,
            "n_tracks": 10,
        },
        "Restful Reset (Sad to Calm)": {
            "description": "Soft transition from reflective melancholy into peaceful acoustic stillness.",
            "start_mood": {"happy": 0.0, "energetic": 0.0, "calm": 0.0, "sad": 1.0},
            "target_mood": {"happy": 0.0, "energetic": 0.0, "calm": 1.0, "sad": 0.0},
            "use_texture": True,
            "texture_mode": "Constant",
            "t_start": 0.20,
            "t_target": 0.20,
            "gamma": 0.75,
            "pacing": "Cosine Easing",
            "eta": 0.15,
            "n_tracks": 10,
        },
    },
}
