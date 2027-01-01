"""Semantic domain formatters mapping fuzzy mood & texture scores to readable labels."""

from __future__ import annotations

from typing import Sequence

from app.core.config import MOOD_COLORS, MOOD_DISPLAY_NAMES, MOOD_ORDER, TEXTURE_BANDS


def describe_texture(texture_index: float) -> tuple[str, str]:
    """Map a continuous Texture Music Index in [0, 1] to ``(semantic_label, hex_color)``."""
    val = float(texture_index)
    for upper_bound, label, color in TEXTURE_BANDS:
        if val < upper_bound:
            return label, color
    _, label, color = TEXTURE_BANDS[-1]
    return label, color


def dominant_mood_of(mu_vector: Sequence[float]) -> tuple[str, str, float, str]:
    """Return ``(mood_key, display_name, score, hex_color)`` for the strongest mood channel."""
    best_idx = max(range(len(MOOD_ORDER)), key=lambda idx: float(mu_vector[idx]))
    mood_key = MOOD_ORDER[best_idx]
    return (
        mood_key,
        MOOD_DISPLAY_NAMES[mood_key],
        float(mu_vector[best_idx]),
        MOOD_COLORS[mood_key],
    )


def format_mood_summary(mood_vec: Sequence[float], threshold: float = 0.05) -> str:
    """Format a compact human-readable label for a non-zero 4D mood vector."""
    pairs = [
        (MOOD_DISPLAY_NAMES[m], float(v))
        for m, v in zip(MOOD_ORDER, mood_vec)
        if float(v) >= threshold
    ]
    if not pairs:
        return "Unset"
    pairs.sort(key=lambda item: item[1], reverse=True)
    total = sum(v for _, v in pairs)
    if len(pairs) == 1:
        return pairs[0][0]
    top_two = pairs[:2]
    return " + ".join(f"{name} ({val / total:.0%})" for name, val in top_two)
