"""Mathematical transformations and domain-specific reliability helpers for Phase 14B–14C."""

from __future__ import annotations

import numpy as np


def safe_logit(p: np.ndarray | float, eps: float = 1e-4) -> np.ndarray | float:
    """Numerically stable logit on [0, 1] probabilities with configurable boundary clipping."""
    clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def shannon_entropy_binary(p: np.ndarray | float, eps: float = 1e-12) -> np.ndarray | float:
    """Binary Shannon entropy in nats (0 to ln 2) quantifying occupancy uncertainty."""
    pc = np.clip(p, eps, 1.0 - eps)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def diel_suitability_bonus(guild: str, time_of_day: str) -> float:
    """Prior ecological activity alignment between species guild and diel window."""
    g = str(guild).strip().lower()
    t = str(time_of_day).strip().lower()
    if g == "nocturnal_mammal":
        return 1.0 if t == "night" else (0.5 if t == "dawn" else 0.2)
    if g in {"canopy_bird", "understory_bird"}:
        return 1.0 if t == "dawn" else (0.6 if t == "night" else 0.45)
    if g == "amphibian":
        return 1.0 if t == "night" else 0.65
    if g == "ground_mammal":
        return 0.85
    return 0.5
