from __future__ import annotations

from typing import Any

import numpy as np


def floor_of(control_cfg: Any) -> float:
    """Return the action scale floor of the config in rad per action unit, 0.0 when off."""
    value = getattr(control_cfg, "action_scale_floor", 0.0)
    return float(value or 0.0)


def apply_floor(scales: np.ndarray, p_gains: np.ndarray, floor: float) -> np.ndarray:
    if not floor:
        return scales
    if floor < 0.0:
        raise ValueError(f"action_scale_floor must be >= 0, got {floor}")
    scales = np.asarray(scales)
    return np.where(np.asarray(p_gains) == 0.0, scales, np.maximum(scales, np.asarray(floor, dtype=scales.dtype))).astype(scales.dtype)
