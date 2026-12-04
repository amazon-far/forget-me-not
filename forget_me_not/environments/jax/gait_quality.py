from __future__ import annotations

import math
from typing import Dict

import jax
import jax.numpy as jnp

GAIT_QUALITY_TAG = "gait_quality"
PARTS = ("q", "speed", "flight", "rhythm", "clear", "up")
GQ_PARTS_KEY = "pickup_gq_parts"
GQ_MASK_KEY = "pickup_gq_mask"
TOLD_WALK_M_S = 0.1  # walking above this command speed
GAIT_SCORE_TAG = "gait_score"
GS_SUM_KEY = "pickup_gs_sum"
GS_COUNT_KEY = "pickup_gs_count"


def gauss_excess(excess: jax.Array, sigma: float) -> jax.Array:
    e = jnp.maximum(excess, 0.0) / max(float(sigma), 1e-6)
    return jnp.exp(-e * e)


def speed_factor(speed: jax.Array, told: jax.Array, lo: float, hi: float, slack: float, sigma: float) -> jax.Array:
    over = speed - (hi * told + slack)
    under = lo * told - speed
    f = gauss_excess(over, sigma) * gauss_excess(under, sigma)
    return jnp.where(told > TOLD_WALK_M_S, f, 1.0)


def flight_factor(feet_over: jax.Array, h0: float, sigma: float) -> jax.Array:
    return gauss_excess(jnp.min(feet_over, axis=-1) - h0, sigma)


def rhythm_factor(feet_phase_raw: jax.Array, floor: float) -> jax.Array:
    return floor + (1.0 - floor) * jnp.clip(feet_phase_raw, 0.0, 1.0)


def clear_factor(feet_over: jax.Array, expected: jax.Array, share: float, sigma: float) -> jax.Array:
    """Return less than 1 where the swing foot is below share times its expected height."""
    swing_left = expected[:, 0] >= expected[:, 1]
    e = jnp.where(swing_left, expected[:, 0], expected[:, 1])
    h = jnp.where(swing_left, feet_over[:, 0], feet_over[:, 1])
    return gauss_excess(share * e - h, sigma)


def tilt_deg_xyzw(quat_xyzw: jax.Array) -> jax.Array:
    x, y = quat_xyzw[:, 0], quat_xyzw[:, 1]
    return jnp.degrees(jnp.arccos(jnp.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))


def up_factor(tilt_deg: jax.Array, ok_deg: float, sigma_deg: float) -> jax.Array:
    return gauss_excess(tilt_deg - ok_deg, sigma_deg)


def quality(p, speed: jax.Array, told: jax.Array, feet_over: jax.Array, expected: jax.Array, feet_phase_raw: jax.Array,
            tilt_deg: jax.Array) -> jax.Array:
    """Return the gait quality and its five factors in the order of PARTS. Shape [N, len(PARTS)]."""
    f_speed = speed_factor(speed, told, p.gq_speed_lo, p.gq_speed_hi, p.gq_speed_slack, p.gq_speed_sigma)
    f_flight = flight_factor(feet_over, p.gq_flight_h0, p.gq_flight_sigma)
    f_rhythm = rhythm_factor(feet_phase_raw, p.gq_rhythm_floor)
    f_clear = clear_factor(feet_over, expected, p.gq_clear_share, p.gq_clear_sigma)
    f_up = up_factor(tilt_deg, p.gq_tilt_ok_deg, p.gq_tilt_sigma_deg)
    q = p.gq_floor + (1.0 - p.gq_floor) * f_speed * f_flight * f_rhythm * f_clear * f_up
    return jnp.stack([q, f_speed, f_flight, f_rhythm, f_clear, f_up], axis=-1)


def score_update(q_sum: jax.Array, count: jax.Array, q: jax.Array, walking: jax.Array):
    w = walking.astype(jnp.float32)
    return q_sum + w * q, count + w


def score_factor(q_sum: jax.Array, count: jax.Array, prior_steps: float, q_floor: float, floor: float) -> jax.Array:
    """Return the mean gait quality of the episode, padded by prior_steps of quality 1."""
    s = (q_sum + prior_steps) / (count + prior_steps)
    return floor + (1.0 - floor) * jnp.clip((s - q_floor) / max(1.0 - q_floor, 1e-6), 0.0, 1.0)


def log_terms(parts: jax.Array, mask: jax.Array) -> Dict[str, jax.Array]:
    out = {}
    for k, leg in enumerate(("out", "home")):
        m = mask[:, k].astype(jnp.float32)
        count = jnp.maximum(jnp.sum(m), 1.0)
        out[f"pickup_gq_share_{leg}"] = jnp.mean(m)
        for j, name in enumerate(PARTS):
            out[f"pickup_gq_{name}_{leg}"] = jnp.sum(m * parts[:, j]) / count
    return out


def check(p) -> None:
    if not 0.0 <= p.gq_floor < 1.0:
        raise ValueError(f"pickup: gq_floor must be in [0, 1), not {p.gq_floor!r}")
    if not 0.0 < p.gq_speed_lo <= 1.0 <= p.gq_speed_hi:
        raise ValueError("pickup: the gait-quality speed band needs 0 < gq_speed_lo <= 1 <= gq_speed_hi")
    for name in ("gq_speed_sigma", "gq_flight_sigma", "gq_clear_sigma", "gq_tilt_sigma_deg"):
        if getattr(p, name) <= 0.0:
            raise ValueError(f"pickup: {name} must be > 0")
    if not 0.0 <= p.gq_rhythm_floor <= 1.0 or not 0.0 <= p.gq_clear_share <= 1.0:
        raise ValueError("pickup: gq_rhythm_floor and gq_clear_share must be in [0, 1]")
    if not 0.0 <= p.gq_tilt_ok_deg < 90.0 or math.isnan(p.gq_tilt_ok_deg):
        raise ValueError("pickup: gq_tilt_ok_deg must be in [0, 90)")
    if not 0.0 <= p.gs_floor < 1.0 or p.gs_prior_steps <= 0.0:
        raise ValueError("pickup: gs_floor must be in [0, 1) and gs_prior_steps > 0")
