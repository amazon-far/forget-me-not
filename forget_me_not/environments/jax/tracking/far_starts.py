from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

CONFIG_KEY = "far_start"
SHIFT_KEY = "far_starts_shift"  # [N] int32, frames still to jump
HOLD_KEY = "far_starts_hold"  # [N] bool, True until the first command step
JUMP_KEY = "far_starts_jump"
GAP_KEY = "far_starts_gap_m"
ARMED_KEY = "far_starts_lane_armed"
STREAM = 6311


@dataclasses.dataclass(frozen=True)
class FarStartConfig:
    """Settings of the training episodes that start behind the reference on its own path."""

    share: float = 0.3
    min_m: float = 2.0  # start gap, uniform in [min_m, max_m]
    max_m: float = 5.0
    step_s: float = 0.5  # search step along the reference path
    horizon_s: float = 24.0
    tail_s: float = 20.0  # motion time left after the jump

    def __post_init__(self) -> None:
        if not 0.0 < self.share <= 1.0:
            raise ValueError("tracker.far_start.share: in (0, 1]")
        if not 0.0 < self.min_m <= self.max_m:
            raise ValueError("tracker.far_start: 0 < min_m <= max_m")
        if self.step_s <= 0.0 or self.horizon_s < self.step_s or self.tail_s < 0.0:
            raise ValueError("tracker.far_start: step_s > 0, horizon_s >= step_s, tail_s >= 0")


def far_start_config(value: Mapping[str, Any] | None) -> FarStartConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(FarStartConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.far_start settings {sorted(unknown)}")
    return FarStartConfig(**{k: float(v) for k, v in raw.items()})


def offsets(cfg: FarStartConfig, fps: float) -> jax.Array:
    step = max(int(round(cfg.step_s * fps)), 1)
    count = max(int(round(cfg.horizon_s / cfg.step_s)), 1)
    return (jnp.arange(count, dtype=jnp.int32) + 1) * step


def draw(cfg: FarStartConfig, key: jax.Array, pelvis_xy: Callable[[jax.Array], jax.Array], time: jax.Array, last: jax.Array, fps: float
         ) -> Tuple[jax.Array, jax.Array]:
    """Return the shift [N] int32 and the gap [N] (m) of the new episodes, 0 for a plain episode."""
    n = int(time.shape[0])
    off = offsets(cfg, fps)
    frame = time[:, None] + off[None, :]
    ok = frame <= (last - int(round(cfg.tail_s * fps)))[:, None]
    here = pelvis_xy(time[:, None])[:, 0]
    there = pelvis_xy(jnp.minimum(frame, last[:, None]))
    dist = jnp.sqrt(jnp.sum(jnp.square(there - here[:, None, :]), axis=-1))
    target_key, share_key = jax.random.split(key)
    target = cfg.min_m + jax.random.uniform(target_key, (n,)) * (cfg.max_m - cfg.min_m)
    reach = ok & (dist >= target[:, None])
    has = jnp.any(reach, axis=1)
    first = jnp.argmax(reach, axis=1)
    masked = jnp.where(ok, dist, -1.0)
    best = jnp.argmax(masked, axis=1)
    best_ok = jnp.max(masked, axis=1) >= cfg.min_m
    pick = jnp.where(has, first, best)
    use = (jax.random.uniform(share_key, (n,)) < cfg.share) & (has | best_ok)
    shift = jnp.where(use, off[pick], 0).astype(jnp.int32)
    gap = jnp.where(use, jnp.take_along_axis(dist, pick[:, None], axis=1)[:, 0], 0.0).astype(jnp.float32)
    return shift, gap


def reset_state(shift: jax.Array, gap: jax.Array) -> Dict[str, jax.Array]:
    return {SHIFT_KEY: shift, HOLD_KEY: jnp.ones(shift.shape, bool), JUMP_KEY: jnp.zeros_like(shift), GAP_KEY: gap}


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return reset_state(jnp.zeros((num_envs,), jnp.int32), jnp.zeros((num_envs,), jnp.float32))


def jump(internal_state: Mapping[str, Any], time: jax.Array) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Return the frame with a pending jump added and the keys after it."""
    hold, shift = internal_state[HOLD_KEY], internal_state[SHIFT_KEY]
    now = jnp.where(hold, 0, shift).astype(shift.dtype)
    return time + now.astype(time.dtype), {SHIFT_KEY: jnp.where(hold, shift, 0).astype(shift.dtype), HOLD_KEY: jnp.zeros_like(hold), JUMP_KEY: now}


def lane_armed_at_reset(gap: jax.Array) -> jax.Array:
    return gap <= 0.0


def jump_pending(internal_state: Mapping[str, Any]) -> jax.Array:
    return internal_state[SHIFT_KEY] > 0


def lane_log_values(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    far = internal_state[GAP_KEY] > 0.0
    armed = internal_state[ARMED_KEY]
    return {"far_starts_excused_share": jnp.mean((~armed).astype(jnp.float32)), "far_starts_reached_share": jnp.mean((far & armed).astype(jnp.float32))}


def log_values(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    far = internal_state[GAP_KEY] > 0.0
    count = jnp.sum(far.astype(jnp.float32))
    return {"far_starts_share": jnp.mean(far.astype(jnp.float32)), "far_starts_gap_m": jnp.sum(internal_state[GAP_KEY]) / jnp.maximum(count, 1.0)}
