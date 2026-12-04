from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

SIDE_KEY = "dt_side"  # [N, K] int32, 0 +x, 1 -x, 2 +y, 3 -y
ACTIVE_KEY = "dt_active"
OFFSET_KEY = "dt_offset"
LOG_NAMES = ("dt_shift_m", "dt_active_share", "dt_other_share")
_UNIT = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))


@dataclasses.dataclass(frozen=True)
class DetourTargetConfig:
    """Settings of the reward target that moves the reference torso round the obstacles."""

    speed_mps: float = 0.5
    radius_m: float = 0.45  # footprint radius round the pelvis
    margin_m: float = 0.05
    window_s: float = 3.0
    stride: int = 5
    sides: str = "both"  # both, cheap
    gate_m: float | None = None  # None = off

    def __post_init__(self) -> None:
        if not (self.speed_mps > 0 and self.radius_m >= 0 and self.margin_m >= 0 and self.window_s > 0 and int(self.stride) >= 1):
            raise ValueError("tracker.detour_target: speed_mps > 0, radius_m >= 0, margin_m >= 0, window_s > 0, stride >= 1")
        if self.gate_m is not None and not float(self.gate_m) > 0:
            raise ValueError("tracker.detour_target.gate_m: None (off) or > 0")
        if self.sides not in ("both", "cheap"):
            raise ValueError(f"tracker.detour_target.sides must be 'both' or 'cheap', got {self.sides!r}")


def detour_target_config(value: Mapping[str, Any] | None) -> DetourTargetConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(DetourTargetConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.detour_target settings {sorted(unknown)}")
    return DetourTargetConfig(**raw)


def window_frames(cfg: DetourTargetConfig, fps: float, time: jax.Array, first: jax.Array, last: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the window's frames [N, M] and their times from now [N, M] in seconds."""
    stride = int(cfg.stride)
    half = max(int(round(float(cfg.window_s) * float(fps) / stride)), 1)
    base = time - jnp.mod(time, stride)
    frames = base[:, None] + jnp.arange(-half, half + 2, dtype=jnp.int32)[None, :] * stride
    lag = (frames - time[:, None]).astype(jnp.float32) / float(fps)
    return jnp.clip(frames, first[:, None], last[:, None]), lag


def initial_state(num_envs: int, slots: int) -> Dict[str, jax.Array]:
    return {SIDE_KEY: jnp.zeros((num_envs, slots), jnp.int32), ACTIVE_KEY: jnp.zeros((num_envs, slots), bool),
            OFFSET_KEY: jnp.zeros((num_envs, 2, 2), jnp.float32)}


def shifts(cfg: DetourTargetConfig, path_xy: jax.Array, lag_s: jax.Array, centres: jax.Array, halves: jax.Array, placed: jax.Array,
           side: jax.Array, active: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return the two candidate shifts [N, 2, 2], the box sides and the entered flags [N, K]."""
    grown = halves + float(cfg.radius_m) + float(cfg.margin_m)
    rel = path_xy[:, :, None, :] - centres[:, None, :, :]
    inside = jnp.all(jnp.abs(rel) < grown[:, None], axis=-1) & placed[:, None, :]
    g = grown[:, None]
    face = jnp.stack([g[..., 0] - rel[..., 0], g[..., 0] + rel[..., 0], g[..., 1] - rel[..., 1], g[..., 1] + rel[..., 1]], axis=-1)
    face = jnp.where(inside[..., None], face, 0.0)
    entered = jnp.any(inside, axis=1)
    worst = jnp.max(face, axis=1)
    step = jnp.abs(path_xy[:, 1:] - path_xy[:, :-1])
    near = (inside[:, 1:] | inside[:, :-1]).astype(step.dtype)
    walk_x = jnp.sum(step[:, :, None, 0] * near, axis=1)
    walk_y = jnp.sum(step[:, :, None, 1] * near, axis=1)
    across_y = jnp.where(worst[..., 2] <= worst[..., 3], 2, 3)
    across_x = jnp.where(worst[..., 0] <= worst[..., 1], 0, 1)
    walks = (walk_x + walk_y) > 1e-3
    cheapest = jnp.where(walks, jnp.where(walk_x >= walk_y, across_y, across_x), jnp.argmin(worst, axis=-1)).astype(jnp.int32)
    keep = entered & active
    new_side = jnp.where(keep, side, cheapest)
    ramp = float(cfg.speed_mps) * jnp.abs(jnp.broadcast_to(lag_s, path_xy.shape[:2]))[..., None]
    units = jnp.asarray(_UNIT, jnp.float32)
    out = []
    for flip in (0, 1):
        d = jnp.bitwise_xor(new_side, flip)
        need = jnp.take_along_axis(face, jnp.broadcast_to(d[:, None, :, None], face.shape[:3] + (1,)), axis=-1)[..., 0]
        need = jnp.max(jnp.where(inside, need - ramp, 0.0), axis=1)
        vec = jnp.maximum(need, 0.0)[..., None] * units[d]
        out.append(jnp.max(jnp.maximum(vec, 0.0), axis=1) - jnp.max(jnp.maximum(-vec, 0.0), axis=1))
    return jnp.stack(out, axis=1), new_side, entered


def pick(cfg: DetourTargetConfig, robot_xy: jax.Array, ref_xy: jax.Array, candidates: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return the chosen candidate index [N], its gated shift [N, 2] and the gate scale [N]."""
    if cfg.sides == "cheap":
        index = jnp.zeros(robot_xy.shape[:1], jnp.int32)
    else:
        gap = robot_xy[:, None, :] - (ref_xy[:, None, :] + candidates)
        index = jnp.argmin(jnp.sum(gap * gap, axis=-1), axis=-1).astype(jnp.int32)
    shift = jnp.take_along_axis(candidates, index[:, None, None].repeat(2, axis=-1), axis=1)[:, 0]
    scale = jnp.ones(robot_xy.shape[:1], shift.dtype)
    if cfg.gate_m is not None:
        size = jnp.sqrt(jnp.sum(shift * shift, axis=-1))
        away = jnp.sqrt(jnp.sum(jnp.square(robot_xy - ref_xy), axis=-1))
        scale = jnp.clip(1.0 - (away - size - float(cfg.gate_m)) / float(cfg.gate_m), 0.0, 1.0)
    return index, shift * scale[:, None], scale
