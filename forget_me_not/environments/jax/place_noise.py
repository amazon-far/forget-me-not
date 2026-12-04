"""Error model of the lidar-inertial odometry (LIO) that gives the actor the robot's pose."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping, Tuple

import jax
import jax.numpy as jnp

PLACE_KEY = "place_noise_key"
SALT = 4949
TERMS = ("motion_ref_pos_b", "motion_ref_ori_b")  # actor terms that get the error
GROUP = "actor_obs"
VALID_TERM = "lio_valid"  # 1 = the estimate is valid, 0 = in a gap
VALID_FUNC = f"forget_me_not.managers.observation.terms.tracker:{VALID_TERM}"

_S_PARAMS, _S_WANDER, _S_JITTER, _S_GAP, _S_EXC, _S_FORCED = 1, 2, 3, 4, 5, 6


@dataclasses.dataclass(frozen=True)
class PlaceNoiseConfig:
    """Error model of the pose estimate with wander, jitter, latency, gaps and excursions."""

    # Pairs are [lo, hi] ranges of a uniform draw
    wander_m: Tuple[float, float] = (0.03, 0.06)
    wander_tau_s: float = 20.0
    wander_deg: Tuple[float, float] = (0.2, 0.5)
    wander_deg_tau_s: float = 8.0
    wander_components: int = 4
    jitter_m: Tuple[float, float] = (0.003, 0.008)
    jitter_deg: Tuple[float, float] = (0.05, 0.2)
    hold_steps: int = 5  # time steps that one jitter value holds
    latency_steps: Tuple[int, int] = (0, 2)
    gap_per_min: Tuple[float, float] = (0.1, 0.5)
    gap_s: Tuple[float, float] = (1.0, 10.0)
    gap_drift_m_s: float = 0.01
    gap_drift_deg_s: float = 0.1
    gap_slots: int = 8  # most gaps per episode
    excursion_per_min: Tuple[float, float] = (1.0 / 60.0, 1.0 / 30.0)
    excursion_m: Tuple[float, float] = (0.10, 0.26)
    excursion_deg: Tuple[float, float] = (0.5, 3.5)
    excursion_s: Tuple[float, float] = (7.0, 15.0)
    excursion_slots: int = 2  # most excursions per episode
    excursion_ramp_s: Tuple[float, float] | None = None  # None = triangle, else ramp time
    horizon_s: float | None = None  # None = the episode time limit
    forced_gaps: Tuple[Tuple[float, float], ...] = ()


_PAIRS = ("wander_m", "wander_deg", "jitter_m", "jitter_deg", "gap_per_min", "gap_s", "excursion_per_min", "excursion_m", "excursion_deg",
          "excursion_s", "excursion_ramp_s")

PRESETS = {"refit1": {"excursion_per_min": [0.03, 0.15], "excursion_s": [10.0, 100.0], "excursion_m": [0.08, 0.26], "excursion_ramp_s": [2.0, 4.0],
                      "gap_drift_deg_s": 0.3}}


def place_noise_config(value: Mapping[str, Any] | None) -> PlaceNoiseConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(PlaceNoiseConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.place_noise settings {sorted(unknown)}")
    for name in _PAIRS:
        if name in raw and raw[name] is not None:
            pair = tuple(float(v) for v in raw[name])
            if len(pair) != 2 or not (0.0 <= pair[0] <= pair[1]) or not all(math.isfinite(v) for v in pair):
                raise ValueError(f"tracker.place_noise.{name} must be [lo, hi] with 0 <= lo <= hi, got {raw[name]!r}")
            raw[name] = pair
    if "latency_steps" in raw:
        lat = tuple(int(v) for v in raw["latency_steps"])
        if len(lat) != 2 or not 0 <= lat[0] <= lat[1]:
            raise ValueError(f"tracker.place_noise.latency_steps must be [lo, hi] whole steps, 0 <= lo <= hi, got {raw['latency_steps']!r}")
        raw["latency_steps"] = lat
    if "forced_gaps" in raw:
        gaps = tuple(tuple(float(v) for v in g) for g in (raw["forced_gaps"] or ()))
        if any(len(g) != 2 or g[0] < 0 or g[1] <= 0 for g in gaps):
            raise ValueError(f"tracker.place_noise.forced_gaps must be [[start_s, length_s], ...] with start >= 0 and length > 0, got {raw['forced_gaps']!r}")
        raw["forced_gaps"] = gaps
    cfg = PlaceNoiseConfig(**raw)
    if cfg.hold_steps < 1 or cfg.wander_components < 1 or cfg.gap_slots < 0 or cfg.excursion_slots < 0:
        raise ValueError(f"tracker.place_noise: hold_steps and wander_components must be >= 1, the slots >= 0, got {cfg}")
    if not (cfg.wander_tau_s > 0 and cfg.wander_deg_tau_s > 0 and cfg.gap_drift_m_s >= 0 and cfg.gap_drift_deg_s >= 0):
        raise ValueError(f"tracker.place_noise: the correlation times must be > 0 and the gap drifts >= 0, got {cfg}")
    return cfg


def episode_keys(key: jax.Array, num_envs: int) -> jax.Array:
    return jax.random.split(jax.random.fold_in(key, SALT), int(num_envs))


def initial(num_envs: int) -> jax.Array:
    return jnp.zeros((int(num_envs), 2), dtype=jnp.uint32)


def _uniform(key, pair, shape=()):
    lo, hi = float(pair[0]), float(pair[1])
    return lo + (hi - lo) * jax.random.uniform(key, shape)


def _one_world(cfg: PlaceNoiseConfig, key: jax.Array, step: jax.Array, dt: float, horizon_steps: int):
    t = step.astype(jnp.float32) * dt
    kp = jax.random.fold_in(key, _S_PARAMS)
    k = jax.random.split(kp, 8)
    w_m = _uniform(k[0], cfg.wander_m)
    w_r = jnp.deg2rad(_uniform(k[1], cfg.wander_deg))
    j_m = _uniform(k[2], cfg.jitter_m)
    j_r = jnp.deg2rad(_uniform(k[3], cfg.jitter_deg))
    lat = jax.random.randint(k[4], (), int(cfg.latency_steps[0]), int(cfg.latency_steps[1]) + 1)
    gap_rate = _uniform(k[5], cfg.gap_per_min)
    exc_rate = _uniform(k[6], cfg.excursion_per_min)
    K = int(cfg.wander_components)
    kw = jax.random.split(jax.random.fold_in(key, _S_WANDER), 3)
    taus = jnp.asarray([cfg.wander_tau_s, cfg.wander_tau_s, cfg.wander_deg_tau_s], jnp.float32)

    def sines(kk, tau):
        a, b = jax.random.split(kk)
        period = tau * jnp.exp(jax.random.uniform(a, (K,), minval=math.log(0.5), maxval=math.log(4.0)))
        phase = jax.random.uniform(b, (K,), minval=0.0, maxval=2 * math.pi)
        return jnp.sqrt(2.0 / K) * jnp.sum(jnp.sin(2 * math.pi * t / period + phase))

    wander = jnp.stack([sines(kw[i], taus[i]) for i in range(3)]) * jnp.stack([w_m, w_m, w_r])
    hold = step // int(cfg.hold_steps)
    z = jax.random.normal(jax.random.fold_in(jax.random.fold_in(key, _S_JITTER), hold), (3,))
    jitter = z * jnp.stack([j_m, j_m, j_r])
    error = wander + jitter
    horizon = jnp.float32(horizon_steps * dt)
    valid = jnp.float32(1.0)
    G = int(cfg.gap_slots)
    if G > 0:
        kg = jax.random.split(jax.random.fold_in(key, _S_GAP), 5)
        active = jax.random.uniform(kg[0], (G,)) < jnp.clip(gap_rate * horizon / 60.0 / G, 0.0, 1.0)
        start = jax.random.uniform(kg[1], (G,)) * horizon
        length = _uniform(kg[2], cfg.gap_s, (G,))
        rate = jax.random.normal(kg[3], (G, 3)) * jnp.asarray([cfg.gap_drift_m_s, cfg.gap_drift_m_s, math.radians(cfg.gap_drift_deg_s)], jnp.float32)
        inside = active & (t >= start) & (t < start + length)
        error = error + jnp.sum(jnp.where(inside[:, None], rate * (t - start)[:, None], 0.0), axis=0)
        valid = jnp.where(jnp.any(inside), 0.0, 1.0)
    if cfg.forced_gaps:
        fg = jnp.asarray(cfg.forced_gaps, jnp.float32)
        rate = jax.random.normal(jax.random.fold_in(key, _S_FORCED), (fg.shape[0], 3)) * jnp.asarray(
            [cfg.gap_drift_m_s, cfg.gap_drift_m_s, math.radians(cfg.gap_drift_deg_s)], jnp.float32)
        inside = (t >= fg[:, 0]) & (t < fg[:, 0] + fg[:, 1])
        error = error + jnp.sum(jnp.where(inside[:, None], rate * (t - fg[:, 0])[:, None], 0.0), axis=0)
        valid = jnp.where(jnp.any(inside), 0.0, valid)
    E = int(cfg.excursion_slots)
    if E > 0:
        ke = jax.random.split(jax.random.fold_in(key, _S_EXC), 6)
        active = jax.random.uniform(ke[0], (E,)) < jnp.clip(exc_rate * horizon / 60.0 / E, 0.0, 1.0)
        start = jax.random.uniform(ke[1], (E,)) * horizon
        length = _uniform(ke[2], cfg.excursion_s, (E,))
        size = _uniform(ke[3], cfg.excursion_m, (E,))
        heading = jax.random.uniform(ke[4], (E,), minval=0.0, maxval=2 * math.pi)
        yaw = jnp.deg2rad(_uniform(ke[5], cfg.excursion_deg, (E,))) * jnp.where(jax.random.uniform(jax.random.fold_in(ke[5], 1), (E,)) < 0.5, -1.0, 1.0)
        if cfg.excursion_ramp_s is None:
            phase = jnp.clip((t - start) / jnp.maximum(length, 1e-6), 0.0, 1.0)
            rise = 1.0 - jnp.abs(2.0 * phase - 1.0)
        else:
            r = jnp.minimum(_uniform(jax.random.fold_in(ke[2], 7), cfg.excursion_ramp_s, (E,)), 0.5 * length)
            u = t - start
            rise = jnp.clip(jnp.minimum(u, length - u) / jnp.maximum(r, 1e-6), 0.0, 1.0)
        shape = jnp.where(active, rise, 0.0) * ((t >= start) & (t < start + length))
        offset = jnp.stack([size * jnp.cos(heading), size * jnp.sin(heading), yaw], -1)
        error = error + jnp.sum(shape[:, None] * offset, axis=0)
    return error[:2], error[2], valid, lat


def errors(cfg: PlaceNoiseConfig, keys: jax.Array, steps: jax.Array, dt: float, horizon_steps: int):
    """Return shift [N, 2] in m, yaw [N] in rad, valid [N] and latency [N] in time steps."""
    fn = jax.vmap(lambda key, step: _one_world(cfg, key, step, float(dt), int(horizon_steps)))
    return fn(keys, steps.astype(jnp.int32))


def _yaw_quat(yaw: jax.Array) -> jax.Array:
    half = 0.5 * yaw
    zero = jnp.zeros_like(half)
    return jnp.stack([zero, zero, jnp.sin(half), jnp.cos(half)], -1)


def lio_pose(cfg: PlaceNoiseConfig, view: Any, internal_state: Mapping[str, Any], dt: float, horizon_steps: int):
    """Return the estimated torso pose as (position [N, 3], quaternion xyzw [N, 4], valid [N])."""
    from forget_me_not.environments.jax.tracking import rotations

    shift, yaw, valid, lat = errors(cfg, internal_state[PLACE_KEY], internal_state["episode_length"], dt, horizon_steps)
    delay = lat.astype(jnp.float32) * float(dt)
    # Latency moves the estimate back by the velocity times the delay
    back = view.robot_ref_lin_vel[:, :2] * delay[:, None]
    turn = yaw - view.robot_ref_ang_vel[:, 2] * delay
    pos = view.robot_ref_pos + jnp.concatenate([shift - back, jnp.zeros_like(shift[:, :1])], axis=-1)
    quat = rotations.normalize(rotations.quat_mul(_yaw_quat(turn), view.robot_ref_quat))
    return pos, quat, valid


def place_terms(cfg: PlaceNoiseConfig, view: Any, internal_state: Mapping[str, Any], dt: float, horizon_steps: int):
    """Return the reference position [N, 3] and rotation [N, 6] in the estimated torso frame."""
    from forget_me_not.environments.jax.tracking import rotations

    pos, quat, _ = lio_pose(cfg, view, internal_state, dt, horizon_steps)
    position, orientation = rotations.subtract_frame_transforms(pos, quat, view.reference.ref_pos, view.reference.ref_quat)
    return position, rotations.rot6d(orientation)


def valid_term(cfg: PlaceNoiseConfig, internal_state: Mapping[str, Any], dt: float, horizon_steps: int) -> jax.Array:
    _, _, valid, _ = errors(cfg, internal_state[PLACE_KEY], internal_state["episode_length"], dt, horizon_steps)
    return valid[:, None]
