from __future__ import annotations

from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.tracking import terms as terms_module

STEP_METRIC = "motion/drift_xy"
STEP_METRIC_YAW = "motion/drift_yaw_deg"
STEP_METRIC_ALONG = "motion/drift_along"  # m, + ahead of the reference
STEP_METRIC_CROSS = "motion/drift_cross"  # m, + left of the reference
STEP_METRICS = (STEP_METRIC, STEP_METRIC_YAW, STEP_METRIC_ALONG, STEP_METRIC_CROSS)
FINAL, MEAN, RATE = "t_drift_final", "t_drift_mean", "t_drift_rate"
YAW_FINAL, YAW_MEAN = "t_yaw_drift_final", "t_yaw_drift_mean"
LOG_NAMES = (FINAL, MEAN, RATE, YAW_FINAL, YAW_MEAN)
RATE_SECONDS = 10.0  # the drift rate is in metres per this many seconds
SUM_KEY = "t_drift_sum"
YAW_SUM_KEY = "t_yaw_drift_sum"
STEPS_KEY = "t_drift_steps"
END_EMA_KEY = "t_drift_end_ema"
TIME_EMA_KEY = "t_drift_time_ema"
NO_DRIFT_TERM = "motion_no_drift_exp"


def xy_drift(reference_pos: jax.Array, robot_pos: jax.Array) -> jax.Array:
    diff = reference_pos[..., :2] - robot_pos[..., :2]
    return jnp.sqrt(jnp.sum(diff * diff, axis=-1))


def yaw_drift(reference_quat: jax.Array, robot_quat: jax.Array) -> jax.Array:
    """Return the absolute heading difference in radians, wrapped to [0, pi]. Shape [N]."""
    return jnp.abs(terms_module.wrap_to_pi(terms_module.lateral_heading(robot_quat) - terms_module.lateral_heading(reference_quat)))


def step_metrics(view: Any) -> Dict[str, jax.Array]:
    heading = terms_module.lateral_heading(view.reference.ref_quat)
    offset = view.robot_ref_pos[..., :2] - view.reference.ref_pos[..., :2]
    return {
        STEP_METRIC: xy_drift(view.reference.ref_pos, view.robot_ref_pos),
        STEP_METRIC_YAW: jnp.degrees(yaw_drift(view.reference.ref_quat, view.robot_ref_quat)),
        STEP_METRIC_ALONG: offset[..., 0] * jnp.cos(heading) + offset[..., 1] * jnp.sin(heading),
        STEP_METRIC_CROSS: -offset[..., 0] * jnp.sin(heading) + offset[..., 1] * jnp.cos(heading),
    }


def no_drift_exp(view: Any, sigma_xy: float, sigma_yaw: float) -> jax.Array:
    """Return exp(-d_xy^2 / sigma_xy^2) * exp(-d_yaw^2 / sigma_yaw^2) in [0, 1], with m and rad."""
    d_xy = xy_drift(view.reference.ref_pos, view.robot_ref_pos)
    d_yaw = yaw_drift(view.reference.ref_quat, view.robot_ref_quat)
    return jnp.exp(-(d_xy * d_xy) / sigma_xy**2) * jnp.exp(-(d_yaw * d_yaw) / sigma_yaw**2)


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {
        SUM_KEY: jnp.zeros((num_envs,)),
        YAW_SUM_KEY: jnp.zeros((num_envs,)),
        STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        END_EMA_KEY: jnp.zeros(()),
        TIME_EMA_KEY: jnp.zeros(()),
    }


def _ema(old: jax.Array, values: jax.Array, mask: jax.Array, episodes: float) -> jax.Array:
    """Move old towards the mean of values over mask by min(n / episodes, 1)."""
    count = jnp.sum(mask).astype(jnp.float32)
    weight = jnp.minimum(count / episodes, 1.0)
    mean = jnp.sum(jnp.where(mask, values, 0.0)) / jnp.maximum(count, 1.0)
    return jnp.where(count > 0, old * (1.0 - weight) + weight * mean, old)


def episode_update(internal_state: Dict[str, Any], drift: jax.Array, yaw_deg: jax.Array, done: jax.Array, clip_end: jax.Array, dt: float,
                   log_prefix: str, episodes: float) -> Dict[str, Any]:
    """Update the drift statistics of one step. Call it before the finished environments reset."""
    internal_state = dict(internal_state)
    total = internal_state[SUM_KEY] + drift
    yaw_total = internal_state[YAW_SUM_KEY] + yaw_deg
    steps = internal_state[STEPS_KEY] + 1
    count = steps.astype(jnp.float32)
    key = {name: f"{log_prefix}{name}" for name in LOG_NAMES}
    internal_state[key[FINAL]] = _ema(internal_state[key[FINAL]], drift, done & clip_end, episodes)
    internal_state[key[MEAN]] = _ema(internal_state[key[MEAN]], total / count, done, episodes)
    internal_state[key[YAW_FINAL]] = _ema(internal_state[key[YAW_FINAL]], yaw_deg, done & clip_end, episodes)
    internal_state[key[YAW_MEAN]] = _ema(internal_state[key[YAW_MEAN]], yaw_total / count, done, episodes)
    end_ema = _ema(internal_state[END_EMA_KEY], drift, done, episodes)
    time_ema = _ema(internal_state[TIME_EMA_KEY], count * dt, done, episodes)
    internal_state[END_EMA_KEY], internal_state[TIME_EMA_KEY] = end_ema, time_ema
    internal_state[key[RATE]] = jnp.where(time_ema > 0, RATE_SECONDS * end_ema / jnp.maximum(time_ema, 1e-6), 0.0)
    internal_state[SUM_KEY] = jnp.where(done, 0.0, total)
    internal_state[YAW_SUM_KEY] = jnp.where(done, 0.0, yaw_total)
    internal_state[STEPS_KEY] = jnp.where(done, 0, steps)
    return internal_state


def _stats(values: np.ndarray, unit: str = "m") -> Dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"episodes": 0}
    return {"episodes": int(values.size), f"mean_{unit}": float(values.mean()), f"p50_{unit}": float(np.median(values)),
            f"p90_{unit}": float(np.percentile(values, 90))}


def first_episode_drift(drift: np.ndarray, done: np.ndarray, clip_end: np.ndarray, dt: float, bin_s: float = 0.5,
                        yaw_deg: np.ndarray | None = None, along: np.ndarray | None = None, cross: np.ndarray | None = None) -> Dict[str, Any]:
    drift = np.asarray(drift, dtype=np.float64)
    done = np.asarray(done, dtype=bool)
    clip_end = np.asarray(clip_end, dtype=bool)
    steps, num_envs = drift.shape
    worlds = np.arange(num_envs)
    completed = done.any(axis=0)
    last = np.where(completed, np.argmax(done, axis=0), steps - 1)
    reached = completed & clip_end[last, worlds]
    alive = np.arange(steps)[:, None] <= last[None, :]
    length = last + 1
    duration = length * float(dt)
    end = drift[last, worlds]
    mean = np.sum(np.where(alive, drift, 0.0), axis=0) / length
    rate = float(RATE_SECONDS * end[completed].sum() / duration[completed].sum()) if completed.any() else float("nan")
    per_bin = max(int(round(bin_s / dt)), 1)

    def curve(mask: np.ndarray) -> Dict[str, list]:
        times, means, yaws, alongs, crosses, counts = [], [], [], [], [], []
        for start in range(0, steps, per_bin):
            cell = alive[start : start + per_bin] & mask[None, :]
            if not cell[0].any():
                break
            times.append(round(start * float(dt), 4))
            means.append(float(np.sum(np.where(cell, drift[start : start + per_bin], 0.0)) / cell.sum()))
            for values, into in ((yaw_deg, yaws), (along, alongs), (None if cross is None else np.abs(cross), crosses)):
                if values is not None:
                    into.append(float(np.sum(np.where(cell, np.asarray(values, dtype=np.float64)[start : start + per_bin], 0.0)) / cell.sum()))
            counts.append(int(cell[0].sum()))
        out = {"t_s": times, "drift_m": means, "worlds": counts}
        for key, values, into in (("yaw_deg", yaw_deg, yaws), ("along_m", along, alongs), ("cross_abs_m", cross, crosses)):
            if values is not None:
                out[key] = into
        return out

    result = {
        "worlds": int(num_envs),
        "finished": int(completed.sum()),
        "clip_end": int(reached.sum()),
        "final": _stats(end[reached]),
        "end": _stats(end[completed]),
        "mean": _stats(mean[completed]),
        "rate_m_per_10s": rate,
        "mean_duration_s": float(duration[completed].mean()) if completed.any() else float("nan"),
    }
    if yaw_deg is not None:
        yaw = np.asarray(yaw_deg, dtype=np.float64)
        yaw_end = yaw[last, worlds]
        yaw_mean = np.sum(np.where(alive, yaw, 0.0), axis=0) / length
        result.update({"yaw_final": _stats(yaw_end[reached], "deg"), "yaw_end": _stats(yaw_end[completed], "deg"), "yaw_mean": _stats(yaw_mean[completed], "deg")})
    for key, values in (("along", along), ("cross_abs", None if cross is None else np.abs(cross))):
        if values is not None:
            values = np.asarray(values, dtype=np.float64)
            result[f"{key}_mean"] = _stats((np.sum(np.where(alive, values, 0.0), axis=0) / length)[completed])
            result[f"{key}_final"] = _stats(values[last, worlds][reached])
    result.update({"bin_s": float(bin_s), "curve_all": curve(np.ones(num_envs, dtype=bool)), "curve_clip_end": curve(reached)})
    return result
