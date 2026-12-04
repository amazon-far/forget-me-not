"""Termination terms that copy the safety stops of the real robot."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from holosoma import robot_profile

TORQUE_TERM = "watchdog_torque"
LIMIT_TERM = "watchdog_joint_limit"
SPEED_TERM = "watchdog_joint_speed"
TILT_TERM = "watchdog_tilt"
TERMS: Tuple[str, ...] = (TORQUE_TERM, LIMIT_TERM, SPEED_TERM, TILT_TERM)
# Terms that count for how many time steps in a row a joint is over its limit
COUNTED: Tuple[str, ...] = (TORQUE_TERM, LIMIT_TERM, SPEED_TERM)
STEPS_KEYS: Dict[str, str] = {TORQUE_TERM: "watchdog_torque_steps", LIMIT_TERM: "watchdog_limit_steps", SPEED_TERM: "watchdog_speed_steps"}
def _safety(key: str) -> float:
    return float(robot_profile.value(f"safety.{key}"))


DEFAULTS: Dict[str, Dict[str, float]] = {
    TORQUE_TERM: {"frac": _safety("torque_stop_frac"), "hold_steps": _safety("torque_stop_hold_steps")},
    LIMIT_TERM: {"margin": _safety("joint_limit_margin_rad"), "hold_steps": _safety("joint_limit_hold_steps")},
    SPEED_TERM: {"frac": _safety("joint_speed_frac"), "hold_steps": _safety("joint_speed_hold_steps")},
    TILT_TERM: {"max_angle": _safety("tilt_stop_rad")},
}
SOURCE_PARAM = "torque_source"
SOURCE_APPLIED = "applied"  # the torque that the simulation applied
SOURCE_MEAN = "mean_action"  # the PD torque of the mean action, clipped at the effort limit
SOURCE_DEMAND_MEAN = "demand_mean"  # the mean of the last PD torques before the clip
SOURCES: Tuple[str, ...] = (SOURCE_APPLIED, SOURCE_MEAN, SOURCE_DEMAND_MEAN)
OPTIONS: Dict[str, Dict[str, str]] = {TORQUE_TERM: {SOURCE_PARAM: SOURCE_APPLIED}}
TILT_GRACE_PARAM = "squat_grace_s"  # seconds without the tilt term after a crouched start
WALK_GRACE_PARAM = "walk_grace_s"  # seconds without the tilt term after a walking start
FLOAT_OPTIONS: Dict[str, Dict[str, float]] = {TILT_TERM: {TILT_GRACE_PARAM: 0.0, WALK_GRACE_PARAM: 0.0}}
DEMAND_WINDOW_KEY = "watchdog_demand_window"
DEMAND_FILL_KEY = "watchdog_demand_fill"
MEAN_QUEUE_KEY = "watchdog_mean_action_queue"
GROUPS: Tuple[str, ...] = ("hip", "knee", "ankle", "waist", "shoulder", "elbow", "wrist")
INFO_PREFIX = "Env/watchdog_"
SHORT: Dict[str, str] = {TORQUE_TERM: "torque", LIMIT_TERM: "joint_limit", SPEED_TERM: "joint_speed"}


def joint_group(name: str) -> int:
    for index, group in enumerate(GROUPS):
        if group in name:
            return index
    return -1


@dataclasses.dataclass(frozen=True)
class WatchdogSpec:
    params: Mapping[str, Mapping[str, float]]
    # Limits of the joints from the URDF, [num_dof] each
    effort: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray
    groups: np.ndarray  # [num_dof] index in GROUPS, -1 = none

    def has(self, term: str) -> bool:
        return term in self.params

    @property
    def counted(self) -> Tuple[str, ...]:
        return tuple(term for term in COUNTED if term in self.params)

    @property
    def torque_source(self) -> str:
        return str(self.params.get(TORQUE_TERM, {}).get(SOURCE_PARAM, SOURCE_APPLIED))

    @property
    def tilt_grace_s(self) -> float:
        return float(self.params.get(TILT_TERM, {}).get(TILT_GRACE_PARAM, 0.0))

    def tilt_grace_steps(self, dt: float) -> int:
        return int(round(self.tilt_grace_s / float(dt)))

    @property
    def tilt_walk_grace_s(self) -> float:
        return float(self.params.get(TILT_TERM, {}).get(WALK_GRACE_PARAM, 0.0))

    def tilt_walk_grace_steps(self, dt: float) -> int:
        return int(round(self.tilt_walk_grace_s / float(dt)))

    @property
    def demand_window(self) -> int:
        return int(round(self.params[TORQUE_TERM]["hold_steps"]))


def spec_from(termination_spec: Any, dof_names: Sequence[str], effort: Sequence[float], lower: Sequence[float],
              upper: Sequence[float], velocity: Sequence[float]) -> Optional[WatchdogSpec]:
    params = {}
    for term in termination_spec.terms:
        if term.name in TERMS:
            options = OPTIONS.get(term.name, {})
            float_options = FLOAT_OPTIONS.get(term.name, {})
            unknown = set(term.params) - set(DEFAULTS[term.name]) - set(options) - set(float_options)
            if unknown:
                raise ValueError(f"{term.name}: unknown params {sorted(unknown)} (known: {sorted({*DEFAULTS[term.name], *options, *float_options})})")
            if term.is_timeout:
                raise ValueError(f"{term.name} is the robot's stop: a termination (is_timeout false), not a time-out")
            params[term.name] = {**DEFAULTS[term.name], **{k: (str(v) if k in options else float(v)) for k, v in term.params.items()}}
            source = params[term.name].get(SOURCE_PARAM, SOURCE_APPLIED)
            if source not in SOURCES:
                raise ValueError(f"{term.name}: {SOURCE_PARAM} {source!r} is not one of {SOURCES}")
            if params[term.name].get(TILT_GRACE_PARAM, 0.0) < 0.0 or params[term.name].get(WALK_GRACE_PARAM, 0.0) < 0.0:
                raise ValueError(f"{term.name}: {TILT_GRACE_PARAM} and {WALK_GRACE_PARAM} must be >= 0 (0 = off)")
    if not params:
        return None
    arrays = [np.asarray(values, dtype=np.float32).reshape(-1) for values in (effort, lower, upper, velocity)]
    if any(a.shape != (len(dof_names),) for a in arrays):
        raise ValueError(f"watchdog: the limit lists need one value per joint ({len(dof_names)})")
    return WatchdogSpec(params=params, effort=arrays[0], lower=arrays[1], upper=arrays[2], velocity=arrays[3],
                        groups=np.asarray([joint_group(n) for n in dof_names], dtype=np.int32))


def run_count(previous: jax.Array, exceeded: jax.Array) -> jax.Array:
    return jnp.where(exceeded, previous + 1, 0).astype(jnp.int32)


def torque_exceeded(torques: jax.Array, effort: jax.Array, frac: float) -> jax.Array:
    return jnp.abs(torques) > frac * effort


def limit_exceeded(dof_pos: jax.Array, lower: jax.Array, upper: jax.Array, margin: float) -> jax.Array:
    return (dof_pos < lower - margin) | (dof_pos > upper + margin)


def speed_exceeded(dof_vel: jax.Array, velocity: jax.Array, frac: float) -> jax.Array:
    return jnp.abs(dof_vel) > frac * velocity


def pelvis_tilt_exceeded(pelvis_quat_xyzw: jax.Array, max_angle: float) -> jax.Array:
    """Return True where the pelvis z axis is more than max_angle from the vertical. Shape [N]."""
    qx, qy = pelvis_quat_xyzw[:, 0], pelvis_quat_xyzw[:, 1]
    norm = jnp.sum(jnp.square(pelvis_quat_xyzw), axis=-1)
    cos_tilt = 1.0 - 2.0 * (qx * qx + qy * qy) / jnp.maximum(norm, 1e-12)
    return cos_tilt < math.cos(max_angle)


def tilt_grace(start_type: jax.Array, episode_length: jax.Array, crouched_types: Sequence[int], grace_steps: int) -> jax.Array:
    crouched = jnp.zeros(start_type.shape, dtype=bool)
    for kind in crouched_types:
        crouched = crouched | (start_type == int(kind))
    return crouched & (episode_length <= int(grace_steps))


def initial_state(spec: WatchdogSpec, num_envs: int) -> Dict[str, jax.Array]:
    n = int(spec.effort.shape[0])
    out = {STEPS_KEYS[term]: jnp.zeros((num_envs, n), dtype=jnp.int32) for term in spec.counted}
    if spec.torque_source == SOURCE_DEMAND_MEAN:
        out[DEMAND_WINDOW_KEY] = jnp.zeros((num_envs, spec.demand_window, n), dtype=jnp.float32)
        out[DEMAND_FILL_KEY] = jnp.zeros((num_envs,), dtype=jnp.int32)
    return out


reset_state = initial_state


def update(spec: WatchdogSpec, state: Mapping[str, jax.Array], torques: jax.Array, dof_pos: jax.Array,
           dof_vel: jax.Array) -> Dict[str, jax.Array]:
    out = {}
    if spec.has(TORQUE_TERM):
        exceeded = torque_exceeded(torques, jnp.asarray(spec.effort), spec.params[TORQUE_TERM]["frac"])
        out[STEPS_KEYS[TORQUE_TERM]] = run_count(state[STEPS_KEYS[TORQUE_TERM]], exceeded)
    if spec.has(LIMIT_TERM):
        exceeded = limit_exceeded(dof_pos, jnp.asarray(spec.lower), jnp.asarray(spec.upper), spec.params[LIMIT_TERM]["margin"])
        out[STEPS_KEYS[LIMIT_TERM]] = run_count(state[STEPS_KEYS[LIMIT_TERM]], exceeded)
    if spec.has(SPEED_TERM):
        exceeded = speed_exceeded(dof_vel, jnp.asarray(spec.velocity), spec.params[SPEED_TERM]["frac"])
        out[STEPS_KEYS[SPEED_TERM]] = run_count(state[STEPS_KEYS[SPEED_TERM]], exceeded)
    return out


def mean_action_torque(demand: jax.Array, effort: jax.Array) -> jax.Array:
    return jnp.clip(demand, -effort, effort)


def demand_window(state: Mapping[str, jax.Array], demand: jax.Array) -> Tuple[Dict[str, jax.Array], jax.Array]:
    """Add the unclipped PD torque [N, num_dof] to the window and return (state, window mean)."""
    window = jnp.concatenate([demand.astype(jnp.float32)[:, None], state[DEMAND_WINDOW_KEY][:, :-1]], axis=1)
    fill = jnp.minimum(state[DEMAND_FILL_KEY] + 1, window.shape[1]).astype(jnp.int32)
    mean = jnp.sum(window, axis=1) / fill[:, None].astype(jnp.float32)
    return {DEMAND_WINDOW_KEY: window, DEMAND_FILL_KEY: fill}, mean


def tripped(steps: jax.Array, hold_steps: float) -> jax.Array:
    return steps >= hold_steps


def info_keys(spec: WatchdogSpec) -> Tuple[str, ...]:
    return tuple(f"{INFO_PREFIX}{SHORT[term]}_{group}" for term in spec.counted for group in GROUPS)


def info(spec: WatchdogSpec, state: Mapping[str, jax.Array], per_term: Mapping[str, jax.Array], ended: jax.Array) -> Dict[str, jax.Array]:
    """Return 0/1 per term and joint group for the episodes that the term ends now. Shape [N]."""
    out = {}
    groups = jnp.asarray(spec.groups)
    for term in spec.counted:
        at = tripped(state[STEPS_KEYS[term]], spec.params[term]["hold_steps"])
        fired = ended & per_term[term]
        for index, group in enumerate(GROUPS):
            in_group = jnp.any(at & (groups == index)[None, :], axis=-1)
            out[f"{INFO_PREFIX}{SHORT[term]}_{group}"] = (fired & in_group).astype(jnp.float32)
    return out


def blank(spec: WatchdogSpec, num_envs: int) -> Dict[str, jax.Array]:
    return {key: jnp.zeros((num_envs,), dtype=jnp.float32) for key in info_keys(spec)}


# Put the watchdog terms after the other terminations so that a fall keeps its own end cause

TORCH_MODULE = "forget_me_not.managers.termination.terms.corridor"


def yaml_terms(terms: Sequence[str] = TERMS) -> Dict[str, Dict[str, Any]]:
    out = {}
    for name in terms:
        if name not in TERMS:
            raise ValueError(f"not a watchdog term: {name}")
        params = {k: (int(v) if k == "hold_steps" else float(v)) for k, v in DEFAULTS[name].items()}
        out[name] = {"func": f"{TORCH_MODULE}:{name}", "params": params, "is_timeout": False}
    return out
