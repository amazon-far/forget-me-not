"""Three penalty terms and one start rule for a calmer walk on the stepping stones."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

PACE_TERM = "penalty_over_told_speed"
EDGE_TERM = "penalty_stone_edge_landing"
RANGE_TERM = "penalty_target_past_range"
TERM_NAMES = (PACE_TERM, EDGE_TERM, RANGE_TERM)

PACE_V_KEY = "calm_pace_v"  # [N, 2] low-passed base velocity
PACE_RAW_KEY = "calm_pace_raw"
PACE_EXCESS_KEY = "calm_pace_excess"
EDGE_CONTACT_KEY = "calm_edge_contact"
EDGE_AIR_KEY = "calm_edge_air"
EDGE_RAW_KEY = "calm_edge_raw"
EDGE_LAND_KEY = "calm_edge_land"
EDGE_USUM_KEY = "calm_edge_usum"
EDGE_CLOSE_KEY = "calm_edge_close"
RANGE_RAW_KEY = "calm_range_raw"  # [N] rad^2
PACE_KEYS = (PACE_V_KEY, PACE_RAW_KEY, PACE_EXCESS_KEY)
EDGE_KEYS = (EDGE_CONTACT_KEY, EDGE_AIR_KEY, EDGE_RAW_KEY, EDGE_LAND_KEY, EDGE_USUM_KEY, EDGE_CLOSE_KEY)
RANGE_KEYS = (RANGE_RAW_KEY,)

REST_START_PARAM = "rest_start_share"
REST_START_FOLD = 4949


@dataclasses.dataclass(frozen=True)
class PaceParams:
    free: float = 0.05  # free speed over the command (m/s)
    ref: float = 0.10  # excess that costs 1 (m/s)
    tau_s: float = 0.3  # low-pass time (s)
    cap: float = 3.0


@dataclasses.dataclass(frozen=True)
class EdgeParams:
    m0: float = 0.06  # margin under which a landing costs (m)
    off_u: float = 1.5  # cost of a landing off the top
    air_steps: int = 2  # time steps in the air before a touch-down
    first_post: int = 3  # first terrain box that is a stone


@dataclasses.dataclass(frozen=True)
class RangeParams:
    """Joint ranges (rad), default pose and action scales for penalty_target_past_range."""

    lo: np.ndarray
    hi: np.ndarray
    default: np.ndarray
    action_scale: np.ndarray


def _term(reward_spec: Any, name: str):
    return next((t for t in reward_spec.terms if t.name == name), None)


def _check(term: Any, name: str, raw: Mapping[str, Any], allowed: Sequence[str]) -> None:
    unknown = set(raw) - set(allowed)
    if unknown:
        raise ValueError(f"{name}: unknown params {sorted(unknown)} ({', '.join(allowed)})")
    if float(term.weight) >= 0.0:
        raise ValueError(f"{name}: a price, its weight must be < 0 (got {term.weight})")
    if term.gate_by is not None:
        raise ValueError(f"{name}: a price outside the walk gate, gate_by must be null (got {term.gate_by})")


def pace_params_from_spec(reward_spec: Any) -> PaceParams | None:
    term = _term(reward_spec, PACE_TERM)
    if term is None:
        return None
    raw = dict(term.params or {})
    _check(term, PACE_TERM, raw, ("free", "ref", "tau_s", "cap"))
    d = PaceParams()
    p = PaceParams(free=float(raw.get("free", d.free)), ref=float(raw.get("ref", d.ref)), tau_s=float(raw.get("tau_s", d.tau_s)),
                   cap=float(raw.get("cap", d.cap)))
    if p.free < 0.0 or p.ref <= 0.0 or p.tau_s <= 0.0 or p.cap <= 0.0:
        raise ValueError(f"{PACE_TERM}: needs free >= 0, ref > 0, tau_s > 0, cap > 0, got {p}")
    return p


def edge_params_from_spec(reward_spec: Any, first_post: int) -> EdgeParams | None:
    term = _term(reward_spec, EDGE_TERM)
    if term is None:
        return None
    raw = dict(term.params or {})
    _check(term, EDGE_TERM, raw, ("m0", "off_u", "air_steps"))
    d = EdgeParams()
    p = EdgeParams(m0=float(raw.get("m0", d.m0)), off_u=float(raw.get("off_u", d.off_u)), air_steps=int(raw.get("air_steps", d.air_steps)),
                   first_post=int(first_post))
    if p.m0 <= 0.0 or p.off_u < 0.0 or p.air_steps < 1:
        raise ValueError(f"{EDGE_TERM}: needs m0 > 0, off_u >= 0, air_steps >= 1, got {p}")
    return p


def range_params_from_spec(reward_spec: Any, lower: Sequence[float], upper: Sequence[float], default: Sequence[float],
                           action_scale: Sequence[float]) -> RangeParams | None:
    term = _term(reward_spec, RANGE_TERM)
    if term is None:
        return None
    raw = dict(term.params or {})
    _check(term, RANGE_TERM, raw, ())
    lo, hi = np.asarray(lower, np.float32), np.asarray(upper, np.float32)
    default, scale = np.asarray(default, np.float32), np.asarray(action_scale, np.float32)
    if not (lo.shape == hi.shape == default.shape == scale.shape) or not np.all(lo < hi):
        raise ValueError(f"{RANGE_TERM}: the ranges, default pose and action scales must be one per joint with lo < hi")
    if not np.all((default >= lo) & (default <= hi)):
        raise ValueError(f"{RANGE_TERM}: the default pose must be inside every range (a robot that does nothing pays nothing)")
    return RangeParams(lo=lo, hi=hi, default=default, action_scale=scale)


def rest_start_share(params: Mapping[str, Any] | None) -> float:
    share = float((params or {}).get(REST_START_PARAM, 0.0) or 0.0)
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"{REST_START_PARAM} must be in [0, 1], got {share}")
    return share


def pace_initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {PACE_V_KEY: jnp.zeros((n, 2), dtype=jnp.float32), PACE_RAW_KEY: jnp.zeros((n,), dtype=jnp.float32),
            PACE_EXCESS_KEY: jnp.zeros((n,), dtype=jnp.float32)}


def edge_initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {EDGE_CONTACT_KEY: jnp.ones((n, 2), dtype=bool), EDGE_AIR_KEY: jnp.zeros((n, 2), dtype=jnp.int32),
            EDGE_RAW_KEY: jnp.zeros((n,), dtype=jnp.float32), EDGE_LAND_KEY: jnp.zeros((n,), dtype=jnp.float32),
            EDGE_USUM_KEY: jnp.zeros((n,), dtype=jnp.float32), EDGE_CLOSE_KEY: jnp.zeros((n,), dtype=jnp.float32)}


def range_initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {RANGE_RAW_KEY: jnp.zeros((num_envs,), dtype=jnp.float32)}


# Call the updates after the physics and before the reward

def pace_update(p: PaceParams, state: Mapping[str, jax.Array], v_world_xy: jax.Array, told_xy: jax.Array, dt: float) -> Dict[str, jax.Array]:
    """Return the pace state of this time step. told_xy is the command that the reward tracks."""
    alpha = 1.0 - math.exp(-float(dt) / p.tau_s)
    v = state[PACE_V_KEY] + alpha * (v_world_xy.astype(jnp.float32) - state[PACE_V_KEY])
    speed = jnp.sqrt(jnp.sum(v * v, axis=-1))
    told = jnp.sqrt(jnp.sum(told_xy * told_xy, axis=-1))
    excess = jnp.maximum(speed - told, 0.0)
    u = jnp.clip((excess - p.free) / p.ref, 0.0, p.cap)
    return {PACE_V_KEY: v.astype(jnp.float32), PACE_RAW_KEY: (u * u).astype(jnp.float32), PACE_EXCESS_KEY: excess.astype(jnp.float32)}


def margin(side: Mapping[str, jax.Array]) -> jax.Array:
    """Return the distance from each sole centre to the nearest edge of its stone top in m."""
    m_lat = side["half_lat"] - jnp.abs(side["centre_lat"])
    m_along = side["half_along"] - jnp.abs(side["centre_along"])
    return jnp.minimum(m_lat, m_along)


def edge_u(p: EdgeParams, side: Mapping[str, jax.Array]) -> jax.Array:
    on_post = side["on_stone"] & (side["box"] >= p.first_post)
    u_post = jnp.clip((p.m0 - margin(side)) / p.m0, 0.0, 1.0)
    off = side["box"] < 0
    return jnp.where(off, p.off_u, jnp.where(on_post, u_post, 0.0)).astype(jnp.float32)


def edge_update(p: EdgeParams, state: Mapping[str, jax.Array], side: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    contact = side["contact"]
    air = state[EDGE_AIR_KEY]
    landing = contact & ~state[EDGE_CONTACT_KEY] & (air >= p.air_steps)
    u = edge_u(p, side)
    priced = landing & (u > 0.0)
    close = priced & (u >= 0.5)
    paid = jnp.where(landing, u * u, 0.0)
    return {EDGE_CONTACT_KEY: contact, EDGE_AIR_KEY: jnp.where(contact, 0, jnp.minimum(air + 1, 1000)).astype(jnp.int32),
            EDGE_RAW_KEY: jnp.sum(paid, axis=-1).astype(jnp.float32),
            EDGE_LAND_KEY: jnp.sum((landing & ((side["on_stone"] & (side["box"] >= p.first_post)) | (side["box"] < 0))).astype(jnp.float32), axis=-1),
            EDGE_USUM_KEY: jnp.sum(jnp.where(landing, u, 0.0), axis=-1).astype(jnp.float32),
            EDGE_CLOSE_KEY: jnp.sum(close.astype(jnp.float32), axis=-1)}


def range_value(p: RangeParams, joint_action: jax.Array, default_dof_pos: jax.Array | None = None) -> jax.Array:
    default = jnp.asarray(p.default)[None, :] if default_dof_pos is None else default_dof_pos
    target = default + jnp.asarray(p.action_scale)[None, :] * joint_action
    over = jnp.maximum(target - jnp.asarray(p.hi)[None, :], 0.0) + jnp.maximum(jnp.asarray(p.lo)[None, :] - target, 0.0)
    return jnp.sum(over * over, axis=-1).astype(jnp.float32)


def range_update(p: RangeParams, joint_action: jax.Array, default_dof_pos: jax.Array | None = None) -> Dict[str, jax.Array]:
    return {RANGE_RAW_KEY: range_value(p, joint_action, default_dof_pos)}


def rest_start(share: float, key: jax.Array, dof_pos: jax.Array, dof_vel: jax.Array, root_velocity: jax.Array,
               default_dof_pos: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Put a share of the environments at rest in the default pose at the reset."""
    n = dof_pos.shape[0]
    at_rest = jax.random.uniform(key, (n,)) < float(share)
    dof_pos = jnp.where(at_rest[:, None], default_dof_pos, dof_pos)
    dof_vel = jnp.where(at_rest[:, None], 0.0, dof_vel)
    root_velocity = jnp.where(at_rest[:, None], 0.0, root_velocity)
    return dof_pos, dof_vel, root_velocity, at_rest


def penalty_over_told_speed(task: Any, internal_state: Mapping[str, Any], free: float = 0.05, ref: float = 0.10, tau_s: float = 0.3,
                            cap: float = 3.0) -> jax.Array:
    """Return the squared speed excess over the command of this step. Shape [N]."""
    if PACE_RAW_KEY not in internal_state:
        raise ValueError(f"{PACE_TERM} needs the pace state (the env writes it with the term)")
    return internal_state[PACE_RAW_KEY]


def penalty_stone_edge_landing(task: Any, internal_state: Mapping[str, Any], m0: float = 0.06, off_u: float = 1.5,
                               air_steps: int = 2) -> jax.Array:
    """Return the squared edge cost of this step's touch-downs, summed over the feet. Shape [N]."""
    if EDGE_RAW_KEY not in internal_state:
        raise ValueError(f"{EDGE_TERM} needs the edge state (the env writes it with the term and the side measure)")
    return internal_state[EDGE_RAW_KEY]


def penalty_target_past_range(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the summed squared excess of the PD targets past the joint ranges (rad^2)."""
    if RANGE_RAW_KEY not in internal_state:
        raise ValueError(f"{RANGE_TERM} needs the range state (the env writes it with the term)")
    return internal_state[RANGE_RAW_KEY]


REWARD_TERMS = {PACE_TERM: penalty_over_told_speed, EDGE_TERM: penalty_stone_edge_landing, RANGE_TERM: penalty_target_past_range}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    out = {}
    if PACE_RAW_KEY in state:
        out.update(calm_pace_excess=jnp.mean(state[PACE_EXCESS_KEY]), calm_pace_raw=jnp.mean(state[PACE_RAW_KEY]))
    if EDGE_RAW_KEY in state:
        out.update(calm_edge_landings=jnp.mean(state[EDGE_LAND_KEY]), calm_edge_u_sum=jnp.mean(state[EDGE_USUM_KEY]),
                   calm_edge_close=jnp.mean(state[EDGE_CLOSE_KEY]), calm_edge_raw=jnp.mean(state[EDGE_RAW_KEY]))
    if RANGE_RAW_KEY in state:
        out.update(calm_range_raw=jnp.mean(state[RANGE_RAW_KEY]),
                   calm_range_share=jnp.mean((state[RANGE_RAW_KEY] > 0.0).astype(jnp.float32)))
    return out
