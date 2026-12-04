"""Reward factor that removes the gain of arriving earlier than the command speed allows."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

TN_OUT_TAG = "tn_out"
TN_HOME_TAG = "tn_home"
LEGS = ("out", "home")
# The [N, 2] states hold one column per leg (out, home)
TN_CLOCK_KEY = "pickup_tn_clock"
TN_PATH_KEY = "pickup_tn_path"
TN_STARTED_KEY = "pickup_tn_started"
TN_DONE_KEY = "pickup_tn_done"
TN_P_KEY = "pickup_tn_p"
TN_RATIO_KEY = "pickup_tn_ratio"
TN_ARMED_KEY = "pickup_tn_armed"
TN_ORIGIN_KEY = "pickup_tn_origin"
TN_ROUTE_CAP_KEY = "pickup_tn_route_cap"
TN_PLACED_KEY = "pickup_tn_placed"
TN_ROUTE_PAID_KEY = "pickup_tn_route_paid"
LOG_KEYS = tuple(f"tn_{what}_{leg}" for what in ("p", "ratio", "early") for leg in LEGS)
PLACED_LOG_KEY = "tn_p_home_placed"
TN_LEGS = ("both", "out")
TN_LOG_MIN_PATH = 1.0
TOLD_WALK_M_S = 0.1
LOG_EVENTS = 1000.0
RATIO_MAX = 2.0


def initial_state(n: int) -> Dict[str, jax.Array]:
    return {TN_CLOCK_KEY: jnp.zeros((n, 2)), TN_PATH_KEY: jnp.zeros((n, 2)),
            TN_STARTED_KEY: jnp.stack([jnp.ones((n,), dtype=bool), jnp.zeros((n,), dtype=bool)], axis=-1),
            TN_DONE_KEY: jnp.zeros((n, 2), dtype=bool), TN_P_KEY: jnp.ones((n, 2)), TN_RATIO_KEY: jnp.zeros((n, 2)),
            TN_ARMED_KEY: jnp.zeros((n,), dtype=bool), TN_ORIGIN_KEY: jnp.zeros((n, 2)),
            TN_ROUTE_CAP_KEY: jnp.ones((n,)), TN_ROUTE_PAID_KEY: jnp.zeros((n,)), TN_PLACED_KEY: jnp.zeros((n,), dtype=bool)}


def persistent_state() -> Dict[str, jax.Array]:
    return {key: jnp.zeros(()) for key in (*LOG_KEYS, PLACED_LOG_KEY)}


def factor(clock: jax.Array, path: jax.Array, told_speed: float, slack: float, rate: float) -> jax.Array:
    """Return exp(-rate * seconds early), which is 1 when the robot is not early."""
    early = jnp.maximum(slack * path / told_speed - clock, 0.0)
    return jnp.exp(-rate * early)


def ratio(clock: jax.Array, path: jax.Array, told_speed: float) -> jax.Array:
    return jnp.clip(clock / jnp.maximum(path / told_speed, 1e-3), 0.0, RATIO_MAX)


def step(p: Any, state: Mapping[str, Any], v: Any, root_xy: jax.Array, speed_xy: jax.Array, told: jax.Array, told_speed: float,
         dt: float) -> Dict[str, jax.Array]:
    """Advance both legs by one step. root_xy is [N, 2], speed_xy and told are [N] speeds in m/s."""
    started, done = state[TN_STARTED_KEY], state[TN_DONE_KEY]
    # The leg home starts when the robot is tn_depart_radius away from where the return began
    returning = (v.phase == 2) & v.picked
    armed_now = returning & ~state[TN_ARMED_KEY]
    origin = jnp.where(armed_now[:, None], root_xy, state[TN_ORIGIN_KEY])
    armed = state[TN_ARMED_KEY] | returning
    moved = jnp.sqrt(jnp.sum(jnp.square(root_xy - origin), axis=-1))
    departed = armed & (moved > p.tn_depart_radius)
    started = jnp.stack([started[:, 0], started[:, 1] | departed], axis=-1)
    running = (started & ~done).astype(jnp.float32)
    walking = (told > TOLD_WALK_M_S).astype(jnp.float32)
    clock = state[TN_CLOCK_KEY] + running * walking[:, None] * dt
    path = state[TN_PATH_KEY] + running * speed_xy[:, None] * dt
    at_box = (v.reach <= p.reach_radius) | v.picked | v.placed
    home = (v.home & v.picked) | v.placed
    arrive = jnp.stack([at_box, home], axis=-1) & ~done
    now = factor(clock, path, told_speed, p.tn_slack, p.tn_rate)
    pace = ratio(clock, path, told_speed)
    out = {TN_CLOCK_KEY: clock.astype(jnp.float32), TN_PATH_KEY: path.astype(jnp.float32), TN_STARTED_KEY: started,
           TN_DONE_KEY: done | arrive, TN_P_KEY: jnp.where(done, state[TN_P_KEY], now).astype(jnp.float32),
           TN_RATIO_KEY: jnp.where(done, state[TN_RATIO_KEY], pace).astype(jnp.float32), TN_ARMED_KEY: armed,
           TN_ORIGIN_KEY: origin.astype(jnp.float32)}
    early = jnp.maximum(p.tn_slack * path / told_speed - clock, 0.0)
    walked = (arrive & (path >= TN_LOG_MIN_PATH)).astype(jnp.float32)
    for k, leg in enumerate(LEGS):
        m = walked[:, k]
        count = jnp.sum(m)
        weight = jnp.where(count > 0, jnp.minimum(count / LOG_EVENTS, 1.0), 0.0)
        for what, value in (("p", now), ("ratio", pace), ("early", early)):
            key = f"tn_{what}_{leg}"
            mean = jnp.sum(m * value[:, k]) / jnp.maximum(count, 1.0)
            out[key] = (state[key] + weight * (mean - state[key])).astype(jnp.float32)
    placed_now = (v.placed & ~state[TN_PLACED_KEY]).astype(jnp.float32)
    count = jnp.sum(placed_now)
    weight = jnp.where(count > 0, jnp.minimum(count / LOG_EVENTS, 1.0), 0.0)
    mean = jnp.sum(placed_now * out[TN_P_KEY][:, 1]) / jnp.maximum(count, 1.0)
    out[PLACED_LOG_KEY] = (state[PLACED_LOG_KEY] + weight * (mean - state[PLACED_LOG_KEY])).astype(jnp.float32)
    out[TN_PLACED_KEY] = state[TN_PLACED_KEY] | v.placed
    return out


def scales(state: Mapping[str, Any], legs: str = "both") -> Dict[str, jax.Array]:
    """Return {tag: [N]}, the factor of a leg after its arrival and 1 before."""
    p, done = state[TN_P_KEY], state[TN_DONE_KEY]
    applied = jnp.where(done, p, 1.0)
    home = applied[:, 1] if legs == "both" else jnp.ones_like(applied[:, 1])
    return {TN_OUT_TAG: applied[:, 0], TN_HOME_TAG: home}


def pace_observation(state: Mapping[str, Any]) -> jax.Array:
    return jnp.concatenate([state[TN_RATIO_KEY], state[TN_P_KEY]], axis=-1)


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    out = {key: state[key] for key in (*LOG_KEYS, PLACED_LOG_KEY) if key in state}
    done = state[TN_DONE_KEY].astype(jnp.float32)
    out["tn_arrived_out"] = jnp.mean(done[:, 0])
    out["tn_arrived_home"] = jnp.mean(done[:, 1])
    return out


def capped_progress(walk: jax.Array, cap: jax.Array, told: jax.Array, length: jax.Array, dt: float, over: float = 1.1):
    """Return (paid, next_cap), a progress reward capped by what the command speed allows."""
    paid = jnp.minimum(walk, cap)
    return paid, paid + over * told * dt / jnp.maximum(length, 0.5)


def check(p: Any) -> None:
    if not 0.0 < p.tn_slack <= 1.0:
        raise ValueError(f"pickup: tn_slack must be in (0, 1], not {p.tn_slack!r}")
    if not p.tn_rate > 0.0 or math.isnan(p.tn_rate):
        raise ValueError(f"pickup: tn_rate must be > 0, not {p.tn_rate!r}")
    if p.tn_legs not in TN_LEGS:
        raise ValueError(f"pickup: tn_legs must be one of {TN_LEGS}, not {p.tn_legs!r}")
    if p.tn_depart_radius < 0.0 or p.tn_speed < 0.0:
        raise ValueError("pickup: tn_depart_radius and tn_speed must be >= 0 (tn_speed 0: the command's max_linear_velocity)")
