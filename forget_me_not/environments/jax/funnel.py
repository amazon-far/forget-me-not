"""Log the furthest stage of each episode with box, from reaching the box to placing it."""

from typing import Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

STAGES: Tuple[str, ...] = ("reached_box", "lifted", "turned", "half_home", "arrived_home", "set_down", "placed")
# The pickup module latches the placed stage itself
LATCHED = STAGES[:-1]
ENDS: Tuple[str, ...] = ("drop", "fall", "time")
LAST: Tuple[str, ...] = ("none", *STAGES)
LATCH_KEY = "funnel_latches"
START_DIST_KEY = "funnel_return_start_dist"  # m, 0 before the way back starts
PREFIX = "Funnel/"
HOME_STARTS = PREFIX + "home_starts"
SET_DOWN_M = 0.03


def init(num_envs: int) -> Dict[str, jax.Array]:
    return {LATCH_KEY: jnp.zeros((num_envs, len(LATCHED)), dtype=bool), START_DIST_KEY: jnp.zeros((num_envs,), dtype=jnp.float32)}


def update(internal_state: Mapping[str, jax.Array], phase: jax.Array, picked: jax.Array, turned: jax.Array, distance: jax.Array | None,
           box_bottom_over_target: jax.Array | None, reached: jax.Array | None = None) -> Dict[str, jax.Array]:
    latches = internal_state[LATCH_KEY]
    start = internal_state[START_DIST_KEY]
    returning = phase == 2
    if distance is not None:
        start = jnp.where(returning & (start <= 0.0), jnp.maximum(distance, 1e-3), start)
        half = returning & (start > 0.0) & (distance <= 0.5 * start)
    else:
        half = phase >= 3
    home = phase >= 3
    set_down = home & (box_bottom_over_target <= SET_DOWN_M) if box_bottom_over_target is not None else jnp.zeros_like(home)
    at_box = (phase >= 1) | picked if reached is None else (phase >= 1) | picked | reached
    now = jnp.stack([at_box, picked, returning & turned, half, home, set_down], axis=-1)
    return {LATCH_KEY: latches | now, START_DIST_KEY: start}


def episode_info(latches: jax.Array, placed: jax.Array, home_start: jax.Array, terminated: jax.Array, truncated: jax.Array,
                 dropped: jax.Array) -> Dict[str, jax.Array]:
    """Return a 0 or 1 flag per stage and end cause for the episodes that started at home."""
    raw = jnp.concatenate([latches, placed[:, None]], axis=-1)
    index = jnp.arange(len(STAGES))
    furthest = jnp.max(jnp.where(raw, index[None, :], -1), axis=-1)  # -1 = no stage
    home = home_start.astype(jnp.float32)
    out = {HOME_STARTS: home}
    for k, stage in enumerate(STAGES):
        out[PREFIX + stage] = home * (furthest >= k).astype(jnp.float32)
    kind = {"drop": terminated & dropped, "fall": terminated & ~dropped, "time": ~terminated & truncated}
    for k, last in enumerate(LAST):
        at = furthest == (k - 1)
        for end in ENDS:
            out[f"{PREFIX}end_{last}_{end}"] = home * (at & kind[end]).astype(jnp.float32)
    return out


def shares(values: Mapping[str, float]) -> Dict[str, float] | None:
    home = float(values.get(HOME_STARTS, 0.0))
    if home <= 0.0:
        return None
    return {f"funnel_{name[len(PREFIX):]}": float(value) / home for name, value in values.items()
            if name.startswith(PREFIX) and name != HOME_STARTS}


def blank(num_envs: int) -> Dict[str, jax.Array]:
    """Return zeros for every key, so that a reset returns the same keys as a step."""
    keys = [HOME_STARTS, *(PREFIX + stage for stage in STAGES), *(f"{PREFIX}end_{last}_{end}" for last in LAST for end in ENDS)]
    return {key: jnp.zeros((num_envs,), dtype=jnp.float32) for key in keys}
