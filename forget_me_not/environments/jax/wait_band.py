"""Reward for leaving the waiting zone close to the end of the waiting time."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

TERM_NAME = "wait_band_pay"

PAY_KEY = "wb_pay"
END_KEY = "wb_end"  # time step at which the waiting time ended, -1 before
CENTRE_KEY = "wb_centre"
DONE_KEY = "wb_done"
KIND_KEY = "wb_kind"
PAID_KEY = "wb_paid"  # sum of the reward over the episode
CALLED_KEY = "wb_called"  # the robot left the zone before the band began
KEYS = (PAY_KEY, END_KEY, CENTRE_KEY, DONE_KEY, KIND_KEY, PAID_KEY, CALLED_KEY)
NONE, EARLY, ONTIME, LATE = 0, 1, 2, 3

INFO_PREFIX = "Env/wb_"
INFO_KEYS = tuple(INFO_PREFIX + k for k in ("early", "ontime", "late", "called", "pay"))


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {PAY_KEY: jnp.zeros((n,), dtype=jnp.float32), END_KEY: jnp.full((n,), -1, dtype=jnp.int32),
            CENTRE_KEY: jnp.zeros((n, 2), dtype=jnp.float32), DONE_KEY: jnp.zeros((n,), dtype=bool),
            KIND_KEY: jnp.zeros((n,), dtype=jnp.int32), PAID_KEY: jnp.zeros((n,), dtype=jnp.float32),
            CALLED_KEY: jnp.zeros((n,), dtype=bool)}


def departure(state: Mapping[str, jax.Array], phase: jax.Array, wait_steps: jax.Array, threshold: Any, band: jax.Array,
              in_zone: jax.Array, off_after: jax.Array, episode_length: jax.Array) -> Dict[str, jax.Array]:
    """Return the next state. The reward is 1 for a departure at the end of the waiting time
    and falls to 0 over band time steps before and after it."""
    done = state[DONE_KEY]
    threshold = jnp.asarray(threshold, dtype=jnp.int32)
    off_wait = (phase == 1) & ~in_zone
    early = off_wait & (wait_steps >= threshold - band) & ~done
    called = state[CALLED_KEY] | (off_wait & (wait_steps < threshold - band))
    after = (state[END_KEY] >= 0) & ~done & ~early & (phase >= 2) & off_after
    offset = jnp.where(early, threshold - wait_steps, episode_length - state[END_KEY])
    bandf = jnp.maximum(band, 1).astype(jnp.float32)
    value = jnp.clip(1.0 - offset.astype(jnp.float32) / bandf, 0.0, 1.0)
    now = early | after
    pay = jnp.where(now, value, 0.0).astype(jnp.float32)
    kind = jnp.where(early, EARLY, jnp.where(after & (offset <= band), ONTIME, jnp.where(after, LATE, state[KIND_KEY])))
    return {PAY_KEY: pay, END_KEY: state[END_KEY], CENTRE_KEY: state[CENTRE_KEY], DONE_KEY: done | now,
            KIND_KEY: kind.astype(jnp.int32), PAID_KEY: (state[PAID_KEY] + pay).astype(jnp.float32), CALLED_KEY: called}


def count_end(state: Mapping[str, jax.Array], phase_before: jax.Array, phase_now: jax.Array, episode_length: jax.Array,
              goal_xy: jax.Array) -> Dict[str, jax.Array]:
    """Store the time step and the goal at which the waiting time ended."""
    ended = (phase_before <= 1) & (phase_now >= 2) & ~state[DONE_KEY] & (state[END_KEY] < 0)
    return {END_KEY: jnp.where(ended, episode_length, state[END_KEY]).astype(jnp.int32),
            CENTRE_KEY: jnp.where(ended[:, None], goal_xy, state[CENTRE_KEY]).astype(jnp.float32)}


def wait_band_pay(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    if PAY_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the band's state (the env writes it with the term and the locomotion command's wait_band_*)")
    return internal_state[PAY_KEY]


REWARD_TERMS = {TERM_NAME: wait_band_pay}


def has_term(reward_spec: Any) -> bool:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return False
    if term.params:
        raise ValueError(f"{TERM_NAME}: no params, got {dict(term.params)}")
    if float(term.weight) <= 0.0:
        raise ValueError(f"{TERM_NAME}: a pay, its weight must be > 0 (got {term.weight})")
    return True


def info(state: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    kind = state[KIND_KEY]
    f32 = lambda x: x.astype(jnp.float32)  # noqa: E731
    return {INFO_PREFIX + "early": f32(kind == EARLY), INFO_PREFIX + "ontime": f32(kind == ONTIME),
            INFO_PREFIX + "late": f32(kind == LATE), INFO_PREFIX + "called": f32(state[CALLED_KEY]),
            INFO_PREFIX + "pay": f32(state[PAID_KEY])}


def blank(num_envs: int) -> Dict[str, jax.Array]:
    return {key: jnp.zeros((num_envs,), dtype=jnp.float32) for key in INFO_KEYS}


def k_standing(internal_state: Mapping[str, Any], scale: jax.Array) -> jax.Array:
    """Return scale, set to 1 where the waiting time runs so that waiting counts as standing."""
    from forget_me_not.environments.jax import commands as commands_module  # noqa: PLC0415

    waiting = internal_state.get(commands_module.WAIT_STANDING_KEY)
    if waiting is None:
        return scale
    return jnp.where(waiting, jnp.float32(1.0), scale)
