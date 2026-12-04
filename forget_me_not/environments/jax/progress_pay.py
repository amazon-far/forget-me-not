"""Reward for each new metre toward the current goal, paid only once."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from forget_me_not.environments.jax import progress_rule as progress_rule_module

TERM_NAME = "progress_pay"

BEST_KEY = "pp_best"  # smallest distance to the goal so far (m)
GOAL_KEY = "pp_goal"
PHASE_KEY = "pp_phase"  # -1 = no best distance yet
PAY_KEY = "pp_pay"  # new ground in m/s
KEYS = (BEST_KEY, GOAL_KEY, PHASE_KEY, PAY_KEY)


@dataclasses.dataclass(frozen=True)
class ProgressPayParams:
    phases: Tuple[int, ...] = (0, 2)


def params_from_spec(reward_spec: Any) -> ProgressPayParams | None:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return None
    given = dict(term.params or {})
    unknown = set(given) - {"phases"}
    if unknown:
        raise ValueError(f"{TERM_NAME}: unknown params {sorted(unknown)} (only 'phases')")
    phases = tuple(int(round(float(x))) for x in given.get("phases", (0, 2)))
    if not phases or any(p not in (0, 1, 2, 3) for p in phases):
        raise ValueError(f"{TERM_NAME}: phases must be command phases in 0..3, got {given.get('phases')!r}")
    if not float(term.weight) > 0.0:
        raise ValueError(f"{TERM_NAME}: a pay, its weight (per metre) must be > 0 (got {term.weight})")
    return ProgressPayParams(phases=phases)


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {BEST_KEY: jnp.zeros((n,), dtype=jnp.float32), GOAL_KEY: jnp.zeros((n, 2), dtype=jnp.float32),
            PHASE_KEY: jnp.full((n,), -1, dtype=jnp.int32), PAY_KEY: jnp.zeros((n,), dtype=jnp.float32)}


def update(p: ProgressPayParams, state: Mapping[str, jax.Array], distance: jax.Array, goal_xy: jax.Array, phase: jax.Array,
           dt: float) -> Dict[str, jax.Array]:
    jumped = ((phase != state[PHASE_KEY])
              | (jnp.sqrt(jnp.sum(jnp.square(goal_xy - state[GOAL_KEY]), axis=-1)) > progress_rule_module.GOAL_JUMP_M))
    paid_phase = jnp.zeros(phase.shape, dtype=bool)
    for k in p.phases:
        paid_phase = paid_phase | (phase == int(k))
    gain = jnp.where(jumped | ~paid_phase, 0.0, jnp.maximum(state[BEST_KEY] - distance, 0.0))
    best = jnp.where(jumped, distance, jnp.minimum(state[BEST_KEY], distance))
    return {BEST_KEY: best.astype(jnp.float32), GOAL_KEY: jnp.where(jumped[:, None], goal_xy, state[GOAL_KEY]).astype(jnp.float32),
            PHASE_KEY: jnp.where(jumped, phase, state[PHASE_KEY]).astype(jnp.int32),
            PAY_KEY: (gain / float(dt)).astype(jnp.float32)}


def progress_pay(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    if PAY_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the progress pay's state (the env writes it with the term)")
    return internal_state[PAY_KEY]


REWARD_TERMS = {TERM_NAME: progress_pay}
