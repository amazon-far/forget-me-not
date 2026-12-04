"""Penalty on the step where the robot falls into the pit, added after the reward clamp."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

TERM_NAME = "pit_fall"
PIT_ENDINGS = ("feet_pit", "pit")
FELL_KEY = "pf_fell"


def params_from_spec(reward_spec: Any) -> Dict[str, Any] | None:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return None
    if term.params:
        raise ValueError(f"{TERM_NAME}: no params, got {dict(term.params)}")
    if float(term.weight) >= 0.0:
        raise ValueError(f"{TERM_NAME}: a penalty, its weight must be < 0 (got {term.weight})")
    return {}


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {FELL_KEY: jnp.zeros((num_envs,), dtype=jnp.float32)}


def endings(names: Tuple[str, ...]) -> Tuple[str, ...]:
    found = tuple(n for n in PIT_ENDINGS if n in names)
    if not found:
        raise ValueError(f"{TERM_NAME} needs a pit ending ({', '.join(PIT_ENDINGS)}) among the terminations {list(names)}")
    return found


def fell(per_term: Mapping[str, jax.Array], names: Tuple[str, ...]) -> jax.Array:
    out = per_term[names[0]]
    for n in names[1:]:
        out = out | per_term[n]
    return out.astype(jnp.float32)


def pit_fall(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    if FELL_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the pit-fall flag (the env writes it with the term)")
    return internal_state[FELL_KEY]


REWARD_TERMS = {TERM_NAME: pit_fall}
