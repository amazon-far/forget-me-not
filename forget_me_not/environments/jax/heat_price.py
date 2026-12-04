from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import motor_thermal
from forget_me_not.environments.jax.finite_mean import finite_mean

TERM_NAME = "penalty_winding_heat"
VALUE_KEY = "heat_x_value"  # [num_envs], load share summed over the motors
KNEE_KEY = "heat_x_knee"
KNEE_TYPE = "knee"


@dataclasses.dataclass(frozen=True)
class HeatPriceParams:
    cut_c: float  # cut-out temperature (C)
    knee: np.ndarray  # [num_dof], 1 at the knee joints


def params_from_spec(reward_spec: Any, thermal: Any) -> HeatPriceParams | None:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return None
    if dict(term.params or {}):
        raise ValueError(f"{TERM_NAME}: the term has no params (got {sorted(dict(term.params))})")
    if float(term.weight) >= 0.0:
        raise ValueError(f"{TERM_NAME}: a penalty, its weight must be < 0 (got {term.weight})")
    if getattr(term, "gate_by", None) is not None:
        raise ValueError(f"{TERM_NAME}: the winding heats on every step, no gate (got gate_by {term.gate_by!r})")
    if thermal is None:
        raise ValueError(f"{TERM_NAME}: the term reads the env's heat model (the reset term {motor_thermal.TERM!r} is missing or off)")
    knee = np.asarray([1.0 if t == KNEE_TYPE else 0.0 for t in thermal.types], dtype=np.float32)
    return HeatPriceParams(cut_c=float(thermal.cut_c), knee=knee)


def load_share(tau_sq: jax.Array, a: jax.Array, tc: jax.Array, housing: jax.Array, cut_c: float) -> jax.Array:
    """Return the steady winding temperature rise as a share of the margin to the cut-out."""
    gain = a * tc * (1.0 + motor_thermal.ALPHA * (float(cut_c) - motor_thermal.REF_C))
    # The housing temperature is zero before the first reset, so the margin gets a floor
    margin = jnp.maximum(float(cut_c) - housing, 1.0)
    return (gain * tau_sq.astype(jnp.float32) / margin).astype(jnp.float32)


def update(params: HeatPriceParams, state: Mapping[str, jax.Array], tau_sq: jax.Array) -> Dict[str, jax.Array]:
    x = load_share(tau_sq, state[motor_thermal.A_KEY], state[motor_thermal.TC_KEY], state[motor_thermal.HOUSING_KEY], params.cut_c)
    knee = jnp.asarray(params.knee, dtype=jnp.float32)[None, :]
    return {VALUE_KEY: jnp.sum(x, axis=-1).astype(jnp.float32), KNEE_KEY: jnp.sum(x * knee, axis=-1).astype(jnp.float32)}


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {VALUE_KEY: jnp.zeros((int(num_envs),), dtype=jnp.float32), KNEE_KEY: jnp.zeros((int(num_envs),), dtype=jnp.float32)}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {"heat_x": finite_mean(state[VALUE_KEY]), "heat_x_knee": finite_mean(state[KNEE_KEY])}


def penalty_winding_heat(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the load share summed over the motors. A motor at its continuous limit adds 1."""
    if VALUE_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the env's value (the env writes it with the term)")
    return internal_state[VALUE_KEY]


REWARD_TERMS = {TERM_NAME: penalty_winding_heat}
