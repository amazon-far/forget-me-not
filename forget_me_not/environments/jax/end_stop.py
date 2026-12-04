from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.finite_mean import finite_mean

TERM_NAME = "penalty_end_stop_load"
VALUE_KEY = "end_stop_value"
KNEE_KEY = "end_stop_knee"
ANKLE_KEY = "end_stop_ankle"
MARGIN_DEFAULT = 0.03  # rad
REF_TORQUE_DEFAULT = 100.0  # Nm
PARAMS = ("margin", "ref_torque")


@dataclasses.dataclass(frozen=True)
class EndStopParams:
    lower: np.ndarray
    upper: np.ndarray
    margin: float
    ref_torque: float
    knee: np.ndarray
    ankle: np.ndarray


def params_from_spec(reward_spec: Any, dof_names: Sequence[str], lower: Sequence[float], upper: Sequence[float]) -> EndStopParams | None:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return None
    raw = dict(term.params or {})
    unknown = sorted(set(raw) - set(PARAMS))
    if unknown:
        raise ValueError(f"{TERM_NAME}: unknown params {unknown} (known: {PARAMS})")
    if float(term.weight) >= 0.0:
        raise ValueError(f"{TERM_NAME}: a penalty, its weight must be < 0 (got {term.weight})")
    if getattr(term, "gate_by", None) is not None:
        raise ValueError(f"{TERM_NAME}: the stop carries the load on every step, no gate (got gate_by {term.gate_by!r})")
    margin = float(raw.get("margin", MARGIN_DEFAULT))
    ref = float(raw.get("ref_torque", REF_TORQUE_DEFAULT))
    lo = np.asarray(lower, dtype=np.float32)
    hi = np.asarray(upper, dtype=np.float32)
    if lo.shape != hi.shape or lo.ndim != 1 or lo.shape[0] != len(dof_names):
        raise ValueError(f"{TERM_NAME}: one lower and one upper position limit per joint (got {lo.shape}, {hi.shape}, {len(dof_names)} joints)")
    if not margin >= 0.0 or not ref > 0.0:
        raise ValueError(f"{TERM_NAME}: margin must be >= 0 and ref_torque > 0 (got {margin}, {ref})")
    if not np.all(hi - lo > 2.0 * margin):
        raise ValueError(f"{TERM_NAME}: a joint's range must be wider than twice the margin {margin}")
    knee = np.asarray([1.0 if "knee" in n else 0.0 for n in dof_names], dtype=np.float32)
    ankle = np.asarray([1.0 if "ankle" in n else 0.0 for n in dof_names], dtype=np.float32)
    return EndStopParams(lower=lo, upper=hi, margin=margin, ref_torque=ref, knee=knee, ankle=ankle)


def load(torques: jax.Array, dof_pos: jax.Array, lower: Any, upper: Any, margin: float, ref_torque: float) -> jax.Array:
    tau = torques.astype(jnp.float32)
    q = dof_pos.astype(jnp.float32)
    lo = jnp.asarray(lower, dtype=jnp.float32)
    hi = jnp.asarray(upper, dtype=jnp.float32)
    at_lower = q <= lo + float(margin)
    at_upper = q >= hi - float(margin)
    into = jnp.where(at_lower, jnp.maximum(-tau, 0.0), 0.0) + jnp.where(at_upper, jnp.maximum(tau, 0.0), 0.0)
    return jnp.square(into / float(ref_torque)).astype(jnp.float32)


def accumulate(params: EndStopParams, total: jax.Array | None, torques: jax.Array, dof_pos: jax.Array) -> jax.Array:
    x = load(torques, dof_pos, params.lower, params.upper, params.margin, params.ref_torque)
    return x if total is None else total + x


def update(params: EndStopParams, total: jax.Array, substeps: int) -> Dict[str, jax.Array]:
    x = total / float(substeps)
    knee = jnp.asarray(params.knee, dtype=jnp.float32)[None, :]
    ankle = jnp.asarray(params.ankle, dtype=jnp.float32)[None, :]
    return {VALUE_KEY: jnp.sum(x, axis=-1).astype(jnp.float32), KNEE_KEY: jnp.sum(x * knee, axis=-1).astype(jnp.float32),
            ANKLE_KEY: jnp.sum(x * ankle, axis=-1).astype(jnp.float32)}


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    zeros = jnp.zeros((int(num_envs),), dtype=jnp.float32)
    return {VALUE_KEY: zeros, KNEE_KEY: zeros, ANKLE_KEY: zeros}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {"es_value": finite_mean(state[VALUE_KEY]), "es_knee": finite_mean(state[KNEE_KEY]), "es_ankle": finite_mean(state[ANKLE_KEY]),
            "es_share": jnp.mean((state[VALUE_KEY] > 0.0).astype(jnp.float32))}


def penalty_end_stop_load(task: Any, internal_state: Mapping[str, Any], margin: float = MARGIN_DEFAULT,
                          ref_torque: float = REF_TORQUE_DEFAULT) -> jax.Array:
    """Return the sum over joints of (torque into a position limit / ref_torque)^2."""
    if VALUE_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the env's value (the env writes it with the term)")
    return internal_state[VALUE_KEY]


REWARD_TERMS = {TERM_NAME: penalty_end_stop_load}
