from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

TERM_NAME = "sim_to_real_torso_low"
DROP_KEY = "torso_drop"  # [N] m, positive below the nominal height
NOMINAL_M = 0.766
BAND_M = 0.03
FULL_M = 0.12
WALKING_TOLD_M_S = 0.1


@dataclasses.dataclass(frozen=True)
class TorsoLowParams:
    nominal: float = NOMINAL_M
    band: float = BAND_M
    full: float = FULL_M


def params_from_spec(reward_spec: Any) -> TorsoLowParams | None:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return None
    raw = dict(term.params or {})
    unknown = set(raw) - {"nominal", "band", "full"}
    if unknown:
        raise ValueError(f"{TERM_NAME}: unknown params {sorted(unknown)} (nominal, band, full)")
    p = TorsoLowParams(**{k: float(v) for k, v in raw.items()})
    if not (p.nominal > 0.0 and 0.0 <= p.band < p.full):
        raise ValueError(f"{TERM_NAME}: needs nominal > 0 and 0 <= band < full, got {p}")
    return p


def sole_bottoms(sole: jax.Array) -> jax.Array:
    """Return the lowest z of each foot's sole points. sole: [N, 2, 9, 3], result: [N, 2]."""
    return jnp.min(sole[..., 2], axis=-1)


def ground_z(sole: jax.Array, contact: jax.Array) -> jax.Array:
    """Return the mean sole bottom of the feet in contact, else the lower foot's. Shape [N]."""
    z = sole_bottoms(sole)
    on = contact.astype(z.dtype)
    n = jnp.sum(on, axis=-1)
    stance = jnp.sum(on * z, axis=-1) / jnp.maximum(n, 1.0)
    return jnp.where(n > 0.0, stance, jnp.min(z, axis=-1))


def drop(torso_z: jax.Array, sole: jax.Array, contact: jax.Array, nominal: float) -> jax.Array:
    return (jnp.float32(nominal) - (torso_z - ground_z(sole, contact))).astype(jnp.float32)


def penalty(d: jax.Array, band: float, full: float) -> jax.Array:
    """Return 0 up to band, the squared share of the way to full, and 1 beyond. Shape [N]."""
    x = jnp.clip((d - float(band)) / (float(full) - float(band)), 0.0, 1.0)
    return x * x


def sim_to_real_torso_low(task: Any, internal_state: Mapping[str, Any], nominal: float = NOMINAL_M, band: float = BAND_M,
                  full: float = FULL_M) -> jax.Array:
    if DROP_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the drop env.py writes before the reward (sim_to_real's state on the corridor)")
    return penalty(internal_state[DROP_KEY], band, full)


REWARD_TERMS = {TERM_NAME: sim_to_real_torso_low}


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {DROP_KEY: jnp.zeros((num_envs,), dtype=jnp.float32)}


def log_terms(d: jax.Array, told_xy: jax.Array) -> Dict[str, jax.Array]:
    walking = jnp.sqrt(jnp.sum(told_xy * told_xy, axis=-1)) > WALKING_TOLD_M_S
    w = walking.astype(jnp.float32)
    return {"torso_drop_sum": jnp.mean(w * d), "torso_drop_n": jnp.mean(w)}


def torso_drop_shares(values: Mapping[str, float]) -> Dict[str, float] | None:
    n = values.get("Env/torso_drop_n")
    if n is None or float(n) <= 0.0:
        return None
    return {"torso_drop_m": float(values["Env/torso_drop_sum"]) / float(n)}
