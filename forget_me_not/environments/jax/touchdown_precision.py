from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

TERM_NAME = "touchdown_precision_pay"

SEEN_KEY = "tp_seen"  # [N, 2, B] stones that each foot already stood on
FLOWN_KEY = "tp_flown"  # [N, 2] the foot was in the air before
PHASE_KEY = "tp_phase"
PAY_KEY = "tp_pay"
LAND_KEY = "tp_land"
DIST_KEY = "tp_dist"
KEYS = (SEEN_KEY, FLOWN_KEY, PHASE_KEY, PAY_KEY, LAND_KEY, DIST_KEY)

SIGMA_DEFAULT = 0.5


@dataclasses.dataclass(frozen=True)
class TouchdownPrecisionParams:
    sigma: float = SIGMA_DEFAULT  # kernel width in stone half sizes
    first_post: int = 3  # index of the first box that is a stone


def params_from_spec(reward_spec: Any, first_post: int) -> TouchdownPrecisionParams | None:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return None
    raw = dict(term.params or {})
    unknown = set(raw) - {"sigma"}
    if unknown:
        raise ValueError(f"{TERM_NAME}: unknown params {sorted(unknown)} (sigma)")
    p = TouchdownPrecisionParams(sigma=float(raw.get("sigma", SIGMA_DEFAULT)), first_post=int(first_post))
    if not p.sigma > 0.0:
        raise ValueError(f"{TERM_NAME}: needs sigma > 0, got {p}")
    if float(term.weight) <= 0.0:
        raise ValueError(f"{TERM_NAME}: a pay, its weight must be > 0 (got {term.weight})")
    if term.gate_by is not None:
        raise ValueError(f"{TERM_NAME}: an event pay outside the walk gate, gate_by must be null (got {term.gate_by})")
    return p


def initial_state(num_envs: int, num_boxes: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {SEEN_KEY: jnp.zeros((n, 2, num_boxes), dtype=bool), FLOWN_KEY: jnp.zeros((n, 2), dtype=bool),
            PHASE_KEY: jnp.full((n,), -1, dtype=jnp.int32), PAY_KEY: jnp.zeros((n,)), LAND_KEY: jnp.zeros((n,)),
            DIST_KEY: jnp.zeros((n,))}


def distance(side: Mapping[str, jax.Array]) -> jax.Array:
    """Return the offset of the sole centre from the stone centre in half sizes. Shape [N, 2]."""
    u_lat = side["centre_lat"] / jnp.maximum(side["half_lat"], 1e-3)
    u_along = side["centre_along"] / jnp.maximum(side["half_along"], 1e-3)
    return jnp.sqrt(u_lat * u_lat + u_along * u_along)


def score(p: TouchdownPrecisionParams, side: Mapping[str, jax.Array]) -> jax.Array:
    d = distance(side)
    return jnp.exp(-(d * d) / (p.sigma * p.sigma)).astype(jnp.float32)


def update(p: TouchdownPrecisionParams, state: Mapping[str, jax.Array], side: Mapping[str, jax.Array],
           phase: jax.Array | None = None) -> Dict[str, jax.Array]:
    """Return the next state. Each stone rewards each foot once per phase of the task command."""
    seen = state[SEEN_KEY]
    num_boxes = seen.shape[-1]
    contact = side["contact"]
    box = side["box"]
    on_post = contact & side["on_stone"] & (box >= p.first_post)
    if phase is None:
        phase_now = state[PHASE_KEY]
        changed = jnp.zeros(phase_now.shape, dtype=bool)
    else:
        phase_now = phase.astype(jnp.int32)
        changed = (phase_now != state[PHASE_KEY]) & (state[PHASE_KEY] >= 0)
    seen = jnp.where(changed[:, None, None], False, seen)
    hot = (jnp.arange(num_boxes)[None, None, :] == box[..., None]) & on_post[..., None]
    was_seen = jnp.any(seen & hot, axis=-1)
    new = on_post & ~was_seen
    paid_mask = new & state[FLOWN_KEY] & ~changed[:, None]
    s = score(p, side)
    paid = jnp.where(paid_mask, s, 0.0)
    dist = jnp.where(paid_mask, distance(side), 0.0)
    return {SEEN_KEY: seen | hot, FLOWN_KEY: state[FLOWN_KEY] | ~contact, PHASE_KEY: phase_now,
            PAY_KEY: jnp.sum(paid, axis=-1).astype(jnp.float32), LAND_KEY: jnp.sum(paid_mask.astype(jnp.float32), axis=-1),
            DIST_KEY: jnp.sum(dist, axis=-1).astype(jnp.float32)}


def touchdown_precision_pay(task: Any, internal_state: Mapping[str, Any], sigma: float = SIGMA_DEFAULT) -> jax.Array:
    """Return the sum over the feet of the landing scores of this time step. Shape [N]."""
    if PAY_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the touchdown precision state (the env writes it with the term and the side measure)")
    return internal_state[PAY_KEY]


REWARD_TERMS = {TERM_NAME: touchdown_precision_pay}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {"tp_landings": jnp.mean(state[LAND_KEY]), "tp_score_sum": jnp.mean(state[PAY_KEY]), "tp_dist_sum": jnp.mean(state[DIST_KEY])}
