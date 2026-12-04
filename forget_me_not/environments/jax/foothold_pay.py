from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

from forget_me_not.environments.jax import post_room as post_room_module

TERM_NAME = "foothold_pay"

CONTACT_KEY = "fh_contact"
BOX_KEY = "fh_box"  # stone under each foot, -1 = none
BEST_KEY = "fh_best"
PAY_KEY = "fh_pay"
TOUCH_KEY = "fh_touch"
SCORE_KEY = "fh_score"
KEYS = (CONTACT_KEY, BOX_KEY, BEST_KEY, PAY_KEY, TOUCH_KEY, SCORE_KEY)


@dataclasses.dataclass(frozen=True)
class FootholdPayParams:
    pad: float = post_room_module.OH_PAD_DEFAULT  # m, padding of the sole outline


def params_from_spec(reward_spec: Any) -> FootholdPayParams | None:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return None
    raw = dict(term.params or {})
    unknown = set(raw) - {"pad"}
    if unknown:
        raise ValueError(f"{TERM_NAME}: unknown params {sorted(unknown)} (pad)")
    p = FootholdPayParams(**{k: float(v) for k, v in raw.items()})
    if not p.pad >= 0.0:
        raise ValueError(f"{TERM_NAME}: needs pad >= 0, got {p}")
    if float(term.weight) <= 0.0:
        raise ValueError(f"{TERM_NAME}: a pay, its weight must be > 0 (got {term.weight})")
    return p


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {CONTACT_KEY: jnp.ones((n, 2), dtype=bool), BOX_KEY: jnp.full((n, 2), -1, dtype=jnp.int32), BEST_KEY: jnp.zeros((n, 2)),
            PAY_KEY: jnp.zeros((n,)), TOUCH_KEY: jnp.zeros((n,)), SCORE_KEY: jnp.zeros((n,))}


def _cover(centre: jax.Array, half_extent: jax.Array, half_room: jax.Array) -> jax.Array:
    lo = jnp.maximum(centre - half_extent, -half_room)
    hi = jnp.minimum(centre + half_extent, half_room)
    return jnp.clip((hi - lo) / jnp.maximum(2.0 * half_extent, 1e-6), 0.0, 1.0)


def score(p: FootholdPayParams, side: Mapping[str, jax.Array], room: Mapping[str, jax.Array]) -> jax.Array:
    """Return how well the sole fits on its stone, from 0 to 1. Shape [N, 2]."""
    length, width = post_room_module.oh_half_len(p.pad), post_room_module.oh_half_w()
    c, s = side["cos_along"], side["sin_along"]
    e_along = length * c + width * s
    e_lat = length * s + width * c
    cov_along = _cover(side["centre_along"], e_along, side["half_along"] + room["forced_along"])
    cov_lat = _cover(side["centre_lat"], e_lat, side["half_lat"] + room["forced_lat"])
    return jnp.clip(2.0 * cov_along * cov_lat - 1.0, 0.0, 1.0).astype(jnp.float32)


def update(p: FootholdPayParams, state: Mapping[str, jax.Array], side: Mapping[str, jax.Array], room: Mapping[str, jax.Array]
           ) -> Dict[str, jax.Array]:
    contact = side["contact"]
    touchdown = contact & ~state[CONTACT_KEY]
    box = side["box"]
    on_post = side["on_stone"] & (box >= 0)
    on_other = contact & ~side["on_stone"]
    s = jnp.where(on_post, score(p, side, room), 0.0)
    td_post = touchdown & on_post
    same = box == state[BOX_KEY]
    # A repeated touchdown on the same stone pays only the gain over its best score there
    paid = jnp.where(td_post, jnp.where(same, jnp.maximum(s - state[BEST_KEY], 0.0), s), 0.0)
    new_box = jnp.where(td_post, box, jnp.where(touchdown & on_other, -1, state[BOX_KEY]))
    new_best = jnp.where(td_post, jnp.where(same, jnp.maximum(state[BEST_KEY], s), s), jnp.where(touchdown & on_other, 0.0, state[BEST_KEY]))
    return {CONTACT_KEY: contact, BOX_KEY: new_box.astype(jnp.int32), BEST_KEY: new_best.astype(jnp.float32),
            PAY_KEY: jnp.sum(paid, axis=-1).astype(jnp.float32), TOUCH_KEY: jnp.sum(td_post.astype(jnp.float32), axis=-1),
            SCORE_KEY: jnp.sum(jnp.where(td_post, s, 0.0), axis=-1).astype(jnp.float32)}


def foothold_pay(task: Any, internal_state: Mapping[str, Any], pad: float = post_room_module.OH_PAD_DEFAULT) -> jax.Array:
    """Reward each touchdown on a stone with the score of the sole's fit, summed over the feet."""
    if PAY_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the foothold pay's state (the env writes it with the term and the post room)")
    return internal_state[PAY_KEY]


REWARD_TERMS = {TERM_NAME: foothold_pay}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {"fh_touchdowns": jnp.mean(state[TOUCH_KEY]), "fh_score_sum": jnp.mean(state[SCORE_KEY]), "fh_paid": jnp.mean(state[PAY_KEY])}
