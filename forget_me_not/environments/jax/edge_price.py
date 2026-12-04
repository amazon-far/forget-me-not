"""Penalty for a foot that descends toward a stone edge, and a log of landings near an edge."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

from forget_me_not.environments.jax import calm_walk as calm_walk_module
from forget_me_not.environments.jax import foothold as foothold_module
from forget_me_not.environments.jax import sole_side as sole_side_module

APPROACH_TERM = "penalty_stone_edge_approach"
LOG_PARAM = "edge_price_edge_log"
EDGE_LOG_M = 0.04

PREV_KEY = "edge_price_prev_sole"
VALID_KEY = "edge_price_prev_valid"
RAW_KEY = "edge_price_approach_raw"
PRICED_KEY = "edge_price_approach_priced"
APPROACH_KEYS = (PREV_KEY, VALID_KEY, RAW_KEY, PRICED_KEY)
HOME_COUNT_KEY = "edge_price_home_count"
HOME_TD_KEY = "edge_price_home_td"
HOME_EDGE_KEY = "edge_price_home_edge"
HOME1_TD_KEY = "edge_price_home1_td"
HOME1_EDGE_KEY = "edge_price_home1_edge"
LOG_KEYS = (HOME_COUNT_KEY, HOME_TD_KEY, HOME_EDGE_KEY, HOME1_TD_KEY, HOME1_EDGE_KEY)
HOME_PHASE = 2


@dataclasses.dataclass(frozen=True)
class ApproachParams:
    m0: float = 0.06  # distance to the stone edge where the penalty starts (m)
    off_u: float = 1.5  # edge measure of a sole over no surface
    lead_max_s: float = 0.1
    fade_m: float = 0.08
    first_post: int = 3  # first box index that is a stone


def params_from_spec(reward_spec: Any, first_post: int) -> ApproachParams | None:
    term = next((t for t in (getattr(reward_spec, "terms", None) or ()) if t.name == APPROACH_TERM), None)
    if term is None:
        return None
    raw = dict(term.params or {})
    unknown = set(raw) - {"m0", "off_u", "lead_max_s", "fade_m"}
    if unknown:
        raise ValueError(f"{APPROACH_TERM}: unknown params {sorted(unknown)}")
    if float(term.weight) >= 0.0:
        raise ValueError(f"{APPROACH_TERM}: a price, its weight must be < 0 (got {term.weight})")
    if term.gate_by is not None:
        raise ValueError(f"{APPROACH_TERM}: a price outside the walk gate, gate_by must be null (got {term.gate_by})")
    d = ApproachParams()
    p = ApproachParams(m0=float(raw.get("m0", d.m0)), off_u=float(raw.get("off_u", d.off_u)),
                       lead_max_s=float(raw.get("lead_max_s", d.lead_max_s)), fade_m=float(raw.get("fade_m", d.fade_m)), first_post=int(first_post))
    if p.m0 <= 0.0 or p.off_u < 0.0 or p.lead_max_s < 0.0 or p.fade_m <= 0.0:
        raise ValueError(f"{APPROACH_TERM}: needs m0 > 0, off_u >= 0, lead_max_s >= 0, fade_m > 0, got {p}")
    return p


def log_on(loco_params: Mapping[str, Any] | None) -> bool:
    value = (loco_params or {}).get(LOG_PARAM, False)
    if not isinstance(value, bool):
        raise ValueError(f"{LOG_PARAM} must be true or false, got {value!r}")
    return value


def approach_initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {PREV_KEY: jnp.zeros((n, 2, 3), dtype=jnp.float32), VALID_KEY: jnp.zeros((n,), dtype=bool),
            RAW_KEY: jnp.zeros((n,), dtype=jnp.float32), PRICED_KEY: jnp.zeros((n,), dtype=jnp.float32)}


def log_initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {HOME_COUNT_KEY: jnp.zeros((n,), dtype=jnp.int32), HOME_TD_KEY: jnp.zeros((n,), dtype=jnp.float32),
            HOME_EDGE_KEY: jnp.zeros((n,), dtype=jnp.float32), HOME1_TD_KEY: jnp.zeros((n,), dtype=jnp.float32),
            HOME1_EDGE_KEY: jnp.zeros((n,), dtype=jnp.float32)}


def approach_u(p: ApproachParams, side: Mapping[str, jax.Array]) -> jax.Array:
    """Return the edge measure of each sole: 0 inside a stone, 1 at its edge. Shape [N, 2]."""
    on_post = side["box"] >= p.first_post
    u_post = jnp.clip((p.m0 - calm_walk_module.margin(side)) / p.m0, 0.0, 1.0)
    return jnp.where(side["box"] < 0, p.off_u, jnp.where(on_post, u_post, 0.0)).astype(jnp.float32)


def approach_update(p: ApproachParams, state: Mapping[str, jax.Array], side_params: Any, box_pos: jax.Array, box_half: jax.Array,
                    box_cos: jax.Array, box_sin: jax.Array, feet_pos: jax.Array, feet_quat_wxyz: jax.Array, contact: jax.Array,
                    dt: float) -> Dict[str, jax.Array]:
    """Return the penalty state of this time step from the predicted landing point of each sole."""
    from forget_me_not.environments.jax.arena import query_height_oriented

    centre = foothold_module.sole_points(feet_pos, feet_quat_wxyz)[:, :, 8, :].astype(jnp.float32)
    valid = state[VALID_KEY][:, None, None]
    step = jnp.where(valid, centre - state[PREV_KEY], 0.0)
    velocity_xy = step[..., :2] / float(dt)
    descent = jnp.maximum(-step[..., 2] / float(dt), 0.0)

    def clearance_at(lead):
        moved = feet_pos + jnp.concatenate((lead[..., None] * velocity_xy, jnp.zeros_like(step[..., 2:])), axis=-1)
        sole9 = foothold_module.sole_points(moved, feet_quat_wxyz)
        h9 = query_height_oriented(box_pos, box_half, box_cos, box_sin, sole9[..., :2])
        h9 = jnp.where(jnp.isfinite(h9), h9, foothold_module.NO_GROUND_M)
        return moved, jnp.min(sole9[..., 2] - h9, axis=-1)

    # Time until the sole lands, at most lead_max_s
    cap = jnp.full(descent.shape, float(p.lead_max_s), dtype=jnp.float32)
    _, clear_ahead = clearance_at(cap)
    lead = jnp.where(descent > 0.0, jnp.clip(clear_ahead / jnp.maximum(descent, 1e-6), 0.0, float(p.lead_max_s)), cap)
    moved, clearance = clearance_at(lead)
    side = sole_side_module.measure(side_params, box_pos, box_half, box_cos, box_sin, moved, feet_quat_wxyz)
    fade = jnp.clip(1.0 - clearance / p.fade_m, 0.0, 1.0)
    descending = valid[..., 0] & (step[..., 2] < 0.0)
    active = ~contact & descending
    u = approach_u(p, side)
    paid = jnp.where(active, fade * u * u, 0.0)
    return {PREV_KEY: centre, VALID_KEY: jnp.ones_like(state[VALID_KEY]), RAW_KEY: jnp.sum(paid, axis=-1).astype(jnp.float32),
            PRICED_KEY: jnp.sum((paid > 0.0).astype(jnp.float32), axis=-1)}


def log_update(edge: calm_walk_module.EdgeParams, state: Mapping[str, jax.Array], side: Mapping[str, jax.Array], phase: jax.Array) -> Dict[str, jax.Array]:
    """Return the new log state. Call it with the state before calm_walk.edge_update."""
    contact = side["contact"]
    landing = contact & ~state[calm_walk_module.EDGE_CONTACT_KEY] & (state[calm_walk_module.EDGE_AIR_KEY] >= edge.air_steps)
    off = side["box"] < 0
    stone = (side["on_stone"] & (side["box"] >= edge.first_post)) | off
    home = (phase == HOME_PHASE)[:, None]
    td = landing & stone & home
    edge_step = td & (off | (calm_walk_module.margin(side) < EDGE_LOG_M))
    count = state[HOME_COUNT_KEY]
    # The first landing on a stone on the way back, the left foot when both feet land together
    first = td & (count == 0)[:, None]
    first = first & ~jnp.stack((jnp.zeros_like(first[:, 0]), first[:, 0]), axis=-1)
    n_td = jnp.sum(td.astype(jnp.int32), axis=-1)
    return {HOME_COUNT_KEY: (count + n_td).astype(jnp.int32), HOME_TD_KEY: n_td.astype(jnp.float32),
            HOME_EDGE_KEY: jnp.sum(edge_step.astype(jnp.float32), axis=-1),
            HOME1_TD_KEY: jnp.sum(first.astype(jnp.float32), axis=-1),
            HOME1_EDGE_KEY: jnp.sum((first & edge_step).astype(jnp.float32), axis=-1)}


def penalty_stone_edge_approach(task: Any, internal_state: Mapping[str, Any], m0: float = 0.06, off_u: float = 1.5, lead_max_s: float = 0.1,
                                fade_m: float = 0.08) -> jax.Array:
    """Return the edge penalty summed over the descending feet. Shape [N]."""
    if RAW_KEY not in internal_state:
        raise ValueError(f"{APPROACH_TERM} needs its state (the env writes it with the term and the side measure)")
    return internal_state[RAW_KEY]


REWARD_TERMS = {APPROACH_TERM: penalty_stone_edge_approach}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    out = {}
    if RAW_KEY in state:
        out.update(edge_price_approach_raw=jnp.mean(state[RAW_KEY]), edge_price_approach_priced=jnp.mean(state[PRICED_KEY]))
    if HOME_TD_KEY in state:
        out.update(edge_price_home_td=jnp.mean(state[HOME_TD_KEY]), edge_price_home_edge=jnp.mean(state[HOME_EDGE_KEY]),
                   edge_price_home1_td=jnp.mean(state[HOME1_TD_KEY]), edge_price_home1_edge=jnp.mean(state[HOME1_EDGE_KEY]))
    return out
