"""Shift the foot placement penalties so that the best placement on a small stone costs nothing."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import foothold as foothold_module

# The same key turns the allowance on in the locomotion command and in a reward term
ROOM_PARAM = "post_room"
TERM_PARAM = "post_room"
TERMS = ("sim_to_real_edge", "sim_to_real_side_margin", "sim_to_real_overhang")

EDGE_ROOM_KEY = "pr_edge_room"
SIDE_ROOM_KEY = "pr_side_room"
OH_REL_KEY = "pr_oh_rel"
PAIR_KEY = "pr_pair"
KEYS = (EDGE_ROOM_KEY, SIDE_ROOM_KEY, OH_REL_KEY, PAIR_KEY)
MARGIN_CAP_M = 1.0  # allowance of a foot that is not on a stone

OH_PAD_DEFAULT = 0.005


def oh_half_len(pad: float) -> float:
    pts = np.asarray(foothold_module.SOLE_OUTLINE)
    return float(0.5 * ((pts[:, 0].max() + pad) - (pts[:, 0].min() - pad)))


def oh_half_w() -> float:
    return float(np.abs(np.asarray(foothold_module.SOLE_OUTLINE)[:, 1]).max())


def side_half(side_pad: float) -> float:
    return oh_half_w() + float(side_pad)


@dataclasses.dataclass(frozen=True)
class RoomParams:
    pair_spacing: float = 0.15  # distance between two feet on one stone (m)
    pair_relief_min_lat: float = 0.0  # smallest stone width that gets the two-feet allowance (m)

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "RoomParams":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"post_room: unknown params {sorted(unknown)}")
        out = cls(**{k: float(v) for k, v in params.items()})
        if not out.pair_spacing >= 0.0 or not out.pair_relief_min_lat >= 0.0:
            raise ValueError(f"post_room: pair_spacing >= 0 and pair_relief_min_lat >= 0, got {out}")
        return out


def spec_from_config(config: Any) -> RoomParams | None:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    params = (term.params or {}) if term is not None else {}
    if ROOM_PARAM not in params:
        return None
    return RoomParams.from_params(dict(params[ROOM_PARAM] or {}))


def term_uses_room(term: Any) -> bool:
    return term.name in TERMS and bool((term.params or {}).get(TERM_PARAM, False))


def room(p: RoomParams, side: Mapping[str, jax.Array], oh_pad: float, side_pad: float) -> Dict[str, jax.Array]:
    """Return the allowances of both feet from the measurements of sole_side.measure."""
    box = side["box"]
    # Feet in contact on a stone, with the foot centre over it
    on = side["on_stone"] & (box >= 0)
    pair = on[:, 0] & on[:, 1] & (box[:, 0] == box[:, 1])
    h_lat, h_along = side["half_lat"], side["half_along"]
    relief = pair[:, None]
    if p.pair_relief_min_lat > 0.0:
        relief = relief & (2.0 * h_lat >= float(p.pair_relief_min_lat))
    room_lat = h_lat - jnp.where(relief, 0.5 * float(p.pair_spacing), 0.0)
    edge = jnp.where(on, jnp.minimum(h_along, room_lat), MARGIN_CAP_M)
    side_room = jnp.where(on, room_lat - side_half(side_pad), MARGIN_CAP_M)
    forced_along = jnp.where(on, jnp.maximum(oh_half_len(oh_pad) - h_along, 0.0), 0.0)
    forced_lat = jnp.where(on, jnp.maximum(oh_half_w() - room_lat, 0.0), 0.0)
    return {"edge": edge.astype(jnp.float32), "side": side_room.astype(jnp.float32), "forced_along": forced_along.astype(jnp.float32),
            "forced_lat": forced_lat.astype(jnp.float32), "pair": pair, "room_lat": room_lat.astype(jnp.float32)}


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {EDGE_ROOM_KEY: jnp.full((n, 2), MARGIN_CAP_M, dtype=jnp.float32), SIDE_ROOM_KEY: jnp.full((n, 2), MARGIN_CAP_M, dtype=jnp.float32),
            OH_REL_KEY: jnp.zeros((n, 2), dtype=jnp.float32), PAIR_KEY: jnp.zeros((n,), dtype=bool)}


def edge_margin(internal_state: Mapping[str, Any], margin_measured: jax.Array, margin: float) -> jax.Array:
    if EDGE_ROOM_KEY not in internal_state:
        raise ValueError(f"sim_to_real_edge with {TERM_PARAM} needs the room state (the locomotion command's params '{ROOM_PARAM}')")
    return margin_measured + jnp.maximum(float(margin) - internal_state[EDGE_ROOM_KEY], 0.0)


def side_margin(internal_state: Mapping[str, Any], side_measured: jax.Array, margin: float) -> jax.Array:
    if SIDE_ROOM_KEY not in internal_state:
        raise ValueError(f"sim_to_real_side_margin with {TERM_PARAM} needs the room state (the locomotion command's params '{ROOM_PARAM}')")
    return side_measured + jnp.maximum(float(margin) - internal_state[SIDE_ROOM_KEY], 0.0)


def overhang(internal_state: Mapping[str, Any]) -> jax.Array:
    if OH_REL_KEY not in internal_state:
        raise ValueError(f"sim_to_real_overhang with {TERM_PARAM} needs the room state (the locomotion command's params '{ROOM_PARAM}')")
    return internal_state[OH_REL_KEY]
