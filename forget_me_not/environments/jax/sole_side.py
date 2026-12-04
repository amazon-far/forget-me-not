from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import foothold as foothold_module

SIDE_PARAM = "side_margin"
TERM_NAME = "sim_to_real_side_margin"

SIDE_KEY = "sm_side"
ON_STONE_KEY = "sm_on_stone"
KEYS = (SIDE_KEY, ON_STONE_KEY)
DEFICIT_CAP = 1.5


@dataclasses.dataclass(frozen=True)
class SideParams:
    side_pad: float = 0.003  # m, added to the outline's sides
    stone_max_side: float = 0.75  # m, larger boxes are no stones

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "SideParams":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"side_margin: unknown params {sorted(unknown)}")
        out = cls(**{k: float(v) for k, v in params.items()})
        if out.side_pad < 0.0 or out.stone_max_side <= 0.0:
            raise ValueError(f"side_margin: side_pad >= 0 and stone_max_side > 0: {out}")
        return out


def spec_from_config(config: Any) -> SideParams | None:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    params = (term.params or {}) if term is not None else {}
    if SIDE_PARAM not in params:
        return None
    return SideParams.from_params(dict(params[SIDE_PARAM] or {}))


def outline(side_pad: float) -> np.ndarray:
    """Return the sole outline with its side points moved out by side_pad. Shape [8, 3]."""
    points = np.array(foothold_module.SOLE_OUTLINE, dtype=np.float32)
    points[:, 1] += np.sign(points[:, 1]) * side_pad
    return points


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {SIDE_KEY: jnp.full((num_envs, 2), foothold_module.MARGIN_CAP_M), ON_STONE_KEY: jnp.zeros((num_envs, 2), dtype=bool)}


def reset_state(num_envs: int) -> Dict[str, jax.Array]:
    return initial_state(num_envs)


def _yaw(quat_wxyz: jax.Array) -> jax.Array:
    w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def measure(p: SideParams, box_pos: jax.Array, box_half: jax.Array, box_cos: jax.Array, box_sin: jax.Array, feet_pos: jax.Array,
            feet_quat_wxyz: jax.Array) -> Dict[str, jax.Array]:
    """Return each foot's side margin (m) on its stance stone, with the stone's index and size."""
    from forget_me_not.environments.jax.arena import query_height_oriented

    cap = foothold_module.MARGIN_CAP_M
    sole9 = foothold_module.sole_points(feet_pos, feet_quat_wxyz)
    h9 = query_height_oriented(box_pos, box_half, box_cos, box_sin, sole9[..., :2])
    h9 = jnp.where(jnp.isfinite(h9), h9, foothold_module.NO_GROUND_M)
    contact = jnp.min(sole9[..., 2] - h9, axis=-1) <= foothold_module.CONTACT_M
    top = jnp.max(h9, axis=-1)
    btop = box_pos[..., 2] + box_half[..., 2]
    surface = btop[:, None, :] >= top[..., None] - foothold_module.SUPPORT_TOL_M

    # The stance stone is the smallest surface box that holds the sole's centre
    cx, cy = box_pos[:, None, :, 0], box_pos[:, None, :, 1]
    c, s_ = box_cos[:, None, :], box_sin[:, None, :]
    hx, hy = box_half[:, None, :, 0], box_half[:, None, :, 1]
    px, py = sole9[:, :, 8, 0:1], sole9[:, :, 8, 1:2]
    lx, ly = c * (px - cx) + s_ * (py - cy), c * (py - cy) - s_ * (px - cx)
    under = surface & (jnp.abs(lx) <= hx) & (jnp.abs(ly) <= hy)
    side = 2.0 * jnp.minimum(hx, hy)
    best = jnp.argmin(jnp.where(under, side, jnp.inf), axis=-1)
    any_under = jnp.any(under, axis=-1)
    smallest = jnp.min(jnp.where(under, side, jnp.inf), axis=-1)
    stone = ~any_under | (smallest < p.stone_max_side)
    on_stone = contact & stone

    def pick(a: jax.Array) -> jax.Array:
        return jnp.take_along_axis(jnp.broadcast_to(a, under.shape), best[..., None], axis=-1)[..., 0]

    bcx, bcy, bc, bs, bhx, bhy = pick(cx), pick(cy), pick(c), pick(s_), pick(hx), pick(hy)
    # Sideways is the stone axis nearest to the foot's lateral axis
    rel = _yaw(feet_quat_wxyz) - jnp.arctan2(bs, bc)
    lat_is_x = jnp.abs(jnp.sin(rel)) > jnp.abs(jnp.cos(rel))
    ux, uy = jnp.where(lat_is_x, bc, -bs), jnp.where(lat_is_x, bs, bc)
    half_lat = jnp.where(lat_is_x, bhx, bhy)

    local = jnp.asarray(outline(p.side_pad))
    q = feet_quat_wxyz[:, :, None, :]
    v = jnp.broadcast_to(local[None, None], feet_pos.shape[:2] + local.shape)
    points = feet_pos[:, :, None, :] + foothold_module.rotate_wxyz(q, v)
    u = (points[..., 0] - bcx[..., None]) * ux[..., None] + (points[..., 1] - bcy[..., None]) * uy[..., None]
    reach = jnp.stack([jnp.max(u, axis=-1), jnp.max(-u, axis=-1)], axis=-1)
    margins = half_lat[..., None] - reach  # [N, 2, 2], one per side
    # A side counts as an edge only where the surface ends past it
    centre_u = (sole9[:, :, 8, 0] - bcx) * ux + (sole9[:, :, 8, 1] - bcy) * uy
    sign = jnp.asarray([1.0, -1.0])
    shift = sign * (half_lat[..., None] + foothold_module.EDGE_PROBE_M) - centre_u[..., None]
    probe = jnp.stack([sole9[:, :, 8, None, 0] + shift * ux[..., None], sole9[:, :, 8, None, 1] + shift * uy[..., None]], axis=-1)
    ph = query_height_oriented(box_pos, box_half, box_cos, box_sin, probe)
    ph = jnp.where(jnp.isfinite(ph), ph, foothold_module.NO_GROUND_M)
    goes_on = ph >= top[..., None] - foothold_module.SUPPORT_TOL_M
    margin = jnp.min(jnp.where(goes_on, cap, margins), axis=-1)
    # A sole centre over a gap gets the margin minus cap
    margin = jnp.where(any_under, jnp.minimum(margin, cap), -cap)
    vx, vy = jnp.where(lat_is_x, -bs, bc), jnp.where(lat_is_x, bc, bs)
    centre_along = (sole9[:, :, 8, 0] - bcx) * vx + (sole9[:, :, 8, 1] - bcy) * vy
    cos_rel, sin_rel = jnp.abs(jnp.cos(rel)), jnp.abs(jnp.sin(rel))
    return {"side": jnp.where(on_stone, margin, cap).astype(jnp.float32), "on_stone": on_stone, "contact": contact,
            "box": jnp.where(any_under, best, -1).astype(jnp.int32), "half_lat": half_lat,
            "half_along": jnp.where(lat_is_x, bhy, bhx), "lat_is_x": lat_is_x,
            "centre_lat": centre_u, "centre_along": centre_along,
            "cos_along": jnp.where(lat_is_x, sin_rel, cos_rel), "sin_along": jnp.where(lat_is_x, cos_rel, sin_rel)}


def update(measured: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    return {SIDE_KEY: measured["side"], ON_STONE_KEY: measured["on_stone"]}


def sim_to_real_side_margin(task: Any, internal_state: Mapping[str, Any], margin: float = 0.035, post_room: bool = False) -> jax.Array:
    """Return the summed squared side-margin deficit of the feet on a stone. Shape [N]."""
    if SIDE_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the side-margin state (the locomotion command's params '{SIDE_PARAM}')")
    if float(margin) <= 0.0:
        raise ValueError(f"{TERM_NAME}: margin > 0, got {margin}")
    side = internal_state[SIDE_KEY]
    if post_room:
        from forget_me_not.environments.jax import post_room as post_room_module  # noqa: PLC0415

        side = post_room_module.side_margin(internal_state, side, margin)
    value = jnp.square(jnp.clip((float(margin) - side) / float(margin), 0.0, DEFICIT_CAP))
    return jnp.sum(jnp.where(internal_state[ON_STONE_KEY], value, 0.0), axis=-1)


REWARD_TERMS = {TERM_NAME: sim_to_real_side_margin}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    on = state[ON_STONE_KEY]
    count = jnp.maximum(jnp.sum(on.astype(jnp.float32)), 1.0)
    side = state[SIDE_KEY]
    return {"side_mean": jnp.sum(jnp.where(on, side, 0.0)) / count,
            "side_lt1": jnp.sum((on & (side < 0.01)).astype(jnp.float32)) / count,
            "side_lt2": jnp.sum((on & (side < 0.02)).astype(jnp.float32)) / count}
