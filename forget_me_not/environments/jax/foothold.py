from __future__ import annotations

from typing import Dict

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import terrain as terrain_module

# Sole outline in the ankle-roll link frame (m): toe, heel, corners, widest points
SOLE_OUTLINE = np.asarray([[0.140, 0.0, -0.035], [-0.062, 0.0, -0.035],
                           [0.125, 0.026, -0.035], [0.125, -0.026, -0.035],
                           [-0.046, 0.026, -0.035], [-0.046, -0.026, -0.035],
                           [0.075, 0.034, -0.035], [0.075, -0.034, -0.035]], dtype=np.float32)
SOLE_CENTRE = np.asarray([0.039, 0.0, -0.035], dtype=np.float32)  # m, origin of the edge margin
CONTACT_M = 0.02
SUPPORT_TOL_M = 0.03  # a sole point is supported down to this below the highest ground
EDGE_PROBE_M = 0.01
MARGIN_CAP_M = 0.10
NO_GROUND_M = -10.0


def rotate_wxyz(quat: jax.Array, vec: jax.Array) -> jax.Array:
    w = quat[..., 0:1]
    u = quat[..., 1:4]
    t = 2.0 * jnp.cross(u, vec)
    return vec + w * t + jnp.cross(u, t)


def signed_pitch(quat_wxyz: jax.Array) -> jax.Array:
    """Return the body's lean along its own heading in rad, positive forward. Shape [N]."""
    w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
    hx, hy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)
    norm = jnp.sqrt(hx * hx + hy * hy) + 1e-9
    zx, zy, zz = 2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)
    return jnp.arctan2((zx * hx + zy * hy) / norm, zz)


def signed_roll(quat_wxyz: jax.Array) -> jax.Array:
    """Return the body's lean to its own left in rad, positive left. Shape [N]."""
    w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
    hx, hy = 1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)
    norm = jnp.sqrt(hx * hx + hy * hy) + 1e-9
    zx, zy, zz = 2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)
    return jnp.arctan2((-zx * hy + zy * hx) / norm, zz)


def tilt(quat_wxyz: jax.Array) -> jax.Array:
    x, y = quat_wxyz[..., 1], quat_wxyz[..., 2]
    return jnp.arccos(jnp.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))


def sole_points(feet_pos: jax.Array, feet_quat_wxyz: jax.Array) -> jax.Array:
    """Return the sole outline and centre of both feet in the world frame. Shape [N, 2, 9, 3]."""
    local = jnp.asarray(np.concatenate([SOLE_OUTLINE, SOLE_CENTRE[None]], axis=0))
    q = feet_quat_wxyz[:, :, None, :]
    v = jnp.broadcast_to(local[None, None], feet_pos.shape[:2] + local.shape)
    return feet_pos[:, :, None, :] + rotate_wxyz(q, v)


def _heights(box_pos: jax.Array, box_half: jax.Array, xy: jax.Array) -> jax.Array:
    h = terrain_module.query_height(box_pos, box_half, xy)
    return jnp.where(jnp.isfinite(h), h, NO_GROUND_M)


def foothold(box_pos: jax.Array, box_half: jax.Array, sole: jax.Array) -> Dict[str, jax.Array]:
    """Return the foothold of both feet as a dict of [N, 2] arrays.

    Keys: clear (m), contact, top (m), margin to the edge (m), off (unsupported share), box."""
    n = sole.shape[0]
    h = _heights(box_pos, box_half, sole[..., :2])
    clear = jnp.min(sole[..., 2] - h, axis=-1)
    top = jnp.max(h, axis=-1)
    supported = h[..., :8] >= top[..., None] - SUPPORT_TOL_M
    off = 1.0 - jnp.mean(supported.astype(jnp.float32), axis=-1)

    # Margin of the sole centre to the edges of the stance surface
    p = sole[:, :, 8, :2]
    cx, cy = box_pos[:, None, :, 0], box_pos[:, None, :, 1]
    hx, hy = box_half[:, None, :, 0], box_half[:, None, :, 1]
    btop = (box_pos[..., 2] + box_half[..., 2])[:, None, :]
    px, py = p[..., 0:1], p[..., 1:2]
    surface = btop >= top[..., None] - SUPPORT_TOL_M
    dx, dy = jnp.abs(px - cx), jnp.abs(py - cy)
    inside = surface & (dx <= hx) & (dy <= hy)
    inner = jnp.minimum(hx - dx, hy - dy)
    best = jnp.argmax(jnp.where(inside, inner, -jnp.inf), axis=-1)
    any_inside = jnp.any(inside, axis=-1)

    def pick(a: jax.Array) -> jax.Array:
        return jnp.take_along_axis(jnp.broadcast_to(a, inside.shape), best[..., None], axis=-1)[..., 0]

    bcx, bcy, bhx, bhy = pick(cx), pick(cy), pick(hx), pick(hy)
    p0, p1 = p[..., 0], p[..., 1]
    # Distances of the sole centre to the +x, -x, +y and -y edges of its box
    sides = jnp.stack([bcx + bhx - p0, p0 - (bcx - bhx), bcy + bhy - p1, p1 - (bcy - bhy)], axis=-1)
    ex = jnp.asarray([1.0, -1.0, 0.0, 0.0])
    ey = jnp.asarray([0.0, 0.0, 1.0, -1.0])
    # Probe just past each edge. A box that continues the surface there means that it is no edge.
    reach = sides + EDGE_PROBE_M
    probe = jnp.stack([p0[..., None] + reach * ex, p1[..., None] + reach * ey], axis=-1)
    ph = _heights(box_pos, box_half, probe.reshape(n, 8, 2)).reshape(n, 2, 4)
    goes_on = ph >= top[..., None] - SUPPORT_TOL_M
    inner_margin = jnp.min(jnp.where(goes_on, MARGIN_CAP_M, sides), axis=-1)
    gap = jnp.sqrt(jnp.square(jnp.maximum(dx - hx, 0.0)) + jnp.square(jnp.maximum(dy - hy, 0.0)))
    outer_margin = -jnp.min(jnp.where(surface, gap, jnp.inf), axis=-1)
    margin = jnp.where(any_inside, inner_margin, jnp.maximum(outer_margin, -MARGIN_CAP_M))
    margin = jnp.minimum(margin, MARGIN_CAP_M)
    return {"clear": clear, "contact": clear <= CONTACT_M, "top": top, "margin": margin, "off": off,
            "box": jnp.where(any_inside, best, -1).astype(jnp.int32)}


def flat_foothold(sole: jax.Array, heights: jax.Array) -> Dict[str, jax.Array]:
    h = jnp.nan_to_num(heights, nan=-1.0e3)
    clear = jnp.min(sole[..., 2] - h, axis=-1)
    top = jnp.max(h, axis=-1)
    supported = h[..., :8] >= top[..., None] - SUPPORT_TOL_M
    off = 1.0 - jnp.mean(supported.astype(jnp.float32), axis=-1)
    return {"clear": clear, "contact": clear <= CONTACT_M, "top": top, "margin": jnp.full(clear.shape, MARGIN_CAP_M),
            "off": off, "box": jnp.full(clear.shape, -1, dtype=jnp.int32)}


def swing_height(sole: jax.Array, contact: jax.Array) -> jax.Array:
    """Return the height of each swing foot over the stance foot (m) and the single-support mask."""
    low = jnp.min(sole[..., 2], axis=-1)
    over = jnp.stack([low[:, 0] - low[:, 1], low[:, 1] - low[:, 0]], axis=-1)
    single = jnp.stack([~contact[:, 0] & contact[:, 1], ~contact[:, 1] & contact[:, 0]], axis=-1)
    return jnp.where(single, over, 0.0), single


def early_liftoffs(contact_prev: jax.Array, contact: jax.Array) -> jax.Array:
    """Return the count of feet that lift off while the other foot is in the air. Shape [N]."""
    other_air = jnp.stack([~contact[:, 1], ~contact[:, 0]], axis=-1)
    events = contact_prev & ~contact & other_air
    return jnp.sum(events.astype(jnp.float32), axis=-1)


def edge_deficit(margin: jax.Array, contact: jax.Array, margin_m: float) -> jax.Array:
    d = jnp.clip((margin_m - margin) / margin_m, 0.0, 2.0)
    return jnp.sum(jnp.where(contact, d, 0.0), axis=-1)
