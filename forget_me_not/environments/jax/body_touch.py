"""Touch tests of the robot's capsules and a carried box against contact-free obstacles."""

from __future__ import annotations

import dataclasses
from typing import Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

ROBOT_COLLISION_GROUP = 3  # MJCF group of the collision geoms
TINY = 1.0e-12  # squared length of a point segment
PALM_PAD_SUFFIX = "_palm_collision"
BOX_COLLIDER_SUFFIX = "_box_contact"


@dataclasses.dataclass(frozen=True)
class RobotCapsules:
    geom_ids: np.ndarray
    half_lengths: np.ndarray  # [G] 0 for a sphere
    radii: np.ndarray
    names: Tuple[str, ...]

    @classmethod
    def from_model(cls, mj_model: mujoco.MjModel, robot_bodies: Sequence[int]) -> "RobotCapsules":
        bodies = {int(body) for body in robot_bodies}
        ids, halves, radii, names = [], [], [], []
        for geom in range(mj_model.ngeom):
            if int(mj_model.geom_bodyid[geom]) not in bodies or int(mj_model.geom_group[geom]) != ROBOT_COLLISION_GROUP:
                continue
            kind = int(mj_model.geom_type[geom])
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                halves.append(0.0)
            elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                halves.append(float(mj_model.geom_size[geom][1]))
            elif kind == int(mujoco.mjtGeom.mjGEOM_BOX) and name.endswith(PALM_PAD_SUFFIX):
                # The capsule of the hand stands for the palm pads in the touch test
                continue
            elif name.endswith(BOX_COLLIDER_SUFFIX):
                # The collision capsules stand for the box colliders in the touch test
                continue
            else:
                raise NotImplementedError(f"body_touch: robot collision geom {geom} is a {mujoco.mjtGeom(kind).name}, not a sphere or capsule")
            ids.append(geom)
            radii.append(float(mj_model.geom_size[geom][0]))
            names.append(mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom) or str(geom))
        if not ids:
            raise ValueError("body_touch: no robot collision geoms (group 3) on the given bodies")
        return cls(geom_ids=np.asarray(ids, dtype=np.int32), half_lengths=np.asarray(halves, dtype=np.float32),
                   radii=np.asarray(radii, dtype=np.float32), names=tuple(names))


def robot_bodies(mj_model: mujoco.MjModel, root_body: int) -> np.ndarray:
    inside = []
    for body in range(mj_model.nbody):
        ancestor = body
        while ancestor not in (0, root_body):
            ancestor = int(mj_model.body_parentid[ancestor])
        if ancestor == root_body:
            inside.append(body)
    return np.asarray(inside, dtype=np.int32)


def capsule_segments(capsules: RobotCapsules, geom_xpos: jax.Array, geom_xmat: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the two segment ends of each capsule in the world frame. Shape [N, G, 3] each."""
    ids = jnp.asarray(capsules.geom_ids)
    centre = jnp.take(geom_xpos, ids, axis=1)
    axis = jnp.take(geom_xmat, ids, axis=1)[..., :, 2]
    half = jnp.asarray(capsules.half_lengths)[None, :, None]
    return centre - half * axis, centre + half * axis


def _point_rectangle_distance(px: jax.Array, py: jax.Array, hx: jax.Array, hy: jax.Array) -> jax.Array:
    dx = jnp.maximum(jnp.abs(px) - hx, 0.0)
    dy = jnp.maximum(jnp.abs(py) - hy, 0.0)
    return jnp.sqrt(dx * dx + dy * dy)


def segment_rectangle_distance(ax: jax.Array, ay: jax.Array, bx: jax.Array, by: jax.Array, hx: jax.Array, hy: jax.Array) -> jax.Array:
    """Return the distance from a segment to a rectangle in the rectangle's frame, 0 at overlap."""
    distance = jnp.minimum(_point_rectangle_distance(ax, ay, hx, hy), _point_rectangle_distance(bx, by, hx, hy))
    ex, ey = bx - ax, by - ay
    length2 = ex * ex + ey * ey
    safe = jnp.where(length2 > TINY, length2, 1.0)
    for sx, sy in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
        cx, cy = sx * hx, sy * hy
        t = jnp.clip(((cx - ax) * ex + (cy - ay) * ey) / safe, 0.0, 1.0)
        qx, qy = ax + t * ex - cx, ay + t * ey - cy
        distance = jnp.minimum(distance, jnp.sqrt(qx * qx + qy * qy))
    # Liang-Barsky clip of the segment against both slabs
    enter, leave = jnp.zeros_like(distance), jnp.ones_like(distance)
    for p, e, h in ((ax, ex, hx), (ay, ey, hy)):
        parallel = jnp.abs(e) < 1.0e-9
        safe_e = jnp.where(parallel, 1.0, e)
        t0, t1 = (-h - p) / safe_e, (h - p) / safe_e
        low, high = jnp.minimum(t0, t1), jnp.maximum(t0, t1)
        within = jnp.abs(p) <= h
        low = jnp.where(parallel, jnp.where(within, -jnp.inf, jnp.inf), low)
        high = jnp.where(parallel, jnp.where(within, jnp.inf, -jnp.inf), high)
        enter, leave = jnp.maximum(enter, low), jnp.minimum(leave, high)
    return jnp.where(enter <= leave, 0.0, distance)


def _to_box_frames(x: jax.Array, y: jax.Array, box_positions: jax.Array, box_cos: jax.Array, box_sin: jax.Array) -> Tuple[jax.Array, jax.Array]:
    dx = x[:, :, None] - box_positions[:, None, :, 0]
    dy = y[:, :, None] - box_positions[:, None, :, 1]
    return box_cos[:, None, :] * dx + box_sin[:, None, :] * dy, box_cos[:, None, :] * dy - box_sin[:, None, :] * dx


def capsule_box_clearance(a: jax.Array, b: jax.Array, radii: jax.Array, box_positions: jax.Array, box_half_sizes: jax.Array,
                          box_yaws: jax.Array) -> jax.Array:
    """Return each capsule's clearance to each upright box, negative at overlap. Shape [N, G, B]."""
    cosine, sine = jnp.cos(box_yaws), jnp.sin(box_yaws)
    ax, ay = _to_box_frames(a[..., 0], a[..., 1], box_positions, cosine, sine)
    bx, by = _to_box_frames(b[..., 0], b[..., 1], box_positions, cosine, sine)
    hx = box_half_sizes[:, None, :, 0]
    hy = box_half_sizes[:, None, :, 1]
    return segment_rectangle_distance(ax, ay, bx, by, hx, hy) - jnp.asarray(radii)[None, :, None]


def capsules_touch_boxes(a: jax.Array, b: jax.Array, radii: jax.Array, box_positions: jax.Array, box_half_sizes: jax.Array,
                         box_yaws: jax.Array) -> jax.Array:
    return jnp.any(capsule_box_clearance(a, b, radii, box_positions, box_half_sizes, box_yaws) < 0.0, axis=(1, 2))


def _yaw_of(quat_wxyz: jax.Array) -> jax.Array:
    w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rotate(quat_wxyz: jax.Array, vec: jax.Array) -> jax.Array:
    w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
    vx, vy, vz = vec[..., 0], vec[..., 1], vec[..., 2]
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return jnp.stack([vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)], axis=-1)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Footprint:
    centre: jax.Array
    yaw: jax.Array
    half: jax.Array  # [N, 2] along and across the yaw
    z_low: jax.Array
    z_high: jax.Array


def carried_box_footprint(position: jax.Array, quat_wxyz: jax.Array, half_size: Sequence[float] | jax.Array) -> Footprint:
    """Return the rectangle along the box's yaw that holds its projection, and its height range."""
    yaw = _yaw_of(quat_wxyz)
    along = jnp.stack([jnp.cos(yaw), jnp.sin(yaw)], axis=-1)
    across = jnp.stack([-jnp.sin(yaw), jnp.cos(yaw)], axis=-1)
    reach_along = jnp.zeros_like(yaw)
    reach_across = jnp.zeros_like(yaw)
    reach_z = jnp.zeros_like(yaw)
    per_world = isinstance(half_size, jax.Array) and half_size.ndim == 2
    for index in range(3):
        if per_world:
            axis = _rotate(quat_wxyz, half_size * jnp.asarray(np.eye(3, dtype=np.float32)[index]))
        else:
            unit = np.zeros(3, dtype=np.float32)
            unit[index] = float(half_size[index])
            axis = _rotate(quat_wxyz, jnp.broadcast_to(jnp.asarray(unit), position.shape))
        reach_along = reach_along + jnp.abs(axis[..., 0] * along[..., 0] + axis[..., 1] * along[..., 1])
        reach_across = reach_across + jnp.abs(axis[..., 0] * across[..., 0] + axis[..., 1] * across[..., 1])
        reach_z = reach_z + jnp.abs(axis[..., 2])
    return Footprint(centre=position[..., :2], yaw=yaw, half=jnp.stack([reach_along, reach_across], axis=-1),
                     z_low=position[..., 2] - reach_z, z_high=position[..., 2] + reach_z)


def footprint_touches_boxes(footprint: Footprint, box_positions: jax.Array, box_half_sizes: jax.Array, box_yaws: jax.Array) -> jax.Array:
    cos1, sin1 = jnp.cos(footprint.yaw)[:, None], jnp.sin(footprint.yaw)[:, None]
    cos2, sin2 = jnp.cos(box_yaws), jnp.sin(box_yaws)
    h1x, h1y = footprint.half[:, None, 0], footprint.half[:, None, 1]
    h2x, h2y = box_half_sizes[..., 0], box_half_sizes[..., 1]
    dx = box_positions[..., 0] - footprint.centre[:, None, 0]
    dy = box_positions[..., 1] - footprint.centre[:, None, 1]
    separated = jnp.zeros(box_yaws.shape, dtype=bool)
    for ux, uy in ((cos1, sin1), (-sin1, cos1), (cos2, sin2), (-sin2, cos2)):
        reach1 = h1x * jnp.abs(ux * cos1 + uy * sin1) + h1y * jnp.abs(-ux * sin1 + uy * cos1)
        reach2 = h2x * jnp.abs(ux * cos2 + uy * sin2) + h2y * jnp.abs(-ux * sin2 + uy * cos2)
        separated = separated | (jnp.abs(dx * ux + dy * uy) > reach1 + reach2)
    return ~separated
