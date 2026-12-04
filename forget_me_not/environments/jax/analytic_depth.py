"""Depth images by analytic ray intersection with boxes, spheres, capsules, cylinders and planes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from holosoma.simulator.mujoco.backends.analytic_depth import (
    analytic_geom_ids,
    camera_rays,
    fit_mesh_primitives,
)

# Below these values a ray counts as parallel to a face or an axis
TINY = 1.0e-9
TINY_RADIAL = 1.0e-12
TINY_AXIS = 1.0e-12


@dataclass(frozen=True)
class _SlotGroup:
    geom_ids: np.ndarray
    fit_pos: np.ndarray  # [S, 3], centre in the geom frame
    fit_mat: np.ndarray  # [S, 3, 3], geom frame to primitive frame
    fit_size: np.ndarray
    is_mesh: np.ndarray  # [S], True where fit_size replaces geom_size
    rgb: np.ndarray


# Matrix products are written out by hand. A float32 dot on the GPU runs at reduced precision,
# which is too coarse for a ray that grazes a surface
def _matvec(mat: jnp.ndarray, x: jnp.ndarray, y: jnp.ndarray, z: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
    return tuple(mat[..., i, 0] * x + mat[..., i, 1] * y + mat[..., i, 2] * z for i in range(3))


def _mat_vec(mat: jnp.ndarray, vec: jnp.ndarray) -> jnp.ndarray:
    return jnp.stack([mat[..., i, 0] * vec[..., 0] + mat[..., i, 1] * vec[..., 1] + mat[..., i, 2] * vec[..., 2] for i in range(3)], axis=-1)


def _mat_mat(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return jnp.stack([jnp.stack([a[..., i, 0] * b[..., 0, j] + a[..., i, 1] * b[..., 1, j] + a[..., i, 2] * b[..., 2, j] for j in range(3)], axis=-1) for i in range(3)], axis=-2)


def _inverse3(m: jnp.ndarray) -> jnp.ndarray:
    a, b, c = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    d, e, f = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    g, h, i = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    co = ((e * i - f * h, c * h - b * i, b * f - c * e),
          (f * g - d * i, a * i - c * g, c * d - a * f),
          (d * h - e * g, b * g - a * h, a * e - b * d))
    det = a * co[0][0] + b * co[1][0] + c * co[2][0]
    return jnp.stack([jnp.stack([co[r][k] / det for k in range(3)], axis=-1) for r in range(3)], axis=-2)


def _slab(p: jnp.ndarray, d: jnp.ndarray, half: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    safe = jnp.where(jnp.abs(d) < TINY, 1.0, d)
    t0 = (-half - p) / safe
    t1 = (half - p) / safe
    lo = jnp.minimum(t0, t1)
    hi = jnp.maximum(t0, t1)
    parallel = jnp.abs(d) < TINY
    inside = jnp.abs(p) <= half
    lo = jnp.where(parallel, jnp.where(inside, -jnp.inf, jnp.inf), lo)
    hi = jnp.where(parallel, jnp.where(inside, jnp.inf, -jnp.inf), hi)
    return lo, hi


def _ray_box(p, d, size):
    enter = -jnp.inf
    exit_ = jnp.inf
    for axis in range(3):
        lo, hi = _slab(p[axis], d[axis], size[axis])
        enter = jnp.maximum(enter, lo)
        exit_ = jnp.minimum(exit_, hi)
    return jnp.where((enter >= 0.0) & (enter <= exit_), enter, jnp.inf)


def ray_box_span(p, d, size):
    """Return (enter, exit) of the line p + t d through the box. A miss has enter > exit."""
    enter = -jnp.inf
    exit_ = jnp.inf
    for axis in range(3):
        lo, hi = _slab(p[axis], d[axis], size[axis])
        enter = jnp.maximum(enter, lo)
        exit_ = jnp.minimum(exit_, hi)
    return enter, exit_


def box_near_clamp_mask(cam_xpos, cam_xmat, box_xpos, box_xmat, box_half, rays, cosine, near):
    """Return True where a ray meets the box before the near plane or from inside. Shape [N, P]."""
    to_local = jnp.swapaxes(box_xmat, -1, -2)
    origin = _mat_vec(to_local, cam_xpos - box_xpos)
    rotation = _mat_mat(to_local, cam_xmat)
    direction = _matvec(rotation[:, None, :, :], rays[:, 0], rays[:, 1], rays[:, 2])
    point = tuple(origin[:, axis][:, None] for axis in range(3))
    extent = tuple(box_half[:, axis][:, None] for axis in range(3))
    enter, exit_ = ray_box_span(point, direction, extent)
    meets = (enter <= exit_) & (exit_ >= 0.0)
    return meets & (enter * cosine[None, :] < near)


def box_first_depth(cam_xpos, cam_xmat, box_xpos, box_xmat, box_half, rays, cosine):
    """Return (meets, depth) per pixel ray. depth is 0 from inside the box and inf for a miss."""
    to_local = jnp.swapaxes(box_xmat, -1, -2)
    origin = _mat_vec(to_local, cam_xpos - box_xpos)
    rotation = _mat_mat(to_local, cam_xmat)
    direction = _matvec(rotation[:, None, :, :], rays[:, 0], rays[:, 1], rays[:, 2])
    point = tuple(origin[:, axis][:, None] for axis in range(3))
    extent = tuple(box_half[:, axis][:, None] for axis in range(3))
    enter, exit_ = ray_box_span(point, direction, extent)
    meets = (enter <= exit_) & (exit_ >= 0.0)
    first = jnp.maximum(enter, 0.0) * cosine[None, :]
    return meets, jnp.where(meets, first, jnp.inf)


def _ray_sphere(p, d, radius):
    a = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    b = d[0] * p[0] + d[1] * p[1] + d[2] * p[2]
    c = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] - radius * radius
    disc = b * b - a * c
    root = jnp.sqrt(jnp.maximum(disc, 0.0))
    t = (-b - root) / a
    return jnp.where((disc >= 0.0) & (t >= 0.0), t, jnp.inf)


def _ray_capsule(p, d, radius, half_length):
    axial = jnp.clip(p[2], -half_length, half_length)
    inside = p[0] * p[0] + p[1] * p[1] + (p[2] - axial) * (p[2] - axial) < radius * radius
    a = d[0] * d[0] + d[1] * d[1]
    b = d[0] * p[0] + d[1] * p[1]
    c = p[0] * p[0] + p[1] * p[1] - radius * radius
    disc = b * b - a * c
    safe_a = jnp.where(a > TINY_RADIAL, a, 1.0)
    side = (-b - jnp.sqrt(jnp.maximum(disc, 0.0))) / safe_a
    hit = (a > TINY_RADIAL) & (disc >= 0.0) & (side >= 0.0) & (jnp.abs(p[2] + side * d[2]) <= half_length)
    t = jnp.where(hit, side, jnp.inf)
    for sign in (-1.0, 1.0):
        cap = _ray_sphere((p[0], p[1], p[2] - sign * half_length), d, radius)
        on_outer_hemisphere = sign * (p[2] + cap * d[2]) >= half_length
        t = jnp.minimum(t, jnp.where(jnp.isfinite(cap) & on_outer_hemisphere, cap, jnp.inf))
    return jnp.where(inside, jnp.inf, t)


def _ray_cylinder(p, d, radius, half_length):
    inside = (jnp.abs(p[2]) < half_length) & (p[0] * p[0] + p[1] * p[1] < radius * radius)
    a = d[0] * d[0] + d[1] * d[1]
    b = d[0] * p[0] + d[1] * p[1]
    c = p[0] * p[0] + p[1] * p[1] - radius * radius
    disc = b * b - a * c
    safe_a = jnp.where(a > TINY_RADIAL, a, 1.0)
    side = (-b - jnp.sqrt(jnp.maximum(disc, 0.0))) / safe_a
    hit = (a > TINY_RADIAL) & (disc >= 0.0) & (side >= 0.0) & (jnp.abs(p[2] + side * d[2]) <= half_length)
    t = jnp.where(hit, side, jnp.inf)
    axial_parallel = jnp.abs(d[2]) > TINY_AXIS
    safe_dz = jnp.where(axial_parallel, d[2], 1.0)
    for sign in (-1.0, 1.0):
        cap = (sign * half_length - p[2]) / safe_dz
        x = p[0] + cap * d[0]
        y = p[1] + cap * d[1]
        on_cap = axial_parallel & (cap >= 0.0) & (x * x + y * y <= radius * radius)
        t = jnp.minimum(t, jnp.where(on_cap, cap, jnp.inf))
    return jnp.where(inside, jnp.inf, t)


def _ray_plane(p, d, size):
    approaching = d[2] < -TINY_AXIS
    safe_dz = jnp.where(approaching, d[2], -1.0)
    t = -p[2] / safe_dz
    x = p[0] + t * d[0]
    y = p[1] + t * d[1]
    inside_x = (size[0] <= 0.0) | (jnp.abs(x) <= size[0])
    inside_y = (size[1] <= 0.0) | (jnp.abs(y) <= size[1])
    return jnp.where(approaching & (t >= 0.0) & inside_x & inside_y, t, jnp.inf)


_INTERSECTORS = {
    int(mujoco.mjtGeom.mjGEOM_BOX): (_ray_box, 3),
    int(mujoco.mjtGeom.mjGEOM_SPHERE): (lambda p, d, s: _ray_sphere(p, d, s[0]), 1),
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): (lambda p, d, s: _ray_capsule(p, d, s[0], s[1]), 2),
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): (lambda p, d, s: _ray_cylinder(p, d, s[0], s[1]), 2),
    int(mujoco.mjtGeom.mjGEOM_PLANE): (_ray_plane, 2),
}


def _onepass() -> bool:
    import os

    return os.environ.get("HOLOSOMA_RENDER_ONEPASS", "1") == "1"


# Unit direction towards the light in the world frame
RGBD_LIGHT = tuple(float(x) for x in np.array([0.3, 0.2, 1.0]) / np.linalg.norm([0.3, 0.2, 1.0]))
RGBD_AMBIENT = 0.35
RGBD_DIFFUSE = 0.65
# lambert: primitive normals, flat: unshaded, index: slot number, screen: normals from the image
RGBD_SHADINGS = ("lambert", "flat", "index", "screen")
RGBD_BACKGROUND = (0.1, 0.1, 0.2)
_DEFAULT_GEOM_RGBA = (0.5, 0.5, 0.5, 1.0)


def geom_colour(model: mujoco.MjModel, geom: int) -> np.ndarray:
    rgba = np.asarray(model.geom_rgba[geom], dtype=np.float32)
    matid = int(model.geom_matid[geom])
    if matid >= 0 and np.allclose(rgba, _DEFAULT_GEOM_RGBA):
        rgba = np.asarray(model.mat_rgba[matid], dtype=np.float32)
    return rgba[:3]


def _hit(p, d, t):
    return tuple(p[axis] + t * d[axis] for axis in range(3))


def _box_light(p, d, t, size, light):
    q = _hit(p, d, t)
    r = [jnp.abs(q[axis]) / jnp.maximum(size[axis], TINY) for axis in range(3)]
    s = [jnp.sign(q[axis]) * light[axis] for axis in range(3)]
    first = (r[0] >= r[1]) & (r[0] >= r[2])
    second = r[1] >= r[2]
    return jnp.where(first, s[0], jnp.where(second, s[1], s[2]))


def _sphere_light(p, d, t, size, light):
    q = _hit(p, d, t)
    return (q[0] * light[0] + q[1] * light[1] + q[2] * light[2]) / jnp.maximum(size[0], TINY)


def _capsule_light(p, d, t, size, light):
    q = _hit(p, d, t)
    axial = jnp.clip(q[2], -size[1], size[1])
    return (q[0] * light[0] + q[1] * light[1] + (q[2] - axial) * light[2]) / jnp.maximum(size[0], TINY)


def _cylinder_light(p, d, t, size, light):
    q = _hit(p, d, t)
    radial = jnp.sqrt(q[0] * q[0] + q[1] * q[1])
    on_cap = jnp.abs(jnp.abs(q[2]) - size[1]) < jnp.abs(radial - size[0])
    side = (q[0] * light[0] + q[1] * light[1]) / jnp.maximum(size[0], TINY)
    return jnp.where(on_cap, jnp.sign(q[2]) * light[2], side)


def _plane_light(p, d, t, size, light):
    return light[2] + 0.0 * t  # broadcast to the pixel shape


_NORMAL_LIGHT = {
    int(mujoco.mjtGeom.mjGEOM_BOX): _box_light,
    int(mujoco.mjtGeom.mjGEOM_SPHERE): _sphere_light,
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): _capsule_light,
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): _cylinder_light,
    int(mujoco.mjtGeom.mjGEOM_PLANE): _plane_light,
}


class JaxAnalyticDepth:
    """Render the depth image of one camera in every parallel environment from fitted primitives."""

    def __init__(
        self,
        model: mujoco.MjModel,
        cam_id: int,
        width: int,
        height: int,
        near: float,  # m
        far: float,  # m
        geoms: str = "visual",  # visual, primitives
        geom_ids: np.ndarray | None = None,
        cull_geom_ids: np.ndarray | None = None,
        cull_keep: int = 0,  # boxes of cull_geom_ids kept, 0 = all
    ) -> None:
        self.cam_id = int(cam_id)
        self.width, self.height = int(width), int(height)
        self.near, self.far = float(near), float(far)
        ids = analytic_geom_ids(model, geoms) if geom_ids is None else np.asarray(geom_ids, dtype=np.int32)

        slots: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, bool]]] = {}
        self.mesh_fits: dict[int, list[str]] = {}
        for geom in ids:
            geom = int(geom)
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                kind = int(model.geom_type[geom])
                slots.setdefault(kind, []).append((geom, np.zeros(3), np.eye(3), np.zeros(3), False))
                continue
            mesh = int(model.geom_dataid[geom])
            vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]].astype(np.float64)
            faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
            fits = fit_mesh_primitives(vertices, faces)
            for kind, centre, rotation, size in fits:
                slots.setdefault(int(kind), []).append((geom, centre, rotation, size, True))
            self.mesh_fits[geom] = [mujoco.mjtGeom(kind).name for kind, _, _, _ in fits]

        self.cull_ids, self.cull_keep = None, 0
        box_kind = int(mujoco.mjtGeom.mjGEOM_BOX)
        self._cull_kind = box_kind
        if cull_geom_ids is not None and int(cull_keep) > 0:
            cull = [int(g) for g in np.asarray(cull_geom_ids).reshape(-1)]
            entries = slots.get(box_kind, [])
            if sorted(e[0] for e in entries if e[0] in set(cull)) != sorted(cull):
                raise ValueError("cull_geom_ids: every culled geom must be a rendered box geom")
            keep = min(int(cull_keep), len(cull))
            if keep < len(cull):
                rest = [e for e in entries if e[0] not in set(cull)]
                slots[box_kind] = rest + [(cull[0], np.zeros(3), np.eye(3), np.zeros(3), False)] * keep
                self.cull_ids, self.cull_keep = np.asarray(cull, dtype=np.int32), keep

        self.groups: dict[int, _SlotGroup] = {}
        for kind, entries in sorted(slots.items()):
            if kind not in _INTERSECTORS:
                raise ValueError(f"the JAX analytic renderer cannot intersect {mujoco.mjtGeom(kind).name}")
            self.groups[kind] = _SlotGroup(
                geom_ids=np.array([e[0] for e in entries], dtype=np.int32),
                fit_pos=np.array([e[1] for e in entries], dtype=np.float32),
                fit_mat=np.array([e[2] for e in entries], dtype=np.float32),
                fit_size=np.array([e[3] for e in entries], dtype=np.float32),
                is_mesh=np.array([e[4] for e in entries], dtype=bool),
                rgb=np.array([geom_colour(model, e[0]) for e in entries], dtype=np.float32).reshape(-1, 3),
            )
        self.num_slots = sum(len(group.geom_ids) for group in self.groups.values())

        rays = camera_rays(self.width, self.height, float(model.cam_fovy[self.cam_id])).reshape(-1, 3)
        self._rays = jnp.asarray(rays)
        self._cosine = jnp.asarray(-rays[:, 2])  # [P], depth = ray distance * cosine
        self._limit = jnp.asarray(self.far / -rays[:, 2])
        self._cull_tan = (1.02 * float(np.max(np.abs(rays[:, 0] / rays[:, 2]))), 1.02 * float(np.max(np.abs(rays[:, 1] / rays[:, 2]))))
        self._cull_far = float(np.max(self.far / -rays[:, 2]))

    def slot_counts(self) -> dict[str, int]:
        return {mujoco.mjtGeom(kind).name: len(group.geom_ids) for kind, group in self.groups.items()}

    def _cull_scores(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size):
        cand = jnp.asarray(self.cull_ids)
        pos = jnp.take(geom_xpos, cand, axis=1)
        mat = jnp.take(geom_xmat, cand, axis=1)
        size = jnp.take(geom_size, cand, axis=1)
        if size.shape[0] == 1:
            size = jnp.broadcast_to(size, (pos.shape[0], *size.shape[1:]))
        rel = pos - cam_xpos[:, None, :]
        inverse = _inverse3(cam_xmat)
        q = _mat_vec(inverse[:, None], rel)

        # Upper bound of the largest singular value, by Gershgorin on m^T m
        def sigma(m):
            gram = _mat_mat(jnp.swapaxes(m, -1, -2), m)
            return jnp.sqrt(jnp.max(jnp.sum(jnp.abs(gram), axis=-1), axis=-1))

        # Test each box's bounding sphere against the view pyramid and the far limit
        radius = jnp.sqrt(jnp.sum(size * size, axis=-1))
        r = radius * sigma(inverse)[:, None] * 1.02 + 1.0e-3
        tx, ty = self._cull_tan
        nx, ny = 1.0 / np.sqrt(1.0 + tx * tx), 1.0 / np.sqrt(1.0 + ty * ty)
        x, y, z = q[..., 0], q[..., 1], q[..., 2]
        out = (z > r) | ((x + tx * z) * nx > r) | ((-x + tx * z) * nx > r) | ((y + ty * z) * ny > r) | ((-y + ty * z) * ny > r)
        distance = jnp.sqrt(jnp.sum(rel * rel, axis=-1)) - radius
        out = out | (distance > self._cull_far * sigma(cam_xmat)[:, None] * 1.02) | (pos[..., 2] < -1.0)
        return pos, mat, size, ~out, distance

    def cull_visible(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size) -> jnp.ndarray:
        """Return how many culled boxes pass the view test. Shape [N]."""
        return jnp.sum(self._cull_scores(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size)[3].astype(jnp.int32), axis=-1)

    def _culled_boxes(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size):
        pos, mat, size, in_view, distance = self._cull_scores(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size)
        score, sel = jax.lax.top_k(jnp.where(in_view, -distance, -jnp.inf), self.cull_keep)
        ok = jnp.isfinite(score)
        pos = jnp.take_along_axis(pos, sel[..., None], axis=1)
        mat = jnp.take_along_axis(mat, sel[..., None, None], axis=1)
        size = jnp.take_along_axis(size, sel[..., None], axis=1)
        # An empty slot becomes a tiny box beyond the far limit
        pos = jnp.where(ok[..., None], pos, cam_xpos[:, None, :] + 1.0e4)
        size = jnp.where(ok[..., None], size, 1.0e-3)
        return pos, mat, size

    def _slot_frames(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, group: _SlotGroup):
        ids = jnp.asarray(group.geom_ids)
        pos = jnp.take(geom_xpos, ids, axis=1)
        mat = jnp.take(geom_xmat, ids, axis=1)
        culled = self.cull_ids is not None and group is self.groups.get(self._cull_kind)
        if culled:
            # The group's last cull_keep slots take the nearest culled boxes in view
            k = self.cull_keep
            c_pos, c_mat, c_size = self._culled_boxes(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size)
            pos = jnp.concatenate([pos[:, :-k], c_pos], axis=1)
            mat = jnp.concatenate([mat[:, :-k], c_mat], axis=1)
        to_local = jnp.swapaxes(mat, -1, -2)
        origin = _mat_vec(to_local, cam_xpos[:, None, :] - pos)
        rotation = _mat_mat(to_local, cam_xmat[:, None])
        fit_mat = jnp.asarray(group.fit_mat)[None]
        origin = _mat_vec(fit_mat, origin - jnp.asarray(group.fit_pos))
        rotation = _mat_mat(fit_mat, rotation)
        size = jnp.take(geom_size, ids, axis=1)
        if size.shape[0] == 1:
            size = jnp.broadcast_to(size, (pos.shape[0], *size.shape[1:]))
        if culled:
            size = jnp.concatenate([size[:, :-k], c_size], axis=1)
        size = jnp.where(jnp.asarray(group.is_mesh)[None, :, None], jnp.asarray(group.fit_size)[None], size)
        return origin, rotation, size

    def _group_candidates(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, kind: int, group: _SlotGroup,
                          index: np.ndarray | None = None) -> jnp.ndarray:
        intersect, size_components = _INTERSECTORS[kind]
        origin, rotation, size = self._slot_frames(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, group)
        if index is not None:
            take = jnp.asarray(np.asarray(index, dtype=np.int32))
            origin, rotation, size = (jnp.take(x, take, axis=1) for x in (origin, rotation, size))
        rays = (self._rays[:, 0], self._rays[:, 1], self._rays[:, 2])
        direction = _matvec(jnp.moveaxis(rotation, 1, 0)[:, :, None, :, :], *rays)
        point = tuple(jnp.moveaxis(origin[..., axis], 1, 0)[:, :, None] for axis in range(3))
        extent = tuple(jnp.moveaxis(size[..., axis], 1, 0)[:, :, None] for axis in range(size_components))
        t = intersect(point, direction, extent)
        beyond_near = t * self._cosine[None, None, :] >= self.near
        return jnp.where(beyond_near, t, jnp.inf)

    def _onepass_minima(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, slot_mask: np.ndarray | None = None):
        num_envs = cam_xpos.shape[0]
        nearest = jnp.broadcast_to(self._limit[None, :], (num_envs, self._rays.shape[0]))
        nearest_masked = None if slot_mask is None else jnp.full_like(nearest, jnp.inf)
        offset = 0
        for kind, group in self.groups.items():
            count = len(group.geom_ids)
            mask = None if slot_mask is None else np.asarray(slot_mask[offset : offset + count], dtype=bool)
            if mask is None or not mask.any():
                nearest = jnp.minimum(nearest, jnp.min(self._group_candidates(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, kind, group), axis=0))
            elif mask.all():
                group_min = jnp.min(self._group_candidates(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, kind, group), axis=0)
                nearest, nearest_masked = jnp.minimum(nearest, group_min), jnp.minimum(nearest_masked, group_min)
            else:
                masked_min = jnp.min(self._group_candidates(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, kind, group, np.flatnonzero(mask)), axis=0)
                other_min = jnp.min(self._group_candidates(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, kind, group, np.flatnonzero(~mask)), axis=0)
                nearest = jnp.minimum(nearest, jnp.minimum(masked_min, other_min))
                nearest_masked = jnp.minimum(nearest_masked, masked_min)
            offset += count
        return nearest, nearest_masked

    def render(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size) -> jnp.ndarray:
        """Return the depth image in meters, inf where no primitive is hit. Shape [N, H, W]."""
        num_envs = cam_xpos.shape[0]
        if _onepass():
            nearest, _ = self._onepass_minima(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size)
            depth = jnp.where(nearest < self._limit[None, :], nearest * self._cosine[None, :], jnp.inf)
            return depth.reshape(num_envs, self.height, self.width)
        rays = (self._rays[:, 0], self._rays[:, 1], self._rays[:, 2])
        nearest = jnp.broadcast_to(self._limit[None, :], (num_envs, self._rays.shape[0]))
        for kind, group in self.groups.items():
            intersect, size_components = _INTERSECTORS[kind]
            origin, rotation, size = self._slot_frames(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, group)
            for slot in range(len(group.geom_ids)):
                direction = _matvec(rotation[:, slot, :, :][:, None, :, :], *rays)
                point = tuple(origin[:, slot, axis][:, None] for axis in range(3))
                extent = tuple(size[:, slot, axis][:, None] for axis in range(size_components))
                t = intersect(point, direction, extent)
                beyond_near = t * self._cosine[None, :] >= self.near
                nearest = jnp.minimum(nearest, jnp.where(beyond_near, t, jnp.inf))
        depth = jnp.where(nearest < self._limit[None, :], nearest * self._cosine[None, :], jnp.inf)
        return depth.reshape(num_envs, self.height, self.width)

    def render_split(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, slot_mask: np.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Return render's depth and whether each pixel's nearest hit is a slot of slot_mask."""
        slot_mask = np.asarray(slot_mask, dtype=bool)
        if slot_mask.shape != (self.num_slots,):
            raise ValueError(f"slot_mask must be [{self.num_slots}], got {slot_mask.shape}")
        num_envs = cam_xpos.shape[0]
        if _onepass():
            nearest, nearest_masked = self._onepass_minima(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, slot_mask)
            hit = nearest < self._limit[None, :]
            depth = jnp.where(hit, nearest * self._cosine[None, :], jnp.inf)
            masked = hit & (nearest_masked <= nearest)
            return depth.reshape(num_envs, self.height, self.width), masked.reshape(num_envs, self.height, self.width)
        rays = (self._rays[:, 0], self._rays[:, 1], self._rays[:, 2])
        nearest = jnp.broadcast_to(self._limit[None, :], (num_envs, self._rays.shape[0]))
        nearest_masked = jnp.full_like(nearest, jnp.inf)
        offset = 0
        for kind, group in self.groups.items():
            intersect, size_components = _INTERSECTORS[kind]
            origin, rotation, size = self._slot_frames(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, group)
            for slot in range(len(group.geom_ids)):
                direction = _matvec(rotation[:, slot, :, :][:, None, :, :], *rays)
                point = tuple(origin[:, slot, axis][:, None] for axis in range(3))
                extent = tuple(size[:, slot, axis][:, None] for axis in range(size_components))
                t = intersect(point, direction, extent)
                beyond_near = t * self._cosine[None, :] >= self.near
                candidate = jnp.where(beyond_near, t, jnp.inf)
                nearest = jnp.minimum(nearest, candidate)
                if slot_mask[offset + slot]:
                    nearest_masked = jnp.minimum(nearest_masked, candidate)
            offset += len(group.geom_ids)
        hit = nearest < self._limit[None, :]
        depth = jnp.where(hit, nearest * self._cosine[None, :], jnp.inf)
        masked = hit & (nearest_masked <= nearest)
        return depth.reshape(num_envs, self.height, self.width), masked.reshape(num_envs, self.height, self.width)

    def slot_geom_ids(self) -> np.ndarray:
        return np.concatenate([group.geom_ids for group in self.groups.values()]).astype(np.int32)

    def render_box_view(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, box_mask: np.ndarray, robot_mask: np.ndarray
                        ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Return the depth of all slots, of the box slots and of all slots but box and robot."""
        box_mask, robot_mask = np.asarray(box_mask, dtype=bool), np.asarray(robot_mask, dtype=bool)
        if box_mask.shape != (self.num_slots,) or robot_mask.shape != (self.num_slots,):
            raise ValueError(f"box_mask and robot_mask must be [{self.num_slots}]")
        num_envs = cam_xpos.shape[0]
        rays = (self._rays[:, 0], self._rays[:, 1], self._rays[:, 2])
        nearest = jnp.broadcast_to(self._limit[None, :], (num_envs, self._rays.shape[0]))
        nearest_box = jnp.full_like(nearest, jnp.inf)
        nearest_world = jnp.full_like(nearest, jnp.inf)
        offset = 0
        for kind, group in self.groups.items():
            intersect, size_components = _INTERSECTORS[kind]
            origin, rotation, size = self._slot_frames(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, group)
            for slot in range(len(group.geom_ids)):
                direction = _matvec(rotation[:, slot, :, :][:, None, :, :], *rays)
                point = tuple(origin[:, slot, axis][:, None] for axis in range(3))
                extent = tuple(size[:, slot, axis][:, None] for axis in range(size_components))
                t = intersect(point, direction, extent)
                beyond_near = t * self._cosine[None, :] >= self.near
                candidate = jnp.where(beyond_near, t, jnp.inf)
                nearest = jnp.minimum(nearest, candidate)
                if box_mask[offset + slot]:
                    nearest_box = jnp.minimum(nearest_box, candidate)
                elif not robot_mask[offset + slot]:
                    nearest_world = jnp.minimum(nearest_world, candidate)
            offset += len(group.geom_ids)
        limit = self._limit[None, :]

        def depth(t):
            return jnp.where(t < limit, t * self._cosine[None, :], jnp.inf).reshape(num_envs, self.height, self.width)

        return depth(nearest), depth(nearest_box), depth(nearest_world)

    def render_winner(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Return render's depth and each pixel's nearest slot [N, H, W], num_slots for no hit."""
        num_envs = cam_xpos.shape[0]
        rays = (self._rays[:, 0], self._rays[:, 1], self._rays[:, 2])
        nearest = jnp.broadcast_to(self._limit[None, :], (num_envs, self._rays.shape[0]))
        winner = jnp.full(nearest.shape, self.num_slots, dtype=jnp.int32)
        offset = 0
        for kind, group in self.groups.items():
            intersect, size_components = _INTERSECTORS[kind]
            origin, rotation, size = self._slot_frames(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, group)
            for slot in range(len(group.geom_ids)):
                direction = _matvec(rotation[:, slot, :, :][:, None, :, :], *rays)
                point = tuple(origin[:, slot, axis][:, None] for axis in range(3))
                extent = tuple(size[:, slot, axis][:, None] for axis in range(size_components))
                t = intersect(point, direction, extent)
                beyond_near = t * self._cosine[None, :] >= self.near
                candidate = jnp.where(beyond_near, t, jnp.inf)
                winner = jnp.where(candidate < nearest, offset + slot, winner)
                nearest = jnp.minimum(nearest, candidate)
            offset += len(group.geom_ids)
        hit = nearest < self._limit[None, :]
        depth = jnp.where(hit, nearest * self._cosine[None, :], jnp.inf)
        winner = jnp.where(hit, winner, self.num_slots)
        return depth.reshape(num_envs, self.height, self.width), winner.reshape(num_envs, self.height, self.width)

    def slot_rgb(self) -> np.ndarray:
        """Return each slot's model colour in slot order, then the background. Shape [S + 1, 3]."""
        return np.concatenate([g.rgb for g in self.groups.values()] + [np.asarray([RGBD_BACKGROUND], np.float32)]).astype(np.float32)

    def render_rgbd(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, shading: str = "lambert",
                    ray_matrix=None, slot_rgb=None, light=None, ambient=None, diffuse=None):
        """Return render's depth [N, H, W] and the colour [N, H, W, 3] in [0, 1]."""
        if shading not in RGBD_SHADINGS:
            raise ValueError(f"render_rgbd: shading must be one of {RGBD_SHADINGS}, got {shading!r}")
        num_envs = cam_xpos.shape[0]
        rays = (self._rays[:, 0], self._rays[:, 1], self._rays[:, 2])
        nearest = jnp.broadcast_to(self._limit[None, :], (num_envs, self._rays.shape[0]))
        if slot_rgb is None:
            colour = [jnp.full(nearest.shape, value, dtype=jnp.float32) for value in RGBD_BACKGROUND]
        else:
            colour = [jnp.broadcast_to(slot_rgb[:, self.num_slots, c][:, None], nearest.shape) for c in range(3)]
        by_index = shading in ("index", "screen")
        winner = jnp.full(nearest.shape, self.num_slots, dtype=jnp.int32) if by_index else None
        slot_offset = 0
        world_light = RGBD_LIGHT if light is None else tuple(light[:, i] for i in range(3))
        light_cam = jnp.stack([cam_xmat[:, 0, i] * world_light[0] + cam_xmat[:, 1, i] * world_light[1] + cam_xmat[:, 2, i] * world_light[2] for i in range(3)], axis=-1)
        ray_frame = cam_xmat
        if ray_matrix is not None:
            # Invert ray_matrix for the light so that the shading keeps the world's light direction
            ray_frame = ray_matrix
            world = jnp.stack([jnp.broadcast_to(jnp.asarray(value, jnp.float32), (num_envs,)) for value in world_light], axis=-1)
            light_cam = _mat_vec(_inverse3(ray_matrix), world)
        ambient_ = RGBD_AMBIENT if ambient is None else ambient[:, None]
        diffuse_ = RGBD_DIFFUSE if diffuse is None else diffuse[:, None]
        for kind, group in self.groups.items():
            intersect, size_components = _INTERSECTORS[kind]
            normal_light = _NORMAL_LIGHT[kind]
            origin, rotation, size = self._slot_frames(cam_xpos, ray_frame, geom_xpos, geom_xmat, geom_size, group)
            light_prim = _mat_vec(rotation, light_cam[:, None, :]) if shading == "lambert" else None
            for slot in range(len(group.geom_ids)):
                direction = _matvec(rotation[:, slot, :, :][:, None, :, :], *rays)
                point = tuple(origin[:, slot, axis][:, None] for axis in range(3))
                extent = tuple(size[:, slot, axis][:, None] for axis in range(size_components))
                t = intersect(point, direction, extent)
                beyond_near = t * self._cosine[None, :] >= self.near
                candidate = jnp.where(beyond_near, t, jnp.inf)
                closer = candidate < nearest
                nearest = jnp.minimum(nearest, candidate)
                if slot_rgb is None:
                    rgb = tuple(float(value) for value in group.rgb[slot])
                else:
                    rgb = tuple(slot_rgb[:, slot_offset + slot, c][:, None] for c in range(3))
                if by_index:
                    winner = jnp.where(closer, slot_offset + slot, winner)
                elif shading == "lambert":
                    light_ = tuple(light_prim[:, slot, axis][:, None] for axis in range(3))
                    shade = ambient_ + diffuse_ * jnp.maximum(normal_light(point, direction, t, extent, light_), 0.0)
                    colour = [jnp.where(closer, shade * rgb[c], colour[c]) for c in range(3)]
                else:
                    colour = [jnp.where(closer, rgb[c], colour[c]) for c in range(3)]
            slot_offset += len(group.geom_ids)
        hit = nearest < self._limit[None, :]
        depth = jnp.where(hit, nearest * self._cosine[None, :], jnp.inf)
        if by_index:
            index = jnp.where(hit, winner, self.num_slots)
            if slot_rgb is None:
                table = jnp.asarray(self.slot_rgb())
                colour = jnp.take(table, index, axis=0)
                background = jnp.asarray(RGBD_BACKGROUND, jnp.float32)
            else:
                colour = jnp.take_along_axis(slot_rgb, index[..., None], axis=1)
                background = slot_rgb[:, self.num_slots][:, None, :]
            if shading == "screen":
                colour = colour * self._screen_shade(nearest, hit, light_cam, ambient_, diffuse_)[..., None]
            colour = jnp.where(hit[..., None], colour, background)
        elif slot_rgb is None:
            colour = jnp.stack([jnp.where(hit, colour[c], RGBD_BACKGROUND[c]) for c in range(3)], axis=-1)
        else:
            colour = jnp.stack([jnp.where(hit, colour[c], slot_rgb[:, self.num_slots, c][:, None]) for c in range(3)], axis=-1)
        return depth.reshape(num_envs, self.height, self.width), colour.reshape(num_envs, self.height, self.width, 3)

    def render_surface(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, light, ray_matrix=None):
        """Return each pixel's depth, slot, hit point in the slot's frame and light cosine."""
        num_envs = cam_xpos.shape[0]
        rays = (self._rays[:, 0], self._rays[:, 1], self._rays[:, 2])
        nearest = jnp.broadcast_to(self._limit[None, :], (num_envs, self._rays.shape[0]))
        winner = jnp.full(nearest.shape, self.num_slots, dtype=jnp.int32)
        world = light.astype(jnp.float32)
        if ray_matrix is None:
            ray_frame = cam_xmat
            light_cam = jnp.stack([cam_xmat[:, 0, i] * world[:, 0] + cam_xmat[:, 1, i] * world[:, 1] + cam_xmat[:, 2, i] * world[:, 2] for i in range(3)], axis=-1)
        else:
            ray_frame = ray_matrix
            light_cam = _mat_vec(_inverse3(ray_matrix), world)
        frames = []
        slot_offset = 0
        for kind, group in self.groups.items():
            intersect, size_components = _INTERSECTORS[kind]
            origin, rotation, size = self._slot_frames(cam_xpos, ray_frame, geom_xpos, geom_xmat, geom_size, group)
            for slot in range(len(group.geom_ids)):
                direction = _matvec(rotation[:, slot, :, :][:, None, :, :], *rays)
                point = tuple(origin[:, slot, axis][:, None] for axis in range(3))
                extent = tuple(size[:, slot, axis][:, None] for axis in range(size_components))
                t = intersect(point, direction, extent)
                beyond_near = t * self._cosine[None, :] >= self.near
                candidate = jnp.where(beyond_near, t, jnp.inf)
                closer = candidate < nearest
                nearest = jnp.minimum(nearest, candidate)
                winner = jnp.where(closer, slot_offset + slot, winner)
            frames.append((kind, slot_offset, len(group.geom_ids), origin, rotation, size))
            slot_offset += len(group.geom_ids)
        hit = nearest < self._limit[None, :]
        t = jnp.where(hit, nearest, 0.0)
        local = [jnp.zeros(nearest.shape, jnp.float32) for _ in range(3)]
        cosine = jnp.zeros(nearest.shape, jnp.float32)
        for kind, offset, count, origin, rotation, size in frames:
            _, size_components = _INTERSECTORS[kind]
            mine = hit & (winner >= offset) & (winner < offset + count)
            index = jnp.clip(winner - offset, 0, count - 1)[..., None]
            light_prim = _mat_vec(rotation, light_cam[:, None, :])
            packed = jnp.concatenate([origin, rotation.reshape(num_envs, count, 9), size, light_prim], axis=-1)
            gathered = jnp.take_along_axis(packed, index, axis=1)
            point = tuple(gathered[..., axis] for axis in range(3))
            matrix = gathered[..., 3:12].reshape(*gathered.shape[:2], 3, 3)
            direction = _matvec(matrix, *rays)
            extent = tuple(gathered[..., 12 + axis] for axis in range(size_components))
            light_ = tuple(gathered[..., 15 + axis] for axis in range(3))
            hit_point = _hit(point, direction, t)
            local = [jnp.where(mine, hit_point[axis], local[axis]) for axis in range(3)]
            cosine = jnp.where(mine, _NORMAL_LIGHT[kind](point, direction, t, extent, light_), cosine)
        depth = jnp.where(hit, nearest * self._cosine[None, :], jnp.inf)
        shape = (num_envs, self.height, self.width)
        return (depth.reshape(shape), jnp.where(hit, winner, self.num_slots).reshape(shape),
                jnp.stack(local, axis=-1).reshape(*shape, 3), cosine.reshape(shape))

    def _render_surface_carried(self, cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, light, ray_matrix=None):
        num_envs = cam_xpos.shape[0]
        rays = (self._rays[:, 0], self._rays[:, 1], self._rays[:, 2])
        nearest = jnp.broadcast_to(self._limit[None, :], (num_envs, self._rays.shape[0]))
        winner = jnp.full(nearest.shape, self.num_slots, dtype=jnp.int32)
        local = [jnp.zeros(nearest.shape, jnp.float32) for _ in range(3)]
        cosine = jnp.zeros(nearest.shape, jnp.float32)
        world = light.astype(jnp.float32)
        if ray_matrix is None:
            ray_frame = cam_xmat
            light_cam = jnp.stack([cam_xmat[:, 0, i] * world[:, 0] + cam_xmat[:, 1, i] * world[:, 1] + cam_xmat[:, 2, i] * world[:, 2] for i in range(3)], axis=-1)
        else:
            ray_frame = ray_matrix
            light_cam = _mat_vec(_inverse3(ray_matrix), world)
        slot_offset = 0
        for kind, group in self.groups.items():
            intersect, size_components = _INTERSECTORS[kind]
            normal_light = _NORMAL_LIGHT[kind]
            origin, rotation, size = self._slot_frames(cam_xpos, ray_frame, geom_xpos, geom_xmat, geom_size, group)
            light_prim = _mat_vec(rotation, light_cam[:, None, :])
            for slot in range(len(group.geom_ids)):
                direction = _matvec(rotation[:, slot, :, :][:, None, :, :], *rays)
                point = tuple(origin[:, slot, axis][:, None] for axis in range(3))
                extent = tuple(size[:, slot, axis][:, None] for axis in range(size_components))
                t = intersect(point, direction, extent)
                beyond_near = t * self._cosine[None, :] >= self.near
                candidate = jnp.where(beyond_near, t, jnp.inf)
                closer = candidate < nearest
                nearest = jnp.minimum(nearest, candidate)
                winner = jnp.where(closer, slot_offset + slot, winner)
                hit_point = _hit(point, direction, t)
                local = [jnp.where(closer, hit_point[axis], local[axis]) for axis in range(3)]
                light_ = tuple(light_prim[:, slot, axis][:, None] for axis in range(3))
                cosine = jnp.where(closer, normal_light(point, direction, t, extent, light_), cosine)
            slot_offset += len(group.geom_ids)
        hit = nearest < self._limit[None, :]
        depth = jnp.where(hit, nearest * self._cosine[None, :], jnp.inf)
        shape = (num_envs, self.height, self.width)
        return (depth.reshape(shape), jnp.where(hit, winner, self.num_slots).reshape(shape),
                jnp.stack(local, axis=-1).reshape(*shape, 3), cosine.reshape(shape))

    def _screen_shade(self, nearest, hit, light_cam, ambient=RGBD_AMBIENT, diffuse=RGBD_DIFFUSE):
        n, h, w = nearest.shape[0], self.height, self.width
        t = jnp.where(hit, nearest, 0.0).reshape(n, h, w)
        ok = hit.reshape(n, h, w)
        rays = self._rays.reshape(h, w, 3)
        points = t[..., None] * rays[None]

        def difference(axis):
            size = points.shape[axis]
            ahead = jnp.concatenate([jax.lax.slice_in_dim(points, 1, size, axis=axis), jax.lax.slice_in_dim(points, size - 1, size, axis=axis)], axis=axis)
            behind = jnp.concatenate([jax.lax.slice_in_dim(points, 0, 1, axis=axis), jax.lax.slice_in_dim(points, 0, size - 1, axis=axis)], axis=axis)
            ok_ahead = jnp.concatenate([jax.lax.slice_in_dim(ok, 1, size, axis=axis), jnp.zeros_like(jax.lax.slice_in_dim(ok, 0, 1, axis=axis))], axis=axis)
            ok_behind = jnp.concatenate([jnp.zeros_like(jax.lax.slice_in_dim(ok, 0, 1, axis=axis)), jax.lax.slice_in_dim(ok, 0, size - 1, axis=axis)], axis=axis)
            ahead = jnp.where(ok_ahead[..., None], ahead, points)
            behind = jnp.where(ok_behind[..., None], behind, points)
            return ahead - behind

        du, dv = difference(2), difference(1)
        normal = jnp.stack([du[..., 1] * dv[..., 2] - du[..., 2] * dv[..., 1], du[..., 2] * dv[..., 0] - du[..., 0] * dv[..., 2],
                            du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0]], axis=-1)
        normal = normal * jax.lax.rsqrt(jnp.maximum(jnp.sum(normal * normal, axis=-1, keepdims=True), 1e-20))
        facing = jnp.sum(normal * rays[None], axis=-1, keepdims=True)
        normal = jnp.where(facing > 0.0, -normal, normal)
        cosine = jnp.sum(normal * light_cam[:, None, None, :], axis=-1)
        return (ambient + diffuse * jnp.maximum(cosine.reshape(n, h * w), 0.0))

    def jit_render(self):
        return jax.jit(self.render)
