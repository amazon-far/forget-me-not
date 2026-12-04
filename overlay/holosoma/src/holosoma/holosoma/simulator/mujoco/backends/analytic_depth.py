"""Analytic depth camera for the Warp backend that intersects pixel rays with primitive shapes."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
import warp as wp

wp.set_module_options({"enable_backward": False})

GEOM_PLANE = wp.constant(int(mujoco.mjtGeom.mjGEOM_PLANE))
GEOM_SPHERE = wp.constant(int(mujoco.mjtGeom.mjGEOM_SPHERE))
GEOM_CAPSULE = wp.constant(int(mujoco.mjtGeom.mjGEOM_CAPSULE))
GEOM_CYLINDER = wp.constant(int(mujoco.mjtGeom.mjGEOM_CYLINDER))
GEOM_BOX = wp.constant(int(mujoco.mjtGeom.mjGEOM_BOX))
GEOM_MESH = wp.constant(int(mujoco.mjtGeom.mjGEOM_MESH))

PRIMITIVE_GEOM_TYPES = (
    mujoco.mjtGeom.mjGEOM_PLANE,
    mujoco.mjtGeom.mjGEOM_SPHERE,
    mujoco.mjtGeom.mjGEOM_CAPSULE,
    mujoco.mjtGeom.mjGEOM_CYLINDER,
    mujoco.mjtGeom.mjGEOM_BOX,
)
MJWARP_GEOM_GROUPS = (0, 1, 2)

MESH_SURFACE_SAMPLES = 4000
BOX_EXTENT_QUANTILES = (1.0, 0.95, 0.9)
SPLIT_ELONGATION = 1.5  # principal half extent over the others
SPLIT_GAIN = 0.7  # split error over single error


# Intersectors work in the primitive's frame, with a capsule or cylinder along z.
# A hit returns the ray distance. A miss or a start inside returns -1.0.
@wp.func
def ray_box(lpnt: wp.vec3, lvec: wp.vec3, half: wp.vec3) -> float:
    t_enter = float(-wp.inf)
    t_exit = float(wp.inf)
    for i in range(3):
        # A ray parallel to a slab misses when it starts outside the slab
        if wp.abs(lvec[i]) < 1.0e-9:
            if wp.abs(lpnt[i]) > half[i]:
                t_exit = float(-1.0)
        else:
            t0 = (-half[i] - lpnt[i]) / lvec[i]
            t1 = (half[i] - lpnt[i]) / lvec[i]
            t_enter = wp.max(t_enter, wp.min(t0, t1))
            t_exit = wp.min(t_exit, wp.max(t0, t1))
    if t_enter < 0.0 or t_enter > t_exit:
        return -1.0
    return t_enter


@wp.func
def ray_sphere(lpnt: wp.vec3, lvec: wp.vec3, radius: float) -> float:
    a = wp.dot(lvec, lvec)
    b = wp.dot(lvec, lpnt)
    c = wp.dot(lpnt, lpnt) - radius * radius
    disc = b * b - a * c
    if disc < 0.0:
        return -1.0
    t = (-b - wp.sqrt(disc)) / a
    if t < 0.0:
        return -1.0
    return t


@wp.func
def ray_capsule(lpnt: wp.vec3, lvec: wp.vec3, radius: float, half_length: float) -> float:
    axial = wp.clamp(lpnt[2], -half_length, half_length)
    if lpnt[0] * lpnt[0] + lpnt[1] * lpnt[1] + (lpnt[2] - axial) * (lpnt[2] - axial) < radius * radius:
        return -1.0
    t = float(-1.0)
    a = lvec[0] * lvec[0] + lvec[1] * lvec[1]
    b = lvec[0] * lpnt[0] + lvec[1] * lpnt[1]
    c = lpnt[0] * lpnt[0] + lpnt[1] * lpnt[1] - radius * radius
    disc = b * b - a * c
    if a > 1.0e-12 and disc >= 0.0:
        s = (-b - wp.sqrt(disc)) / a
        if s >= 0.0 and wp.abs(lpnt[2] + s * lvec[2]) <= half_length:
            t = s
    for k in range(2):
        side = float(2 * k - 1)
        s = ray_sphere(lpnt - wp.vec3(0.0, 0.0, side * half_length), lvec, radius)
        if s >= 0.0 and side * (lpnt[2] + s * lvec[2]) >= half_length and (t < 0.0 or s < t):
            t = s
    return t


@wp.func
def ray_cylinder(lpnt: wp.vec3, lvec: wp.vec3, radius: float, half_length: float) -> float:
    if wp.abs(lpnt[2]) < half_length and lpnt[0] * lpnt[0] + lpnt[1] * lpnt[1] < radius * radius:
        return -1.0
    t = float(-1.0)
    a = lvec[0] * lvec[0] + lvec[1] * lvec[1]
    b = lvec[0] * lpnt[0] + lvec[1] * lpnt[1]
    c = lpnt[0] * lpnt[0] + lpnt[1] * lpnt[1] - radius * radius
    disc = b * b - a * c
    if a > 1.0e-12 and disc >= 0.0:
        s = (-b - wp.sqrt(disc)) / a
        if s >= 0.0 and wp.abs(lpnt[2] + s * lvec[2]) <= half_length:
            t = s
    if wp.abs(lvec[2]) > 1.0e-12:
        for k in range(2):
            side = float(2 * k - 1)
            s = (side * half_length - lpnt[2]) / lvec[2]
            x = lpnt[0] + s * lvec[0]
            y = lpnt[1] + s * lvec[1]
            if s >= 0.0 and x * x + y * y <= radius * radius and (t < 0.0 or s < t):
                t = s
    return t


@wp.func
def ray_plane(lpnt: wp.vec3, lvec: wp.vec3, size: wp.vec3) -> float:
    """Intersect a ray with the +z face of a plane. A size of zero or less means no limit."""
    if lvec[2] >= -1.0e-12:
        return -1.0
    t = -lpnt[2] / lvec[2]
    if t < 0.0:
        return -1.0
    x = lpnt[0] + t * lvec[0]
    y = lpnt[1] + t * lvec[1]
    if (size[0] > 0.0 and wp.abs(x) > size[0]) or (size[1] > 0.0 and wp.abs(y) > size[1]):
        return -1.0
    return t


@wp.kernel
def analytic_depth_kernel(
    cam_id: int,
    cam_xpos: wp.array2d[wp.vec3],
    cam_xmat: wp.array2d[wp.mat33],
    rays: wp.array2d[wp.vec3],
    geom_ids: wp.array[int],
    geom_type: wp.array[int],
    geom_size: wp.array2d[wp.vec3],
    geom_xpos: wp.array2d[wp.vec3],
    geom_xmat: wp.array2d[wp.mat33],
    fit_type: wp.array[int],
    fit_pos: wp.array[wp.vec3],
    fit_mat: wp.array[wp.mat33],
    fit_size: wp.array[wp.vec3],
    near: float,
    far: float,
    depth: wp.array3d[float],
):
    world, row, col = wp.tid()
    local = rays[row, col]
    # Image-plane depth is the ray distance times the cosine of the angle to the optical axis
    cosine = -local[2]
    origin = cam_xpos[world, cam_id]
    direction = cam_xmat[world, cam_id] @ local
    limit = far / cosine
    nearest = limit
    for i in range(geom_ids.shape[0]):
        geom = geom_ids[i]
        to_local = wp.transpose(geom_xmat[world, geom])
        lpnt = to_local @ (origin - geom_xpos[world, geom])
        lvec = to_local @ direction
        size = geom_size[world % geom_size.shape[0], geom]
        gtype = geom_type[geom]
        if gtype == GEOM_MESH:
            # A mesh geom is replaced by a fitted primitive with its own pose in the geom frame
            lpnt = fit_mat[i] @ (lpnt - fit_pos[i])
            lvec = fit_mat[i] @ lvec
            size = fit_size[i]
            gtype = fit_type[i]
        t = float(-1.0)
        if gtype == GEOM_BOX:
            t = ray_box(lpnt, lvec, size)
        elif gtype == GEOM_CAPSULE:
            t = ray_capsule(lpnt, lvec, size[0], size[1])
        elif gtype == GEOM_SPHERE:
            t = ray_sphere(lpnt, lvec, size[0])
        elif gtype == GEOM_CYLINDER:
            t = ray_cylinder(lpnt, lvec, size[0], size[1])
        elif gtype == GEOM_PLANE:
            t = ray_plane(lpnt, lvec, size)
        if t >= 0.0 and t * cosine >= near and t < nearest:
            nearest = t
    # Compare ray distances so that rounding cannot turn a miss into a hit at the far plane
    depth[world, row, col] = nearest * cosine if nearest < limit else wp.inf


def camera_rays(width: int, height: int, fovy_degrees: float) -> np.ndarray:
    """Return unit pixel rays [H, W, 3] in the camera frame (+X right, +Y up, view along -Z)."""
    tan_half = math.tan(math.radians(fovy_degrees) / 2.0)
    ys = (1.0 - (np.arange(height) + 0.5) * 2.0 / height) * tan_half
    xs = ((np.arange(width) + 0.5) * 2.0 / width - 1.0) * tan_half * width / height
    grid_x, grid_y = np.meshgrid(xs, ys)
    rays = np.stack((grid_x, grid_y, -np.ones_like(grid_x)), axis=-1)
    return (rays / np.linalg.norm(rays, axis=-1, keepdims=True)).astype(np.float32)


def analytic_geom_ids(model: mujoco.MjModel, geoms: str) -> np.ndarray:
    types = model.geom_type
    renderable = np.isin(types, [int(t) for t in PRIMITIVE_GEOM_TYPES] + [int(mujoco.mjtGeom.mjGEOM_MESH)])
    if not renderable.all():
        names = [f"{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g))} ({mujoco.mjtGeom(int(types[g])).name})" for g in np.flatnonzero(~renderable)]
        raise ValueError(f"The analytic depth renderer only handles plane/sphere/capsule/cylinder/box geoms and fitted meshes; the model has {names}")
    if geoms == "visual":
        selected = np.isin(model.geom_group, MJWARP_GEOM_GROUPS)
    elif geoms == "primitives":
        selected = np.isin(types, [int(t) for t in PRIMITIVE_GEOM_TYPES])
    else:
        raise ValueError(f"analytic_geoms must be 'visual' or 'primitives', got {geoms!r}")
    return np.flatnonzero(selected).astype(np.int32)


def geom_type_counts(model: mujoco.MjModel, geom_ids: np.ndarray) -> dict[str, int]:
    types = model.geom_type[geom_ids]
    return {mujoco.mjtGeom(int(t)).name: int((types == t).sum()) for t in np.unique(types)}


def mesh_surface_samples(vertices: np.ndarray, faces: np.ndarray, count: int = MESH_SURFACE_SAMPLES) -> np.ndarray:
    rng = np.random.default_rng(0)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    face = rng.choice(len(faces), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    fold = u + v > 1.0
    u[fold], v[fold] = 1.0 - u[fold], 1.0 - v[fold]
    return a[face] + u[:, None] * (b[face] - a[face]) + v[:, None] * (c[face] - a[face])


def _right_handed(axes: np.ndarray) -> np.ndarray:
    if np.linalg.det(axes) < 0.0:
        axes[2] = -axes[2]
    return axes


def surface_principal_axes(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return the principal axes of the triangle surface as rows [3, 3], largest variance first."""
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    mean = np.einsum("n,ni->i", area, (a + b + c) / 3.0) / area.sum()
    # Second moment of a uniform triangle: (aa' + bb' + cc' + ss') / 12 with s = a + b + c
    second = sum(np.einsum("n,ni,nj->ij", area, v, v) for v in (a, b, c, a + b + c)) / (12.0 * area.sum())
    _, eigenvectors = np.linalg.eigh(second - np.outer(mean, mean))  # ascending eigenvalues
    return _right_handed(eigenvectors.T[::-1].copy())


def _sample_principal_axes(points: np.ndarray) -> np.ndarray:
    _, _, axes = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)  # rows, variance descending
    return _right_handed(axes)


def _frame(points: np.ndarray, axes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the box centre in the outer frame, and the centred points and half extents in axes."""
    local = points @ axes.T
    low, high = local.min(axis=0), local.max(axis=0)
    return axes.T @ ((low + high) / 2.0), local - (low + high) / 2.0, (high - low) / 2.0


def _best_primitive(points: np.ndarray, axes: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, float]:
    centre, offsets, half = _frame(points, axes)
    candidates = []
    for quantile in BOX_EXTENT_QUANTILES:
        extent = np.quantile(np.abs(offsets), quantile, axis=0)
        outside = np.abs(offsets) - extent
        distance = np.linalg.norm(np.maximum(outside, 0.0), axis=1) + np.minimum(outside.max(axis=1), 0.0)
        candidates.append((np.abs(distance).mean(), int(mujoco.mjtGeom.mjGEOM_BOX), axes, extent))
    radial = np.sqrt(offsets[:, 1] ** 2 + offsets[:, 2] ** 2)
    for radius in (radial.max(), radial.mean(), math.sqrt((radial**2).mean()), float(np.median(radial))):
        half_length = max(float(half[0]) - radius, 0.0)
        axial = np.clip(offsets[:, 0], -half_length, half_length)
        distance = np.sqrt((offsets[:, 0] - axial) ** 2 + radial**2) - radius
        # Rotate the axes so that the principal axis is z, as ray_capsule expects
        candidates.append((np.abs(distance).mean(), int(mujoco.mjtGeom.mjGEOM_CAPSULE), axes[[1, 2, 0]], np.array([radius, half_length, 0.0])))
    score, kind, rotation, size = min(candidates, key=lambda c: c[0])
    return kind, centre, rotation, size, score


def fit_mesh_primitives(vertices: np.ndarray, faces: np.ndarray) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Fit one or two primitives to a triangle mesh. Return (type, centre, rotation, size) of each.
    The pose is in the geom frame. The rows of rotation are the axes. The size is like geom_size.
    """
    points = mesh_surface_samples(vertices, faces)
    axes = surface_principal_axes(vertices, faces)
    kind, centre, rotation, size, score = _best_primitive(points, axes)
    _, offsets, half = _frame(points, axes)
    if half[0] > SPLIT_ELONGATION * max(half[1], half[2]):
        halves = [points[offsets[:, 0] < 0.0], points[offsets[:, 0] >= 0.0]]
        pieces = [_best_primitive(part, _sample_principal_axes(part)) for part in halves]
        if sum(piece[4] * len(part) for piece, part in zip(pieces, halves)) / len(points) < SPLIT_GAIN * score:
            return [piece[:4] for piece in pieces]
    return [(kind, centre, rotation, size)]


class AnalyticDepthRenderer:

    def __init__(self, model: mujoco.MjModel, geom_ids: np.ndarray, cam_id: int, width: int, height: int, near: float, far: float, num_envs: int, device: str):
        self.cam_id = cam_id
        self.near = near
        self.far = far
        self.device = device
        slots: list[int] = []
        fits: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self.mesh_fits: dict[int, list[str]] = {}
        identity = (0, np.zeros(3), np.eye(3), np.zeros(3))
        for geom in geom_ids:
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                slots.append(int(geom))
                fits.append(identity)
                continue
            mesh = int(model.geom_dataid[geom])
            vertices = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]].astype(np.float64)
            faces = model.mesh_face[model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
            primitives = fit_mesh_primitives(vertices, faces)
            slots.extend([int(geom)] * len(primitives))
            fits.extend(primitives)
            self.mesh_fits[int(geom)] = [mujoco.mjtGeom(kind).name for kind, _, _, _ in primitives]
        self.geom_ids: wp.array = wp.array(np.array(slots, dtype=np.int32), dtype=wp.int32, device=device)
        self.fit_type: wp.array = wp.array(np.array([kind for kind, _, _, _ in fits], dtype=np.int32), dtype=wp.int32, device=device)
        self.fit_pos: wp.array = wp.array(np.array([centre for _, centre, _, _ in fits], dtype=np.float32), dtype=wp.vec3, device=device)
        self.fit_mat: wp.array = wp.array(np.array([rotation for _, _, rotation, _ in fits], dtype=np.float32), dtype=wp.mat33, device=device)
        self.fit_size: wp.array = wp.array(np.array([size for _, _, _, size in fits], dtype=np.float32), dtype=wp.vec3, device=device)
        self.rays: wp.array = wp.array(camera_rays(width, height, float(model.cam_fovy[cam_id])), dtype=wp.vec3, device=device)
        self.depth: wp.array = wp.zeros((num_envs, height, width), dtype=wp.float32, device=device)
        self.depth_torch = wp.to_torch(self.depth).unsqueeze(-1)  # [N, H, W, 1], shares the buffer

    def render(self, mjw_model, mjw_data) -> torch.Tensor:
        """Render and return the shared buffer [num_envs, H, W, 1] in meters, +inf for no hit."""
        # Launch on the torch stream so that torch readers of the result run after the kernel
        with wp.ScopedStream(wp.stream_from_torch(self.device) if self.device.startswith("cuda") else None):
            wp.launch(
                analytic_depth_kernel,
                dim=self.depth.shape,
                inputs=[
                    self.cam_id,
                    mjw_data.cam_xpos,
                    mjw_data.cam_xmat,
                    self.rays,
                    self.geom_ids,
                    mjw_model.geom_type,
                    mjw_model.geom_size,
                    mjw_data.geom_xpos,
                    mjw_data.geom_xmat,
                    self.fit_type,
                    self.fit_pos,
                    self.fit_mat,
                    self.fit_size,
                    self.near,
                    self.far,
                ],
                outputs=[self.depth],
                device=self.device,
            )
        return self.depth_torch
