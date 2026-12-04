"""Log of how much of the ground and the stones the carried box hides from the head camera."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax.gait_log import ACC_STATE_PREFIX

HIDDEN_KEY = ACC_STATE_PREFIX + "box_view_hidden"
BOX_KEY = ACC_STATE_PREFIX + "box_view_box"
CARRIED_KEY = ACC_STATE_PREFIX + "box_view_carried"
KEYS = (HIDDEN_KEY, BOX_KEY, CARRIED_KEY)
# View of the next stone on the way back
NS_SEEN_KEY = ACC_STATE_PREFIX + "box_view_next_seen"
NS_ANY_KEY = ACC_STATE_PREFIX + "box_view_next_any"
NS_FRUSTUM_KEY = ACC_STATE_PREFIX + "box_view_next_frustum"
NS_COUNT_KEY = ACC_STATE_PREFIX + "box_view_next_count"
NS_KEYS = (NS_SEEN_KEY, NS_ANY_KEY, NS_FRUSTUM_KEY, NS_COUNT_KEY)
NEXT_AHEAD, NS_GRID, NS_INSET, NS_SEEN_SHARE = 0.15, 3, 0.6, 0.2
NS_MIN_HALF = 0.075  # min half side of a used stone (m)
RISE_CLEARANCE, CARRY_SHIFT = 0.3, 0.5  # m


class BoxView:
    def __init__(self, camera: Any, mj_model: mujoco.MjModel, box_geom: int, robot_root_body: int, worlds: int, every: int,
                 d_max: float, stones: bool = False, d_min: float = 0.2):
        self.camera = camera
        self.stones, self.d_min = bool(stones), float(d_min)
        self.tan_v = float(np.tan(np.radians(float(mj_model.cam_fovy[camera.spec.cam_id])) / 2.0))
        self.tan_h = self.tan_v * float(camera.renderer.width) / float(camera.renderer.height)
        renderer = camera.renderer
        slot_geoms = renderer.slot_geom_ids()
        self.box_mask = slot_geoms == int(box_geom)
        if not self.box_mask.any():
            raise ValueError("box_view_log: the head camera's renderer draws no slot of the box")
        self.robot_mask = (np.asarray(mj_model.body_rootid)[np.asarray(mj_model.geom_bodyid)[slot_geoms]] == int(robot_root_body)) & ~self.box_mask
        self.worlds, self.every, self.d_max = int(worlds), int(every), float(d_max)

    def shares(self, cam_xpos: jax.Array, cam_xmat: jax.Array, geom_xpos: jax.Array, geom_xmat: jax.Array, geom_size: jax.Array
               ) -> tuple[jax.Array, jax.Array]:
        """Return the hidden share of the scene and the box share of the image. Shape [K] each."""
        images = self.camera.renderer.render_box_view(cam_xpos, cam_xmat, geom_xpos, geom_xmat, geom_size, self.box_mask, self.robot_mask)
        nearest, box, world = (x.reshape(x.shape[0], -1) for x in images)
        if getattr(self.camera, "box_clamp", None) is not None:
            # Draw the carried box at the near clamp as the policy image does
            from forget_me_not.environments.jax.analytic_depth import box_near_clamp_mask

            box_geom, clamp_depth = self.camera.box_clamp
            renderer = self.camera.renderer
            half = geom_size[:, box_geom]
            if half.shape[0] != nearest.shape[0]:
                half = jnp.broadcast_to(half, (nearest.shape[0], 3))
            clamp = box_near_clamp_mask(cam_xpos, cam_xmat, geom_xpos[:, box_geom], geom_xmat[:, box_geom], half, renderer._rays,
                                        renderer._cosine, renderer.near)
            clamp_value = jnp.asarray(clamp_depth, dtype=nearest.dtype)
            box = jnp.where(clamp, jnp.minimum(box, clamp_value), box)
            nearest = jnp.where(clamp, jnp.minimum(nearest, clamp_value), nearest)
        box_front = jnp.isfinite(box) & (box <= nearest)
        world_in = world < self.d_max
        hidden = box_front & world_in
        seen = world_in & (world <= nearest)
        count = jnp.sum((hidden | seen).astype(jnp.float32), axis=-1)
        hidden_share = jnp.sum(hidden.astype(jnp.float32), axis=-1) / jnp.maximum(count, 1.0)
        return hidden_share, jnp.mean(box_front.astype(jnp.float32), axis=-1)

    def step_logs(self, counter: jax.Array, carried: jax.Array, mjx_model: Any, data: Any) -> Dict[str, jax.Array]:
        """Return the three accumulators of this step, zeros between the passes."""
        k = min(self.worlds, int(carried.shape[0]))
        cam = self.camera.spec.cam_id
        geom_size = jnp.asarray(mjx_model.geom_size)
        if geom_size.ndim == 2:
            geom_size = geom_size[None]
        size_k = geom_size[:k] if geom_size.shape[0] > 1 else geom_size
        on = carried[:k].astype(jnp.float32)

        def run():
            hidden, box = self.shares(data.cam_xpos[:k, cam], data.cam_xmat[:k, cam], data.geom_xpos[:k], data.geom_xmat[:k], size_k)
            return jnp.mean(on * hidden), jnp.mean(on * box), jnp.mean(on)

        zero = jnp.zeros((), jnp.float32)
        due = (counter % self.every) == 0
        hidden, box, carried_share = jax.lax.cond(due, run, lambda: (zero, zero, zero))
        return {HIDDEN_KEY: hidden.astype(jnp.float32), BOX_KEY: box.astype(jnp.float32), CARRIED_KEY: carried_share.astype(jnp.float32)}


def _quat_mat(q: jax.Array) -> jax.Array:
    """Return the rotation matrices [..., 3, 3] of wxyz quaternions [..., 4]."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r0 = jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1)
    r1 = jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1)
    r2 = jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return jnp.stack([r0, r1, r2], -2)


def _mat_t_vec(m: jax.Array, v: jax.Array) -> jax.Array:
    return jnp.sum(m * v[..., :, None], axis=-2)


def next_stone(root_xy: jax.Array, start_xy: jax.Array, far_xy: jax.Array, stone_xy: jax.Array, stone_half_x: jax.Array
               ) -> tuple[jax.Array, jax.Array]:
    """Return the index of the nearest used stone ahead on the way back, and whether one exists."""
    home = start_xy - far_xy
    home = home / jnp.maximum(jnp.sqrt(jnp.sum(home * home, axis=-1, keepdims=True)), 1e-6)
    rel = stone_xy - root_xy[:, None, :]
    ahead = jnp.sum(rel * home[:, None, :], axis=-1)
    ok = (ahead > NEXT_AHEAD) & (stone_half_x > NS_MIN_HALF)
    dist = jnp.where(ok, jnp.sqrt(jnp.sum(rel * rel, axis=-1)), jnp.inf)
    return jnp.argmin(dist, axis=-1), jnp.any(ok, axis=-1)


def stone_points(pos: jax.Array, half: jax.Array, yaw: jax.Array) -> jax.Array:
    u = jnp.linspace(-NS_INSET, NS_INSET, NS_GRID)
    gu, gv = jnp.meshgrid(u, u)
    lx = gu.reshape(-1)[None, :] * half[:, None, 0]
    ly = gv.reshape(-1)[None, :] * half[:, None, 1]
    c, s = jnp.cos(yaw)[:, None], jnp.sin(yaw)[:, None]
    x = pos[:, None, 0] + c * lx - s * ly
    y = pos[:, None, 1] + s * lx + c * ly
    z = jnp.broadcast_to((pos[:, 2] + half[:, 2])[:, None], x.shape)
    return jnp.stack([x, y, z], -1)


def point_view(cam_pos: jax.Array, cam_mat: jax.Array, points: jax.Array, box_pos: jax.Array, box_quat: jax.Array, box_half: jax.Array,
               tan_h: float, tan_v: float, d_min: float, d_max: float) -> tuple[jax.Array, jax.Array]:
    """Return whether each point lies in the camera image and whether the box blocks its ray."""
    v = points - cam_pos[:, None, :]
    c = _mat_t_vec(cam_mat[:, None], v)  # camera frame: -z ahead, x right, y up
    depth = -c[..., 2]
    inside = (depth > d_min) & (depth < d_max) & (jnp.abs(c[..., 0]) <= tan_h * depth) & (jnp.abs(c[..., 1]) <= tan_v * depth)
    R = _quat_mat(box_quat)[:, None]
    o = _mat_t_vec(R, jnp.broadcast_to((cam_pos - box_pos)[:, None, :], v.shape))
    d = _mat_t_vec(R, v)
    h = box_half[:, None, :]
    small = jnp.abs(d) < 1e-9
    d_safe = jnp.where(small, 1.0, d)
    t1, t2 = (-h - o) / d_safe, (h - o) / d_safe
    lo = jnp.where(small, jnp.where(jnp.abs(o) <= h, -jnp.inf, jnp.inf), jnp.minimum(t1, t2))
    hi = jnp.where(small, jnp.where(jnp.abs(o) <= h, jnp.inf, -jnp.inf), jnp.maximum(t1, t2))
    t_in, t_out = jnp.max(lo, axis=-1), jnp.min(hi, axis=-1)
    blocked = (t_in <= t_out) & (t_out > 0.0) & (t_in < 1.0)
    return inside, blocked


def stone_logs(view: BoxView, counter: jax.Array, on: jax.Array, data: Any, box_pos: jax.Array, box_quat: jax.Array, box_half: jax.Array,
               root_pos: jax.Array, terrain_pos: jax.Array, terrain_half: jax.Array, terrain_yaw: jax.Array) -> Dict[str, jax.Array]:
    """Return the four accumulators of the next-stone view of this step, zero between the passes."""
    k = min(view.worlds, int(on.shape[0]))
    cam = view.camera.spec.cam_id

    def run():
        tp, th, ty = terrain_pos[:k], terrain_half[:k], terrain_yaw[:k]
        idx, has = next_stone(root_pos[:k, :2], tp[:, 1, :2], tp[:, 2, :2], tp[:, 3:, :2], th[:, 3:, 0])
        # The stones start at terrain box 3, after the floor and the two platforms
        pick = lambda a: jnp.take_along_axis(a[:, 3:], idx[:, None, None] if a.ndim == 3 else idx[:, None], axis=1)[:, 0]  # noqa: E731
        pts = stone_points(pick(tp), pick(th), pick(ty))
        inside, blocked = point_view(data.cam_xpos[:k, cam], data.cam_xmat[:k, cam], pts, box_pos[:k], box_quat[:k], box_half[:k],
                                     view.tan_h, view.tan_v, view.d_min, view.d_max)
        seen = jnp.mean((inside & ~blocked).astype(jnp.float32), axis=-1)
        frustum = jnp.mean(inside.astype(jnp.float32), axis=-1)
        w = (on[:k] & has).astype(jnp.float32)
        return (jnp.mean(w * seen), jnp.mean(w * (seen >= NS_SEEN_SHARE).astype(jnp.float32)), jnp.mean(w * frustum), jnp.mean(w))

    zero = jnp.zeros((), jnp.float32)
    due = (counter % view.every) == 0
    out = jax.lax.cond(due, run, lambda: (zero, zero, zero, zero))
    return {key: value.astype(jnp.float32) for key, value in zip(NS_KEYS, out)}


def initial_state(stones: bool = False) -> Dict[str, jax.Array]:
    return {key: jnp.zeros((), jnp.float32) for key in KEYS + (NS_KEYS if stones else ())}


def depth_d_max(config: Any, sensor: str) -> float:
    for group in (getattr(config.observation, "groups", None) or {}).values():
        for term in (getattr(group, "terms", None) or {}).values():
            params = getattr(term, "params", None) or {}
            if str(getattr(term, "func", "")).endswith("CameraDepthGrid") and params.get("sensor") == sensor:
                return float(params.get("d_max", 4.0))
    return 4.0


def depth_d_min(config: Any, sensor: str) -> float:
    for group in (getattr(config.observation, "groups", None) or {}).values():
        for term in (getattr(group, "terms", None) or {}).values():
            params = getattr(term, "params", None) or {}
            if str(getattr(term, "func", "")).endswith("CameraDepthGrid") and params.get("sensor") == sensor:
                return float(params.get("d_min", 0.2))
    return 0.2


def shares(values: Mapping[str, float]) -> Dict[str, float] | None:
    names = {key: "Env/" + key[len("curriculum_log_"):] for key in KEYS}
    if any(name not in values for name in names.values()):
        return None
    carried = float(values[names[CARRIED_KEY]])
    if carried <= 0.0:
        return None
    out = {"box_view_share": float(values[names[HIDDEN_KEY]]) / carried, "box_view_box_share": float(values[names[BOX_KEY]]) / carried}
    ns = {key: "Env/" + key[len("curriculum_log_"):] for key in NS_KEYS}
    if all(name in values for name in ns.values()) and float(values[ns[NS_COUNT_KEY]]) > 0.0:
        n = float(values[ns[NS_COUNT_KEY]])
        out.update(box_next_stone_seen=float(values[ns[NS_SEEN_KEY]]) / n, box_next_stone_seen_any=float(values[ns[NS_ANY_KEY]]) / n,
                   box_next_stone_frustum=float(values[ns[NS_FRUSTUM_KEY]]) / n)
    return out
