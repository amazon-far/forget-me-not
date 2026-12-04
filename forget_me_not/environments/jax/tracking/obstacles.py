"""Obstacles of the tracker. They stand near the reference path and end the episode on contact."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import os
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.config_values.loco.g1.camera_mount import head_camera_mount
from forget_me_not.environments.jax.tracking.motion import MotionLibrary

PARK_Z = -5.0  # a parked obstacle lies under the floor
PARK_HALF = 0.05
COLLISION_GROUP = 3

KINDS = ("hidden", "visible", "any")
LEGS = ("any", "out", "return")


@dataclasses.dataclass(frozen=True)
class ObstacleConfig:
    slots: int = 0  # obstacle boxes in the model
    count: int = 0  # obstacles drawn per episode
    size: Tuple[float, float, float] = (0.4, 0.4, 1.8)  # full sizes x, y, z in m
    kind: str = "hidden"
    leg: str = "any"
    lateral_offsets: Tuple[float, float] = (0.05, 0.45)  # m, centre distance from the path
    window_s: float = 1.0  # a hidden obstacle is unseen this long before the contact
    lane_half_width: float = 0.6  # m, lane of the passability test
    anchor_stride: int = 5
    offset_step: float = 0.05
    min_speed: float = 0.2  # m/s, least walking speed of the reference at an obstacle
    passable: str = "one_side"  # one_side, any_side
    start_margin_s: float = 1.0  # the episode starts at least this long before the first contact
    return_after_s: float = 0.0
    clear_before_s: float = 0.0
    start_clearance_m: float = 0.0
    start_rule: str = "view"  # view, clearance
    start_tries: int = 16
    view_before_contact_s: float = 0.0
    unseen_from_reversal: bool = False
    view_margin_yaw_deg: float = 0.0
    view_margin_shift_m: float = 0.0
    unseen_until_passed: bool = False
    view_margin_pitch_deg: float = 0.0
    stratum_gap_s: float = 0.0
    balance_sides: bool = False
    balance_bin_s: float = 0.25
    balance_hidden_sides: bool = False
    separation_m: float = 0.0  # least distance between two obstacle centres, 0 = off
    separation_same_side_m: float = -1.0  # negative = separation_m
    separation_tries: int = 8
    reset_body_at_reversal: bool = False
    hide_from_camera_on_return: bool = False
    recenter_at_reversal: bool = False

    curriculum: bool = False  # each obstacle is active with the probability of the curriculum level
    curriculum_degree: float = 0.001  # change of the level per step
    curriculum_push_grace_s: float = 2.0
    curriculum_demote: str = "any"  # any, obstacle
    curriculum_hidden_boost: float = 1.0  # hidden obstacles are active with boost times the level
    eval_level: float = 1.0
    train_level: float | None = None  # fixed level, None = the curriculum sets it

    landmarks: int = 0  # posts beside the way out, 0 = none
    landmark_post: Tuple[float, float, float] = (0.15, 0.15, 1.8)
    landmark_offset_m: Tuple[float, float] = (1.0, 1.6)
    landmark_clearance_m: float = 0.95
    landmark_spacing_s: float = 0.5
    landmark_probability: float = 0.5
    landmark_eval: float | None = None  # share in evaluation, None = as in training

    doorway_tolerance_m: float = 0.0  # > 0 puts two posts at the reversal
    doorway_post: Tuple[float, float, float] = (0.15, 0.15, 1.8)
    doorway_block_clearance_m: float = 0.3

    out_passable: bool = False  # passable on the way out too
    view_out_s: float = 0.0
    min_key_gap_m: float = 0.0
    key_window_m: float = 0.5
    root_cover_m: float = 0.0

    families: Tuple[Mapping[str, Any], ...] = ()  # name, weight and overrides per family
    family_gap_m: float = 0.3
    family_gap_same_side_m: float = 0.1
    size_options: Tuple[Tuple[float, float, float], ...] = ()
    per_run: bool = False  # one candidate per box, built from all its contacts
    run_merge_s: float = 0.5
    root_cover_min_m: float | None = None
    root_cover_max_m: float | None = None
    hidden_share: float | None = None
    view_margin_run: bool = False
    view_before_s: float = 0.0

    def __post_init__(self) -> None:
        if self.start_rule not in ("view", "clearance") or self.start_tries < 1:
            raise ValueError(f"obstacles.start_rule must be 'view' or 'clearance' (start_tries >= 1), got {self.start_rule!r} / {self.start_tries}")
        if self.start_rule == "clearance" and self.start_clearance_m <= 0.0:
            raise ValueError("obstacles.start_rule clearance needs start_clearance_m > 0 (T's 0.05 m)")
        if self.kind not in KINDS:
            raise ValueError(f"obstacles.kind must be one of {KINDS}, got {self.kind!r}")
        if self.leg not in LEGS:
            raise ValueError(f"obstacles.leg must be one of {LEGS}, got {self.leg!r}")
        if not 0 <= self.count <= self.slots:
            raise ValueError(f"obstacles.count {self.count} must be in [0, slots={self.slots}]")
        if self.passable not in ("one_side", "any_side"):
            raise ValueError(f"obstacles.passable must be one_side or any_side, got {self.passable!r}")
        if (self.return_after_s > 0.0 or self.unseen_from_reversal) and self.leg != "return":
            raise ValueError("obstacles.return_after_s / unseen_from_reversal describe the way back: they need leg='return'")
        if not 0.0 <= self.eval_level <= 1.0:
            raise ValueError(f"obstacles.eval_level must be in [0, 1], got {self.eval_level}")
        if self.train_level is not None and not (self.curriculum and 0.0 <= self.train_level <= 1.0):
            raise ValueError(f"obstacles.train_level needs the curriculum and a value in [0, 1], got {self.train_level!r}")
        if self.landmarks < 0 or self.count + self.landmarks > self.slots:
            raise ValueError(f"obstacles.landmarks {self.landmarks}: count {self.count} + landmarks must fit in slots={self.slots}")
        if self.landmarks and self.doorway_tolerance_m > 0.0:
            raise ValueError("obstacles.landmarks and the doorway both take the last slots: use one of them")
        if not (0.0 <= self.landmark_probability <= 1.0) or not (self.landmark_eval is None or 0.0 <= self.landmark_eval <= 1.0):
            raise ValueError(f"obstacles.landmark_probability / landmark_eval must be in [0, 1], got {self.landmark_probability!r} / {self.landmark_eval!r}")
        if not 0.0 < self.landmark_offset_m[0] <= self.landmark_offset_m[1]:
            raise ValueError(f"obstacles.landmark_offset_m must be an increasing positive range, got {self.landmark_offset_m!r}")
        if self.curriculum_demote not in ("any", "obstacle"):
            raise ValueError(f"obstacles.curriculum_demote must be 'any' or 'obstacle', got {self.curriculum_demote!r}")
        if not self.curriculum_hidden_boost >= 1.0:
            raise ValueError(f"obstacles.curriculum_hidden_boost must be >= 1, got {self.curriculum_hidden_boost!r}")
        if self.doorway_tolerance_m > 0.0 and self.count + 2 > self.slots:
            raise ValueError(f"obstacles.doorway_tolerance_m: the doorway's two posts need two slots after the {self.count} drawn, got slots={self.slots}")
        if self.families:
            if any("count" in dict(family) for family in self.families):
                raise ValueError("obstacles.families are a mixture drawn per stratum: give each a weight, not a count (the top level's count is the strata)")
            if any(float(dict(family).get("weight", 1.0)) <= 0.0 for family in self.families):
                raise ValueError("obstacles.families: every weight must be > 0")
            names = [dict(family).get("name") for family in self.families]
            if len(set(names)) != len(names) or any(not name for name in names):
                raise ValueError(f"obstacles.families need distinct names, got {names}")
            if self.doorway:
                raise NotImplementedError("obstacles.families with a doorway is not built")

    @property
    def doorway(self) -> bool:
        return self.doorway_tolerance_m > 0.0


def _tuples(value: Dict[str, Any]) -> Dict[str, Any]:
    for key in ("size", "lateral_offsets", "doorway_post"):
        if key in value:
            value[key] = tuple(float(v) for v in value[key])
    if "size_options" in value:
        value["size_options"] = tuple(tuple(float(v) for v in size) for size in value["size_options"])
    return value


def obstacle_config(value: Mapping[str, Any] | None) -> ObstacleConfig:
    value = _tuples(dict(value or {}))
    if "families" in value:
        value["families"] = tuple(dict(family) for family in value["families"])
    return ObstacleConfig(**value)


def family_configs(cfg: ObstacleConfig) -> Tuple[ObstacleConfig, ...]:
    out = []
    for family in cfg.families:
        overrides = _tuples({k: v for k, v in dict(family).items() if k not in ("name", "weight")})
        out.append(dataclasses.replace(cfg, families=(), curriculum=False, train_level=None, landmarks=0, **overrides))
    return tuple(out)


def family_weights(cfg: ObstacleConfig) -> np.ndarray:
    return np.asarray([float(dict(family).get("weight", 1.0)) for family in cfg.families], dtype=np.float64)


def family_names(cfg: ObstacleConfig) -> Tuple[str, ...]:
    return tuple(str(dict(family)["name"]) for family in cfg.families)


@dataclasses.dataclass(frozen=True)
class RobotSpheres:
    """Spheres that cover the collision geoms of the robot, S in total.
    local is the centre in the geom frame. geom_pos and geom_quat give the geom pose in its body."""

    geom_ids: np.ndarray
    body_index: np.ndarray
    local: np.ndarray
    radius: np.ndarray
    geom_pos: np.ndarray
    geom_quat: np.ndarray

    @property
    def count(self) -> int:
        return int(self.radius.shape[0])


def robot_spheres(mj_model: mujoco.MjModel, robot_body_ids: np.ndarray, skip_geoms: Sequence[int] = ()) -> RobotSpheres:
    body_index = {int(body): index for index, body in enumerate(robot_body_ids)}
    skipped = {int(geom) for geom in skip_geoms}
    geom_ids, bodies, local, radius, pos, quat = [], [], [], [], [], []
    for geom in range(mj_model.ngeom):
        body = int(mj_model.geom_bodyid[geom])
        if body not in body_index or int(mj_model.geom_group[geom]) != COLLISION_GROUP or geom in skipped:
            continue
        kind = int(mj_model.geom_type[geom])
        size = mj_model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            centres, r = [np.zeros(3)], float(size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            half = float(size[1])
            centres, r = [np.array([0.0, 0.0, z]) for z in (-half, 0.0, half)], float(size[0])
        else:
            raise NotImplementedError(f"collision geom {mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom)} of type {kind} is not a sphere or capsule")
        wxyz = mj_model.geom_quat[geom]
        for centre in centres:
            geom_ids.append(geom)
            bodies.append(body_index[body])
            local.append(centre)
            radius.append(r)
            pos.append(mj_model.geom_pos[geom])
            quat.append([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])
    if not geom_ids:
        raise ValueError("no collision geom (group 3) on the robot's bodies")
    return RobotSpheres(
        geom_ids=np.asarray(geom_ids, dtype=np.int32),
        body_index=np.asarray(bodies, dtype=np.int32),
        local=np.asarray(local, dtype=np.float32),
        radius=np.asarray(radius, dtype=np.float32),
        geom_pos=np.asarray(pos, dtype=np.float32),
        geom_quat=np.asarray(quat, dtype=np.float32),
    )


def grasp_geom_ids(mj_model: mujoco.MjModel, grasp: Any) -> Tuple[int, ...]:
    if grasp is None:
        return ()
    import json
    from importlib import resources

    names = [f"{side}_palm_collision" for side in ("left", "right")] if getattr(grasp, "palms", None) else []
    for entry in getattr(grasp, "robot_geoms", None) or ():
        if str(entry).endswith(".json"):
            table = json.loads(resources.files("holosoma").joinpath("data", "robots", str(entry)).read_text())
            names += [str(row["name"]) for row in table["colliders"]]
    out = []
    for name in names:
        ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, prefix + name) for prefix in ("", "robot_")]
        found = [i for i in ids if i >= 0]
        if len(found) != 1:
            raise ValueError(f"grasp geom {name!r}: {len(found)} model geoms match (prefixes '' and 'robot_')")
        out.append(int(found[0]))
    return tuple(out)


def _cross_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


def _rotate_np(quat_xyzw: np.ndarray, vec: np.ndarray) -> np.ndarray:
    xyz, w = quat_xyzw[..., :3], quat_xyzw[..., 3:]
    t = 2.0 * _cross_np(xyz, vec)
    return vec + w * t + _cross_np(xyz, t)


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def reference_spheres(spheres: RobotSpheres, body_pos: np.ndarray, body_quat: np.ndarray) -> np.ndarray:
    """Return the sphere centres [T, S, 3] of the reference from body poses [T, B, 3], [T, B, 4]."""
    pos = body_pos[:, spheres.body_index].astype(np.float64)
    quat = body_quat[:, spheres.body_index].astype(np.float64)
    geom_quat = _quat_mul_np(quat, np.broadcast_to(spheres.geom_quat, quat.shape))
    geom_pos = pos + _rotate_np(quat, np.broadcast_to(spheres.geom_pos, pos.shape))
    return geom_pos + _rotate_np(geom_quat, np.broadcast_to(spheres.local, pos.shape))


def _rotate_jnp(quat_xyzw: jax.Array, vec: jax.Array) -> jax.Array:
    xyz, w = quat_xyzw[..., :3], quat_xyzw[..., 3:]
    t = 2.0 * jnp.cross(xyz, vec)
    return vec + w * t + jnp.cross(xyz, t)


def _quat_mul_jnp(a: jax.Array, b: jax.Array) -> jax.Array:
    ax, ay, az, aw = jnp.moveaxis(a, -1, 0)
    bx, by, bz, bw = jnp.moveaxis(b, -1, 0)
    return jnp.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def reference_spheres_jnp(spheres: RobotSpheres, body_pos: jax.Array, body_quat: jax.Array) -> jax.Array:
    index = jnp.asarray(spheres.body_index)
    pos = body_pos[..., index, :]
    quat = body_quat[..., index, :]
    geom_quat = _quat_mul_jnp(quat, jnp.broadcast_to(jnp.asarray(spheres.geom_quat, dtype=quat.dtype), quat.shape))
    geom_pos = pos + _rotate_jnp(quat, jnp.broadcast_to(jnp.asarray(spheres.geom_pos, dtype=pos.dtype), pos.shape))
    return geom_pos + _rotate_jnp(geom_quat, jnp.broadcast_to(jnp.asarray(spheres.local, dtype=pos.dtype), pos.shape))


def start_gap(spheres: RobotSpheres, body_pos: jax.Array, body_quat: jax.Array, centres: jax.Array, halves: jax.Array) -> jax.Array:
    """Return the least gap in m of the reference to the boxes [..., slots, 3], negative inside."""
    balls = reference_spheres_jnp(spheres, body_pos, body_quat)
    gap = jnp.maximum(jnp.abs(balls[..., :, None, :] - centres[..., None, :, :]) - halves[..., None, :, :], 0.0)
    inside = jnp.all(jnp.abs(balls[..., :, None, :] - centres[..., None, :, :]) < halves[..., None, :, :], axis=-1)
    distance = jnp.sqrt(jnp.sum(gap * gap, axis=-1)) - jnp.asarray(spheres.radius, dtype=gap.dtype)[:, None]
    distance = jnp.where(inside, -jnp.asarray(spheres.radius, dtype=gap.dtype)[:, None], distance)
    return jnp.min(distance, axis=(-2, -1))


def clear_start(cfg: "ObstacleConfig", spheres: RobotSpheres, frames: Any, candidates: jax.Array, fallback: jax.Array, centres: jax.Array,
                halves: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the first candidate start frame that keeps start_clearance_m, else fallback.
    candidates: [K, N] frames, centres, halves: [N, slots, 3]. Returns time [N] and clear [N]."""
    pos = jnp.asarray(frames.body_pos_w)[candidates]
    quat = jnp.asarray(frames.body_quat_w)[candidates]
    gaps = start_gap(spheres, pos, quat, centres[None], halves[None])
    ok = gaps >= float(cfg.start_clearance_m)
    first = jnp.argmax(ok, axis=0)
    clear = jnp.any(ok, axis=0)
    picked = jnp.take_along_axis(candidates, first[None, :], axis=0)[0]
    return jnp.where(clear, picked, fallback).astype(jnp.int32), clear


def sphere_centres(data: Any, spheres: RobotSpheres) -> jax.Array:
    ids = jnp.asarray(spheres.geom_ids)
    pos = data.geom_xpos[:, ids]
    mat = data.geom_xmat[:, ids]
    local = jnp.asarray(spheres.local)
    return pos + jnp.stack([mat[..., i, 0] * local[:, 0] + mat[..., i, 1] * local[:, 1] + mat[..., i, 2] * local[:, 2] for i in range(3)], axis=-1)


def box_distance(points: jax.Array, centres: jax.Array, halves: jax.Array, yaw: jax.Array | None = None) -> jax.Array:
    """Return the distance from points [N, S, 3] to boxes [N, K, 3], 0 inside. Shape [N, S, K].
    yaw: [N, K] turns the boxes about the vertical, None for axis-aligned boxes."""
    if yaw is not None:
        from forget_me_not.environments.jax.tracking.dense_room import box_distance_yaw

        return box_distance_yaw(points, centres, halves, yaw)
    gap = jnp.maximum(jnp.abs(points[:, :, None, :] - centres[:, None, :, :]) - halves[:, None, :, :], 0.0)
    return jnp.sqrt(jnp.sum(gap * gap, axis=-1))


def contact(data: Any, spheres: RobotSpheres, centres: jax.Array, halves: jax.Array, active: jax.Array, yaw: jax.Array | None = None) -> jax.Array:
    distance = box_distance(sphere_centres(data, spheres), centres, halves, yaw)
    touching = distance < jnp.asarray(spheres.radius)[None, :, None]
    return jnp.any(touching & active[:, None, :], axis=(1, 2))


def contact_slots(data: Any, spheres: RobotSpheres, centres: jax.Array, halves: jax.Array, active: jax.Array, yaw: jax.Array | None = None) -> jax.Array:
    distance = box_distance(sphere_centres(data, spheres), centres, halves, yaw)
    touching = distance < jnp.asarray(spheres.radius)[None, :, None]
    return jnp.any(touching & active[:, None, :], axis=1)


# Head camera in the torso_link frame, MuJoCo camera convention
HEAD_MOUNT_POS = np.array(head_camera_mount().position)
HEAD_MOUNT_QUAT_WXYZ = np.array(head_camera_mount().orientation)


@dataclasses.dataclass(frozen=True)
class CameraModel:
    mount_pos: np.ndarray
    mount_quat_xyzw: np.ndarray
    tan_half_vertical: float
    tan_half_horizontal: float
    near: float
    far: float


def camera_model(config: Any) -> CameraModel | None:
    import math

    for camera in (getattr(config, "sensor", None) or {}).values():
        mount = camera.mount
        if getattr(mount, "target", None) != "torso_link":
            continue
        wxyz = np.asarray(mount.orientation, dtype=np.float64)
        tan_v = math.tan(math.radians(float(camera.vertical_fov)) / 2.0)
        return CameraModel(np.asarray(mount.position, dtype=np.float64), wxyz[[1, 2, 3, 0]], tan_v, tan_v * camera.width / camera.height, 0.2, 4.0)
    tan_v = math.tan(math.radians(58.0) / 2.0)
    return CameraModel(HEAD_MOUNT_POS, HEAD_MOUNT_QUAT_WXYZ[[1, 2, 3, 0]], tan_v, tan_v * 72 / 42, 0.2, 4.0)


def camera_frames(camera: CameraModel, torso_pos: np.ndarray, torso_quat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return the camera position [..., 3] and inverse orientation [..., 4] at each torso pose."""
    cam_pos = torso_pos + _rotate_np(torso_quat, np.broadcast_to(camera.mount_pos, torso_pos.shape))
    cam_quat = _quat_mul_np(torso_quat, np.broadcast_to(camera.mount_quat_xyzw, torso_quat.shape))
    return cam_pos, cam_quat * np.array([-1.0, -1.0, -1.0, 1.0])


def visible(camera: CameraModel, torso_pos: np.ndarray, torso_quat: np.ndarray, points: np.ndarray) -> np.ndarray:
    cam_pos, inverse = camera_frames(camera, torso_pos, torso_quat)
    return visible_from(camera, cam_pos, inverse, points)


def visible_from(camera: CameraModel, cam_pos: np.ndarray, inverse: np.ndarray, points: np.ndarray) -> np.ndarray:
    rel = points[None, :, :] - cam_pos[:, None, :]
    local = _rotate_np(np.broadcast_to(inverse[:, None, :], rel.shape[:-1] + (4,)), rel)
    depth = -local[..., 2]
    ok = (depth >= camera.near) & (depth <= camera.far)
    ok &= np.abs(local[..., 0]) <= depth * camera.tan_half_horizontal
    ok &= np.abs(local[..., 1]) <= depth * camera.tan_half_vertical
    return ok


def seen_with_margin(camera: CameraModel, torso_pos: np.ndarray, torso_quat: np.ndarray, points: np.ndarray, yaw_deg: float, shift_m: float,
                     pitch_deg: float = 0.0) -> bool:
    return any(visible_from(camera, cam_pos.reshape(-1, 3), inverse.reshape(-1, 4), points).any()
               for cam_pos, inverse in margin_camera_frames(camera, torso_pos, torso_quat, yaw_deg, shift_m, pitch_deg))


def margin_camera_frames(camera: CameraModel, torso_pos: np.ndarray, torso_quat: np.ndarray, yaw_deg: float, shift_m: float,
                         pitch_deg: float = 0.0):
    """Return cam_pos [Y, T, 3] and inverse [Y, T, 4] of the camera poses of the view margin."""
    angles = np.radians(np.arange(-yaw_deg, yaw_deg + 1e-9, 5.0)) if yaw_deg > 0 else np.zeros(1)
    yaws = np.stack([np.zeros_like(angles), np.zeros_like(angles), np.sin(angles / 2.0), np.cos(angles / 2.0)], axis=-1)
    pitches = np.radians(np.arange(-pitch_deg, pitch_deg + 1e-9, 5.0)) if pitch_deg > 0 else np.zeros(1)
    frames = len(torso_pos)
    left = _rotate_np(torso_quat, np.broadcast_to(np.array([0.0, 1.0, 0.0]), torso_pos.shape)).copy()
    left[:, 2] = 0.0
    left /= np.maximum(np.linalg.norm(left, axis=-1, keepdims=True), 1e-9)
    out = []
    for pitch in pitches:
        # Pitch about the torso's own lateral axis, so the rotation goes on the right
        tilt = np.broadcast_to(np.array([0.0, np.sin(pitch / 2.0), 0.0, np.cos(pitch / 2.0)]), torso_quat.shape)
        pitched = _quat_mul_np(torso_quat, tilt)
        quats = _quat_mul_np(np.broadcast_to(yaws[:, None, :], (len(yaws), frames, 4)), np.broadcast_to(pitched[None], (len(yaws), frames, 4)))
        for shift in ((0.0,) if shift_m <= 0 else (0.0, -shift_m, shift_m)):
            moved = np.broadcast_to((torso_pos + shift * left)[None], (len(yaws), frames, 3))
            out.append(camera_frames(camera, moved, quats))
    return out


def box_sample_points(centre: np.ndarray, half: np.ndarray, heights: int = 5) -> np.ndarray:
    levels = centre[2] + half[2] * np.linspace(-0.9, 0.9, heights)
    corners = [(sx, sy) for sx in (-1, 1) for sy in (-1, 1)] + [(0, 1), (0, -1), (1, 0), (-1, 0)]
    return np.asarray([[centre[0] + sx * half[0], centre[1] + sy * half[1], z] for sx, sy in corners for z in levels])


# Points of box_sample_points in units of the half sizes, at five heights
BOX_POINT_PATTERN = np.asarray([[sx, sy, z] for sx, sy in [(sx, sy) for sx in (-1, 1) for sy in (-1, 1)] + [(0, 1), (0, -1), (1, 0), (-1, 0)]
                                for z in np.linspace(-0.9, 0.9, 5)], dtype=np.float32)


def _rotate_jnp(quat_xyzw: jax.Array, vec: jax.Array) -> jax.Array:
    xyz, w = quat_xyzw[..., :3], quat_xyzw[..., 3:]
    t = 2.0 * jnp.cross(xyz, vec)
    return vec + w * t + jnp.cross(xyz, t)


def _quat_mul_jnp(a: jax.Array, b: jax.Array) -> jax.Array:
    ax, ay, az, aw = jnp.moveaxis(a, -1, 0)
    bx, by, bz, bw = jnp.moveaxis(b, -1, 0)
    return jnp.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def boxes_in_view(camera: CameraModel, torso_pos: jax.Array, torso_quat_xyzw: jax.Array, centres: jax.Array, halves: jax.Array) -> jax.Array:
    points = centres[:, :, None, :] + halves[:, :, None, :] * jnp.asarray(BOX_POINT_PATTERN)[None, None]
    cam_pos = torso_pos + _rotate_jnp(torso_quat_xyzw, jnp.broadcast_to(jnp.asarray(camera.mount_pos, dtype=torso_pos.dtype), torso_pos.shape))
    cam_quat = _quat_mul_jnp(torso_quat_xyzw, jnp.broadcast_to(jnp.asarray(camera.mount_quat_xyzw, dtype=torso_pos.dtype), torso_quat_xyzw.shape))
    inverse = cam_quat * jnp.array([-1.0, -1.0, -1.0, 1.0], dtype=cam_quat.dtype)
    rel = points - cam_pos[:, None, None, :]
    local = _rotate_jnp(jnp.broadcast_to(inverse[:, None, None, :], rel.shape[:-1] + (4,)), rel)
    depth = -local[..., 2]
    ok = (depth >= camera.near) & (depth <= camera.far)
    ok &= jnp.abs(local[..., 0]) <= depth * camera.tan_half_horizontal
    ok &= jnp.abs(local[..., 1]) <= depth * camera.tan_half_vertical
    return jnp.any(ok, axis=-1)


@dataclasses.dataclass(frozen=True)
class Candidates:
    """Candidate obstacles of every clip as numpy arrays with M rows. A frame of -1 means none."""

    clip: np.ndarray
    centre: np.ndarray
    contact_frame: np.ndarray
    first_contact_frame: np.ndarray
    visible_at_contact: np.ndarray
    seen_before: np.ndarray
    free_side: np.ndarray  # [M] int8: +1 left, -1 right, 0 both
    offset: np.ndarray
    anchor_frame: np.ndarray
    clear_before: np.ndarray
    last_seen: np.ndarray
    first_seen: np.ndarray
    start_clearance: np.ndarray
    contact_end_frame: np.ndarray
    seen_on_return: np.ndarray | None = None
    doorway_gap: np.ndarray | None = None
    doorway_centre: np.ndarray | None = None
    last_seen_out: np.ndarray | None = None
    out_passable: np.ndarray | None = None
    key_gap: np.ndarray | None = None
    root_cover: np.ndarray | None = None
    family: np.ndarray | None = None
    half: np.ndarray | None = None
    run_index: np.ndarray | None = None
    runs: np.ndarray | None = None
    family_names: Tuple[str, ...] | None = None

    @property
    def hidden(self) -> np.ndarray:
        return (self.contact_frame >= 0) & ~self.visible_at_contact & self.seen_before

    @property
    def on_path(self) -> np.ndarray:
        return self.contact_frame >= 0

    def placement_mask(self, cfg: ObstacleConfig, library: MotionLibrary) -> np.ndarray:
        fps = library.fps
        reversal = np.asarray(library.clip_reversal)[self.clip]
        mask = np.ones(self.clip.shape, dtype=bool)
        if cfg.return_after_s > 0.0:
            mask &= (reversal >= 0) & (self.contact_frame - reversal >= int(round(cfg.return_after_s * fps)))
        if cfg.clear_before_s > 0.0:
            mask &= self.clear_before >= int(round(cfg.clear_before_s * fps))
        if cfg.unseen_from_reversal:
            mask &= (reversal >= 0) & (self.last_seen < reversal)
            if self.seen_on_return is not None:
                mask &= ~self.seen_on_return
        if cfg.start_clearance_m > 0.0:
            mask &= self.start_clearance >= cfg.start_clearance_m
        if cfg.view_before_contact_s > 0.0:
            mask &= (self.first_seen >= 0) & (self.first_contact_frame - self.first_seen >= int(round(cfg.view_before_contact_s * fps)))
        if cfg.doorway and self.doorway_gap is not None:
            mask &= self.doorway_gap >= cfg.doorway_block_clearance_m
        if cfg.out_passable and self.out_passable is not None:
            mask &= self.out_passable
        if cfg.root_cover_m > 0.0 and self.root_cover is not None:
            mask &= self.root_cover >= cfg.root_cover_m
        if cfg.min_key_gap_m > 0.0:
            if self.key_gap is None:
                raise ValueError("obstacles.min_key_gap_m needs the candidates built with the place table (build_candidates(places=...))")
            mask &= self.key_gap >= cfg.min_key_gap_m
        if cfg.per_run and self.root_cover is not None:
            if cfg.root_cover_min_m is not None:
                mask &= self.root_cover >= cfg.root_cover_min_m
            if cfg.root_cover_max_m is not None:
                mask &= self.root_cover <= cfg.root_cover_max_m
        if cfg.per_run and cfg.view_margin_run and self.seen_on_return is not None:
            mask &= ~(self.seen_on_return & ~self.visible_at_contact)
        return mask

    def latest_start(self, cfg: ObstacleConfig, library: MotionLibrary) -> np.ndarray:
        latest = self.first_contact_frame - int(round(cfg.start_margin_s * library.fps))
        if cfg.view_out_s > 0.0 and self.last_seen_out is not None:
            latest = np.minimum(latest, np.where(self.last_seen_out >= 0, self.last_seen_out - int(round(cfg.view_out_s * library.fps)), -1))
        if cfg.per_run and cfg.view_before_s > 0.0:
            latest = np.minimum(latest, np.where(self.last_seen >= 0, self.last_seen - int(round(cfg.view_before_s * library.fps)), -1))
        return latest

    def kind_mask(self, kind: str) -> np.ndarray:
        if kind == "hidden":
            return self.hidden
        if kind == "visible":
            return self.on_path & self.visible_at_contact
        return self.on_path & (self.visible_at_contact | self.seen_before)

    def summary(self, library: MotionLibrary) -> Dict[str, Dict[str, int]]:
        out = {}
        for index, name in enumerate(library.clip_names):
            mine = self.clip == index
            out[name] = {
                "candidates": int(mine.sum()),
                "on_path": int((mine & self.on_path).sum()),
                "visible_at_contact": int((mine & self.on_path & self.visible_at_contact).sum()),
                "hidden_seen_before": int((mine & self.hidden).sum()),
                "never_seen": int((mine & self.on_path & ~self.visible_at_contact & ~self.seen_before).sum()),
            }
        return out


def _lateral(direction: np.ndarray) -> np.ndarray:
    return np.stack([-direction[..., 1], direction[..., 0]], axis=-1)


def build_candidates(
    cfg: ObstacleConfig,
    library: MotionLibrary,
    spheres: RobotSpheres,
    camera: CameraModel,
    torso_index: int,
    root_index: int,
    places: np.ndarray | None = None,
    skip_clips: Sequence[int] = (),
) -> Candidates:
    if cfg.families:
        return _family_candidates(cfg, library, spheres, camera, torso_index, root_index, places, skip_clips)
    if cfg.per_run:
        return _run_candidates(cfg, library, spheres, camera, torso_index, root_index, skip_clips)
    half = np.asarray(cfg.size, dtype=np.float64) / 2.0
    offsets = np.arange(cfg.lateral_offsets[0], cfg.lateral_offsets[1] + 1e-9, cfg.offset_step)
    offsets = np.concatenate([offsets, -offsets])
    shifts = np.arange(-cfg.lane_half_width, cfg.lane_half_width + 1e-9, 0.05)
    frames = library.frames
    pos_all = np.asarray(frames.body_pos_w, dtype=np.float64)
    quat_all = np.asarray(frames.body_quat_w, dtype=np.float64)
    window = int(round(cfg.window_s * library.fps))
    names = ("clip", "centre", "contact_frame", "first_contact_frame", "visible_at_contact", "seen_before", "free_side", "offset", "anchor_frame", "clear_before", "last_seen", "first_seen", "start_clearance", "contact_end_frame", "seen_on_return",
             "last_seen_out", "out_passable", "key_gap", "root_cover")
    margin = cfg.view_margin_yaw_deg > 0.0 or cfg.view_margin_shift_m > 0.0 or cfg.view_margin_pitch_deg > 0.0 or cfg.unseen_until_passed

    def one_clip(clip_index: int) -> Dict[str, list]:
        columns: Dict[str, list] = {k: [] for k in names}
        start, end = int(library.clip_start[clip_index]), int(library.clip_end[clip_index])
        reversal = int(library.clip_reversal[clip_index])
        pos, quat = pos_all[start:end], quat_all[start:end]
        balls = reference_spheres(spheres, pos, quat)
        radius = spheres.radius.astype(np.float64)
        root = pos[:, root_index, :2]
        horizon = 10
        velocity = (root[np.minimum(np.arange(len(root)) + horizon, len(root) - 1)] - root[np.maximum(np.arange(len(root)) - horizon, 0)])
        velocity = velocity / (np.maximum(np.minimum(np.arange(len(root)) + horizon, len(root) - 1) - np.maximum(np.arange(len(root)) - horizon, 0), 1)[:, None] / library.fps)
        speed = np.linalg.norm(velocity, axis=-1)
        if cfg.leg == "any" or reversal < 0:
            leg_start, leg_end = 0, end - start
        elif cfg.leg == "out":
            leg_start, leg_end = 0, reversal - start
        else:
            leg_start, leg_end = reversal - start, end - start
        anchors = [t for t in range(leg_start, leg_end, cfg.anchor_stride) if speed[t] >= cfg.min_speed]
        cam_pos_clip, cam_inverse_clip = camera_frames(camera, pos[:, torso_index], quat[:, torso_index])
        back = reversal - start
        margin_frames = None
        if margin and reversal >= 0:
            margin_frames = margin_camera_frames(camera, pos[back:, torso_index], quat[back:, torso_index], cfg.view_margin_yaw_deg, cfg.view_margin_shift_m,
                                                 cfg.view_margin_pitch_deg)
        reach_xy = float(np.max(np.linalg.norm(balls[..., :2] - root[:, None, :], axis=-1) + radius[None, :]))
        box_xy = float(np.linalg.norm(half[:2]))
        shift_moves = np.zeros((len(shifts), 3))
        for t in anchors:
            direction = velocity[t] / speed[t]
            lateral = _lateral(direction)
            for index, delta in enumerate(shifts):
                shift_moves[index] = np.concatenate([delta * lateral, [0.0]])
            for offset in offsets:
                xy = root[t] + offset * lateral
                centre = np.array([xy[0], xy[1], half[2]])
                # Contact frames of the reference with the box
                near = np.flatnonzero(np.linalg.norm(root - xy, axis=-1) <= reach_xy + box_xy + 1e-6)
                if len(near) == 0:
                    continue
                touching = np.zeros(balls.shape[:2], dtype=bool)
                gap = np.maximum(np.abs(balls[near] - centre) - half, 0.0)
                touching[near] = np.sqrt(np.sum(gap * gap, axis=-1)) < radius
                touch_frames = np.flatnonzero(touching.any(axis=1))
                in_leg = touch_frames[(touch_frames >= leg_start) & (touch_frames < leg_end)]
                if len(in_leg) == 0:
                    continue
                t_contact = int(in_leg[0])
                points = box_sample_points(centre, half)
                seen = visible_from(camera, cam_pos_clip, cam_inverse_clip, points).any(axis=1)
                lo = max(0, t_contact - window)
                visible_at_contact = bool(seen[lo : t_contact + 1].any())
                seen_before = bool(seen[:lo].any())
                # Passability: the whole reference is shifted sideways around the contact
                span = slice(max(0, t_contact - window), min(len(pos), t_contact + window + 1))
                moved = balls[span][None] + shift_moves[:, None, None, :]
                gap = np.maximum(np.abs(moved - centre) - half, 0.0)
                clear = ~(np.sqrt(np.sum(gap * gap, axis=-1)) < radius).any(axis=(1, 2))
                sides = [np.sign(delta) for delta, ok in zip(shifts, clear) if ok]
                left, right = any(s > 0 for s in sides), any(s < 0 for s in sides)
                if not (left or right):
                    continue
                if cfg.passable == "one_side" and left == right:
                    continue
                columns["clip"].append(clip_index)
                columns["centre"].append(centre)
                columns["contact_frame"].append(start + t_contact)
                columns["first_contact_frame"].append(start + int(touch_frames[0]))
                columns["visible_at_contact"].append(visible_at_contact)
                columns["seen_before"].append(seen_before)
                columns["free_side"].append(0 if (left and right) else (1 if left else -1))
                columns["offset"].append(offset)
                columns["anchor_frame"].append(start + t)
                earlier = touch_frames[touch_frames < t_contact]
                columns["clear_before"].append(t_contact - (int(earlier[-1]) + 1) if len(earlier) else t_contact)
                views = np.flatnonzero(seen[: t_contact + 1])
                columns["last_seen"].append(start + int(views[-1]) if len(views) else -1)
                every_view = np.flatnonzero(seen)
                columns["first_seen"].append(start + int(every_view[0]) if len(every_view) else -1)
                latest = max(int(touch_frames[0]) - int(round(cfg.start_margin_s * library.fps)), 0) + 1
                gap = np.maximum(np.abs(balls[:latest] - centre) - half, 0.0)
                columns["start_clearance"].append(float((np.sqrt(np.sum(gap * gap, axis=-1)) - radius).min()))
                run_end = t_contact
                while run_end + 1 < len(touching) and touching[run_end + 1].any():
                    run_end += 1
                columns["contact_end_frame"].append(start + run_end)
                if margin and reversal >= 0 and t_contact >= back and (len(views) == 0 or int(views[-1]) < back):
                    until = (run_end if cfg.unseen_until_passed else t_contact) + 1
                    frames = until - back
                    columns["seen_on_return"].append(any(visible_from(camera, cam_pos[:, :frames].reshape(-1, 3), inverse[:, :frames].reshape(-1, 4), points).any()
                                                         for cam_pos, inverse in margin_frames))
                else:
                    columns["seen_on_return"].append(False)
                out_views = every_view[every_view < back] if reversal >= 0 else every_view
                columns["last_seen_out"].append(start + int(out_views[-1]) if len(out_views) else -1)
                first_touch = int(touch_frames[0])
                if cfg.out_passable and reversal >= 0 and first_touch < back:
                    out_lateral = _lateral(velocity[first_touch] / max(float(speed[first_touch]), 1e-6))
                    out_moves = np.concatenate([shifts[:, None] * out_lateral[None, :], np.zeros((len(shifts), 1))], axis=1)
                    span_out = slice(max(0, first_touch - window), min(back, first_touch + window + 1))
                    moved_out = balls[span_out][None] + out_moves[:, None, None, :]
                    gap_out = np.maximum(np.abs(moved_out - centre) - half, 0.0)
                    columns["out_passable"].append(bool((~(np.sqrt(np.sum(gap_out * gap_out, axis=-1)) < radius).any(axis=(1, 2))).any()))
                else:
                    columns["out_passable"].append(True)
                run = root[t_contact : run_end + 1]
                columns["root_cover"].append(float(np.max(np.minimum(half[0] - np.abs(run[:, 0] - xy[0]), half[1] - np.abs(run[:, 1] - xy[1])))))
                if places is not None and reversal >= 0:
                    here = float(places[start + t_contact])
                    same = np.flatnonzero(np.abs(np.asarray(places[start:reversal], dtype=np.float64) - here) <= cfg.key_window_m)
                    columns["key_gap"].append(float(np.linalg.norm(root[same] - xy, axis=-1).min()) if len(same) else np.inf)
                else:
                    columns["key_gap"].append(np.inf)
        return columns

    skipped = {int(c) for c in skip_clips}
    built = [index for index in range(library.num_clips) if index not in skipped]
    workers = max(1, min(len(built), os.cpu_count() or 1))
    if workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            per_clip = list(pool.map(one_clip, built))
    else:
        per_clip = [one_clip(index) for index in built]
    columns = {k: [value for part in per_clip for value in part[k]] for k in names}
    if not columns["clip"]:
        raise ValueError("no obstacle candidate on any clip: widen lateral_offsets, the lane or the leg")
    doorway_centre, doorway_gap = None, None
    if cfg.doorway:
        doorway_centre = doorway_posts(cfg, library, spheres, torso_index)
        post_half = np.asarray(cfg.doorway_post, dtype=np.float64) / 2.0
        clip_of = np.asarray(columns["clip"])
        centres = np.asarray(columns["centre"], dtype=np.float64)
        posts = doorway_centre[clip_of]
        gap_xy = np.maximum(np.abs(centres[:, None, :2] - posts[..., :2]) - (half[None, None, :2] + post_half[None, None, :2]), 0.0)
        doorway_gap = np.sqrt(np.sum(gap_xy * gap_xy, axis=-1)).min(axis=1).astype(np.float32)
    return Candidates(
        clip=np.asarray(columns["clip"], dtype=np.int32),
        centre=np.asarray(columns["centre"], dtype=np.float32),
        contact_frame=np.asarray(columns["contact_frame"], dtype=np.int32),
        first_contact_frame=np.asarray(columns["first_contact_frame"], dtype=np.int32),
        visible_at_contact=np.asarray(columns["visible_at_contact"], dtype=bool),
        seen_before=np.asarray(columns["seen_before"], dtype=bool),
        free_side=np.asarray(columns["free_side"], dtype=np.int8),
        offset=np.asarray(columns["offset"], dtype=np.float32),
        anchor_frame=np.asarray(columns["anchor_frame"], dtype=np.int32),
        clear_before=np.asarray(columns["clear_before"], dtype=np.int32),
        last_seen=np.asarray(columns["last_seen"], dtype=np.int32),
        first_seen=np.asarray(columns["first_seen"], dtype=np.int32),
        start_clearance=np.asarray(columns["start_clearance"], dtype=np.float32),
        contact_end_frame=np.asarray(columns["contact_end_frame"], dtype=np.int32),
        seen_on_return=np.asarray(columns["seen_on_return"], dtype=bool) if margin else None,
        doorway_gap=doorway_gap,
        doorway_centre=None if doorway_centre is None else doorway_centre.astype(np.float32),
        last_seen_out=np.asarray(columns["last_seen_out"], dtype=np.int32),
        out_passable=np.asarray(columns["out_passable"], dtype=bool),
        key_gap=np.asarray(columns["key_gap"], dtype=np.float32) if places is not None else None,
        root_cover=np.asarray(columns["root_cover"], dtype=np.float32),
    )


def doorway_posts(cfg: ObstacleConfig, library: MotionLibrary, spheres: RobotSpheres, torso_index: int) -> np.ndarray:
    """Return the two doorway posts [C, 2, 3] of each clip, left then right of the reversal pose."""
    post_half = np.asarray(cfg.doorway_post, dtype=np.float64) / 2.0
    pos_all = np.asarray(library.frames.body_pos_w, dtype=np.float64)
    quat_all = np.asarray(library.frames.body_quat_w, dtype=np.float64)
    radius = spheres.radius.astype(np.float64)
    out = np.zeros((library.num_clips, 2, 3))
    for clip in range(library.num_clips):
        start, end, reversal = int(library.clip_start[clip]), int(library.clip_end[clip]), int(library.clip_reversal[clip])
        if reversal < 0:
            raise ValueError("obstacles.doorway_tolerance_m: every clip must be a round trip")
        torso = pos_all[reversal, torso_index]
        lateral = _rotate_np(quat_all[reversal, torso_index][None], np.array([[0.0, 1.0, 0.0]]))[0]
        lateral[2] = 0.0
        lateral /= max(np.linalg.norm(lateral), 1e-9)
        stand = reference_spheres(spheres, pos_all[reversal : reversal + 1], quat_all[reversal : reversal + 1])[0]
        reach = float(np.max(np.abs((stand[:, :2] - torso[None, :2]) @ lateral[:2]) + radius))
        every = reference_spheres(spheres, pos_all[start:end], quat_all[start:end])
        offset = reach + cfg.doorway_tolerance_m + post_half[1]
        for _ in range(20):
            clearance = np.inf
            for sign in (1.0, -1.0):
                post = np.array([*(torso[:2] + sign * offset * lateral[:2]), post_half[2]])
                gap = np.maximum(np.abs(every - post) - post_half, 0.0)
                clearance = min(clearance, float((np.sqrt(np.sum(gap * gap, axis=-1)) - radius).min()))
            if clearance >= 0.5 * cfg.doorway_tolerance_m - 1e-6:
                break
            offset += 0.5 * cfg.doorway_tolerance_m - clearance + 0.005
        else:
            raise ValueError(f"doorway of clip {library.clip_names[clip]}: widening does not clear the reference ({clearance:.3f} m)")
        for side_index, sign in enumerate((1.0, -1.0)):
            out[clip, side_index, :2] = torso[:2] + sign * offset * lateral[:2]
            out[clip, side_index, 2] = post_half[2]
    return out


@dataclasses.dataclass(frozen=True)
class LandmarkTable:
    """Candidate places of the posts beside the way out, per clip, padded to R rows."""

    xy: np.ndarray
    rows: np.ndarray
    anchor: np.ndarray
    half: np.ndarray


LANDMARK_MIN_GAP_M = 0.5


def landmark_table(cfg: ObstacleConfig, library: MotionLibrary, torso_index: int) -> LandmarkTable:
    pos = np.asarray(library.frames.body_pos_w, dtype=np.float64)[:, torso_index]
    quat = np.asarray(library.frames.body_quat_w, dtype=np.float64)[:, torso_index]
    step = max(1, int(round(cfg.landmark_spacing_s * library.fps)))
    offsets = np.linspace(cfg.landmark_offset_m[0], cfg.landmark_offset_m[1], 4)
    places, anchors = [], []
    for clip in range(library.num_clips):
        start, end = int(library.clip_start[clip]), int(library.clip_end[clip])
        reversal = int(library.clip_reversal[clip])
        out_end = reversal if reversal >= 0 else end
        path = pos[start:end, :2]
        kept, kept_anchor = [], []
        for frame in range(start, out_end, step):
            lateral = _rotate_np(quat[frame][None], np.array([[0.0, 1.0, 0.0]]))[0][:2]
            lateral /= max(np.linalg.norm(lateral), 1e-9)
            for sign in (1.0, -1.0):
                for offset in offsets:
                    xy = pos[frame, :2] + sign * offset * lateral
                    if float(np.min(np.linalg.norm(path - xy[None], axis=-1))) < cfg.landmark_clearance_m:
                        continue
                    # A reference that stands still gives the same place again
                    if kept and float(np.min(np.linalg.norm(np.asarray(kept) - xy[None], axis=-1))) < LANDMARK_MIN_GAP_M:
                        continue
                    kept.append(xy)
                    kept_anchor.append(frame)
        places.append(np.asarray(kept, dtype=np.float32).reshape(-1, 2))
        anchors.append(np.asarray(kept_anchor, dtype=np.int32))
    rows = np.asarray([len(p) for p in places], dtype=np.int32)
    width = max(int(rows.max()), 1)
    xy = np.zeros((library.num_clips, width, 2), dtype=np.float32)
    anchor = np.full((library.num_clips, width), -1, dtype=np.int32)
    for clip, (p, a) in enumerate(zip(places, anchors)):
        xy[clip, : len(p)] = p
        anchor[clip, : len(a)] = a
    return LandmarkTable(xy=xy, rows=rows, anchor=anchor, half=np.asarray(cfg.landmark_post, dtype=np.float32) / 2.0)


def place_landmarks(cfg: ObstacleConfig, table: LandmarkTable, key: jax.Array, clip: jax.Array, centres: jax.Array, halves: jax.Array,
                    probability: float) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Write the episode's posts into the slots after count. Returns centres, halves and on [N]."""
    num = clip.shape[0]
    k, first = int(cfg.landmarks), int(cfg.count)
    on_key, pick_key = jax.random.split(key)
    on = jax.random.uniform(on_key, (num,)) < probability
    rows = jnp.asarray(table.rows)[clip]
    width = table.xy.shape[1]
    scores = jax.random.uniform(pick_key, (num, width))
    scores = jnp.where(jnp.arange(width)[None, :] < rows[:, None], scores, 2.0)
    order = jnp.argsort(scores, axis=1)[:, :k]
    valid = on[:, None] & (jnp.take_along_axis(scores, order, axis=1) < 1.5)
    xy = jnp.take_along_axis(jnp.asarray(table.xy)[clip], order[..., None], axis=1)
    half = jnp.asarray(table.half)
    post = jnp.concatenate([xy, jnp.full((num, k, 1), half[2])], axis=-1)
    park = jnp.broadcast_to(jnp.array([0.0, 0.0, PARK_Z]), post.shape)
    centres = centres.at[:, first : first + k].set(jnp.where(valid[..., None], post, park))
    halves = halves.at[:, first : first + k].set(jnp.where(valid[..., None], jnp.broadcast_to(half, post.shape), PARK_HALF))
    return centres, halves, on


@dataclasses.dataclass(frozen=True)
class DrawTables:
    """Cumulative draw weights of the candidates per clip C and stratum K."""

    cdf: np.ndarray
    valid: np.ndarray
    centre: np.ndarray
    half: np.ndarray
    latest_start: np.ndarray
    cdf_side: np.ndarray | None = None  # [C, K, 2, M], side 0 = free left
    free_side: np.ndarray | None = None
    doorway_centre: np.ndarray | None = None
    doorway_half: np.ndarray | None = None


def drawable(cfg: ObstacleConfig, candidates: Candidates, library: MotionLibrary) -> np.ndarray:
    latest_start = candidates.latest_start(cfg, library)
    return candidates.kind_mask(cfg.kind) & candidates.placement_mask(cfg, library) & (latest_start >= library.clip_start[candidates.clip])


# Horizon after a contact and the heading change that counts as a turn
TURN_HORIZON_S = 1.0
TURN_MIN_DEG = 15.0


def turn_class(candidates: Candidates, library: MotionLibrary, root_index: int) -> np.ndarray:
    """Return the turn of the reference after each contact: +1 left, -1 right, 0 none. Shape [M]."""
    root = np.asarray(library.frames.body_pos_w, dtype=np.float64)[:, root_index, :2]
    contact = np.asarray(candidates.contact_frame, dtype=np.int64)
    clip = np.asarray(candidates.clip, dtype=np.int64)
    lo, hi = np.asarray(library.clip_start, dtype=np.int64)[clip], np.asarray(library.clip_end, dtype=np.int64)[clip] - 1
    half, ahead = int(round(0.5 * library.fps)), int(round(TURN_HORIZON_S * library.fps))

    def heading(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = root[np.clip(b, lo, hi)] - root[np.clip(a, lo, hi)]
        return np.arctan2(d[:, 1], d[:, 0])

    change = heading(contact + half, contact + half + ahead) - heading(contact - half, contact + half)
    change = (change + np.pi) % (2.0 * np.pi) - np.pi
    limit = np.deg2rad(TURN_MIN_DEG)
    return np.where(contact < 0, 0, np.where(change > limit, 1, np.where(change < -limit, -1, 0))).astype(np.int64)


def draw_tables(cfg: ObstacleConfig, candidates: Candidates, library: MotionLibrary, root_index: int = 0) -> DrawTables:
    """Split each clip's drawable candidates by contact frame into count equal time strata."""
    if cfg.families:
        return _multi_draw_tables(cfg, candidates, library, root_index)
    if cfg.balance_hidden_sides:
        raise ValueError("obstacles.balance_hidden_sides balances the mixture draw (obstacles.families); this config has no families")
    strata = max(cfg.count, 1)
    latest_start = candidates.latest_start(cfg, library)
    mask = drawable(cfg, candidates, library)
    gap = int(round(cfg.stratum_gap_s * library.fps))
    cdf = np.zeros((library.num_clips, strata, len(mask)), dtype=np.float32)
    valid = np.zeros((library.num_clips, strata), dtype=bool)
    by_side = cfg.separation_m > 0.0 and cfg.count > 1
    cdf_side = np.zeros((library.num_clips, strata, 2, len(mask)), dtype=np.float32) if by_side else None
    for clip in range(library.num_clips):
        mine = mask & (candidates.clip == clip)
        if not mine.any():
            continue
        frames = candidates.contact_frame[mine]
        lo, hi = frames.min(), frames.max() + 1
        stratum = np.zeros(len(mask), dtype=np.int64) - 1
        stratum[mine] = np.minimum(((candidates.contact_frame[mine] - lo) * strata) // max(hi - lo, 1), strata - 1)
        if gap > 0 and strata > 1:
            # Drop candidates within half of stratum_gap_s of a boundary between two strata
            bounds = lo + (np.arange(1, strata) * (hi - lo)) / strata
            near = np.min(np.abs(candidates.contact_frame[:, None] - bounds[None, :]), axis=1) < gap / 2.0
            stratum[near] = -1
        for k in range(strata):
            weights = (stratum == k).astype(np.float32)
            if cfg.balance_sides:
                weights = _balanced(weights, candidates, int(round(cfg.balance_bin_s * library.fps)))
            valid[clip, k] = weights.sum() > 0
            cdf[clip, k] = np.cumsum(weights)
            if by_side:
                for side_index, sign in enumerate((1, -1)):
                    cdf_side[clip, k, side_index] = np.cumsum(weights * (candidates.free_side == sign))
                valid[clip, k] &= bool((cdf_side[clip, k, :, -1] > 0).all())
    doorway = cfg.doorway and candidates.doorway_centre is not None
    return DrawTables(cdf=cdf, valid=valid, centre=candidates.centre, half=np.asarray(cfg.size, dtype=np.float32) / 2.0, latest_start=latest_start.astype(np.int32),
                      cdf_side=cdf_side, free_side=candidates.free_side.astype(np.int8) if by_side else None,
                      doorway_centre=candidates.doorway_centre if doorway else None,
                      doorway_half=(np.asarray(cfg.doorway_post, dtype=np.float32) / 2.0) if doorway else None)


def _balanced(weights: np.ndarray, candidates: Candidates, bin_frames: int) -> np.ndarray:
    """Reweight so that both free sides carry equal weight in every contact-time bin."""
    out = np.zeros_like(weights)
    chosen = weights > 0
    bins = candidates.contact_frame // max(bin_frames, 1)
    for b in np.unique(bins[chosen]):
        left = chosen & (bins == b) & (candidates.free_side > 0)
        right = chosen & (bins == b) & (candidates.free_side < 0)
        if left.any() and right.any():
            out[left] = 0.5 / left.sum()
            out[right] = 0.5 / right.sum()
    return out.astype(np.float32)


def draw(
    cfg: ObstacleConfig, tables: DrawTables, key: jax.Array, clip: jax.Array, level: jax.Array | None = None, level_key: jax.Array | None = None
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Draw the obstacles of the environments that play clip [N].
    Returns centres, halves: [N, slots, 3], active: [N, slots], latest_start: [N].
    level: [N] probability that a drawn obstacle stays active, None keeps every obstacle active."""
    return draw_with_index(cfg, tables, key, clip, level=level, level_key=level_key)[:4]


def draw_with_index(
    cfg: ObstacleConfig, tables: DrawTables, key: jax.Array, clip: jax.Array, level: jax.Array | None = None, level_key: jax.Array | None = None
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return draw() and index [N, slots], the candidate of each obstacle or -1 when parked."""
    if isinstance(tables, MultiDrawTables):
        return _multi_draw(cfg, tables, key, clip, level, level_key)
    if cfg.curriculum_hidden_boost != 1.0:
        raise ValueError("obstacles.curriculum_hidden_boost needs the mixture draw (obstacles.families)")
    num_envs = clip.shape[0]
    centres = jnp.broadcast_to(jnp.array([0.0, 0.0, PARK_Z]), (num_envs, cfg.slots, 3))
    halves = jnp.full((num_envs, cfg.slots, 3), PARK_HALF)
    active = jnp.zeros((num_envs, cfg.slots), dtype=bool)
    no_limit = jnp.full((num_envs,), jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    none = jnp.full((num_envs, cfg.slots), -1, dtype=jnp.int32)
    if cfg.count == 0:
        return centres, halves, active, no_limit, none
    cdf = jnp.asarray(tables.cdf)[clip]
    total = cdf[..., -1]
    valid = jnp.asarray(tables.valid)[clip] & (total > 0)

    def pick(pick_key):
        u = jax.random.uniform(pick_key, total.shape) * total
        chosen_index = jax.vmap(jax.vmap(lambda c, v: jnp.searchsorted(c, v, side="right")))(cdf, u)
        return jnp.clip(chosen_index, 0, tables.centre.shape[0] - 1)

    if cfg.separation_m <= 0.0 or cfg.count < 2:
        index = pick(key)
    else:
        # Draw the free side of each obstacle first, 0 for left and 1 for right.
        # Then try layouts until all obstacles keep their distance.
        side_key, key = jax.random.split(key)
        side = jax.random.bernoulli(side_key, 0.5, total.shape).astype(jnp.int32)
        cdf = jnp.take_along_axis(jnp.asarray(tables.cdf_side)[clip], side[..., None, None], axis=2)[:, :, 0]
        total = cdf[..., -1]
        valid = valid & (total > 0)
        tries = jnp.stack([pick(try_key) for try_key in jax.random.split(key, cfg.separation_tries)])
        xy = jnp.asarray(tables.centre)[tries][..., :2]
        gap = jnp.sqrt(jnp.sum(jnp.square(xy[..., :, None, :] - xy[..., None, :, :]), axis=-1))
        pair = valid[None, :, :, None] & valid[None, :, None, :] & ~jnp.eye(cfg.count, dtype=bool)
        same = side[:, :, None] == side[:, None, :]
        need = jnp.where(same, cfg.separation_same_side_m if cfg.separation_same_side_m >= 0.0 else cfg.separation_m, cfg.separation_m)
        close = pair & (gap < need[None])
        good = ~jnp.any(close, axis=(-1, -2))
        first_good = jnp.argmax(good, axis=0)
        index = jnp.take_along_axis(tries, first_good[None, :, None], axis=0)[0]
        # Without a good layout, keep the first and park the later obstacle of each close pair
        later = jnp.any(jnp.triu(close[0], k=1).transpose(0, 2, 1), axis=-1)
        valid = valid & (jnp.any(good, axis=0)[:, None] | ~later)
    if level is not None:
        if level_key is None:
            raise ValueError("draw: a level needs its own key (level_key)")
        valid = valid & (jax.random.uniform(level_key, valid.shape) < level[:, None])
    chosen = jnp.asarray(tables.centre)[index]
    k = cfg.count
    centres = centres.at[:, :k].set(jnp.where(valid[..., None], chosen, centres[:, :k]))
    halves = halves.at[:, :k].set(jnp.where(valid[..., None], jnp.asarray(tables.half), halves[:, :k]))
    active = active.at[:, :k].set(valid)
    latest = jnp.min(jnp.where(valid, jnp.asarray(tables.latest_start)[index], jnp.iinfo(jnp.int32).max), axis=-1)
    drawn = none.at[:, :k].set(jnp.where(valid, index, -1).astype(jnp.int32))
    if tables.doorway_centre is not None:
        # The doorway posts take the last two slots
        posts = jnp.asarray(tables.doorway_centre)[clip]
        centres = centres.at[:, -2:].set(posts)
        halves = halves.at[:, -2:].set(jnp.broadcast_to(jnp.asarray(tables.doorway_half), posts.shape))
        active = active.at[:, -2:].set(True)
    return centres, halves, active, latest.astype(jnp.int32), drawn


_RUN_COLUMNS = ("clip", "centre", "half", "contact_frame", "first_contact_frame", "visible_at_contact", "seen_before", "free_side", "offset",
                "anchor_frame", "clear_before", "last_seen", "first_seen", "start_clearance", "contact_end_frame", "seen_on_return", "root_cover",
                "run_index", "runs")


def _contact_runs(frames: np.ndarray, merge: int) -> list:
    """Return the runs (first, last) of consecutive frames, closing gaps of up to merge frames."""
    if len(frames) == 0:
        return []
    breaks = np.flatnonzero(np.diff(frames) > merge + 1)
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(frames) - 1]])
    return [(int(frames[a]), int(frames[b])) for a, b in zip(starts, ends)]


def _run_candidates(cfg: ObstacleConfig, library: MotionLibrary, spheres: RobotSpheres, camera: CameraModel, torso_index: int, root_index: int,
                    skip_clips: Sequence[int] = ()) -> Candidates:
    """Build the rows of per_run: one row per box position, labelled by its defining contact run."""
    sizes = cfg.size_options or (tuple(cfg.size),)
    offsets = np.arange(cfg.lateral_offsets[0], cfg.lateral_offsets[1] + 1e-9, cfg.offset_step)
    offsets = np.concatenate([offsets, -offsets])
    shifts = np.arange(-cfg.lane_half_width, cfg.lane_half_width + 1e-9, 0.1)
    shift_sign = np.sign(np.round(shifts, 6))
    frames_all = library.frames
    pos_all = np.asarray(frames_all.body_pos_w, dtype=np.float64)
    quat_all = np.asarray(frames_all.body_quat_w, dtype=np.float64)
    fps = library.fps
    window = int(round(cfg.window_s * fps))
    merge = int(round(cfg.run_merge_s * fps))
    start_margin = int(round(cfg.start_margin_s * fps))

    def one_clip(clip_index: int) -> Dict[str, list]:
        columns: Dict[str, list] = {k: [] for k in _RUN_COLUMNS}
        start, end = int(library.clip_start[clip_index]), int(library.clip_end[clip_index])
        pos, quat = pos_all[start:end], quat_all[start:end]
        count = len(pos)
        balls_all = reference_spheres(spheres, pos, quat)
        radius_all = spheres.radius.astype(np.float64)
        root = pos[:, root_index, :2]
        horizon = 10
        ahead = np.minimum(np.arange(count) + horizon, count - 1)
        behind = np.maximum(np.arange(count) - horizon, 0)
        velocity = (root[ahead] - root[behind]) / (np.maximum(ahead - behind, 1)[:, None] / fps)
        speed = np.linalg.norm(velocity, axis=-1)
        anchors = [t for t in range(0, count, cfg.anchor_stride) if speed[t] >= cfg.min_speed]
        cam_pos_clip, cam_inverse_clip = camera_frames(camera, pos[:, torso_index], quat[:, torso_index])
        margin_frames = None
        if cfg.view_margin_run and (cfg.view_margin_yaw_deg > 0.0 or cfg.view_margin_shift_m > 0.0 or cfg.view_margin_pitch_deg > 0.0):
            margin_frames = margin_camera_frames(camera, pos[:, torso_index], quat[:, torso_index], cfg.view_margin_yaw_deg, cfg.view_margin_shift_m,
                                                 cfg.view_margin_pitch_deg)
        for size in sizes:
            half = np.asarray(size, dtype=np.float64) / 2.0
            low = np.flatnonzero((balls_all[..., 2] - radius_all[None, :]).min(axis=0) < 2.0 * half[2])
            balls, radius = balls_all[:, low], radius_all[low]
            reach_xy = float(np.max(np.linalg.norm(balls[..., :2] - root[:, None, :], axis=-1) + radius[None, :]))
            box_xy = float(np.linalg.norm(half[:2]))
            for t in anchors:
                lateral = _lateral(velocity[t] / speed[t])
                for offset in offsets:
                    xy = root[t] + offset * lateral
                    centre = np.array([xy[0], xy[1], half[2]])
                    near = np.flatnonzero(np.linalg.norm(root - xy, axis=-1) <= reach_xy + box_xy + 1e-6)
                    if len(near) == 0:
                        continue
                    gap = np.maximum(np.abs(balls[near] - centre) - half, 0.0)
                    touch_frames = near[(np.sqrt(np.sum(gap * gap, axis=-1)) < radius).any(axis=1)]
                    runs = _contact_runs(touch_frames, merge)
                    if not runs or runs[0][0] < start_margin:
                        continue
                    sides = []
                    for first, last in runs:
                        run_lateral = _lateral(velocity[first] / speed[first]) if speed[first] >= cfg.min_speed else lateral
                        span = np.arange(max(0, first - window), min(count, last + window + 1), 2)
                        moves = np.concatenate([shifts[:, None] * run_lateral[None, :], np.zeros((len(shifts), 1))], axis=1)
                        moved = balls[span][None] + moves[:, None, None, :]
                        gap = np.maximum(np.abs(moved - centre) - half, 0.0)
                        clear = ~(np.sqrt(np.sum(gap * gap, axis=-1)) < radius).any(axis=(1, 2))
                        sides.append((bool((clear & (shift_sign > 0)).any()), bool((clear & (shift_sign < 0)).any())))
                    if not all(left or right for left, right in sides):
                        continue
                    points = box_sample_points(centre, half)
                    seen = visible_from(camera, cam_pos_clip, cam_inverse_clip, points).any(axis=1)
                    labels = []
                    for (first, last), (left, right) in zip(runs, sides):
                        lo = max(0, first - window)
                        visible_at_contact = bool(seen[lo : first + 1].any())
                        seen_before = bool(seen[:lo].any())
                        one_side = left != right
                        labels.append((visible_at_contact, seen_before, one_side))
                    # Defining run: the first hidden passable run, else the first visible run
                    chosen = None
                    for index, (visible_at_contact, seen_before, one_side) in enumerate(labels):
                        if not visible_at_contact and seen_before and (one_side or cfg.passable != "one_side"):
                            lo = max(0, runs[index][0] - window)
                            if margin_frames is not None and any(visible_from(camera, cp[:, lo : runs[index][0] + 1].reshape(-1, 3),
                                                                                 inv[:, lo : runs[index][0] + 1].reshape(-1, 4), points).any()
                                                                    for cp, inv in margin_frames):
                                continue
                            chosen = index
                            break
                    if chosen is None:
                        for index, (visible_at_contact, seen_before, one_side) in enumerate(labels):
                            if visible_at_contact and (one_side or cfg.passable != "one_side"):
                                chosen = index
                                break
                    if chosen is None:
                        continue
                    first, last = runs[chosen]
                    left, right = sides[chosen]
                    visible_at_contact, seen_before, _ = labels[chosen]
                    every_view = np.flatnonzero(seen)
                    views = every_view[every_view <= first]
                    first_touch = runs[0][0]
                    latest = max(first_touch - start_margin, 0) + 1
                    gap = np.maximum(np.abs(balls_all[:latest] - centre) - half, 0.0)
                    previous_end = runs[chosen - 1][1] if chosen > 0 else -1
                    run = root[first : last + 1]
                    columns["clip"].append(clip_index)
                    columns["centre"].append(centre)
                    columns["half"].append(half)
                    columns["contact_frame"].append(start + first)
                    columns["first_contact_frame"].append(start + first_touch)
                    columns["visible_at_contact"].append(visible_at_contact)
                    columns["seen_before"].append(seen_before)
                    columns["free_side"].append(0 if (left and right) else (1 if left else -1))
                    columns["offset"].append(offset)
                    columns["anchor_frame"].append(start + t)
                    columns["clear_before"].append(first - (previous_end + 1) if previous_end >= 0 else first)
                    columns["last_seen"].append(start + int(views[-1]) if len(views) else -1)
                    columns["first_seen"].append(start + int(every_view[0]) if len(every_view) else -1)
                    columns["start_clearance"].append(float((np.sqrt(np.sum(gap * gap, axis=-1)) - radius_all).min()))
                    columns["contact_end_frame"].append(start + last)
                    columns["seen_on_return"].append(False)
                    columns["root_cover"].append(float(np.max(np.minimum(half[0] - np.abs(run[:, 0] - xy[0]), half[1] - np.abs(run[:, 1] - xy[1])))))
                    columns["run_index"].append(chosen)
                    columns["runs"].append(len(runs))
        return columns

    skipped = {int(c) for c in skip_clips}
    built = [index for index in range(library.num_clips) if index not in skipped]
    workers = max(1, min(len(built), os.cpu_count() or 1))
    if workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            per_clip = list(pool.map(one_clip, built))
    else:
        per_clip = [one_clip(index) for index in built]
    columns = {k: [value for part in per_clip for value in part[k]] for k in _RUN_COLUMNS}
    if not columns["clip"]:
        raise ValueError("no obstacle candidate row on any clip: widen lateral_offsets, the lane or the sizes")
    return Candidates(
        clip=np.asarray(columns["clip"], dtype=np.int32),
        centre=np.asarray(columns["centre"], dtype=np.float32),
        contact_frame=np.asarray(columns["contact_frame"], dtype=np.int32),
        first_contact_frame=np.asarray(columns["first_contact_frame"], dtype=np.int32),
        visible_at_contact=np.asarray(columns["visible_at_contact"], dtype=bool),
        seen_before=np.asarray(columns["seen_before"], dtype=bool),
        free_side=np.asarray(columns["free_side"], dtype=np.int8),
        offset=np.asarray(columns["offset"], dtype=np.float32),
        anchor_frame=np.asarray(columns["anchor_frame"], dtype=np.int32),
        clear_before=np.asarray(columns["clear_before"], dtype=np.int32),
        last_seen=np.asarray(columns["last_seen"], dtype=np.int32),
        first_seen=np.asarray(columns["first_seen"], dtype=np.int32),
        start_clearance=np.asarray(columns["start_clearance"], dtype=np.float32),
        contact_end_frame=np.asarray(columns["contact_end_frame"], dtype=np.int32),
        seen_on_return=np.asarray(columns["seen_on_return"], dtype=bool),
        last_seen_out=np.full(len(columns["clip"]), -1, dtype=np.int32),
        out_passable=np.ones(len(columns["clip"]), dtype=bool),
        root_cover=np.asarray(columns["root_cover"], dtype=np.float32),
        half=np.asarray(columns["half"], dtype=np.float32),
        run_index=np.asarray(columns["run_index"], dtype=np.int8),
        runs=np.asarray(columns["runs"], dtype=np.int8),
    )


def _family_candidates(cfg: ObstacleConfig, library: MotionLibrary, spheres: RobotSpheres, camera: CameraModel, torso_index: int, root_index: int,
                       places: np.ndarray | None, skip_clips: Sequence[int] = ()) -> Candidates:
    parts = []
    for family_index, fcfg in enumerate(family_configs(cfg)):
        part = build_candidates(fcfg, library, spheres, camera, torso_index, root_index, places, skip_clips)
        count = len(part.clip)
        extra = {"family": np.full(count, family_index, dtype=np.int8)}
        if part.half is None:
            extra["half"] = np.broadcast_to(np.asarray(fcfg.size, dtype=np.float32) / 2.0, (count, 3)).copy()
        if part.run_index is None:
            extra["run_index"] = np.zeros(count, dtype=np.int8)
            extra["runs"] = np.ones(count, dtype=np.int8)
        parts.append(dataclasses.replace(part, **extra))
    fields = [field.name for field in dataclasses.fields(Candidates)]
    joined = {}
    for name in fields:
        values = [getattr(part, name) for part in parts]
        if name in ("doorway_centre", "family_names"):
            joined[name] = None
            continue
        if any(value is None for value in values):
            if all(value is None for value in values):
                joined[name] = None
                continue
            raise ValueError(f"obstacle families disagree on the candidate column {name!r} (some build it, some do not)")
        joined[name] = np.concatenate(values, axis=0)
    # Sort by clip so that a clip's rows are contiguous for the draw
    order = np.lexsort((joined["family"], joined["clip"]))
    for name, value in joined.items():
        if value is not None:
            joined[name] = value[order]
    joined["family_names"] = family_names(cfg)
    return Candidates(**joined)


@dataclasses.dataclass(frozen=True)
class MultiDrawTables:
    """Mixture draw tables: cdf_side[c, k, s, j] belongs to the global row offset[c] + j."""

    cdf_side: np.ndarray
    valid: np.ndarray
    offset: np.ndarray
    centre: np.ndarray
    half: np.ndarray
    latest_start: np.ndarray
    free_side: np.ndarray
    family: np.ndarray
    hidden: np.ndarray | None = None


def _multi_draw_tables(cfg: ObstacleConfig, candidates: Candidates, library: MotionLibrary, root_index: int = 0) -> MultiDrawTables:
    if candidates.family is None or candidates.half is None:
        raise ValueError("obstacles.families: the candidate table has no family column (build it with the same config)")
    fcfgs = family_configs(cfg)
    weights_f = family_weights(cfg)
    rows_total = len(candidates.clip)
    latest_all = np.zeros(rows_total, dtype=np.int64)
    mask = np.zeros(rows_total, dtype=bool)
    for family_index, fcfg in enumerate(fcfgs):
        mine = candidates.family == family_index
        latest_all = np.where(mine, candidates.latest_start(fcfg, library), latest_all)
        mask |= mine & drawable(fcfg, candidates, library)
    hidden = (~candidates.visible_at_contact) & candidates.seen_before
    strata = max(cfg.count, 1)
    gap = int(round(cfg.stratum_gap_s * library.fps))
    bin_frames = max(int(round(cfg.balance_bin_s * library.fps)), 1)
    turns = np.zeros(rows_total, dtype=np.int64)
    if cfg.balance_hidden_sides:
        turns = 3 * turn_class(candidates, library, root_index)
        if candidates.run_index is not None:
            turns = turns + (np.asarray(candidates.run_index) > 0).astype(np.int64)
    offsets = np.zeros(library.num_clips, dtype=np.int32)
    widths = np.zeros(library.num_clips, dtype=np.int32)
    for clip in range(library.num_clips):
        rows = np.flatnonzero(candidates.clip == clip)
        if len(rows):
            if not np.all(np.diff(rows) == 1):
                raise ValueError("obstacles.families: a clip's rows are not contiguous in the table")
            offsets[clip], widths[clip] = rows[0], len(rows)
    width = max(int(widths.max()), 1)
    cdf_side = np.zeros((library.num_clips, strata, 2, width), dtype=np.float32)
    valid = np.zeros((library.num_clips, strata), dtype=bool)
    for clip in range(library.num_clips):
        lo_row, n = int(offsets[clip]), int(widths[clip])
        local = slice(lo_row, lo_row + n)
        mine = mask[local]
        if n == 0 or not mine.any():
            continue
        contact = candidates.contact_frame[local]
        family = candidates.family[local]
        side = candidates.free_side[local]
        hid = hidden[local]
        turn = turns[local]
        # Strata of equal numbers of drawable rows, by contact-time quantiles
        bounds = np.quantile(contact[mine].astype(np.float64), np.arange(1, strata) / strata) if strata > 1 else np.zeros(0)
        stratum = np.full(n, -1, dtype=np.int64)
        stratum[mine] = np.searchsorted(bounds, contact[mine], side="right")
        if gap > 0 and strata > 1:
            near = np.min(np.abs(contact[:, None] - bounds[None, :]), axis=1) < gap / 2.0
            stratum[near] = -1
        bins = contact // bin_frames
        for k in range(strata):
            in_k = stratum == k
            weights = np.zeros(n, dtype=np.float64)
            present = []
            for family_index, fcfg in enumerate(fcfgs):
                rows_f = in_k & (family == family_index)
                if not rows_f.any():
                    continue
                w_f = np.zeros(n, dtype=np.float64)
                for b, t in sorted({(int(x), int(y)) for x, y in zip(bins[rows_f], turn[rows_f])}):
                    cell = rows_f & (bins == b) & (turn == t)
                    left, right = cell & (side > 0), cell & (side < 0)
                    if left.any() and right.any() and cfg.balance_hidden_sides:
                        both_hidden = (left & hid).any() and (right & hid).any()
                        both_visible = (left & ~hid).any() and (right & ~hid).any()
                        if both_hidden and both_visible:
                            share = fcfg.hidden_share if fcfg.hidden_share is not None else float(((left | right) & hid).sum() / (left | right).sum())
                        else:
                            share = 1.0 if both_hidden else 0.0
                        for chosen in (left, right):
                            if both_hidden:
                                w_f[chosen & hid] = share / (chosen & hid).sum()
                            if both_visible:
                                w_f[chosen & ~hid] = (1.0 - share) / (chosen & ~hid).sum()
                    elif left.any() and right.any():
                        for chosen in (left, right):
                            if fcfg.hidden_share is not None and (chosen & hid).any() and (chosen & ~hid).any():
                                w_f[chosen & hid] = fcfg.hidden_share / (chosen & hid).sum()
                                w_f[chosen & ~hid] = (1.0 - fcfg.hidden_share) / (chosen & ~hid).sum()
                            else:
                                w_f[chosen] = 1.0 / chosen.sum()
                for side_value in (1, -1):
                    total = w_f[side == side_value].sum()
                    if total > 0:
                        w_f[side == side_value] /= total
                if w_f[side > 0].sum() > 0 and w_f[side < 0].sum() > 0:
                    weights += weights_f[family_index] * w_f
                    present.append(family_index)
            if not present:
                continue
            valid[clip, k] = True
            for side_index, side_value in enumerate((1, -1)):
                side_cdf = np.cumsum(weights * (side == side_value))
                cdf_side[clip, k, side_index, :n] = side_cdf
                cdf_side[clip, k, side_index, n:] = side_cdf[-1]
    return MultiDrawTables(cdf_side=cdf_side, valid=valid, offset=offsets, centre=candidates.centre, half=candidates.half,
                           latest_start=latest_all.astype(np.int32), free_side=candidates.free_side.astype(np.int8),
                           family=candidates.family.astype(np.int8),
                           hidden=((~np.asarray(candidates.visible_at_contact, dtype=bool)) & np.asarray(candidates.seen_before, dtype=bool)))


def _box_gaps(xy: jax.Array, half_xy: jax.Array) -> jax.Array:
    lo, hi = xy - half_xy, xy + half_xy
    apart = jnp.maximum(jnp.maximum(lo[..., :, None, :] - hi[..., None, :, :], lo[..., None, :, :] - hi[..., :, None, :]), 0.0)
    return jnp.sqrt(jnp.sum(apart * apart, axis=-1))


def _multi_draw(cfg: ObstacleConfig, tables: MultiDrawTables, key: jax.Array, clip: jax.Array, level: jax.Array | None,
                level_key: jax.Array | None) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Draw as draw_with_index for families. The free side comes first, then each stratum."""
    num_envs = clip.shape[0]
    slots, k = cfg.slots, cfg.count
    centre_table, half_table = jnp.asarray(tables.centre), jnp.asarray(tables.half)
    width = tables.cdf_side.shape[-1]
    tries = max(cfg.separation_tries, 1)
    side_key, order_key, try_key = jax.random.split(key, 3)
    side = jax.random.bernoulli(side_key, 0.5, (num_envs, k)).astype(jnp.int32)
    cdf = jnp.take_along_axis(jnp.asarray(tables.cdf_side)[clip], side[..., None, None], axis=2)[:, :, 0]
    total = cdf[..., -1]
    valid = jnp.asarray(tables.valid)[clip] & (total > 0)
    offset = jnp.asarray(tables.offset)[clip]
    order = jnp.argsort(jax.random.uniform(order_key, (num_envs, k)), axis=1)
    index = jnp.zeros((num_envs, k), dtype=jnp.int32)
    placed = jnp.zeros((num_envs, k), dtype=bool)
    rows = jnp.arange(num_envs)
    for step, step_key in enumerate(jax.random.split(try_key, k)):
        stratum = order[:, step]
        cdf_s = cdf[rows, stratum]
        total_s = total[rows, stratum]
        u = jax.random.uniform(step_key, (tries, num_envs)) * total_s[None]
        local = jax.vmap(lambda uu: jax.vmap(lambda c, v: jnp.searchsorted(c, v, side="right"))(cdf_s, uu))(u)
        candidate = offset[None, :] + jnp.clip(local, 0, width - 1)
        xy, half_xy = centre_table[candidate][..., :2], half_table[candidate][..., :2]
        placed_xy, placed_half = centre_table[index][..., :2], half_table[index][..., :2]
        lo_a, hi_a = xy - half_xy, xy + half_xy
        lo_b, hi_b = placed_xy - placed_half, placed_xy + placed_half
        apart = jnp.maximum(jnp.maximum(lo_a[:, :, None, :] - hi_b[None], lo_b[None] - hi_a[:, :, None, :]), 0.0)
        gap = jnp.sqrt(jnp.sum(apart * apart, axis=-1))
        same = side[:, :] == side[rows, stratum][:, None]
        need = jnp.where(same, cfg.family_gap_same_side_m, cfg.family_gap_m)
        fits = ~jnp.any(placed[None] & (gap < need[None]), axis=-1)
        first_fit = jnp.argmax(fits, axis=0)
        any_fit = jnp.any(fits, axis=0) & valid[rows, stratum]
        chosen = candidate[first_fit, rows]
        index = index.at[rows, stratum].set(jnp.where(any_fit, chosen, index[rows, stratum]))
        placed = placed.at[rows, stratum].set(any_fit)
    valid = placed
    if level is not None:
        if level_key is None:
            raise ValueError("draw: a level needs its own key (level_key)")
        on = level[:, None]
        if cfg.curriculum_hidden_boost != 1.0:
            on = jnp.where(jnp.asarray(tables.hidden)[index], jnp.minimum(1.0, cfg.curriculum_hidden_boost * on), on)
        valid = valid & (jax.random.uniform(level_key, valid.shape) < on)
    centres = jnp.broadcast_to(jnp.array([0.0, 0.0, PARK_Z]), (num_envs, slots, 3))
    halves = jnp.full((num_envs, slots, 3), PARK_HALF)
    centres = centres.at[:, :k].set(jnp.where(valid[..., None], centre_table[index], centres[:, :k]))
    halves = halves.at[:, :k].set(jnp.where(valid[..., None], half_table[index], halves[:, :k]))
    active = jnp.zeros((num_envs, slots), dtype=bool).at[:, :k].set(valid)
    latest = jnp.min(jnp.where(valid, jnp.asarray(tables.latest_start)[index], jnp.iinfo(jnp.int32).max), axis=-1)
    drawn = jnp.full((num_envs, slots), -1, dtype=jnp.int32).at[:, :k].set(jnp.where(valid, index, -1).astype(jnp.int32))
    return centres, halves, active, latest.astype(jnp.int32), drawn
