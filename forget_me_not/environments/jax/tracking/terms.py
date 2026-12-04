from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.tracking import rotations
from forget_me_not.environments.jax.tracking.command import Reference


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TrackingView:
    """The robot state and the reference that the tracking terms read.
    Arrays have N environments first, then J joints or K tracked bodies. Quaternions are xyzw."""

    root_pos: jax.Array
    root_quat: jax.Array
    root_lin_vel: jax.Array  # world frame
    root_ang_vel: jax.Array
    dof_pos: jax.Array
    dof_vel: jax.Array
    default_dof_pos: jax.Array
    robot_ref_pos: jax.Array  # robot_ref_* is the robot's torso
    robot_ref_quat: jax.Array
    robot_ref_lin_vel: jax.Array
    robot_ref_ang_vel: jax.Array
    robot_body_pos: jax.Array
    robot_body_quat: jax.Array
    robot_body_lin_vel: jax.Array
    robot_body_ang_vel: jax.Array
    reference: Reference
    body_pos_relative: jax.Array  # reference bodies moved to the robot's x, y and heading
    body_quat_relative: jax.Array
    actions: jax.Array
    prev_actions: jax.Array
    motion_time: jax.Array  # [N] frame index in the motion library
    clip_last: jax.Array
    terrain_box_pos: jax.Array  # [N, boxes, 3], box 0 is the floor
    terrain_box_half: jax.Array
    # Optional inputs, None when no term reads them
    self_contact: jax.Array | None = None
    self_contact_robot: jax.Array | None = None
    self_contact_ref: jax.Array | None = None
    terrain_box_yaw: jax.Array | None = None  # [N, boxes] rad, None = axis-aligned
    path_distance: jax.Array | None = None
    obstacle_touch: jax.Array | None = None
    smooth: Dict[str, jax.Array] | None = None
    plane_shift: jax.Array | None = None  # [N, 2] shift of the tracking target in the plane (m)
    plane_shift_rate: jax.Array | None = None
    plane_body_rate: jax.Array | None = None
    place_body_mask: jax.Array | None = None  # [N, K] 0 where a body's target is near an obstacle
    target_shift: jax.Array | None = None
    rejoin_count: jax.Array | None = None
    far_after: jax.Array | None = None
    obstacle_gap: jax.Array | None = None
    obstacle_normal_xy: jax.Array | None = None  # [N, boxes, 2] unit direction from box to robot
    stall_robot_v: jax.Array | None = None
    stall_ref_v: jax.Array | None = None
    sphere_margin: jax.Array | None = None
    oaw_body_fade: jax.Array | None = None
    oaw_joint_fade: jax.Array | None = None

    @property
    def num_envs(self) -> int:
        return self.root_pos.shape[0]


def body_velocities(data: Any, body_ids: jax.Array, root_ids: jax.Array) -> Tuple[jax.Array, jax.Array]:
    cvel = data.cvel[:, body_ids]
    omega, linear = cvel[..., 0:3], cvel[..., 3:6]
    # cvel is [angular, linear] at the subtree's centre of mass, so move it to the body origin
    offset = data.xpos[:, body_ids] - data.subtree_com[:, root_ids]
    return linear + rotations.cross(omega, offset), omega


# Observation terms take (view, **params) and return [N, D]


def motion_command(view: TrackingView, joint_vel_scale: float = 1.0) -> jax.Array:
    velocity = view.reference.joint_vel if joint_vel_scale == 1.0 else view.reference.joint_vel * joint_vel_scale
    return jnp.concatenate([view.reference.joint_pos, velocity], axis=-1)


def motion_ref_ori_b(view: TrackingView) -> jax.Array:
    _, orientation = rotations.subtract_frame_transforms(view.robot_ref_pos, view.robot_ref_quat, view.reference.ref_pos, view.reference.ref_quat)
    return rotations.rot6d(orientation)


def motion_ref_ori_h(view: TrackingView) -> jax.Array:
    own = rotations.quat_mul(rotations.quat_conjugate(rotations.yaw_quat(view.reference.ref_quat)), view.reference.ref_quat)
    return rotations.rot6d(own)


def motion_ref_vel_h(view: TrackingView) -> jax.Array:
    heading = rotations.yaw_quat(view.reference.ref_quat)
    velocity = rotations.quat_rotate_inverse(heading, view.reference.ref_lin_vel)
    return jnp.concatenate([velocity, view.reference.ref_ang_vel[:, 2:3]], axis=-1)


def target_ref_pos(view: TrackingView) -> jax.Array:
    shift = getattr(view, "target_shift", None)
    return view.reference.ref_pos if shift is None else view.reference.ref_pos.at[:, :2].add(shift)


def motion_ref_pos_b(view: TrackingView) -> jax.Array:
    position, _ = rotations.subtract_frame_transforms(view.robot_ref_pos, view.robot_ref_quat, target_ref_pos(view), view.reference.ref_quat)
    return position


def _robot_bodies_in_anchor(view: TrackingView) -> Tuple[jax.Array, jax.Array]:
    count = view.robot_body_pos.shape[1]
    anchor_pos = jnp.broadcast_to(view.robot_ref_pos[:, None, :], (view.num_envs, count, 3))
    anchor_quat = jnp.broadcast_to(view.robot_ref_quat[:, None, :], (view.num_envs, count, 4))
    return rotations.subtract_frame_transforms(anchor_pos, anchor_quat, view.robot_body_pos, view.robot_body_quat)


def robot_body_pos_b(view: TrackingView) -> jax.Array:
    position, _ = _robot_bodies_in_anchor(view)
    return position.reshape(view.num_envs, -1)


def robot_body_ori_b(view: TrackingView) -> jax.Array:
    _, orientation = _robot_bodies_in_anchor(view)
    return rotations.rot6d(orientation).reshape(view.num_envs, -1)


def base_lin_vel(view: TrackingView) -> jax.Array:
    return rotations.quat_rotate_inverse(view.root_quat, view.root_lin_vel)


def base_ang_vel(view: TrackingView) -> jax.Array:
    return rotations.quat_rotate_inverse(view.root_quat, view.root_ang_vel)


def projected_gravity(view: TrackingView) -> jax.Array:
    gravity = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0]), (view.num_envs, 3))
    return rotations.quat_rotate_inverse(view.root_quat, gravity)


def dof_pos(view: TrackingView) -> jax.Array:
    return view.dof_pos - view.default_dof_pos


def dof_vel(view: TrackingView) -> jax.Array:
    return view.dof_vel


def actions(view: TrackingView) -> jax.Array:
    return view.actions


def make_actions(action_scales: Any) -> Callable[..., jax.Array]:
    """Return the actions term, which gives joint target offsets (rad) when as_target is set."""
    scales = jnp.asarray(action_scales, dtype=jnp.float32)

    def actions_term(view: TrackingView, as_target: bool = False) -> jax.Array:
        if not as_target:
            return view.actions
        if view.actions.shape[-1] != scales.shape[-1]:
            raise ValueError(f"actions as_target scales {scales.shape[-1]} joints, but the action vector has {view.actions.shape[-1]}")
        return view.actions * scales

    return actions_term


def make_motion_future(frames: Any, root_body: int, fps: float, reversal_frames: Any = None) -> Callable[..., jax.Array]:
    """Return the term with the reference root's displacement and yaw change at future times."""
    from forget_me_not.environments.jax.tracking.command import ahead

    reversals = None if reversal_frames is None else jnp.asarray(reversal_frames)

    def motion_future(view: TrackingView, offsets_s: Sequence[float] = (0.2, 0.4, 0.8, 1.6), skip: jax.Array | None = None,
                      clip: jax.Array | None = None, per_second: bool = False) -> jax.Array:
        time = view.motion_time
        pos_now = frames.body_pos_w[time, root_body]
        quat_now = frames.body_quat_w[time, root_body]
        yaw_now = yaw_of(quat_now)
        heading = rotations.yaw_quat(quat_now)
        across = skip is not None and reversals is not None
        values = []
        for offset in offsets_s:
            steps = int(round(float(offset) * fps))
            future = ahead(time, steps, skip, reversals[clip]) if across else time + steps
            future = jnp.minimum(future, view.clip_last)
            delta = rotations.quat_rotate_inverse(heading, frames.body_pos_w[future, root_body] - pos_now)
            value = jnp.concatenate([delta, wrap_to_pi(yaw_of(frames.body_quat_w[future, root_body]) - yaw_now)[:, None]], axis=-1)
            values.append(value / float(offset) if per_second else value)
        return jnp.concatenate(values, axis=-1)

    return motion_future


REF_STEP_ZERO_PARAM = "zero_at_start"


def ref_step_zero_at_start(step: jax.Array, internal_state: Mapping[str, Any]) -> jax.Array:
    first = internal_state["episode_length"] == 0
    return jnp.where(first[:, None], jnp.zeros_like(step), step)


def make_motion_ref_step(frames: Any, ref_body: int) -> Callable[..., jax.Array]:
    """Return the term [N, 3] with the reference torso's step in x, y (m) and yaw (rad)."""
    from forget_me_not.algorithms.ppo import odometer as odometer_module

    def motion_ref_step(view: TrackingView, jump: jax.Array | None = None) -> jax.Array:
        # With jump, the previous frame is the one that the robot saw last
        before = jnp.maximum(view.motion_time - 1, 0) if jump is None else jnp.maximum(view.motion_time - 1 - jump, 0)
        delta = (view.reference.ref_pos[:, :2] - frames.body_pos_w[before, ref_body][:, :2]).astype(jnp.float32)
        yaw_now = odometer_module.twist_yaw_of_xyzw(view.reference.ref_quat).astype(jnp.float32)
        yaw_before = odometer_module.twist_yaw_of_xyzw(frames.body_quat_w[before, ref_body]).astype(jnp.float32)
        cos, sin = jnp.cos(yaw_before), jnp.sin(yaw_before)
        return jnp.stack((cos * delta[:, 0] + sin * delta[:, 1], -sin * delta[:, 0] + cos * delta[:, 1], odometer_module.wrap_near(yaw_now - yaw_before)), axis=-1)

    return motion_ref_step


def make_motion_future_joints(frames: Any, fps: float) -> Callable[..., jax.Array]:
    def motion_future_joints(view: TrackingView, offsets_s: Sequence[float] = (0.1, 0.2, 0.4, 0.6, 1.0)) -> jax.Array:
        values = []
        for offset in offsets_s:
            future = jnp.minimum(view.motion_time + int(round(float(offset) * fps)), view.clip_last)
            values.append(jnp.asarray(frames.joint_pos[future], dtype=jnp.float32))
        return jnp.concatenate(values, axis=-1)

    return motion_future_joints


def _walked(path: np.ndarray, smooth: int) -> np.ndarray:
    kernel = np.ones(2 * smooth + 1) / (2 * smooth + 1)
    padded = np.pad(path, ((smooth, smooth), (0, 0)), mode="edge")
    smoothed = np.stack([np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(2)], axis=-1)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(smoothed, axis=0), axis=-1))])


def arc_places(body_pos_w: np.ndarray, root_body: int, clip_start: np.ndarray, clip_end: np.ndarray, clip_reversal: np.ndarray, smooth: int = 10,
               clip_replays: np.ndarray | None = None) -> np.ndarray:
    """Return each frame's walked distance [T], with the same value on the way out and back."""
    places = np.zeros(body_pos_w.shape[0], dtype=np.float32)
    root = np.asarray(body_pos_w[:, root_body, :2], dtype=np.float64)
    replays = np.ones(len(clip_start), dtype=bool) if clip_replays is None else np.asarray(clip_replays, dtype=bool)
    for start, end, reversal, replay in zip(clip_start, clip_end, clip_reversal, replays):
        out_end = reversal if reversal >= 0 else end
        places[start:out_end] = _walked(root[start:out_end], smooth)
        if reversal >= 0 and replay:
            back = np.arange(reversal, end)
            places[back] = places[start + (end - 1 - back)]
        elif reversal >= 0:
            places[reversal:end] = places[reversal - 1] - _walked(root[reversal:end], smooth)
    return places


def path_places(body_pos_w: np.ndarray, root_body: int, clip_start: np.ndarray, clip_end: np.ndarray, clip_reversal: np.ndarray) -> np.ndarray:
    """Return each frame's root position along the straight line of its clip (m). Shape [T]."""
    places = np.zeros(body_pos_w.shape[0], dtype=np.float32)
    root = np.asarray(body_pos_w[:, root_body, :2], dtype=np.float64)
    for start, end, reversal in zip(clip_start, clip_end, clip_reversal):
        far = (reversal - 1) if reversal >= 0 else (end - 1)
        direction = root[far] - root[start]
        length = float(np.linalg.norm(direction))
        if length < 1e-3:
            continue
        places[start:end] = (root[start:end] - root[start]) @ (direction / length)
    return places


def make_motion_place(places: np.ndarray) -> Callable[..., jax.Array]:
    table = jnp.asarray(places)

    def motion_place(view: TrackingView) -> jax.Array:
        return table[view.motion_time][:, None]

    return motion_place


def make_next_hidden_side(contact_frame: np.ndarray, hidden: np.ndarray, free_side: np.ndarray, clip_reversal: np.ndarray) -> Callable[..., jax.Array]:
    """Return the critic term with the free side of the next hidden obstacle and a valid flag."""
    contact = jnp.asarray(contact_frame, dtype=jnp.int32)
    hidden_rows = jnp.asarray(hidden, dtype=bool)
    sides = jnp.asarray(free_side, dtype=jnp.float32)
    reversals = jnp.asarray(clip_reversal, dtype=jnp.int32)

    def next_hidden_side(view: TrackingView, drawn: jax.Array, clip: jax.Array) -> jax.Array:
        row = jnp.maximum(drawn, 0)
        reversal = reversals[clip][:, None]
        time = view.motion_time[:, None]
        frame = contact[row]
        ahead = (drawn >= 0) & hidden_rows[row] & (frame > time) & (frame >= reversal)
        nearest = jnp.argmin(jnp.where(ahead, frame, jnp.iinfo(jnp.int32).max), axis=-1)
        valid = jnp.any(ahead, axis=-1) & (view.motion_time >= reversals[clip])
        # +1 means free on the left, -1 free on the right, 0 free on both sides
        side = jnp.take_along_axis(sides[row], nearest[:, None], axis=-1)[:, 0]
        return jnp.stack([jnp.where(valid, side, 0.0), valid.astype(jnp.float32)], axis=-1)

    return next_hidden_side


def make_height_samples(params: Mapping[str, Any]) -> Callable[..., jax.Array]:
    from forget_me_not.environments.jax import terrain as terrain_module

    grid = terrain_module.HeightSampleGrid.from_params(params)
    frame, level = str(params.get("frame", "root")), str(params.get("level", "base"))
    cap, keep = params.get("cap_m"), params.get("cull_keep")
    if frame not in ("root", "torso") or level not in ("base", "floor"):
        raise ValueError(f"terrain_height_samples: frame {frame!r} is 'root' or 'torso', level {level!r} is 'base' or 'floor'")
    if cap is not None and (level != "floor" or not float(cap) > 0.0):
        raise ValueError("terrain_height_samples: cap_m bounds the height above the floor (level 'floor'), and is above 0")
    if frame != "root" or level != "base" or keep is not None:
        return _make_room_heights(grid, frame, level, None if cap is None else float(cap), None if keep is None else int(keep))

    def terrain_height_samples(view: TrackingView) -> jax.Array:
        if view.terrain_box_yaw is not None:
            from forget_me_not.environments.jax.arena import query_height_oriented

            cosine, sine = jnp.cos(view.terrain_box_yaw), jnp.sin(view.terrain_box_yaw)
            pos, half = view.terrain_box_pos, view.terrain_box_half
            query = lambda xy: query_height_oriented(pos, half, cosine, sine, xy)  # noqa: E731
            return terrain_module.height_samples(grid, query, view.root_pos, view.root_quat)
        query = terrain_module.height_query(view.terrain_box_pos, view.terrain_box_half)
        return terrain_module.height_samples(grid, query, view.root_pos, view.root_quat)

    return terrain_height_samples


def _make_room_heights(grid: Any, frame: str, level: str, cap: float | None, keep: int | None) -> Callable[..., jax.Array]:
    from forget_me_not.environments.jax import terrain as terrain_module
    from forget_me_not.environments.jax.arena import query_height_oriented, query_height_oriented_culled

    def room_heights(view: TrackingView) -> jax.Array:
        if frame == "torso":
            centre, heading = view.robot_ref_pos, lateral_heading(view.robot_ref_quat)
        else:
            centre, heading = view.root_pos, terrain_module.yaw_from_quat(view.root_quat)
        cosine, sine = jnp.cos(heading)[:, None], jnp.sin(heading)[:, None]
        local_x, local_y = grid.points[:, 0], grid.points[:, 1]
        world_x = centre[:, 0:1] + cosine * local_x - sine * local_y
        world_y = centre[:, 1:2] + sine * local_x + cosine * local_y
        xy = jnp.stack((world_x, world_y), axis=-1)
        pos, half = view.terrain_box_pos, view.terrain_box_half
        if view.terrain_box_yaw is None:
            if keep is not None:
                raise ValueError("terrain_height_samples: cull_keep needs the room's oriented boxes (terrain_box_yaw)")
            top = terrain_module.height_query(pos, half)(xy)
        elif keep is not None:
            top = query_height_oriented_culled(pos, half, jnp.cos(view.terrain_box_yaw), jnp.sin(view.terrain_box_yaw), xy, min(keep, pos.shape[1]))
        else:
            top = query_height_oriented(pos, half, jnp.cos(view.terrain_box_yaw), jnp.sin(view.terrain_box_yaw), xy)
        valid = grid.visible[None, :] & jnp.isfinite(top)
        if level == "floor":
            floor = pos[:, 0, 2:3] + half[:, 0, 2:3]
            value = jnp.maximum(top - floor, 0.0)
            value = value if cap is None else jnp.minimum(value, cap)
        else:
            value = jnp.clip(top - centre[:, 2:3], -terrain_module.SAMPLE_CLAMP, terrain_module.SAMPLE_CLAMP)
        return jnp.where(valid, value, terrain_module.INVALID_SAMPLE)

    return room_heights


OBSERVATION_TERMS: Dict[str, Callable[..., jax.Array]] = {
    "motion_command": motion_command,
    "motion_ref_ori_b": motion_ref_ori_b,
    "motion_ref_pos_b": motion_ref_pos_b,
    "robot_body_pos_b": robot_body_pos_b,
    "robot_body_ori_b": robot_body_ori_b,
    "base_lin_vel": base_lin_vel,
    "base_ang_vel": base_ang_vel,
    "projected_gravity": projected_gravity,
    "dof_pos": dof_pos,
    "dof_vel": dof_vel,
    "actions": actions,
}

OBSERVATION_FUNCS = {name: f"holosoma.managers.observation.terms.wbt:{name}" for name in OBSERVATION_TERMS}
OBSERVATION_FUNCS["motion_future"] = "forget_me_not.managers.observation.terms.tracker:motion_future"
OBSERVATION_FUNCS["motion_place"] = "forget_me_not.managers.observation.terms.tracker:motion_place"
OBSERVATION_FUNCS["terrain_height_samples"] = "forget_me_not.managers.observation.terms.terrain_height_samples:TerrainHeightSamples"
OBSERVATION_FUNCS["next_hidden_side"] = "forget_me_not.managers.observation.terms.tracker:next_hidden_side"
OBSERVATION_FUNCS["motion_ref_step"] = "forget_me_not.managers.observation.terms.tracker:motion_ref_step"
GYRO_MEAN_TERM = "base_ang_vel_step_mean"
OBSERVATION_FUNCS[GYRO_MEAN_TERM] = "forget_me_not.managers.observation.terms.tracker:base_ang_vel_step_mean"
LEG_KIN_TERM = "leg_kinematics_step"
OBSERVATION_FUNCS[LEG_KIN_TERM] = "forget_me_not.managers.observation.terms.tracker:leg_kinematics_step"
OBSERVATION_FUNCS["motion_future_joints"] = "forget_me_not.managers.observation.terms.tracker:motion_future_joints"
REFERENCE_FRAME_TERMS = ("motion_ref_ori_h", "motion_ref_vel_h")
OBSERVATION_TERMS["motion_ref_ori_h"] = motion_ref_ori_h
OBSERVATION_TERMS["motion_ref_vel_h"] = motion_ref_vel_h
for _name in REFERENCE_FRAME_TERMS:
    OBSERVATION_FUNCS[_name] = f"forget_me_not.managers.observation.terms.tracker:{_name}"

OBSTACLE_TERM = "obstacles_b"
OBSERVATION_FUNCS[OBSTACLE_TERM] = "forget_me_not.managers.observation.terms.tracker:obstacles_b"
# Per obstacle: centre in the robot's heading frame, cos and sin of its yaw, half sizes, placed flag
OBSTACLE_SLOT_DIM = 9
OBSTACLE_PARKED_BELOW_Z = -1.0


def obstacles_b(view: "TrackingView", nearest: int | None = None) -> jax.Array:
    centres = view.terrain_box_pos[:, 1:]
    halves = view.terrain_box_half[:, 1:]
    heading = lateral_heading(view.robot_ref_quat)
    cos, sin = jnp.cos(heading)[:, None], jnp.sin(heading)[:, None]
    rel = centres - view.robot_ref_pos[:, None, :]
    x = cos * rel[..., 0] + sin * rel[..., 1]
    y = -sin * rel[..., 0] + cos * rel[..., 1]
    box_yaw = jnp.zeros(centres.shape[:2]) if view.terrain_box_yaw is None else view.terrain_box_yaw[:, 1:]
    turn = wrap_to_pi(box_yaw - heading[:, None])
    placed = centres[..., 2] > OBSTACLE_PARKED_BELOW_Z
    values = jnp.concatenate([jnp.stack([x, y, rel[..., 2], jnp.cos(turn), jnp.sin(turn)], axis=-1), halves, placed[..., None].astype(halves.dtype)], axis=-1)
    values = jnp.where(placed[..., None], values, 0.0)
    if nearest is not None:
        # Keep the nearest obstacles first, by the plane distance minus the largest half side
        reach = jnp.sqrt(x * x + y * y) - jnp.maximum(halves[..., 0], halves[..., 1])
        reach = jnp.where(placed, reach, jnp.inf)
        k = min(int(nearest), int(values.shape[1]))
        _, order = jax.lax.top_k(-reach, k)
        values = jnp.take_along_axis(values, order[..., None], axis=1)
        if k < int(nearest):
            values = jnp.concatenate([values, jnp.zeros((values.shape[0], int(nearest) - k, values.shape[2]), values.dtype)], axis=1)
    return values.reshape(values.shape[0], -1)


def off_on_obstacle_clips(flags: jax.Array, clip: jax.Array, clip_has_obstacles: jax.Array) -> jax.Array:
    return flags & ~clip_has_obstacles[clip]


def yaw_of(quat: jax.Array) -> jax.Array:
    """Return the Euler yaw of an xyzw quaternion in [0, 2 pi)."""
    qx, qy, qz, qw = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return jnp.mod(jnp.arctan2(2.0 * (qw * qz + qx * qy), qw * qw + qx * qx - qy * qy - qz * qz), 2.0 * jnp.pi)


def wrap_to_pi(angle: jax.Array) -> jax.Array:
    return jnp.remainder(angle + jnp.pi, 2.0 * jnp.pi) - jnp.pi


# Reward terms take (view, **params) and return [N]


def motion_global_ref_position_error_exp(view: TrackingView, sigma: float) -> jax.Array:
    diff = view.reference.ref_pos - view.robot_ref_pos
    shift = getattr(view, "plane_shift", None)
    if shift is not None:
        diff = diff.at[:, :2].add(shift)
    return jnp.exp(-jnp.sum(diff * diff, axis=-1) / sigma**2)


def motion_global_ref_orientation_error_exp(view: TrackingView, sigma: float) -> jax.Array:
    error = rotations.quat_error_magnitude(view.reference.ref_quat, view.robot_ref_quat) ** 2
    return jnp.exp(-error / sigma**2)


def _place_fade(view: TrackingView) -> jax.Array | None:
    fade = view.oaw_body_fade
    mask = getattr(view, "place_body_mask", None)
    if mask is None:
        return fade
    return mask if fade is None else fade * mask


def motion_relative_body_position_error_exp(view: TrackingView, sigma: float) -> jax.Array:
    diff = view.body_pos_relative - view.robot_body_pos
    fade = _place_fade(view)
    if fade is not None:
        from forget_me_not.environments.jax.tracking.touch_margins import faded_exp

        return faded_exp(jnp.sum(diff * diff, axis=-1), fade, sigma)
    return jnp.exp(-jnp.mean(jnp.sum(diff * diff, axis=-1), axis=-1) / sigma**2)


def motion_relative_body_subset_position_error_exp(view: TrackingView, sigma: float, index: Any) -> jax.Array:
    diff = view.body_pos_relative[:, index] - view.robot_body_pos[:, index]
    fade = _place_fade(view)
    if fade is not None:
        from forget_me_not.environments.jax.tracking.touch_margins import faded_exp

        return faded_exp(jnp.sum(diff * diff, axis=-1), fade[:, index], sigma)
    return jnp.exp(-jnp.mean(jnp.sum(diff * diff, axis=-1), axis=-1) / sigma**2)


def motion_relative_feet_position_error_linear(view: TrackingView, cap_m: float, index: Any) -> jax.Array:
    diff = view.body_pos_relative[:, index] - view.robot_body_pos[:, index]
    distance = jnp.minimum(jnp.sqrt(jnp.sum(diff * diff, axis=-1)), cap_m)
    fade = _place_fade(view)
    if fade is not None:
        distance = distance * fade[:, index]
    return jnp.mean(distance, axis=-1)


def motion_path_distance_exp(view: TrackingView, free_m: float, sigma: float, window_s: float = 2.0) -> jax.Array:
    excess = jnp.maximum(view.path_distance - free_m, 0.0)
    return jnp.exp(-(excess * excess) / sigma**2)


def motion_relative_body_orientation_error_exp(view: TrackingView, sigma: float) -> jax.Array:
    error = rotations.quat_error_magnitude(view.body_quat_relative, view.robot_body_quat) ** 2
    if view.oaw_body_fade is not None:
        from forget_me_not.environments.jax.tracking.touch_margins import faded_exp

        return faded_exp(error, view.oaw_body_fade, sigma)
    return jnp.exp(-jnp.mean(error, axis=-1) / sigma**2)


def motion_joint_pos_error_exp(view: TrackingView, sigma: float) -> jax.Array:
    diff = view.reference.joint_pos - view.dof_pos
    if view.oaw_joint_fade is not None:
        from forget_me_not.environments.jax.tracking.touch_margins import faded_exp

        return faded_exp(diff * diff, view.oaw_joint_fade, sigma)
    return jnp.exp(-jnp.mean(diff * diff, axis=-1) / sigma**2)


def _plane_gap(view: TrackingView) -> jax.Array:
    """Return the robot's torso position minus the target position in the plane. Shape [N, 2]."""
    gap = view.robot_ref_pos[:, :2] - view.reference.ref_pos[:, :2]
    shift = getattr(view, "plane_shift", None)
    return gap if shift is None else gap - shift


def motion_global_ref_proximity_linear(view: TrackingView, cap_m: float) -> jax.Array:
    d = jnp.sqrt(jnp.sum(jnp.square(_plane_gap(view)), axis=-1))
    return 1.0 - jnp.minimum(d, cap_m) / cap_m


def motion_global_ref_closing_rate(view: TrackingView, max_rate_mps: float = 2.0, eps_m: float = 0.1) -> jax.Array:
    p = _plane_gap(view)
    dv = view.robot_ref_lin_vel[:, :2] - view.reference.ref_lin_vel[:, :2]
    rate = getattr(view, "plane_shift_rate", None)
    if rate is not None:
        dv = dv - rate
    d = jnp.sqrt(jnp.sum(p * p, axis=-1) + eps_m * eps_m)
    return jnp.clip(-jnp.sum(p * dv, axis=-1) / d, -max_rate_mps, max_rate_mps)


FAR_GATE_PARAM = "far_gate"
FAR_GATE_KEYS = ("free_m", "half_m", "floor")


def far_gate_value(view: TrackingView, free_m: float, half_m: float, floor: float) -> jax.Array:
    """Return a factor that is 1 within free_m of the target and falls to floor beyond it."""
    d = jnp.sqrt(jnp.sum(jnp.square(_plane_gap(view)), axis=-1))
    excess = jnp.maximum(d - free_m, 0.0) / half_m
    return floor + (1.0 - floor) / (1.0 + excess * excess)


def far_gate_params(name: str, value: Any) -> Tuple[float, float, float]:
    raw = dict(value)
    if set(raw) != set(FAR_GATE_KEYS):
        raise ValueError(f"reward term {name!r}: far_gate needs exactly {FAR_GATE_KEYS}, got {sorted(raw)}")
    free_m, half_m, floor = (float(raw[k]) for k in FAR_GATE_KEYS)
    if free_m < 0.0 or half_m <= 0.0 or not 0.0 < floor <= 1.0:
        raise ValueError(f"reward term {name!r}: far_gate needs free_m >= 0, half_m > 0 and 0 < floor <= 1, got {raw}")
    return free_m, half_m, floor


def with_far_gate(fn: Callable[..., jax.Array], free_m: float, half_m: float, floor: float) -> Callable[..., jax.Array]:
    def gated(view: TrackingView, **params: Any) -> jax.Array:
        return fn(view, **params) * far_gate_value(view, free_m, half_m, floor)

    return gated


def motion_global_ref_progress_far(view: TrackingView, start_m: float, max_rate_mps: float = 2.0, eps_m: float = 0.1) -> jax.Array:
    d = jnp.sqrt(jnp.sum(jnp.square(_plane_gap(view)), axis=-1))
    return jnp.where(d > start_m, motion_global_ref_closing_rate(view, max_rate_mps, eps_m), 0.0)


def motion_global_ref_approach_far(view: TrackingView, start_m: float, max_rate_mps: float = 2.0, eps_m: float = 0.1) -> jax.Array:
    """Return the robot's own speed toward the target (m/s) beyond start_m, else 0."""
    p = _plane_gap(view)
    d = jnp.sqrt(jnp.sum(p * p, axis=-1) + eps_m * eps_m)
    rate = jnp.clip(-jnp.sum(p * view.robot_ref_lin_vel[:, :2], axis=-1) / d, -max_rate_mps, max_rate_mps)
    return jnp.where(jnp.sqrt(jnp.sum(p * p, axis=-1)) > start_m, rate, 0.0)


def motion_obstacle_touch(view: TrackingView) -> jax.Array:
    if view.obstacle_touch is None:
        raise ValueError("motion_obstacle_touch needs the env's obstacle ending (terminations.obstacle_contact)")
    return view.obstacle_touch.astype(jnp.float32)


def motion_global_body_lin_vel(view: TrackingView, sigma: float) -> jax.Array:
    diff = view.reference.body_lin_vel - view.robot_body_lin_vel
    rate = getattr(view, "plane_body_rate", None)
    if rate is not None:
        # A moving target shift adds its rate to the velocity target of every body
        diff = diff.at[..., :2].add(rate[:, None, :])
    if view.oaw_body_fade is not None:
        from forget_me_not.environments.jax.tracking.touch_margins import faded_exp

        return faded_exp(jnp.sum(diff * diff, axis=-1), view.oaw_body_fade, sigma)
    return jnp.exp(-jnp.mean(jnp.sum(diff * diff, axis=-1), axis=-1) / sigma**2)


def motion_global_body_ang_vel(view: TrackingView, sigma: float) -> jax.Array:
    diff = view.reference.body_ang_vel - view.robot_body_ang_vel
    if view.oaw_body_fade is not None:
        from forget_me_not.environments.jax.tracking.touch_margins import faded_exp

        return faded_exp(jnp.sum(diff * diff, axis=-1), view.oaw_body_fade, sigma)
    return jnp.exp(-jnp.mean(jnp.sum(diff * diff, axis=-1), axis=-1) / sigma**2)


def penalty_action_rate(view: TrackingView) -> jax.Array:
    diff = view.prev_actions - view.actions
    return jnp.sum(diff * diff, axis=1)


ACTION_RATE_REF_PARAM = "ref_relative"


def make_penalty_action_rate_ref(action_scales: np.ndarray, dt: float) -> Callable[..., jax.Array]:
    """Return the action rate penalty without the joint step of the reference itself."""
    scales = np.asarray(action_scales, dtype=np.float32)
    inverse = jnp.asarray(np.where(scales > 0.0, 1.0 / np.where(scales > 0.0, scales, 1.0), 0.0).astype(np.float32))
    step = float(dt)

    def penalty_action_rate_ref(view: TrackingView) -> jax.Array:
        if view.actions.shape[-1] != inverse.shape[0]:
            raise ValueError(f"action_rate_l2 ref_relative: {view.actions.shape[-1]} actions for {inverse.shape[0]} joint scales")
        diff = (view.actions - view.prev_actions) - view.reference.joint_vel * step * inverse
        return jnp.sum(diff * diff, axis=1)

    return penalty_action_rate_ref


def make_limits_dof_pos(hard_limits: np.ndarray) -> Callable[..., jax.Array]:
    lower_hard = jnp.asarray(hard_limits[:, 0])
    upper_hard = jnp.asarray(hard_limits[:, 1])

    def limits_dof_pos(view: TrackingView, soft_dof_pos_limit: float = 0.95, ref_relax: bool = False) -> jax.Array:
        middle = (lower_hard + upper_hard) / 2
        span = upper_hard - lower_hard
        lower = middle - 0.5 * span * soft_dof_pos_limit
        upper = middle + 0.5 * span * soft_dof_pos_limit
        if ref_relax:
            lower = jnp.minimum(lower, view.reference.joint_pos)
            upper = jnp.maximum(upper, view.reference.joint_pos)
        out = -jnp.minimum(view.dof_pos - lower, 0.0)
        out = out + jnp.maximum(view.dof_pos - upper, 0.0)
        return jnp.sum(out, axis=1)

    return limits_dof_pos


def motion_global_ref_heading_error_l1(view: TrackingView, sigma: float) -> jax.Array:
    error = wrap_to_pi(lateral_heading(view.robot_ref_quat) - lateral_heading(view.reference.ref_quat))
    return jnp.exp(-jnp.abs(error) / sigma)


REWARD_TERMS: Dict[str, Callable[..., jax.Array]] = {
    "motion_global_ref_position_error_exp": motion_global_ref_position_error_exp,
    "motion_global_ref_orientation_error_exp": motion_global_ref_orientation_error_exp,
    "motion_relative_body_position_error_exp": motion_relative_body_position_error_exp,
    "motion_relative_body_orientation_error_exp": motion_relative_body_orientation_error_exp,
    "motion_global_body_lin_vel": motion_global_body_lin_vel,
    "motion_global_body_ang_vel": motion_global_body_ang_vel,
    "penalty_action_rate": penalty_action_rate,
    "motion_global_ref_proximity_linear": motion_global_ref_proximity_linear,
    "motion_global_ref_closing_rate": motion_global_ref_closing_rate,
    "motion_global_ref_progress_far": motion_global_ref_progress_far,
    "motion_global_ref_approach_far": motion_global_ref_approach_far,
    "motion_obstacle_touch": motion_obstacle_touch,
    "motion_joint_pos_error_exp": motion_joint_pos_error_exp,
    "motion_global_ref_heading_error_l1": motion_global_ref_heading_error_l1,
}
OBSTACLE_TOUCH_TERM = "motion_obstacle_touch"


def _projected_gravity_z(quat: jax.Array) -> jax.Array:
    gravity = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0]), quat.shape[:-1] + (3,))
    return rotations.quat_rotate_inverse(quat, gravity)[..., 2]


def bad_tracking_z_only(view: TrackingView, ee_index: jax.Array, ref_pos_threshold: float, ref_ori_threshold: float, body_pos_threshold: float,
                        body_all_axes: bool = False) -> Tuple[jax.Array, jax.Array, jax.Array]:
    bad_ref_pos = jnp.abs(view.reference.ref_pos[:, -1] - view.robot_ref_pos[:, -1]) > ref_pos_threshold
    bad_ref_ori = jnp.abs(_projected_gravity_z(view.reference.ref_quat) - _projected_gravity_z(view.robot_ref_quat)) > ref_ori_threshold
    if body_all_axes:
        error = rotations.norm(view.body_pos_relative[:, ee_index] - view.robot_body_pos[:, ee_index])
    else:
        error = jnp.abs(view.body_pos_relative[:, ee_index, -1] - view.robot_body_pos[:, ee_index, -1])
    bad_body = jnp.any(error > body_pos_threshold, axis=-1)
    return bad_ref_pos, bad_ref_ori, bad_body


def lane_departure(view: TrackingView, max_distance: float = 0.6) -> jax.Array:
    diff = view.reference.ref_pos[:, :2] - view.robot_ref_pos[:, :2]
    return rotations.norm(diff) > max_distance


def target_lane_departure(view: TrackingView, max_distance: float = 0.6) -> jax.Array:
    if getattr(view, "plane_shift", None) is None:
        raise ValueError("the lane to the target (to_target) needs the plane offset: tracker.free_target or tracker.detour_target")
    return rotations.norm(_plane_gap(view)) > max_distance


def lane_after_reach(departure: jax.Array, armed: jax.Array, jump_pending: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the lane termination and the armed flag, set once the torso is inside the lane."""
    return departure & armed, armed | (~departure & ~jump_pending)


def path_departure(view: TrackingView, ref_xy: jax.Array, time: jax.Array, clip_first: jax.Array, clip_last: jax.Array, window: int,
                   max_distance: float = 0.6) -> jax.Array:
    offsets = jnp.arange(-window, window + 1, dtype=time.dtype)
    frames = jnp.clip(time[:, None] + offsets[None, :], clip_first[:, None], clip_last[:, None])
    diff = ref_xy[frames] - view.robot_ref_pos[:, None, :2]
    return jnp.min(rotations.norm(diff), axis=-1) > max_distance


def path_distance(view: TrackingView, ref_xy: jax.Array, time: jax.Array, clip_first: jax.Array, clip_last: jax.Array, window: int) -> jax.Array:
    """Return the distance of the torso to the nearest reference torso within window frames."""
    offsets = jnp.arange(-window, window + 1, dtype=time.dtype)
    frames = jnp.clip(time[:, None] + offsets[None, :], clip_first[:, None], clip_last[:, None])
    diff = ref_xy[frames] - view.robot_ref_pos[:, None, :2]
    return jnp.min(rotations.norm(diff), axis=-1)


def fall_below_reference(view: TrackingView, ref_pos_threshold: float, ref_ori_threshold: float) -> Tuple[jax.Array, jax.Array]:
    low = (view.reference.ref_pos[:, -1] - view.robot_ref_pos[:, -1]) > ref_pos_threshold
    tilted = (_projected_gravity_z(view.robot_ref_quat) - _projected_gravity_z(view.reference.ref_quat)) > ref_ori_threshold
    return low, tilted


def feet_in_gap(view: TrackingView, feet_index: Any, depth_below_plane: float) -> jax.Array:
    """Return whether an ankle is more than depth_below_plane below the stone tops at z = 0."""
    return jnp.any(view.robot_body_pos[:, feet_index, 2] < -depth_below_plane, axis=-1)


def lateral_heading(quat: jax.Array) -> jax.Array:
    """Return the heading from the body's lateral axis, which stays defined in a forward bend."""
    mat = rotations.quaternion_to_matrix(quat)
    return jnp.arctan2(mat[..., 1, 1], mat[..., 0, 1]) - 0.5 * jnp.pi


def torso_yaw_departure(view: TrackingView, max_angle: float = 0.785) -> jax.Array:
    return jnp.abs(wrap_to_pi(lateral_heading(view.robot_ref_quat) - lateral_heading(view.reference.ref_quat))) > max_angle


def _norm(vec: jax.Array) -> jax.Array:
    return rotations.norm(vec)


def tracking_metrics(view: TrackingView) -> Dict[str, jax.Array]:
    ref = view.reference
    return {
        "motion/error_ref_pos": _norm(ref.ref_pos - view.robot_ref_pos),
        "motion/error_ref_rot": rotations.quat_error_magnitude(ref.ref_quat, view.robot_ref_quat),
        "motion/error_ref_lin_vel": _norm(ref.ref_lin_vel - view.robot_ref_lin_vel),
        "motion/error_ref_ang_vel": _norm(ref.ref_ang_vel - view.robot_ref_ang_vel),
        "motion/error_body_pos": jnp.mean(_norm(view.body_pos_relative - view.robot_body_pos), axis=-1),
        "motion/error_body_pos_global": jnp.mean(_norm(ref.body_pos - view.robot_body_pos), axis=-1),
        "motion/error_body_rot": jnp.mean(rotations.quat_error_magnitude(view.body_quat_relative, view.robot_body_quat), axis=-1),
        "motion/error_body_lin_vel": jnp.mean(_norm(ref.body_lin_vel - view.robot_body_lin_vel), axis=-1),
        "motion/error_body_ang_vel": jnp.mean(_norm(ref.body_ang_vel - view.robot_body_ang_vel), axis=-1),
        "motion/error_joint_pos": _norm(ref.joint_pos - view.dof_pos),
        "motion/error_joint_vel": _norm(ref.joint_vel - view.dof_vel),
    }
