from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from forget_me_not.environments.jax import camera_noise as camera_noise_module
from forget_me_not.environments.jax import read_noise as read_noise_module
from forget_me_not.environments.jax import cameras as cameras_module
from forget_me_not.environments.jax import task_mix as task_mix_module
from forget_me_not.environments.jax import terrain as terrain_module


@dataclasses.dataclass(frozen=True)
class RobotView:
    root_pos: jax.Array
    base_quat: jax.Array  # xyzw
    lin_vel_world: jax.Array
    ang_vel_world: jax.Array
    dof_pos: jax.Array
    dof_vel: jax.Array
    default_dof_pos: jax.Array
    terrain_height: terrain_module.TerrainHeightFn | None = None
    box: Any = None
    feet_pos: jax.Array | None = None  # [num_envs, 2, 3], world frame
    moving_stones: jax.Array | None = None
    moving_stones_near: jax.Array | None = None


def quat_rotate(quat: jax.Array, vec: jax.Array) -> jax.Array:
    """Rotate vec by the xyzw quaternion quat."""
    q_w = quat[:, 3:4]
    q_vec = quat[:, :3]
    a = vec * (2.0 * q_w**2 - 1.0)
    b = jnp.cross(q_vec, vec) * q_w * 2.0
    c = q_vec * jnp.sum(q_vec * vec, axis=-1, keepdims=True) * 2.0
    return a + b + c


def quat_rotate_inverse(quat: jax.Array, vec: jax.Array) -> jax.Array:
    """Rotate vec by the inverse of the xyzw quaternion quat."""
    q_w = quat[:, 3:4]
    q_vec = quat[:, :3]
    a = vec * (2.0 * q_w**2 - 1.0)
    b = jnp.cross(q_vec, vec) * q_w * 2.0
    c = q_vec * jnp.sum(q_vec * vec, axis=-1, keepdims=True) * 2.0
    return a - b + c


def base_lin_vel(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return quat_rotate_inverse(view.base_quat, view.lin_vel_world)


def base_ang_vel(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return quat_rotate_inverse(view.base_quat, view.ang_vel_world)


def projected_gravity(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    gravity = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0]), view.base_quat.shape[:1] + (3,))
    return quat_rotate_inverse(view.base_quat, gravity)


def dof_pos(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return view.dof_pos - view.default_dof_pos


def dof_vel(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return view.dof_vel


def actions(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    """Return the raw joint action of the last time step, before the clip and the delay."""
    return internal_state["joint_actions"]


def command_lin_vel(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return internal_state["commands"][:, :2]


def command_ang_vel(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return internal_state["commands"][:, 2:3]


def memory_actions(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return internal_state["memory_actions"]


def waypoint_command_lin_vel(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return internal_state["waypoint_commands"][:, :2]


def sin_phase(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return jnp.sin(internal_state["gait_phase"])


def cos_phase(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return jnp.cos(internal_state["gait_phase"])


def gait_clock(internal_state: Dict[str, Any]) -> jax.Array:
    """Return the gait phase in [-pi, pi) without the stand override. Shape [num_envs, 2]."""
    phase = internal_state["episode_length"][:, None] * internal_state["phase_dt"] + internal_state["phase_offset"]
    return jnp.fmod(phase + jnp.pi, 2 * jnp.pi) - jnp.pi


def sin_clock(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return jnp.sin(gait_clock(internal_state))


def cos_clock(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return jnp.cos(gait_clock(internal_state))


def come_back_flag(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    """Return 1 from the start of the walk back until the end of the episode, else 0."""
    return (internal_state["command_phase"] >= 2).astype(jnp.float32)[:, None]


def penalty_scale(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return internal_state["penalty_scale"][:, None]


def heading_offsets(feet_xy: jax.Array, base_xy: jax.Array, base_quat: jax.Array) -> jax.Array:
    x, y, z, w = base_quat[:, 0], base_quat[:, 1], base_quat[:, 2], base_quat[:, 3]
    forward_x = 1.0 - 2.0 * (y * y + z * z)
    forward_y = 2.0 * (x * y + w * z)
    norm = jnp.sqrt(forward_x * forward_x + forward_y * forward_y)
    delta = feet_xy - base_xy[:, None, :]
    return (delta[..., 0] * forward_x[:, None] + delta[..., 1] * forward_y[:, None]) / norm[:, None]


def feet_offsets_b(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    """Return the offset of each foot from the base along the base heading. Shape [num_envs, 2]."""
    if view.feet_pos is None:
        raise ValueError("feet_offsets_b needs RobotView.feet_pos (env.py fills it when a group has the term)")
    return heading_offsets(view.feet_pos[..., :2], view.root_pos[:, :2], view.base_quat)


def moving_stone_state(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    """Return the offset (m) and velocity (m/s) of each stone column, for the critic."""
    if view.moving_stones is None:
        raise ValueError("moving_stone_state needs RobotView.moving_stones (env.py fills it when a group has the term)")
    return view.moving_stones.reshape(view.moving_stones.shape[0], -1)


def moving_stone_near(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    if view.moving_stones_near is None:
        raise ValueError("moving_stone_near needs RobotView.moving_stones_near (env.py fills it when a group has the term)")
    return view.moving_stones_near.reshape(view.moving_stones_near.shape[0], -1)


def task_mix_flags(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    return task_mix_module.flags_observation(internal_state)


START_POSE_KEY = "start_pose"  # [num_envs, 4], (x, y, z, yaw) at the reset
ODO_SELF_START_KEY = "odo_self_start"  # [num_envs, 3], (x, y, yaw) at the reset
POSE_SCALE_M = 4.0  # pose_from_start divides positions by this length


def yaw_of_xyzw(quat: jax.Array) -> jax.Array:
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def start_pose(root_pos: jax.Array, root_quat_wxyz: jax.Array) -> jax.Array:
    return jnp.concatenate([root_pos, yaw_of_xyzw(root_quat_wxyz[:, jnp.array([1, 2, 3, 0])])[:, None]], axis=-1)


def pose_from_start_value(root_pos: jax.Array, base_quat_xyzw: jax.Array, start: jax.Array) -> jax.Array:
    delta = root_pos - start[:, :3]
    c, s = jnp.cos(start[:, 3]), jnp.sin(start[:, 3])
    forward = c * delta[:, 0] + s * delta[:, 1]
    left = -s * delta[:, 0] + c * delta[:, 1]
    turn = yaw_of_xyzw(base_quat_xyzw) - start[:, 3]
    return jnp.stack([forward / POSE_SCALE_M, left / POSE_SCALE_M, delta[:, 2] / POSE_SCALE_M, jnp.sin(turn), jnp.cos(turn)], axis=-1)


def pose_from_start(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    """Return the robot's pose relative to its start. It is a privileged information target."""
    if START_POSE_KEY not in internal_state:
        raise ValueError("pose_from_start needs the episode's start pose in internal_state (the env writes it when a group has the term)")
    return pose_from_start_value(view.root_pos, view.base_quat, internal_state[START_POSE_KEY])


ODO_PREV_POSE_KEY = "odo_prev_pose"  # [num_envs, 3], (x, y, yaw) at the last time step
ODOMETER_STEP_TERMS = ("odometer_step_true",)
TRUE_ODOMETER_GROUP = "critic_obs"


def planar_pose_wxyz(root_pos: jax.Array, root_quat_wxyz: jax.Array) -> jax.Array:
    """Return (x, y, yaw) of the root. The yaw is the twist of the quaternion about z."""
    twist = 2.0 * jnp.arctan2(root_quat_wxyz[:, 3], root_quat_wxyz[:, 0])
    return jnp.concatenate([root_pos[:, :2], jnp.arctan2(jnp.sin(twist), jnp.cos(twist))[:, None]], axis=-1).astype(jnp.float32)


def own_step_value(previous: jax.Array, pose: jax.Array) -> jax.Array:
    """Return the planar displacement from previous to pose in the yaw frame of previous."""
    from forget_me_not.algorithms.ppo import odometer as odometer_module

    return odometer_module.se2_compose(odometer_module.se2_inverse(previous), pose).astype(jnp.float32)


def odometer_step_true(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    if ODO_PREV_POSE_KEY not in internal_state:
        raise ValueError("odometer_step_true needs the robot's last pose in internal_state (the env writes it when a group has the term)")
    return own_step_value(internal_state[ODO_PREV_POSE_KEY], planar_pose_wxyz(view.root_pos, view.base_quat[:, jnp.array([3, 0, 1, 2])]))


def check_true_odometer_groups(groups: Mapping[str, Any]) -> None:
    for name, group in groups.items():
        found = [term.name for term in group.terms if term.name in ODOMETER_STEP_TERMS]
        if found and name != TRUE_ODOMETER_GROUP:
            raise ValueError(f"the observation group {name!r} holds {found}: the robot's true own step is privileged, the group "
                             f"{TRUE_ODOMETER_GROUP!r} only (never an actor input)")


BOX_CARRY_FORWARD_M = 0.30  # carried box ahead of the root (m)


def pose_box_from_start_value(root_pos: jax.Array, base_quat_xyzw: jax.Array, start: jax.Array, box_ground: jax.Array,
                              attached: jax.Array) -> jax.Array:
    yaw = yaw_of_xyzw(base_quat_xyzw)
    carried = root_pos + BOX_CARRY_FORWARD_M * jnp.stack([jnp.cos(yaw), jnp.sin(yaw), jnp.zeros_like(yaw)], axis=-1)
    box = jnp.where(attached[:, None], carried, box_ground)
    delta = box - start[:, :3]
    c, s = jnp.cos(start[:, 3]), jnp.sin(start[:, 3])
    rel = jnp.stack([c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1], delta[:, 2]], axis=-1) / POSE_SCALE_M
    return jnp.concatenate([pose_from_start_value(root_pos, base_quat_xyzw, start), rel], axis=-1)


def pose_box_from_start(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    """Return the robot's pose and the box position relative to the start. A privileged target."""
    from forget_me_not.environments.jax import carry_box as carry_box_module

    if START_POSE_KEY not in internal_state:
        raise ValueError("pose_box_from_start needs the episode's start pose in internal_state (the env writes it when a group has the term)")
    if carry_box_module.GROUND_KEY not in internal_state or carry_box_module.ATTACHED_KEY not in internal_state:
        raise ValueError("pose_box_from_start needs the carried box (carry_box_ground and carry_box_attached in internal_state)")
    return pose_box_from_start_value(view.root_pos, view.base_quat, internal_state[START_POSE_KEY],
                                     internal_state[carry_box_module.GROUND_KEY], internal_state[carry_box_module.ATTACHED_KEY])


TermFn = Callable[[RobotView, Dict[str, Any]], jax.Array]

TERMS: Dict[str, TermFn] = {
    "actions": actions,
    "base_ang_vel": base_ang_vel,
    "base_lin_vel": base_lin_vel,
    "command_ang_vel": command_ang_vel,
    "command_lin_vel": command_lin_vel,
    "memory_actions": memory_actions,
    "waypoint_command_lin_vel": waypoint_command_lin_vel,
    "cos_phase": cos_phase,
    "dof_pos": dof_pos,
    "dof_vel": dof_vel,
    "penalty_scale": penalty_scale,
    "projected_gravity": projected_gravity,
    "sin_phase": sin_phase,
    "sin_clock": sin_clock,
    "cos_clock": cos_clock,
    "come_back_flag": come_back_flag,
    "feet_offsets_b": feet_offsets_b,
    "moving_stone_state": moving_stone_state,
    "moving_stone_near": moving_stone_near,
    "task_mix_flags": task_mix_flags,
    "pose_from_start": pose_from_start,
    "pose_box_from_start": pose_box_from_start,
    "odometer_step_true": odometer_step_true,
}

# Terms that need an extra input, which the environment fills only when a group has one
FEET_TERMS = ("feet_offsets_b",)
MOVING_STONE_TERMS = ("moving_stone_state",)
MOVING_NEAR_TERMS = ("moving_stone_near",)
TASK_MIX_TERMS = ("task_mix_flags",)
POSE_TERMS = ("pose_from_start", "pose_box_from_start")


def _terrain_height_samples(params: Mapping[str, Any]) -> TermFn:
    grid = terrain_module.HeightSampleGrid.from_params(params)
    offset = float(params.get("offset", 0.0))

    def term(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
        if view.terrain_height is None:
            raise ValueError("terrain_height_samples needs a view built with a terrain height query")
        samples = terrain_module.height_samples(grid, view.terrain_height, view.root_pos, view.base_quat)
        if offset == 0.0:
            return samples
        return jnp.where(samples == terrain_module.INVALID_SAMPLE, samples, samples + offset)

    return term


def _camera_depth(params: Mapping[str, Any]) -> TermFn:
    """Build camera_depth: the depth image clipped to [d_min, d_max] and scaled to [0, 1], flat.
    valid_channel adds a plane that is 1 where a pixel has a return. rgb adds the colour image."""
    sensor = str(params["sensor"])
    d_min, d_max = float(params["d_min"]), float(params["d_max"])
    if d_max <= d_min:
        raise ValueError(f"camera_depth: d_max {d_max} must exceed d_min {d_min}")
    if params.get("noise") is not None:
        raise NotImplementedError(
            f"camera_depth on '{sensor}' asks for the stereo noise model; only clean depth (noise: null) is ported"
        )
    key = cameras_module.frame_key(sensor)
    below_min = str(params.get("below_min", "clamp"))
    if below_min not in ("clamp", "invalid"):
        raise ValueError(f"camera_depth: below_min must be 'clamp' or 'invalid', got {below_min!r}")
    # Blank pixels beyond blind_past_carry_box (m) while the box is carried
    blind_past = params.get("blind_past_carry_box")
    blind_past = None if blind_past is None else float(blind_past)
    colour_key = cameras_module.rgb_key(sensor) if bool(params.get("rgb", False)) else None
    noisy = camera_noise_module.specs_from_params(params) != (None, None)
    valid_channel = bool(params.get("valid_channel", False))

    def term(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
        if key not in internal_state:
            raise ValueError(f"camera_depth needs the rendered frame '{key}' in internal_state (is the camera wired?)")
        planes = [depth_plane(internal_state)]
        if valid_channel:
            planes.append(valid_plane(internal_state))
        if colour_key is not None:
            if colour_key not in internal_state:
                raise ValueError(f"camera_depth with rgb needs the colour frame '{colour_key}' in internal_state")
            colour = camera_noise_module.observed(internal_state, sensor, rgb=True) if noisy else internal_state[colour_key]
            planes.append(jnp.moveaxis(colour, -1, 1).reshape(colour.shape[0], -1))
        return planes[0] if len(planes) == 1 else jnp.concatenate([plane.reshape(planes[0].shape[0], -1) for plane in planes], axis=-1)

    def raw_depth(internal_state: Dict[str, Any]) -> jax.Array:
        """Return the depth image in m, inf where a pixel has no return."""
        depth = camera_noise_module.observed(internal_state, sensor) if noisy else internal_state[key]
        if blind_past is not None:
            if "carry_box_attached" not in internal_state:
                raise ValueError("camera_depth: blind_past_carry_box needs a carried box (carry_box_attached in internal_state)")
            attached = internal_state["carry_box_attached"].reshape((-1,) + (1,) * (depth.ndim - 1))
            depth = jnp.where(attached & (depth > blind_past), jnp.inf, depth)
        if below_min == "invalid":
            depth = jnp.where(depth < d_min, jnp.inf, depth)
        return _blindfold(params, internal_state, depth)

    def valid_plane(internal_state: Dict[str, Any]) -> jax.Array:
        depth = raw_depth(internal_state)
        return (depth < d_max).astype(jnp.float32).reshape(depth.shape[0], -1)

    def depth_plane(internal_state: Dict[str, Any]) -> jax.Array:
        depth = camera_noise_module.observed(internal_state, sensor) if noisy else internal_state[key]
        if blind_past is not None:
            if "carry_box_attached" not in internal_state:
                raise ValueError("camera_depth: blind_past_carry_box needs a carried box (carry_box_attached in internal_state)")
            attached = internal_state["carry_box_attached"].reshape((-1,) + (1,) * (depth.ndim - 1))
            depth = jnp.where(attached & (depth > blind_past), jnp.inf, depth)
        if below_min == "invalid":
            # A pixel closer than d_min has no return, as on a stereo camera
            depth = jnp.where(depth < d_min, jnp.inf, depth)
        z = jnp.clip(_blindfold(params, internal_state, depth), d_min, d_max)
        return ((z - d_min) / (d_max - d_min)).reshape(depth.shape[0], -1)

    return term


def _box(view: RobotView) -> Any:
    if view.box is None:
        raise ValueError("a box observation term needs RobotView.box (the staircase with a box, envs/jax/stairs_box.py)")
    return view.box


def _box_pose_b(params: Mapping[str, Any]) -> TermFn:
    max_range, min_forward, half_fov = float(params.get("max_range", 4.0)), float(params.get("min_forward", 0.15)), float(params.get("half_fov", 0.76))

    def term(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
        from forget_me_not.environments.jax import stairs_box

        return stairs_box.pose_value(_box(view).view, max_range, min_forward, half_fov)

    return term


def box_state_b(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    box = _box(view).view
    return jnp.concatenate([box.rel, box.axes_rel, box.vel_rel], axis=-1)


def _box_palms(params: Mapping[str, Any]) -> TermFn:
    grasp_x, palm_thickness = float(params.get("grasp_x", 0.10)), float(params.get("palm_thickness", 0.01))

    def term(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
        from forget_me_not.environments.jax import stairs_box

        box = _box(view).view
        return (box.palm_local - stairs_box.grasp_targets(box.half, grasp_x, palm_thickness)[None]).reshape(box.palm_local.shape[0], 6)

    return term


def box_clearance(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    box = _box(view).view
    return (box.bottom - box.support)[:, None]


def box_task(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    from forget_me_not.environments.jax import stairs_box

    box = _box(view)
    phase = jax.nn.one_hot(jnp.clip(box.phase, 0, 3), 4, dtype=box.view.rel.dtype)
    stage = jax.nn.one_hot(jnp.clip(box.stage, 0, 3), 4, dtype=box.view.rel.dtype)
    goal = stairs_box.yaw_frame(box.goal - box.root_pos, box.view.yaw)
    return jnp.concatenate([phase, stage, goal], axis=-1)


def box_pad_depth(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    from forget_me_not.managers.observation.terms.stairs_box import PAD_DEPTH_RANGE

    box = _box(view).view
    if box.pad_depth is None:
        raise ValueError("box_pad_depth needs simulator.config.grasp_contacts.pad_depth")
    return jnp.clip(box.pad_depth, PAD_DEPTH_RANGE[0], PAD_DEPTH_RANGE[1]) * 20.0


TERMS.update({"box_state_b": box_state_b, "box_clearance": box_clearance, "box_task": box_task, "box_pad_depth": box_pad_depth})


def _arena_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import arena_task, distractors, narrow, pillars

    return {**arena_task.TERMS, **pillars.TERMS, **distractors.TERMS, **narrow.TERMS}


TERMS.update(_arena_terms())


def _pickup_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import pickup

    return dict(pickup.OBSERVATION_TERMS)


TERMS.update(_pickup_terms())


def mt_task_flag(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
    from forget_me_not.environments.jax import multi_task

    return multi_task.flag_observation(internal_state)


TERMS["mt_task_flag"] = mt_task_flag

def _stairs_nosings_behind(params: Mapping[str, Any]) -> TermFn:
    """Build stairs_nosings_behind: the step edges behind the robot, for the critic."""
    count, max_distance = int(params.get("count", 3)), float(params.get("max_distance", 3.0))

    def term(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
        from forget_me_not.environments.jax import stairs

        query = view.terrain_height
        if not isinstance(query, stairs.StairsHeightQuery):
            raise ValueError("stairs_nosings_behind needs the staircase's height query (terrain.terrain_term.func: TerrainStairs)")
        if isinstance(query, stairs.StairsTurnHeightQuery):
            return query.edges_behind(view.root_pos[:, :2], count, max_distance)
        num_treads = (query.num_stair_boxes or query.box_positions.shape[1]) - terrain_module.FIRST_STONE
        return stairs.nosings_behind(query.box_positions, query.box_half_sizes, num_treads, view.root_pos[:, 0], count, max_distance)

    return term


def _camera_depth_motion(params: Mapping[str, Any]) -> TermFn:
    """Build the motion image: the depth image now minus an earlier one, in [-1, 1]."""
    sensor = str(params["sensor"])
    d_min, d_max = float(params["d_min"]), float(params["d_max"])
    if d_max <= d_min:
        raise ValueError(f"camera_depth_motion: d_max {d_max} must exceed d_min {d_min}")
    if params.get("noise") is not None:
        raise NotImplementedError("camera_depth_motion is clean depth only (noise: null)")
    below_min = str(params.get("below_min", "clamp"))
    if below_min not in ("clamp", "invalid"):
        raise ValueError(f"camera_depth_motion: below_min must be 'clamp' or 'invalid', got {below_min!r}")
    key, history = cameras_module.frame_key(sensor), cameras_module.history_key(sensor)

    def clipped(depth):
        if below_min == "invalid":
            depth = jnp.where(depth < d_min, jnp.inf, depth)
        return jnp.clip(depth, d_min, d_max)

    def term(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
        if history not in internal_state:
            raise ValueError(f"camera_depth_motion needs the camera's previous frames '{history}' in internal_state")
        change = clipped(internal_state[key]) - clipped(internal_state[history][:, 0])
        return (change / (d_max - d_min)).reshape(change.shape[0], -1)

    return term


def _camera_frame_age(params: Mapping[str, Any]) -> TermFn:
    """Build camera_frame_age: the time steps since the observed camera frame was captured."""
    sensor = str(params["sensor"])
    counter_key = cameras_module.step_key(sensor)
    ring_key = camera_noise_module.captured_ring_key(sensor)
    last_key = cameras_module.captured_key(sensor)

    def term(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
        counter = internal_state[counter_key]
        if ring_key in internal_state:
            captured = camera_noise_module.observed_capture_step(internal_state, sensor)
        elif last_key in internal_state:
            captured = internal_state[last_key]
        else:
            raise ValueError(f"camera_frame_age needs the camera '{sensor}' to keep its capture steps (is the camera wired?)")
        return (counter - captured).astype(jnp.float32)[:, None]

    return term


def wait_encoding(params: Mapping[str, Any]) -> Callable[[jax.Array], jax.Array]:
    """Return the encoding of a waiting time in time steps, selected by the params of wait_time:
    tau_steps (exponential), log_unit_steps (log), half_steps (rational), else wait / steps_max."""
    steps_max = float(params.get("steps_max", 0.0))
    if steps_max <= 0.0:
        raise ValueError("wait_time needs params.steps_max > 0: the longest wait in control steps (wait_seconds_max / dt)")
    tau_steps = float(params.get("tau_steps", 0.0) or 0.0)
    if tau_steps < 0.0:
        raise ValueError(f"wait_time's tau_steps must be > 0 (the bounded encoding) or 0 (off), got {tau_steps}")
    log_unit = float(params.get("log_unit_steps", 0.0) or 0.0)
    if log_unit < 0.0:
        raise ValueError(f"wait_time's log_unit_steps must be > 0 (the log encoding) or 0 (off), got {log_unit}")
    half_steps = float(params.get("half_steps", 0.0) or 0.0)
    if half_steps < 0.0:
        raise ValueError(f"wait_time's half_steps must be > 0 (the rational encoding) or 0 (off), got {half_steps}")
    if sum(x > 0.0 for x in (tau_steps, log_unit, half_steps)) > 1:
        raise ValueError("wait_time takes one encoding: tau_steps (bounded), log_unit_steps (log) or half_steps (rational), not two")
    log_norm = math.log1p(steps_max / log_unit) if log_unit > 0.0 else 1.0
    signed = float(params.get("signed", 0.0) or 0.0) > 0.5
    if signed and log_unit <= 0.0:
        raise ValueError("wait_time's signed form needs log_unit_steps (the log encoding)")

    def encode(wait: jax.Array) -> jax.Array:
        if tau_steps > 0.0:
            return 1.0 - jnp.exp(-wait / tau_steps)
        if half_steps > 0.0:
            return wait / (wait + half_steps)
        if log_unit > 0.0:
            u = jnp.log1p(wait / log_unit) / log_norm
            return 2.0 * u - 1.0 if signed else u
        return wait / steps_max

    return encode


def _wait_time(params: Mapping[str, Any]) -> TermFn:
    """Build wait_time: the encoded waiting time of the episode. countdown gives the time left."""
    encode = wait_encoding(params)
    countdown = float(params.get("countdown", 0.0)) > 0.5

    def term(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
        if "command_wait_target" not in internal_state:
            raise ValueError("wait_time needs the goal command's drawn wait (wait_seconds_max)")
        wait = internal_state["command_wait_target"].astype(jnp.float32)
        if countdown:
            wait = jnp.maximum(wait - internal_state["command_wait_steps"].astype(jnp.float32), 0.0)
        return encode(wait)[:, None]

    return term


TERM_BUILDERS: Dict[str, Callable[[Mapping[str, Any]], TermFn]] = {
    "terrain_height_samples": _terrain_height_samples,
    cameras_module.DEPTH_TERM: _camera_depth,
    cameras_module.MOTION_TERM: _camera_depth_motion,
    cameras_module.AGE_TERM: _camera_frame_age,
    "box_pose_b": _box_pose_b,
    "box_palms": _box_palms,
    "stairs_nosings_behind": _stairs_nosings_behind,
    "wait_time": _wait_time,
}


def _sim_to_real_foot_forces(params: Mapping[str, Any]) -> TermFn:
    if "f_max" not in params or float(params["f_max"]) <= 0.0:
        raise ValueError("sim_to_real_foot_forces needs f_max > 0 (N): the largest foot force seen in trained, medium and random policies")
    f_max, clip = float(params["f_max"]), float(params.get("clip", 2.0))
    form, f_ref = str(params.get("form", "linear")), float(params.get("f_ref", 327.1))
    from forget_me_not.environments.jax import foot_force as foot_force_module

    def term(view: RobotView, internal_state: Dict[str, Any]) -> jax.Array:
        return foot_force_module.observation(internal_state, view.base_quat, f_max, clip, form, f_ref)

    return term


TERM_BUILDERS["sim_to_real_foot_forces"] = _sim_to_real_foot_forces


def _pair_task_flag(params: Mapping[str, Any]) -> TermFn:
    from forget_me_not.environments.jax import pair_task

    return pair_task.flag_term(params)


TERM_BUILDERS["pair_box_task"] = _pair_task_flag


def resolve_term(name: str, params: Mapping[str, Any] | None) -> TermFn | None:
    if params and "pair_zero_width" in params:
        from forget_me_not.environments.jax import pair_task

        return pair_task.zero_term(params["pair_zero_width"])
    if name in TERMS:
        return TERMS[name]
    if name in TERM_BUILDERS:
        return TERM_BUILDERS[name](params or {})
    return None


@dataclasses.dataclass(frozen=True)
class TermSpec:
    name: str
    scale: float | Tuple[float, ...]
    noise: float  # half range of uniform noise
    clip: Tuple[float, float] | None
    fn: TermFn | None
    noise_std: float | Tuple[float, ...] | None = None  # standard deviation of Gaussian noise
    noise_std_range: Tuple[float, float] | None = None  # the std is drawn per episode
    noise_motion: Tuple[Any, ...] | None = None  # (knots, stds, shape) of a preset
    noise_motion_scale_range: Tuple[float, float] | None = None
    bias_pitch_range: Tuple[float, float] | None = None  # rad, IMU pitch offset
    bias_range: Tuple[float, float] | None = None

    @property
    def implemented(self) -> bool:
        return self.fn is not None


@dataclasses.dataclass(frozen=True)
class GroupSpec:
    name: str
    terms: Tuple[TermSpec, ...]  # sorted by name
    enable_noise: bool
    history_length: int
    concatenate: bool

    @property
    def implemented_terms(self) -> Tuple[TermSpec, ...]:
        return tuple(term for term in self.terms if term.implemented)

    @property
    def missing_terms(self) -> Tuple[str, ...]:
        return tuple(term.name for term in self.terms if not term.implemented)


def _term_noise_std(noise_std: Any) -> float | Tuple[float, ...] | None:
    if noise_std is None:
        return None
    if isinstance(noise_std, (list, tuple)):
        out = tuple(float(value) for value in noise_std)
        if not out or min(out) < 0.0:
            raise ValueError(f"noise_std must be non-negative and non-empty, got {noise_std!r}")
        return out
    out = float(noise_std)
    if out < 0.0:
        raise ValueError(f"noise_std must be non-negative, got {noise_std!r}")
    return out


def _term_noise_std_range(value: Any, noise_std: Any, name: str) -> Tuple[float, float] | None:
    if value is None:
        return None
    if noise_std is not None:
        raise ValueError(f"term '{name}': noise_std_range and noise_std are exclusive (the range replaces the fixed std)")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"term '{name}': noise_std_range must be [low, high], got {value!r}")
    low, high = float(value[0]), float(value[1])
    if not 0.0 <= low <= high:
        raise ValueError(f"term '{name}': noise_std_range must have 0 <= low <= high, got {value!r}")
    return low, high


def _term_range(value: Any, name: str, field: str, low_bound: float | None = 0.0) -> Tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"term '{name}': {field} must be [low, high], got {value!r}")
    low, high = float(value[0]), float(value[1])
    if not low <= high or (low_bound is not None and low < low_bound):
        raise ValueError(f"term '{name}': {field} must have {'' if low_bound is None else f'{low_bound} <= '}low <= high, got {value!r}")
    return low, high


def _term_noise_motion(term_cfg: Any, name: str):
    preset = getattr(term_cfg, "noise_motion", None)
    scale_range = _term_range(getattr(term_cfg, "noise_motion_scale_range", None), name, "noise_motion_scale_range")
    if preset is None:
        if scale_range is not None:
            raise ValueError(f"term '{name}': noise_motion_scale_range needs noise_motion (the preset)")
        return None, None
    return read_noise_module.preset(str(preset)), (scale_range if scale_range is not None else (1.0, 1.0))


def _term_bias_pitch(term_cfg: Any, name: str) -> Tuple[float, float] | None:
    import math

    deg = _term_range(getattr(term_cfg, "bias_pitch_deg_range", None), name, "bias_pitch_deg_range", low_bound=None)
    return None if deg is None else (math.radians(deg[0]), math.radians(deg[1]))


def _term_scale(scale: Any) -> float | Tuple[float, ...]:
    if isinstance(scale, (list, tuple)):
        return tuple(float(factor) for factor in scale)
    return float(scale)


def group_specs(observation_cfg: Any) -> Dict[str, GroupSpec]:
    specs = {}
    for group_name, group_cfg in observation_cfg.groups.items():
        terms = tuple(
            TermSpec(
                name=name,
                scale=_term_scale(term_cfg.scale),
                noise=float(term_cfg.noise),
                clip=None if term_cfg.clip is None else (float(term_cfg.clip[0]), float(term_cfg.clip[1])),
                fn=resolve_term(name, getattr(term_cfg, "params", None)),
                noise_std=_term_noise_std(getattr(term_cfg, "noise_std", None)),
                noise_std_range=_term_noise_std_range(getattr(term_cfg, "noise_std_range", None), getattr(term_cfg, "noise_std", None), name),
                noise_motion=_term_noise_motion(term_cfg, name)[0],
                noise_motion_scale_range=_term_noise_motion(term_cfg, name)[1],
                bias_pitch_range=_term_bias_pitch(term_cfg, name),
                bias_range=_term_range(getattr(term_cfg, "bias_range", None), name, "bias_range", low_bound=None),
            )
            for name, term_cfg in sorted(group_cfg.terms.items())
        )
        specs[group_name] = GroupSpec(
            name=group_name,
            terms=terms,
            enable_noise=bool(group_cfg.enable_noise),
            history_length=int(group_cfg.history_length),
            concatenate=bool(group_cfg.concatenate),
        )
    return specs


GAUSSIAN_NOISE_FOLD = 0x6A55


NOISE_EPISODE_KEY = "obs_noise_episode_key"
NOISE_EPISODE_SALT = 4444


def ranged_terms(groups: Mapping[str, GroupSpec]) -> Tuple[Tuple[str, str], ...]:
    """Return the (group, term) pairs that draw a noise or bias value per episode."""
    return tuple((name, term.name) for name, group in sorted(groups.items()) if group.enable_noise
                 for term in group.terms if term.implemented and (term.noise_std_range is not None or term.noise_motion is not None
                                                                  or term.bias_pitch_range is not None or term.bias_range is not None))


def noise_episode_keys(key: jax.Array, num_envs: int) -> jax.Array:
    return jax.random.split(jax.random.fold_in(key, NOISE_EPISODE_SALT), int(num_envs))


def episode_noise_std(term: TermSpec, group_name: str, episode_keys: jax.Array, width: int) -> jax.Array:
    low, high = term.noise_std_range
    salt = zlib_crc(f"{group_name}/{term.name}")
    u = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, salt), (int(width),), jnp.float32))(episode_keys)
    return low + (high - low) * u


def zlib_crc(text: str) -> int:
    """Return a 31-bit hash of a name. Python's hash() differs between processes."""
    import zlib

    return zlib.crc32(text.encode()) & 0x7FFFFFFF


def noise_std_draws(groups: Mapping[str, GroupSpec], raw: Mapping[str, Mapping[str, jax.Array]],
                    internal_state: Mapping[str, Any]) -> Dict[str, Dict[str, jax.Array]]:
    """Return for each group the per-episode noise and bias draws of its terms."""
    pairs = ranged_terms(groups)
    if not pairs:
        return {}
    if NOISE_EPISODE_KEY not in internal_state:
        raise ValueError(f"noise_std_range needs the per-world episode keys '{NOISE_EPISODE_KEY}' in internal_state (env.py's reset)")
    out: Dict[str, Dict[str, jax.Array]] = {}
    for group_name, term_name in pairs:
        term = next(t for t in groups[group_name].terms if t.name == term_name)
        keys = internal_state[NOISE_EPISODE_KEY]
        width = raw[group_name][term_name].shape[-1]
        if term.noise_std_range is not None:
            out.setdefault(group_name, {})[term_name] = episode_noise_std(term, group_name, keys, width)
        if term.noise_motion is not None:
            out.setdefault(group_name, {})[term_name + MOTION_SCALE_SUFFIX] = episode_uniform(
                keys, f"{group_name}/{term_name}", read_noise_module.MOTION_SCALE_SALT, width, *term.noise_motion_scale_range)
        if term.bias_pitch_range is not None:
            out.setdefault(group_name, {})[term_name + PITCH_BIAS_SUFFIX] = episode_uniform(
                keys, f"{group_name}/{term_name}", read_noise_module.PITCH_BIAS_SALT, 1, *term.bias_pitch_range)[:, 0]
        if term.bias_range is not None:
            out.setdefault(group_name, {})[term_name + BIAS_SUFFIX] = episode_uniform(
                keys, f"{group_name}/{term_name}", read_noise_module.BIAS_SALT, width, *term.bias_range)
    return out


MOTION_SCALE_SUFFIX = "#motion_scale"
PITCH_BIAS_SUFFIX = "#pitch_bias"
BIAS_SUFFIX = "#bias"


def episode_uniform(episode_keys: jax.Array, name: str, salt: int, width: int, low: float, high: float) -> jax.Array:
    fold = zlib_crc(name) ^ int(salt)
    u = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, fold), (int(width),), jnp.float32))(episode_keys)
    return low + (high - low) * u


def compute_terms(group: GroupSpec, view: RobotView, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
    return {term.name: term.fn(view, internal_state) for term in group.implemented_terms if term.fn is not None}


def assemble(
    group: GroupSpec,
    raw_terms: Dict[str, jax.Array],
    key: jax.Array,
    clip_observations: float | None,
    noise_std_draws: Mapping[str, jax.Array] | None = None,
    additive: Mapping[str, jax.Array] | None = None,
) -> jax.Array:
    """Add noise, scale and clip each term, join the terms in name order and clip the group.
    additive maps a term name to an offset. It applies only when the group has noise."""
    if group.history_length > 1:
        raise NotImplementedError(f"group '{group.name}' asks for history_length {group.history_length}")
    if not group.concatenate:
        raise NotImplementedError(f"group '{group.name}' is a dict group; only concatenated groups are ported")

    pieces = []
    for index, term in enumerate(group.terms):
        if not term.implemented:
            continue
        value = raw_terms[term.name]
        clean = value
        if group.enable_noise and additive is not None and term.name in additive:
            value = value + additive[term.name].astype(value.dtype)
        if group.enable_noise and term.bias_pitch_range is not None:
            if value.shape[-1] != 3 or noise_std_draws is None or term.name + PITCH_BIAS_SUFFIX not in noise_std_draws:
                raise ValueError(f"term '{term.name}': bias_pitch_deg_range needs a 3-wide value and its episode draw")
            value = read_noise_module.pitch_biased(value, noise_std_draws[term.name + PITCH_BIAS_SUFFIX].astype(value.dtype))
        if group.enable_noise and term.bias_range is not None:
            if noise_std_draws is None or term.name + BIAS_SUFFIX not in noise_std_draws:
                raise ValueError(f"term '{term.name}': bias_range needs its episode draw (observations.noise_std_draws)")
            value = value + noise_std_draws[term.name + BIAS_SUFFIX].astype(value.dtype)
        if group.enable_noise and term.noise > 0.0:
            noise = jax.random.uniform(
                jax.random.fold_in(key, index), value.shape, minval=-term.noise, maxval=term.noise
            )
            value = value + noise
        if group.enable_noise and term.noise_std is not None:
            std = jnp.asarray(term.noise_std, dtype=value.dtype)
            if std.ndim == 1 and std.shape[0] != value.shape[-1]:
                raise ValueError(f"term '{term.name}': {std.shape[0]} noise_std values for a value {value.shape[-1]} wide")
            gaussian = jax.random.normal(jax.random.fold_in(jax.random.fold_in(key, index), GAUSSIAN_NOISE_FOLD), value.shape, value.dtype)
            value = value + gaussian * std
        if group.enable_noise and term.noise_std_range is not None:
            if noise_std_draws is None or term.name not in noise_std_draws:
                raise ValueError(f"term '{term.name}': noise_std_range needs its episode std (observations.noise_std_draws)")
            std = noise_std_draws[term.name].astype(value.dtype)
            gaussian = jax.random.normal(jax.random.fold_in(jax.random.fold_in(key, index), GAUSSIAN_NOISE_FOLD), value.shape, value.dtype)
            value = value + gaussian * std
        if group.enable_noise and term.noise_motion is not None:
            # Gaussian noise whose standard deviation depends on the clean value
            knots = jnp.asarray(term.noise_motion[0], dtype=value.dtype); stds = jnp.asarray(term.noise_motion[1], dtype=value.dtype)
            if knots.shape[0] != value.shape[-1] or noise_std_draws is None or term.name + MOTION_SCALE_SUFFIX not in noise_std_draws:
                raise ValueError(f"term '{term.name}': noise_motion has {knots.shape[0]} dimensions for a value {value.shape[-1]} wide, "
                                 "or no episode factor")
            std = noise_std_draws[term.name + MOTION_SCALE_SUFFIX].astype(value.dtype) * read_noise_module.motion_std(clean, knots, stds)
            if term.noise_motion[2] is not None:
                std = std * read_noise_module.shape_factor(
                    jax.random.fold_in(jax.random.fold_in(key, index), read_noise_module.MOTION_WIDE_FOLD),
                    jnp.asarray(term.noise_motion[2], dtype=value.dtype), value)
            gaussian = jax.random.normal(jax.random.fold_in(jax.random.fold_in(key, index), read_noise_module.MOTION_NOISE_FOLD),
                                         value.shape, value.dtype)
            value = value + gaussian * std
        if isinstance(term.scale, tuple):
            if len(term.scale) != value.shape[-1]:
                raise ValueError(f"term '{term.name}': {len(term.scale)} per-dimension scales for a value {value.shape[-1]} wide")
            value = value * jnp.asarray(term.scale, dtype=value.dtype)
        elif term.scale != 1.0:
            value = value * term.scale
        if term.clip is not None:
            value = jnp.clip(value, term.clip[0], term.clip[1])
        pieces.append(value)

    observation = jnp.concatenate(pieces, axis=-1)
    if clip_observations is not None:
        observation = jnp.clip(observation, -clip_observations, clip_observations)
    return observation


def _blindfold(params: Mapping[str, Any], internal_state: Mapping[str, Any], depth: jax.Array) -> jax.Array:
    from forget_me_not.environments.jax import blindfold as blindfold_module

    return blindfold_module.apply(params, internal_state, depth)
