from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax.observations import RobotView, quat_rotate_inverse


TAG_SCALE_STATE_KEYS: Dict[str, str] = {"penalty_curriculum": "penalty_scale", "mt_box_only": "mt_box_scale",
                                        "land_factor": "pickup_land_q",
                                        "gen_ramp": "penalty_scale"}


def tag_scales(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {
        tag: internal_state[key] for tag, key in TAG_SCALE_STATE_KEYS.items() if key in internal_state
    }


def _norm(vec: jax.Array, axis: int = -1) -> jax.Array:
    """Return the norm as sqrt(sum(x * x)) because a dot product can run with reduced precision."""
    return jnp.sqrt(jnp.sum(vec * vec, axis=axis))


def quat_apply(quat: jax.Array, vec: jax.Array) -> jax.Array:
    """Rotate vec by the xyzw quaternion quat."""
    xyz = quat[:, :3]
    w = quat[:, 3:4]
    t = jnp.cross(xyz, vec) * 2.0
    return vec + w * t + jnp.cross(xyz, t)


def _gravity_vector(num_envs: int) -> jax.Array:
    return jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0]), (num_envs, 3))


def _expected_foot_height(phase: jax.Array, swing_height: float, stance_half: bool = False) -> jax.Array:
    if stance_half:
        swing_x = 2.0 * (phase + jnp.pi) / (2 * jnp.pi) - 0.5
        in_swing = (swing_x >= 0.0) & (swing_x <= 1.0)
        swing_phase = 2 * jnp.pi * jnp.clip(swing_x, 0.0, 1.0) - jnp.pi
        return jnp.where(in_swing, _expected_foot_height(swing_phase, swing_height), 0.0)

    def bezier(y_start: jax.Array | float, y_end: jax.Array | float, x: jax.Array) -> jax.Array:
        y_diff = y_end - y_start
        curve = x**3 + 3 * (x**2 * (1 - x))
        return y_start + y_diff * curve

    x = (phase + jnp.pi) / (2 * jnp.pi)
    stance = bezier(0.0, swing_height, 2 * x)
    swing = bezier(swing_height, 0.0, 2 * x - 1)
    return jnp.where(x <= 0.5, stance, swing)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TaskView:
    """Robot quantities that the reward terms read."""

    base_quat: jax.Array  # [num_envs, 4] xyzw
    lin_vel_world: jax.Array
    ang_vel_world: jax.Array
    dof_pos: jax.Array
    default_dof_pos: jax.Array
    feet_pos: jax.Array  # [num_envs, 2, 3] ankle-roll bodies
    feet_quat: jax.Array
    feet_heights: jax.Array  # [num_envs, 2] above the terrain
    box: Any = None  # stairs_box.BoxContext or None
    torso_quat: Any = None

    @property
    def num_envs(self) -> int:
        return self.base_quat.shape[0]


def body_pose(data: Any, body_ids: Sequence[int] | jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the world position and the xyzw quaternion of the given MuJoCo bodies."""
    ids = jnp.asarray(body_ids)
    pos = data.xpos[:, ids]
    quat_wxyz = data.xquat[:, ids]
    quat_xyzw = quat_wxyz[..., jnp.array([1, 2, 3, 0])]
    return pos, quat_xyzw


def task_view(robot: RobotView, data: Any, indices: BodyIndices, feet_heights: jax.Array) -> TaskView:
    feet_pos, feet_quat = body_pose(data, indices.feet)
    return TaskView(
        base_quat=robot.base_quat,
        lin_vel_world=robot.lin_vel_world,
        ang_vel_world=robot.ang_vel_world,
        dof_pos=robot.dof_pos,
        default_dof_pos=robot.default_dof_pos,
        feet_pos=feet_pos,
        feet_quat=feet_quat,
        feet_heights=feet_heights,
    )


@dataclasses.dataclass(frozen=True)
class BodyIndices:
    feet: Tuple[int, ...]
    feet_height: Tuple[int, ...]
    torso: int
    prefix: str


def _body_prefix(mj_model: mujoco.MjModel, reference_name: str) -> str:
    for candidate in ("", "robot_"):
        if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, candidate + reference_name) != -1:
            return candidate
    for body_id in range(mj_model.nbody):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if name.endswith(reference_name):
            return name[: len(name) - len(reference_name)]
    raise ValueError(f"no body in the model matches '{reference_name}'")


def body_indices(mj_model: mujoco.MjModel, robot_cfg: Any) -> BodyIndices:
    prefix = _body_prefix(mj_model, robot_cfg.torso_name)

    robot_bodies = []
    for body_id in range(1, mj_model.nbody):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if prefix and not name.startswith(prefix):
            continue
        robot_bodies.append((name[len(prefix) :], body_id))

    def matching(substring: str, expected: int) -> Tuple[int, ...]:
        ids = tuple(body_id for name, body_id in robot_bodies if substring in name)
        if len(ids) != expected:
            names = [name for name, _ in robot_bodies if substring in name]
            raise ValueError(f"expected {expected} bodies matching '{substring}', found {len(ids)}: {names}")
        return ids

    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, prefix + robot_cfg.torso_name)
    if torso_id == -1:
        raise ValueError(f"torso body '{prefix + robot_cfg.torso_name}' not found in the model")

    return BodyIndices(
        feet=matching(robot_cfg.foot_body_name, 2),
        feet_height=matching(robot_cfg.foot_height_name, 2),
        torso=int(torso_id),
        prefix=prefix,
    )


# Reward terms: (task, internal_state, **params) -> [num_envs]


def alive(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    return jnp.ones((task.num_envs,))


WAIT_DEPARTURE_PAY_KEY = "wait_departure_pay"


def _tilt_xyzw(quat: jax.Array) -> jax.Array:
    """Return the angle of the z axis of a body from the vertical (rad), [N]."""
    x, y = quat[:, 0], quat[:, 1]
    return jnp.arccos(jnp.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))


def _attitude_kernel(tilt: jax.Array, sigma_wide: float, sigma_narrow: float) -> jax.Array:
    return 0.5 * jnp.exp(-(tilt * tilt) / (sigma_wide * sigma_wide)) + 0.5 * jnp.exp(-(tilt * tilt) / (sigma_narrow * sigma_narrow))


def attitude_pelvis(task: TaskView, internal_state: Mapping[str, Any], sigma_wide: float = 0.4, sigma_narrow: float = 0.15) -> jax.Array:
    return _attitude_kernel(_tilt_xyzw(task.base_quat), sigma_wide, sigma_narrow)


def attitude_torso(task: TaskView, internal_state: Mapping[str, Any], sigma_wide: float = 0.4, sigma_narrow: float = 0.15) -> jax.Array:
    if task.torso_quat is None:
        raise ValueError("attitude_torso needs TaskView.torso_quat (env.py sets it when the reward has attitude_torso)")
    return _attitude_kernel(_tilt_xyzw(task.torso_quat), sigma_wide, sigma_narrow)


def wait_departure(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the one-time reward for leaving on time after the waiting time."""
    if WAIT_DEPARTURE_PAY_KEY not in internal_state:
        raise ValueError("wait_departure needs the task's departure pay (the corridor's commands.wait_departure_tau > 0)")
    return internal_state[WAIT_DEPARTURE_PAY_KEY]


def base_lin_vel(task: TaskView) -> jax.Array:
    return quat_rotate_inverse(task.base_quat, task.lin_vel_world)


def base_ang_vel(task: TaskView) -> jax.Array:
    return quat_rotate_inverse(task.base_quat, task.ang_vel_world)


def projected_gravity(task: TaskView) -> jax.Array:
    return quat_rotate_inverse(task.base_quat, _gravity_vector(task.num_envs))


def _reward_commands(internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the command that the reward tracks, the privileged one when the state holds it."""
    commands = internal_state.get("waypoint_commands")
    return internal_state["commands"] if commands is None else commands


def tracking_xy_velocity_difference(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    return _reward_commands(internal_state)[:, :2] - base_lin_vel(task)[:, :2]


def tracking_lin_vel(task: TaskView, internal_state: Mapping[str, Any], tracking_sigma: float = 0.25,
                     turn_yaw_sigma: float | None = None) -> jax.Array:
    difference = tracking_xy_velocity_difference(task, internal_state)
    error = jnp.sum(difference * difference, axis=1)
    reward = jnp.exp(-error / tracking_sigma)
    # While the robot turns on the spot, the reward also tracks the yaw rate
    arena_turning = internal_state.get("arena_turning")
    if turn_yaw_sigma is None or ("command_turned" not in internal_state and arena_turning is None):
        return reward
    turning = arena_turning if arena_turning is not None else (internal_state["command_phase"] == 2) & ~internal_state["command_turned"]
    yaw_error = jnp.square(_reward_commands(internal_state)[:, 2] - base_ang_vel(task)[:, 2])
    return jnp.where(turning, reward * jnp.exp(-yaw_error / turn_yaw_sigma), reward)


def tracking_ang_vel(task: TaskView, internal_state: Mapping[str, Any], tracking_sigma: float = 0.25) -> jax.Array:
    error = jnp.square(_reward_commands(internal_state)[:, 2] - base_ang_vel(task)[:, 2])
    return jnp.exp(-error / tracking_sigma)


# Option of feet_phase: the swing height counts from the support that the foot left
FEET_PHASE_SUPPORT_PARAM = "swing_from_support"
FEET_PHASE_GAP_PARAM = "gap_depth"
FEET_PHASE_GAP_DEFAULT = 0.3  # m
FEET_SUPPORT_KEY = "feet_phase_support"  # [N, 2] support top, world z (m)
FEET_SUPPORT_HEIGHT_KEY = "feet_phase_support_height"  # [N, 2] foot height over it (m)
FEET_SUPPORT_UNSET = -1.0e6


def feet_phase_support_from_spec(spec: RewardSpec) -> float | None:
    """Return the gap depth (m) of the swing_from_support option, or None when the option is off."""
    term = next((t for t in spec.terms if t.name == "feet_phase"), None)
    if term is None:
        return None
    on = term.params.get(FEET_PHASE_SUPPORT_PARAM, False)
    if not isinstance(on, bool):
        raise ValueError(f"feet_phase: {FEET_PHASE_SUPPORT_PARAM} must be true or false, got {on!r}")
    gap = term.params.get(FEET_PHASE_GAP_PARAM)
    if not on:
        if gap is not None:
            raise ValueError(f"feet_phase: {FEET_PHASE_GAP_PARAM} needs {FEET_PHASE_SUPPORT_PARAM} true")
        return None
    gap = FEET_PHASE_GAP_DEFAULT if gap is None else gap
    if isinstance(gap, bool) or not isinstance(gap, (int, float)) or not math.isfinite(float(gap)) or float(gap) <= 0.0:
        raise ValueError(f"feet_phase: {FEET_PHASE_GAP_PARAM} must be a positive number of metres, got {gap!r}")
    return float(gap)


def feet_support_update(support: jax.Array, feet_z: jax.Array, ground: jax.Array, gap_depth: float) -> tuple[jax.Array, jax.Array]:
    """Return the updated support tops and the foot heights over them, [N, 2] each."""
    over_gap = (ground < support - gap_depth) & (feet_z - ground > gap_depth)
    new_support = jnp.where(over_gap, support, ground)
    return new_support, feet_z - new_support


def feet_phase(
    task: TaskView,
    internal_state: Mapping[str, Any],
    swing_height: float = 0.08,
    tracking_sigma: float = 0.25,
    stance_half: bool = False,
    swing_from_support: bool = False,
    gap_depth: float | None = None,
) -> jax.Array:
    """Return how well both feet track the swing height profile over the gait phase."""
    # The support update of the environment reads gap_depth
    del gap_depth
    heights = internal_state[FEET_SUPPORT_HEIGHT_KEY] if swing_from_support else task.feet_heights
    phase = internal_state["gait_phase"]
    expected_left = _expected_foot_height(phase[:, 0], swing_height, stance_half)
    expected_right = _expected_foot_height(phase[:, 1], swing_height, stance_half)
    error = jnp.square(heights[:, 0] - expected_left) + jnp.square(
        heights[:, 1] - expected_right
    )
    return jnp.exp(-error / tracking_sigma)


def penalty_orientation(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    projected = projected_gravity(task)
    return jnp.sum(jnp.square(projected[:, :2]), axis=1)


def penalty_ang_vel_xy(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    ang_vel = base_ang_vel(task)
    return jnp.sum(jnp.square(ang_vel[:, :2]), axis=1)


def penalty_feet_ori(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    gravity = _gravity_vector(task.num_envs)
    left = quat_rotate_inverse(task.feet_quat[:, 0], gravity)
    right = quat_rotate_inverse(task.feet_quat[:, 1], gravity)
    return jnp.sqrt(jnp.sum(jnp.square(left[:, :2]), axis=1)) + jnp.sqrt(
        jnp.sum(jnp.square(right[:, :2]), axis=1)
    )


def penalty_close_feet_xy(
    task: TaskView, internal_state: Mapping[str, Any], close_feet_threshold: float = 0.05
) -> jax.Array:
    left_xy = task.feet_pos[:, 0, :2]
    right_xy = task.feet_pos[:, 1, :2]
    forward = quat_apply(task.base_quat, jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0]), (task.num_envs, 3)))
    base_yaw = jnp.arctan2(forward[:, 1], forward[:, 0])
    distance = jnp.abs(
        jnp.cos(base_yaw) * (left_xy[:, 1] - right_xy[:, 1]) - jnp.sin(base_yaw) * (left_xy[:, 0] - right_xy[:, 0])
    )
    return (distance < close_feet_threshold).astype(jnp.float32)


def penalty_action_rate(
    task: TaskView, internal_state: Mapping[str, Any], columns: Tuple[int, int] = (0, 0)
) -> jax.Array:
    start, stop = columns
    actions = internal_state["actions"][:, start:stop]
    previous = internal_state["prev_actions"][:, start:stop]
    return jnp.sum(jnp.square(previous - actions), axis=1)


def penalty_action_rate_fixed(
    task: TaskView, internal_state: Mapping[str, Any], columns: Tuple[int, int] = (0, 0)
) -> jax.Array:
    return penalty_action_rate(task, internal_state, columns)


def pose(task: TaskView, internal_state: Mapping[str, Any], pose_weights: Tuple[float, ...] = ()) -> jax.Array:
    weights = jnp.asarray(pose_weights, dtype=jnp.float32)
    error = jnp.square(task.dof_pos - task.default_dof_pos)
    return jnp.sum(error * weights[None], axis=1)


# The pose term under more names so that a config can give each its own weights and gate
def pose_arms(task: TaskView, internal_state: Mapping[str, Any], pose_weights: Tuple[float, ...] = ()) -> jax.Array:
    return pose(task, internal_state, pose_weights)


def pose_arms_walk(task: TaskView, internal_state: Mapping[str, Any], pose_weights: Tuple[float, ...] = ()) -> jax.Array:
    return pose(task, internal_state, pose_weights)


def pose_arms_band(task: TaskView, internal_state: Mapping[str, Any], pose_weights: Tuple[float, ...] = ()) -> jax.Array:
    return pose(task, internal_state, pose_weights)


def _box(task: TaskView) -> Any:
    if task.box is None:
        raise ValueError("a box reward term needs TaskView.box (the staircase with a box, envs/jax/stairs_box.py)")
    return task.box


def box_reach(task: TaskView, internal_state: Mapping[str, Any], sigma: float = 0.1, grasp_x: float = 0.10, palm_thickness: float = 0.01) -> jax.Array:
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.reach_value(box.view, box.phase, sigma, grasp_x, palm_thickness)


def box_squeeze(task: TaskView, internal_state: Mapping[str, Any], palm_thickness: float = 0.01, depth_scale: float = 0.003,
                close_range: float = 0.02, pad_corners: bool = False) -> jax.Array:
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.squeeze_value(box.view, box.phase, palm_thickness, depth_scale, close_range, pad_corners)


def box_lift(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the rise of the box over its start as a share of the lift height."""
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.lift_value(box.view, box.phase, box.lift_box, box.lift_height)


def box_hold(task: TaskView, internal_state: Mapping[str, Any], sigma: float = 0.05, clearance: float = 0.01) -> jax.Array:
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.hold_value(box.view, box.phase, box.stage, box.carry, sigma, clearance)


def box_place(task: TaskView, internal_state: Mapping[str, Any], sigma: float = 0.05) -> jax.Array:
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.place_value(box.view, box.phase, box.stage, box.place_box, sigma, box.place_footprint)


def box_placed(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    from forget_me_not.environments.jax.stairs_box import DONE

    return (_box(task).phase == DONE).astype(jnp.float32)


def box_contact_sequence(task: TaskView, internal_state: Mapping[str, Any], sigma: float = 0.02, clear: float = 0.01, face_tol: float = 0.005,
                         face_x: float = 0.04, face_hx: float = 0.04, face_hz: float = 0.04, pad_half_y: float = 0.01,
                         press_allow: float = 0.005) -> jax.Array:
    """Return the reached contact goals, 0 to 3, plus the progress to the next one."""
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.contact_sequence_value(box.view, box.phase, sigma, clear, face_tol, face_x, face_hx, face_hz, pad_half_y, press_allow)


def box_stage_done(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    from forget_me_not.environments.jax.stairs_box import STAGE_DONE_KEY

    if STAGE_DONE_KEY not in internal_state:
        raise ValueError("box_stage_done needs the stage latch (training_stage 3 or 4, or stage_curriculum)")
    return internal_state[STAGE_DONE_KEY].astype(jnp.float32)


def box_hand_reach(task: TaskView, internal_state: Mapping[str, Any], sigma: float = 0.15, face_x: float = 0.04, face_hx: float = 0.04,
                   face_hz: float = 0.04, pad_half_y: float = 0.01, press_allow: float = 0.005) -> jax.Array:
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.hand_reach_value(box.view, box.phase, sigma, face_x, face_hx, face_hz, pad_half_y, press_allow)


def box_hand_contact(task: TaskView, internal_state: Mapping[str, Any], sigma: float = 0.02, face_x: float = 0.04, face_hx: float = 0.04,
                     face_hz: float = 0.04, pad_half_y: float = 0.01, press_allow: float = 0.005) -> jax.Array:
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.hand_reach_value(box.view, box.phase, sigma, face_x, face_hx, face_hz, pad_half_y, press_allow)


def box_press(task: TaskView, internal_state: Mapping[str, Any], press_lo: float = 0.001, press_hi: float = 0.004, press_fall: float = 0.004) -> jax.Array:
    """Return how well the press depth of the hand pads is inside its band."""
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.press_value(box.view, box.phase, press_lo, press_hi, press_fall)


def box_steady(task: TaskView, internal_state: Mapping[str, Any], sigma_xy: float = 0.02, sigma_tilt: float = 0.004,
               lift_opens: float = 0.0) -> jax.Array:
    """Return how little the box has moved and tilted from its start."""
    from forget_me_not.environments.jax import stairs_box

    box = _box(task)
    return stairs_box.steady_value(box.view, box.phase, box.lift_box, sigma_xy, sigma_tilt, lift_opens)


TermFn = Callable[..., jax.Array]

# Maps the last part of the func string of a config term to its function
TERMS: Dict[str, TermFn] = {
    "box_hand_contact": box_hand_contact,
    "box_hand_reach": box_hand_reach,
    "box_hold": box_hold,
    "box_lift": box_lift,
    "box_place": box_place,
    "box_placed": box_placed,
    "box_stage_done": box_stage_done,
    "box_contact_sequence": box_contact_sequence,
    "box_press": box_press,
    "box_reach": box_reach,
    "box_squeeze": box_squeeze,
    "box_steady": box_steady,
    "alive": alive,
    "pose_arms": pose_arms,
    "pose_arms_walk": pose_arms_walk,
    "pose_arms_band": pose_arms_band,
    "wait_departure": wait_departure,
    "attitude_pelvis": attitude_pelvis,
    "attitude_torso": attitude_torso,
    "feet_phase": feet_phase,
    "feet_phase_walk": feet_phase,
    "feet_phase_ramp": feet_phase,
    "penalty_action_rate": penalty_action_rate,
    "penalty_action_rate_fixed": penalty_action_rate_fixed,
    "penalty_ang_vel_xy": penalty_ang_vel_xy,
    "penalty_close_feet_xy": penalty_close_feet_xy,
    "penalty_feet_ori": penalty_feet_ori,
    "penalty_orientation": penalty_orientation,
    "pose": pose,
    "tracking_ang_vel": tracking_ang_vel,
    "tracking_lin_vel": tracking_lin_vel,
}


def _pickup_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import pickup

    return dict(pickup.REWARD_TERMS)


TERMS.update(_pickup_terms())


def _arena_reward_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import arena_task

    return dict(arena_task.REWARD_TERMS)


TERMS.update(_arena_reward_terms())


def _self_collision_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import self_collision

    return {self_collision.TERM_NAME: self_collision.penalty_self_collision}


TERMS.update(_self_collision_terms())


def _sim_to_real_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import sim_to_real

    from forget_me_not.environments.jax import foot_force

    def sim_to_real_foot_force_impact(task: Any, internal_state: Mapping[str, Any], f_ref: float = 343.0, threshold: float = 1.5, power: float = 1.0,
                      out_scale: float = 1.0):
        """Return the touchdown force peaks over threshold body weights."""
        value = foot_force.impact(internal_state, f_ref, threshold, power)
        if float(out_scale) == 1.0:
            return value
        from forget_me_not.environments.jax import commands as commands_module

        return jnp.where(internal_state[commands_module.PHASE_KEY] == 0, float(out_scale) * value, value)

    from forget_me_not.environments.jax import sole_overhang

    from forget_me_not.environments.jax import torso_height
    from forget_me_not.environments.jax import sole_side
    from forget_me_not.environments.jax import foothold_pay
    from forget_me_not.environments.jax import pit_fall
    from forget_me_not.environments.jax import progress_pay
    from forget_me_not.environments.jax import touchdown_precision
    from forget_me_not.environments.jax import torque_near_limit
    from forget_me_not.environments.jax import heat_price
    from forget_me_not.environments.jax import end_stop
    from forget_me_not.environments.jax import fast_touchdown

    return {**sim_to_real.REWARD_TERMS, foot_force.PENALTY_TERM: sim_to_real_foot_force_impact, **sole_overhang.REWARD_TERMS, **torso_height.REWARD_TERMS,
            **sole_side.REWARD_TERMS, **foothold_pay.REWARD_TERMS, **pit_fall.REWARD_TERMS,
            **progress_pay.REWARD_TERMS,
            **touchdown_precision.REWARD_TERMS,
            **torque_near_limit.REWARD_TERMS,
            **heat_price.REWARD_TERMS,
            **end_stop.REWARD_TERMS,
            **fast_touchdown.REWARD_TERMS}


TERMS.update(_sim_to_real_terms())


def _outcome_wait_band_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import wait_band

    return dict(wait_band.REWARD_TERMS)


TERMS.update(_outcome_wait_band_terms())


def _smooth_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import smooth

    return dict(smooth.REWARD_TERMS)


TERMS.update(_smooth_terms())


def _calm_walk_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import calm_walk

    return dict(calm_walk.REWARD_TERMS)


TERMS.update(_calm_walk_terms())


def _edge_price_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import edge_price

    return dict(edge_price.REWARD_TERMS)


TERMS.update(_edge_price_terms())


@dataclasses.dataclass(frozen=True)
class RewardTermSpec:
    name: str
    weight: float
    gate_by: str | None
    tags: Tuple[str, ...]
    params: Dict[str, Any]


@dataclasses.dataclass(frozen=True)
class RewardSpec:
    """The reward terms in the order of the config, which is the summation order."""

    terms: Tuple[RewardTermSpec, ...]
    only_positive_rewards: bool
    clip_rewards: float | None
    dt: float

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(term.name for term in self.terms)


def _action_columns(action_cfg: Any, term_name: str, num_dof: int) -> Tuple[int, int]:
    names = list(action_cfg.terms.keys())
    if term_name not in names:
        raise KeyError(f"action term '{term_name}' is not configured; have {names}")
    start = 0
    for name, term in action_cfg.terms.items():
        func = str(getattr(term, "func", ""))
        if func.endswith("JointPositionActionTerm"):
            width = num_dof
        elif func.endswith("MemoryActionTerm"):
            width = int((term.params or {}).get("dim", 16))
        else:
            raise NotImplementedError(f"action term {name!r} ({func}) has no known width; the column layout is unresolvable")
        if name == term_name:
            return (start, start + width)
        start += width
    raise KeyError(f"action term '{term_name}' is not configured; have {names}")


def _term_params(name: str, params: Mapping[str, Any], action_cfg: Any, num_dof: int) -> Dict[str, Any]:
    prepared: Dict[str, Any] = {}
    for key, value in (params or {}).items():
        if isinstance(value, (list, tuple, np.ndarray)):
            prepared[key] = tuple(float(entry) for entry in value)
        elif isinstance(value, bool):
            prepared[key] = value
        elif isinstance(value, (int, float)):
            prepared[key] = float(value)
        else:
            prepared[key] = value

    if name in ("penalty_action_rate", "penalty_action_rate_fixed"):
        term = prepared.pop("term", "joint_control")
        prepared["columns"] = _action_columns(action_cfg, str(term), num_dof)
    if name in ("pose", "pose_arms", "pose_arms_walk", "pose_arms_band"):
        weights = prepared.get("pose_weights", ())
        if len(weights) != num_dof:
            raise ValueError(f"pose_weights has {len(weights)} entries for {num_dof} DOFs")
    return prepared


def reward_spec(config: Any, dt: float, num_dof: int) -> RewardSpec:
    reward_cfg = config.reward
    terms = []
    for name, term_cfg in reward_cfg.terms.items():
        func_name = str(term_cfg.func).split(":")[-1]
        if func_name not in TERMS:
            raise NotImplementedError(f"reward term '{name}' ({term_cfg.func}) is not ported")
        if func_name != name:
            raise NotImplementedError(
                f"reward term '{name}' resolves to '{func_name}'; the JAX port keys terms by their function name"
            )
        terms.append(
            RewardTermSpec(
                name=name,
                weight=float(term_cfg.weight),
                gate_by=None if term_cfg.gate_by is None else str(term_cfg.gate_by),
                tags=tuple(str(tag) for tag in term_cfg.tags),
                params=_term_params(func_name, term_cfg.params, config.action, num_dof),
            )
        )
    names = {term.name for term in terms}
    for term in terms:
        if term.gate_by is not None and term.gate_by not in names:
            raise ValueError(f"reward term '{term.name}' is gated by unknown term '{term.gate_by}'")
    return RewardSpec(
        terms=tuple(terms),
        only_positive_rewards=bool(reward_cfg.only_positive_rewards),
        clip_rewards=None if reward_cfg.clip_rewards is None else float(reward_cfg.clip_rewards),
        dt=float(dt),
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RewardOutput:
    """Result of one reward evaluation. Every array is [num_envs]."""

    total: jax.Array  # after the clamp and the clip
    raw: Dict[str, jax.Array]
    scaled: Dict[str, jax.Array]
    tracking_xy_error: jax.Array
    non_finite: jax.Array
    clamped: jax.Array | None = None
    clamped_amount: jax.Array | None = None
    pf_rate: jax.Array | None = None  # penalties per second
    pf_factor: jax.Array | None = None
    gf_factor: jax.Array | None = None
    gf_rate: jax.Array | None = None
    gf_box_factor: jax.Array | None = None


CLAMP_EXEMPT_TAG = "clamp_exempt"  # added after the clamp at zero
PF_WALK_TAG = "penalty_factor_walk"  # terms that the penalty factor scales
GF_WALK_TAG = "gait_factor_walk"  # terms that the gait factor scales
GF_PARAM = "gait_factor"
GF_FLOOR = "floor"  # lowest value of the factor of each term
GF_FLOORS = "floors"
GF_BOX = "box"  # gait factor terms on the box reward
GF_BOX_TAG = "gf_box"


def pf_penalty_term(term: RewardTermSpec) -> bool:
    """Return whether the penalty factor moves this term into the factor on the walk reward."""
    return ("penalty_curriculum" in term.tags or term.weight < 0.0) and CLAMP_EXEMPT_TAG not in term.tags


def check_penalty_factor(spec: RewardSpec) -> None:
    walk = [term for term in spec.terms if PF_WALK_TAG in term.tags]
    if not walk:
        raise ValueError(f"penalty factor: no reward term is tagged {PF_WALK_TAG!r}")
    for term in walk:
        if term.weight <= 0.0 or pf_penalty_term(term):
            raise ValueError(f"penalty factor: the walk-pay term {term.name!r} must have a positive weight and be no penalty")
    for term in spec.terms:
        if pf_penalty_term(term) and term.weight >= 0.0:
            raise ValueError(f"penalty factor: the penalty {term.name!r} (tagged penalty_curriculum) must have a negative weight")
    if not any(pf_penalty_term(term) for term in spec.terms):
        raise ValueError("penalty factor: the reward has no penalty")


def gf_terms(spec: RewardSpec, gait_factor: Mapping[str, float]) -> Tuple[str, ...]:
    return tuple(term.name for term in spec.terms if term.name in gait_factor)


def check_gait_factor(spec: RewardSpec, gait_factor: Mapping[str, float]) -> None:
    for name, c in gait_factor.items():
        if not float(c) > 0.0:
            raise ValueError(f"gait factor: c of {name!r} must be > 0, not {c!r}")
    names = gf_terms(spec, gait_factor)
    if not names:
        raise ValueError(f"gait factor: the reward has none of the terms {sorted(gait_factor)}")
    by_name = {term.name: term for term in spec.terms}
    for name in names:
        term = by_name[name]
        if term.weight >= 0.0:
            raise ValueError(f"gait factor: the term {name!r} must be a penalty (negative weight), not weight {term.weight!r}")
        if CLAMP_EXEMPT_TAG in term.tags:
            raise ValueError(f"gait factor: the term {name!r} is tagged {CLAMP_EXEMPT_TAG!r}, a clamp-exempt term is never a gf term")
        if GF_WALK_TAG in term.tags:
            raise ValueError(f"gait factor: the term {name!r} is a gf term and tagged {GF_WALK_TAG!r}")
    walk = [term for term in spec.terms if GF_WALK_TAG in term.tags]
    if not walk:
        raise ValueError(f"gait factor: no reward term is tagged {GF_WALK_TAG!r}")
    for term in walk:
        if term.weight <= 0.0:
            raise ValueError(f"gait factor: the walk-pay term {term.name!r} must have a positive weight")


MOVING_PAY_TAG = "wps_moving"  # terms scaled while the task command asks for motion
MOVING_PAY_PARAM = "moving_pay"


def moving_pay_from_config(config: Any) -> float | None:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    if MOVING_PAY_PARAM not in params:
        return None
    mp = dict(params[MOVING_PAY_PARAM] or {})
    if "scale" not in mp or set(mp) - {"scale", "legs", "turn", MOVING_PAY_MIN_TOLD, MOVING_PAY_FOLLOW, MOVING_PAY_WINDOW}:
        raise ValueError(f"moving pay: the '{MOVING_PAY_PARAM}' params take 'scale' and optionally 'legs' / 'turn' / "
                         f"'{MOVING_PAY_MIN_TOLD}' / '{MOVING_PAY_FOLLOW}' / '{MOVING_PAY_WINDOW}', got {sorted(mp)}")
    if MOVING_PAY_MIN_TOLD in mp and not float(mp[MOVING_PAY_MIN_TOLD]) > 0.0:
        raise ValueError(f"moving pay: {MOVING_PAY_MIN_TOLD} must be positive (m/s), got {mp[MOVING_PAY_MIN_TOLD]!r}")
    if not isinstance(mp.get("turn", False), bool):
        raise ValueError(f"moving pay: turn must be true or false, got {mp['turn']!r}")
    if not isinstance(mp.get(MOVING_PAY_FOLLOW, False), bool):
        raise ValueError(f"moving pay: {MOVING_PAY_FOLLOW} must be true or false, got {mp[MOVING_PAY_FOLLOW]!r}")
    if mp.get("turn", False) and mp.get("legs", "both") != "both":
        raise ValueError("moving pay: turn needs legs 'both' (the turn holds the box)")
    k = float(mp["scale"])
    if not k > 0.0:
        raise ValueError(f"moving pay: the scale must be positive, got {k}")
    if mp.get(MOVING_PAY_FOLLOW, False) and not k > 1.0:
        raise ValueError(f"moving pay: {MOVING_PAY_FOLLOW} makes the pay above 1 follow the speed, so it needs a scale over 1, got {k}")
    if MOVING_PAY_WINDOW in mp:
        window = mp[MOVING_PAY_WINDOW]
        if isinstance(window, bool) or not isinstance(window, (int, float)) or not float(window) > 0.0:
            raise ValueError(f"moving pay: {MOVING_PAY_WINDOW} must be a positive number of seconds, got {window!r}")
        if mp.get(MOVING_PAY_FOLLOW, False) is not True:
            raise ValueError(f"moving pay: {MOVING_PAY_WINDOW} smooths the speed the follow factor and the walk gate read, so it "
                             f"needs {MOVING_PAY_FOLLOW} true")
    if mp.get("legs", "both") not in MOVING_PAY_LEGS:
        raise ValueError(f"moving pay: legs must be one of {MOVING_PAY_LEGS}, got {mp['legs']!r}")
    return k


MOVING_PAY_LEGS = ("both", "out")  # out = only before the pick-up


def moving_pay_turn_from_config(config: Any) -> bool:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    return bool(dict(params.get(MOVING_PAY_PARAM) or {}).get("turn", False))


MOVING_PAY_MIN_TOLD = "min_told"  # lowest command speed with the scale (m/s)


def moving_pay_min_told_from_config(config: Any) -> float | None:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    mp = dict(params.get(MOVING_PAY_PARAM) or {})
    return float(mp[MOVING_PAY_MIN_TOLD]) if MOVING_PAY_MIN_TOLD in mp else None


def moving_pay_legs_from_config(config: Any) -> str:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    return str(dict(params.get(MOVING_PAY_PARAM) or {}).get("legs", "both"))


MOVING_PAY_FOLLOW = "follow"  # scale follows the speed tracking kernel
MOVING_PAY_FACTOR_SUM_KEY = "curriculum_log_acc_mp_factor_sum"
MOVING_PAY_MOVING_KEY = "curriculum_log_acc_mp_moving"


def moving_pay_follow_from_config(config: Any) -> bool:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    return bool(dict(params.get(MOVING_PAY_PARAM) or {}).get(MOVING_PAY_FOLLOW, False))


def moving_pay_follow_sigma(spec: RewardSpec) -> float:
    """Return the sigma of the follow kernel, the tracking_sigma of tracking_lin_vel."""
    import inspect  # noqa: PLC0415

    term = next((t for t in spec.terms if t.name == "tracking_lin_vel"), None)
    if term is None:
        raise ValueError(f"moving pay: {MOVING_PAY_FOLLOW} reads tracking_lin_vel's speed error and sigma, but the reward has no "
                         f"tracking_lin_vel term (terms {list(spec.names)})")
    default = inspect.signature(tracking_lin_vel).parameters["tracking_sigma"].default
    sigma = float(term.params.get("tracking_sigma", default))
    if not sigma > 0.0:
        raise ValueError(f"moving pay: tracking_lin_vel's tracking_sigma must be positive, got {sigma}")
    return sigma


def moving_pay_follow_error(task: TaskView, internal_state: Mapping[str, Any]) -> jax.Array:
    difference = tracking_xy_velocity_difference(task, internal_state)
    return jnp.sum(difference * difference, axis=1)


def moving_pay_moving(internal_state: Mapping[str, Any], picked: jax.Array | None = None, turn: bool = False,
                      min_told: float | None = None) -> jax.Array:
    """Return where moving_pay_scale applies the scale, [N] bool."""
    from forget_me_not.environments.jax import curriculum as curriculum_module  # noqa: PLC0415 (curriculum imports this module)

    told = _reward_commands(internal_state)[:, :2]
    speed = jnp.sqrt(jnp.sum(told * told, axis=-1))
    line = curriculum_module.STAND_TOLD_M_S if min_told is None else float(min_told)
    moving = speed > line
    if picked is not None:
        moving = moving & ~picked
    if turn:
        from forget_me_not.environments.jax import commands as commands_module  # noqa: PLC0415

        moving = moving | ((internal_state[commands_module.PHASE_KEY] == 2) & ~internal_state[commands_module.TURNED_KEY])
    # The waiting time counts as standing
    from forget_me_not.environments.jax import commands as commands_wait  # noqa: PLC0415

    waiting = internal_state.get(commands_wait.WAIT_STANDING_KEY)
    return moving if waiting is None else moving & ~waiting


def moving_pay_factor_log(values: Mapping[str, float]) -> Dict[str, float] | None:
    n = values.get("Env/" + MOVING_PAY_MOVING_KEY[len("curriculum_log_"):])
    s = values.get("Env/" + MOVING_PAY_FACTOR_SUM_KEY[len("curriculum_log_"):])
    if n is None or s is None or not float(n) > 0.0:
        return None
    gate = values.get("Env/" + MOVING_PAY_GATE_SUM_KEY[len("curriculum_log_"):])
    return {"moving_pay_factor_mean": float(s) / float(n), **({"walk_gate_mean": float(gate) / float(n)} if gate is not None else {})}


MOVING_PAY_WINDOW = "window_s"  # averaging time of the walk speed (s)
MOVING_PAY_EMA_KEY = "moving_pay_window_vel"  # [N, 2] smoothed xy velocity (m/s)
MOVING_PAY_GATE_SUM_KEY = "curriculum_log_acc_mp_gate_sum"


def moving_pay_window_from_config(config: Any) -> float | None:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    mp = dict(params.get(MOVING_PAY_PARAM) or {})
    return float(mp[MOVING_PAY_WINDOW]) if MOVING_PAY_WINDOW in mp else None


def moving_pay_window_alpha(window_s: float, dt: float) -> float:
    import math  # noqa: PLC0415

    return 1.0 - math.exp(-float(dt) / float(window_s))


def moving_pay_window_update(smoothed: jax.Array, task: TaskView, alpha: float) -> jax.Array:
    velocity = base_lin_vel(task)[:, :2]
    return (smoothed + jnp.float32(alpha) * (velocity - smoothed)).astype(jnp.float32)


def moving_pay_window_error(internal_state: Mapping[str, Any], smoothed: jax.Array) -> jax.Array:
    difference = _reward_commands(internal_state)[:, :2] - smoothed
    return jnp.sum(difference * difference, axis=1)


def walk_gate(task: TaskView, internal_state: Mapping[str, Any], smoothed: jax.Array, tracking_sigma: float = 0.25,
              turn_yaw_sigma: float | None = None) -> jax.Array:
    """Return tracking_lin_vel on the smoothed velocity in place of the current velocity."""
    error = moving_pay_window_error(internal_state, smoothed)
    reward = jnp.exp(-error / tracking_sigma)
    arena_turning = internal_state.get("arena_turning")
    if turn_yaw_sigma is None or ("command_turned" not in internal_state and arena_turning is None):
        return reward
    turning = arena_turning if arena_turning is not None else (internal_state["command_phase"] == 2) & ~internal_state["command_turned"]
    yaw_error = jnp.square(_reward_commands(internal_state)[:, 2] - base_ang_vel(task)[:, 2])
    return jnp.where(turning, reward * jnp.exp(-yaw_error / turn_yaw_sigma), reward)


def moving_pay_scale(internal_state: Mapping[str, Any], k: float, picked: jax.Array | None = None, turn: bool = False,
                     min_told: float | None = None, follow: Tuple[jax.Array, float] | None = None) -> jax.Array:
    """Return the factor k where the task command asks for motion and 1 elsewhere, [N]."""
    from forget_me_not.environments.jax import curriculum as curriculum_module  # noqa: PLC0415 (curriculum imports this module)

    k_now = jnp.float32(k) if follow is None else (1.0 + (float(k) - 1.0) * jnp.exp(-follow[0] / float(follow[1]))).astype(jnp.float32)
    told = _reward_commands(internal_state)[:, :2]
    speed = jnp.sqrt(jnp.sum(told * told, axis=-1))
    line = curriculum_module.STAND_TOLD_M_S if min_told is None else float(min_told)
    scale = jnp.where(speed > line, k_now, jnp.float32(1.0))
    if picked is not None:
        scale = jnp.where(picked, jnp.float32(1.0), scale)
    if turn:
        from forget_me_not.environments.jax import commands as commands_module  # noqa: PLC0415

        turning = (internal_state[commands_module.PHASE_KEY] == 2) & ~internal_state[commands_module.TURNED_KEY]
        scale = jnp.where(turning, k_now, scale)
    # The waiting time counts as standing
    from forget_me_not.environments.jax import wait_band  # noqa: PLC0415

    return wait_band.k_standing(internal_state, scale)


def gait_factor_from_config(config: Any) -> Dict[str, float] | None:
    """Return the gait factor terms as {term name: c}, or None without the gf key."""
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    if GF_PARAM not in params:
        return None
    gf = dict(params[GF_PARAM] or {})
    if set(gf) - {"terms", GF_FLOOR, GF_FLOORS, GF_BOX}:
        raise ValueError(f"gait factor: unknown keys {sorted(set(gf) - {'terms', GF_FLOOR, GF_FLOORS, GF_BOX})} in the '{GF_PARAM}' params "
                         f"(only 'terms', '{GF_FLOOR}', '{GF_FLOORS}' and '{GF_BOX}')")
    terms = dict(gf.get("terms") or {})
    if not terms:
        raise ValueError(f"gait factor: the '{GF_PARAM}' params have no terms")
    return {str(name): float(c) for name, c in terms.items()}


def gait_factor_floor_from_config(config: Any) -> float | None:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    gf = dict(params.get(GF_PARAM) or {})
    if GF_FLOOR not in gf:
        return None
    floor = gf[GF_FLOOR]
    if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0.0 <= float(floor) < 1.0:
        raise ValueError(f"gait factor: {GF_FLOOR} must be a number in [0, 1), got {floor!r}")
    return float(floor)


def gait_factor_floors_from_config(config: Any) -> Dict[str, float] | None:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    gf = dict(params.get(GF_PARAM) or {})
    if GF_FLOORS not in gf:
        return None
    if GF_FLOOR not in gf:
        raise ValueError(f"gait factor: {GF_FLOORS} needs {GF_FLOOR} (the floored gait factor)")
    floors = dict(gf[GF_FLOORS] or {})
    terms = dict(gf.get("terms") or {})
    if not floors or set(floors) - set(terms):
        raise ValueError(f"gait factor: {GF_FLOORS} must name gf terms, got {sorted(floors)} (terms {sorted(terms)})")
    for name, floor in floors.items():
        if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0.0 <= float(floor) < 1.0:
            raise ValueError(f"gait factor: {GF_FLOORS}[{name!r}] must be a number in [0, 1), got {floor!r}")
    return {str(name): float(floor) for name, floor in floors.items()}


def gait_factor_box_from_config(config: Any) -> Tuple[Dict[str, float], float] | None:
    """Return the box factor as ({term name: c}, floor) from the config, or None without the key."""
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = (term.params or {}) if term is not None else {}
    gf = dict(params.get(GF_PARAM) or {})
    if GF_BOX not in gf:
        return None
    return gait_factor_box_from_dict(gf[GF_BOX], dict(gf.get("terms") or {}))


def gait_factor_box_from_dict(box: Any, gf_terms_c: Mapping[str, Any]) -> Tuple[Dict[str, float], float]:
    box = dict(box or {})
    if set(box) != {"terms", "floor"}:
        raise ValueError(f"gait factor: '{GF_BOX}' needs exactly 'terms' and 'floor', got {sorted(box)}")
    terms = dict(box["terms"] or {})
    if not terms or set(terms) - set(gf_terms_c):
        raise ValueError(f"gait factor: '{GF_BOX}' terms must be gf terms, got {sorted(terms)} (gf terms {sorted(gf_terms_c)})")
    out = {}
    for name, c in terms.items():
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not float(c) > 0.0:
            raise ValueError(f"gait factor: '{GF_BOX}' c of {name!r} must be a number > 0, got {c!r}")
        out[str(name)] = float(c)
    floor = box["floor"]
    if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not 0.0 <= float(floor) < 1.0:
        raise ValueError(f"gait factor: '{GF_BOX}' floor must be a number in [0, 1), got {floor!r}")
    return out, float(floor)


def check_gait_factor_box(spec: RewardSpec, gf_box: Tuple[Mapping[str, float], float]) -> None:
    names, _ = gf_box
    tagged = [term for term in spec.terms if GF_BOX_TAG in term.tags]
    if not tagged:
        raise ValueError(f"gait factor: '{GF_BOX}' needs reward terms tagged {GF_BOX_TAG!r}")
    for term in tagged:
        if term.weight <= 0.0 or term.name in names or GF_WALK_TAG in term.tags:
            raise ValueError(f"gait factor: the box-pay term {term.name!r} needs a positive weight, is no gf term and not tagged "
                             f"{GF_WALK_TAG!r} too")


def compute(
    spec: RewardSpec,
    task: TaskView,
    internal_state: Mapping[str, Any],
    scales: Mapping[str, jax.Array] | None = None,
    unclamped: jax.Array | None = None,
    caps: Mapping[str, float] | None = None,
    penalty_factor: Tuple[jax.Array, float] | None = None,
    gait_factor: Mapping[str, float] | None = None,
    gf_free: Tuple[jax.Array, Tuple[str, ...]] | None = None,
    gate_values: Mapping[str, Tuple[jax.Array, jax.Array]] | None = None,
    gf_floor: float | None = None,
    gf_floors: Mapping[str, float] | None = None,
    gf_box: Tuple[Mapping[str, float], float] | None = None,
) -> RewardOutput:
    if scales is None:
        scales = tag_scales(internal_state)

    raw = {term.name: TERMS[term.name](task, internal_state, **term.params) for term in spec.terms}

    # Weighted and scaled terms
    total = jnp.zeros((task.num_envs,))
    exempt = None
    scaled: Dict[str, jax.Array] = {}
    deferred = bool(caps) or penalty_factor is not None or gait_factor is not None
    for term in spec.terms:
        value = raw[term.name] * term.weight * spec.dt
        if term.gate_by is not None:
            if gate_values is None or term.gate_by not in gate_values:
                value = value * raw[term.gate_by]
            else:
                value = value * jnp.where(gate_values[term.gate_by][0], gate_values[term.gate_by][1], raw[term.gate_by])
        for tag in term.tags:
            if tag in scales:
                value = value * scales[tag]
        scaled[term.name] = value
        if deferred:
            continue
        if CLAMP_EXEMPT_TAG in term.tags:
            exempt = value if exempt is None else exempt + value
        else:
            total = total + value
    # Gait factor
    gf_factor = jnp.ones((task.num_envs,))
    gf_rate = jnp.zeros((task.num_envs,))
    if gf_free is not None and gait_factor is None:
        raise ValueError("gf_free (the posture-free band) needs the gait factor")
    if gf_floor is not None and gait_factor is None:
        raise ValueError("gf_floor (the floored gait factor) needs the gait factor")
    if gf_floors is not None and gf_floor is None:
        raise ValueError("gf_floors (the per-term floor) needs gf_floor (the floored gait factor)")
    if gf_box is not None and gait_factor is None:
        raise ValueError("gf_box (the smoothness factor on the box pay) needs the gait factor")
    gf_box_factor = None
    if gait_factor is not None:
        check_gait_factor(spec, gait_factor)
        names = gf_terms(spec, gait_factor)
        exponent = None
        product = None
        rates = {}
        for index, name in enumerate(names):
            rate = jnp.maximum(-scaled[name] / spec.dt, 0.0)
            if gf_free is not None and name in gf_free[1]:
                rate = jnp.where(gf_free[0], 0.0, rate)
            rates[name] = rate
            gf_rate = rate if index == 0 else gf_rate + rate
            if gf_floor is not None:
                f_min = float(gf_floor) if gf_floors is None else float(gf_floors.get(name, gf_floor))
                part = f_min + (1.0 - f_min) * jnp.exp(-rate / float(gait_factor[name]))
                product = part if product is None else product * part
                continue
            exponent = rate / float(gait_factor[name]) if exponent is None else exponent + rate / float(gait_factor[name])
        gf_factor = jnp.exp(-exponent) if gf_floor is None else product
        for term in spec.terms:
            if GF_WALK_TAG in term.tags:
                scaled[term.name] = scaled[term.name] * gf_factor
        if gf_box is not None:
            check_gait_factor_box(spec, gf_box)
            box_c, box_floor = gf_box
            gf_box_factor = jnp.ones((task.num_envs,))
            for name in names:
                if name in box_c:
                    gf_box_factor = gf_box_factor * (box_floor + (1.0 - box_floor) * jnp.exp(-rates[name] / float(box_c[name])))
            for term in spec.terms:
                if GF_BOX_TAG in term.tags:
                    scaled[term.name] = scaled[term.name] * gf_box_factor
        for name in names:
            scaled[name] = jnp.zeros_like(scaled[name])
    # Penalty factor
    pf_rate = pf_factor = None
    if penalty_factor is not None:
        walking, p0 = penalty_factor
        if not p0 > 0.0:
            raise ValueError(f"penalty factor: P0 must be > 0, not {p0!r}")
        penalties = [term.name for term in spec.terms if pf_penalty_term(term)]
        walk_pay = [term.name for term in spec.terms if PF_WALK_TAG in term.tags]
        if not penalties or not walk_pay:
            raise ValueError("penalty factor: needs penalties and walk-pay terms (check_penalty_factor)")
        penalty_sum = scaled[penalties[0]]
        for name in penalties[1:]:
            penalty_sum = penalty_sum + scaled[name]
        pf_rate = jnp.maximum(-penalty_sum / spec.dt, 0.0)
        pf_factor = jnp.where(walking, jnp.exp(-pf_rate / p0), 1.0)
        for name in walk_pay:
            scaled[name] = scaled[name] * pf_factor
        for name in penalties:
            scaled[name] = jnp.where(walking, 0.0, scaled[name])
    if caps:
        for tag, cap in caps.items():
            names = [term.name for term in spec.terms if tag in term.tags]
            if not names:
                raise ValueError(f"reward caps: no term is tagged {tag!r}")
            tag_sum = scaled[names[0]]
            for name in names[1:]:
                tag_sum = tag_sum + scaled[name]
            factor = jnp.where(tag_sum > cap, cap / jnp.maximum(tag_sum, 1e-12), 1.0)
            for name in names:
                scaled[name] = scaled[name] * factor
    if deferred:
        for term in spec.terms:
            value = scaled[term.name]
            if CLAMP_EXEMPT_TAG in term.tags:
                exempt = value if exempt is None else exempt + value
            else:
                total = total + value

    # Clamp at zero
    clamped = total < 0.0 if spec.only_positive_rewards else jnp.zeros(total.shape, dtype=bool)
    if unclamped is not None:
        clamped = clamped & ~unclamped
    clamped_amount = jnp.where(clamped & jnp.isfinite(total), -total, 0.0)
    if spec.only_positive_rewards:
        total = jnp.clip(total, 0.0, None) if unclamped is None else jnp.where(clamped, 0.0, total)
    if exempt is not None:
        total = total + exempt

    # Non-finite values and clip
    non_finite = ~jnp.isfinite(total)
    total = jnp.nan_to_num(total, nan=0.0, posinf=0.0, neginf=0.0)
    if spec.clip_rewards is not None:
        total = jnp.clip(total, -spec.clip_rewards, spec.clip_rewards)

    if "tracking_lin_vel" in raw:
        tracking_xy_error = _norm(tracking_xy_velocity_difference(task, internal_state), axis=1)
    else:
        tracking_xy_error = jnp.zeros((task.num_envs,))

    return RewardOutput(
        total=total,
        raw=raw,
        scaled=scaled,
        tracking_xy_error=tracking_xy_error,
        non_finite=non_finite,
        clamped=clamped,
        clamped_amount=clamped_amount,
        pf_rate=pf_rate,
        pf_factor=pf_factor,
        gf_factor=gf_factor,
        gf_rate=gf_rate,
        gf_box_factor=gf_box_factor,
    )
