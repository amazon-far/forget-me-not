"""Training targets, losses and rollout errors of the learned odometer."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from forget_me_not.algorithms.modules.memory_backbones.odometer import ODOMETER_TERMS, PLANAR_COLUMNS, ROT6D_COLUMNS  # noqa: F401  (re-exported)
from forget_me_not.algorithms.modules.memory_backbones.odometer import POSE_SUM_COLUMNS, S_GOAL_COLUMNS, S_HEADING_COLUMNS, S_HOME_COLUMNS
from forget_me_not.algorithms.modules.memory_backbones.odometer import SELF_SUM_COLUMNS, SELF_WIDTH
from forget_me_not.algorithms.modules.memory_backbones.odometer import LT_POSE_SUM_COLUMNS

ESTIMATE_KEY = "odo_estimate"
TARGET_KEY = "odo_target"
REPLAY_KEY = "odo_replay"
START_KEY = "odo_start"  # [N, 3] start pose of an episode
HOME_START_RADIUS_M = 0.5
HOME_START_TURN_RAD = math.radians(45.0)
PREFIX = "odo_"  # prefix of the odometer's parameters
LOSS_METRICS = ("odo_loss", "odo_sum", "odo_inc")
ROLLOUT_METRICS = ("odo_pos_err_m", "odo_yaw_err_deg")
S_ROLLOUT_METRICS = ("odo_home_err_m", "odo_goal_err_m", "odo_heading_err_deg")
SELF_ROLLOUT_METRICS = ("odo_self_pos_err_m", "odo_self_yaw_err_deg")
ENV_PERMUTATION_SALT = 2324


def check(learner, config, teacher, label="ModuleConfig.type ODOMETER", mirror_ok=False) -> None:
    refused = []
    if teacher is not None and learner.teacher_pull:
        refused.append("a teacher")
    if learner.options.gradient_microbatches != 1:
        refused.append("jax_gradient_microbatches > 1")
    replace_mode = getattr(config, "symmetry_replace", None) is not None
    if config.use_symmetry and not (mirror_ok and replace_mode):
        refused.append("symmetry")
    if refused:
        raise ValueError(f"{label} is not built with {', '.join(refused)}")


def side_settings(actor_module) -> dict:
    settings = actor_module.module_config_dict.odometer
    target = str(getattr(settings, "target", "lt"))
    out = {"target": target, "increment_scale": float(settings.increment_scale), "sum_coef": float(settings.sum_coef),
           "increment_coef": float(settings.increment_coef), "position_scale_m": float(getattr(settings, "position_scale_m", 10.0)),
           "integrate": str(getattr(settings, "integrate", "sum")), "start": str(getattr(settings, "start", "home"))}
    if target == "lt":
        if str(getattr(settings, "reference_step", "learned")) == "none":
            # Without a reference step, the target comes from the environment state.
            out["reference_step"] = "none"
            out["columns"] = ()
            if out["integrate"] != "pose":
                raise ValueError("OdometerConfig.reference_step 'none' is the LT pose form with a still anchor: it needs integrate 'pose'")
        else:
            out["columns"] = target_columns(actor_module)
        if out["integrate"] == "pose":
            out["integrate"] = "lt_pose"
    return out


def rollout_metric_names(settings) -> tuple:
    if settings["target"] == "self_pose":
        return SELF_ROLLOUT_METRICS
    return ROLLOUT_METRICS if settings["target"] == "lt" else S_ROLLOUT_METRICS


def yaw_of_wxyz(quat):
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def twist_yaw_of_wxyz(quat):
    return jnp.arctan2(jnp.sin(2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])), jnp.cos(2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])))


def s_target_from(root_xy, yaw, home_xy, goal_xy, course_heading, position_scale_m):
    """Return [N, 6]: the start position, the goal and the course heading in the robot's frame."""
    cos, sin = jnp.cos(yaw), jnp.sin(yaw)

    def in_frame(point):
        d = point - root_xy
        return jnp.stack((cos * d[:, 0] + sin * d[:, 1], -sin * d[:, 0] + cos * d[:, 1]), axis=-1) / float(position_scale_m)

    heading = course_heading - yaw
    return jnp.concatenate((in_frame(home_xy), in_frame(goal_xy), jnp.sin(heading)[:, None], jnp.cos(heading)[:, None]), axis=-1).astype(jnp.float32)


def _s_course(env, state, yaw_of):
    from forget_me_not.environments.jax import commands as commands_module
    from forget_me_not.environments.jax.env import FAR_GOAL_KEY

    internal = state.internal_state
    missing = [key for key in (commands_module.START_POSITION_KEY, FAR_GOAL_KEY, commands_module.CORRIDOR_HEADING_KEY) if key not in internal]
    if missing:
        raise ValueError(f"OdometerConfig.target s_home_goal reads the stepping stones command's {missing} (a stepping stones course with return_walk_radius > 0)")
    d = state.data
    root = d.qpos[:, env.root_pos_slice]
    return (root[:, :2], yaw_of(d.qpos[:, env.root_quat_slice]), internal[commands_module.START_POSITION_KEY][:, :2], internal[FAR_GOAL_KEY][:, :2],
            internal[commands_module.CORRIDOR_HEADING_KEY])


def s_target(env, state, position_scale_m, twist=False):
    root, yaw, home, goal, heading = _s_course(env, state, twist_yaw_of_wxyz if twist else yaw_of_wxyz)
    return s_target_from(root, yaw, home, goal, heading, position_scale_m)


def self_target_from(root_xy, yaw, start_xy, start_yaw, position_scale_m):
    """Return [N, 4]: x, y and sin, cos of the yaw of the robot relative to the episode start."""
    cos, sin = jnp.cos(start_yaw), jnp.sin(start_yaw)
    d = root_xy - start_xy
    turn = yaw - start_yaw
    return jnp.stack(((cos * d[:, 0] + sin * d[:, 1]) / float(position_scale_m), (-sin * d[:, 0] + cos * d[:, 1]) / float(position_scale_m),
                      jnp.sin(turn), jnp.cos(turn)), axis=-1).astype(jnp.float32)


def self_target(env, state, position_scale_m):
    from forget_me_not.environments.jax.observations import ODO_SELF_START_KEY

    internal = state.internal_state
    if ODO_SELF_START_KEY not in internal:
        raise ValueError("OdometerConfig.target self_pose reads the episode's start pose (observations.ODO_SELF_START_KEY): the environment "
                         "writes it at every reset when the actor's odometer has the target")
    d = state.data
    start = internal[ODO_SELF_START_KEY]
    return self_target_from(d.qpos[:, env.root_pos_slice][:, :2], twist_yaw_of_wxyz(d.qpos[:, env.root_quat_slice]), start[:, :2], start[:, 2],
                            position_scale_m)


def anchor_pose_target_from(root_xy, yaw, start_xy, start_yaw):
    return jnp.concatenate((root_xy, yaw[:, None], start_xy, start_yaw[:, None]), axis=-1).astype(jnp.float32)


def anchor_pose_target(env, state):
    from forget_me_not.environments.jax.observations import ODO_SELF_START_KEY

    internal = state.internal_state
    if ODO_SELF_START_KEY not in internal:
        raise ValueError("OdometerConfig.reference_step 'none' reads the episode's start pose (observations.ODO_SELF_START_KEY): the environment "
                         "writes it at every reset when the actor's odometer has the form")
    d = state.data
    start = internal[ODO_SELF_START_KEY]
    return anchor_pose_target_from(d.qpos[:, env.root_pos_slice][:, :2], twist_yaw_of_wxyz(d.qpos[:, env.root_quat_slice]), start[:, :2], start[:, 2])


def s_start_pose(env, state, position_scale_m):
    root, yaw, home, _, heading = _s_course(env, state, twist_yaw_of_wxyz)
    return start_pose_from(root, yaw, home, heading, position_scale_m)


def start_pose_from(root_xy, yaw, home_xy, course_heading, position_scale_m):
    cos, sin = jnp.cos(course_heading), jnp.sin(course_heading)
    d = root_xy - home_xy
    turn = jnp.remainder(yaw - course_heading + math.pi, 2.0 * math.pi) - math.pi
    pose = jnp.stack((cos * d[:, 0] + sin * d[:, 1], -sin * d[:, 0] + cos * d[:, 1]), axis=-1) / float(position_scale_m)
    away = (jnp.sqrt(jnp.sum(jnp.square(d), axis=-1)) > HOME_START_RADIUS_M) | (jnp.abs(turn) > HOME_START_TURN_RAD)
    return jnp.concatenate((pose, turn[:, None]), axis=-1).astype(jnp.float32), away


def pose_step(pose, step):
    """Return the pose [..., 3] (x, y, yaw) after a step [..., 3] given in the robot's frame."""
    cos, sin = jnp.cos(pose[..., 2]), jnp.sin(pose[..., 2])
    x = pose[..., 0] + cos * step[..., 0] - sin * step[..., 1]
    y = pose[..., 1] + sin * step[..., 0] + cos * step[..., 1]
    yaw = jnp.remainder(pose[..., 2] + step[..., 2] + math.pi, 2.0 * math.pi) - math.pi
    return jnp.stack((x, y, yaw), axis=-1)


def pose_estimate(pose, start):
    """Return the target seen from pose [..., 3], where start is the target at the episode start."""
    cos, sin = jnp.cos(pose[..., 2]), jnp.sin(pose[..., 2])
    if len(start) == SELF_WIDTH:
        return jnp.stack((pose[..., 0], pose[..., 1], sin, cos), axis=-1)
    parts = []
    for c0 in (0, 2):
        dx, dy = start[c0] - pose[..., 0], start[c0 + 1] - pose[..., 1]
        parts += [cos * dx + sin * dy, -sin * dx + cos * dy]
    heading = math.atan2(start[4], start[5]) - pose[..., 2]
    return jnp.stack((*parts, jnp.sin(heading), jnp.cos(heading)), axis=-1)


def pose_motion(target):
    """Return the robot's motion [steps - 1, ..., 3] of each step in its frame before the step."""
    if target.shape[-1] == SELF_WIDTH:
        yaw = jnp.arctan2(target[..., 2], target[..., 3])
        dyaw = jnp.remainder(yaw[1:] - yaw[:-1] + math.pi, 2.0 * math.pi) - math.pi
        d = target[1:, ..., 0:2] - target[:-1, ..., 0:2]
        cos, sin = jnp.cos(yaw[:-1]), jnp.sin(yaw[:-1])
        return jnp.stack((cos * d[..., 0] + sin * d[..., 1], -sin * d[..., 0] + cos * d[..., 1], dyaw), axis=-1)
    # The start position does not move, so its change in the robot's frame gives the robot's motion.
    h0, h1 = S_HEADING_COLUMNS
    heading = jnp.arctan2(target[..., h0], target[..., h0 + 1])
    dyaw = heading[:-1] - heading[1:]
    dyaw = jnp.remainder(dyaw + math.pi, 2.0 * math.pi) - math.pi
    home_before, home_after = target[:-1, ..., 0:2], target[1:, ..., 0:2]
    cos, sin = jnp.cos(dyaw), jnp.sin(dyaw)
    rotated = jnp.stack((cos * home_after[..., 0] - sin * home_after[..., 1], sin * home_after[..., 0] + cos * home_after[..., 1]), axis=-1)
    return jnp.concatenate((home_before - rotated, dyaw[..., None]), axis=-1)


def pose_losses(increments, estimate, target, dones, increment_scale):
    columns = jnp.asarray(SELF_SUM_COLUMNS if target.shape[-1] == SELF_WIDTH else POSE_SUM_COLUMNS)
    sum_loss = jnp.mean(jnp.square(estimate[..., columns] - target[..., columns]))
    valid = (~dones[:-1]).astype(jnp.float32)[..., None]
    error = (increments[1:] - pose_motion(target)) / float(increment_scale)
    increment_loss = jnp.sum(valid * jnp.square(error)) / jnp.maximum(jnp.sum(valid) * error.shape[-1], 1.0)
    return sum_loss, increment_loss


def pose_from_target(target):
    if target.shape[-1] == SELF_WIDTH:
        return jnp.stack((target[..., 0], target[..., 1], jnp.arctan2(target[..., 2], target[..., 3])), axis=-1)
    h0, _ = S_HEADING_COLUMNS
    yaw = -jnp.arctan2(target[..., h0], target[..., h0 + 1])
    cos, sin = jnp.cos(yaw), jnp.sin(yaw)
    hx, hy = target[..., 0], target[..., 1]
    return jnp.stack((-(cos * hx - sin * hy), -(sin * hx + cos * hy), yaw), axis=-1)


def segment_anchored_estimate(increments, estimate, target, dones, carried, start):
    """Integrate episodes that began before the segment again from the true pose at its start."""
    first_try = jnp.cumsum(jnp.concatenate((jnp.zeros((1,) + dones.shape[1:]), dones[:-1].astype(jnp.float32)), axis=0), axis=0) == 0
    pose0 = pose_from_target(target[0])

    def step(pose, increment):
        moved = pose_step(pose, increment)
        return moved, moved

    _, poses = jax.lax.scan(step, pose0, increments[1:])
    anchored = pose_estimate(jnp.concatenate((pose0[None], poses), axis=0), start)
    return jnp.where((carried[None, :] & first_try)[..., None], anchored.astype(estimate.dtype), estimate)


def side_target(settings, env, state, critic_obs):
    if settings["target"] == "lt":
        if settings.get("integrate", "sum") == "lt_pose":
            if settings.get("reference_step") == "none":
                return anchor_pose_target(env, state)
            return lt_pose_target(env, state, cut(critic_obs, settings["columns"]))
        return cut(critic_obs, settings["columns"])
    if settings["target"] == "self_pose":
        return self_target(env, state, settings["position_scale_m"])
    if settings.get("integrate", "sum") == "pose":
        return s_target(env, state, settings["position_scale_m"], twist=True)
    return s_target(env, state, settings["position_scale_m"])


def side_rollout_errors(settings, estimate, target):
    if settings["target"] == "lt":
        return actor_rollout_errors(settings, estimate, target)
    scale = settings["position_scale_m"]
    if settings["target"] == "self_pose":
        position = scale * jnp.mean(jnp.linalg.norm(estimate[..., 0:2] - target[..., 0:2], axis=-1))
        difference = jnp.arctan2(estimate[..., 2], estimate[..., 3]) - jnp.arctan2(target[..., 2], target[..., 3])
        difference = jnp.remainder(difference + math.pi, 2 * math.pi) - math.pi
        return position, jnp.mean(jnp.abs(difference)) * (180.0 / math.pi)
    home = scale * jnp.mean(jnp.linalg.norm(estimate[..., slice(*S_HOME_COLUMNS)] - target[..., slice(*S_HOME_COLUMNS)], axis=-1))
    goal = scale * jnp.mean(jnp.linalg.norm(estimate[..., slice(*S_GOAL_COLUMNS)] - target[..., slice(*S_GOAL_COLUMNS)], axis=-1))
    h0, h1 = S_HEADING_COLUMNS
    difference = jnp.arctan2(estimate[..., h0], estimate[..., h0 + 1]) - jnp.arctan2(target[..., h0], target[..., h0 + 1])
    difference = jnp.remainder(difference + math.pi, 2 * math.pi) - math.pi
    return home, goal, jnp.mean(jnp.abs(difference)) * (180.0 / math.pi)


def target_columns(actor_module) -> tuple:
    columns = getattr(actor_module, "odometer_target_columns", None)
    if columns is None:
        raise ValueError("ModuleConfig.type ODOMETER needs its target's columns in the critic (actor_module.odometer_target_columns, set by PPO.setup)")
    columns = tuple((int(start), int(width)) for start, width in columns)
    width = int(actor_module.odometer_width)
    if sum(width for _, width in columns) != width:
        raise ValueError(f"the odometer's target columns {columns} are not {width} wide")
    return columns


def cut(critic_obs, columns):
    return jnp.concatenate([critic_obs[..., start : start + width] for start, width in columns], axis=-1).astype(jnp.float32)


def losses(increments, estimate, target, dones, increment_scale):
    sum_loss = jnp.mean(jnp.square(estimate - target))
    valid = (~dones[:-1]).astype(jnp.float32)[..., None]
    error = (increments[1:] - (target[1:] - target[:-1])) / float(increment_scale)
    increment_loss = jnp.sum(valid * jnp.square(error)) / jnp.maximum(jnp.sum(valid) * error.shape[-1], 1.0)
    return sum_loss, increment_loss


def heading(rot6d):
    """Return the yaw (rad) of a row-major rot6d [..., 6]."""
    return jnp.arctan2(rot6d[..., 2], rot6d[..., 0])


def rollout_errors(estimate, target):
    p0, p1 = PLANAR_COLUMNS
    r0, r1 = ROT6D_COLUMNS
    position = jnp.mean(jnp.linalg.norm(estimate[..., p0:p1] - target[..., p0:p1], axis=-1))
    difference = heading(estimate[..., r0:r1]) - heading(target[..., r0:r1])
    difference = jnp.remainder(difference + math.pi, 2 * math.pi) - math.pi
    return position, jnp.mean(jnp.abs(difference)) * (180.0 / math.pi)


def env_indices(key, epoch_index, envs, minibatches):
    return jax.random.permutation(jax.random.fold_in(jax.random.fold_in(key, epoch_index), ENV_PERMUTATION_SALT), envs).reshape(minibatches, -1)


def split_network(tree):
    return ({name: value for name, value in tree.items() if not name.startswith(PREFIX)},
            {name: value for name, value in tree.items() if name.startswith(PREFIX)})


LT_POSE_TARGET_WIDTH = 6  # robot x, y, yaw, then the reference's


def twist_yaw_of_xyzw(quat):
    angle = 2.0 * jnp.arctan2(quat[..., 2], quat[..., 3])
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def wrap_near(angle):
    """Wrap an angle that is at most one turn outside of [-pi, pi) into this range."""
    turn = 2.0 * math.pi
    return jnp.where(angle >= math.pi, angle - turn, jnp.where(angle < -math.pi, angle + turn, angle))


def se2_compose(a, b):
    """Return the planar pose [..., 3] of b applied after a, where b is given in the frame of a."""
    cos, sin = jnp.cos(a[..., 2]), jnp.sin(a[..., 2])
    return jnp.stack((a[..., 0] + cos * b[..., 0] - sin * b[..., 1], a[..., 1] + sin * b[..., 0] + cos * b[..., 1], wrap_near(a[..., 2] + b[..., 2])), axis=-1)


def se2_inverse(pose):
    cos, sin = jnp.cos(pose[..., 2]), jnp.sin(pose[..., 2])
    return jnp.stack((-(cos * pose[..., 0] + sin * pose[..., 1]), sin * pose[..., 0] - cos * pose[..., 1], wrap_near(-pose[..., 2])), axis=-1)


def lt_pose_move(pose, steps):
    """Return the reference's pose in the robot's frame after the steps [..., 6] of both."""
    return se2_compose(se2_inverse(steps[..., :3]), se2_compose(pose, steps[..., 3:]))


def lt_pose_estimate(pose):
    """Return the 9 values that the policy reads: x, y, 0 and the rot6d of the yaw of the pose."""
    cos, sin = jnp.cos(pose[..., 2]), jnp.sin(pose[..., 2])
    zero = jnp.zeros_like(cos)
    return jnp.stack((pose[..., 0], pose[..., 1], zero, cos, -sin, sin, cos, zero, zero), axis=-1)


def lt_relative_pose(target):
    return se2_compose(se2_inverse(target[..., :3]), target[..., 3:])


def lt_own_steps(target):
    def own(pose):
        return se2_compose(se2_inverse(pose[:-1]), pose[1:])

    return jnp.concatenate((own(target[..., :3]), own(target[..., 3:])), axis=-1)


def lt_pose_target(env, state, relative):
    if not hasattr(env, "robot_ref_pose"):
        raise ValueError("OdometerConfig.integrate 'pose' (target 'lt') reads the robot torso's pose from a JAX tracking environment (robot_ref_pose)")
    robot_pos, robot_quat = env.robot_ref_pose(state.data)
    target = torso_planar_poses_from_relative(robot_pos, robot_quat, relative)
    # Subtract the offset of the reward target to get the raw position of the reference.
    shift = env.odometer_target_shift(state.internal_state) if hasattr(env, "odometer_target_shift") else None
    return target if shift is None else target.at[:, 3:5].add(-jnp.asarray(shift, target.dtype))


def rot6d_matrix(rot6d):
    a = jnp.stack((rot6d[..., 0], rot6d[..., 2], rot6d[..., 4]), axis=-1)
    b = jnp.stack((rot6d[..., 1], rot6d[..., 3], rot6d[..., 5]), axis=-1)
    a = a / jnp.maximum(jnp.linalg.norm(a, axis=-1, keepdims=True), 1e-8)
    b = b - jnp.sum(a * b, axis=-1, keepdims=True) * a
    b = b / jnp.maximum(jnp.linalg.norm(b, axis=-1, keepdims=True), 1e-8)
    return jnp.stack((a, b, jnp.cross(a, b)), axis=-1)


def quat_xyzw_matrix(quat):
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return jnp.stack((jnp.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), axis=-1),
                      jnp.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), axis=-1),
                      jnp.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1)), axis=-2)


def twist_yaw_of_matrix(mat):
    angle = 2.0 * jnp.arctan2(mat[..., 1, 0] - mat[..., 0, 1], 1.0 + mat[..., 0, 0] + mat[..., 1, 1] + mat[..., 2, 2])
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def torso_planar_poses_from_relative(robot_pos, robot_quat, relative):
    """Return x, y, yaw of the robot and the reference. relative [N, 9] is in the robot's frame."""
    rotation = quat_xyzw_matrix(robot_quat)
    reference_pos = robot_pos + jnp.einsum("nij,nj->ni", rotation, relative[:, :3])
    reference_yaw = twist_yaw_of_matrix(jnp.einsum("nij,njk->nik", rotation, rot6d_matrix(relative[:, 3:9])))
    return jnp.concatenate((robot_pos[:, :2], twist_yaw_of_xyzw(robot_quat)[:, None], reference_pos[:, :2], reference_yaw[:, None]), axis=-1).astype(jnp.float32)


def torso_planar_poses_from(robot_pos, robot_quat, reference_pos, reference_quat):
    return jnp.concatenate((robot_pos[:, :2], twist_yaw_of_xyzw(robot_quat)[:, None], reference_pos[:, :2], twist_yaw_of_xyzw(reference_quat)[:, None]),
                           axis=-1).astype(jnp.float32)


def lt_pose_losses(increments, estimate, target, dones, increment_scale):
    columns = jnp.asarray(LT_POSE_SUM_COLUMNS)
    truth = lt_pose_estimate(lt_relative_pose(target))
    sum_loss = jnp.mean(jnp.square(estimate[..., columns] - truth[..., columns]))
    valid = (~dones[:-1]).astype(jnp.float32)[..., None]
    error = (increments[1:] - lt_own_steps(target)) / float(increment_scale)
    increment_loss = jnp.sum(valid * jnp.square(error)) / jnp.maximum(jnp.sum(valid) * error.shape[-1], 1.0)
    return sum_loss, increment_loss


def lt_composed_poses(pose0, steps):
    robot = jax.lax.associative_scan(se2_compose, steps[..., :3], axis=0)
    reference = jax.lax.associative_scan(se2_compose, steps[..., 3:], axis=0)
    return se2_compose(se2_inverse(robot), se2_compose(jnp.broadcast_to(pose0, reference.shape), reference))


def lt_segment_anchored_estimate(increments, estimate, target, dones, carried):
    first_try = jnp.cumsum(jnp.concatenate((jnp.zeros((1,) + dones.shape[1:]), dones[:-1].astype(jnp.float32)), axis=0), axis=0) == 0
    pose0 = lt_relative_pose(target[0])
    from forget_me_not.algorithms.ppo import speed_switches

    if speed_switches.on("HOLOSOMA_POSE_ASSOCIATIVE"):
        poses = lt_composed_poses(pose0, increments[1:])
    else:
        def step(pose, increment):
            moved = lt_pose_move(pose, increment)
            return moved, moved

        _, poses = jax.lax.scan(step, pose0, increments[1:])
    anchored = lt_pose_estimate(jnp.concatenate((pose0[None], poses), axis=0))
    return jnp.where((carried[None, :] & first_try)[..., None], anchored.astype(estimate.dtype), estimate)


def actor_rollout_errors(settings, estimate, target):
    if settings.get("integrate", "sum") == "lt_pose":
        return rollout_errors(estimate, lt_pose_estimate(lt_relative_pose(target)))
    return rollout_errors(estimate, target)


REANCHOR_POS_SCALE_M = 0.25
REANCHOR_YAW_SCALE_DEG = 5.0


def reanchor_target(target, estimate):
    """Return the error [..., 3] of the learned odometer's estimate in units of the scales above."""
    true = lt_relative_pose(jnp.asarray(target, jnp.float32))
    estimate = jnp.asarray(estimate, jnp.float32)
    yaw = wrap_near(true[..., 2] - heading(estimate[..., 3:9]))
    out = jnp.stack(((true[..., 0] - estimate[..., 0]) / REANCHOR_POS_SCALE_M, (true[..., 1] - estimate[..., 1]) / REANCHOR_POS_SCALE_M,
                     yaw / math.radians(REANCHOR_YAW_SCALE_DEG)), axis=-1)
    return jax.lax.stop_gradient(out)


def gyro_yaw_parts(rate, gravity, waist, dt):
    """Return (yaw step of the pelvis, yaw of the torso relative to the pelvis), both in rad.
    rate: [..., 3] pelvis gyro (rad/s), gravity: [..., 3] gravity direction in the pelvis frame,
    waist: [..., 3] yaw, roll and pitch of the waist joints (rad), dt: control step (s)."""
    ux, uy, uz = -gravity[..., 0], -gravity[..., 1], -gravity[..., 2]
    norm = jnp.maximum(jnp.sqrt(jnp.square(1.0 + uz) + jnp.square(ux) + jnp.square(uy)), 1e-6)
    sw, sx, sy = (1.0 + uz) / norm, uy / norm, -ux / norm
    px, py, pz = -rate[..., 0] * dt, -rate[..., 1] * dt, -rate[..., 2] * dt
    angle = jnp.sqrt(jnp.square(px) + jnp.square(py) + jnp.square(pz))
    k = jnp.where(angle < 1e-4, 0.5 - jnp.square(angle) / 48.0, jnp.sin(0.5 * angle) / jnp.maximum(angle, 1e-4))
    ew, ex, ey, ez = jnp.cos(0.5 * angle), k * px, k * py, k * pz
    step = -2.0 * jnp.arctan2(sw * ez + sx * ey - sy * ex, sw * ew - sx * ex - sy * ey)
    cz, sz = jnp.cos(0.5 * waist[..., 0]), jnp.sin(0.5 * waist[..., 0])
    cx, sr = jnp.cos(0.5 * waist[..., 1]), jnp.sin(0.5 * waist[..., 1])
    cy, sp = jnp.cos(0.5 * waist[..., 2]), jnp.sin(0.5 * waist[..., 2])
    aw, ax, ay, az = cz * cx, cz * sr, sz * sr, sz * cx
    ww, wx, wy, wz = aw * cy - ay * sp, ax * cy - az * sp, aw * sp + ay * cy, az * cy + ax * sp
    return step, 2.0 * jnp.arctan2(sw * wz + sx * wy - sy * wx, sw * ww - sx * wx - sy * wy)
