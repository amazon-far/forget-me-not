"""Planar displacement (x, y, yaw) of the robot per time step, from the stance leg's kinematics."""

from __future__ import annotations

import dataclasses
from typing import Dict, Any, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import foothold as foothold_module
from forget_me_not.environments.jax.tracking import fk_frames

TERM = "leg_kinematics_step"
WIDTH = 3  # x, y, yaw
STATE_KEY = "leg_kin_prev"
# The observation term belongs to GROUP. COPY_GROUPS may hold a copy of the actor's value.
GROUP = "actor_obs"
COPY_GROUPS = ("critic_obs",)
# Observation terms that can give the yaw step. The first one found in the group is used.
GYRO_TERMS = ("base_ang_vel_step_mean", "base_ang_vel")
HYSTERESIS_M = 0.0
MIRROR_SIGNS = (1.0, -1.0, -1.0)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
# Sole corners in the foot frame, shape [4, 3]
SOLE_POINTS = np.asarray(foothold_module.SOLE_OUTLINE[2:6], dtype=np.float32)


@dataclasses.dataclass(frozen=True, eq=False)
class LegKin:
    fk: fk_frames.FKModel  # left foot, right foot, body
    points: np.ndarray
    hysteresis: float


def build(mj_model: Any, dof_qpos_addrs: Sequence[int], body: str | int | None = None, feet: Sequence[str] = FEET, points: Any = None,
          hysteresis: float = HYSTERESIS_M) -> LegKin:
    """Build the kinematics. With body None the step is that of the robot's root body."""
    import mujoco

    def body_id(name: str) -> int:
        for prefix in ("", "robot_"):
            found = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, prefix + name)
            if found != -1:
                return int(found)
        raise ValueError(f"leg_kin: the model has no body {name!r}")

    if len(feet) != 2:
        raise ValueError("leg_kin: two feet (left, right)")
    foot_ids = [body_id(name) for name in feet]
    if body is None:
        target = foot_ids[0]
        while not (mj_model.body_jntnum[target] == 1 and mj_model.jnt_type[mj_model.body_jntadr[target]] == mujoco.mjtJoint.mjJNT_FREE):
            target = int(mj_model.body_parentid[target])
            if target <= 0:
                raise ValueError("leg_kin: the feet have no free-joint root")
    else:
        target = int(body) if isinstance(body, (int, np.integer)) else body_id(body)
    if float(hysteresis) < 0.0:
        raise ValueError(f"leg_kin: hysteresis must be >= 0, got {hysteresis}")
    sole = SOLE_POINTS if points is None else np.asarray(points, dtype=np.float32).reshape(-1, 3)
    return LegKin(fk=fk_frames.FKModel.from_model(mj_model, [*foot_ids, target], list(dof_qpos_addrs)), points=sole, hysteresis=float(hysteresis))


def state_width(kin: LegKin) -> int:
    return 2 * int(kin.points.shape[0]) * 3 + 4


def wrap(angle: jax.Array) -> jax.Array:
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def swing_xyzw(gravity: jax.Array) -> jax.Array:
    """Return the shortest rotation that levels the root frame, as a quaternion (x, y, z, w)."""
    gravity = jnp.asarray(gravity, jnp.float32)
    up = -gravity / jnp.maximum(jnp.sqrt(jnp.sum(gravity * gravity, axis=-1, keepdims=True)), 1e-6)
    w, x, y = 1.0 + up[..., 2], up[..., 1], -up[..., 0]
    norm = jnp.maximum(jnp.sqrt(w * w + x * x + y * y), 1e-6)
    return jnp.stack([x / norm, y / norm, jnp.zeros_like(w), w / norm], axis=-1)


def _rotate_xyzw(quat: jax.Array, vec: jax.Array) -> jax.Array:
    return foothold_module.rotate_wxyz(quat[..., jnp.array([3, 0, 1, 2])], vec)


def measure(kin: LegKin, joints: jax.Array, gravity: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Sole points [N, 2, P, 3], foot headings [N, 2], body twist [N] in the levelled root frame."""
    joints = jnp.asarray(joints, jnp.float32)
    pos, quat = fk_frames.forward_kinematics(kin.fk, jnp.zeros(joints.shape[:-1] + (3,), jnp.float32), swing_xyzw(gravity), joints)
    feet_pos, feet_quat, body_pos, body_quat = pos[:, :2], quat[:, :2], pos[:, 2], quat[:, 2]
    local = jnp.broadcast_to(jnp.asarray(kin.points)[None, None], feet_pos.shape[:2] + kin.points.shape)
    points = feet_pos[:, :, None, :] + _rotate_xyzw(feet_quat[:, :, None, :], local) - body_pos[:, None, None, :]
    x, y, z, w = (feet_quat[..., i] for i in range(4))
    heading = jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    twist = wrap(2.0 * jnp.arctan2(body_quat[..., 2], body_quat[..., 3]))
    return points, heading, twist


def lower_foot(points: jax.Array) -> jax.Array:
    low = jnp.min(points[..., 2], axis=-1)
    return (low[:, 1] < low[:, 0]).astype(jnp.float32)


def stance_update(kin: LegKin, stance: jax.Array, points: jax.Array) -> jax.Array:
    low = jnp.min(points[..., 2], axis=-1)
    gap = low[:, 1] - low[:, 0]  # > 0 where the left sole is lower
    to_right = (stance < 0.5) & (gap < -kin.hysteresis)
    to_left = (stance > 0.5) & (gap > kin.hysteresis)
    return jnp.where(to_right, 1.0, jnp.where(to_left, 0.0, stance)).astype(jnp.float32)


def _rot2(vec: jax.Array, angle: jax.Array) -> jax.Array:
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    return jnp.stack([cos * vec[..., 0] - sin * vec[..., 1], sin * vec[..., 0] + cos * vec[..., 1]], axis=-1)


def step(before: Tuple[jax.Array, jax.Array, jax.Array], after: Tuple[jax.Array, jax.Array, jax.Array], stance: jax.Array,
         yaw_step: jax.Array | None = None) -> jax.Array:
    """Return the body's planar step (x, y in m, yaw in rad) in its yaw frame before the step."""
    points0, heading0, twist0 = before
    points1, heading1, twist1 = after
    foot = stance.astype(jnp.int32)
    foot0 = jnp.take_along_axis(points0, foot[:, None, None, None], axis=1)[:, 0]
    foot1 = jnp.take_along_axis(points1, foot[:, None, None, None], axis=1)[:, 0]
    corner = jnp.argmin(foot0[..., 2], axis=-1)
    anchor0 = jnp.take_along_axis(foot0, corner[:, None, None], axis=1)[:, 0, :2]
    anchor1 = jnp.take_along_axis(foot1, corner[:, None, None], axis=1)[:, 0, :2]
    if yaw_step is None:
        yaw = -wrap(jnp.take_along_axis(heading1, foot[:, None], axis=1)[:, 0] - jnp.take_along_axis(heading0, foot[:, None], axis=1)[:, 0])
    else:
        yaw = jnp.asarray(yaw_step, jnp.float32)
    moved = _rot2(anchor0 - _rot2(anchor1, yaw), -twist0)
    return jnp.concatenate([moved, wrap(yaw + twist1 - twist0)[:, None]], axis=-1).astype(jnp.float32)


def pack(reading: Tuple[jax.Array, jax.Array, jax.Array], stance: jax.Array) -> jax.Array:
    points, heading, twist = reading
    return jnp.concatenate([points.reshape(points.shape[0], -1), heading, twist[:, None], stance[:, None]], axis=-1).astype(jnp.float32)


def unpack(kin: LegKin, state: jax.Array) -> Tuple[Tuple[jax.Array, jax.Array, jax.Array], jax.Array]:
    count = int(kin.points.shape[0])
    split = 2 * count * 3
    return (state[:, :split].reshape(state.shape[0], 2, count, 3), state[:, split : split + 2], state[:, split + 2]), state[:, split + 3]


def initial(kin: LegKin, joints: jax.Array, gravity: jax.Array) -> jax.Array:
    reading = measure(kin, joints, gravity)
    return pack(reading, lower_foot(reading[0]))


def observe(kin: LegKin, state: jax.Array, joints: jax.Array, gravity: jax.Array, yaw_step: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
    before, stance = unpack(kin, state)
    after = measure(kin, joints, gravity)
    return step(before, after, stance, yaw_step), pack(after, stance_update(kin, stance, after[0]))


@dataclasses.dataclass(frozen=True)
class Columns:
    # First column and scale of each input in the group's observation row
    joints: int
    joints_scale: float
    gravity: int
    gravity_scale: float
    gyro: int
    gyro_scale: float
    term: int
    dofs: int


def columns(terms: Sequence[Tuple[str, int, float]]) -> Columns:
    at, found = 0, {}
    for name, width, scale in terms:
        found[str(name)] = (at, int(width), float(scale))
        at += int(width)
    gyro = next((name for name in GYRO_TERMS if name in found), None)
    missing = [name for name in (TERM, "dof_pos", "projected_gravity") if name not in found]
    if missing or gyro is None:
        raise ValueError(f"{TERM}: the group needs dof_pos, projected_gravity, a gyro term {GYRO_TERMS} and {TERM}; missing {missing or GYRO_TERMS}")
    if found[TERM][1] != WIDTH or found["projected_gravity"][1] != 3 or found[gyro][1] != 3 or min(found[n][2] for n in ("dof_pos", "projected_gravity", gyro)) <= 0.0:
        raise ValueError(f"{TERM}: the term, the gravity and the gyro are 3 wide with scales > 0, found {found}")
    return Columns(joints=found["dof_pos"][0], joints_scale=found["dof_pos"][2], gravity=found["projected_gravity"][0],
                   gravity_scale=found["projected_gravity"][2], gyro=found[gyro][0], gyro_scale=found[gyro][2], term=found[TERM][0], dofs=found["dof_pos"][1])


def fill(kin: LegKin, cols: Columns, row: jax.Array, state: jax.Array, start: jax.Array, default_joints: jax.Array, dt: float) -> Tuple[jax.Array, jax.Array]:
    """Compute the term from the readings in the observation row and write it into the row."""
    from forget_me_not.algorithms.ppo import odometer as odometer_module  # noqa: PLC0415

    shown = row.astype(jnp.float32)
    joints = shown[:, cols.joints : cols.joints + cols.dofs] / cols.joints_scale + jnp.asarray(default_joints, jnp.float32)
    gravity = shown[:, cols.gravity : cols.gravity + 3] / cols.gravity_scale
    rate = shown[:, cols.gyro : cols.gyro + 3] / cols.gyro_scale
    yaw_step = odometer_module.gyro_yaw_parts(rate, gravity, jnp.zeros_like(rate), float(dt))[0]
    reading = measure(kin, joints, gravity)
    before, stance = unpack(kin, state.astype(jnp.float32))
    first = jnp.asarray(start, bool)[:, None]
    term = jnp.where(first, 0.0, step(before, reading, stance, yaw_step))
    carried = jnp.where(first, pack(reading, lower_foot(reading[0])), pack(reading, stance_update(kin, stance, reading[0])))
    return row.at[:, cols.term : cols.term + WIDTH].set(term.astype(row.dtype)), carried


def group_role(group_name: str, actor_holds: bool, name: str = TERM) -> str:
    if group_name == GROUP:
        return "own"
    if group_name in COPY_GROUPS and actor_holds:
        return "copy"
    raise ValueError(f"{name}: an own-body reading of {GROUP} (the odometer's input), not of {group_name!r}")


def term_offset(terms: Sequence[Tuple[str, int]]) -> int:
    at = 0
    for name, width in terms:
        if str(name) == TERM:
            if int(width) != WIDTH:
                raise ValueError(f"{TERM}: {WIDTH} wide, found {width}")
            return at
        at += int(width)
    raise ValueError(f"{TERM}: the group does not hold the term")


def copy_term(rows: Dict[str, jax.Array], source_at: int, targets: Dict[str, int]) -> Dict[str, jax.Array]:
    term = rows[GROUP][:, source_at : source_at + WIDTH]
    out = dict(rows)
    for name, at in targets.items():
        out[name] = out[name].at[:, at : at + WIDTH].set(term.astype(out[name].dtype))
    return out
