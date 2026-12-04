from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

ATTACHED_KEY = "carry_box_attached"
GROUND_KEY = "carry_box_ground"
GROUND_YAW_KEY = "carry_box_ground_yaw"
STATE_KEYS = (ATTACHED_KEY, GROUND_KEY, GROUND_YAW_KEY)
HALF_KEY = "carry_box_half"

OBJECT_PARAM = "carry_box"  # name of the box in scene.rigid_objects, turns the box on
OFFSET_PARAM = "carry_box_offset"  # [x, y, z] in the torso frame (m)
GROUND_OFFSET_PARAM = "carry_box_ground_offset"  # m beyond the goal along the corridor
RADIUS_PARAM = "carry_box_pickup_radius"  # m, root xy to box xy
TORSO_PARAM = "carry_box_torso"
SIZE_PARAM = "carry_box_size_scale_range"  # [low, high] scale factor per dimension

PARK_DEPTH = 100.0  # m below the start platform


def is_carry_box(config: Any) -> bool:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    return term is not None and bool((term.params or {}).get(OBJECT_PARAM))


def _quat_mul(a: jax.Array, b: jax.Array) -> jax.Array:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def rotate(quat: jax.Array, vec: jax.Array) -> jax.Array:
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    vx, vy, vz = vec[..., 0], vec[..., 1], vec[..., 2]
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return jnp.stack([vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)], axis=-1)


def yaw_quat(yaw: jax.Array) -> jax.Array:
    zeros = jnp.zeros_like(yaw)
    return jnp.stack([jnp.cos(0.5 * yaw), zeros, zeros, jnp.sin(0.5 * yaw)], axis=-1)


@dataclasses.dataclass(frozen=True)
class CarryBoxSpec:
    """Box that waits on the second platform until the robot is near, then rides on its torso."""

    object_name: str
    body: int
    geom: int
    qpos_address: int
    qvel_address: int
    torso_body: int
    half_size: Tuple[float, float, float]
    carry_offset: Tuple[float, float, float]
    ground_offset: float
    pickup_radius: float
    torso_from_root: Tuple[float, float, float]  # root frame, default pose (m)
    ground_height: float = 0.0
    size_scale_range: Tuple[float, float] | None = None

    @classmethod
    def from_params(cls, params: Mapping[str, Any], mj_model: mujoco.MjModel, default_joint_angles: Mapping[str, float] | None = None) -> "CarryBoxSpec":
        name = str(params[OBJECT_PARAM])
        body = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{name}_baseLink")
        if body < 0:
            raise ValueError(f"carry_box: no body '{name}_baseLink' in the model; add scene.rigid_objects['{name}'] (the box asset)")
        joint = int(mj_model.body_jntadr[body])
        if joint < 0 or int(mj_model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError(f"carry_box: '{name}' must be a free body (scene.rigid_objects, fixed: false)")
        geoms = [g for g in range(mj_model.ngeom) if int(mj_model.geom_bodyid[g]) == body]
        if len(geoms) != 1 or int(mj_model.geom_type[geoms[0]]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            raise ValueError(f"carry_box: '{name}' must have exactly one box geom, has {len(geoms)}")
        geom = geoms[0]
        if int(mj_model.geom_contype[geom]) or int(mj_model.geom_conaffinity[geom]):
            raise ValueError("carry_box: the box must not collide (contype / conaffinity 0): it is held kinematically")
        torso_name = str(params.get(TORSO_PARAM, "torso_link"))
        torso = next((b for b in range(mj_model.nbody) if (mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, b) or "").endswith(torso_name)), -1)
        if torso < 0:
            raise ValueError(f"carry_box: no robot body ending in '{torso_name}'")
        half_size = tuple(float(v) for v in mj_model.geom_size[geom])
        offset = tuple(float(v) for v in params[OFFSET_PARAM])
        ground_offset = float(params.get(GROUND_OFFSET_PARAM, 0.45))
        radius = float(params.get(RADIUS_PARAM, 0.65))
        scale = params.get(SIZE_PARAM)
        if scale is not None:
            scale = tuple(float(v) for v in scale)
            if len(scale) != 2 or not 0.0 < scale[0] <= scale[1]:
                raise ValueError(f"{SIZE_PARAM} must be [low, high] with 0 < low <= high, got {scale}")
        return cls(
            object_name=name, body=int(body), geom=int(geom), qpos_address=int(mj_model.jnt_qposadr[joint]),
            qvel_address=int(mj_model.jnt_dofadr[joint]), torso_body=int(torso), half_size=half_size, carry_offset=offset,
            ground_offset=ground_offset, pickup_radius=radius, torso_from_root=_torso_from_root(mj_model, torso, default_joint_angles),
            size_scale_range=scale,
        )

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel) -> "CarryBoxSpec":
        params = config.command.setup_terms["locomotion_command"].params or {}
        spec = cls.from_params(params, mj_model, dict(config.robot.init_state.default_joint_angles))
        tolerance = float(params.get("goal_tolerance", 0.0))
        if spec.pickup_radius < spec.ground_offset + tolerance:
            raise ValueError(f"carry_box: a pickup radius of {spec.pickup_radius} m does not cover the goal's tolerance "
                             f"({spec.ground_offset} + {tolerance} m): a robot could reach the goal without the box")
        return spec

    def draw_size(self, key: jax.Array, num_envs: int) -> jax.Array:
        base = jnp.broadcast_to(jnp.asarray(self.half_size, dtype=jnp.float32), (num_envs, 3))
        if self.size_scale_range is None:
            return base
        low, high = self.size_scale_range
        return base * jax.random.uniform(key, (num_envs, 3), minval=low, maxval=high)

    def carry_offset_for(self, half: jax.Array) -> jax.Array:
        """Return the offset [N, 3] that keeps the back face and bottom of a scaled box in place."""
        base = jnp.asarray(self.half_size, dtype=half.dtype)
        offset = jnp.asarray(self.carry_offset, dtype=half.dtype)
        change = half - base
        return jnp.stack([offset[0] + change[:, 0], jnp.broadcast_to(offset[1], change[:, 1].shape), offset[2] + change[:, 2]], axis=-1)

    def half_sizes(self, internal_state: Mapping[str, Any], num_envs: int) -> jax.Array:
        if HALF_KEY in internal_state:
            return internal_state[HALF_KEY]
        return jnp.broadcast_to(jnp.asarray(self.half_size, dtype=jnp.float32), (num_envs, 3))

    def ground_pose(self, goal_position: jax.Array, heading: jax.Array, ground_z: jax.Array | None = None,
                    half: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        x = goal_position[:, 0] + self.ground_offset * jnp.cos(heading)
        y = goal_position[:, 1] + self.ground_offset * jnp.sin(heading)
        if half is None:
            z = jnp.full_like(x, self.ground_height + self.half_size[2]) if ground_z is None else ground_z + self.half_size[2]
        else:
            z = (jnp.full_like(x, self.ground_height) if ground_z is None else ground_z) + half[:, 2]
        return jnp.stack([x, y, z], axis=-1), heading

    def carry_pose(self, torso_pos: jax.Array, torso_quat: jax.Array, offset: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        if offset is None:
            offset = jnp.broadcast_to(jnp.asarray(self.carry_offset, dtype=torso_pos.dtype), torso_pos.shape)
        return torso_pos + rotate(torso_quat, offset), torso_quat

    def reset_carry_pose(self, root_pos: jax.Array, root_quat_wxyz: jax.Array, offset: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        """Return the carry pose from the root pose. It places the torso as in the default pose."""
        torso = root_pos + rotate(root_quat_wxyz, jnp.broadcast_to(jnp.asarray(self.torso_from_root, dtype=root_pos.dtype), root_pos.shape))
        return self.carry_pose(torso, root_quat_wxyz, offset)

    def picked_up(self, root_xy: jax.Array, box_xy: jax.Array) -> jax.Array:
        delta = root_xy - box_xy
        return jnp.sum(delta * delta, axis=-1) <= self.pickup_radius * self.pickup_radius

    def initial_state(self, num_envs: int) -> Dict[str, jax.Array]:
        state = {
            ATTACHED_KEY: jnp.zeros((num_envs,), dtype=bool),
            GROUND_KEY: jnp.zeros((num_envs, 3)),
            GROUND_YAW_KEY: jnp.zeros((num_envs,)),
        }
        if self.size_scale_range is not None:
            state[HALF_KEY] = jnp.broadcast_to(jnp.asarray(self.half_size, dtype=jnp.float32), (num_envs, 3))
        return state

    def reset(self, goal_position: jax.Array, heading: jax.Array, attached: jax.Array, root_pos: jax.Array,
              root_quat_wxyz: jax.Array, ground_z: jax.Array | None = None, half_size: jax.Array | None = None,
              parked: jax.Array | None = None, park_position: jax.Array | None = None,
              ) -> Tuple[Dict[str, jax.Array], jax.Array]:
        offset = None if half_size is None else self.carry_offset_for(half_size)
        ground, ground_yaw = self.ground_pose(goal_position, heading, ground_z, half_size)
        if parked is not None:
            ground = jnp.where(parked[:, None], park_position, ground)
            ground_yaw = jnp.where(parked, 0.0, ground_yaw)
            attached = attached & ~parked
        carried, carried_quat = self.reset_carry_pose(root_pos, root_quat_wxyz, offset)
        position = jnp.where(attached[:, None], carried, ground)
        quat = jnp.where(attached[:, None], carried_quat, yaw_quat(ground_yaw))
        entries = {ATTACHED_KEY: attached, GROUND_KEY: ground, GROUND_YAW_KEY: ground_yaw}
        if half_size is not None:
            entries[HALF_KEY] = half_size
        return entries, jnp.concatenate([position, quat], axis=-1)

    def write_size(self, mjx_model: Any, half: jax.Array) -> Any:
        from forget_me_not.environments.jax.terrain import _per_world

        num_envs = half.shape[0]
        geom_size = _per_world(mjx_model.geom_size, num_envs).at[:, self.geom].set(half)
        rbound = _per_world(mjx_model.geom_rbound, num_envs).at[:, self.geom].set(jnp.sqrt(jnp.sum(half * half, axis=-1)))
        return mjx_model.tree_replace({"geom_size": geom_size, "geom_rbound": rbound})

    def pose(self, data: Any, internal_state: Mapping[str, Any]) -> Tuple[jax.Array, jax.Array]:
        offset = self.carry_offset_for(internal_state[HALF_KEY]) if HALF_KEY in internal_state else None
        carried, carried_quat = self.carry_pose(data.xpos[:, self.torso_body], data.xquat[:, self.torso_body], offset)
        attached = internal_state[ATTACHED_KEY][:, None]
        return (jnp.where(attached, carried, internal_state[GROUND_KEY]),
                jnp.where(attached, carried_quat, yaw_quat(internal_state[GROUND_YAW_KEY])))

    def hold(self, data: Any, internal_state: Mapping[str, Any]) -> Any:
        """Write the box pose and zero velocity into data. Call it before every physics substep."""
        position, quat = self.pose(data, internal_state)
        qpos = data.qpos.at[:, self.qpos_address : self.qpos_address + 3].set(position)
        qpos = qpos.at[:, self.qpos_address + 3 : self.qpos_address + 7].set(quat)
        qvel = data.qvel.at[:, self.qvel_address : self.qvel_address + 6].set(0.0)
        return data.replace(qpos=qpos, qvel=qvel)

    def advance(self, internal_state: Mapping[str, Any], root_pos: jax.Array, phase: jax.Array,
                active: jax.Array | None = None) -> jax.Array:
        """Return True where the box is attached after this step. Shape [N]."""
        box_xy = internal_state[GROUND_KEY][:, :2]
        if active is None:
            return internal_state[ATTACHED_KEY] | ((phase <= 1) & self.picked_up(root_pos[:, :2], box_xy))
        return internal_state[ATTACHED_KEY] | ((phase <= 1) & self.picked_up(root_pos[:, :2], box_xy) & active)


def _torso_from_root(mj_model: mujoco.MjModel, torso: int, default_joint_angles: Mapping[str, float] | None) -> Tuple[float, float, float]:
    data = mujoco.MjData(mj_model)
    data.qpos[:] = mj_model.qpos0
    for name, angle in (default_joint_angles or {}).items():
        joint = next((j for j in (mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, p + name) for p in ("", "robot_")) if j >= 0), -1)
        if joint >= 0:
            data.qpos[int(mj_model.jnt_qposadr[joint])] = angle
    mujoco.mj_kinematics(mj_model, data)
    root = torso
    while int(mj_model.body_parentid[root]) != 0:
        root = int(mj_model.body_parentid[root])
    rotation = data.xmat[root].reshape(3, 3)
    return tuple(float(v) for v in rotation.T @ (data.xpos[torso] - data.xpos[root]))
