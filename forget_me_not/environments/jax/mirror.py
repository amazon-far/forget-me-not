"""Left/right mirror tables of the observations and actions for PPO's symmetry augmentation."""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import numpy as np

# Rows of (joint, mirror partner, sign), where roll and yaw joints flip their sign
G1_29DOF_MIRROR: Tuple[Tuple[str, str, float], ...] = (
    ("left_hip_pitch_joint", "right_hip_pitch_joint", 1.0),
    ("left_hip_roll_joint", "right_hip_roll_joint", -1.0),
    ("left_hip_yaw_joint", "right_hip_yaw_joint", -1.0),
    ("left_knee_joint", "right_knee_joint", 1.0),
    ("left_ankle_pitch_joint", "right_ankle_pitch_joint", 1.0),
    ("left_ankle_roll_joint", "right_ankle_roll_joint", -1.0),
    ("right_hip_pitch_joint", "left_hip_pitch_joint", 1.0),
    ("right_hip_roll_joint", "left_hip_roll_joint", -1.0),
    ("right_hip_yaw_joint", "left_hip_yaw_joint", -1.0),
    ("right_knee_joint", "left_knee_joint", 1.0),
    ("right_ankle_pitch_joint", "left_ankle_pitch_joint", 1.0),
    ("right_ankle_roll_joint", "left_ankle_roll_joint", -1.0),
    ("waist_yaw_joint", "waist_yaw_joint", -1.0),
    ("waist_roll_joint", "waist_roll_joint", -1.0),
    ("waist_pitch_joint", "waist_pitch_joint", 1.0),
    ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint", 1.0),
    ("left_shoulder_roll_joint", "right_shoulder_roll_joint", -1.0),
    ("left_shoulder_yaw_joint", "right_shoulder_yaw_joint", -1.0),
    ("left_elbow_joint", "right_elbow_joint", 1.0),
    ("left_wrist_roll_joint", "right_wrist_roll_joint", -1.0),
    ("left_wrist_pitch_joint", "right_wrist_pitch_joint", 1.0),
    ("left_wrist_yaw_joint", "right_wrist_yaw_joint", -1.0),
    ("right_shoulder_pitch_joint", "left_shoulder_pitch_joint", 1.0),
    ("right_shoulder_roll_joint", "left_shoulder_roll_joint", -1.0),
    ("right_shoulder_yaw_joint", "left_shoulder_yaw_joint", -1.0),
    ("right_elbow_joint", "left_elbow_joint", 1.0),
    ("right_wrist_roll_joint", "left_wrist_roll_joint", -1.0),
    ("right_wrist_pitch_joint", "left_wrist_pitch_joint", 1.0),
    ("right_wrist_yaw_joint", "left_wrist_yaw_joint", -1.0),
)

# A mirror table (index, sign) maps x to sign * x[index]
Table = Tuple[np.ndarray, np.ndarray]


def joint_table(dof_names: Sequence[str]) -> Table:
    rows = {name: (partner, sign) for name, partner, sign in G1_29DOF_MIRROR}
    missing = [name for name in dof_names if name not in rows]
    if missing:
        raise KeyError(f"mirror: no mirror partner for the joints {missing} (envs/jax/mirror.py G1_29DOF_MIRROR)")
    position = {name: i for i, name in enumerate(dof_names)}
    index = np.asarray([position[rows[name][0]] for name in dof_names], dtype=np.int32)
    sign = np.asarray([rows[name][1] for name in dof_names], dtype=np.float32)
    return index, sign


def _signs(width: int, flips: Sequence[int], order: Sequence[int] | None = None) -> Table:
    index = np.arange(width, dtype=np.int32) if order is None else np.asarray(order, dtype=np.int32)
    sign = np.ones((width,), dtype=np.float32)
    sign[list(flips)] = -1.0
    return index, sign


def _fixed(width: int, flips: Sequence[int] = (), order: Sequence[int] | None = None) -> Callable[..., Table]:
    def build(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
        if term_width != width:
            raise ValueError(f"mirror: the term is {term_width} wide, its table {width}")
        return _signs(width, flips, order)

    return build


def _joints(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
    if term_width != len(dof_names):
        raise ValueError(f"mirror: a joint term {term_width} wide for {len(dof_names)} joints")
    return joint_table(dof_names)


def _joint_magnitudes(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
    index, _ = _joints(term_width, params, dof_names, shape)
    return index, np.ones((term_width,), dtype=np.float32)


def _height_grid(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
    from forget_me_not.environments.jax.terrain import HeightSampleGrid

    grid = HeightSampleGrid.from_params(params)
    nx, ny = (int(n) for n in grid.grid_shape)
    if nx * ny != term_width:
        raise ValueError(f"mirror: the height grid {nx} x {ny} is not the term's {term_width} columns")
    points = np.asarray(grid.points).reshape(nx, ny, 2)
    if not np.allclose(points[:, ::-1, 1], -points[:, :, 1], atol=1e-5) or not np.allclose(points[:, ::-1, 0], points[:, :, 0]):
        raise ValueError("mirror: the height grid's y coordinates are not symmetric about the robot's x axis")
    visible = np.asarray(grid.visible).reshape(nx, ny)
    if not np.array_equal(visible[:, ::-1], visible):
        raise ValueError("mirror: the height grid's field of view is not symmetric")
    index = np.arange(term_width, dtype=np.int32).reshape(nx, ny)[:, ::-1].reshape(-1)
    return index, np.ones((term_width,), dtype=np.float32)


def _image(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
    if shape is None:
        raise ValueError("mirror: an image term needs its shape (channels, height, width) from the scaffold's term")
    planes, height, width = (1, *shape) if len(shape) == 2 else tuple(int(n) for n in shape)
    if planes * height * width != term_width:
        raise ValueError(f"mirror: the image {planes} x {height} x {width} is not the term's {term_width} columns")
    index = np.arange(term_width, dtype=np.int32).reshape(planes, height, width)[:, :, ::-1].reshape(-1)
    return index, np.ones((term_width,), dtype=np.float32)


def _joint_blocks(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
    joints = len(dof_names)
    if joints == 0 or term_width % joints:
        raise ValueError(f"mirror: a joint-block term {term_width} wide for {joints} joints")
    index, sign = joint_table(dof_names)
    blocks = term_width // joints
    return (np.concatenate([index + b * joints for b in range(blocks)]).astype(np.int32), np.tile(sign, blocks).astype(np.float32))


def _motion_future(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
    """Each offset holds (dx, dy, dz, dyaw). dy and dyaw flip their sign."""
    offsets = params.get("offsets_s")
    if term_width % 4 or (offsets is not None and len(offsets) * 4 != term_width):
        raise ValueError(f"mirror: motion_future is {term_width} wide, 4 per offset ({offsets})")
    sign = np.tile(np.asarray((1.0, -1.0, 1.0, -1.0), dtype=np.float32), term_width // 4)
    return np.arange(term_width, dtype=np.int32), sign


# Per-body terms read the names of the tracked bodies from this params key
BODY_NAMES_KEY = "_mirror_body_names"
BODY_TERMS = ("robot_body_pos_b", "robot_body_ori_b")


def body_partners(body_names: Sequence[str]) -> np.ndarray:
    names = list(body_names)
    position = {name: i for i, name in enumerate(names)}

    def partner(name: str) -> str:
        if name.startswith("left_"):
            return "right_" + name[len("left_"):]
        if name.startswith("right_"):
            return "left_" + name[len("right_"):]
        return name

    missing = [partner(n) for n in names if partner(n) not in position]
    if missing:
        raise KeyError(f"mirror: the tracked bodies lack the mirror partners {missing} ({names})")
    return np.asarray([position[partner(n)] for n in names], dtype=np.int32)


def _bodies(per_body: int, flips: Sequence[int]) -> Callable[..., Table]:
    def build(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
        names = params.get(BODY_NAMES_KEY)
        if names is None:
            raise KeyError("mirror: a per-body term needs the tracked bodies' names (scaffold_tables reads them off the motion command)")
        if term_width != per_body * len(names):
            raise ValueError(f"mirror: a per-body term {term_width} wide for {len(names)} bodies x {per_body}")
        partner = body_partners(names)
        index = (partner[:, None] * per_body + np.arange(per_body)[None, :]).reshape(-1).astype(np.int32)
        sign = np.tile(_signs(per_body, flips)[1], len(names)).astype(np.float32)
        return index, sign

    return build


def _slots(per_slot: int, flips: Sequence[int]) -> Callable[..., Table]:
    def build(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
        if term_width % per_slot:
            raise ValueError(f"mirror: a slot term {term_width} wide, {per_slot} per slot")
        return np.arange(term_width, dtype=np.int32), np.tile(_signs(per_slot, flips)[1], term_width // per_slot).astype(np.float32)

    return build


def _listed_bodies(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
    from forget_me_not.environments.jax.tracking import touch_margins as touch_margins_module

    bodies = list(params.get("bodies") or [])
    if term_width != len(bodies):
        raise ValueError(f"mirror: a listed-body term {term_width} wide for {len(bodies)} bodies")
    return touch_margins_module.body_partners(bodies), np.ones((term_width,), dtype=np.float32)


def _identity(term_width: int, params: Mapping[str, Any], dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
    return np.arange(term_width, dtype=np.int32), np.ones((term_width,), dtype=np.float32)


TERM_MIRRORS: Dict[str, Callable[[int, Mapping[str, Any], Sequence[str]], Table]] = {
    "base_lin_vel": _fixed(3, flips=(1,)),
    "projected_gravity": _fixed(3, flips=(1,)),
    "base_ang_vel": _fixed(3, flips=(0, 2)),
    "base_ang_vel_step_mean": _fixed(3, flips=(0, 2)),
    "dof_pos": _joints,
    "dof_vel": _joints,
    "actions": _joints,
    "command_lin_vel": _fixed(2, flips=(1,)),
    "waypoint_command_lin_vel": _fixed(2, flips=(1,)),
    "command_ang_vel": _fixed(1, flips=(0,)),
    "sin_phase": _fixed(2, order=(1, 0)),
    "cos_phase": _fixed(2, order=(1, 0)),
    "sin_clock": _fixed(2, order=(1, 0)),
    "cos_clock": _fixed(2, order=(1, 0)),
    "terrain_height_samples": _height_grid,
    # Left foot (fx, fy, fz, peak), then the right foot
    "sim_to_real_foot_forces": _fixed(8, flips=(1, 5), order=(4, 5, 6, 7, 0, 1, 2, 3)),
    # Centre, x axis, z axis, velocity, half sizes
    "pk_box_b": _fixed(15, flips=(1, 4, 7, 10)),
    "pk_target_b": _fixed(3, flips=(1,)),
    # Picked, placed, phase (4), pad depth (2), pad face gap (2), clearance, cos tilt, mass
    "pk_task": _fixed(13, order=(0, 1, 2, 3, 4, 5, 7, 6, 9, 8, 10, 11, 12)),
    # Left pad offset (x, y, z), then the right pad
    "pk_pads_b": _fixed(6, flips=(1, 4), order=(3, 4, 5, 0, 1, 2)),
    "wait_time": _fixed(1),
    "penalty_scale": _fixed(1),
    "pair_box_task": _fixed(1),
    "pk_af": _fixed(2),
    "pk_lq": _fixed(2),
    "pk_pick_time": _fixed(1),
    "pk_pick_left": _fixed(1),
    "pk_unload_u": _fixed(3),
    "camera_depth": _image,
    "motion_command": _joint_blocks,
    "motion_future_joints": _joint_blocks,
    "motion_future": _motion_future,
    "motion_ref_ori_h": _fixed(6, flips=(1, 2, 5)),
    "motion_ref_vel_h": _fixed(4, flips=(1, 3)),
    "motion_ref_step": _fixed(3, flips=(1, 2)),
    "leg_kinematics_step": _fixed(3, flips=(1, 2)),
    "motor_temperature": _joint_magnitudes,
    "motion_ref_pos_b": _fixed(3, flips=(1,)),
    "motion_ref_ori_b": _fixed(6, flips=(1, 2, 5)),
    "robot_body_pos_b": _bodies(3, flips=(1,)),
    "robot_body_ori_b": _bodies(6, flips=(1, 2, 5)),
    "pose_from_start": _fixed(5, flips=(1, 3)),
    "odometer_step_true": _fixed(3, flips=(1, 2)),
    "pose_and_target": _fixed(8, flips=(1, 2, 5, 6)),
    "box_pos_b": _fixed(3, flips=(1,)),
    "box_ori_b": _fixed(6, flips=(1, 2, 5)),
    "box_lin_vel_b": _fixed(3, flips=(1,)),
    "box_ang_vel_b": _fixed(3, flips=(0, 2)),
    "box_size": _fixed(3),
    "box_ref_pos_b": _fixed(3, flips=(1,)),
    "box_palm_gaps": _fixed(4, order=(1, 0, 3, 2)),
    "obstacles_b": _slots(9, flips=(1, 4)),
    "obstacle_body_margin": _listed_bodies,
    "clip_onehot": _identity,
    "lio_valid": _fixed(1),
    "solid_goes_on": _fixed(1),
}


def check_involution(table: Table, name: str = "") -> None:
    index, sign = table
    width = index.shape[0]
    if sorted(index.tolist()) != list(range(width)):
        raise ValueError(f"mirror {name}: the index is not a permutation")
    if not np.array_equal(index[index], np.arange(width)) or not np.all(sign * sign[index] == 1.0):
        raise ValueError(f"mirror {name}: the table is not an involution")


def term_table(name: str, width: int, params: Mapping[str, Any] | None, dof_names: Sequence[str], shape: Tuple[int, ...] | None = None) -> Table:
    if name not in TERM_MIRRORS:
        raise KeyError(f"mirror: no mirror table for the observation term {name!r} (envs/jax/mirror.py TERM_MIRRORS)")
    table = TERM_MIRRORS[name](int(width), dict(params or {}), dof_names, shape)
    check_involution(table, name)
    return table


def _symmetric_clip(term_cfg: Any, sign: np.ndarray, name: str) -> None:
    clip = getattr(term_cfg, "clip", None)
    if clip is not None and np.any(sign < 0) and float(clip[0]) != -float(clip[1]):
        raise ValueError(f"mirror: the term {name!r} flips a sign but its clip {clip} is not symmetric")


def _same_scale(term_cfg: Any, index: np.ndarray, name: str) -> None:
    scale = getattr(term_cfg, "scale", 1.0)
    if isinstance(scale, (list, tuple)):
        scale = np.asarray(scale, dtype=np.float64)
        if scale.shape[0] != index.shape[0] or not np.array_equal(scale, scale[index]):
            raise ValueError(f"mirror: the term {name!r}'s per-dimension scale {scale.tolist()} differs between mirrored columns")


def group_table(group_cfg: Any, term_widths: Mapping[str, int], dof_names: Sequence[str],
                term_shapes: Mapping[str, Tuple[int, ...]] | None = None, body_names: Sequence[str] | None = None) -> Table:
    """Return the mirror table of one observation group. Its terms are in sorted order."""
    if int(getattr(group_cfg, "history_length", 1)) != 1:
        raise NotImplementedError("mirror: only groups with history_length 1")
    indices, signs, offset = [], [], 0
    for name, term_cfg in sorted(group_cfg.terms.items()):
        width = int(term_widths[name])
        params = dict(getattr(term_cfg, "params", None) or {})
        if body_names is not None and name in BODY_TERMS:
            params[BODY_NAMES_KEY] = list(body_names)
        index, sign = term_table(name, width, params, dof_names, (term_shapes or {}).get(name))
        _symmetric_clip(term_cfg, sign, name)
        _same_scale(term_cfg, index, name)
        indices.append(index + offset)
        signs.append(sign)
        offset += width
    table = (np.concatenate(indices).astype(np.int32), np.concatenate(signs).astype(np.float32))
    check_involution(table, "group")
    return table


def tables(observation_cfg: Any, groups: Mapping[str, Sequence[str]], term_widths: Mapping[str, Mapping[str, int]],
           dof_names: Sequence[str], num_actions: int, term_shapes: Mapping[str, Mapping[str, Tuple[int, ...]]] | None = None,
           body_names: Sequence[str] | None = None) -> Dict[str, Table]:
    """Return one table per entry of groups (name to observation groups) and one for the actions."""
    out: Dict[str, Table] = {}
    for name, keys in groups.items():
        offset = 0
        index_parts, sign_parts = [], []
        for key in keys:
            index, sign = group_table(observation_cfg.groups[key], term_widths[key], dof_names, (term_shapes or {}).get(key), body_names)
            index_parts.append(index + offset)
            sign_parts.append(sign)
            offset += index.shape[0]
        out[name] = (np.concatenate(index_parts).astype(np.int32), np.concatenate(sign_parts).astype(np.float32))
        check_involution(out[name], name)
    if num_actions != len(dof_names):
        raise ValueError(f"mirror: {num_actions} actions for {len(dof_names)} joints (the mirror covers the joint actions only)")
    out["actions"] = joint_table(dof_names)
    return out


def apply(table: Table, x: np.ndarray) -> np.ndarray:
    index, sign = table
    return x[..., index] * sign


def scaffold_tables(env: Any, groups: Mapping[str, Sequence[str]], num_actions: int) -> Dict[str, Table]:
    manager = env.observation_manager
    widths = {key: {name: int(manager._compute_term(key, name, term_cfg).shape[-1]) for name, term_cfg in manager.cfg.groups[key].terms.items()}
              for keys in groups.values() for key in keys}
    shapes = {key: {name: (int(getattr(instance, "channels", 1)), *(int(n) for n in instance.grid_shape))
                    for name, instance in manager._term_instances[key].items() if name == "camera_depth" and hasattr(instance, "grid_shape")}
              for keys in groups.values() for key in keys}
    return tables(manager.cfg, groups, widths, list(env.robot_config.dof_names), int(num_actions), shapes, tracked_body_names(env))


def tracked_body_names(env: Any) -> list | None:
    manager = getattr(env, "command_manager", None)
    terms = getattr(getattr(manager, "cfg", None), "setup_terms", None) or {}
    term = terms.get("motion_command") if hasattr(terms, "get") else None
    if term is None:
        return None
    motion = (getattr(term, "params", None) or {}).get("motion_config")
    names = motion.get("body_names_to_track") if isinstance(motion, Mapping) else getattr(motion, "body_names_to_track", None)
    return None if names is None else [str(n) for n in names]
