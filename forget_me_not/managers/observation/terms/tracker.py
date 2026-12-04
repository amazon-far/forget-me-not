"""Observation terms of motion tracking. The terms that return constants give only the shape."""

from __future__ import annotations

import torch

from holosoma.utils.rotations import get_euler_xyz, quat_rotate_inverse, wrap_to_pi, yaw_quat


def motion_future(env, offsets_s=(0.2, 0.4, 0.8, 1.6), per_second=False) -> torch.Tensor:
    """Return the reference root's displacement and heading change at each time offset."""
    motion = env.command_manager.get_state("motion_command")
    loader = motion.motion
    time = motion.time_steps
    end = loader.motion_end_idx[motion.motion_ids] - 1
    pos_now = loader.body_pos_w[time, 0]
    quat_now = loader.body_quat_w[time, 0]
    _, _, yaw_now = get_euler_xyz(quat_now, w_last=True)
    heading = yaw_quat(quat_now, w_last=True)
    values = []
    fps = float(loader.fps.reshape(-1)[0]) if hasattr(loader.fps, "reshape") else float(loader.fps)
    for offset in offsets_s:
        future = torch.minimum(time + int(round(float(offset) * fps)), end)
        delta = quat_rotate_inverse(heading, loader.body_pos_w[future, 0] - pos_now, w_last=True)
        _, _, yaw_future = get_euler_xyz(loader.body_quat_w[future, 0], w_last=True)
        value = torch.cat([delta, wrap_to_pi(yaw_future - yaw_now)[:, None]], dim=-1)
        values.append(value / float(offset) if per_second else value)
    return torch.cat(values, dim=-1)


def motion_ref_ori_h(env) -> torch.Tensor:
    """Return the reference torso's tilt as two columns of its rotation matrix. Shape [N, 6]."""
    from holosoma.utils.rotations import quat_mul, quaternion_to_matrix

    motion = env.command_manager.get_state("motion_command")
    quat = motion.ref_quat_w
    heading = yaw_quat(quat, w_last=True)
    conj = heading * torch.tensor([-1.0, -1.0, -1.0, 1.0], device=quat.device, dtype=quat.dtype)
    mat = quaternion_to_matrix(quat_mul(conj, quat, w_last=True), w_last=True)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_ref_vel_h(env) -> torch.Tensor:
    motion = env.command_manager.get_state("motion_command")
    quat = motion.ref_quat_w
    heading = yaw_quat(quat, w_last=True)
    velocity = quat_rotate_inverse(heading, motion.ref_lin_vel_w, w_last=True)
    return torch.cat([velocity, motion.ref_ang_vel_w[:, 2:3]], dim=-1)


def motion_ref_step(env, zero_at_start: bool = False) -> torch.Tensor:
    motion = env.command_manager.get_state("motion_command")
    return torch.zeros((motion.ref_quat_w.shape[0], 3), device=motion.ref_quat_w.device, dtype=motion.ref_quat_w.dtype)


def base_ang_vel_step_mean(env) -> torch.Tensor:
    """Return the instantaneous rate. The JAX environment returns its mean over the time step."""
    from holosoma.managers.observation.terms import wbt

    return wbt.base_ang_vel(env)


def leg_kinematics_step(env) -> torch.Tensor:
    from holosoma.managers.observation.terms import wbt

    return torch.zeros_like(wbt.base_ang_vel(env))


def lio_valid(env) -> torch.Tensor:
    return torch.ones((env.num_envs, 1), device=env.device)


def motion_future_joints(env, offsets_s=(0.1, 0.2, 0.4, 0.6, 1.0)) -> torch.Tensor:
    motion = env.command_manager.get_state("motion_command")
    loader = motion.motion
    time = motion.time_steps
    end = loader.motion_end_idx[motion.motion_ids] - 1
    fps = float(loader.fps.reshape(-1)[0]) if hasattr(loader.fps, "reshape") else float(loader.fps)
    values = [loader.joint_pos[torch.minimum(time + int(round(float(offset) * fps)), end)] for offset in offsets_s]
    return torch.cat(values, dim=-1)


def motion_place(env) -> torch.Tensor:
    """Return the coordinate of the reference root along the walk line of its motion, m. [N, 1]."""
    motion = env.command_manager.get_state("motion_command")
    loader = motion.motion
    time = motion.time_steps
    ids = motion.motion_ids
    start = loader.motion_start_idx[ids] if hasattr(loader, "motion_start_idx") else torch.zeros_like(time)
    end = loader.motion_end_idx[ids] - 1
    origin = loader.body_pos_w[start, 0, :2]
    direction = loader.body_pos_w[end, 0, :2] - origin
    length = torch.linalg.norm(direction, dim=-1, keepdim=True)
    unit = torch.where(length > 1e-3, direction / length.clamp_min(1e-3), torch.zeros_like(direction))
    return ((loader.body_pos_w[time, 0, :2] - origin) * unit).sum(dim=-1, keepdim=True)


def next_hidden_side(env) -> torch.Tensor:
    return torch.zeros((env.num_envs, 2), device=env.device)


OBSTACLE_SLOT_DIM = 9


def solid_goes_on(env) -> torch.Tensor:
    return torch.zeros((env.num_envs, 1), device=env.device)


def obstacle_body_margin(env, bodies=(), clip_m: float = 0.5, **_) -> torch.Tensor:
    return torch.zeros((env.num_envs, len(list(bodies))), device=env.device)


def obstacles_b(env, nearest: int | None = None, **_) -> torch.Tensor:
    terrain = env.terrain_manager.get_state("locomotion_terrain")
    slots = int(terrain.box_positions.shape[1]) - 1 if nearest is None else int(nearest)
    return torch.zeros((env.num_envs, slots * OBSTACLE_SLOT_DIM), device=env.device)
