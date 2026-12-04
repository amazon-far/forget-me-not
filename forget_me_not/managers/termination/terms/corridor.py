"""Termination terms of stepping stones. The JAX environment computes those that return False."""

import torch

from holosoma.utils.rotations import get_euler_xyz, wrap_to_pi


def torso_tilt(env, max_roll=1.0, max_pitch=1.0):
    roll, pitch, _ = get_euler_xyz(env.simulator._rigid_body_rot[:, env.torso_index], w_last=True)
    return (wrap_to_pi(roll).abs() > max_roll) | (wrap_to_pi(pitch).abs() > max_pitch)


def torso_tilt_angle(env, max_angle=1.9):
    quat = env.simulator._rigid_body_rot[:, env.torso_index]  # xyzw
    cos_tilt = 1.0 - 2.0 * (quat[:, 0] ** 2 + quat[:, 1] ** 2)
    return cos_tilt < float(torch.cos(torch.tensor(max_angle)))


def torso_off_axis(env, max_angle=0.785):
    _, _, yaw = get_euler_xyz(env.simulator._rigid_body_rot[:, env.torso_index], w_last=True)
    heading = env.command_manager.get_state("locomotion_command").corridor_heading
    return wrap_to_pi(yaw - heading).abs() > max_angle


def turned_back(env, max_angle=1.0472, hold_steps=25, phases=(2,)):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def left_home(env, radius=0.5, phases=(3,)):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def sole_overhang(env, max_overhang=0.025, hold_steps=5):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def no_progress(env, distance=0.3, seconds=5.0, pay_gate_start_s=0.0, pay_gate_end_s=0.0):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def return_timeout(env, seconds=5.0):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def handle_touch(env):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def pick_timeout(env, seconds=4.0, start="zone"):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def unplaced_timeout(env, seconds=8.0):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def left_early(env):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def stood_far(env, seconds=10.0):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def watchdog_torque(env, frac=0.95, hold_steps=25, torque_source="applied"):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def motor_thermal(env):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def watchdog_joint_limit(env, margin=0.1, hold_steps=3):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def watchdog_joint_speed(env, frac=1.0, hold_steps=3):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def watchdog_tilt(env, max_angle=0.6, squat_grace_s=0.0):
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def torso_height(env, min_height=0.5):
    position = env.simulator._rigid_body_pos[:, env.torso_index]
    terrain_height = env.terrain_manager.get_state("locomotion_terrain").query_terrain_heights(position[:, :2])
    return (position[:, 2] - terrain_height < min_height) | ~torch.isfinite(terrain_height)


def in_pit(env, floor_level=-0.3, max_torso_height=0.35):
    position = env.simulator._rigid_body_pos[:, env.torso_index]
    terrain_height = env.terrain_manager.get_state("locomotion_terrain").query_terrain_heights(position[:, :2])
    return torch.isfinite(terrain_height) & (terrain_height < floor_level) & (position[:, 2] < max_torso_height)


def feet_in_pit(env, depth_below_plane=0.2):
    """Return True where a foot is more than depth_below_plane below the stone tops. Shape [N]."""
    feet_z = env.simulator._rigid_body_pos[:, env.feet_indices, 2]
    origin_z = env.terrain_manager.get_state("locomotion_terrain").env_origins[:, 2]
    return (feet_z - origin_z[:, None] < -depth_below_plane).any(dim=1)
