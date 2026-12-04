"""Reward terms that return zeros. The JAX environment computes the values."""

from __future__ import annotations

import torch


def _zeros(env) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def sim_to_real_back_lean(env, **_) -> torch.Tensor:
    return _zeros(env)


def sim_to_real_attitude(env, **_) -> torch.Tensor:
    return _zeros(env)


def sim_to_real_edge(env, **_) -> torch.Tensor:
    return _zeros(env)


def sim_to_real_overhang(env, **_) -> torch.Tensor:
    return _zeros(env)


def sim_to_real_side_margin(env, **_) -> torch.Tensor:
    return _zeros(env)


def sim_to_real_torso_low(env, **_) -> torch.Tensor:
    return _zeros(env)


def foothold_pay(env, **_) -> torch.Tensor:
    return _zeros(env)


def touchdown_precision_pay(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_torque_near_limit(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_winding_heat(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_end_stop_load(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_fast_touchdown(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_target_step(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_target_jolt(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_joint_acc(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_torque_step(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_joint_vel(env, **_) -> torch.Tensor:
    return _zeros(env)


def wait_band_pay(env, **_) -> torch.Tensor:
    return _zeros(env)


def sim_to_real_flight(env, **_) -> torch.Tensor:
    return _zeros(env)


def sim_to_real_swing(env, **_) -> torch.Tensor:
    return _zeros(env)


def sim_to_real_liftoff(env, **_) -> torch.Tensor:
    return _zeros(env)


def sim_to_real_foot_force_impact(env, **_) -> torch.Tensor:
    return _zeros(env)


def pit_fall(env, **_) -> torch.Tensor:
    return _zeros(env)


def progress_pay(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_over_told_speed(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_stone_edge_landing(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_stone_edge_approach(env, **_) -> torch.Tensor:
    return _zeros(env)


def penalty_target_past_range(env, **_) -> torch.Tensor:
    return _zeros(env)
