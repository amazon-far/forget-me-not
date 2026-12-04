"""Critic observation terms that give only the shape. The JAX environment computes the values."""

from __future__ import annotations

from holosoma.utils.safe_torch_import import torch

FOOT_FORCES_WIDTH = 8  # per foot: force (3), peak normal (1)


def sim_to_real_foot_forces(env, f_max: float = 1.0, clip: float = 2.0, form: str = "linear", f_ref: float = 327.1) -> torch.Tensor:
    return torch.zeros((env.num_envs, FOOT_FORCES_WIDTH), device=env.device)


def physics_params(env) -> torch.Tensor:
    return torch.zeros((env.num_envs, 3 * int(env.num_dof) + 6), device=env.device)


def motor_temperature(env) -> torch.Tensor:
    return torch.zeros((env.num_envs, int(env.num_dof)), device=env.device)
