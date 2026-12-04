"""Critic observation terms that give only the shape. The JAX environment computes the values."""

from __future__ import annotations

from holosoma.utils.safe_torch_import import torch

POSE_FROM_START_WIDTH = 5  # forward, left, up, sin and cos of turn


def pose_from_start(env) -> torch.Tensor:
    return torch.zeros((env.num_envs, POSE_FROM_START_WIDTH), device=env.device)


POSE_BOX_FROM_START_WIDTH = 8  # the pose, then box forward, left, up


def pose_box_from_start(env) -> torch.Tensor:
    return torch.zeros((env.num_envs, POSE_BOX_FROM_START_WIDTH), device=env.device)


POSE_AND_TARGET_WIDTH = 8  # own pose (4), reference offset (4)


def pose_and_target(env) -> torch.Tensor:
    return torch.zeros((env.num_envs, POSE_AND_TARGET_WIDTH), device=env.device)


ODOMETER_STEP_TRUE_WIDTH = 3  # x, y in m, yaw change in rad


def odometer_step_true(env) -> torch.Tensor:
    return torch.zeros((env.num_envs, ODOMETER_STEP_TRUE_WIDTH), device=env.device)
