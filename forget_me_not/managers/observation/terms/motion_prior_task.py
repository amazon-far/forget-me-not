"""Observation terms of the combined task and tracking mode that give only the shape."""

from __future__ import annotations

import torch

DIMS = {"x_mode_flag": 1, "x_task_state": 7, "x_wait_left": 1, "x_task_inputs": 11}


def x_mode_flag(env, **_) -> torch.Tensor:
    return torch.zeros((env.num_envs, DIMS["x_mode_flag"]), device=env.device)


def x_task_state(env, phases: int = 4, **_) -> torch.Tensor:
    return torch.zeros((env.num_envs, DIMS["x_task_state"] - 4 + int(phases)), device=env.device)


def x_wait_left(env, **_) -> torch.Tensor:
    return torch.zeros((env.num_envs, DIMS["x_wait_left"]), device=env.device)


def x_task_inputs(env, **_) -> torch.Tensor:
    return torch.zeros((env.num_envs, DIMS["x_task_inputs"]), device=env.device)


def clip_onehot(env, names=(), table=(), **_) -> torch.Tensor:
    return torch.zeros((env.num_envs, len(table[0])), device=env.device)


def clip_text(env, names=(), table=(), **_) -> torch.Tensor:
    return torch.zeros((env.num_envs, len(table[0])), device=env.device)


def try_clock(env, scale_s=60.0, period_s=10.0, **_) -> torch.Tensor:
    return torch.zeros((env.num_envs, 3), device=env.device)
