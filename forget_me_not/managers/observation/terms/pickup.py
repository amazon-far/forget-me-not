"""Pick-up observation terms that give only the shape. The JAX environment computes the values."""

from __future__ import annotations

from holosoma.utils.safe_torch_import import torch

WIDTHS = {"pk_box_b": 15, "pk_target_b": 3, "pk_task": 13, "pk_pads_b": 6, "pk_told_once": 6, "pk_gait_score": 1, "pk_pace": 4, "pk_af": 2, "pk_lq": 2,
          "pk_pick_time": 1, "pk_pick_left": 1, "pk_unload_u": 3}


def _zeros(env, width: int) -> torch.Tensor:
    return torch.zeros((env.num_envs, width), device=env.device)


def pk_box_b(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_box_b"])


def pk_target_b(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_target_b"])


def pk_task(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_task"])


def pk_pads_b(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_pads_b"])


def pk_told_once(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_told_once"])


def pk_gait_score(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_gait_score"])


def pk_pace(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_pace"])


def pk_af(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_af"])


def pk_lq(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_lq"])


def pk_pick_time(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_pick_time"])


def pk_pick_left(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_pick_left"])


def pk_unload_u(env) -> torch.Tensor:
    return _zeros(env, WIDTHS["pk_unload_u"])
