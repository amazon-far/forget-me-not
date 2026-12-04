"""Pick-up reward terms that return zeros. The JAX environment computes the values."""

from __future__ import annotations

import torch


def _zeros(env) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def pk_reach(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_contact(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_press(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_steady(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_lift(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_unload(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_hold(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_turn_progress(env, max_rate: float = 1.0, **_) -> torch.Tensor:
    return _zeros(env)


def pk_grip_center(env, sigma: float = 0.05, at_home: bool = False, **_) -> torch.Tensor:
    return _zeros(env)


def pk_place(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_place_xy(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_soft_landing(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_release(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_done(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_sequence(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_progress(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_gate_track(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_approach(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_track_wide(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_alternation(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_alt_touchdown(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_stand(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_arms_nominal(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_arms_l2(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_arms_pen(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_arms_walk(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_arms_pose(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_carry_l2(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_carry_pen(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_arms_walk_fixed(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_gate_track_steady(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_reach_shaping(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_setdown_shaping(env, **_) -> torch.Tensor:
    return _zeros(env)


def pk_phase_ladder(env, **_) -> torch.Tensor:
    return _zeros(env)


# Terms of the simple box task
def sb_task(env, **_) -> torch.Tensor:
    return _zeros(env)


def sb_free(env, **_) -> torch.Tensor:
    return _zeros(env)


def sb_arms_free(env, after_place: bool = True, **_) -> torch.Tensor:
    return _zeros(env)


def sb_arms_walk(env, **_) -> torch.Tensor:
    return _zeros(env)


def sb_arms_band(env, **_) -> torch.Tensor:
    return _zeros(env)
