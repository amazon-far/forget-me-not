"""State of the reward term that counts feet whose swing phase differs from the reference."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

from forget_me_not.environments.jax.tracking import legs_swing as legs_swing_module

TERM_NAME = "motion_contact_schedule_mismatch"
SWING_KEY, VALUE_KEY = "csched_swing", "csched_mismatch"  # [N, 2, 2] (robot, ref) x (L, R), [N]


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {SWING_KEY: jnp.zeros((num_envs, 2, 2), dtype=bool), VALUE_KEY: jnp.zeros((num_envs,), dtype=jnp.float32)}


def update(state: Mapping[str, Any], feet_z: jax.Array, feet_v: jax.Array, contact_z: float) -> Dict[str, jax.Array]:
    """feet_z, feet_v: [N, 2, 2] with the axes (robot, reference) and (left, right)."""
    f32 = jnp.float32
    swing = legs_swing_module.swing_flags(state[SWING_KEY], feet_z.astype(f32), feet_v.astype(f32), contact_z)
    return {SWING_KEY: swing, VALUE_KEY: jnp.mean((swing[:, 0] != swing[:, 1]).astype(f32), axis=-1)}


def after_done(state: Mapping[str, Any], done: jax.Array) -> Dict[str, jax.Array]:
    return {SWING_KEY: jnp.where(done[:, None, None], False, state[SWING_KEY])}
