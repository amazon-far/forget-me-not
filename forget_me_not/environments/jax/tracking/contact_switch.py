"""State of the reward term that counts foot contact switches the reference does not make."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

from forget_me_not.environments.jax.tracking import legs_swing as legs_swing_module

TERM_NAME = "motion_extra_contact_switch"
# [N, 2, 2] (robot, ref) x (L, R), [N, 2, window + 1] newest first, [N, 2] steps, [N]
SWING_KEY, HIST_KEY, STANCE_KEY, VALUE_KEY = "cswitch_swing", "cswitch_hist", "cswitch_ref_stance", "cswitch_value"
WINDOW_PARAM = "window_steps"
# Control steps on each side of the robot's switch
WINDOW_STEPS = 5
_CAP = 1 << 20


def initial_state(num_envs: int, window: int = WINDOW_STEPS) -> Dict[str, jax.Array]:
    return {SWING_KEY: jnp.zeros((num_envs, 2, 2), dtype=bool), HIST_KEY: jnp.zeros((num_envs, 2, int(window) + 1), dtype=bool),
            STANCE_KEY: jnp.zeros((num_envs, 2), dtype=jnp.int32), VALUE_KEY: jnp.zeros((num_envs,), dtype=jnp.float32)}


def update(state: Mapping[str, Any], feet_z: jax.Array, feet_v: jax.Array, contact_z: float) -> Dict[str, jax.Array]:
    """feet_z, feet_v: [N, 2, 2] with the axes (robot, reference) and (left, right)."""
    f32 = jnp.float32
    swing = legs_swing_module.swing_flags(state[SWING_KEY], feet_z.astype(f32), feet_v.astype(f32), contact_z)
    switched = swing[:, 0] != state[SWING_KEY][:, 0]  # [N, 2]
    hist = jnp.concatenate([switched[..., None], state[HIST_KEY][..., :-1]], axis=-1)  # [..., k]: the switch k steps ago
    window = int(hist.shape[-1]) - 1
    stance = jnp.where(swing[:, 1], 0, jnp.minimum(state[STANCE_KEY] + 1, _CAP))  # steps in stance, [N, 2]
    # Judge the switch from window steps ago, when the reference stance after it is known
    extra = hist[..., -1] & (stance >= 2 * window + 1)
    return {SWING_KEY: swing, HIST_KEY: hist, STANCE_KEY: stance, VALUE_KEY: jnp.mean(extra.astype(f32), axis=-1)}


def after_done(state: Mapping[str, Any], done: jax.Array) -> Dict[str, jax.Array]:
    d = done[:, None, None]
    return {SWING_KEY: jnp.where(d, False, state[SWING_KEY]), HIST_KEY: jnp.where(d, False, state[HIST_KEY]),
            STANCE_KEY: jnp.where(done[:, None], 0, state[STANCE_KEY])}
