"""Mean joint velocity over the last time steps for the actor's dof_vel observation."""

from __future__ import annotations

from typing import Any, Dict

import jax
import jax.numpy as jnp

KEY = "dq_mean_q"  # [N, steps, J], oldest first
GROUP = "actor_obs"
TERM = "dof_vel"
MAX_STEPS = 10


def steps_from_config(config: Any) -> int:
    observation = getattr(config, "observation", None)
    groups = getattr(observation, "groups", None) or {}
    steps = 0
    for group_name, group in groups.items():
        for term_name, term in (getattr(group, "terms", None) or {}).items():
            value = int(getattr(term, "mean_steps", 0) or 0)
            if value == 0:
                continue
            if group_name != GROUP or term_name != TERM:
                raise ValueError(f"mean_steps is set on {group_name}.{term_name}: only {GROUP}.{TERM} can read a mean (joint_velocity_mean.py)")
            if not 0 < value <= MAX_STEPS:
                raise ValueError(f"{GROUP}.{TERM}.mean_steps {value}: 1 to {MAX_STEPS} control steps, or 0 = off")
            steps = value
    return steps


def initial_state(steps: int, num_envs: int, num_dof: int) -> Dict[str, jax.Array]:
    return {KEY: jnp.zeros((num_envs, steps, num_dof), dtype=jnp.float32)}


def reset_state(steps: int, q_read: jax.Array, dq: jax.Array | None = None, dt: float = 0.0) -> jax.Array:
    """Fill the ring with the reset pose, moved back along dq when the episode starts in motion."""
    ring = jnp.repeat(q_read.astype(jnp.float32)[:, None, :], steps, axis=1)
    if dq is None:
        return ring
    back = jnp.arange(steps, 0, -1, dtype=jnp.float32)[None, :, None] * float(dt)
    return ring - back * dq.astype(jnp.float32)[:, None, :]


def push(ring: jax.Array, q_read: jax.Array) -> jax.Array:
    return jnp.concatenate([ring[:, 1:], q_read.astype(jnp.float32)[:, None, :]], axis=1)


def value(ring: jax.Array, q_read: jax.Array, steps: int, dt: float) -> jax.Array:
    """Return the mean joint velocity over the ring (rad/s). Shape [N, J]."""
    return (q_read.astype(jnp.float32) - ring[:, 0]) / (float(steps) * float(dt))
