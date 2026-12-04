from __future__ import annotations

import dataclasses
from typing import Any, Dict

import jax
import jax.numpy as jnp
from mujoco import mjx


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class State:
    """State of all parallel environments, with the environment index on the leading axis."""

    # Only the leaves that differ between the environments have a leading environment axis
    mjx_model: mjx.Model
    data: mjx.Data
    observation: Dict[str, jax.Array]
    # Observation before the reset, used to bootstrap the value at a truncation
    actual_next_observation: Dict[str, jax.Array]
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    info: Dict[str, Any]
    episode_store: Dict[str, Any]
    internal_state: Dict[str, Any]
    key: jax.Array

    def replace(self, **changes: Any) -> State:
        return dataclasses.replace(self, **changes)


RESET_COND_SWITCH = "HOLOSOMA_RESET_COND"
CHAIN_DRAW_COND_SWITCH = "HOLOSOMA_CHAIN_DRAW_COND"


def reset_cond(done: jax.Array, produce: Any, unused: Any) -> Any:
    """Return produce() when any environment is done, else unused."""
    import os

    if os.environ.get("HOLOSOMA_RESET_COND_MEASURE_NEVER") == "1":
        # For timing only: produce never runs, so the environments that are done get wrong values
        return unused
    return jax.lax.cond(jnp.any(done), produce, lambda: unused)


def merge_done(done: jax.Array, reset: State, keep: State, num_envs: int) -> State:
    """Return reset where done, else keep, for every leaf with a leading environment axis."""

    def pick(reset_leaf: Any, keep_leaf: Any) -> Any:
        if isinstance(keep_leaf, mjx.Data):
            return merge_data(done, reset_leaf, keep_leaf)
        shape = getattr(keep_leaf, "shape", ())
        if len(shape) == 0 or shape[0] != num_envs:
            return keep_leaf
        mask = done.reshape((num_envs, *((1,) * (len(shape) - 1))))
        return jnp.where(mask, reset_leaf, keep_leaf)

    return jax.tree.map(pick, reset, keep, is_leaf=lambda node: isinstance(node, mjx.Data))


def merge_data(done: jax.Array, reset: mjx.Data, keep: mjx.Data) -> mjx.Data:
    return jax.vmap(lambda keep_world, reset_world, done_world: keep_world.where(done_world, reset_world))(
        keep, reset, done
    )
