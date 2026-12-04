from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

TERM_NAME = "return_timeout"
TERM_FUNC = "return_timeout"

STEPS_KEY = "ret_steps"
KEYS = (STEPS_KEY,)


@dataclasses.dataclass(frozen=True)
class ReturnParams:
    """Time limit of the return after the robot steps onto the start platform on its way back."""

    seconds: float = 5.0

    def window_steps(self, dt: float) -> int:
        return int(math.ceil(float(self.seconds) / float(dt) - 1e-9))


def params_from_term(params: Mapping[str, Any] | None) -> ReturnParams:
    known = {f.name for f in dataclasses.fields(ReturnParams)}
    given = dict(params or {})
    unknown = set(given) - known
    if unknown:
        raise ValueError(f"{TERM_NAME}: unknown params {sorted(unknown)}")
    out = ReturnParams(**{k: float(v) for k, v in given.items()})
    if not out.seconds > 0.0:
        raise ValueError(f"{TERM_NAME}: seconds must be > 0, got {out}")
    return out


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32)}


def count(state: Mapping[str, jax.Array], on: jax.Array) -> Dict[str, jax.Array]:
    """Advance the step counter where it already runs or where on starts it."""
    steps = state[STEPS_KEY]
    return {STEPS_KEY: jnp.where((steps > 0) | on, steps + 1, steps).astype(jnp.int32)}


def over(state: Mapping[str, jax.Array], window_steps: int, home: jax.Array) -> jax.Array:
    return (state[STEPS_KEY] >= int(window_steps)) & ~home


def on_mat(root_xy: jax.Array, centre: jax.Array, half: jax.Array, yaw: jax.Array) -> jax.Array:
    """Return True where root_xy lies over the platform. centre and half: [N, 3], yaw: [N]."""
    d = root_xy - centre[:, :2]
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    u = c * d[:, 0] + s * d[:, 1]
    v = -s * d[:, 0] + c * d[:, 1]
    return (jnp.abs(u) <= half[:, 0]) & (jnp.abs(v) <= half[:, 1])
