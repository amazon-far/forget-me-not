"""Reward terms for coming back to the reference after it walked through a box."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

REJOIN_TERM = "motion_obstacle_rejoin"
FAR_TERM = "motion_obstacle_far_after"
TERMS = (REJOIN_TERM, FAR_TERM)
# Keys of the state arrays. Each array has the shape [N, K] with one column per box.
IN_KEY = "rj_in"
EXIT_KEY = "rj_exit"
PAID_KEY = "rj_paid"
NEVER = -(1 << 20)
LOG_NAMES = ("rj_exits", "rj_rejoins", "rj_far_share")


@dataclasses.dataclass(frozen=True)
class RejoinSpec:
    radius_m: float = 0.35  # radius of the disc that stands for the reference
    gap_m: float = 0.5  # torso distance below which the robot is back at the reference
    rejoin_s: float = 3.0
    grace_s: float = 2.0  # the far term starts this long after the reference left a box
    far_s: float = 10.0  # the far term ends this long after the reference left a box

    def __post_init__(self) -> None:
        if not (self.radius_m >= 0 and self.gap_m > 0 and self.rejoin_s > 0 and 0 <= self.grace_s < self.far_s):
            raise ValueError("rejoin terms: radius_m >= 0, gap_m > 0, rejoin_s > 0, 0 <= grace_s < far_s")


def spec_from_terms(terms: Mapping[str, Any]) -> RejoinSpec | None:
    if not terms:
        return None
    merged: Dict[str, Any] = {}
    for name, params in terms.items():
        for key, value in dict(params or {}).items():
            if key not in {f.name for f in dataclasses.fields(RejoinSpec)}:
                raise ValueError(f"reward term {name!r}: unknown rejoin setting {key!r}")
            if key in merged and float(merged[key]) != float(value):
                raise ValueError(f"the rejoin terms disagree on {key}: {merged[key]} vs {value}")
            merged[key] = float(value)
    return RejoinSpec(**merged)


def initial_state(num_envs: int, slots: int) -> Dict[str, jax.Array]:
    return {IN_KEY: jnp.zeros((num_envs, slots), bool), EXIT_KEY: jnp.full((num_envs, slots), NEVER, jnp.int32),
            PAID_KEY: jnp.ones((num_envs, slots), bool)}


def step(spec: RejoinSpec, state: Mapping[str, jax.Array], ref_root_xy: jax.Array, robot_torso_xy: jax.Array, ref_torso_xy: jax.Array,
         centres: jax.Array, halves: jax.Array, placed: jax.Array, step_index: jax.Array, dt: float, yaw: jax.Array | None = None
         ) -> Tuple[jax.Array, jax.Array, Dict[str, jax.Array]]:
    """Return the rejoin count [N], the far flag [N] and the new state.
    centres, halves: [N, K, 2] with halves along each box's own axes, yaw: [N, K] or None."""
    rel = ref_root_xy[:, None, :] - centres
    if yaw is not None:
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        rel = jnp.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]], axis=-1)
    gap_box = jnp.maximum(jnp.abs(rel) - halves, 0.0)
    inside = (jnp.sqrt(jnp.sum(gap_box * gap_box, axis=-1)) < float(spec.radius_m)) & placed
    leaving = state[IN_KEY] & ~inside
    exit_step = jnp.where(leaving, step_index[:, None], state[EXIT_KEY])
    paid = jnp.where(leaving, False, state[PAID_KEY])
    seen = exit_step > NEVER
    since = (step_index[:, None] - exit_step).astype(jnp.float32) * float(dt)
    back = jnp.sqrt(jnp.sum(jnp.square(robot_torso_xy - ref_torso_xy), axis=-1)) < float(spec.gap_m)
    pay = seen & ~paid & ~inside & (since <= float(spec.rejoin_s)) & back[:, None]
    paid = paid | pay | (since > float(spec.rejoin_s))
    far = jnp.any(seen & (since >= float(spec.grace_s)) & (since <= float(spec.far_s)), axis=-1) & ~back
    return jnp.sum(pay.astype(jnp.float32), axis=-1), far.astype(jnp.float32), {IN_KEY: inside, EXIT_KEY: exit_step, PAID_KEY: paid}


def motion_obstacle_rejoin(view: Any, **_: Any) -> jax.Array:
    """Return the count of box passes rejoined on this step. Shape [N]."""
    if getattr(view, "rejoin_count", None) is None:
        raise ValueError("motion_obstacle_rejoin needs the env's rejoin bookkeeping (the room's obstacle slots)")
    return view.rejoin_count


def motion_obstacle_far_after(view: Any, **_: Any) -> jax.Array:
    """Return 1 while the robot is far from the reference after a box pass. Shape [N]."""
    if getattr(view, "far_after", None) is None:
        raise ValueError("motion_obstacle_far_after needs the env's rejoin bookkeeping (the room's obstacle slots)")
    return view.far_after
