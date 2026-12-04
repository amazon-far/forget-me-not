"""Termination rule that ends an episode when the robot makes no progress toward its goal."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

TERM_NAME = "no_progress"
TERM_FUNC = "no_progress"

REF_KEY = "prog_ref"  # distance to the goal at the start of the window (m)
STEPS_KEY = "prog_steps"
GOAL_KEY = "prog_goal"
PHASE_KEY = "prog_phase"
MAX_KEY = "prog_max"
KEYS = (REF_KEY, STEPS_KEY, GOAL_KEY, PHASE_KEY, MAX_KEY)

GOAL_JUMP_M = 0.05  # a goal that moves more is a new goal
ARRIVAL_SLACK_M = 0.05


@dataclasses.dataclass(frozen=True)
class ProgressParams:
    distance: float = 0.3  # progress that each window of seconds needs (m)
    seconds: float = 5.0
    pay_gate_start_s: float = 0.0
    pay_gate_end_s: float = 0.0  # window age at which the gate reaches 0 (s), 0 = no gate

    def window_steps(self, dt: float) -> int:
        return int(math.ceil(float(self.seconds) / float(dt) - 1e-9))

    @property
    def gated(self) -> bool:
        return float(self.pay_gate_end_s) > 0.0


def params_from_term(params: Mapping[str, Any] | None) -> ProgressParams:
    known = {f.name for f in dataclasses.fields(ProgressParams)}
    given = dict(params or {})
    unknown = set(given) - known
    if unknown:
        raise ValueError(f"{TERM_NAME}: unknown params {sorted(unknown)}")
    out = ProgressParams(**{k: float(v) for k, v in given.items()})
    if not (out.distance > 0.0 and out.seconds > 0.0):
        raise ValueError(f"{TERM_NAME}: distance and seconds must be > 0, got {out}")
    if out.gated and not (0.0 <= out.pay_gate_start_s < out.pay_gate_end_s <= out.seconds):
        raise ValueError(f"{TERM_NAME}: the progress gate needs 0 <= pay_gate_start_s < pay_gate_end_s <= seconds, got {out}")
    if not out.gated and out.pay_gate_start_s != 0.0:
        raise ValueError(f"{TERM_NAME}: pay_gate_start_s without pay_gate_end_s (the gate is off), got {out}")
    return out


GATE_KEEP_TERMS = ("progress_pay",)


def pay_gate(p: ProgressParams, steps: jax.Array, dt: float) -> jax.Array:
    if not p.gated:
        return jnp.ones(steps.shape, dtype=jnp.float32)
    age = steps.astype(jnp.float32) * float(dt)
    span = float(p.pay_gate_end_s) - float(p.pay_gate_start_s)
    return jnp.clip((float(p.pay_gate_end_s) - age) / span, 0.0, 1.0).astype(jnp.float32)


def gate_reward(p: ProgressParams, reward: Any, steps: jax.Array, dt: float) -> Any:
    """Scale the positive rewards by the gate, except the terms in GATE_KEEP_TERMS."""
    if not p.gated:
        return reward
    gate = pay_gate(p, steps, dt)
    keep = jnp.zeros_like(reward.total)
    scaled = {}
    for name, value in reward.scaled.items():
        if name in GATE_KEEP_TERMS:
            keep = keep + value
            scaled[name] = value
        else:
            scaled[name] = jnp.where(value > 0.0, value * gate, value)
    total = reward.total - (1.0 - gate) * jnp.maximum(reward.total - keep, 0.0)
    return dataclasses.replace(reward, total=total.astype(reward.total.dtype), scaled=scaled)


def off_radius(spec: Any, phase: jax.Array) -> jax.Array:
    """Return the radius around the goal within which the rule is off, in m. Shape [N]."""
    before = float(spec.pick_radius) if float(spec.pick_radius) > 0.0 else float(spec.goal_tolerance)
    after = (float(spec.home_radius) if float(spec.home_radius) > 0.0
             else float(spec.home_stop_tolerance) if float(spec.home_stop_tolerance) > 0.0 else float(spec.goal_tolerance))
    return jnp.where(phase <= 1, before, after).astype(jnp.float32)


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {REF_KEY: jnp.zeros((n,), dtype=jnp.float32), STEPS_KEY: jnp.zeros((n,), dtype=jnp.int32),
            GOAL_KEY: jnp.zeros((n, 2), dtype=jnp.float32), PHASE_KEY: jnp.full((n,), -1, dtype=jnp.int32),
            MAX_KEY: jnp.zeros((n,), dtype=jnp.int32)}


def running(told_xy: jax.Array, exempt: jax.Array) -> jax.Array:
    from forget_me_not.environments.jax import curriculum as curriculum_module  # noqa: PLC0415

    speed = jnp.sqrt(jnp.sum(told_xy[:, :2] * told_xy[:, :2], axis=-1))
    return (speed > curriculum_module.STAND_TOLD_M_S) & ~exempt


def update(p: ProgressParams, state: Mapping[str, jax.Array], distance: jax.Array, goal_xy: jax.Array, phase: jax.Array,
           run: jax.Array, off: jax.Array, window_steps: int) -> tuple[Dict[str, jax.Array], jax.Array]:
    ref = state[REF_KEY]
    jumped = (phase != state[PHASE_KEY]) | (jnp.sqrt(jnp.sum(jnp.square(goal_xy - state[GOAL_KEY]), axis=-1)) > GOAL_JUMP_M)
    fresh = ~run | jumped
    # Near the goal, the needed progress is the distance that is left to the off radius
    need = jnp.clip(ref - off, 0.0, float(p.distance))
    progressed = ((ref - distance) >= need) | (distance <= off + ARRIVAL_SLACK_M)
    restart = fresh | progressed
    steps = jnp.where(restart, 0, state[STEPS_KEY] + 1).astype(jnp.int32)
    fired = run & ~restart & (steps >= int(window_steps))
    new = {REF_KEY: jnp.where(restart, distance, ref).astype(jnp.float32), STEPS_KEY: steps,
           GOAL_KEY: jnp.where(restart[:, None], goal_xy, state[GOAL_KEY]).astype(jnp.float32),
           PHASE_KEY: jnp.where(restart, phase, state[PHASE_KEY]).astype(jnp.int32),
           MAX_KEY: jnp.maximum(state[MAX_KEY], steps).astype(jnp.int32)}
    return new, fired
