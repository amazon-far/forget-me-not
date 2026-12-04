from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Dict, Sequence, Tuple

import jax
import jax.numpy as jnp

GYRO_BIAS_KEY = "gyro_bias"
STREAM = 71
# The actor's gyro observations get the bias. The critic reads the true angular velocity.
TERM = "base_ang_vel"
TERMS = (TERM, "base_ang_vel_step_mean")
GROUP = "actor_obs"


@dataclasses.dataclass(frozen=True)
class GyroBias:
    centre: Tuple[float, float, float]  # rad/s
    half_range: Tuple[float, float, float]  # rad/s, >= 0


def _triple(name: str, value: Sequence[float]) -> Tuple[float, float, float]:
    values = tuple(float(v) for v in value)
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"tracker.{name} must be three finite numbers (deg/s, x y z), got {value!r}")
    return values  # type: ignore[return-value]


def from_degrees(centre_deg_s: Sequence[float] | None, half_range_deg_s: Sequence[float] | None) -> GyroBias | None:
    if centre_deg_s is None:
        if half_range_deg_s is not None:
            raise ValueError("tracker.gyro_bias_range_deg_s needs tracker.gyro_bias_deg_s (the centre)")
        return None
    centre = _triple("gyro_bias_deg_s", centre_deg_s)
    half = _triple("gyro_bias_range_deg_s", half_range_deg_s if half_range_deg_s is not None else (0.0, 0.0, 0.0))
    if any(h < 0.0 for h in half):
        raise ValueError(f"tracker.gyro_bias_range_deg_s is a half-width per axis, >= 0, got {half_range_deg_s!r}")
    return GyroBias(centre=tuple(math.radians(c) for c in centre), half_range=tuple(math.radians(h) for h in half))  # type: ignore[arg-type]


def draw(spec: GyroBias, key: jax.Array, num_envs: int) -> jax.Array:
    unit = jax.random.uniform(key, (int(num_envs), 3), minval=-1.0, maxval=1.0, dtype=jnp.float32)
    return jnp.asarray(spec.centre, jnp.float32)[None, :] + unit * jnp.asarray(spec.half_range, jnp.float32)[None, :]


def initial(num_envs: int) -> jax.Array:
    return jnp.zeros((int(num_envs), 3), jnp.float32)


def biased(rate: jax.Array, bias: jax.Array) -> jax.Array:
    return rate + bias.astype(rate.dtype)


def wrap(fn: Callable[[Any, Dict[str, Any]], jax.Array]) -> Callable[[Any, Dict[str, Any]], jax.Array]:
    """Add the episode's bias to the gyro term fn, before the noise and the scale of the term."""

    def term(view: Any, internal_state: Dict[str, Any]) -> jax.Array:
        return biased(fn(view, internal_state), internal_state[GYRO_BIAS_KEY])

    return term


# Parameters of the locomotion command: the centre and the half-width of the bias per axis (deg/s)
S_PARAMS = ("gyro_bias_deg_s", "gyro_bias_range_deg_s")
S_STREAM = 4971


def spec_from_config(config: Any) -> GyroBias | None:
    term = config.command.setup_terms.get("locomotion_command") if getattr(config, "command", None) is not None else None
    params = (term.params or {}) if term is not None else {}
    return from_degrees(params.get(S_PARAMS[0]), params.get(S_PARAMS[1]))


def bind(groups: Dict[str, Any], spec: GyroBias | None) -> Dict[str, Any]:
    if spec is None:
        return groups
    out, wrapped = {}, 0
    for name, group in groups.items():
        terms = []
        for term in group.terms:
            if term.name in TERMS and term.fn is not None:
                if name == GROUP:
                    term = dataclasses.replace(term, fn=wrap(term.fn))
                    wrapped += 1
                elif name != "critic_obs":
                    raise ValueError(f"gyro_bias_deg_s: group {name!r} reads {term.name}; only actor_obs (biased) and critic_obs (true) are defined")
            terms.append(term)
        out[name] = dataclasses.replace(group, terms=tuple(terms))
    if not wrapped:
        raise ValueError(f"gyro_bias_deg_s: the {GROUP} group has no gyro term ({TERMS}) to bias")
    return out
