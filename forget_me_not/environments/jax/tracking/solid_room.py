from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

CONFIG_KEY = "solid_room"
GOES_ON_KEY = "solid_goes_on"
QUIET_KEY = "solid_quiet"  # time steps since the last touch
STREAM = 5011
TERM = "solid_goes_on"
TERM_FUNC = f"forget_me_not.managers.observation.terms.tracker:{TERM}"
LOG_NAMES = ("solid/goes_on_share", "solid/onset", "solid/in_contact")


@dataclasses.dataclass(frozen=True)
class SolidRoomConfig:
    """A share of the episodes continues after the robot touches an obstacle."""

    share: float = 0.5
    rearm_s: float = 0.1  # time without a touch before a touch counts as new (s)
    eval_share: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.share) <= 1.0 and 0.0 <= float(self.eval_share) <= 1.0):
            raise ValueError("tracker.solid_room: share and eval_share in [0, 1]")
        if not float(self.rearm_s) >= 0.0:
            raise ValueError("tracker.solid_room.rearm_s >= 0")


def solid_room_config(value: Mapping[str, Any] | None) -> SolidRoomConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(SolidRoomConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.solid_room settings {sorted(unknown)}")
    return SolidRoomConfig(**{k: float(v) for k, v in raw.items()})


def rearm_steps(cfg: SolidRoomConfig, dt: float) -> int:
    return max(int(round(float(cfg.rearm_s) / float(dt))), 1)


def initial_state(num_envs: int, rearm: int) -> Dict[str, jax.Array]:
    return {GOES_ON_KEY: jnp.zeros((num_envs,), dtype=bool), QUIET_KEY: jnp.full((num_envs,), int(rearm), dtype=jnp.int32)}


def draw(cfg: SolidRoomConfig, key: jax.Array, num_envs: int, evaluating: bool, rearm: int) -> Dict[str, jax.Array]:
    share = float(cfg.eval_share if evaluating else cfg.share)
    goes_on = jax.random.uniform(jax.random.fold_in(key, STREAM), (num_envs,)) < share
    return {GOES_ON_KEY: goes_on, QUIET_KEY: jnp.full((num_envs,), int(rearm), dtype=jnp.int32)}


def ending(touch: jax.Array, internal_state: Dict[str, Any]) -> jax.Array:
    return touch & ~internal_state[GOES_ON_KEY]


def step(touch: jax.Array, internal_state: Dict[str, Any], rearm: int) -> tuple[jax.Array, Dict[str, jax.Array]]:
    goes_on = internal_state[GOES_ON_KEY]
    quiet = internal_state[QUIET_KEY]
    onset = goes_on & touch & (quiet >= int(rearm))
    quiet = jnp.where(touch, 0, jnp.minimum(quiet + 1, int(rearm))).astype(jnp.int32)
    logs = {"solid/goes_on_share": jnp.mean(goes_on.astype(jnp.float32)), "solid/onset": jnp.mean(onset.astype(jnp.float32)),
            "solid/in_contact": jnp.mean((goes_on & touch).astype(jnp.float32))}
    return onset, {QUIET_KEY: quiet, **logs}


def goes_on_term(internal_state: Dict[str, Any]) -> jax.Array:
    return internal_state[GOES_ON_KEY].astype(jnp.float32)[:, None]
