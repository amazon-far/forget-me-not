from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

CONFIG_KEY = "failstart"
RING_INT, RING_FLOAT, RING_INDEX = "fs_ring_int", "fs_ring_float", "fs_ring_index"
RING_REL, RING_CENTRE, RING_HALF, RING_YAW = "fs_ring_rel", "fs_ring_centre", "fs_ring_half", "fs_ring_yaw"
RING_PTR, RING_COUNT = "fs_ring_ptr", "fs_ring_count"
PICK_KEY, ENTRY_KEY, ACTIVE_KEY, T0_KEY = "fs_pick", "fs_entry", "fs_active", "fs_t0"
STREAM = 5021
LOG_NAMES = ("failstart/active", "failstart/ring_fill", "failstart/pushed")


@dataclasses.dataclass(frozen=True)
class FailStartConfig:
    """Settings of the restarts from states just before the policy's own failures."""

    share: float = 0.25
    lead_s: float = 4.0  # start this long before the failure
    ring: int = 1021  # stored states, must differ from num_envs
    push_per_step: int = 8
    clear_m: float = 0.7

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.share) <= 1.0:
            raise ValueError("tracker.failstart.share in [0, 1]")
        if not (float(self.lead_s) >= 0.0 and float(self.clear_m) >= 0.0):
            raise ValueError("tracker.failstart: lead_s and clear_m >= 0")
        if int(self.ring) < 2 or int(self.push_per_step) < 1:
            raise ValueError("tracker.failstart: ring >= 2 and push_per_step >= 1")


def failstart_config(value: Mapping[str, Any] | None) -> FailStartConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(FailStartConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.failstart settings {sorted(unknown)}")
    for name in ("ring", "push_per_step"):
        if name in raw:
            raw[name] = int(raw[name])
    for name in ("share", "lead_s", "clear_m"):
        if name in raw:
            raw[name] = float(raw[name])
    return FailStartConfig(**raw)


def check_ring_size(cfg: FailStartConfig, num_envs: int) -> None:
    if int(cfg.ring) == int(num_envs):
        raise ValueError(f"tracker.failstart.ring {cfg.ring} equals the world count: the merged reset would merge it per world")


def initial_state(cfg: FailStartConfig, num_envs: int, pieces: int, slots: int, index_bins: int) -> Dict[str, jax.Array]:
    K = int(cfg.ring)
    out = {RING_INT: jnp.zeros((K, pieces, 4), jnp.int32), RING_FLOAT: jnp.zeros((K, pieces, 5), jnp.float32),
           RING_REL: jnp.zeros((K,), jnp.int32), RING_CENTRE: jnp.zeros((K, slots, 3), jnp.float32),
           RING_HALF: jnp.zeros((K, slots, 3), jnp.float32), RING_YAW: jnp.zeros((K, slots), jnp.float32),
           RING_PTR: jnp.zeros((), jnp.int32), RING_COUNT: jnp.zeros((), jnp.int32),
           PICK_KEY: jnp.zeros((num_envs,), bool), ENTRY_KEY: jnp.zeros((num_envs,), jnp.int32),
           ACTIVE_KEY: jnp.zeros((num_envs,), bool), T0_KEY: jnp.zeros((num_envs,), jnp.int32)}
    if index_bins:
        out[RING_INDEX] = jnp.zeros((K, index_bins), jnp.int32)
    return out


def push(cfg: FailStartConfig, state: Dict[str, Any], fail: jax.Array, ints: jax.Array, floats: jax.Array, index: jax.Array | None,
         rel_fail: jax.Array, centres: jax.Array, halves: jax.Array, yaw: jax.Array) -> Dict[str, jax.Array]:
    K, B = int(cfg.ring), min(int(cfg.push_per_step), int(fail.shape[0]))
    order = jnp.argsort((~fail).astype(jnp.int32), stable=True)[:B]
    take = fail[order]
    slot = (state[RING_PTR] + jnp.cumsum(take.astype(jnp.int32)) - 1) % K
    slot = jnp.where(take, slot, K)  # index K is out of range and is dropped
    out = {}

    def put(key, value):
        out[key] = state[key].at[slot].set(value[order], mode="drop")

    put(RING_INT, ints)
    put(RING_FLOAT, floats)
    if index is not None and RING_INDEX in state:
        put(RING_INDEX, index)
    put(RING_REL, rel_fail.astype(jnp.int32))
    put(RING_CENTRE, centres.astype(jnp.float32))
    put(RING_HALF, halves.astype(jnp.float32))
    put(RING_YAW, yaw.astype(jnp.float32))
    n = jnp.sum(take.astype(jnp.int32))
    out[RING_PTR] = (state[RING_PTR] + n) % K
    out[RING_COUNT] = jnp.minimum(state[RING_COUNT] + n, K)
    return out


def pick(cfg: FailStartConfig, state: Dict[str, Any], done: jax.Array, key: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the environments [N] that restart from a stored state and that state's index [N]."""
    num = int(done.shape[0])
    u_key, e_key = jax.random.split(jax.random.fold_in(key, STREAM))
    count = state[RING_COUNT]
    chosen = done & (jax.random.uniform(u_key, (num,)) < float(cfg.share)) & (count > 0)
    entry = jnp.floor(jax.random.uniform(e_key, (num,)) * jnp.maximum(count, 1).astype(jnp.float32)).astype(jnp.int32)
    entry = jnp.clip(entry, 0, jnp.maximum(count - 1, 0))
    return chosen, entry


def transplant(state: Dict[str, Any], chosen: jax.Array, entry: jax.Array, int_key: str, float_key: str, index_key: str | None) -> Dict[str, jax.Array]:
    """Return the chain rows with the chosen environments' rows replaced by stored states."""
    out = {int_key: jnp.where(chosen[:, None, None], state[RING_INT][entry], state[int_key]),
           float_key: jnp.where(chosen[:, None, None], state[RING_FLOAT][entry], state[float_key])}
    if index_key is not None and index_key in state and RING_INDEX in state:
        out[index_key] = jnp.where(chosen[:, None], state[RING_INDEX][entry], state[index_key])
    return out


def clear(body_pos: jax.Array, centres: jax.Array, halves: jax.Array, yaw: jax.Array, clear_m: float, distance_fn) -> jax.Array:
    d = distance_fn(body_pos, centres, halves, yaw)
    placed = centres[..., 2] > -1.0
    return ~jnp.any((d < float(clear_m)) & placed[:, None, :], axis=(1, 2))
