from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

CONFIG_KEY = "zgate"
EMA_KEY = "zgate_ema"
LOG_NAMES = ("zgate/threshold", "zgate/ema")
CROUCH_EMA_KEY, OVER_KEY = "zgate_ema_crouch", "zgate_over"
LOG_NAMES_V2 = ("zgate/threshold_crouch", "zgate/ema_crouch", "zgate/crouch_share")


@dataclasses.dataclass(frozen=True)
class ZGateConfig:
    """Settings of the torso-height ending whose threshold follows the measured height error."""

    floor_m: float = 0.25
    factor: float = 5.0  # threshold = factor x the error's EMA
    ema_steps: float = 2000.0
    crouch_z_m: float | None = None  # crouch below this pelvis z, None = off
    crouch_factor: float = 1.5
    persist_s: float = 0.0  # time above the gate before the ending

    def __post_init__(self) -> None:
        if not (float(self.floor_m) > 0.0 and float(self.factor) > 0.0 and float(self.ema_steps) >= 1.0):
            raise ValueError("tracker.zgate: floor_m > 0, factor > 0, ema_steps >= 1")
        if self.crouch_z_m is not None and not (float(self.crouch_z_m) > 0.0 and float(self.crouch_factor) >= 1.0):
            raise ValueError("tracker.zgate: crouch_z_m > 0 and crouch_factor >= 1")
        if float(self.persist_s) < 0.0 or (float(self.persist_s) > 0.0 and self.crouch_z_m is None):
            raise ValueError("tracker.zgate.persist_s >= 0, and only with crouch_z_m")

    @property
    def v2(self) -> bool:
        return self.crouch_z_m is not None


def zgate_config(value: Mapping[str, Any] | None) -> ZGateConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(ZGateConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.zgate settings {sorted(unknown)}")
    return ZGateConfig(**{k: (None if v is None else float(v)) for k, v in raw.items()})


def initial_state(cfg: ZGateConfig, ceiling_m: float, num_envs: int = 0) -> Dict[str, jax.Array]:
    out = {EMA_KEY: jnp.asarray(float(ceiling_m) / float(cfg.factor), jnp.float32)}
    if cfg.v2:
        out[CROUCH_EMA_KEY] = jnp.asarray(float(ceiling_m) / float(cfg.crouch_factor), jnp.float32)
        out[OVER_KEY] = jnp.zeros((int(num_envs),), jnp.int32)
    return out


def ending_v2(cfg: ZGateConfig, internal_state: Dict[str, Any], height_error: jax.Array, ref_root_z: jax.Array, ceiling_m: float,
              persist_steps: int) -> Tuple[jax.Array, jax.Array]:
    """Return the torso-height ending [N] and the steps in a row above the gate's threshold [N]."""
    crouch = ref_root_z < float(cfg.crouch_z_m)
    thr_w = jnp.clip(float(cfg.factor) * internal_state[EMA_KEY], float(cfg.floor_m), float(ceiling_m))
    thr_c = jnp.clip(float(cfg.crouch_factor) * internal_state[CROUCH_EMA_KEY], float(cfg.floor_m), float(ceiling_m))
    above = height_error > jnp.where(crouch, thr_c, thr_w)
    over = jnp.where(above, internal_state[OVER_KEY] + 1, 0).astype(jnp.int32)
    bad = (height_error > float(ceiling_m)) | (over >= max(int(persist_steps), 1))
    return bad, over


def update_v2(cfg: ZGateConfig, internal_state: Dict[str, Any], height_error: jax.Array, ref_root_z: jax.Array,
              ceiling_m: float) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array]]:
    rate = 1.0 / float(cfg.ema_steps)
    crouch = (ref_root_z < float(cfg.crouch_z_m)).astype(jnp.float32)
    n_c, n_w = jnp.sum(crouch), jnp.sum(1.0 - crouch)
    mean_c = jnp.sum(height_error * crouch) / jnp.maximum(n_c, 1.0)
    mean_w = jnp.sum(height_error * (1.0 - crouch)) / jnp.maximum(n_w, 1.0)
    ema_w = jnp.where(n_w > 0, (1.0 - rate) * internal_state[EMA_KEY] + rate * mean_w, internal_state[EMA_KEY])
    ema_c = jnp.where(n_c > 0, (1.0 - rate) * internal_state[CROUCH_EMA_KEY] + rate * mean_c, internal_state[CROUCH_EMA_KEY])
    out = {EMA_KEY: ema_w.astype(jnp.float32), CROUCH_EMA_KEY: ema_c.astype(jnp.float32)}
    logs = {"zgate/threshold": jnp.clip(float(cfg.factor) * ema_w, float(cfg.floor_m), float(ceiling_m)), "zgate/ema": ema_w,
            "zgate/threshold_crouch": jnp.clip(float(cfg.crouch_factor) * ema_c, float(cfg.floor_m), float(ceiling_m)),
            "zgate/ema_crouch": ema_c, "zgate/crouch_share": jnp.mean(crouch)}
    return out, logs


def threshold(cfg: ZGateConfig, internal_state: Dict[str, Any], ceiling_m: float) -> jax.Array:
    return jnp.clip(float(cfg.factor) * internal_state[EMA_KEY], float(cfg.floor_m), float(ceiling_m))


def update(cfg: ZGateConfig, internal_state: Dict[str, Any], height_error: jax.Array, ceiling_m: float) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array]]:
    rate = 1.0 / float(cfg.ema_steps)
    ema = (1.0 - rate) * internal_state[EMA_KEY] + rate * jnp.mean(height_error)
    out = {EMA_KEY: ema.astype(jnp.float32)}
    logs = {"zgate/threshold": jnp.clip(float(cfg.factor) * ema, float(cfg.floor_m), float(ceiling_m)), "zgate/ema": ema}
    return out, logs
