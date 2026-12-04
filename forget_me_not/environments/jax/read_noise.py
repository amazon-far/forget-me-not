"""Joint velocity read noise that grows with the joint speed, and the IMU pitch bias."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from holosoma import robot_profile

Groups = Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]]
Preset = Tuple[Tuple[Tuple[float, ...], ...], Tuple[Tuple[float, ...], ...], Optional[Tuple[Tuple[float, float, float], ...]]]
KIND = "read_noise"


def _groups(rms: Dict[str, Any]) -> Groups:
    return {g: (tuple(float(v) for v in row["knots"]), tuple(float(v) for v in row["stds"])) for g, row in rms["groups"].items()}


def _shape(shape: Dict[str, Any]) -> Dict[str, Tuple[float, float, float]]:
    return {g: tuple(float(v) for v in row) for g, row in shape["groups"].items()}  # type: ignore[misc]


def _build(name: str) -> Preset:
    """Return (knots [D, K], stds [D, K], shape [D, 3] or None) of a read-noise data set."""
    data = robot_profile.dataset(name, KIND)
    rms, shape = data["rms"], data["shape"]
    joints = tuple(rms["joint_groups"])
    groups = _groups(rms)
    missing = sorted(set(joints) - set(groups))
    if missing:
        raise ValueError(f"noise_motion {name!r}: the RMS table has no rows for the joint groups {missing}")
    for g, (k, s) in groups.items():
        if len(k) != len(s) or len(k) < 2 or any(b < a for a, b in zip(k, k[1:])):
            raise ValueError(f"noise_motion {name!r}: group {g} needs >= 2 non-decreasing knots and one std per knot")
    out_shape = None
    if shape is not None:
        if tuple(shape["joint_groups"]) != joints:
            raise ValueError(f"noise_motion {name!r}: the shape's joint groups differ from the RMS table's")
        rows = _shape(shape)
        out_shape = tuple(rows[g] for g in joints)
    return tuple(groups[g][0] for g in joints), tuple(groups[g][1] for g in joints), out_shape


_DEFAULT_SETS = {key: robot_profile.value(f"joint_read_noise.{key}") for key in ("table", "table_mix", "table_quiet")}
JOINT_VELOCITY_NOISE_GROUPS: Groups = _groups(robot_profile.dataset(_DEFAULT_SETS["table"], KIND)["rms"])
G1_JOINT_GROUPS: Tuple[str, ...] = tuple(robot_profile.dataset(_DEFAULT_SETS["table"], KIND)["rms"]["joint_groups"])
JOINT_VELOCITY_NOISE_SHAPE: Dict[str, Tuple[float, float, float]] = _shape(robot_profile.dataset(_DEFAULT_SETS["table_mix"], KIND)["shape"])
JOINT_VELOCITY_NOISE_QUIET_GROUPS: Groups = _groups(robot_profile.dataset(_DEFAULT_SETS["table_quiet"], KIND)["rms"])
PRESETS: Dict[str, Preset] = {name: _build(name) for name in robot_profile.dataset_names(KIND)}

# Constants that give each noise its own random stream
MOTION_NOISE_FOLD = 0x5D49
MOTION_WIDE_FOLD = 0x5D4C
MOTION_SCALE_SALT = 0x5D4A
PITCH_BIAS_SALT = 0x5D4B
BIAS_SALT = 0x5D4D


def preset(name: str) -> Preset:
    if name not in PRESETS and name in robot_profile.dataset_names(KIND):
        # A robot profile can register a data set after this module is imported
        PRESETS[name] = _build(name)
    if name not in PRESETS:
        raise ValueError(f"noise_motion: unknown preset {name!r}; known: {sorted(PRESETS)}")
    return PRESETS[name]


def motion_std(value: jax.Array, knots: jax.Array, stds: jax.Array) -> jax.Array:
    """Return the noise standard deviation, linear in |value| between the knots. Shape [N, D]."""
    av = jnp.abs(value)
    return jax.vmap(lambda x, k, s: jnp.interp(x, k, s), in_axes=(1, 0, 0), out_axes=1)(av, knots, stds)


def shape_factor(key: jax.Array, shape: jax.Array, like: jax.Array) -> jax.Array:
    """Return the wide factor with probability p, else the narrow. shape [D, 3]: narrow, p, wide."""
    wide = jax.random.uniform(key, like.shape, like.dtype) < shape[:, 1]
    return jnp.where(wide, shape[:, 2], shape[:, 0])


def pitch_biased(gravity: jax.Array, theta: jax.Array) -> jax.Array:
    """Return the gravity that an IMU reads when turned by theta (rad) about the pelvis y axis."""
    c, s = jnp.cos(theta), jnp.sin(theta)
    gx, gy, gz = gravity[..., 0], gravity[..., 1], gravity[..., 2]
    return jnp.stack([c * gx - s * gz, gy, s * gx + c * gz], axis=-1)
