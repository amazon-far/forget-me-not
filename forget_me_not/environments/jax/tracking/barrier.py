"""Reward terms for tracking among obstacles: velocity barrier, stall cost and obstacle field."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

BARRIER_TERM = "motion_obstacle_barrier"
STALL_TERM = "motion_reference_stall"
FIELD_TERM = "motion_obstacle_field"
TERMS = (BARRIER_TERM, STALL_TERM, FIELD_TERM)
BOX_TERMS = (BARRIER_TERM, FIELD_TERM)
# State keys of the time-averaged planar velocities (m/s)
ROBOT_V_KEY = "stall_robot_v"
REF_V_KEY = "stall_ref_v"
PARKED_GAP = 1.0e3  # gap of a box that is not placed (m)


@dataclasses.dataclass(frozen=True)
class BarrierParams:
    alpha_per_s: float = 2.0
    margin_m: float = 0.1

    def __post_init__(self) -> None:
        if not (self.alpha_per_s > 0 and self.margin_m >= 0):
            raise ValueError("motion_obstacle_barrier: alpha_per_s > 0 and margin_m >= 0")


@dataclasses.dataclass(frozen=True)
class FieldParams:
    range_m: float = 0.4
    repulse: float = 2.0
    attract_m: float = 1.0
    speed_mps: float = 0.1

    def __post_init__(self) -> None:
        if not (self.range_m > 0 and self.repulse >= 0 and self.attract_m >= 0 and self.speed_mps >= 0):
            raise ValueError("motion_obstacle_field: range_m > 0, repulse, attract_m and speed_mps >= 0")


@dataclasses.dataclass(frozen=True)
class StallParams:
    ref_speed_mps: float = 0.3
    robot_speed_mps: float = 0.1
    gap_m: float = 0.3

    def __post_init__(self) -> None:
        if not (self.ref_speed_mps >= 0 and self.robot_speed_mps >= 0 and self.gap_m >= 0):
            raise ValueError("motion_reference_stall: ref_speed_mps, robot_speed_mps and gap_m >= 0")


@dataclasses.dataclass(frozen=True)
class StallSpec:
    tau_s: float = 0.5  # averaging time (s), 0 = none

    def __post_init__(self) -> None:
        if not self.tau_s >= 0:
            raise ValueError("motion_reference_stall: tau_s >= 0")


def _fields(cls) -> set:
    return {f.name for f in dataclasses.fields(cls)}


def barrier_params(name: str, params: Mapping[str, Any] | None) -> Dict[str, float]:
    params = dict(params or {})
    unknown = set(params) - _fields(BarrierParams)
    if unknown:
        raise ValueError(f"reward term {name!r}: unknown barrier settings {sorted(unknown)}")
    return dataclasses.asdict(BarrierParams(**{k: float(v) for k, v in params.items()}))


def field_params(name: str, params: Mapping[str, Any] | None) -> Dict[str, float]:
    params = dict(params or {})
    unknown = set(params) - _fields(FieldParams)
    if unknown:
        raise ValueError(f"reward term {name!r}: unknown field settings {sorted(unknown)}")
    return dataclasses.asdict(FieldParams(**{k: float(v) for k, v in params.items()}))


def stall_params(name: str, params: Mapping[str, Any] | None) -> Dict[str, float]:
    params = {k: v for k, v in dict(params or {}).items() if k != "tau_s"}
    unknown = set(params) - _fields(StallParams)
    if unknown:
        raise ValueError(f"reward term {name!r}: unknown stall settings {sorted(unknown)}")
    return dataclasses.asdict(StallParams(**{k: float(v) for k, v in params.items()}))


def stall_spec(terms: Mapping[str, Mapping[str, Any] | None]) -> StallSpec | None:
    if not terms:
        return None
    taus = {float(dict(p or {}).get("tau_s", StallSpec.tau_s)) for p in terms.values()}
    if len(taus) != 1:
        raise ValueError(f"the stall terms disagree on tau_s: {sorted(taus)}")
    return StallSpec(tau_s=taus.pop())


def nearest_normals(points: jax.Array, radius: jax.Array, centres: jax.Array, halves: jax.Array, placed: jax.Array, yaw: jax.Array | None
                    ) -> tuple[jax.Array, jax.Array]:
    """Return each box's smallest gap to a collision sphere and the planar unit direction to it."""
    from forget_me_not.environments.jax.tracking import obstacles as obstacles_module

    # gap has the shape [num_envs, spheres, boxes]
    gap = obstacles_module.box_distance(points, centres, halves, yaw) - radius[None, :, None]
    nearest = jnp.argmin(gap, axis=1)
    least = jnp.take_along_axis(gap, nearest[:, None, :], axis=1)[:, 0]
    p = jnp.take_along_axis(points, jnp.broadcast_to(nearest[..., None], nearest.shape + (3,)), axis=1)
    d = p - centres
    if yaw is None:
        cos, sin = jnp.ones_like(d[..., 0]), jnp.zeros_like(d[..., 0])
    else:
        cos, sin = jnp.cos(yaw), jnp.sin(yaw)
    lx, ly = cos * d[..., 0] + sin * d[..., 1], -sin * d[..., 0] + cos * d[..., 1]
    ex = lx - jnp.clip(lx, -halves[..., 0], halves[..., 0])
    ey = ly - jnp.clip(ly, -halves[..., 1], halves[..., 1])
    ez = d[..., 2] - jnp.clip(d[..., 2], -halves[..., 2], halves[..., 2])
    size = jnp.sqrt(ex * ex + ey * ey + ez * ez)
    unit = jnp.where(size > 1e-9, 1.0 / jnp.maximum(size, 1e-9), 0.0)
    normal = jnp.stack([(cos * ex - sin * ey) * unit, (sin * ex + cos * ey) * unit], axis=-1)
    return jnp.where(placed, least, PARKED_GAP), jnp.where(placed[..., None], normal, 0.0)


def closing_excess(gap: jax.Array, normal_xy: jax.Array, velocity_xy: jax.Array, alpha_per_s: float, margin_m: float) -> jax.Array:
    toward = -jnp.sum(normal_xy * velocity_xy[:, None, :], axis=-1)
    allowed = float(alpha_per_s) * jnp.maximum(gap - float(margin_m), 0.0)
    return jnp.max(jnp.maximum(toward - allowed, 0.0), axis=-1)


def motion_obstacle_barrier(view: Any, alpha_per_s: float = 2.0, margin_m: float = 0.1, **_: Any) -> jax.Array:
    """Return the pelvis speed toward a box above alpha_per_s * max(gap - margin_m, 0), in m/s."""
    if getattr(view, "obstacle_normal_xy", None) is None:
        raise ValueError("motion_obstacle_barrier needs the env's box gaps (the room's obstacle slots)")
    return closing_excess(view.obstacle_gap, view.obstacle_normal_xy, view.root_lin_vel[:, :2], alpha_per_s, margin_m)


def field_alignment(gap: jax.Array, normal_xy: jax.Array, velocity_xy: jax.Array, robot_torso_xy: jax.Array, ref_torso_xy: jax.Array,
                    range_m: float = 0.4, repulse: float = 2.0, attract_m: float = 1.0, speed_mps: float = 0.1) -> jax.Array:
    weight = float(repulse) * jnp.maximum(1.0 - gap / float(range_m), 0.0)
    field = jnp.sum(weight[..., None] * normal_xy, axis=1)
    if attract_m > 0:
        to_ref = ref_torso_xy - robot_torso_xy
        dist = jnp.sqrt(jnp.sum(to_ref * to_ref, axis=-1, keepdims=True))
        field = field + to_ref / jnp.maximum(dist, 1e-9) * jnp.minimum(dist / float(attract_m), 1.0)
    size = jnp.sqrt(jnp.sum(field * field, axis=-1))
    speed = jnp.sqrt(jnp.sum(velocity_xy * velocity_xy, axis=-1))
    cos = jnp.sum(field * velocity_xy, axis=-1) / jnp.maximum(size * speed, 1e-9)
    return jnp.where((speed > float(speed_mps)) & (size > 1e-6), cos * jnp.minimum(size, 1.0), 0.0)


def motion_obstacle_field(view: Any, range_m: float = 0.4, repulse: float = 2.0, attract_m: float = 1.0, speed_mps: float = 0.1, **_: Any) -> jax.Array:
    """Reward a pelvis velocity that points away from near boxes and toward the reference."""
    if getattr(view, "obstacle_normal_xy", None) is None:
        raise ValueError("motion_obstacle_field needs the env's box gaps (the room's obstacle slots)")
    return field_alignment(view.obstacle_gap, view.obstacle_normal_xy, view.root_lin_vel[:, :2], view.robot_ref_pos[:, :2],
                           view.reference.ref_pos[:, :2], range_m, repulse, attract_m, speed_mps)


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {ROBOT_V_KEY: jnp.zeros((num_envs, 2), jnp.float32), REF_V_KEY: jnp.zeros((num_envs, 2), jnp.float32)}


def update(spec: StallSpec, state: Mapping[str, jax.Array], robot_v_xy: jax.Array, ref_v_xy: jax.Array, dt: float) -> Dict[str, jax.Array]:
    k = 1.0 if spec.tau_s <= 0 else min(float(dt) / float(spec.tau_s), 1.0)
    return {ROBOT_V_KEY: state[ROBOT_V_KEY] + k * (robot_v_xy - state[ROBOT_V_KEY]),
            REF_V_KEY: state[REF_V_KEY] + k * (ref_v_xy - state[REF_V_KEY])}


def stalled(robot_v: jax.Array, ref_v: jax.Array, robot_torso_xy: jax.Array, ref_torso_xy: jax.Array, ref_speed_mps: float = 0.3,
            robot_speed_mps: float = 0.1, gap_m: float = 0.3) -> jax.Array:
    ref_moves = jnp.sqrt(jnp.sum(jnp.square(ref_v), axis=-1)) > float(ref_speed_mps)
    robot_still = jnp.sqrt(jnp.sum(jnp.square(robot_v), axis=-1)) < float(robot_speed_mps)
    away = jnp.sqrt(jnp.sum(jnp.square(robot_torso_xy - ref_torso_xy), axis=-1)) > float(gap_m)
    return (ref_moves & robot_still & away).astype(jnp.float32)


def motion_reference_stall(view: Any, ref_speed_mps: float = 0.3, robot_speed_mps: float = 0.1, gap_m: float = 0.3, **_: Any) -> jax.Array:
    """Return 1 where the reference moves but the robot is slow and far from the reference."""
    if getattr(view, "stall_robot_v", None) is None:
        raise ValueError("motion_reference_stall needs the env's averaged velocities")
    return stalled(view.stall_robot_v, view.stall_ref_v, view.robot_ref_pos[:, :2], view.reference.ref_pos[:, :2], ref_speed_mps,
                   robot_speed_mps, gap_m)
