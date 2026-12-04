from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

NEAR_MISS_TERM = "motion_obstacle_near_miss"
MARGIN_TERM = "obstacle_body_margin"
MARGIN_FUNC = "forget_me_not.managers.observation.terms.tracker:obstacle_body_margin"
FAR_M = 10.0  # margin where no obstacle is placed (m)
TOUCH_GROUPS: Tuple[str, ...] = ("hands_arms", "feet_shins", "trunk_hips")
GROUP_PARTS: Mapping[str, Tuple[str, ...]] = {"hands_arms": ("shoulder", "elbow", "wrist", "hand", "palm", "rubber"),
                                              "feet_shins": ("ankle", "foot", "knee"),
                                              "trunk_hips": ("pelvis", "waist", "torso", "head", "imu", "logo", "hip")}
INFO_PREFIX = "TouchGroup/"
INFO_KEYS: Tuple[str, ...] = tuple(f"{INFO_PREFIX}{group}" for group in TOUCH_GROUPS)


@dataclasses.dataclass(frozen=True)
class NearMissParams:
    margin_m: float = 0.10
    power: float = 1.0

    def __post_init__(self) -> None:
        if not (self.margin_m > 0 and self.power > 0):
            raise ValueError("motion_obstacle_near_miss: margin_m > 0 and power > 0")


def near_miss_params(name: str, params: Mapping[str, Any] | None) -> Dict[str, float]:
    allowed = {field.name for field in dataclasses.fields(NearMissParams)}
    given = dict(params or {})
    unknown = set(given) - allowed
    if unknown:
        raise ValueError(f"reward term {name!r}: unknown params {sorted(unknown)} (allowed {sorted(allowed)})")
    return dataclasses.asdict(NearMissParams(**{key: float(value) for key, value in given.items()}))


def bare(name: str) -> str:
    return name[len("robot_"):] if name.startswith("robot_") else name


def group_of(body_name: str) -> int:
    name = bare(body_name).lower()
    for index, group in enumerate(TOUCH_GROUPS):
        if any(part in name for part in GROUP_PARTS[group]):
            return index
    raise ValueError(f"touch_margins: the body {body_name!r} is in no touch group ({dict(GROUP_PARTS)})")


def sphere_bodies(robot_body_names: Sequence[str], body_index: np.ndarray) -> Tuple[str, ...]:
    return tuple(bare(str(robot_body_names[int(index)])) for index in np.asarray(body_index))


def body_order(bodies: Sequence[str], sphere_body_names: Sequence[str]) -> np.ndarray:
    names = [bare(str(body)) for body in bodies]
    missing = sorted({body for body in sphere_body_names if body not in names})
    if missing:
        raise ValueError(f"obstacle_body_margin: the bodies param lacks the sphere bodies {missing}")
    empty = sorted(set(names) - set(sphere_body_names))
    if empty:
        raise ValueError(f"obstacle_body_margin: the bodies {empty} carry no robot sphere")
    if len(set(names)) != len(names):
        raise ValueError("obstacle_body_margin: a body is listed twice")
    return np.asarray([names.index(body) for body in sphere_body_names], dtype=np.int32)


def sphere_margins(points: jax.Array, radius: jax.Array, centres: jax.Array, halves: jax.Array, placed: jax.Array,
                   yaw: jax.Array | None) -> jax.Array:
    """Return the distance of each sphere to the nearest obstacle minus its radius. Shape [N, S]."""
    from forget_me_not.environments.jax.tracking import obstacles as obstacles_module

    gap = obstacles_module.box_distance(points, centres, halves, yaw) - radius[None, :, None]
    gap = jnp.where(placed[:, None, :], gap, FAR_M)
    return jnp.min(gap, axis=-1)


def body_margins(sphere_margin: jax.Array, order: jax.Array, bodies: int) -> jax.Array:
    onehot = jax.nn.one_hot(order, bodies, dtype=bool)
    return jnp.min(jnp.where(onehot[None, :, :], sphere_margin[:, :, None], FAR_M), axis=1)


def margin_observation(view: Any, order: jax.Array, bodies: int, clip_m: float = 0.5) -> jax.Array:
    if view.sphere_margin is None:
        raise ValueError("obstacle_body_margin needs the env's sphere margins (TrackingView.sphere_margin)")
    return jnp.clip(body_margins(view.sphere_margin, order, bodies), 0.0, float(clip_m))


def motion_obstacle_near_miss(view: Any, margin_m: float = 0.10, power: float = 1.0, **_: Any) -> jax.Array:
    if view.sphere_margin is None:
        raise ValueError("motion_obstacle_near_miss needs the env's sphere margins (TrackingView.sphere_margin)")
    least = jnp.min(view.sphere_margin, axis=-1)
    return jnp.clip(1.0 - least / float(margin_m), 0.0, 1.0) ** float(power)


def touch_groups(sphere_margin: jax.Array, group_index: jax.Array, touched: jax.Array) -> jax.Array:
    onehot = jax.nn.one_hot(group_index, len(TOUCH_GROUPS), dtype=bool)
    contact = sphere_margin < 0.0
    hit = jnp.any(contact[:, :, None] & onehot[None, :, :], axis=1)
    return (hit & touched[:, None]).astype(jnp.float32)


def info(groups: jax.Array) -> Dict[str, jax.Array]:
    return {key: groups[:, index] for index, key in enumerate(INFO_KEYS)}


def zero_info(num_envs: int) -> Dict[str, jax.Array]:
    return {key: jnp.zeros((num_envs,), dtype=jnp.float32) for key in INFO_KEYS}


def body_partners(bodies: Sequence[str]) -> np.ndarray:
    """Return for each body the index of its mirror body on the other side."""
    names = [bare(str(body)) for body in bodies]

    def partner(name: str) -> str:
        if name.startswith("left_"):
            return "right_" + name[len("left_"):]
        if name.startswith("right_"):
            return "left_" + name[len("right_"):]
        return name

    missing = sorted({partner(name) for name in names} - set(names))
    if missing:
        raise KeyError(f"obstacle_body_margin: the bodies param lacks the mirror partners {missing}")
    return np.asarray([names.index(partner(name)) for name in names], dtype=np.int32)


# Obstacle-aware weights (oaw): the tracking rewards of a body fade near an obstacle

# A tracked body without spheres uses the spheres of this body
OAW_BODY_ALIAS: Mapping[str, str] = {"left_shoulder_roll_link": "left_shoulder_yaw_link", "right_shoulder_roll_link": "right_shoulder_yaw_link"}
# Part of a joint name and the bodies that this joint moves, {s} is left or right
OAW_JOINT_BODIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("hip", ("{s}_hip_roll_link", "{s}_knee_link", "{s}_ankle_roll_link")),
    ("knee", ("{s}_knee_link", "{s}_ankle_roll_link")),
    ("ankle", ("{s}_ankle_roll_link",)),
    ("shoulder", ("{s}_shoulder_yaw_link", "{s}_elbow_link", "{s}_wrist_yaw_link")),
    ("elbow", ("{s}_elbow_link", "{s}_wrist_yaw_link")),
    ("wrist", ("{s}_wrist_yaw_link",)),
    ("waist", ("torso_link",)),
)


def oaw_body_sets(tracked_bodies: Sequence[str], sphere_bodies: Sequence[str]) -> np.ndarray:
    names = [bare(b) for b in sphere_bodies]
    out = np.zeros((len(tracked_bodies), len(names)), dtype=bool)
    for i, body in enumerate(tracked_bodies):
        own = OAW_BODY_ALIAS.get(bare(body), bare(body))
        if own not in names:
            raise ValueError(f"oaw: the tracked body {body!r} carries no sphere and has no alias")
        out[i, names.index(own)] = True
    return out


def oaw_joint_sets(joint_names: Sequence[str], sphere_bodies: Sequence[str]) -> np.ndarray:
    names = [bare(b) for b in sphere_bodies]
    out = np.zeros((len(joint_names), len(names)), dtype=bool)
    for j, joint in enumerate(joint_names):
        side = "left" if joint.startswith("left_") else ("right" if joint.startswith("right_") else "")
        rest = joint[len(side) + 1:] if side else joint
        match = next((bodies for part, bodies in OAW_JOINT_BODIES if rest.startswith(part)), None)
        if match is None:
            raise ValueError(f"oaw: the joint {joint!r} moves no listed body")
        for body in match:
            name = body.format(s=side) if "{s}" in body else body
            if name not in names:
                raise ValueError(f"oaw: the joint {joint!r} moves {name!r}, which carries no sphere")
            out[j, names.index(name)] = True
    return out


def oaw_fades(sphere_margin: jax.Array, order: jax.Array, bodies: int, body_sets: jax.Array, joint_sets: jax.Array,
              margin_m: float) -> Tuple[jax.Array, jax.Array]:
    """Return the fade factors of the tracked bodies [N, tracked] and of the joints [N, joints]."""
    per_body = body_margins(sphere_margin, order, bodies)

    def least(sets):
        return jnp.min(jnp.where(sets[None, :, :], per_body[:, None, :], FAR_M), axis=-1)

    fade = lambda m: jnp.clip(m / float(margin_m), 0.0, 1.0)  # noqa: E731
    return fade(least(body_sets)), fade(least(joint_sets))


def faded_exp(squared: jax.Array, fade: jax.Array, sigma: float) -> jax.Array:
    """Return the exponential reward of the faded mean squared error, scaled by the mean fade."""
    total = jnp.sum(fade, axis=-1)
    mean = jnp.sum(fade * squared, axis=-1) / jnp.maximum(total, 1e-6)
    return (total / squared.shape[-1]) * jnp.exp(-mean / sigma**2)
