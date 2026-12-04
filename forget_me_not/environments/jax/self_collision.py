from __future__ import annotations

import dataclasses
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from holosoma.utils import self_collision as table_module

SELF_CONTACT_KEY = "self_contact_pairs"  # [N] float32
TERM_NAME = "penalty_self_collision"
SELF_CONTACT_CLASS_KEY = "self_contact_classes"  # [N, 4] float32, 0 or 1 per kind
CLASS_NAMES = table_module.CLASS_NAMES
MARGIN_PARAM = "nominal_margin"
DEFAULT_MARGIN = 0.01  # m
REF_EXCLUDE_PARAM = "ref_exclude"  # skip pairs the reference touches
REF_EXCLUDE_MARGIN_PARAM = "ref_exclude_margin"  # gap below which a pair is exempt (m)


@dataclasses.dataclass(frozen=True)
class SphereSet:
    """Collision spheres of the robot parts: S spheres, Q sphere pairs, P part pairs.
    body [S], local [S, 3], radius [S], first [Q], second [Q], pair [Q], pair_class [P]."""

    body: np.ndarray
    local: np.ndarray
    radius: np.ndarray
    first: np.ndarray
    second: np.ndarray
    pair: np.ndarray
    num_pairs: int
    pair_class: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, dtype=np.int32))


SLIM_PARAM = "slim_hands"


def build(mj_model: Any, default_joint_angles: Mapping[str, float] | None, margin: float = DEFAULT_MARGIN,
          slim_hands: bool = False) -> SphereSet:
    table = table_module.sphere_table(mj_model, default_joint_angles, float(margin), table_module.parts(slim_hands))
    return SphereSet(body=table.body, local=table.local, radius=table.radius, first=table.first, second=table.second,
                     pair=table.pair, num_pairs=table.num_pairs, pair_class=table.pair_class)


def margin_of(reward_cfg: Any) -> float | None:
    options = options_of(reward_cfg)
    return None if options is None else options["margin"]


def options_of(reward_cfg: Any) -> dict | None:
    terms = getattr(reward_cfg, "terms", None) or {}
    if TERM_NAME not in terms:
        return None
    params = dict(getattr(terms[TERM_NAME], "params", None) or {})
    options = {"margin": float(params.get(MARGIN_PARAM, DEFAULT_MARGIN)), "slim_hands": bool(params.get(SLIM_PARAM, False)),
               "ref_exclude": bool(params.get(REF_EXCLUDE_PARAM, False)), "ref_exclude_margin": float(params.get(REF_EXCLUDE_MARGIN_PARAM, 0.0))}
    if options["ref_exclude_margin"] < 0.0:
        raise ValueError(f"penalty_self_collision {REF_EXCLUDE_MARGIN_PARAM} must be >= 0 (m), not {options['ref_exclude_margin']!r}")
    if options["ref_exclude_margin"] > 0.0 and not options["ref_exclude"]:
        raise ValueError(f"penalty_self_collision {REF_EXCLUDE_MARGIN_PARAM} widens {REF_EXCLUDE_PARAM}: set {REF_EXCLUDE_PARAM} true")
    return options


def build_from_config(mj_model: Any, config: Any) -> SphereSet | None:
    options = options_of(config.reward)
    if options is None:
        return None
    return build(mj_model, dict(config.robot.init_state.default_joint_angles), options["margin"], options["slim_hands"])


def sphere_centres(xpos: jax.Array, xmat: jax.Array, spheres: SphereSet) -> jax.Array:
    """Return the sphere centres in the world frame, [N, S, 3]."""
    body = jnp.asarray(spheres.body)
    pos = xpos[:, body]
    mat = xmat[:, body].reshape(xpos.shape[0], body.shape[0], 3, 3)
    local = jnp.asarray(spheres.local)
    # The rotation is a sum of products because a matmul can run with reduced precision
    rotated = jnp.stack([mat[..., i, 0] * local[:, 0] + mat[..., i, 1] * local[:, 1] + mat[..., i, 2] * local[:, 2] for i in range(3)], axis=-1)
    return pos + rotated


def pair_contacts(xpos: jax.Array, xmat: jax.Array, spheres: SphereSet) -> jax.Array:
    """Return which counted part pairs touch, [N, P] bool."""
    centres = sphere_centres(xpos, xmat, spheres)
    delta = centres[:, jnp.asarray(spheres.first)] - centres[:, jnp.asarray(spheres.second)]
    distance_sq = jnp.sum(delta * delta, axis=-1)
    reach = jnp.asarray(spheres.radius[spheres.first] + spheres.radius[spheres.second])
    touching = (distance_sq < reach * reach).astype(jnp.int32)  # [N, Q]
    per_pair = jax.ops.segment_max(touching.T, jnp.asarray(spheres.pair), num_segments=spheres.num_pairs)  # [P, N]
    return per_pair.T > 0


def count(data: Any, spheres: SphereSet) -> jax.Array:
    return jnp.sum(pair_contacts(data.xpos, data.xmat, spheres).astype(jnp.float32), axis=-1)


def reference_pair_contacts(body_pos: jax.Array, body_quat_xyzw: jax.Array, slots: np.ndarray, spheres: SphereSet,
                            margin: float = 0.0) -> jax.Array:
    """Return which counted part pairs the reference pose touches, [N, P] bool.
    body_pos [N, B, 3] and body_quat_xyzw [N, B, 4] are in the world frame. margin is in m."""
    slots = jnp.asarray(slots)
    pos = body_pos[:, slots]
    quat = body_quat_xyzw[:, slots]
    local = jnp.broadcast_to(jnp.asarray(spheres.local, dtype=pos.dtype), pos.shape)
    xyz, w = quat[..., :3], quat[..., 3:]

    def cross(a, b):
        return jnp.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                          a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)

    t = cross(xyz, local) * 2.0
    centres = pos + local + w * t + cross(xyz, t)
    delta = centres[:, jnp.asarray(spheres.first)] - centres[:, jnp.asarray(spheres.second)]
    distance_sq = jnp.sum(delta * delta, axis=-1)
    reach = jnp.asarray(spheres.radius[spheres.first] + spheres.radius[spheres.second] + np.float32(margin))
    touching = (distance_sq < reach * reach).astype(jnp.int32)
    per_pair = jax.ops.segment_max(touching.T, jnp.asarray(spheres.pair), num_segments=spheres.num_pairs)
    return per_pair.T > 0


def count_beyond_reference(data: Any, spheres: SphereSet, reference_contacts: jax.Array) -> jax.Array:
    robot = pair_contacts(data.xpos, data.xmat, spheres)
    return jnp.sum((robot & ~reference_contacts).astype(jnp.float32), axis=-1)


def reference_slots(spheres: SphereSet, frame_body_ids: Any) -> np.ndarray:
    """Return the body of each sphere as an index into frame_body_ids, [S] int32."""
    order = {int(body): k for k, body in enumerate(np.asarray(frame_body_ids).tolist())}
    missing = sorted({int(b) for b in np.asarray(spheres.body).tolist()} - set(order))
    if missing:
        raise ValueError(f"penalty_self_collision {REF_EXCLUDE_PARAM}: sphere bodies {missing} are not in the reference's frame table")
    return np.asarray([order[int(b)] for b in np.asarray(spheres.body).tolist()], dtype=np.int32)


def count_and_classes(data: Any, spheres: SphereSet) -> tuple[jax.Array, jax.Array]:
    """Return the count [N] and whether a pair of each kind in CLASS_NAMES touches, [N, 4]."""
    contacts = pair_contacts(data.xpos, data.xmat, spheres)
    kinds = jnp.asarray(spheres.pair_class)
    per_kind = jnp.stack([jnp.any(contacts & (kinds == k)[None, :], axis=-1) for k in range(len(CLASS_NAMES))], axis=-1)
    return jnp.sum(contacts.astype(jnp.float32), axis=-1), per_kind.astype(jnp.float32)


def penalty_self_collision(task: Any, internal_state: Mapping[str, Any], **_: Any) -> jax.Array:
    """Return the number of robot part pairs in contact, [num_envs]."""
    if SELF_CONTACT_KEY not in internal_state:
        raise ValueError("penalty_self_collision needs the environment's self-contact count (internal_state['self_contact_pairs'])")
    return internal_state[SELF_CONTACT_KEY]
