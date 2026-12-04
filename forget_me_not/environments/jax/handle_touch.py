from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

TERM_NAME = "handle_touch"
TERM_FUNC = "handle_touch"


@dataclasses.dataclass(frozen=True)
class HandleGeoms:
    is_foot: np.ndarray
    is_handle: np.ndarray

    @property
    def counts(self) -> tuple[int, int]:
        return int(np.sum(self.is_foot)), int(np.sum(self.is_handle))


def handle_geoms(mj_model: Any, foot_body_ids: Sequence[int], handle_ids: Sequence[int]) -> HandleGeoms:
    body = np.asarray(mj_model.geom_bodyid)
    collides = (np.asarray(mj_model.geom_contype) != 0) | (np.asarray(mj_model.geom_conaffinity) != 0)
    is_foot = np.isin(body, np.asarray(list(foot_body_ids), dtype=np.int64)) & collides
    is_handle = np.zeros(body.shape, dtype=bool)
    ids = np.asarray(list(handle_ids), dtype=np.int64)
    if ids.size:
        is_handle[ids] = True
    if not np.any(is_foot) or not np.any(is_handle):
        raise ValueError(f"handle_touch: no foot geoms ({int(np.sum(is_foot))}) or no handle geoms ({int(np.sum(is_handle))})")
    if np.any(is_foot & is_handle):
        raise ValueError("handle_touch: a geom is both a foot geom and a handle geom")
    return HandleGeoms(is_foot=is_foot, is_handle=is_handle)


def _contacts(data: Any, num_envs: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return (geom [C, 2], world [C], live [C], dist [C]) of the contacts for both MJX backends."""
    impl = data._impl
    if hasattr(impl, "contact__geom"):
        geom = impl.contact__geom.astype(jnp.int32)
        count = geom.shape[0]
        live = jnp.arange(count) < jnp.reshape(impl.nacon, (-1,))[0]
        return geom, impl.contact__worldid.astype(jnp.int32), live, impl.contact__dist
    contact = impl.contact
    geom = jnp.reshape(contact.geom, (num_envs, -1, 2)).astype(jnp.int32)
    per_world = geom.shape[1]
    count = num_envs * per_world
    world = jnp.repeat(jnp.arange(num_envs, dtype=jnp.int32), per_world)
    first = jnp.asarray(np.broadcast_to(np.asarray(contact.efc_address, dtype=np.int32), (per_world,)))
    return jnp.reshape(geom, (count, 2)), world, jnp.tile(first >= 0, num_envs), jnp.reshape(contact.dist, (count,))


def touching(data: Any, geoms: HandleGeoms, num_envs: int) -> jax.Array:
    geom, world, live, dist = _contacts(data, num_envs)
    ngeom = geoms.is_foot.shape[0]
    g0, g1 = jnp.clip(geom[:, 0], 0, ngeom - 1), jnp.clip(geom[:, 1], 0, ngeom - 1)
    foot, handle = jnp.asarray(geoms.is_foot), jnp.asarray(geoms.is_handle)
    pair = (foot[g0] & handle[g1]) | (foot[g1] & handle[g0])
    hit = live & pair & (dist <= 0.0) & (world >= 0) & (world < num_envs)
    # Contacts without a hit go to a spare segment that is dropped
    segment = jnp.where(hit, jnp.clip(world, 0, num_envs - 1), num_envs)
    return jax.ops.segment_max(hit.astype(jnp.int32), segment, num_segments=num_envs + 1)[:-1] > 0
