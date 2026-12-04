from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.tracking import touch_margins as touch_margins_module

TERM = "motion_obstacle_limb_near"


@dataclasses.dataclass(frozen=True)
class LimbNearParams:
    range_m: float = 0.30  # distance where the penalty starts
    power: float = 2.0

    def __post_init__(self) -> None:
        if not (self.range_m > 0 and self.power > 0):
            raise ValueError("motion_obstacle_limb_near: range_m > 0 and power > 0")


def limb_near_params(name: str, params: Mapping[str, Any] | None) -> Dict[str, float]:
    allowed = {field.name for field in dataclasses.fields(LimbNearParams)}
    given = dict(params or {})
    unknown = set(given) - allowed
    if unknown:
        raise ValueError(f"reward term {name!r}: unknown params {sorted(unknown)} (allowed {sorted(allowed)})")
    return dataclasses.asdict(LimbNearParams(**{key: float(value) for key, value in given.items()}))


def link_order(body_index: Sequence[int]) -> Tuple[Tuple[int, ...], int]:
    """Return the link of each sphere [S] and the number of links, grouped by the carrying body."""
    unique, inverse = np.unique(np.asarray(body_index), return_inverse=True)
    return tuple(int(i) for i in np.asarray(inverse).reshape(-1)), int(len(unique))


def link_margins(points: jax.Array, radius: jax.Array, centres: jax.Array, halves: jax.Array, placed: jax.Array, yaw: jax.Array | None,
                 order: Sequence[int], links: int) -> jax.Array:
    """Return the least sphere margin of each link to the placed boxes in m. Shape [N, links]."""
    margin = touch_margins_module.sphere_margins(points, radius, centres, halves, placed, yaw)
    return touch_margins_module.body_margins(margin, jnp.asarray(order, dtype=jnp.int32), int(links))


def price(link_margin: jax.Array, range_m: float = 0.30, power: float = 2.0) -> jax.Array:
    return jnp.sum(jnp.clip(1.0 - link_margin / float(range_m), 0.0, 1.0) ** float(power), axis=-1)


def motion_obstacle_limb_near(view: Any, range_m: float = 0.30, power: float = 2.0, order: Sequence[int] = (), links: int = 0,
                              **_: Any) -> jax.Array:
    """Return the penalty sum over links of clip(1 - d / range_m, 0, 1) ** power. Shape [N]."""
    if view.sphere_margin is None:
        raise ValueError("motion_obstacle_limb_near needs the env's sphere margins (TrackingView.sphere_margin)")
    if not links:
        raise ValueError("motion_obstacle_limb_near needs the spheres' link order (limb_near.link_order)")
    margins = touch_margins_module.body_margins(view.sphere_margin, jnp.asarray(order, dtype=jnp.int32), int(links))
    return price(margins, range_m, power)
