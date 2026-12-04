from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.tracking import free_target as ft

OFFSET_KEY = ft.OFFSET_KEY
ROOT_KEY = "ft_prev_root"
LEGS_KEY = "ft_prev_legs"
READY_KEY = "ft_ready"  # [N] bool, False at an episode start
LOG_NAMES: Tuple[str, ...] = ("ft_shift_m", "ft_active_share", "ft_pushing_share", "ft_squeezed_share", "ft_capped_share",
                              "ft_rate_mps", "ft_masked_share", "ft_ref_touch_share", "ft_target_touch_share")
PUSH_KEY = "ft_blocked"
BASE_OFFSET_KEY = "ft_base_offset"
BASE_GAP_KEY = "ft_base_gap"
SUM_KEY = "ft_rebase_sum"
DUE_KEY = "ft_due"  # [N] move still allowed (m), 0 = none
DUE_GAP_KEY = "ft_due_gap"
REBASE_LOG_NAMES: Tuple[str, ...] = ("ft_rebase_try_m", "ft_robot_gap_m")
_MASK_TOL_M = 1.0e-3
_NO_DUE_M = 1.0e6
_FAR_M = 10.0


@dataclasses.dataclass(frozen=True)
class LeafConfig:
    """Settings of tracker.free_target: the target, the limb mask and the odometer's target."""

    target: ft.FreeTargetConfig
    mask_m: float | None = 0.05
    odometer_reference: bool = False  # the learned odometer's target is the plain reference

    def __post_init__(self) -> None:
        if self.mask_m is not None and not float(self.mask_m) >= 0:
            raise ValueError("tracker.free_target.mask_m: None (off) or >= 0")


def leaf_config(value: Mapping[str, Any] | None) -> LeafConfig | None:
    if value is None:
        return None
    raw = dict(value)
    mask = raw.pop("mask_m", 0.05)
    reference = bool(raw.pop("odometer_reference", False))
    return LeafConfig(target=ft.free_target_config(raw), mask_m=None if mask is None else float(mask), odometer_reference=reference)


def odometer_shift(cfg: LeafConfig | None, internal_state: Mapping[str, Any]) -> jax.Array | None:
    """Return the offset [N, 2] that is taken off the learned odometer's target, or None."""
    return internal_state[ft.OFFSET_KEY] if cfg is not None and cfg.odometer_reference else None


def limb_group(body: str) -> int:
    """Return a body's limb group: 0 foot, 1 shin, 2 thigh, 3 pelvis or torso, 4 arm, 5 hand."""
    name = body.lower()
    for key, index in (("ankle", 0), ("knee", 1), ("hip", 2), ("wrist", 5), ("hand", 5), ("palm", 5), ("elbow", 4), ("shoulder", 4)):
        if key in name:
            return index
    return 3


def leg_spheres(sphere_body_names: Sequence[str]) -> np.ndarray:
    index = np.asarray([i for i, body in enumerate(sphere_body_names) if limb_group(str(body)) <= 3], dtype=np.int32)
    if not len(index):
        raise ValueError("tracker.free_target: no robot sphere on the root or the legs")
    return index


def tracked_sets(tracked_bodies: Sequence[str], sphere_body_names: Sequence[str]) -> np.ndarray:
    from forget_me_not.environments.jax.tracking.touch_margins import OAW_BODY_ALIAS, bare

    names = [bare(str(body)) for body in sphere_body_names]
    out = np.zeros((len(tracked_bodies), len(names)), dtype=bool)
    for i, body in enumerate(tracked_bodies):
        own = OAW_BODY_ALIAS.get(bare(str(body)), bare(str(body)))
        out[i] = [name == own for name in names]
        if not out[i].any():
            raise ValueError(f"tracker.free_target: the tracked body {body!r} carries no sphere and has no alias")
    return out


def initial_state(num_envs: int, legs: int, rebase: bool = False) -> Dict[str, jax.Array]:
    state = {OFFSET_KEY: jnp.zeros((num_envs, 2), jnp.float32), ROOT_KEY: jnp.zeros((num_envs, 2), jnp.float32),
             LEGS_KEY: jnp.zeros((num_envs, int(legs), 2), jnp.float32), READY_KEY: jnp.zeros((num_envs,), bool)}
    if rebase:
        state.update({PUSH_KEY: jnp.zeros((num_envs,), bool), BASE_OFFSET_KEY: jnp.zeros((num_envs, 2), jnp.float32),
                      BASE_GAP_KEY: jnp.zeros((num_envs,), jnp.float32), SUM_KEY: jnp.zeros((num_envs,), jnp.float32),
                      DUE_KEY: jnp.zeros((num_envs,), jnp.float32), DUE_GAP_KEY: jnp.zeros((num_envs,), jnp.float32)})
    return state


def log_names(cfg: "LeafConfig | None") -> Tuple[str, ...]:
    if cfg is None:
        return ()
    return LOG_NAMES + (REBASE_LOG_NAMES if cfg.target.rebase_to_robot else ())


def _size(vec: jax.Array) -> jax.Array:
    return jnp.sqrt(jnp.sum(vec * vec, axis=-1))


def advance(cfg: ft.FreeTargetConfig, state: Mapping[str, jax.Array], root_xy: jax.Array, spheres: jax.Array, radius: jax.Array,
            legs: jax.Array, centres: jax.Array, halves: jax.Array, placed: jax.Array, yaw: jax.Array | None,
            dt: float, robot_xy: jax.Array | None = None, jumped: jax.Array | None = None
            ) -> Tuple[Dict[str, jax.Array], jax.Array, jax.Array, Dict[str, jax.Array]]:
    """Return the state update, the offset [N, 2], its rate [N, 2] (m/s) and the solve's info."""
    root_xy = root_xy.astype(jnp.float32)
    leg_points = spheres[:, legs].astype(jnp.float32)
    ready = state[READY_KEY]
    offset = jnp.where(ready[:, None], state[OFFSET_KEY], 0.0)
    ref_delta = root_xy - jnp.where(ready[:, None], state[ROOT_KEY], root_xy)
    point_delta = leg_points[..., :2] - jnp.where(ready[:, None, None], state[LEGS_KEY], leg_points[..., :2])
    if cfg.body:
        new, info = ft.step(cfg, offset, root_xy, leg_points, radius[legs], centres, halves, placed, yaw, ref_delta,
                            jnp.max(_size(point_delta), axis=-1), dt, None, point_delta)
    else:
        new, info = ft.step(cfg, offset, root_xy, None, None, centres, halves, placed, yaw, ref_delta, _size(ref_delta), dt)
    rate = (new - offset) / float(dt)
    update = {OFFSET_KEY: new, ROOT_KEY: root_xy, LEGS_KEY: leg_points[..., :2], READY_KEY: jnp.ones_like(ready)}
    if cfg.rebase_to_robot:
        robot_xy = robot_xy.astype(jnp.float32)
        fresh = ~ready if jumped is None else (~ready | jumped)
        gap_now = _size(robot_xy - root_xy - new)
        base_offset = jnp.where(fresh[:, None], new, state[BASE_OFFSET_KEY])
        base_gap = jnp.where(fresh, jnp.where(info["pushing"], _NO_DUE_M, gap_now), state[BASE_GAP_KEY])
        blocked = state[PUSH_KEY] & ~fresh
        free = ~fresh & ~info["pushing"] & (_size(ref_delta) > 1e-6)
        ends = blocked & free
    # The end of a stretch sets the allowed move, a new step or a new stretch clears it
        due = jnp.where(ends, jnp.minimum(_size(new - base_offset), jnp.maximum(gap_now - base_gap, 0.0)),
                        jnp.where(fresh | info["pushing"], 0.0, state[DUE_KEY]))
        due_gap = jnp.where(ends, base_gap, state[DUE_GAP_KEY])
        limit = jnp.where(free, jnp.minimum(due, jnp.maximum(gap_now - due_gap, 0.0)), 0.0)
        new, moved = ft.rebase(cfg, new, root_xy, robot_xy, limit, ref_delta, centres, halves, placed, yaw)
        due = jnp.where(moved > 0.0, 0.0, due)
        blocked = (blocked & ~ends) | info["pushing"]
        gap_now = _size(robot_xy - root_xy - new)
        total = jnp.where(ready, state[SUM_KEY], 0.0) + moved
        update.update({OFFSET_KEY: new, PUSH_KEY: blocked, BASE_OFFSET_KEY: jnp.where(blocked[:, None], base_offset, new),
                       BASE_GAP_KEY: jnp.where(blocked, base_gap, gap_now), SUM_KEY: total, DUE_KEY: due, DUE_GAP_KEY: due_gap})
        info = {**info, "rebase_sum": total, "robot_gap": gap_now, "rebase_due": due, "rebase_moved": moved}
    return update, new, rate, info


def sphere_margins(spheres: jax.Array, radius: jax.Array, centres: jax.Array, halves: jax.Array, placed: jax.Array,
                   yaw: jax.Array | None, offset: jax.Array | None = None) -> jax.Array:
    """Return each sphere's least margin [N, S] to the placed boxes after a move by offset."""
    from forget_me_not.environments.jax.tracking.touch_margins import sphere_margins as margins

    if offset is not None:
        spheres = spheres.at[..., :2].add(offset[:, None, :])
    return margins(spheres, radius, centres, halves, placed, yaw)


def place_mask(target_margin: jax.Array, sets: jax.Array, mask_m: float) -> jax.Array:
    """Return a mask [N, tracked], 0 where a tracked body's target lies within mask_m of a box."""
    least = jnp.min(jnp.where(sets[None, :, :], target_margin[:, None, :], _FAR_M), axis=-1)
    return (least >= float(mask_m) - _MASK_TOL_M).astype(jnp.float32)


def log_values(shift: jax.Array, rate: jax.Array, info: Mapping[str, jax.Array], mask: jax.Array | None, ref_margin: jax.Array,
               target_margin: jax.Array, legs: jax.Array) -> Dict[str, jax.Array]:
    size = _size(shift)
    share = lambda flag: jnp.mean(flag.astype(jnp.float32))  # noqa: E731
    out = {"ft_shift_m": jnp.mean(size), "ft_active_share": share(size > 1e-6), "ft_pushing_share": share(info["pushing"]),
           "ft_squeezed_share": share(info["squeezed"]), "ft_capped_share": share(info["capped"]), "ft_rate_mps": jnp.mean(_size(rate)),
           "ft_masked_share": jnp.zeros(()) if mask is None else 1.0 - jnp.mean(mask),
           "ft_ref_touch_share": share(jnp.min(ref_margin[:, legs], axis=-1) < 0.0),
           "ft_target_touch_share": share(jnp.min(target_margin[:, legs], axis=-1) < 0.0)}
    if "rebase_sum" in info:
        out.update({"ft_rebase_try_m": jnp.mean(info["rebase_sum"]), "ft_robot_gap_m": jnp.mean(info["robot_gap"])})
    return out
