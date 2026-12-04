"""Blank the depth image in training while the robot nears a stepping stone (a post in the code)."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import foothold as foothold_module
from forget_me_not.environments.jax import randomization as randomization_module

TERM_BLIND_STRETCH = 1161
LEG_OUT, LEG_HOME = 0, 2  # task command phases of the way out and the way back

ON_KEY = "bs_on"
SLOT_KEY = "bs_slot"  # [N] int32, running slot or -1
CLOCK_KEY = "bs_clock"
DONE_KEY = "bs_done"  # [N, K] bool, slot is spent
EPISODE_KEY = "bs_episode"
STARTS_KEY = "bs_starts"
KEYS = (ON_KEY, SLOT_KEY, CLOCK_KEY, DONE_KEY, EPISODE_KEY, STARTS_KEY)


@dataclasses.dataclass(frozen=True)
class BlindSpec:
    prob: float
    count: Tuple[int, int]
    lead_m: Tuple[float, float]
    max_s: float
    move_speed: float
    pass_m: float
    home_share: float = 0.5
    count_all: bool = False  # a stretch covers the whole way out or back

    @property
    def slots(self) -> int:
        return int(self.count[1])

    @classmethod
    def from_depth(cls, depth: Any) -> Optional["BlindSpec"]:
        if depth is None or not depth.blind_prob > 0.0:
            return None
        return cls(prob=float(depth.blind_prob), count=(int(depth.blind_count[0]), int(depth.blind_count[1])),
                   lead_m=(float(depth.blind_lead_m[0]), float(depth.blind_lead_m[1])), max_s=float(depth.blind_max_s),
                   move_speed=float(depth.blind_move_speed), pass_m=float(depth.blind_pass_m),
                   home_share=float(depth.blind_home_share), count_all=bool(depth.blind_count_all))


def from_cameras(cameras: Mapping[str, Any]) -> Optional[BlindSpec]:
    """Return the blind stretch settings that the cameras share, or None."""
    specs = {name: BlindSpec.from_depth(getattr(camera.noise, "depth", None)) for name, camera in cameras.items() if camera.noise is not None}
    specs = {name: spec for name, spec in specs.items() if spec is not None}
    if not specs:
        return None
    if len(set(specs.values())) != 1:
        raise ValueError(f"depth_noise.blind_*: every camera with blind stretches needs the same ones, got {specs}")
    for name, camera in cameras.items():
        if name in specs and getattr(camera, "rgb", False):
            raise ValueError(f"depth_noise.blind_*: camera '{name}' renders colour; the blind stretches blank the depth only")
    return next(iter(specs.values()))


def initial_state(spec: BlindSpec, num_envs: int) -> Dict[str, jax.Array]:
    return {ON_KEY: jnp.zeros((num_envs,), dtype=bool), SLOT_KEY: jnp.full((num_envs,), -1, dtype=jnp.int32),
            CLOCK_KEY: jnp.zeros((num_envs,), dtype=jnp.int32), DONE_KEY: jnp.zeros((num_envs, spec.slots), dtype=bool),
            EPISODE_KEY: jnp.full((num_envs,), -1, dtype=jnp.int32), STARTS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32)}


def try_keys(internal_state: Mapping[str, Any]) -> jax.Array:
    return randomization_module.term_keys(internal_state[randomization_module.DR_KEY], TERM_BLIND_STRETCH,
                                          internal_state[randomization_module.EPISODE_INDEX_KEY])


def plan(spec: BlindSpec, keys: jax.Array) -> Dict[str, jax.Array]:
    """Draw the blind stretches of an episode from keys [N, 2]. The fields per slot are [N, K]."""
    k = spec.slots
    split = jax.vmap(lambda key: jax.random.split(key, 5))(keys)
    uni = lambda i, shape: jax.vmap(lambda key: jax.random.uniform(key, shape))(split[:, i])  # noqa: E731
    active = uni(0, ()) < spec.prob
    lo, hi = spec.count
    count = jnp.clip(jnp.floor(lo + uni(1, ()) * (hi - lo + 1)), lo, hi).astype(jnp.int32)
    count = jnp.where(active, count, 0)
    used = jnp.arange(k)[None, :] < count[:, None]
    home = uni(3, (k,)) < spec.home_share
    lead = spec.lead_m[0] + (spec.lead_m[1] - spec.lead_m[0]) * uni(4, (k,))
    return {"active": active, "count": count, "used": used, "u": uni(2, (k,)), "leg": jnp.where(home, LEG_HOME, LEG_OUT).astype(jnp.int32),
            "lead": lead}


def post_of(u: jax.Array, post_count: jax.Array) -> jax.Array:
    n = jnp.maximum(post_count, 1)[:, None]
    return jnp.minimum(jnp.floor(u * n.astype(jnp.float32)).astype(jnp.int32), n - 1)


def course_posts(terrain: Any, mjx_model: Any, num_envs: int) -> Dict[str, jax.Array]:
    """Read the posts of the course from the model: centre, half size, yaw cos and sin, count."""
    from forget_me_not.environments.jax.terrain import FIRST_STONE, HIDDEN_STONE_HALF, _per_world

    ids = np.asarray(terrain.box_geom_ids)[FIRST_STONE:]
    centre = _per_world(mjx_model.geom_pos, num_envs)[:, ids]
    half = _per_world(mjx_model.geom_size, num_envs)[:, ids]
    quat = _per_world(mjx_model.geom_quat, num_envs)[:, ids]
    yaw = 2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])
    count = jnp.sum(half[..., 0] > 1.5 * HIDDEN_STONE_HALF, axis=1).astype(jnp.int32)
    return {"centre": centre, "half": half, "cos": jnp.cos(yaw), "sin": jnp.sin(yaw), "count": count}


def _take(a: jax.Array, index: jax.Array) -> jax.Array:
    idx = index.reshape(index.shape + (1,) * (a.ndim - 2))
    return jnp.take_along_axis(a, jnp.broadcast_to(idx, index.shape + a.shape[2:]), axis=1)


def feet_on(posts: Mapping[str, jax.Array], post: jax.Array, sole: jax.Array) -> jax.Array:
    """Return True where a sole point lies on the top of the post of each slot. Shape [N, K]."""
    c, h = _take(posts["centre"], post), _take(posts["half"], post)
    cs, sn = _take(posts["cos"], post), _take(posts["sin"], post)
    px, py, pz = (sole[..., i].reshape(sole.shape[0], -1)[:, :, None] for i in range(3))
    cx, cy, top = c[:, None, :, 0], c[:, None, :, 1], (c[..., 2] + h[..., 2])[:, None, :]
    lx = cs[:, None] * (px - cx) + sn[:, None] * (py - cy)
    ly = cs[:, None] * (py - cy) - sn[:, None] * (px - cx)
    inside = (jnp.abs(lx) <= h[:, None, :, 0]) & (jnp.abs(ly) <= h[:, None, :, 1]) & (pz - top <= foothold_module.CONTACT_M)
    return jnp.any(inside, axis=1)


def update(spec: BlindSpec, state: Mapping[str, Any], drawn: Mapping[str, jax.Array], posts: Mapping[str, jax.Array],
           episode: jax.Array, phase: jax.Array, root_xy: jax.Array, root_speed: jax.Array, goal_xy: jax.Array, sole: jax.Array,
           step_dt: float) -> Dict[str, jax.Array]:
    fresh = episode != state[EPISODE_KEY]
    done = jnp.where(fresh[:, None], False, state[DONE_KEY])
    slot = jnp.where(fresh, -1, state[SLOT_KEY])
    clock = jnp.where(fresh, 0, state[CLOCK_KEY])
    starts = jnp.where(fresh, 0, state[STARTS_KEY])

    post = post_of(drawn["u"], posts["count"])
    centre = _take(posts["centre"], post)[..., :2]
    usable = drawn["used"] & (posts["count"] > 0)[:, None]
    in_leg = phase[:, None] == drawn["leg"]
    on = feet_on(posts, post, sole)
    dist = jnp.sqrt(jnp.sum(jnp.square(root_xy[:, None, :] - centre), axis=-1))
    to_goal_root = jnp.sqrt(jnp.sum(jnp.square(root_xy - goal_xy), axis=-1))[:, None]
    to_goal_post = jnp.sqrt(jnp.sum(jnp.square(centre - goal_xy[:, None, :]), axis=-1))
    ahead = to_goal_root - to_goal_post  # > 0 where the root is before the post
    passed = ahead < -spec.pass_m
    moving = root_speed >= spec.move_speed

    running = slot >= 0
    pick = lambda a: jnp.take_along_axis(a, jnp.maximum(slot, 0)[:, None], axis=1)[:, 0]  # noqa: E731
    max_steps = max(int(round(spec.max_s / float(step_dt))), 1)
    mine = jnp.arange(spec.slots)[None, :] == slot[:, None]
    if spec.count_all:
        end = running & (~pick(in_leg) | (clock >= max_steps))
        done = done | (mine & end[:, None])
        count_p = posts["centre"].shape[1]
        index = jnp.broadcast_to(jnp.arange(count_p, dtype=jnp.int32)[None, :], (root_xy.shape[0], count_p))
        centre_p = posts["centre"][..., :2]
        dist_p = jnp.sqrt(jnp.sum(jnp.square(root_xy[:, None, :] - centre_p), axis=-1))
        ahead_p = to_goal_root - jnp.sqrt(jnp.sum(jnp.square(centre_p - goal_xy[:, None, :]), axis=-1))
        open_p = (index < posts["count"][:, None]) & (ahead_p > 0.0) & ~feet_on(posts, index, sole)
        near = jnp.any(open_p[:, None, :] & (dist_p[:, None, :] <= drawn["lead"][:, :, None]), axis=2)
    else:
        end = running & (pick(on) | pick(passed) | ~pick(in_leg) | (clock >= max_steps))
        done = done | (in_leg & (on | passed)) | (mine & end[:, None])
        near = (dist <= drawn["lead"]) & (ahead > 0.0) & ~on
    slot = jnp.where(end, -1, slot)
    clock = jnp.where(end, 0, clock)

    trigger = usable & ~done & in_leg & near & (moving & ~running)[:, None]
    start = jnp.any(trigger, axis=1)
    slot = jnp.where(start, jnp.argmax(trigger, axis=1).astype(jnp.int32), slot)
    clock = jnp.where(start, 0, jnp.where((slot >= 0) & moving, clock + 1, clock))
    return {ON_KEY: slot >= 0, SLOT_KEY: slot.astype(jnp.int32), CLOCK_KEY: clock.astype(jnp.int32), DONE_KEY: done,
            EPISODE_KEY: jnp.asarray(episode, jnp.int32), STARTS_KEY: (starts + start).astype(jnp.int32)}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {"blind_on": jnp.mean(state[ON_KEY].astype(jnp.float32))}
