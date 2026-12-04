from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.tracking import dense_room as dense_room_module
from forget_me_not.environments.jax.tracking import near_obstacles as lt_near_module

PARK_CENTRE = lt_near_module.PARK_CENTRE
PARK_HALF = lt_near_module.PARK_HALF
DEFAULT_FAMILIES = lt_near_module.DEFAULT_FAMILIES

# Keys of the state arrays. Each array has the shape [N, slots] unless noted.
APPROACH_KEY = "po_approach"  # frame index, -1 for a parked obstacle
IN_PATH_KEY = "po_in_path"
MET_KEY = "po_met"
TOUCHED_KEY = "po_touched"
DETOUR_KEY = "po_detour"
BEFORE_KEY = "po_detour_before"
BEFORE_SET_KEY = "po_detour_before_set"
EMA_KEY = "po_ema"  # [len(EMA_NAMES)]
EMA_NAMES = ("po_placed", "po_in_share", "po_met_in", "po_met_beside", "po_avoided_in", "po_avoided_beside", "po_touch_rate",
             "po_avoid_rate_in", "po_avoid_rate_beside", "po_detour_in_m", "po_detour_beside_m", "po_none_share")
LOG_NAMES = EMA_NAMES
EVAL_NAMES = ("met_in", "avoided_in", "met_beside", "avoided_beside", "detour_in_m", "detour_beside_m", "placed")
EMA_TRIES = 2000.0


@dataclasses.dataclass(frozen=True)
class PathObstacleConfig:
    """Settings of tracker.path_obstacles: obstacles on and beside the path of the reference."""

    per_s: float = 0.1  # obstacles per second of the reference motion
    min_count: int = 1
    in_path_share: float = 0.4
    clearance_m: Tuple[float, float] = (0.3, 1.0)  # gap range of an obstacle beside the path
    body_radius_m: float = 0.35  # radius of the disc that stands for the reference
    start_gap_m: float = 1.5
    min_delay_s: float = 3.0
    tail_s: float = 1.0  # no obstacle this long before the end of the motion
    min_box_gap_m: float = 0.5
    walk_speed_mps: float = 0.3  # obstacles go where the reference walks at least this fast
    anchor_candidates: int = 8
    path_stride: int = 10
    met_after_s: float = 1.0  # an obstacle counts as met this long after the approach
    detour_window_s: float = 2.0  # the detour is measured this long before and after the approach
    families: Tuple[Mapping[str, Any], ...] = DEFAULT_FAMILIES
    start_gap_move: bool = False  # move an obstacle that is too near to the start along the path
    detour_net: bool = False
    off_path_gap_m: float | None = None  # None = off, parks obstacles nearer to the path than this
    off_path_tries: int = 1
    room: dense_room_module.RoomConfig | None = None
    seen_first: dense_room_module.SeenFirstConfig | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.in_path_share <= 1.0:
            raise ValueError("tracker.path_obstacles.in_path_share must lie in [0, 1]")
        if self.clearance_m[0] < 0 or self.clearance_m[1] < self.clearance_m[0]:
            raise ValueError("tracker.path_obstacles.clearance_m: [lo, hi] with 0 <= lo <= hi")
        if self.path_stride < 1 or self.anchor_candidates < 1 or self.min_count < 0:
            raise ValueError("tracker.path_obstacles: path_stride and anchor_candidates positive, min_count >= 0")
        if self.off_path_gap_m is not None and not float(self.off_path_gap_m) >= 0.0:
            raise ValueError("tracker.path_obstacles.off_path_gap_m: None (off) or >= 0")
        if int(self.off_path_tries) < 1 or (int(self.off_path_tries) > 1 and self.off_path_gap_m is None):
            raise ValueError("tracker.path_obstacles.off_path_tries: >= 1, and > 1 only with off_path_gap_m")
        if self.seen_first is not None and self.room is None:
            raise ValueError("tracker.path_obstacles.seen_first: the fair rule is the dense room's (set tracker.path_obstacles.room)")
        if self.room is not None and self.off_path_gap_m is not None:
            raise ValueError("tracker.path_obstacles.room: the dense room has its own placement (off_path_gap_m must be None)")


def path_obstacle_config(value: Mapping[str, Any] | None) -> PathObstacleConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(PathObstacleConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.path_obstacles settings {sorted(unknown)}")
    if "clearance_m" in raw:
        raw["clearance_m"] = tuple(float(v) for v in raw["clearance_m"])
    if "families" in raw:
        raw["families"] = tuple({k: (tuple(float(x) for x in v) if k in ("lo", "hi") else v) for k, v in dict(f).items()} for f in raw["families"])
    if "room" in raw:
        raw["room"] = dense_room_module.room_config(raw["room"])
    if "seen_first" in raw:
        raw["seen_first"] = dense_room_module.seen_first_config(raw["seen_first"])
    return PathObstacleConfig(**raw)


def _point_box_2d(points: jax.Array, centre: jax.Array, half: jax.Array) -> jax.Array:
    gap = jnp.maximum(jnp.abs(points - centre) - half, 0.0)
    return jnp.sqrt(jnp.sum(gap * gap, axis=-1))


def _box_box_2d(c1, h1, c2, h2) -> jax.Array:
    gap = jnp.maximum(jnp.abs(c1 - c2) - h1 - h2, 0.0)
    return jnp.sqrt(jnp.sum(gap * gap, axis=-1))


def window_path(frames: Any, root_body: int, t0: jax.Array, t1: jax.Array, stride: int, samples: int) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return xy [N, S, 2], frame [N, S] and valid [N, S] of the reference pelvis path."""
    offsets = jnp.arange(samples, dtype=jnp.int32) * int(stride)
    frame = t0[:, None] + offsets[None, :]
    valid = frame <= t1[:, None]
    frame = jnp.minimum(frame, t1[:, None])
    xy = frames.body_pos_w[frame, root_body][..., :2]
    return xy, frame, valid


def draw(cfg: PathObstacleConfig, key: jax.Array, xy: jax.Array, frame: jax.Array, valid: jax.Array, fps: float, slots: int,
         ) -> Dict[str, jax.Array]:
    """Draw the obstacles of each episode along the path of the reference.
    Returns centres, halves: [N, slots, 3], in_path, placed: [N, slots],
    approach: [N, slots] frame index or -1 for a parked obstacle."""
    n, S = xy.shape[0], xy.shape[1]
    stride = int(cfg.path_stride)
    t0 = frame[:, 0]
    last_valid = jnp.sum(valid, axis=1) - 1
    window_s = last_valid.astype(jnp.float32) * stride / float(fps)
    count = jnp.clip(jnp.ceil(window_s * float(cfg.per_s)).astype(jnp.int32), int(cfg.min_count), int(slots))
    lo_s, hi_s = float(cfg.min_delay_s), window_s - float(cfg.tail_s)
    room = hi_s > lo_s
    count = jnp.where(room, count, 0)
    keys = jax.random.split(key, 8)
    A = int(cfg.anchor_candidates)
    C = int(cfg.off_path_tries)
    V = slots * C
    k = (jnp.arange(V) // C).astype(jnp.float32)
    seg = (hi_s - lo_s) / jnp.maximum(count, 1).astype(jnp.float32)
    u = jax.random.uniform(keys[0], (n, V, A))
    at_s = lo_s + (k[None, :, None] + u) * seg[:, None, None]
    idx = jnp.clip(jnp.round(at_s * float(fps) / stride).astype(jnp.int32), 1, jnp.maximum(last_valid - 1, 1)[:, None, None])
    gather = lambda arr, i: jnp.take_along_axis(arr, i.reshape(n, -1, *([1] * (arr.ndim - 2))), axis=1).reshape(i.shape + arr.shape[2:])  # noqa: E731
    p_prev, p_next = gather(xy, idx - 1), gather(xy, idx + 1)
    walk = p_next - p_prev
    speed = jnp.sqrt(jnp.sum(walk * walk, axis=-1)) * float(fps) / (2.0 * stride)
    good = speed >= float(cfg.walk_speed_mps)
    pick = jnp.where(jnp.any(good, axis=-1), jnp.argmax(good, axis=-1), jnp.argmax(speed, axis=-1))
    a_idx = jnp.take_along_axis(idx, pick[..., None], axis=-1)[..., 0]
    a_walk = jnp.take_along_axis(walk, pick[..., None, None], axis=2)[..., 0, :]
    anchor = gather(xy, a_idx)
    along_x = jnp.abs(a_walk[..., 0]) >= jnp.abs(a_walk[..., 1])
    fam = cfg.families
    weights = jnp.log(jnp.asarray([float(f["weight"]) for f in fam]))
    f_idx = jax.random.categorical(keys[1], weights, shape=(n, V))
    # The three sizes of a family are length, thickness and height
    lo = jnp.asarray([f["lo"] for f in fam], jnp.float32)[f_idx]
    hi = jnp.asarray([f["hi"] for f in fam], jnp.float32)[f_idx]
    size = lo + jax.random.uniform(keys[2], (n, V, 3)) * (hi - lo)
    wall = jnp.asarray([bool(f.get("wall", True)) for f in fam])[f_idx]
    length, thick, height = size[..., 0], jnp.where(wall, size[..., 1], size[..., 0]), size[..., 2]
    on = jax.random.uniform(keys[3], (n, V)) < float(cfg.in_path_share)
    # A wall beside the path lies along the walking direction. A wall on the path lies across it.
    along_half = jnp.where(on, thick / 2.0, length / 2.0)
    across_half = jnp.where(on, length / 2.0, thick / 2.0)
    half_xy = jnp.where(along_x[..., None], jnp.stack([along_half, across_half], -1), jnp.stack([across_half, along_half], -1))
    side = jnp.where(jax.random.uniform(keys[4], (n, V)) < 0.5, -1.0, 1.0)
    clearance = float(cfg.clearance_m[0]) + jax.random.uniform(keys[5], (n, V)) * float(cfg.clearance_m[1] - cfg.clearance_m[0])
    offset = side * (clearance + float(cfg.body_radius_m) + across_half)
    across_unit = jnp.where(along_x[..., None], jnp.asarray([0.0, 1.0]), jnp.asarray([1.0, 0.0]))
    centre_xy = anchor + jnp.where(on[..., None], 0.0, offset[..., None] * across_unit)
    start = xy[:, 0]
    need = float(cfg.start_gap_m) + float(cfg.body_radius_m)
    gap0 = _point_box_2d(start[:, None, :], centre_xy, half_xy)
    start_ok = gap0 >= need
    if cfg.start_gap_move:
        shift = centre_xy - anchor
        cand = xy[:, None, :, :] + shift[:, :, None, :]
        cand_gap = _point_box_2d(start[:, None, None, :], cand, half_xy[:, :, None, :])
        sample = jnp.arange(S)[None, None, :]
        ok_at = (cand_gap >= need) & valid[:, None, :] & (sample >= a_idx[..., None]) & (sample <= jnp.maximum(last_valid - 1, 1)[:, None, None])
        found = jnp.any(ok_at, axis=-1)
        j = jnp.argmax(ok_at, axis=-1)
        move = ~start_ok & found
        new_anchor = jnp.take_along_axis(xy, j[..., None].repeat(2, axis=-1), axis=1)
        centre_xy = jnp.where(move[..., None], new_anchor + shift, centre_xy)
        a_idx = jnp.where(move, j, a_idx)
        start_ok = start_ok | move
    if C > 1:
        # Keep the first candidate of each obstacle that is far from the start and from the path
        gap_all = _point_box_2d(xy[:, None, :, :], centre_xy[:, :, None, :], half_xy[:, :, None, :])
        near_path = (gap_all < float(cfg.body_radius_m) + float(cfg.off_path_gap_m)) & valid[:, None, :]
        ok = (start_ok & ~jnp.any(near_path, axis=-1)).reshape(n, slots, C)
        first = jnp.argmax(ok, axis=-1)

        def chosen(arr):
            arr = arr.reshape((n, slots, C) + arr.shape[2:])
            return jnp.take_along_axis(arr, first.reshape((n, slots, 1) + (1,) * (arr.ndim - 3)), axis=2)[:, :, 0]

        centre_xy, half_xy, a_idx, height = chosen(centre_xy), chosen(half_xy), chosen(a_idx), chosen(height)
        start_ok = jnp.any(ok, axis=-1)
    # Obstacle 0 moves to a place beside the start when it is too near to the start
    axis_draw = jax.random.randint(keys[6], (n,), 0, 4)
    dirs = jnp.asarray([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])[axis_draw]
    reach = jnp.sum(jnp.abs(dirs) * half_xy[:, 0], axis=-1)
    fallback = start + dirs * (need + reach + 0.05)[:, None]
    use_fallback = ~start_ok[:, 0]
    centre_xy = centre_xy.at[:, 0].set(jnp.where(use_fallback[:, None], fallback, centre_xy[:, 0]))
    start_ok = start_ok.at[:, 0].set(True)
    active = (jnp.arange(slots)[None, :] < count[:, None]) & start_ok
    if cfg.off_path_gap_m is not None:
        gap_all = _point_box_2d(xy[:, None, :, :], centre_xy[:, :, None, :], half_xy[:, :, None, :])
        near_path = (gap_all < float(cfg.body_radius_m) + float(cfg.off_path_gap_m)) & valid[:, None, :]
        active = active & ~jnp.any(near_path, axis=-1)
    keep = []
    for s in range(slots):
        ok = active[:, s]
        for r in range(s):
            gap = _box_box_2d(centre_xy[:, s], half_xy[:, s], centre_xy[:, r], half_xy[:, r])
            ok = ok & (~keep[r] | (gap >= float(cfg.min_box_gap_m)))
        keep.append(ok)
    placed = jnp.stack(keep, axis=1)
    # An obstacle is on the path when the reference comes within body_radius_m of it
    dist = _point_box_2d(xy[:, None, :, :], centre_xy[:, :, None, :], half_xy[:, :, None, :])
    inside = (dist < float(cfg.body_radius_m)) & valid[:, None, :] & (jnp.arange(S) > 0)[None, None, :]
    crossed = jnp.any(inside, axis=-1)
    first = jnp.argmax(inside, axis=-1)
    in_path = placed & crossed
    approach_idx = jnp.where(in_path, first, a_idx)
    approach = jnp.where(placed, jnp.take_along_axis(frame, approach_idx, axis=1), -1).astype(jnp.int32)
    centres = jnp.concatenate([centre_xy, (height / 2.0)[..., None]], axis=-1)
    halves = jnp.concatenate([half_xy, (height / 2.0)[..., None]], axis=-1)
    centres = jnp.where(placed[..., None], centres, jnp.asarray(PARK_CENTRE, jnp.float32))
    halves = jnp.where(placed[..., None], halves, float(PARK_HALF))
    return {"centres": centres, "halves": halves, "approach": approach, "in_path": in_path, "placed": placed}


def initial_state(num_envs: int, slots: int) -> Dict[str, jax.Array]:
    return {APPROACH_KEY: jnp.full((num_envs, slots), -1, jnp.int32), IN_PATH_KEY: jnp.zeros((num_envs, slots), bool),
            MET_KEY: jnp.zeros((num_envs, slots), bool), TOUCHED_KEY: jnp.zeros((num_envs, slots), bool),
            DETOUR_KEY: jnp.zeros((num_envs, slots), jnp.float32), EMA_KEY: jnp.zeros((len(EMA_NAMES),), jnp.float32),
            BEFORE_KEY: jnp.zeros((num_envs, slots), jnp.float32), BEFORE_SET_KEY: jnp.zeros((num_envs, slots), bool)}


def reset_state(drawn: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    shape = drawn["approach"].shape
    return {APPROACH_KEY: drawn["approach"], IN_PATH_KEY: drawn["in_path"], MET_KEY: jnp.zeros(shape, bool),
            TOUCHED_KEY: jnp.zeros(shape, bool), DETOUR_KEY: jnp.zeros(shape, jnp.float32),
            BEFORE_KEY: jnp.zeros(shape, jnp.float32), BEFORE_SET_KEY: jnp.zeros(shape, bool)}


def step(cfg: PathObstacleConfig, internal_state: Mapping[str, Any], time: jax.Array, touched: jax.Array, robot_xy: jax.Array, ref_xy: jax.Array,
         fps: float) -> Dict[str, jax.Array]:
    """Update the met, touched and detour state of each obstacle.
    time: [N] frame index, touched: [N, slots], robot_xy, ref_xy: [N, 2] pelvis positions."""
    approach = internal_state[APPROACH_KEY]
    placed = approach >= 0
    window = int(round(float(cfg.detour_window_s) * fps))
    near = placed & (jnp.abs(time[:, None] - approach) <= window)
    gap = jnp.sqrt(jnp.sum((robot_xy - ref_xy) ** 2, axis=-1))[:, None]
    detour = jnp.where(near, jnp.maximum(internal_state[DETOUR_KEY], gap), internal_state[DETOUR_KEY])
    touched_all = internal_state[TOUCHED_KEY] | (touched & placed)
    met = internal_state[MET_KEY] | (placed & ((time[:, None] >= approach + int(round(float(cfg.met_after_s) * fps))) | touched_all))
    out = {MET_KEY: met, TOUCHED_KEY: touched_all, DETOUR_KEY: detour}
    if cfg.detour_net:
        started = placed & (time[:, None] >= approach - window)
        first = started & ~internal_state[BEFORE_SET_KEY]
        out[BEFORE_KEY] = jnp.where(first, jnp.broadcast_to(gap, first.shape), internal_state[BEFORE_KEY])
        out[BEFORE_SET_KEY] = internal_state[BEFORE_SET_KEY] | started
    return out


def try_counts(internal_state: Mapping[str, Any], net: bool = False) -> Dict[str, jax.Array]:
    """Return the obstacle counts of the current episode of each environment, [N] each."""
    placed = internal_state[APPROACH_KEY] >= 0
    on = internal_state[IN_PATH_KEY] & placed
    beside = placed & ~on
    met, touched, detour = internal_state[MET_KEY], internal_state[TOUCHED_KEY], internal_state[DETOUR_KEY]
    if net:
        detour = jnp.maximum(detour - internal_state[BEFORE_KEY], 0.0)
    f = lambda m: jnp.sum(m.astype(jnp.float32), axis=-1)  # noqa: E731
    met_in, met_beside = f(met & on), f(met & beside)
    return {"placed": f(placed), "in": f(on), "met_in": met_in, "met_beside": met_beside, "avoided_in": f(met & on & ~touched),
            "avoided_beside": f(met & beside & ~touched), "touched": f(met & touched),
            "detour_in_m": jnp.sum(jnp.where(met & on, detour, 0.0), -1) / jnp.maximum(met_in, 1.0),
            "detour_beside_m": jnp.sum(jnp.where(met & beside, detour, 0.0), -1) / jnp.maximum(met_beside, 1.0),
            "detour_in_sum": jnp.sum(jnp.where(met & on, detour, 0.0), -1), "detour_beside_sum": jnp.sum(jnp.where(met & beside, detour, 0.0), -1)}


def episode_end(internal_state: Mapping[str, Any], done: jax.Array, episode_length: jax.Array, net: bool = False) -> jax.Array:
    """Return the updated averages of EMA_NAMES after the finished episodes."""
    counts = try_counts(internal_state, net)
    finished = done & (episode_length > 0)
    n = jnp.sum(finished).astype(jnp.float32)
    s = lambda name: jnp.sum(jnp.where(finished, counts[name], 0.0))  # noqa: E731
    placed, on = s("placed"), s("in")
    met_in, met_b, av_in, av_b = s("met_in"), s("met_beside"), s("avoided_in"), s("avoided_beside")
    touched = s("touched")
    none = jnp.sum(jnp.where(finished, (counts["placed"] == 0).astype(jnp.float32), 0.0))
    values = {
        "po_placed": (placed, n), "po_in_share": (on, placed), "po_met_in": (met_in, n), "po_met_beside": (met_b, n),
        "po_avoided_in": (av_in, n), "po_avoided_beside": (av_b, n), "po_touch_rate": (touched, met_in + met_b),
        "po_avoid_rate_in": (av_in, met_in), "po_avoid_rate_beside": (av_b, met_b),
        "po_detour_in_m": (s("detour_in_sum"), met_in), "po_detour_beside_m": (s("detour_beside_sum"), met_b), "po_none_share": (none, n),
    }
    old = internal_state[EMA_KEY]
    out = []
    for k, name in enumerate(EMA_NAMES):
        total, weight = values[name]
        w = jnp.minimum(weight / EMA_TRIES, 1.0)
        out.append(jnp.where(weight > 0, old[k] * (1.0 - w) + w * total / jnp.maximum(weight, 1e-6), old[k]))
    return jnp.stack(out)


def log_values(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    ema = internal_state[EMA_KEY]
    return {name: ema[k] for k, name in enumerate(EMA_NAMES)}
