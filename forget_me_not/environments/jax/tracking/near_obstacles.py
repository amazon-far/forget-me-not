"""Obstacles of tracker.long_horizon.near: walls and boxes that stand near the path of the reference."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import os
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

PARK_CENTRE = (0.0, 0.0, -5.0)  # a parked obstacle lies under the floor
PARK_HALF = 0.05
FAR_M = 99.0  # gap to a parked obstacle
PLACEMENTS = ("left", "right", "ahead")
APPROACH_SEARCH_S = 1.5
SPEED_HALF_S = 0.25
JITTER_M = 0.5
PUSH_MAX_M = 4.0
PUSH_STEPS = 16
COARSE = 5
BUILD_THREADS = 8

# The sizes lo and hi are full lengths in the order length, thickness, height
DEFAULT_FAMILIES: Tuple[Mapping[str, Any], ...] = (
    {"name": "long_wall", "weight": 0.4, "lo": (1.5, 0.1, 1.0), "hi": (3.0, 0.2, 2.0), "wall": True},
    {"name": "short_wall", "weight": 0.2, "lo": (0.6, 0.1, 0.8), "hi": (1.2, 0.25, 1.5), "wall": True},
    {"name": "box", "weight": 0.4, "lo": (0.3, 0.3, 0.3), "hi": (0.5, 0.5, 0.6), "wall": False},
)

LEVEL_KEY = "lt_near_level"
STREAK_KEY = "lt_near_streak"
BLOCK_FINISHED_KEY = "lt_near_block_finished"
BLOCK_MET_KEY = "lt_near_block_met"
BLOCK_TOUCHED_KEY = "lt_near_block_touched"
RATE_KEY = "lt_near_touch_rate"
MET_SHARE_KEY = "lt_near_met_share"
LEAST_KEY = "lt_near_least_gap"  # [N, slots], m
CLEARANCE_KEY = "lt_near_clearance"  # [N], m
APPROACH_KEY = "lt_near_approach"  # [N, slots] frame index, -1 for a parked obstacle
SCALAR_KEYS = (LEVEL_KEY, STREAK_KEY, BLOCK_FINISHED_KEY, BLOCK_MET_KEY, BLOCK_TOUCHED_KEY, RATE_KEY, MET_SHARE_KEY)
LOG_NAMES = ("lt_near_clearance_m", "lt_near_level", "lt_near_touch_rate", "lt_near_met_share", "lt_near_streak", "lt_near_placed")


@dataclasses.dataclass(frozen=True)
class NearConfig:
    """Settings of tracker.long_horizon.near. The clearance is the least gap of the reference to an obstacle.
    A curriculum shrinks it step by step while the robot touches few obstacles."""

    count: int = 2  # largest number of obstacles in a training episode
    eval_count: int = 6
    clearance_start_m: float = 1.0
    clearance_end_m: float = 0.3
    clearance_step_m: float = 0.1
    eval_clearance_m: float = 0.5
    min_delay_s: float = 3.0
    tail_s: float = 1.0  # the reference passes no obstacle this long before the end
    start_gap_m: float = 1.5
    min_free_s: float = 20.0  # the reference must stay clear of a place for at least this long
    horizon_s: float = 25.0  # search range around the approach, also the longest episode
    spacing_s: float = 2.0  # least time between two obstacles of an episode
    min_box_gap_m: float = 0.5
    walk_speed_mps: float = 0.3
    anchor_stride_s: float = 0.1
    placements: Tuple[str, ...] = PLACEMENTS
    max_rows: int = 256  # places kept per reference motion and curriculum level
    tries: int = 4  # places tried per obstacle
    met_margin_m: float = 0.25  # an obstacle is met within the clearance plus this margin
    block_tries: int = 500  # episodes with a met obstacle per curriculum block
    promote_touch_rate: float = 0.10
    demote_touch_rate: float = 0.25
    streak: int = 3  # blocks in a row that a level change needs
    seed: int = 0
    families: Tuple[Mapping[str, Any], ...] = DEFAULT_FAMILIES

    def __post_init__(self) -> None:
        if self.count < 1 or self.eval_count < 1 or self.tries < 1 or self.max_rows < 1 or self.block_tries < 1 or self.streak < 1:
            raise ValueError(f"tracker.long_horizon.near: count, eval_count, tries, max_rows, block_tries and streak must be >= 1: {self}")
        if not (self.clearance_start_m >= self.clearance_end_m > 0.0 and self.clearance_step_m > 0.0):
            raise ValueError(f"tracker.long_horizon.near: need clearance_start_m >= clearance_end_m > 0 and clearance_step_m > 0: {self}")
        steps = (self.clearance_start_m - self.clearance_end_m) / self.clearance_step_m
        if abs(steps - round(steps)) > 1e-6:
            raise ValueError(f"tracker.long_horizon.near: the clearance range is not a whole number of rungs: {self}")
        k = (self.clearance_start_m - self.eval_clearance_m) / self.clearance_step_m
        if abs(k - round(k)) > 1e-6 or not 0 <= round(k) < self.rungs:
            raise ValueError(f"tracker.long_horizon.near: eval_clearance_m {self.eval_clearance_m} is not one of the rungs")
        if not 0.0 <= self.promote_touch_rate < self.demote_touch_rate <= 1.0:
            raise ValueError(f"tracker.long_horizon.near: need 0 <= promote_touch_rate < demote_touch_rate <= 1: {self}")
        if self.start_gap_m < self.clearance_start_m + self.met_margin_m:
            raise ValueError(f"tracker.long_horizon.near: start_gap_m must be >= clearance_start_m + met_margin_m: {self}")
        if self.horizon_s < self.min_free_s:
            raise ValueError(f"tracker.long_horizon.near: horizon_s must be >= min_free_s: {self}")
        if not (self.min_delay_s >= 0.0 and self.tail_s >= 0.0 and self.min_free_s > 0.0 and self.spacing_s >= 0.0 and self.min_box_gap_m >= 0.0
                and self.walk_speed_mps >= 0.0 and self.anchor_stride_s > 0.0 and self.met_margin_m >= 0.0):
            raise ValueError(f"tracker.long_horizon.near: bad delay / tail / free / spacing / gap / speed / stride / margin: {self}")
        if not self.placements or set(self.placements) - set(PLACEMENTS):
            raise ValueError(f"tracker.long_horizon.near.placements must be a non-empty subset of {PLACEMENTS}, got {self.placements}")
        for family in self.families:
            if set(family) - {"name", "weight", "lo", "hi", "wall"} or len(family["lo"]) != 3 or len(family["hi"]) != 3:
                raise ValueError(f"tracker.long_horizon.near family needs name, weight, lo (3), hi (3) and may have wall, got {dict(family)}")

    @property
    def rungs(self) -> int:
        return int(round((self.clearance_start_m - self.clearance_end_m) / self.clearance_step_m)) + 1

    @property
    def eval_rung(self) -> int:
        return int(round((self.clearance_start_m - self.eval_clearance_m) / self.clearance_step_m))

    def clearance(self, rung: Any) -> Any:
        return self.clearance_start_m - rung * self.clearance_step_m


def near_config(value: Mapping[str, Any]) -> NearConfig:
    raw = dict(value)
    if "families" in raw:
        raw["families"] = tuple({k: (tuple(float(x) for x in v) if k in ("lo", "hi") else v) for k, v in dict(f).items()} for f in raw["families"])
    if "placements" in raw:
        raw["placements"] = tuple(str(p) for p in raw["placements"])
    return NearConfig(**raw)


@dataclasses.dataclass(frozen=True)
class NearTable:
    """Obstacle places per reference motion C, curriculum level L and row R, as arrays [C, L, R].
    centre, half: [C, L, R, 3], rows: [C, L]. Frames are global indices. Unused rows are parked."""

    centre: np.ndarray
    half: np.ndarray
    approach: np.ndarray
    free_lo: np.ndarray
    free_hi: np.ndarray
    gap: np.ndarray
    family: np.ndarray
    rows: np.ndarray
    fps: float


def box_gaps_np(balls: np.ndarray, radius: np.ndarray, centre: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Return the least gap of spheres [..., S, 3] to boxes [..., 3] in m, negative on overlap."""
    out = np.maximum(np.abs(balls - centre[..., None, :]) - half[..., None, :], 0.0)
    return np.min(np.sqrt(np.einsum("...k,...k->...", out, out)) - radius, axis=-1)


def _pair_gaps(balls: np.ndarray, radius: np.ndarray, frame: np.ndarray, centre: np.ndarray, half: np.ndarray, batch: int = 8192) -> np.ndarray:
    out = np.empty(frame.shape[0], dtype=np.float32)
    for lo in range(0, frame.shape[0], batch):
        sl = slice(lo, lo + batch)
        out[sl] = box_gaps_np(balls[frame[sl]], radius, centre[sl], half[sl])
    return out


def _aabb_gap(lo: np.ndarray, hi: np.ndarray, centre: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Return a lower bound of the gap of each box to the reference on each frame. Shape [J, T]."""
    below = (centre - half)[:, None, :] - hi[None, :, :]
    above = lo[None, :, :] - (centre + half)[:, None, :]
    out = np.maximum(np.maximum(below, above), 0.0)
    return np.sqrt(np.sum(out * out, axis=-1))


def _candidates(cfg: NearConfig, rng: np.random.Generator, pelvis: np.ndarray, balls: np.ndarray, radius: np.ndarray, fps: float):
    frames = pelvis.shape[0]
    # Anchors are the frames where the reference walks at least walk_speed_mps
    h = max(1, int(round(SPEED_HALF_S * fps)))
    stride = max(1, int(round(cfg.anchor_stride_s * fps)))
    t = np.arange(h, frames - h, stride)
    if t.size == 0:
        return np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int64)
    velocity = (pelvis[t + h] - pelvis[t - h]) * fps / (2.0 * h)
    speed = np.linalg.norm(velocity, axis=-1)
    walking = speed >= max(cfg.walk_speed_mps, 1e-6)
    t, velocity, speed = t[walking], velocity[walking], speed[walking]
    if t.size == 0:
        return np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int64)
    u = velocity / np.maximum(speed, 1e-9)[:, None]
    left = np.stack([-u[:, 1], u[:, 0]], axis=-1)
    anchors, directions, alongs, beside, walks = [], [], [], [], []
    for placement in cfg.placements:
        anchors.append(t)
        walks.append(u)
        if placement == "ahead":
            directions.append(u)
            alongs.append(left)
            beside.append(np.zeros(t.shape, dtype=bool))
        else:
            directions.append(left if placement == "left" else -left)
            alongs.append(u)
            beside.append(np.ones(t.shape, dtype=bool))
    anchor = np.concatenate(anchors)
    direction = np.concatenate(directions)
    along = np.concatenate(alongs)
    side = np.concatenate(beside)
    walk = np.concatenate(walks)
    j = anchor.shape[0]
    weights = np.asarray([float(f["weight"]) for f in cfg.families], dtype=np.float64)
    family = rng.choice(len(cfg.families), size=j, p=weights / weights.sum())
    size = np.zeros((j, 3))
    wall = np.zeros(j, dtype=bool)
    for k, f in enumerate(cfg.families):
        mask = family == k
        lo, hi = np.asarray(f["lo"], dtype=np.float64), np.asarray(f["hi"], dtype=np.float64)
        size[mask] = lo + rng.random((int(mask.sum()), 3)) * (hi - lo)
        wall[mask] = bool(f.get("wall", False))
    size[~wall, 1] = size[~wall, 0]
    # A wall beside the path lies along the walking direction. A wall ahead lies across it.
    walk_axis = np.where(np.abs(walk[:, 0]) >= np.abs(walk[:, 1]), 0, 1)
    axis = np.where(side, walk_axis, 1 - walk_axis)
    half = np.where((axis == 0)[:, None], np.stack([size[:, 0], size[:, 1], size[:, 2]], -1), np.stack([size[:, 1], size[:, 0], size[:, 2]], -1)) / 2.0
    target = cfg.clearance_end_m + rng.random(j) * (cfg.clearance_start_m + cfg.clearance_step_m - cfg.clearance_end_m)
    jitter = (rng.random(j) * 2.0 - 1.0) * JITTER_M
    base = pelvis[anchor] + along * jitter[:, None]
    z = half[:, 2]
    at = balls[anchor].astype(np.float64)

    def gap_at(s):
        centre = np.concatenate([base + direction * s[:, None], z[:, None]], axis=-1)
        return box_gaps_np(at, radius, centre, half)

    # Bisect the distance of each box until its gap to the reference just exceeds the drawn target
    lo_s, hi_s = np.zeros(j), np.full(j, PUSH_MAX_M)
    ok = (gap_at(lo_s) <= target) & (gap_at(hi_s) >= target)
    for _ in range(PUSH_STEPS):
        mid = 0.5 * (lo_s + hi_s)
        below = gap_at(mid) < target
        lo_s, hi_s = np.where(below, mid, lo_s), np.where(below, hi_s, mid)
    s = hi_s
    centre = np.concatenate([base + direction * s[:, None], z[:, None]], axis=-1)
    return anchor[ok], centre[ok], half[ok], family[ok]


def _bad_frames(balls: np.ndarray, radius: np.ndarray, cum: np.ndarray, bound: np.ndarray, gap: np.ndarray, mask: np.ndarray,
                c: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Return the frames of mask where the exact gap of a box is below gap. Shape [m, T].
    bound: [m, T] lower bound of the gap, cum: [T] summed motion of the fastest sphere."""
    frames = bound.shape[1]
    every = np.arange(frames)
    suspect = mask & (bound < gap[:, None])
    bad = np.zeros(bound.shape, dtype=bool)
    known = bound.copy()
    # Compute the exact gap on a coarse grid of frames
    coarse = suspect & (every[None, :] % COARSE == 0)
    r, t = np.nonzero(coarse)
    if r.size:
        exact = _pair_gaps(balls, radius, t, c[r], h[r])
        known[r, t] = exact
        bad[r, t] = exact < gap[r] - 1e-6
    # Other frames get the exact gap only where the motion since a coarse frame allows a smaller gap
    r, t = np.nonzero(suspect & (every[None, :] % COARSE != 0))
    if r.size:
        left = (t // COARSE) * COARSE
        right = np.minimum(left + COARSE, frames - 1)
        lower = np.maximum(known[r, left] - (cum[t] - cum[left]), known[r, right] - (cum[right] - cum[t]))
        need = lower < gap[r]
        r, t = r[need], t[need]
        if r.size:
            bad[r, t] = _pair_gaps(balls, radius, t, c[r], h[r]) < gap[r] - 1e-6
    return bad


def _free_stretches(cfg: NearConfig, balls: np.ndarray, radius: np.ndarray, anchor: np.ndarray, centre: np.ndarray, half: np.ndarray,
                    fps: float, chunk: int = 64):
    """Return approach, gap, free_lo and free_hi of each candidate, in local frames. Shapes [J]."""
    frames = balls.shape[0]
    balls = balls.astype(np.float32)
    radius = radius.astype(np.float32)
    lo_body = np.min(balls - radius[None, :, None], axis=1)
    hi_body = np.max(balls + radius[None, :, None], axis=1)
    motion = np.max(np.linalg.norm(np.diff(balls, axis=0), axis=-1), axis=1).astype(np.float64)
    cum = np.concatenate([[0.0], np.cumsum(motion)]) * (1.0 + 1e-6) + 1e-6 * np.arange(frames)
    search = int(round(APPROACH_SEARCH_S * fps))
    horizon = int(round(cfg.horizon_s * fps))
    offsets = np.arange(-search, search + 1)
    j = anchor.shape[0]
    approach = np.zeros(j, dtype=np.int64)
    gap = np.zeros(j)
    free_lo = np.zeros(j, dtype=np.int64)
    free_hi = np.zeros(j, dtype=np.int64)
    every = np.arange(frames)
    for start in range(0, j, chunk):
        sl = slice(start, min(j, start + chunk))
        c, hh, a0 = centre[sl].astype(np.float32), half[sl].astype(np.float32), anchor[sl]
        m = c.shape[0]
        # The approach is the frame with the least gap near the anchor
        near = np.clip(a0[:, None] + offsets[None, :], 0, frames - 1)
        local = _pair_gaps(balls, radius, near.reshape(-1), np.repeat(c, near.shape[1], axis=0), np.repeat(hh, near.shape[1], axis=0)).reshape(near.shape)
        best = np.argmin(local, axis=1)
        app = near[np.arange(m), best]
        g = local[np.arange(m), best]
        bound = _aabb_gap(lo_body, hi_body, c, hh).astype(np.float32)
        inside = np.abs(every[None, :] - app[:, None]) <= horizon
        bad = _bad_frames(balls, radius, cum, bound, g, inside, c, hh)
        bad[np.arange(m), app] = False
        before = np.where(bad & (every[None, :] < app[:, None]), every[None, :], -1).max(axis=1)
        after = np.where(bad & (every[None, :] > app[:, None]), every[None, :], frames).min(axis=1)
        lo = np.where(before >= 0, before + 1, np.maximum(app - horizon, 0))
        hi = np.where(after < frames, after - 1, np.minimum(app + horizon, frames - 1))
        # A free stretch that fills the search range is extended over the whole motion
        whole = (before < 0) & (after >= frames)
        if np.any(whole):
            w = np.flatnonzero(whole)
            rest = _bad_frames(balls, radius, cum, bound[w], g[w], ~inside[w], c[w], hh[w])
            b2 = np.where(rest & (every[None, :] < app[w, None]), every[None, :], -1).max(axis=1)
            a2 = np.where(rest & (every[None, :] > app[w, None]), every[None, :], frames).min(axis=1)
            lo[w] = np.where(b2 >= 0, b2 + 1, 0)
            hi[w] = np.where(a2 < frames, a2 - 1, frames - 1)
        approach[sl], gap[sl], free_lo[sl], free_hi[sl] = app, g, lo, hi
    return approach, gap, free_lo, free_hi


def build_table(cfg: NearConfig, library: Any, spheres: Any, root_body: int) -> NearTable:
    from forget_me_not.environments.jax.tracking import obstacles as obstacles_module

    from forget_me_not.environments.jax.tracking import fk_frames as fk_frames_module

    fps = float(getattr(library, "fps", 50.0))
    compact = fk_frames_module.is_fk(library.frames)
    if not compact:
        body_pos = np.asarray(library.frames.body_pos_w)
        body_quat = np.asarray(library.frames.body_quat_w)
    radius = np.asarray(spheres.radius, dtype=np.float64)
    rungs = cfg.rungs
    delay, tail, free = int(round(cfg.min_delay_s * fps)), int(round(cfg.tail_s * fps)), int(round(cfg.min_free_s * fps))

    def one_clip(clip: int):
        start, end = int(library.clip_start[clip]), int(library.clip_end[clip])
        rng = np.random.default_rng([int(cfg.seed), clip])
        if compact:
            clip_pos, clip_quat = library.frames.body_pos_w[start:end], library.frames.body_quat_w[start:end]
        else:
            clip_pos, clip_quat = body_pos[start:end], body_quat[start:end]
        balls = obstacles_module.reference_spheres(spheres, clip_pos, clip_quat)
        pelvis = clip_pos[:, root_body, :2].astype(np.float64)
        anchor, centre, half, family = _candidates(cfg, rng, pelvis, balls, radius, fps)
        approach, gap, lo, hi = _free_stretches(cfg, balls, radius, anchor, centre, half, fps)
        rung = np.ceil((cfg.clearance_start_m - gap) / cfg.clearance_step_m - 1e-9).astype(np.int64)
        keep = ((rung >= 0) & (rung < rungs) & (gap >= cfg.clearance_end_m - 1e-9) & (approach - lo >= delay) & (hi - approach >= tail)
                & (hi - lo + 1 >= free))
        whole = (lo == 0) & (hi == end - start - 1)
        clip_rows = []
        for k in range(rungs):
            idx = np.flatnonzero(keep & (rung == k))
            if idx.size > cfg.max_rows:
                first = idx[whole[idx]]
                rest = idx[~whole[idx]]
                if first.size >= cfg.max_rows:
                    idx = np.sort(rng.choice(first, size=cfg.max_rows, replace=False))
                else:
                    idx = np.sort(np.concatenate([first, rng.choice(rest, size=cfg.max_rows - first.size, replace=False)]))
            clip_rows.append((centre[idx], half[idx], approach[idx] + start, lo[idx] + start, hi[idx] + start, gap[idx], family[idx]))
        return clip_rows

    workers = max(1, min(max(BUILD_THREADS, 32) if compact else BUILD_THREADS, os.cpu_count() or 1, int(library.num_clips)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        per_clip = list(pool.map(one_clip, range(int(library.num_clips))))
    num = int(library.num_clips)
    width = max(1, max(rows[0].shape[0] for clip_rows in per_clip for rows in clip_rows))
    out_centre = np.broadcast_to(np.asarray(PARK_CENTRE), (num, rungs, width, 3)).copy()
    out_half = np.full((num, rungs, width, 3), PARK_HALF)
    out_approach = np.full((num, rungs, width), -1, dtype=np.int64)
    out_lo = np.full((num, rungs, width), np.iinfo(np.int32).max, dtype=np.int64)
    out_hi = np.full((num, rungs, width), -1, dtype=np.int64)
    out_gap = np.zeros((num, rungs, width))
    out_family = np.full((num, rungs, width), -1, dtype=np.int64)
    used = np.zeros((num, rungs), dtype=np.int64)
    for clip, clip_rows in enumerate(per_clip):
        for k, (c, h, a, lo, hi, g, f) in enumerate(clip_rows):
            m = c.shape[0]
            out_centre[clip, k, :m], out_half[clip, k, :m], out_approach[clip, k, :m] = c, h, a
            out_lo[clip, k, :m], out_hi[clip, k, :m], out_gap[clip, k, :m], out_family[clip, k, :m] = lo, hi, g, f
            used[clip, k] = m
    return NearTable(centre=out_centre.astype(np.float32), half=out_half.astype(np.float32), approach=out_approach.astype(np.int32),
                     free_lo=out_lo.astype(np.int32), free_hi=out_hi.astype(np.int32), gap=out_gap.astype(np.float32),
                     family=out_family.astype(np.int32), rows=used.astype(np.int32), fps=fps)


def device_table(table: NearTable) -> Dict[str, jax.Array]:
    return {name: jnp.asarray(getattr(table, name)) for name in ("centre", "half", "approach", "free_lo", "free_hi", "rows")}


def placeable(cfg: NearConfig, arrays: Mapping[str, jax.Array], fps: float, clip: jax.Array, rung: jax.Array, start: jax.Array,
              end: jax.Array) -> jax.Array:
    """Return the places that fit an episode from frame start to frame end. Shape [N, R]."""
    delay, tail = int(round(cfg.min_delay_s * fps)), int(round(cfg.tail_s * fps))
    rows = arrays["rows"][clip, rung]
    approach = arrays["approach"][clip, rung]
    width = approach.shape[-1]
    return ((jnp.arange(width)[None, :] < rows[:, None]) & (arrays["free_lo"][clip, rung] <= start[:, None])
            & (arrays["free_hi"][clip, rung] >= end[:, None]) & (approach >= start[:, None] + delay) & (approach <= end[:, None] - tail))


def draw(cfg: NearConfig, arrays: Mapping[str, jax.Array], fps: float, key: jax.Array, clip: jax.Array, rung: jax.Array, start: jax.Array,
         end: jax.Array, count: int, spheres: Any, start_pos: jax.Array, start_quat: jax.Array, slots: int) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Draw up to count places per environment. The other obstacles are parked with approach -1.
    Returns centres, halves: [N, slots, 3], approach: [N, slots].
    start_pos, start_quat: [N, B, 3], [N, B, 4] xyzw reference body poses at the start."""
    from forget_me_not.environments.jax.tracking import obstacles as obstacles_module

    n = clip.shape[0]
    rung = jnp.broadcast_to(jnp.asarray(rung, dtype=jnp.int32), (n,))
    valid = placeable(cfg, arrays, fps, clip, rung, start, end)
    width = valid.shape[-1]
    picks = min(int(count) * int(cfg.tries), width)
    # Random scores and top_k draw places without repeats
    score = jnp.where(valid, jax.random.uniform(key, valid.shape), -1.0)
    top, index = jax.lax.top_k(score, picks)
    ok = top >= 0.0
    centres = arrays["centre"][clip[:, None], rung[:, None], index]
    halves = arrays["half"][clip[:, None], rung[:, None], index]
    approach = arrays["approach"][clip[:, None], rung[:, None], index]
    gap0 = obstacles_module.start_gap(spheres, start_pos[:, None], start_quat[:, None], centres[:, :, None, :], halves[:, :, None, :])
    ok = ok & (gap0 >= float(cfg.start_gap_m))
    spacing = int(round(cfg.spacing_s * fps))
    chosen, has = [], []
    for _ in range(int(count)):
        allowed = ok
        for prev, prev_has in zip(chosen, has):
            pc = jnp.take_along_axis(centres, prev[:, None, None], axis=1)
            ph = jnp.take_along_axis(halves, prev[:, None, None], axis=1)
            pa = jnp.take_along_axis(approach, prev[:, None], axis=1)
            apart = jnp.maximum(jnp.abs(centres[..., :2] - pc[..., :2]) - halves[..., :2] - ph[..., :2], 0.0)
            far = jnp.sqrt(jnp.sum(apart * apart, axis=-1)) >= float(cfg.min_box_gap_m)
            later = jnp.abs(approach - pa) >= spacing
            same = jnp.arange(picks)[None, :] == prev[:, None]
            allowed = allowed & ((far & later & ~same) | ~prev_has[:, None])
        first = jnp.argmax(allowed, axis=1)
        chosen.append(first)
        has.append(jnp.any(allowed, axis=1))
    first = jnp.stack(chosen, axis=1)
    placed = jnp.stack(has, axis=1)
    c = jnp.take_along_axis(centres, first[..., None], axis=1)
    h = jnp.take_along_axis(halves, first[..., None], axis=1)
    a = jnp.take_along_axis(approach, first, axis=1)
    park_c = jnp.broadcast_to(jnp.asarray(PARK_CENTRE, dtype=c.dtype), c.shape)
    c = jnp.where(placed[..., None], c, park_c)
    h = jnp.where(placed[..., None], h, jnp.full_like(h, PARK_HALF))
    a = jnp.where(placed, a, -1).astype(jnp.int32)
    extra = int(slots) - int(count)
    if extra > 0:
        c = jnp.concatenate([c, jnp.broadcast_to(jnp.asarray(PARK_CENTRE, dtype=c.dtype), (n, extra, 3))], axis=1)
        h = jnp.concatenate([h, jnp.full((n, extra, 3), PARK_HALF, dtype=h.dtype)], axis=1)
        a = jnp.concatenate([a, jnp.full((n, extra), -1, dtype=jnp.int32)], axis=1)
    return c, h, a


def initial_state(num_envs: int, slots: int) -> Dict[str, jax.Array]:
    return {
        LEVEL_KEY: jnp.zeros((), dtype=jnp.int32),
        STREAK_KEY: jnp.zeros((), dtype=jnp.int32),
        BLOCK_FINISHED_KEY: jnp.zeros(()),
        BLOCK_MET_KEY: jnp.zeros(()),
        BLOCK_TOUCHED_KEY: jnp.zeros(()),
        RATE_KEY: jnp.zeros(()),
        MET_SHARE_KEY: jnp.zeros(()),
        LEAST_KEY: jnp.full((num_envs, slots), FAR_M),
        CLEARANCE_KEY: jnp.zeros((num_envs,)),
        APPROACH_KEY: jnp.full((num_envs, slots), -1, dtype=jnp.int32),
    }


def robot_gaps(data: Any, spheres: Any, centres: jax.Array, halves: jax.Array) -> jax.Array:
    """Return the robot's least gap to each box in m, FAR_M where parked. Shape [N, K]."""
    from forget_me_not.environments.jax.tracking import obstacles as obstacles_module

    distance = obstacles_module.box_distance(obstacles_module.sphere_centres(data, spheres), centres, halves)
    gap = jnp.min(distance - jnp.asarray(spheres.radius)[None, :, None], axis=1)
    return jnp.where(centres[..., 2] > -1.0, gap, FAR_M)


def met(cfg: NearConfig, least: jax.Array, clearance: jax.Array, approach: jax.Array) -> jax.Array:
    return jnp.any((approach >= 0) & (least <= clearance[:, None] + float(cfg.met_margin_m)), axis=-1)


def gate(cfg: NearConfig, state: Mapping[str, jax.Array], done: jax.Array, episode_length: jax.Array, touched: jax.Array) -> Dict[str, jax.Array]:
    """Update the clearance curriculum with the finished episodes. touched: [N]."""
    placed = jnp.any(state[APPROACH_KEY] >= 0, axis=-1)
    finished = done & (episode_length > 0) & placed
    meeting = finished & (met(cfg, state[LEAST_KEY], state[CLEARANCE_KEY], state[APPROACH_KEY]) | touched)
    block_finished = state[BLOCK_FINISHED_KEY] + jnp.sum(finished).astype(jnp.float32)
    block_met = state[BLOCK_MET_KEY] + jnp.sum(meeting).astype(jnp.float32)
    block_touched = state[BLOCK_TOUCHED_KEY] + jnp.sum(meeting & touched).astype(jnp.float32)
    close = block_met >= float(cfg.block_tries)
    rate = block_touched / jnp.maximum(block_met, 1.0)
    success = close & (rate <= float(cfg.promote_touch_rate))
    failure = close & (rate >= float(cfg.demote_touch_rate))
    streak = state[STREAK_KEY]
    streak = jnp.where(success, jnp.maximum(streak, 0) + 1, jnp.where(failure, jnp.minimum(streak, 0) - 1, streak))
    up = streak >= int(cfg.streak)
    down = streak <= -int(cfg.streak)
    level = jnp.clip(state[LEVEL_KEY] + up.astype(jnp.int32) - down.astype(jnp.int32), 0, cfg.rungs - 1).astype(jnp.int32)
    zero = jnp.zeros((), dtype=jnp.float32)
    return {
        LEVEL_KEY: level,
        STREAK_KEY: jnp.where(up | down, 0, streak).astype(jnp.int32),
        BLOCK_FINISHED_KEY: jnp.where(close, zero, block_finished),
        BLOCK_MET_KEY: jnp.where(close, zero, block_met),
        BLOCK_TOUCHED_KEY: jnp.where(close, zero, block_touched),
        RATE_KEY: jnp.where(close, rate, state[RATE_KEY]),
        MET_SHARE_KEY: jnp.where(close, block_met / jnp.maximum(block_finished, 1.0), state[MET_SHARE_KEY]),
    }


def log_terms(cfg: NearConfig, internal: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    level = internal[LEVEL_KEY].astype(jnp.float32)
    return {
        "lt_near_clearance_m": cfg.clearance(level),
        "lt_near_level": level / max(cfg.rungs - 1, 1),
        "lt_near_touch_rate": internal[RATE_KEY],
        "lt_near_met_share": internal[MET_SHARE_KEY],
        "lt_near_streak": internal[STREAK_KEY].astype(jnp.float32),
        "lt_near_placed": jnp.mean(jnp.sum((internal[APPROACH_KEY] >= 0).astype(jnp.float32), axis=-1)),
    }

