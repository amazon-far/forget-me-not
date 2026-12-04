"""Draw a new chain of motion pieces from the motion store for every environment at its reset."""

from __future__ import annotations

import contextlib
import dataclasses
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import search as search_module
from forget_me_not.environments.jax.tracking import fk_frames as fk_frames_module

# A row of INT_KEY [N, P, 4] is (start in the chain, store frame, motion frames, hold frames).
# A row of FLOAT_KEY [N, P, 5] is (turn, moved first root x, y, stored first root x, y).
INT_KEY = "chain_rows_int"
FLOAT_KEY = "chain_rows_float"
STATS_KEY = "chain_stats"  # [4] float32, in LOG_NAMES order
FAIL_KEY = "chain_fail"  # [2, C] failures, exposure seconds
CLIPS_KEY = "chain_row_clips"  # [N, P] int32 store clip per row
FAIL_LOG_NAMES = ("chain_fail_per_min", "chain_fail_factor_max", "chain_fail_share_boosted")
EMPTY_START = 1 << 30
INDEX_KEY = "chain_row_index"  # [N, bins] int32 row at each bin start
# Pool of chains [B, P, 4] and [B, P, 5], its row index [B, bins] and the refill pointer
BANK_INT_KEY, BANK_FLOAT_KEY, BANK_INDEX_KEY, BANK_PTR_KEY = "chain_bank_int", "chain_bank_float", "chain_bank_index", "chain_bank_ptr"
LOG_NAMES = ("chain_redrawn", "chain_redraw_overflow", "chain_short_share", "chain_pieces")


@dataclasses.dataclass(frozen=True)
class ChainDrawConfig:
    """Settings of the chain draw, read from tracker.chain_draw."""

    chain_s: float = 150.0
    room_half_m: float = 5.0  # pelvis limit in x and y
    piece_s: Tuple[float, float] = (3.0, 12.0)  # cut length range (s)
    category_piece_s: Mapping[str, Tuple[float, float]] = dataclasses.field(default_factory=dict)
    min_piece_s: float = 2.0
    hold_share: float = 0.5  # share of pieces followed by a hold
    hold_s: Tuple[float, float] = (0.5, 2.0)
    blend_s: float = 1.0
    seam_in_place: bool = True  # seam blends keep the root's own path
    min_tail_s: float = 3.0  # a shorter tail goes to the last hold
    max_same_in_a_row: int = 2
    category_weights: Any = "hours"  # hours, or {category: weight}
    category_share: Mapping[str, float] = dataclasses.field(default_factory=dict)
    motion_weights: str = "duration"  # duration, uniform
    candidates: int = 32  # candidate cuts drawn per piece
    max_pieces: int = 48
    block_frames: int = 15  # block size of the room test
    draw_budget: int = 256  # environments that draw a chain per step
    # Categories of the store in order, checked against the clip names
    expect_categories: Tuple[str, ...] | None = None
    # Floor in [0, 1] of the failure-weighted motion draw, None = off
    failure_floor: float | None = None
    failure_half_life_steps: float = 20000.0
    failure_prior_s: float = 60.0  # prior exposure of every motion (s)
    # Bin size in frames of the row index that finds a frame's piece in constant time, 0 = scan
    row_index_frames: int = 0
    # Size of the pool of chains that reset environments draw from, 0 = draw at every reset
    bank: int = 0
    bank_refill: int = 8  # chains drawn into the pool per step

    def __post_init__(self) -> None:
        if self.failure_floor is not None and not 0.0 <= float(self.failure_floor) <= 1.0:
            raise ValueError("tracker.chain_draw.failure_floor: None (off) or in [0, 1]")
        if not self.failure_half_life_steps > 0 or not self.failure_prior_s > 0:
            raise ValueError("tracker.chain_draw: failure_half_life_steps and failure_prior_s must be positive")
        if self.chain_s <= 0 or self.room_half_m <= 0:
            raise ValueError("tracker.chain_draw: chain_s and room_half_m must be positive")
        if self.motion_weights not in ("duration", "uniform"):
            raise ValueError(f"tracker.chain_draw.motion_weights {self.motion_weights!r}: duration or uniform")
        if self.candidates < 1 or self.max_pieces < 2 or self.block_frames < 1 or self.draw_budget < 1:
            raise ValueError("tracker.chain_draw: candidates, max_pieces, block_frames and draw_budget must be positive")
        if int(self.row_index_frames) < 0 or int(self.bank) < 0 or int(self.bank_refill) < 1:
            raise ValueError("tracker.chain_draw: row_index_frames and bank must be >= 0, bank_refill >= 1")
        shares = [float(v) for v in dict(self.category_share).values()]
        if any(not 0.0 < v < 1.0 for v in shares) or not sum(shares) < 1.0:
            raise ValueError("tracker.chain_draw.category_share: each share in (0, 1) and their sum under 1")
        if int(self.bank) and self.failure_floor is not None:
            raise ValueError("tracker.chain_draw: the chain bank is not built with the failure-weighted draw (failure_floor)")


def chain_draw_config(value: Mapping[str, Any] | None) -> ChainDrawConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(ChainDrawConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.chain_draw settings {sorted(unknown)}")
    for key in ("piece_s", "hold_s"):
        if key in raw:
            raw[key] = tuple(float(v) for v in raw[key])
    if "category_piece_s" in raw:
        raw["category_piece_s"] = {str(k): tuple(float(v) for v in vs) for k, vs in dict(raw["category_piece_s"]).items()}
    if isinstance(raw.get("category_weights"), Mapping):
        raw["category_weights"] = {str(k): float(v) for k, v in dict(raw["category_weights"]).items()}
    if "category_share" in raw:
        raw["category_share"] = {str(k): float(v) for k, v in dict(raw["category_share"] or {}).items()}
    if raw.get("expect_categories") is not None:
        raw["expect_categories"] = tuple(str(c) for c in raw["expect_categories"])
    return ChainDrawConfig(**raw)


def category_of(name: str) -> str:
    return str(name).split("_", 1)[0]


@dataclasses.dataclass(frozen=True, eq=False)
class StoreTables:
    categories: Tuple[str, ...]
    clip_start: np.ndarray  # [C] first store frame
    clip_len: np.ndarray
    members: np.ndarray  # [C] int32, clip ids by category
    cat_lo: np.ndarray  # [G] int32, first place in members
    cat_hi: np.ndarray
    member_cum: np.ndarray  # [C + 1] frame count over members
    cat_weight: np.ndarray  # [G] float32, normalized
    cat_piece_lo: np.ndarray  # [G] frames
    cat_piece_hi: np.ndarray
    block_first: np.ndarray  # [C] int32, the clip's first block
    block_centre: np.ndarray
    block_radius: np.ndarray
    root_pos: np.ndarray
    root_quat: np.ndarray  # [T, 4] float32 xyzw
    clip_cat: np.ndarray | None = None  # [C] int32, each clip's category index


def store_tables(cfg: ChainDrawConfig, frames: Any, clip_names: Sequence[str], clip_start: np.ndarray, clip_end: np.ndarray, fps: float) -> StoreTables:
    if not fk_frames_module.is_fk(frames):
        raise ValueError("tracker.chain_draw needs tracker.frame_storage fk (the store's root and joints)")
    names = [category_of(n) for n in clip_names]
    categories = tuple(dict.fromkeys(names))
    if cfg.expect_categories is not None and tuple(cfg.expect_categories) != categories:
        raise ValueError(f"tracker.chain_draw.expect_categories {cfg.expect_categories}: the store has {categories}")
    cat = np.asarray([categories.index(n) for n in names], dtype=np.int64)
    start = np.asarray(clip_start, dtype=np.int64)
    length = np.asarray(clip_end, dtype=np.int64) - start
    members = np.argsort(cat, kind="stable")
    counts = np.bincount(cat, minlength=len(categories))
    cat_hi = np.cumsum(counts)
    cat_lo = cat_hi - counts
    lens = length[members].astype(np.float64) if cfg.motion_weights == "duration" else np.ones(len(members))
    member_cum = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    if member_cum[-1] >= 2 ** 31:
        raise ValueError("tracker.chain_draw: the store holds more than 2**31 frames")
    seconds = np.bincount(cat, weights=length.astype(np.float64), minlength=len(categories)) / float(fps)
    if cfg.category_weights == "hours":
        weight = seconds
    else:
        given = dict(cfg.category_weights)
        missing = [c for c in categories if c not in given]
        if missing:
            raise ValueError(f"tracker.chain_draw.category_weights lacks the store's categories {missing}")
        weight = np.asarray([given[c] for c in categories], dtype=np.float64)
    weight = weight / weight.sum()
    if cfg.category_share:
        # Named categories take their shares, the others share the rest by weight
        share = dict(cfg.category_share)
        unknown = [c for c in share if c not in categories]
        if unknown:
            raise ValueError(f"tracker.chain_draw.category_share names {unknown}: the store has {categories}")
        named = np.asarray([c in share for c in categories])
        rest = float(weight[~named].sum())
        if not rest > 0.0:
            raise ValueError("tracker.chain_draw.category_share: the categories it does not name have no weight")
        given = np.asarray([float(share.get(c, 0.0)) for c in categories], dtype=np.float64)
        weight = np.where(named, given, weight * (1.0 - given.sum()) / rest)
    lo = np.asarray([cfg.category_piece_s.get(c, cfg.piece_s)[0] for c in categories]) * fps
    hi = np.asarray([cfg.category_piece_s.get(c, cfg.piece_s)[1] for c in categories]) * fps
    # Blocks of B frames per clip, each the bounding circle of the root's plane path
    root = np.asarray(frames.root_pos, dtype=np.float64)[:, :2]
    per_clip = (length + cfg.block_frames - 1) // cfg.block_frames
    block_first = np.concatenate([[0], np.cumsum(per_clip)[:-1]]).astype(np.int64)
    edges = []
    for s, n in zip(start, length):
        edges.append(np.arange(s, s + n, cfg.block_frames))
    edges = np.concatenate(edges)
    lo_xy = np.minimum.reduceat(root, edges, axis=0)
    hi_xy = np.maximum.reduceat(root, edges, axis=0)
    # The last block of a clip ends at the clip's end, since reduceat runs to the next edge
    ends = np.concatenate([edges[1:], [root.shape[0]]])
    clip_end_of_block = np.repeat(start + length, per_clip)
    bad = ends > clip_end_of_block
    if np.any(bad):
        for b in np.flatnonzero(bad):
            seg = root[edges[b]:clip_end_of_block[b]]
            lo_xy[b], hi_xy[b] = seg.min(axis=0), seg.max(axis=0)
    centre = (lo_xy + hi_xy) / 2.0
    radius = np.linalg.norm(hi_xy - lo_xy, axis=-1) / 2.0 + 1e-4
    return StoreTables(
        categories=categories, clip_start=start.astype(np.int32), clip_len=length.astype(np.int32), members=members.astype(np.int32),
        cat_lo=cat_lo.astype(np.int32), cat_hi=cat_hi.astype(np.int32), member_cum=member_cum.astype(np.int32),
        cat_weight=weight.astype(np.float32), cat_piece_lo=np.round(lo).astype(np.int32), cat_piece_hi=np.round(hi).astype(np.int32),
        block_first=block_first.astype(np.int32), block_centre=centre.astype(np.float32), block_radius=radius.astype(np.float32),
        root_pos=frames.root_pos, root_quat=frames.root_quat, clip_cat=cat.astype(np.int32),
    )


# Quaternion math (xyzw)


def _yaw(q: jax.Array) -> jax.Array:
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rot(angle: jax.Array, v: jax.Array) -> jax.Array:
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], axis=-1)


def _yaw_mul(angle: jax.Array, q: jax.Array) -> jax.Array:
    bz, bw = jnp.sin(angle / 2.0), jnp.cos(angle / 2.0)
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack([bw * qx - bz * qy, bw * qy + bz * qx, bw * qz + bz * qw, bw * qw - bz * qz], axis=-1)


def _slerp(a: jax.Array, b: jax.Array, t: jax.Array) -> jax.Array:
    dot = jnp.sum(a * b, axis=-1)
    b = jnp.where((dot < 0.0)[..., None], -b, b)
    dot = jnp.abs(dot)
    theta = jnp.arccos(jnp.clip(dot, -1.0, 1.0))
    sin = jnp.sin(theta)
    near = dot > 0.9995
    safe = jnp.where(near, 1.0, sin)
    wa = jnp.where(near, 1.0 - t, jnp.sin((1.0 - t) * theta) / safe)
    wb = jnp.where(near, t, jnp.sin(t * theta) / safe)
    out = wa[..., None] * a + wb[..., None] * b
    return out / jnp.sqrt(jnp.sum(out * out, axis=-1, keepdims=True))


DRAW_UNROLL_SWITCH = "HOLOSOMA_CHAIN_DRAW_UNROLL"


def draw_unroll(slots: int) -> int:
    """Return how many pieces the piece scan draws per loop trip, at most slots."""
    import os

    from forget_me_not.algorithms.ppo import speed_switches

    default = speed_switches.TRACKING_BUNDLE_CHAIN_DRAW_UNROLL if speed_switches.tracking_bundle_on() else 1
    value = int(os.environ.get(DRAW_UNROLL_SWITCH, str(default)) or default)
    return max(1, min(int(value), int(slots)))


def draw_chains(tables: StoreTables, cfg: ChainDrawConfig, key: jax.Array, count: int, fps: float,
                member_cum_dyn: jax.Array | None = None, return_clips: bool = False):
    """Draw count new chains and return ints [count, P, 4], floats [count, P, 5] and the stats.
    member_cum_dyn: [C + 1] running draw weight over members, None = by length or uniform."""
    total = int(round(cfg.chain_s * fps))
    P, K, B = int(cfg.max_pieces), int(cfg.candidates), int(cfg.block_frames)
    min_piece = int(round(cfg.min_piece_s * fps))
    min_tail = int(round(cfg.min_tail_s * fps))
    hold_lo, hold_hi = float(cfg.hold_s[0]) * fps, float(cfg.hold_s[1]) * fps
    max_frames = int(tables.cat_piece_hi.max())
    blocks = max_frames // B + 2
    half = float(cfg.room_half_m)
    G = len(tables.categories)
    cat_logw = jnp.log(jnp.maximum(jnp.asarray(tables.cat_weight), 1e-30))
    cat_lo, cat_hi = jnp.asarray(tables.cat_lo), jnp.asarray(tables.cat_hi)
    member_cum, members = jnp.asarray(tables.member_cum), jnp.asarray(tables.members)
    clip_start, clip_len = jnp.asarray(tables.clip_start), jnp.asarray(tables.clip_len)
    piece_lo, piece_hi = jnp.asarray(tables.cat_piece_lo), jnp.asarray(tables.cat_piece_hi)
    block_first, block_centre, block_radius = jnp.asarray(tables.block_first), jnp.asarray(tables.block_centre), jnp.asarray(tables.block_radius)
    num_blocks = int(tables.block_radius.shape[0])
    root_pos, root_quat = jnp.asarray(tables.root_pos), jnp.asarray(tables.root_quat)
    same_cap = int(cfg.max_same_in_a_row)
    weights_uniform = cfg.motion_weights == "uniform"

    def slot(carry, entry_key):
        used, pos, heading, last_cat, run, first = carry  # [n], [n, 2], [n], [n], [n], [n] bool
        keys = jax.random.split(entry_key, 6)
        remaining = total - used
        active = remaining >= min_tail
        # Category by weight, the last one is barred after max_same_in_a_row in a row
        barred = (run >= same_cap) & (last_cat >= 0)
        logits = jnp.broadcast_to(cat_logw, (count, K, G))
        bar = jax.nn.one_hot(jnp.maximum(last_cat, 0), G, dtype=bool)[:, None, :] & barred[:, None, None]
        logits = jnp.where(bar, -1e30, logits)
        cat = jax.random.categorical(keys[0], logits, axis=-1)
        lo_m, hi_m = cat_lo[cat], cat_hi[cat]
        if member_cum_dyn is not None:
            lo_w, hi_w = member_cum_dyn[lo_m], member_cum_dyn[hi_m]
            u = lo_w + jax.random.uniform(keys[1], cat.shape) * (hi_w - lo_w)
            place = jnp.clip(search_module.searchsorted(member_cum_dyn, u, side="right") - 1, lo_m, hi_m - 1)
        elif weights_uniform:
            place = lo_m + jax.random.randint(keys[1], cat.shape, 0, jnp.maximum(hi_m - lo_m, 1))
        else:
            span = member_cum[hi_m] - member_cum[lo_m]
            u = member_cum[lo_m] + jax.random.randint(keys[1], cat.shape, 0, jnp.maximum(span, 1))
            place = jnp.clip(search_module.searchsorted(member_cum, u, side="right") - 1, lo_m, hi_m - 1)
        clip = members[place]
        length = clip_len[clip]
        want = jnp.round(piece_lo[cat] + jax.random.uniform(keys[2], cat.shape) * (piece_hi[cat] - piece_lo[cat])).astype(jnp.int32)
        frames = jnp.minimum(want, length)
        ok = frames >= min_piece
        a = jnp.floor(jax.random.uniform(keys[3], cat.shape) * (length - frames + 1).astype(jnp.float32)).astype(jnp.int32)
        a = jnp.clip(a, 0, jnp.maximum(length - frames, 0))
        hold = jnp.where(jax.random.uniform(keys[4], cat.shape) < cfg.hold_share,
                         jnp.round(hold_lo + jax.random.uniform(keys[5], cat.shape) * (hold_hi - hold_lo)).astype(jnp.int32), 0)
        rem = remaining[:, None]
        frames = jnp.minimum(frames, rem)
        hold = jnp.minimum(hold, rem - frames)
        tail = rem - frames - hold
        hold = jnp.where((tail > 0) & (tail < min_tail), rem - frames, hold)
        src = clip_start[clip] + a
        a_xy = root_pos[src][..., :2]
        yaw_src = _yaw(root_quat[src])
        dyaw = jnp.where(first[:, None], 0.0, heading[:, None] - yaw_src)
        origin = jnp.broadcast_to(jnp.where(first[:, None, None], 0.0, pos[:, None, :]), (count, K, 2))
        # Room test on the blocks that the cut touches
        b0 = block_first[clip] + a // B
        b1 = block_first[clip] + (a + frames - 1) // B
        j = jnp.arange(blocks, dtype=jnp.int32)
        bidx = b0[..., None] + j
        bvalid = bidx <= b1[..., None]
        bidx = jnp.clip(bidx, 0, num_blocks - 1)
        moved = _rot(dyaw[..., None], block_centre[bidx] - a_xy[:, :, None, :]) + origin[:, :, None, :]
        inside = jnp.max(jnp.abs(moved), axis=-1) + block_radius[bidx] <= half
        fits = ok & jnp.all(inside | ~bvalid, axis=-1)
        any_fit = jnp.any(fits, axis=-1)
        pick = jnp.argmax(fits, axis=-1)
        take = lambda x: jnp.take_along_axis(x, pick[:, None], axis=1)[:, 0]  # noqa: E731
        p_cat, p_src, p_frames, p_hold, p_dyaw = take(cat), take(src), take(frames), take(hold), take(dyaw)
        p_clip = take(clip) if return_clips else None
        p_axy = jnp.take_along_axis(a_xy, pick[:, None, None], axis=1)[:, 0]
        p_origin = jnp.take_along_axis(origin, pick[:, None, None], axis=1)[:, 0]
        placed = active & any_fit
        end = p_src + p_frames - 1
        end_pos = _rot(p_dyaw, root_pos[end][..., :2] - p_axy) + p_origin
        end_heading = _yaw(root_quat[end]) + p_dyaw
        row_int = jnp.stack([jnp.where(placed, used, EMPTY_START), p_src, p_frames, p_hold], axis=-1)
        row_float = jnp.concatenate([p_dyaw[:, None], p_origin, p_axy], axis=-1)
        new_used = jnp.where(placed, used + p_frames + p_hold, used)
        new_pos = jnp.where(placed[:, None], end_pos, pos)
        new_heading = jnp.where(placed, end_heading, heading)
        new_run = jnp.where(placed, jnp.where(p_cat == last_cat, run + 1, 1), run)
        new_last = jnp.where(placed, p_cat, last_cat)
        new_first = first & ~placed
        if return_clips:
            return (new_used, new_pos, new_heading, new_last, new_run, new_first), (row_int, row_float, placed, p_clip.astype(jnp.int32))
        return (new_used, new_pos, new_heading, new_last, new_run, new_first), (row_int, row_float, placed)

    init = (jnp.zeros((count,), jnp.int32), jnp.zeros((count, 2), jnp.float32), jnp.zeros((count,), jnp.float32),
            jnp.full((count,), -1, jnp.int32), jnp.zeros((count,), jnp.int32), jnp.ones((count,), bool))
    if return_clips:
        (used, _, _, _, _, _), (ints, floats, placed, clips) = jax.lax.scan(slot, init, jax.random.split(key, P), unroll=draw_unroll(P))
    else:
        (used, _, _, _, _, _), (ints, floats, placed) = jax.lax.scan(slot, init, jax.random.split(key, P), unroll=draw_unroll(P))
    ints = jnp.moveaxis(ints, 0, 1)
    floats = jnp.moveaxis(floats, 0, 1)
    placed = jnp.moveaxis(placed, 0, 1)
    order = jnp.argsort(ints[..., 0], axis=1, stable=True)
    ints = jnp.take_along_axis(ints, order[..., None], axis=1)
    floats = jnp.take_along_axis(floats, order[..., None], axis=1)
    if return_clips:
        clips = jnp.take_along_axis(jnp.moveaxis(clips, 0, 1), order, axis=1)
    pieces = jnp.sum(placed, axis=1)
    # Leftover frames go to the last piece's hold
    leftover = total - used
    last = jnp.maximum(pieces - 1, 0)
    ints = ints.at[jnp.arange(count), last, 3].add(jnp.where(pieces > 0, leftover, 0))
    # An empty chain holds the first clip's first frame
    ints = jnp.where((pieces == 0)[:, None, None], jnp.asarray([[0, int(tables.clip_start[0]), 1, total - 1]] + [[EMPTY_START, 0, 1, 0]] * (P - 1),
                                                               dtype=jnp.int32)[None], ints)
    stats = {"short": (leftover >= min_tail).astype(jnp.float32), "pieces": pieces.astype(jnp.float32)}
    if return_clips:
        return ints, floats, stats, jnp.where((pieces == 0)[:, None], 0, clips)
    return ints, floats, stats


class ChainFrames:
    """Frame table of the chains of all environments, read by field from the bound rows."""

    def __init__(self, store: Any, num_slots: int, slot_frames: int, blend_frames: int, bin_frames: int = 0, in_place: bool = True):
        if not fk_frames_module.is_fk(store):
            raise ValueError("ChainFrames: the store must be an fk_frames.FKFrames table")
        self.store = store
        self.model = store.model
        self.fps = float(store.fps)
        self.root_body = int(store.root_body)
        self.num_slots = int(num_slots)
        self.slot_frames = int(slot_frames)
        self.half = int(blend_frames) // 2
        self.bin_frames = int(bin_frames)
        self.in_place = bool(in_place)
        self.bound: Tuple[Any, ...] | None = None

    @property
    def num_frames(self) -> int:
        return self.num_slots * self.slot_frames

    @property
    def num_bodies(self) -> int:
        return int(len(self.model.out))

    def field_shape(self, name: str) -> Tuple[int, ...]:
        t, j, b = self.num_frames, int(self.store.joints.shape[1]), self.num_bodies
        return {"joint_pos": (t, j), "joint_vel": (t, j), "body_pos_w": (t, b, 3), "body_quat_w": (t, b, 4),
                "body_lin_vel_w": (t, b, 3), "body_ang_vel_w": (t, b, 3)}[name]

    def __getattr__(self, name: str):
        if name in fk_frames_module.STORED_FIELDS or name in fk_frames_module.COMPUTED_FIELDS:
            return fk_frames_module.Field(self, name)
        raise AttributeError(name)

    @contextlib.contextmanager
    def binding(self, ints: Any, floats: Any, index: Any = None):
        previous = self.bound
        self.bound = (ints, floats) if index is None else (ints, floats, index)
        try:
            yield self
        finally:
            self.bound = previous

    def bind(self, ints: Any, floats: Any, index: Any = None) -> None:
        self.bound = (ints, floats) if index is None else (ints, floats, index)

    def _plain(self, ints, floats, w, k, t):
        row_i, row_f = ints[w, k], floats[w, k]
        t0, src, n = row_i[..., 0], row_i[..., 1], row_i[..., 2]
        m = src + jnp.clip(t - t0, 0, jnp.maximum(n - 1, 0))
        store = self.store
        root = jnp.asarray(store.root_pos)[m]
        quat = jnp.asarray(store.root_quat)[m]
        joints = jnp.asarray(store.joints)[m]
        dyaw = row_f[..., 0]
        xy = _rot(dyaw, root[..., :2] - row_f[..., 3:5]) + row_f[..., 1:3]
        return jnp.concatenate([xy, root[..., 2:3]], axis=-1), _yaw_mul(dyaw, quat), joints

    def rows(self, time: Any) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Return root_pos, root_quat xyzw and joints at the chain frames time (any shape)."""
        if self.bound is None:
            raise RuntimeError("ChainFrames: no chain rows bound (read only inside the environment's step / reset)")
        ints, floats = (jnp.asarray(x) for x in self.bound[:2])
        P = ints.shape[1]
        time = jnp.asarray(time, jnp.int32)
        L = self.slot_frames
        w = jnp.clip(time // L, 0, self.num_slots - 1)
        tau = time - w * L
        index = jnp.asarray(self.bound[2]) if (len(self.bound) > 2 and self.bin_frames) else None
        k, t0_k, k_next, t0_next = row_lookup(ints, w, tau, index, self.bin_frames)
        h = self.half
        after_half = (k >= 1) & (tau < t0_k + h)
        before_half = (k + 1 < P) & (t0_next < EMPTY_START) & (tau > t0_next - h - 1)
        seam = jnp.where(after_half, k, k_next)
        seam_t0 = jnp.where(after_half, t0_k, t0_next)
        blended = (after_half | before_half) & (h > 0)
        t_before, t_after = seam_t0 - h - 1, seam_t0 + h
        plain = self._plain(ints, floats, w, k, tau)
        if h <= 0:
            return plain
        pb = self._plain(ints, floats, w, jnp.maximum(seam - 1, 0), t_before)
        pa = self._plain(ints, floats, w, seam, t_after)
        lin = ((tau - t_before).astype(jnp.float32) / float(2 * h + 1))
        smooth = lin * lin * (3.0 - 2.0 * lin)
        pos = pb[0] + lin[..., None] * (pa[0] - pb[0])
        quat = _slerp(pb[1], pa[1], smooth)
        # Keep each clip's own plane position and heading, blend the height and tilt
        if self.in_place:
            pos = jnp.concatenate([plain[0][..., :2], pos[..., 2:3]], axis=-1)
            tilt = _slerp(_yaw_mul(-_yaw(pb[1]), pb[1]), _yaw_mul(-_yaw(pa[1]), pa[1]), smooth)
            quat = _yaw_mul(_yaw(plain[1]), tilt)
        joints = pb[2] + smooth[..., None] * (pa[2] - pb[2])
        sel = blended[..., None]
        return jnp.where(sel, pos, plain[0]), jnp.where(sel, quat, plain[1]), jnp.where(sel, joints, plain[2])

    def _neighbours(self, time):
        tau = time - (time // self.slot_frames) * self.slot_frames
        first = (tau == 0).astype(jnp.int32)
        last = (tau == self.slot_frames - 1).astype(jnp.int32)
        lo = time - 1 + first
        hi = time + 1 - last
        return lo, hi, self.fps / (hi - lo).astype(jnp.float32)

    def traced(self, name: str, time: Any, body: int | None = None) -> jax.Array:
        time = jnp.asarray(time, jnp.int32)
        now = self.rows(time)
        if name == "joint_pos":
            return now[2]
        lo, hi, scale = self._neighbours(time)
        lo_rows, hi_rows = (self.rows(lo), self.rows(hi)) if name not in ("body_pos_w", "body_quat_w") else (None, None)
        if body is not None and int(body) == int(self.root_body) and name.startswith("body_"):
            return fk_frames_module._root_evaluate(name, now, lo_rows, hi_rows, scale)
        out = fk_frames_module._evaluate(self.model, self.fps, name, now, lo_rows, hi_rows, scale)
        return out if body is None else out[..., int(body), :]

    def traced_all(self, time: Any) -> Dict[str, jax.Array]:
        time = jnp.asarray(time, jnp.int32)
        lo, hi, scale = self._neighbours(time)
        stacked = jnp.stack([time, lo, hi])
        rows = self.rows(stacked)
        pos, quat = fk_frames_module.forward_kinematics(self.model, *rows)
        conj = quat[1] * jnp.asarray([-1.0, -1.0, -1.0, 1.0], jnp.float32)
        return {"joint_pos": rows[2][0], "joint_vel": (rows[2][2] - rows[2][1]) * scale[..., None], "body_pos_w": pos[0], "body_quat_w": quat[0],
                "body_lin_vel_w": (pos[2] - pos[1]) * scale[..., None, None],
                "body_ang_vel_w": fk_frames_module._rotation_vector(fk_frames_module._qmul_xyzw(quat[2], conj)) * scale[..., None, None]}

    def host(self, name: str, index: np.ndarray, body: int | None = None) -> np.ndarray:
        """Return the field at index as numpy. The bound rows must be concrete."""
        if self.bound is None or any(isinstance(x, jax.core.Tracer) for x in self.bound):
            raise RuntimeError("ChainFrames.host: bind concrete chain rows first (the chains exist only per world)")
        return np.asarray(jax.jit(lambda t: self.traced(name, t, body))(jnp.asarray(index, jnp.int32)))

    def body_column(self, name: str, body: int) -> np.ndarray:
        return self.host(name, np.arange(self.num_frames), body=body)


def row_lookup(ints: jax.Array, w: jax.Array, tau: jax.Array, index: jax.Array | None = None, bin_frames: int = 0):
    """Return the row of each read and the next one as (k, its start, k + 1 clipped, its start).
    w: environment, tau: chain frame, index: [N, bins] row at each bin start, None = scan."""
    P = ints.shape[1]
    if index is None:
        t0s = ints[w, :, 0]
        k = jnp.clip(jnp.sum(t0s <= tau[..., None], axis=-1) - 1, 0, P - 1)
        t0_k = jnp.take_along_axis(t0s, k[..., None], axis=-1)[..., 0]
        k_next = jnp.minimum(k + 1, P - 1)
        t0_next = jnp.take_along_axis(t0s, k_next[..., None], axis=-1)[..., 0]
        return k, t0_k, k_next, t0_next
    k0 = index[w, jnp.clip(tau // int(bin_frames), 0, index.shape[1] - 1)]
    s1 = ints[w, jnp.minimum(k0 + 1, P - 1), 0]
    s2 = ints[w, jnp.minimum(k0 + 2, P - 1), 0]
    k = jnp.clip(k0 + ((k0 + 1 < P) & (s1 <= tau)).astype(jnp.int32) + ((k0 + 2 < P) & (s2 <= tau)).astype(jnp.int32), 0, P - 1)
    k_next = jnp.minimum(k + 1, P - 1)
    return k, ints[w, k, 0], k_next, ints[w, k_next, 0]


@dataclasses.dataclass(frozen=True)
class SlotClip:
    """Library clip that stands for the chain of one environment: name and size only."""

    name: str
    num_frames: int
    fps: float
    reversal: int = -1
    replays: bool = True
    scene: Any = None


def virtual_library(store_library: Any, cfg: ChainDrawConfig, num_slots: int, start_fraction: float, frames: ChainFrames):
    """Return the library that the environment tracks: one clip of chain_s per environment."""
    from forget_me_not.environments.jax.tracking.motion import MotionLibrary

    fps = float(store_library.fps)
    L = int(round(cfg.chain_s * fps))
    starts = (np.arange(num_slots, dtype=np.int64) * L)
    ends = starts + L
    last = starts + int(np.floor(float(start_fraction) * (L - 1)))
    last = np.minimum(last, ends - 2)
    frame_clip = np.repeat(np.arange(num_slots), L)
    start_allowed = np.arange(num_slots * L) <= last[frame_clip]
    clips = tuple(SlotClip(name=f"chain_s{w:05d}", num_frames=L, fps=fps) for w in range(num_slots))
    return MotionLibrary(clips=clips, frames=frames, fps=fps, clip_start=starts.astype(np.int32), clip_end=ends.astype(np.int32),
                         clip_reversal=np.full(num_slots, -1, np.int32), start_last=last.astype(np.int32), frame_clip=frame_clip.astype(np.int32),
                         start_allowed=start_allowed, clip_stand=np.zeros(num_slots, np.int32), clip_replays=np.ones(num_slots, bool))


def index_bins(cfg: ChainDrawConfig, fps: float) -> int:
    b = int(cfg.row_index_frames)
    return 0 if not b else -(-int(round(cfg.chain_s * fps)) // b)


def row_index(ints: jax.Array, bins: int, bin_frames: int) -> jax.Array:
    first = jnp.arange(bins, dtype=jnp.int32) * int(bin_frames)
    starts = ints[..., 0]
    k = jax.vmap(lambda s: jnp.searchsorted(s, first, side="right"))(starts) - 1
    return jnp.clip(k, 0, ints.shape[1] - 1).astype(jnp.int32)


def initial_state(num_envs: int, cfg: ChainDrawConfig, fps: float | None = None) -> Dict[str, jax.Array]:
    P = int(cfg.max_pieces)
    out = {INT_KEY: jnp.zeros((num_envs, P, 4), jnp.int32).at[..., 0].set(EMPTY_START).at[:, 0, 0].set(0).at[..., 2].set(1),
           FLOAT_KEY: jnp.zeros((num_envs, P, 5), jnp.float32), STATS_KEY: jnp.zeros((4,), jnp.float32)}
    nb = index_bins(cfg, fps) if (cfg.row_index_frames and fps is not None) else 0
    if cfg.row_index_frames:
        if fps is None:
            raise ValueError("tracker.chain_draw.row_index_frames: the initial state needs the store's rate")
        out[INDEX_KEY] = jnp.zeros((num_envs, nb), jnp.int32)
    if cfg.bank:
        out[BANK_INT_KEY] = jnp.broadcast_to(out[INT_KEY][:1], (int(cfg.bank), P, 4))
        out[BANK_FLOAT_KEY] = jnp.zeros((int(cfg.bank), P, 5), jnp.float32)
        out[BANK_PTR_KEY] = jnp.zeros((), jnp.int32)
        if cfg.row_index_frames:
            out[BANK_INDEX_KEY] = jnp.zeros((int(cfg.bank), nb), jnp.int32)
    return out


def fill_bank(tables: StoreTables, cfg: ChainDrawConfig, key: jax.Array, internal_state: Dict[str, Any], fps: float) -> Dict[str, Any]:
    internal_state = dict(internal_state)
    ints, floats, _ = draw_chains(tables, cfg, key, int(cfg.bank), fps)
    internal_state[BANK_INT_KEY], internal_state[BANK_FLOAT_KEY] = ints, floats
    if cfg.row_index_frames:
        internal_state[BANK_INDEX_KEY] = row_index(ints, index_bins(cfg, fps), int(cfg.row_index_frames))
    internal_state[BANK_PTR_KEY] = jnp.zeros((), jnp.int32)
    return internal_state


def redraw_from_bank(tables: StoreTables, cfg: ChainDrawConfig, key: jax.Array, internal_state: Dict[str, Any], done: jax.Array,
                     fps: float) -> Dict[str, Any]:
    """Give every done environment a random chain of the pool, then refill the oldest chains."""
    internal_state = dict(internal_state)
    take_key, refill_key = jax.random.split(key)
    K, R = int(cfg.bank), min(int(cfg.bank_refill), int(cfg.bank))
    pick = jax.random.randint(take_key, done.shape, 0, K)
    sel = done[:, None, None]
    internal_state[INT_KEY] = jnp.where(sel, internal_state[BANK_INT_KEY][pick], internal_state[INT_KEY])
    internal_state[FLOAT_KEY] = jnp.where(sel, internal_state[BANK_FLOAT_KEY][pick], internal_state[FLOAT_KEY])
    if cfg.row_index_frames:
        internal_state[INDEX_KEY] = jnp.where(done[:, None], internal_state[BANK_INDEX_KEY][pick], internal_state[INDEX_KEY])
    new_i, new_f, stats = draw_chains(tables, cfg, refill_key, R, fps)
    slots = (internal_state[BANK_PTR_KEY] + jnp.arange(R, dtype=jnp.int32)) % K
    internal_state[BANK_INT_KEY] = internal_state[BANK_INT_KEY].at[slots].set(new_i)
    internal_state[BANK_FLOAT_KEY] = internal_state[BANK_FLOAT_KEY].at[slots].set(new_f)
    if cfg.row_index_frames:
        internal_state[BANK_INDEX_KEY] = internal_state[BANK_INDEX_KEY].at[slots].set(row_index(new_i, index_bins(cfg, fps), int(cfg.row_index_frames)))
    internal_state[BANK_PTR_KEY] = (internal_state[BANK_PTR_KEY] + R) % K
    drawn = jnp.sum(done).astype(jnp.float32)
    internal_state[STATS_KEY] = jnp.stack([drawn, jnp.zeros((), jnp.float32), jnp.mean(stats["short"]), jnp.mean(stats["pieces"])])
    return internal_state


def redraw(tables: StoreTables, cfg: ChainDrawConfig, key: jax.Array, internal_state: Dict[str, Any], done: jax.Array, fps: float,
           budget: int | None = None, member_cum_dyn: jax.Array | None = None, lazy: bool = False) -> Dict[str, Any]:
    """Draw new chains for the first budget environments that done marks. Keep the other rows."""
    extra = {} if member_cum_dyn is None else {"member_cum_dyn": member_cum_dyn, "return_clips": True}
    if lazy:
        from forget_me_not.environments.jax.state import reset_cond

        def draw_chains(tables, cfg, key, count, fps, **kwargs):  # noqa: F811
            produce = lambda: _draw_chains(tables, cfg, key, count, fps, **kwargs)  # noqa: E731
            unused = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), jax.eval_shape(produce))
            return reset_cond(done, produce, unused)
    else:
        draw_chains = _draw_chains
    internal_state = dict(internal_state)
    num = int(done.shape[0])
    budget = num if budget is None else min(int(budget), num)
    ints, floats = internal_state[INT_KEY], internal_state[FLOAT_KEY]
    if budget >= num:
        if extra:
            new_i, new_f, stats, new_c = draw_chains(tables, cfg, key, num, fps, **extra)
            internal_state[CLIPS_KEY] = jnp.where(done[:, None], new_c, internal_state[CLIPS_KEY])
        else:
            new_i, new_f, stats = draw_chains(tables, cfg, key, num, fps)
        sel = done[:, None, None]
        ints, floats = jnp.where(sel, new_i, ints), jnp.where(sel, new_f, floats)
        drawn = jnp.sum(done).astype(jnp.float32)
        overflow = jnp.zeros((), jnp.float32)
        mask = done
    else:
        order = jnp.argsort((~done).astype(jnp.int32), stable=True)
        idx = order[:budget]
        if extra:
            new_i, new_f, stats, new_c = draw_chains(tables, cfg, key, budget, fps, **extra)
            old_c = internal_state[CLIPS_KEY]
            internal_state[CLIPS_KEY] = old_c.at[idx].set(jnp.where(done[idx][:, None], new_c, old_c[idx]))
        else:
            new_i, new_f, stats = draw_chains(tables, cfg, key, budget, fps)
        take = done[idx]
        ints = ints.at[idx].set(jnp.where(take[:, None, None], new_i, ints[idx]))
        floats = floats.at[idx].set(jnp.where(take[:, None, None], new_f, floats[idx]))
        if cfg.row_index_frames:
            old_index = internal_state[INDEX_KEY]
            internal_state[INDEX_KEY] = old_index.at[idx].set(row_index(ints[idx], old_index.shape[1], int(cfg.row_index_frames)))
        drawn = jnp.sum(take).astype(jnp.float32)
        overflow = jnp.sum(done).astype(jnp.float32) - drawn
        mask = take
    weight = jnp.maximum(jnp.sum(mask).astype(jnp.float32), 1.0)
    short = jnp.sum(jnp.where(mask, stats["short"], 0.0)) / weight
    pieces = jnp.sum(jnp.where(mask, stats["pieces"], 0.0)) / weight
    old = internal_state.get(STATS_KEY, jnp.zeros((4,), jnp.float32))
    any_drawn = drawn > 0
    internal_state[STATS_KEY] = jnp.stack([drawn, overflow, jnp.where(any_drawn, short, old[2]), jnp.where(any_drawn, pieces, old[3])])
    internal_state[INT_KEY], internal_state[FLOAT_KEY] = ints, floats
    if cfg.row_index_frames and budget >= num:
        internal_state[INDEX_KEY] = row_index(ints, internal_state[INDEX_KEY].shape[1], int(cfg.row_index_frames))
    return internal_state


def failure_initial(tables: StoreTables) -> jax.Array:
    return jnp.zeros((2, int(tables.clip_len.shape[0])), jnp.float32)


def current_clips(tables: StoreTables, ints: jax.Array, time: jax.Array, slot_frames: int) -> jax.Array:
    tau = jnp.asarray(time, jnp.int32) - (jnp.asarray(time, jnp.int32) // int(slot_frames)) * int(slot_frames)
    t0s = ints[:, :, 0]
    k = jnp.clip(jnp.sum(t0s <= tau[:, None], axis=-1) - 1, 0, ints.shape[1] - 1)
    src = jnp.take_along_axis(ints[:, :, 1], k[:, None], axis=1)[:, 0]
    return jnp.clip(jnp.searchsorted(jnp.asarray(tables.clip_start), src, side="right") - 1, 0, int(tables.clip_start.shape[0]) - 1)


def row_of(ints: jax.Array, time: jax.Array, slot_frames: int) -> jax.Array:
    tau = jnp.asarray(time, jnp.int32) - (jnp.asarray(time, jnp.int32) // int(slot_frames)) * int(slot_frames)
    return jnp.clip(jnp.sum(ints[:, :, 0] <= tau[:, None], axis=-1) - 1, 0, ints.shape[1] - 1)


def failure_update(tables: StoreTables, cfg: ChainDrawConfig, fail: jax.Array, ints: jax.Array, time: jax.Array, failed: jax.Array,
                   fps: float, slot_frames: int, counted: jax.Array | None = None, row_clips: jax.Array | None = None) -> jax.Array:
    gamma = 0.5 ** (1.0 / float(cfg.failure_half_life_steps))
    if row_clips is None:
        clip = current_clips(tables, ints, time, slot_frames)
    else:
        clip = jnp.take_along_axis(row_clips, row_of(ints, time, slot_frames)[:, None], axis=1)[:, 0]
    weight = jnp.ones(clip.shape, jnp.float32) if counted is None else counted.astype(jnp.float32)
    C = fail.shape[1]
    exposure = jnp.zeros((C,), jnp.float32).at[clip].add(weight / float(fps))
    failures = jnp.zeros((C,), jnp.float32).at[clip].add(weight * failed.astype(jnp.float32))
    return jnp.stack([gamma * fail[0] + failures, gamma * fail[1] + exposure])


def failure_factors(tables: StoreTables, cfg: ChainDrawConfig, fail: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the draw factor of each clip [C] and the failure rate of the store (1/s)."""
    F, E = fail[0], fail[1]
    rate = (jnp.sum(F) + 1e-9) / (jnp.sum(E) + 1e-6)
    prior = float(cfg.failure_prior_s)
    h = (F + rate * prior) / (E + prior)
    lens = jnp.asarray(tables.clip_len, jnp.float32)
    cat = jnp.asarray(tables.clip_cat)
    G = len(tables.categories)
    h_cat = jax.ops.segment_sum(h * lens, cat, num_segments=G) / jnp.maximum(jax.ops.segment_sum(lens, cat, num_segments=G), 1.0)
    f = float(cfg.failure_floor)
    factor = f + (1.0 - f) * h / jnp.maximum(h_cat[cat], 1e-12)
    return factor, rate


def failure_member_cum(tables: StoreTables, cfg: ChainDrawConfig, fail: jax.Array, fps: float) -> jax.Array:
    """Return the running draw weight over members, length times failure factor. Shape [C + 1]."""
    factor, _ = failure_factors(tables, cfg, fail)
    base = (jnp.ones_like(factor) if cfg.motion_weights == "uniform" else jnp.asarray(tables.clip_len, jnp.float32) / float(fps))
    weight = (base * factor)[jnp.asarray(tables.members)]
    return jnp.concatenate([jnp.zeros((1,), jnp.float32), jnp.cumsum(weight)])


def failure_log(tables: StoreTables, cfg: ChainDrawConfig, fail: jax.Array) -> Dict[str, jax.Array]:
    factor, rate = failure_factors(tables, cfg, fail)
    lens = jnp.asarray(tables.clip_len, jnp.float32)
    boosted = jnp.sum(jnp.where(factor > 1.0, lens * factor, 0.0)) / jnp.maximum(jnp.sum(lens * factor), 1e-6)
    return {"chain_fail_per_min": rate * 60.0, "chain_fail_factor_max": jnp.max(factor), "chain_fail_share_boosted": boosted}


def log_values(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    stats = internal_state[STATS_KEY]
    return {name: stats[k] for k, name in enumerate(LOG_NAMES)}


def chain_pieces(ints: np.ndarray, floats: np.ndarray, store_start: np.ndarray, store_names: Sequence[str], fps: float) -> list:
    """Return the rows of one environment as [(store clip, start frame in clip, frames, hold)]."""
    out = []
    starts = np.asarray(store_start)
    for row in np.asarray(ints):
        if int(row[0]) >= EMPTY_START:
            continue
        clip = int(np.searchsorted(starts, int(row[1]), side="right") - 1)
        out.append((clip, int(row[1]) - int(starts[clip]), int(row[2]), int(row[3])))
    return out


# Module-level name of draw_chains for redraw, which shadows it with a local function
_draw_chains = draw_chains
