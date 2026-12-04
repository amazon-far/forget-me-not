"""Ranges of the stepping stones as functions of the curriculum difficulty."""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

from forget_me_not.config_values import realism as _realism

D_FAST = 0.8  # curriculum difficulty at which the fast ends reach their final value
# Parameter: (value at difficulty 0, (low end at 1, fast), (high end at 1, fast)) in m
STONE_KNOBS: Dict[str, Tuple[float, Tuple[float, bool], Tuple[float, bool]]] = {
    "size": (0.69, (0.20, True), (0.30, False)),
    "pitch": (0.69, (0.50, True), (0.80, False)),
    "first_gap": (0.0, (0.05, False), (0.60, True)),
    "last_gap": (0.0, (0.05, False), (0.70, True)),
    "top": (0.0, (-0.06, False), (0.04, False)),  # stone tops above the start platform
}
COUNT_MIN_HARD = 2
STRAIGHT_SHARE = 0.25
EPISODE_KNOBS = ("size", "pitch", "first_gap", "last_gap", "top", "count", "straight")

W2_KNOBS: Dict[str, Tuple[float, Tuple[float, bool], Tuple[float, bool]]] = {
    "pitch": (0.69, (0.50, True), (0.70, False)),
    "first_gap": (0.0, (0.05, False), (0.45, True)),
    "last_gap": (0.0, (0.05, False), (0.50, True)),
}
W2_WALK_SCALE = 0.5
WALK_SCALE_KEY = "wide_walk_scale"

# Set all three or none: a share of the episodes draws the stone size from its own range
NARROW_SHARE_KEY, NARROW_LO_KEY, NARROW_HI_KEY = "wide_narrow_share", "wide_narrow_size_lo", "wide_narrow_size_hi"
NARROW_KEYS = (NARROW_SHARE_KEY, NARROW_LO_KEY, NARROW_HI_KEY)
NARROW_POSTS = {NARROW_SHARE_KEY: 0.25, NARROW_LO_KEY: 0.22, NARROW_HI_KEY: 0.30}

SIZE_D_FAST_KEY = "wide_size_d_fast"
FAST_SIZE = {SIZE_D_FAST_KEY: 0.48}

KNOB_D_FAST_KEYS = {name: f"wide_{name}_d_fast" for name in ("pitch", "first_gap", "last_gap", "top")}
COUNT_MAX_KEY = "wide_count_max"
ROUND_TRIP_COURSE = {SIZE_D_FAST_KEY: 0.48, KNOB_D_FAST_KEYS["last_gap"]: 0.61, KNOB_D_FAST_KEYS["top"]: 0.84, COUNT_MAX_KEY: 10.0}
TOP_LO_FAST = {"wide_top_lo_fast": 1.0}

# Set all three or none: the step range of the sideways random walk of the stone line
WALK_RANGE_MID_KEY, WALK_RANGE_TOP_KEY, WALK_MID_LEVEL_KEY = "wide_walk_range_mid", "wide_walk_range_top", "wide_walk_mid_level"
WALK_RAMP_KEYS = (WALK_RANGE_MID_KEY, WALK_RANGE_TOP_KEY, WALK_MID_LEVEL_KEY)
WALK_RANGES = {WALK_RANGE_MID_KEY: 0.6, WALK_RANGE_TOP_KEY: 0.9, WALK_MID_LEVEL_KEY: 0.5}
STRAIGHT_SHARE = 0.05
WALK_LIMIT = 50.0  # m, large enough to have no effect

# Set all six or none: a share of the episodes places the stones in a zigzag
ZIGZAG_SHARE_KEY, ZIGZAG_FULL_LEVEL_KEY = "wide_zigzag_share", "wide_zigzag_full_level"
ZIGZAG_STEP_LO_KEY, ZIGZAG_STEP_HI_KEY = "wide_zigzag_step_lo", "wide_zigzag_step_hi"
ZIGZAG_SIZE_LO_KEY, ZIGZAG_SIZE_HI_KEY = "wide_zigzag_size_lo", "wide_zigzag_size_hi"
ZIGZAG_KEYS = (ZIGZAG_SHARE_KEY, ZIGZAG_FULL_LEVEL_KEY, ZIGZAG_STEP_LO_KEY, ZIGZAG_STEP_HI_KEY, ZIGZAG_SIZE_LO_KEY, ZIGZAG_SIZE_HI_KEY)
ZIGZAG_COURSE = {ZIGZAG_SHARE_KEY: 0.2, ZIGZAG_FULL_LEVEL_KEY: 0.3, ZIGZAG_STEP_LO_KEY: 0.45, ZIGZAG_STEP_HI_KEY: 0.70,
        ZIGZAG_SIZE_LO_KEY: 0.22, ZIGZAG_SIZE_HI_KEY: 0.26}

# The real course
LAB = {name: _realism.KNOBS[key][0] for name, key in (("size", "post_size"), ("pitch", "post_pitch"),
                                                       ("first_gap", "post_first_gap"), ("last_gap", "post_last_gap"),
                                                       ("top", "post_top"))}
LAB["count"] = int(_realism.KNOBS["post_count"][0])
LAB["gap"] = LAB["first_gap"] + (LAB["count"] - 1) * LAB["pitch"] + LAB["size"] + LAB["last_gap"]
LAB_LEVELS = (0.8, 0.9)


def _share(d: float, fast: bool, d_fast: float = D_FAST) -> float:
    return min(1.0, d / d_fast) if fast else d


def w2_table() -> Dict[str, Tuple[float, Tuple[float, bool], Tuple[float, bool]]]:
    return {**STONE_KNOBS, **W2_KNOBS}


def knob_range(name: str, d: float, table: Mapping[str, Tuple[float, Tuple[float, bool], Tuple[float, bool]]] | None = None,
               size_d_fast: float | None = None, d_fasts: Mapping[str, float] | None = None) -> Tuple[float, float]:
    """Return the (low, high) range of a parameter at curriculum difficulty d in [0, 1]."""
    easy, (lo, fast_lo), (hi, fast_hi) = (STONE_KNOBS if table is None else table)[name]
    df = D_FAST if (size_d_fast is None or name != "size") else float(size_d_fast)
    if d_fasts and name in d_fasts and name != "size":
        df = float(d_fasts[name])
    return easy + (lo - easy) * _share(d, fast_lo, df), easy + (hi - easy) * _share(d, fast_hi, df)


def count_range(d: float, columns: int, columns_min_easy: int | None) -> Tuple[int, int]:
    easy = columns if columns_min_easy is None else int(columns_min_easy)
    return int(round(easy + (min(COUNT_MIN_HARD, easy) - easy) * min(1.0, d / D_FAST))), int(columns)


def gap_range(d: float, columns: int, columns_min_easy: int | None, table=None) -> Tuple[float, float]:
    """Return the range of the distance between the two platforms at curriculum difficulty d."""
    (s0, s1), (p0, p1) = knob_range("size", d, table), knob_range("pitch", d, table)
    (f0, f1), (l0, l1) = knob_range("first_gap", d, table), knob_range("last_gap", d, table)
    n0, n1 = count_range(d, columns, columns_min_easy)
    return f0 + l0 + s0 + (n0 - 1) * max(p0, s0), f1 + l1 + s1 + (n1 - 1) * max(p1, s1)


def course_check(d: float, columns: int = 12, columns_min_easy: int | None = 4, table=None) -> Dict[str, Tuple[float, float, float, bool]]:
    """Return {parameter: (low, high, real course value, inside)} at curriculum difficulty d."""
    out = {}
    for name in ("size", "pitch", "first_gap", "last_gap", "top"):
        lo, hi = knob_range(name, d, table)
        lo, hi = min(lo, hi), max(lo, hi)
        out[name] = (lo, hi, LAB[name], lo <= LAB[name] <= hi)
    lo, hi = count_range(d, columns, columns_min_easy)
    out["count"] = (float(lo), float(hi), float(LAB["count"]), lo <= LAB["count"] <= hi)
    lo, hi = gap_range(d, columns, columns_min_easy, table)
    out["gap"] = (lo, hi, LAB["gap"], lo <= LAB["gap"] <= hi)
    return out


def terrain_config(knobs: Mapping[str, Tuple[float, Tuple[float, bool], Tuple[float, bool]]] | None = None,
                   straight_share: float = STRAIGHT_SHARE, walk_scale: float | None = None) -> Dict[str, float]:
    table = {**STONE_KNOBS, **dict(knobs or {})}
    unknown = sorted(set(table) - set(STONE_KNOBS))
    if unknown:
        raise ValueError(f"wide course: unknown knobs {unknown}")
    out: Dict[str, float] = {"wide_course": 1.0, "wide_d_fast": D_FAST, "wide_count_min_hard": float(COUNT_MIN_HARD),
                             "wide_straight_share": float(straight_share)}
    for name, (easy, (lo, fast_lo), (hi, fast_hi)) in table.items():
        out[f"wide_{name}_easy"] = float(easy)
        out[f"wide_{name}_lo1"] = float(lo)
        out[f"wide_{name}_hi1"] = float(hi)
        out[f"wide_{name}_lo_fast"] = float(fast_lo)
        out[f"wide_{name}_hi_fast"] = float(fast_hi)
    if walk_scale is not None:
        if not 0.0 <= float(walk_scale) <= 1.0:
            raise ValueError(f"wide course: walk_scale {walk_scale} outside [0, 1]")
        out[WALK_SCALE_KEY] = float(walk_scale)
    return out


def terrain_config_w2() -> Dict[str, float]:
    return terrain_config(W2_KNOBS, walk_scale=W2_WALK_SCALE)


HANDLE_RANGES = {"handle_reach": (0.03, 0.11), "handle_below": (0.03, 0.15), "handle_length": (0.08, 0.22),
                 "handle_height": (0.01, 0.03), "handle_post_share": 0.6, "handle_side_share": 0.75}
ROOM_RANGES = {"room_back_gap": (0.0, 1.0), "room_left_gap": (0.0, 2.5), "room_far_gap": (0.0, 3.0),
               "room_stair_front": (0.05, 0.8), "room_stair_gap": (0.0, 0.4), "room_stair_width": (0.6, 1.8),
               "room_stair_top": (-0.25, 0.10), "room_stair_rise": (0.10, 0.20)}
PILLAR_RANGES = {"room_pillar_size": (0.08, 0.40), "room_pillar1_back": (0.0, 1.0), "room_pillar1_left": (0.0, 1.5),
                 "room_pillar2_far": (0.0, 1.5), "room_pillar2_left": (0.0, 1.5)}
ROOM_SHARES = {"room_wall_share": 0.7, "room_stair_share": 0.5, "room_pillar_share": 0.5, "room_mirror": 0.5}
CLUTTER = {"clutter_probability": 0.7, "clutter_side_gap_min": 0.3, "clutter_back_gap_min": 0.05}


def s_scene_config() -> Dict[str, float]:
    """Return the scene settings of the course, to merge over the output of terrain_config."""
    out: Dict[str, float] = {"stone_corridor": 1.0, **CLUTTER, **_realism.terrain_config(1.0)}
    shape = {k: v for k, v in HANDLE_RANGES.items() if isinstance(v, tuple)}
    shares = {k: v for k, v in HANDLE_RANGES.items() if not isinstance(v, tuple)}
    out.update(_realism.handle_config(1.0, overrides={**shape, **shares}))
    out["realism_room"] = 1.0
    for name, (lo, hi) in {**ROOM_RANGES, **PILLAR_RANGES}.items():
        out[f"realism_{name}_lo"] = float(lo)
        out[f"realism_{name}_hi"] = float(hi)
    out["realism_room_pillars"] = 1.0
    out.update(_realism.palette_config())
    out["realism_wide"] = 1.0
    out.update({f"realism_{k}": float(v) for k, v in ROOM_SHARES.items()})
    return out
