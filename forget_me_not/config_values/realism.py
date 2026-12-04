"""Scene ranges of the stepping stones. Width 0 is the real course, width 1 is the widest."""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

COPY = "reference_room"

Range = Tuple[float, float]

# Frame: x from the front edge of the start platform, y from its centre, z from its top
# Parameter: (value of the real course, range at width 0, range at width 1) in m and deg
KNOBS: Dict[str, Tuple[float, Range, Range]] = {
    "start_depth": (1.07, (1.02, 1.12), (1.0, 2.6)),
    "start_width": (1.83, (1.78, 1.88), (1.5, 2.6)),
    "start_yaw": (0.0, (-1.0, 1.0), (-8.0, 8.0)),
    "pit_depth": (0.845, (0.82, 0.87), (0.5, 1.0)),
    "post_count": (3.0, (3.0, 3.0), (1.0, 12.0)),
    "post_size": (0.236, (0.226, 0.246), (0.20, 0.69)),
    "post_first_gap": (0.2645, (0.2495, 0.2795), (0.1, 0.6)),
    "post_pitch": (0.592, (0.582, 0.602), (0.45, 0.9)),
    "post_last_gap": (0.369, (0.354, 0.384), (0.1, 0.8)),
    "post_top": (-0.032, (-0.045, -0.02), (-0.12, 0.12)),
    "post_lateral": (0.0022, (-0.0178, 0.0222), (-0.3, 0.3)),
    "post_line_yaw": (1.6, (0.6, 2.6), (-5.0, 5.0)),
    "post_step": (0.0, (-0.01, 0.01), (-0.3, 0.3)),
    "post_yaw": (0.0, (-1.0, 1.0), (-10.0, 10.0)),
    "handle_reach": (0.04, (0.02, 0.06), (0.0, 0.12)),
    "handle_below": (0.10, (0.05, 0.2), (0.03, 0.4)),
    "far_depth": (0.915, (0.865, 0.965), (0.85, 2.0)),
    "far_width": (1.79, (1.74, 1.84), (1.5, 2.4)),
    "far_top": (-0.004, (-0.02, 0.01), (-0.10, 0.10)),
    "far_yaw": (-7.0, (-9.0, -5.0), (-10.0, 10.0)),
    "far_lateral": (-0.0459, (-0.0759, -0.0159), (-0.6, 0.6)),  # from the y of the last stone
    "grid_cell_along": (0.25903, (0.25403, 0.26403), (0.2, 0.5)),
    "grid_cell_across": (0.25585, (0.25085, 0.26085), (0.2, 0.5)),
    "grid_bar": (0.037, (0.034, 0.040), (0.02, 0.08)),
    "grid_height": (0.235, (0.225, 0.245), (0.1, 0.4)),
    "grid_yaw": (1.6, (0.6, 2.6), (-5.0, 5.0)),
    "grid_near": (-0.08, (-0.11, -0.05), (-0.3, 0.3)),
    "grid_lateral": (0.0005, (-0.0195, 0.0205), (-0.3, 0.3)),
    "robot_behind": (0.48, (0.40, 0.56), (0.3, 2.3)),
    "robot_lateral": (0.078, (-0.022, 0.178), (-0.4, 0.4)),
    "robot_yaw": (-2.6, (-7.6, 2.4), (-10.0, 10.0)),
}

# Probability that an episode has the item: (real course, width 0, width 1)
SHARES: Dict[str, Tuple[float, float, float]] = {
    "grid_share": (1.0, 1.0, 0.5),
    "handle_share": (1.0, 1.0, 0.5),
}

GRID_CELLS_ALONG = 7
GRID_CELLS_ACROSS = 3
HANDLE_HALF_LENGTH = 0.4  # share of the stone size
HANDLE_HALF_HEIGHT = 0.015
ROBOT_BACK_MARGIN = 0.3
GRID_TOP_BELOW = 0.35

ROOM_FOLLOWS_KEY = "realism_room_follows_course"
GRID2_KEY = "realism_grid_varied_cells"
GRID2 = {"across_bars": (2, 8), "along_bars": (2, 4), "cell_along": (0.15, 0.6), "cell_across": (0.15, 0.6), "near": (-0.4, 0.8),
         "bar": (0.02, 0.08), "height": (0.05, 0.4), "jitter": 0.25, "yaw": 3.0, "bar_share": 0.85, "trim_share": 0.3, "trim": 0.4}
GRID_SHARE = 0.8


def lerp(a: float, b: float, w: float) -> float:
    return a + (b - a) * w


def knob_range(name: str, width: float) -> Range:
    _, (lo0, hi0), (lo1, hi1) = KNOBS[name]
    return lerp(lo0, lo1, width), lerp(hi0, hi1, width)


def share(name: str, width: float) -> float:
    _, p0, p1 = SHARES[name]
    return lerp(p0, p1, width)


def terrain_config(width: float, overrides: Mapping[str, Range | float] | None = None) -> Dict[str, float]:
    if not 0.0 <= float(width) <= 1.0:
        raise ValueError(f"realism width must be in [0, 1], got {width}")
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(KNOBS) - set(SHARES))
    if unknown:
        raise ValueError(f"realism: unknown overrides {unknown}")
    out: Dict[str, float] = {"realism_width": float(width)}
    for name in KNOBS:
        lo, hi = overrides.get(name, knob_range(name, width))
        out[f"realism_{name}_lo"] = round(float(lo), 6)
        out[f"realism_{name}_hi"] = round(float(hi), 6)
    for name in SHARES:
        out[f"realism_{name}"] = round(float(overrides.get(name, share(name, width))), 6)
    return out


def copy_config() -> Dict[str, float]:
    """Return the terrain settings of the real course, without any range."""
    return terrain_config(0.0, {**{k: (c, c) for k, (c, _, _) in KNOBS.items()}, **{k: c for k, (c, _, _) in SHARES.items()}})


HANDLE_KNOBS: Dict[str, Tuple[float, Range, Range]] = {
    "handle_length": (0.16, (0.12, 0.20), (0.06, 0.30)),
    "handle_height": (0.02, (0.012, 0.03), (0.008, 0.06)),
}
HANDLE_FIT: Dict[str, Tuple[float, Range, Range]] = {
    "handle_reach": (0.04, (0.03, 0.05), (0.0, 0.12)),
    "handle_below": (0.07, (0.04, 0.10), (0.02, 0.4)),
}
HANDLE_SHARES: Dict[str, Tuple[float, float, float]] = {
    "handle_post_share": (1.0, 0.95, 0.5),
    "handle_side_share": (1.0, 0.95, 0.6),
}

# U-shaped handle of a square bar, where handle_height is the side length of the bar
HANDLE_U_KNOBS: Dict[str, Tuple[float, Range, Range]] = {
    "handle_reach": (0.068, (0.063, 0.073), (0.0, 0.12)),
    "handle_below": (0.075, (0.070, 0.080), (0.02, 0.4)),
    "handle_length": (0.136, (0.131, 0.141), (0.06, 0.30)),
    "handle_height": (0.017, (0.012, 0.022), (0.008, 0.06)),
}
HANDLE_U_LEGS = 2

# Room of the real course: (value, range) of the gaps from the platforms to walls and stairs
ROOM_KNOBS: Dict[str, Tuple[float, Range]] = {
    "room_back_gap": (0.02, (0.0, 0.10)),
    "room_left_gap": (0.735, (0.55, 0.95)),
    "room_far_gap": (3.0, (2.0, 4.0)),
    "room_stair_front": (0.25, (0.10, 0.40)),
    "room_stair_gap": (0.055, (0.0, 0.15)),
    "room_stair_width": (1.23, (0.9, 1.6)),
    "room_stair_top": (0.105, (-0.05, 0.15)),
}
ROOM_KNOBS_BASE: Dict[str, Tuple[float, Range]] = dict(ROOM_KNOBS)
ROOM_FIT: Dict[str, Tuple[float, Range]] = {
    "room_back_gap": (0.0, (0.0, 0.01)),
    "room_left_gap": (0.795, (0.765, 0.825)),
    "room_far_gap": (1.92, (1.87, 1.97)),
    "room_stair_front": (0.31, (0.28, 0.34)),
    "room_stair_gap": (0.073, (0.063, 0.083)),
    "room_stair_width": (1.33, (1.30, 1.36)),
    "room_stair_top": (-0.015, (-0.025, -0.005)),
    "room_stair_rise": (0.17, (0.165, 0.175)),
}
ROOM_KNOBS = {**ROOM_KNOBS_BASE, **ROOM_FIT}
ROOM_STEPS = 5
ROOM_STAIR_TREADS = (0.395, 0.25, 0.23, 0.26, 0.245)  # m, from the top step down
ROOM_SLOTS = 3 + ROOM_STEPS
ROOM_WALL_HALF_THICKNESS = 0.05
ROOM_WALL_HEIGHT = 2.4
ROOM_MAX_WIDTH = 0.5  # largest value of the width parameter that allows the room


def handle_config(width: float, fitted: bool = True, overrides: Mapping[str, Range | float] | None = None,
                  u_shape: bool = True) -> Dict[str, float]:
    """Return the handle settings at a width, to merge over the output of terrain_config."""
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(HANDLE_KNOBS) - set(HANDLE_SHARES) - set(HANDLE_FIT))
    if unknown:
        raise ValueError(f"realism handles: unknown overrides {unknown}")
    out: Dict[str, float] = {}
    shape = HANDLE_U_KNOBS if u_shape else {**HANDLE_KNOBS, **(HANDLE_FIT if fitted else {})}
    for name, (_, (lo0, hi0), (lo1, hi1)) in shape.items():
        lo, hi = overrides.get(name, (lerp(lo0, lo1, width), lerp(hi0, hi1, width)))
        out[f"realism_{name}_lo"] = round(float(lo), 6)
        out[f"realism_{name}_hi"] = round(float(hi), 6)
    for name, (_, p0, p1) in HANDLE_SHARES.items():
        out[f"realism_{name}"] = round(float(overrides.get(name, lerp(p0, p1, width))), 6)
    if u_shape:
        out["realism_handle_u"] = 1.0
    return out


def room_config(width: float, overrides: Mapping[str, Range] | None = None, estimate: bool = False) -> Dict[str, float]:
    if float(width) > ROOM_MAX_WIDTH:
        raise ValueError(f"realism room: the reference room copy only (width <= {ROOM_MAX_WIDTH}), got {width}; the wide stepping stones course never models the room")
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(ROOM_KNOBS))
    if unknown:
        raise ValueError(f"realism room: unknown overrides {unknown}")
    out: Dict[str, float] = {"realism_room": 1.0}
    for name, (_, rng) in (ROOM_KNOBS_BASE if estimate else ROOM_KNOBS).items():
        lo, hi = overrides.get(name, rng)
        out[f"realism_{name}_lo"] = round(float(lo), 6)
        out[f"realism_{name}_hi"] = round(float(hi), 6)
    return out


# Two square pillars of the room: (value, range), the positions are gaps between faces in m
PILLAR_KNOBS: Dict[str, Tuple[float, Range]] = {
    "room_pillar_size": (0.126, (0.11, 0.14)),
    "room_pillar1_back": (0.21, (0.18, 0.24)),
    "room_pillar1_left": (0.23, (0.20, 0.26)),
    "room_pillar2_far": (0.175, (0.145, 0.205)),
    "room_pillar2_left": (0.47, (0.44, 0.50)),
}
PILLAR_SLOTS = 2

# Colours: (rgb of the real course, low end, high end), one draw in [0, 1] per group and environment
PALETTE: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = {
    "mat": ((0.05, 0.05, 0.05), (0.03, 0.03, 0.03), (0.09, 0.09, 0.09)),
    "post": ((0.72, 0.54, 0.35), (0.64, 0.47, 0.29), (0.80, 0.61, 0.41)),
    "grid": ((0.72, 0.54, 0.35), (0.64, 0.47, 0.29), (0.80, 0.61, 0.41)),
    "handle": ((0.55, 0.56, 0.58), (0.48, 0.49, 0.51), (0.62, 0.63, 0.65)),
    "wall": ((0.13, 0.13, 0.13), (0.06, 0.06, 0.06), (0.20, 0.20, 0.20)),
    "stair": ((0.21, 0.22, 0.23), (0.16, 0.17, 0.18), (0.26, 0.27, 0.28)),
    "pillar": ((0.08, 0.12, 0.35), (0.05, 0.08, 0.28), (0.12, 0.16, 0.42)),
}
PALETTE_CHANNELS = ("r", "g", "b")


def pillar_config(overrides: Mapping[str, Range] | None = None) -> Dict[str, float]:
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(PILLAR_KNOBS))
    if unknown:
        raise ValueError(f"realism pillars: unknown overrides {unknown}")
    out: Dict[str, float] = {"realism_room_pillars": 1.0}
    for name, (_, rng) in PILLAR_KNOBS.items():
        lo, hi = overrides.get(name, rng)
        out[f"realism_{name}_lo"] = round(float(lo), 6)
        out[f"realism_{name}_hi"] = round(float(hi), 6)
    return out


def palette_config() -> Dict[str, float]:
    out: Dict[str, float] = {"realism_palette": 1.0}
    for group, (_, lo, hi) in PALETTE.items():
        for c, a, b in zip(PALETTE_CHANNELS, lo, hi):
            out[f"realism_palette_{group}_{c}_lo"] = round(float(a), 6)
            out[f"realism_palette_{group}_{c}_hi"] = round(float(b), 6)
    return out


def palette_ranges(given: Mapping[str, float]) -> Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    if float(given.get("realism_palette", 0.0)) <= 0.0:
        return {}
    return {group: (tuple(float(given[f"realism_palette_{group}_{c}_lo"]) for c in PALETTE_CHANNELS),
                    tuple(float(given[f"realism_palette_{group}_{c}_hi"]) for c in PALETTE_CHANNELS)) for group in PALETTE}


# Stairs and pillars at random places in the room, (low, high) in m or deg, needs realism_room
ROOM_OBJECTS_KNOBS: Dict[str, Range] = {
    "room_objects_stair_along": (0.0, 1.0),
    "room_objects_stair_gap": (0.0, 1.2),
    "room_objects_stair_steps": (2.0, 8.0),
    "room_objects_stair_tread": (0.22, 0.40),
    "room_objects_stair_rise": (0.10, 0.20),
    "room_objects_stair_width": (0.6, 2.0),
    "room_objects_stair_landing": (0.0, 1.0),
    "room_objects_stair_yaw": (-20.0, 20.0),
    "room_objects_pillar_along": (0.0, 1.0),
    "room_objects_pillar_gap": (0.0, 2.0),
    "room_objects_pillar_size": (0.08, 0.6),
    "room_objects_pillar_height": (0.0, 1.0),
    "room_objects_pillar_yaw": (0.0, 90.0),
    "room_objects_pillar_across": (0.0, 1.0),
}
ROOM_OBJECTS_SHARES: Dict[str, float] = {
    "room_objects_stair_share": 0.5,
    "room_objects_second_share": 0.25,
    "room_objects_landing_share": 0.5,
    "room_objects_pillar_share": 0.5,
    "room_objects_pillar_slot_share": 0.5,
    "room_objects_pillar_full_share": 0.4,
    "room_objects_pillar_end_share": 0.2,
}
ROOM_OBJECTS_CLEAR = 0.25
ROOM_OBJECTS_STAIRS = 2
ROOM_OBJECTS_STEPS = 8
ROOM_OBJECTS_STAIR_SLOTS = ROOM_OBJECTS_STAIRS * ROOM_OBJECTS_STEPS
ROOM_OBJECTS_PILLAR_SLOTS = 4
ROOM_OBJECTS_PILLAR_FLOOR = 0.3
ROOM_OBJECTS_END_SPREAD = 0.5


def room_objects_config(overrides: Mapping[str, Range | float] | None = None, clear: float = ROOM_OBJECTS_CLEAR) -> Dict[str, float]:
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(ROOM_OBJECTS_KNOBS) - set(ROOM_OBJECTS_SHARES))
    if unknown:
        raise ValueError(f"realism room_objects: unknown overrides {unknown}")
    if not 0.1 <= float(clear) <= 1.0:
        raise ValueError(f"realism room_objects: clear {clear} must lie in [0.1, 1.0] m")
    out: Dict[str, float] = {"realism_room_objects": 1.0, "realism_room_objects_clear": float(clear)}
    for name, rng in ROOM_OBJECTS_KNOBS.items():
        lo, hi = overrides.get(name, rng)
        out[f"realism_{name}_lo"] = round(float(lo), 6)
        out[f"realism_{name}_hi"] = round(float(hi), 6)
    for name, p in ROOM_OBJECTS_SHARES.items():
        out[f"realism_{name}"] = round(float(overrides.get(name, p)), 6)
    return out
