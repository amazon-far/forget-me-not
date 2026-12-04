from __future__ import annotations

import dataclasses
import math
from typing import Any, Tuple

import jax
import jax.numpy as jnp

TOPOLOGY_PARAM = "arena_topology"
LINK_STONES, LINK_PLAIN, LINK_OPEN, LINK_DOUBLE = range(4)
LINK_NAMES = ("stones", "plain", "open", "double")
PART_NONE, PART_ACROSS, PART_ALONG = range(3)
PART_NAMES = ("none", "across", "along")
LAYOUT_DEFAULT, LAYOUT_HUGE, LAYOUT_MULTI = range(3)
LAYOUT_NAMES = ("default", "huge", "multi")
LAYOUT_DRAW = 15  # noise column of the layout class
EXTRA_WALLS = 8
EXTRA_FLOORS = 1
TOPOLOGY_DRAWS = 16
STUB = 0.3  # min wall stub beside a doorway (m)
ACROSS_RANGE = (0.4, 0.6)  # share of the room depth
MIN_PART_DEPTH = 2.0
ALONG_FRONT_RANGE = (2.0, 3.0)  # m from the doorway line
ALONG_OFFSET = 0.25  # share of the half width
MIN_SIDE_WIDTH = 1.8
ALONG_BACK_CLEAR = 1.3
MIN_GAP_WALL = 0.4
DOUBLE_WIDTH_SHARE = 0.75
DOUBLE_SHIFT = 2.0
LANE_CLEAR = 0.8  # lane end to the doorway wall end (m)

PARK_Z = -5.0
PARK_HALF = 0.05


@dataclasses.dataclass(frozen=True)
class TopologySpec:
    """Topology settings from the arena keys of terrain_config."""

    link_probs: Tuple[float, float, float, float]
    double_width: float
    double_offset: float
    open_width_range: Tuple[float, float]
    partition_probability: Tuple[float, float]
    partition_across: float
    partition_door_width: float
    goal_behind_probability: float
    # Shares of the episodes with the huge and the multi layout
    layout_huge: float = 0.0
    layout_multi: float = 0.0
    multi_door_width: float = 2.0
    huge_size_share: float = 0.6

    @property
    def layout_mix(self) -> bool:
        return self.layout_huge > 0.0 or self.layout_multi > 0.0

    @classmethod
    def from_config(cls, config: Any) -> "TopologySpec | None":
        terrain_config = dict(getattr(config.terrain.terrain_term, "terrain_config", None) or {})
        if float(terrain_config.get(TOPOLOGY_PARAM, 0.0)) < 0.5:
            return None

        def get(name: str, default: float) -> float:
            return float(terrain_config.get(f"arena_{name}", default))

        probs = tuple(max(get(f"link_{name}", 0.0), 0.0) for name in LINK_NAMES)
        if sum(probs) <= 0.0:
            raise ValueError("arena_topology needs a positive arena_link_stones / _plain / _open / _double")
        total = sum(probs)
        spec = cls(
            link_probs=tuple(p / total for p in probs),
            double_width=get("double_width", 1.4),
            double_offset=get("double_offset", 1.35),
            open_width_range=(get("open_width_min", 2.5), get("open_width_max", 4.0)),
            partition_probability=(get("partition_probability_room1", 0.3), get("partition_probability_room2", 0.6)),
            partition_across=get("partition_across", 0.5),
            partition_door_width=get("partition_door_width", 1.2),
            goal_behind_probability=get("goal_behind_probability", 0.7),
            layout_huge=get("layout_huge", 0.0),
            layout_multi=get("layout_multi", 0.0),
            multi_door_width=get("multi_door_width", 2.0),
            huge_size_share=get("huge_size_share", 0.6),
        )
        if spec.layout_huge < 0.0 or spec.layout_multi < 0.0 or spec.layout_huge + spec.layout_multi > 1.0:
            raise ValueError(f"arena_layout_huge / _multi must be shares summing to at most 1, got {spec.layout_huge}, {spec.layout_multi}")
        if not 0.0 < spec.open_width_range[0] <= spec.open_width_range[1]:
            raise ValueError(f"arena_open_width_min / _max must be positive and ordered, got {spec.open_width_range}")
        return spec

    @staticmethod
    def sample_noise(key: jax.Array, num_envs: int) -> jax.Array:
        return jax.random.uniform(key, (num_envs, TOPOLOGY_DRAWS))

    def draw_layout(self, noise: jax.Array) -> jax.Array:
        u = noise[:, LAYOUT_DRAW]
        return jnp.where(u < self.layout_huge, LAYOUT_HUGE,
                         jnp.where(u < self.layout_huge + self.layout_multi, LAYOUT_MULTI, LAYOUT_DEFAULT)).astype(jnp.int32)

    def draw_link(self, noise: jax.Array) -> jax.Array:
        edges = jnp.cumsum(jnp.asarray(self.link_probs[:-1], dtype=jnp.float32))
        return jnp.sum(noise[:, 0:1] >= edges[None, :], axis=-1).astype(jnp.int32)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TopologyLayout:
    link: jax.Array
    second_y: jax.Array  # [N] y of the double link's walkway
    gap_width: jax.Array
    out_stones: jax.Array
    back_stones: jax.Array
    part_kind: jax.Array
    part_line: jax.Array  # [N, 2] wall line, x across or y along
    part_gap: jax.Array  # [N, 2] doorway y or front end
    part_u: jax.Array
    segments: jax.Array  # [N, 2, 2, 2, 2] start and end points
    goal_behind: jax.Array
    goal_side: jax.Array  # [N] side room of the target, +1 or -1
    walkway_y: jax.Array
    walkway_half: jax.Array
    layout_class: jax.Array


def lateral_bounds(normals: jax.Array, offsets: jax.Array, x: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the lowest and highest y of the convex room on the line x."""
    ny = normals[..., 1]
    bound = (offsets - normals[..., 0] * x[:, None]) / jnp.where(jnp.abs(ny) > 1e-6, ny, 1.0)
    high = jnp.min(jnp.where(ny > 1e-6, bound, jnp.inf), axis=-1)
    low = jnp.max(jnp.where(ny < -1e-6, bound, -jnp.inf), axis=-1)
    return low, high


def doorway_segments(low_y: jax.Array, high_y: jax.Array, wall_x: jax.Array, gaps: jax.Array, widths: jax.Array,
                     active: jax.Array, t: float) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Split a wall with one or two doorways into three segments (centres, half lengths, used)."""
    second = jnp.where(active, gaps[:, 1], jnp.inf)
    lower_is_first = gaps[:, 0] <= second
    g1 = jnp.where(lower_is_first, gaps[:, 0], gaps[:, 1])
    w1 = jnp.where(lower_is_first, widths[:, 0], widths[:, 1])
    g2 = jnp.where(lower_is_first, gaps[:, 1], gaps[:, 0])
    w2 = jnp.where(lower_is_first, widths[:, 1], widths[:, 0])
    bottom, top = low_y - t, high_y + t
    one = ~active
    ends = (
        (bottom, g1 - 0.5 * w1),
        (g1 + 0.5 * w1, jnp.where(one, top, g2 - 0.5 * w2)),
        (g2 + 0.5 * w2, top),
    )
    centres, halves = [], []
    for start, end in ends:
        centres.append(jnp.stack((wall_x, 0.5 * (start + end)), axis=-1))
        halves.append(0.5 * jnp.maximum(end - start, 0.0))
    used = jnp.stack((jnp.ones_like(one), jnp.ones_like(one), active), axis=-1)
    return jnp.stack(centres, axis=1), jnp.stack(halves, axis=1), used


def segment_distance(points: jax.Array, start: jax.Array, end: jax.Array) -> jax.Array:
    d = end - start
    length2 = jnp.maximum(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1], 1e-9)
    rel = points - start[..., None, :]
    t = jnp.clip((rel[..., 0] * d[..., None, 0] + rel[..., 1] * d[..., None, 1]) / length2[..., None], 0.0, 1.0)
    closest = start[..., None, :] + t[..., None] * d[..., None, :]
    diff = points - closest
    return jnp.sqrt(diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1])


def partition_clearance(layout: TopologyLayout, room: int, points: jax.Array) -> jax.Array:
    """Return each point's distance from the room's partition walls, inf where it has none."""
    segments = layout.segments[:, room]
    distance = jnp.minimum(segment_distance(points, segments[:, 0, 0], segments[:, 0, 1]),
                           segment_distance(points, segments[:, 1, 0], segments[:, 1, 1]))
    return jnp.where((layout.part_kind[:, room] != PART_NONE)[:, None], distance, jnp.inf)


def part_of(layout: TopologyLayout, room: int, points: jax.Array, door_line: jax.Array, sign: float) -> Tuple[jax.Array, jax.Array]:
    """Return which points are behind the room's partition and their side of an along partition."""
    kind = layout.part_kind[:, room][:, None]
    u = sign * (points[..., 0] - door_line[:, None])
    across = (kind == PART_ACROSS) & (u > layout.part_u[:, room][:, None])
    along = (kind == PART_ALONG) & (u > layout.part_u[:, room][:, None])
    side = jnp.where(points[..., 1] >= layout.part_line[:, room][:, None], 1.0, -1.0)
    return across | along, side


def via_points(layout: TopologyLayout, room: int, door_line: jax.Array, sign: float, side: jax.Array, approach: float,
               offset: float = 0.8) -> jax.Array:
    """Return the two via points into the back part of the room, in walking order."""
    kind = layout.part_kind[:, room]
    u_part = layout.part_u[:, room]
    line = layout.part_line[:, room]
    gap = layout.part_gap[:, room]
    x_front = door_line + sign * (u_part - approach)
    x_back = door_line + sign * (u_part + approach)
    across_front = jnp.stack((x_front, gap), axis=-1)
    across_back = jnp.stack((x_back, gap), axis=-1)
    y_side = line + side * offset
    along_front = jnp.stack((x_front, y_side), axis=-1)
    along_back = jnp.stack((x_back, y_side), axis=-1)
    is_across = (kind == PART_ACROSS)[:, None]
    first = jnp.where(is_across, across_front, along_front)
    second = jnp.where(is_across, across_back, along_back)
    return jnp.stack((first, second), axis=1)


def partition_boxes(spec: TopologySpec, world: jax.Array, normals: jax.Array, offsets: jax.Array, door_line: jax.Array,
                    sign: float, depth: jax.Array, allowed: jax.Array, noise: jax.Array, room: int, wall_height: float,
                    t: float, pit_depth: float) -> dict:
    num_envs = world.shape[0]
    coin = noise[:, 3 + room] < spec.partition_probability[room]
    across = noise[:, 5 + room] < spec.partition_across
    place = noise[:, 7 + room]
    second = noise[:, 9 + room]
    u_across = depth * (ACROSS_RANGE[0] + (ACROSS_RANGE[1] - ACROSS_RANGE[0]) * place)
    x_across = door_line + sign * u_across
    low, high = lateral_bounds(normals, offsets, x_across)
    half_door = 0.5 * spec.partition_door_width
    gap_low, gap_high = low + STUB + half_door, high - STUB - half_door
    gap = gap_low + second * jnp.maximum(gap_high - gap_low, 0.0)
    across_fits = (u_across >= MIN_PART_DEPTH) & (depth - u_across >= MIN_PART_DEPTH) & (gap_high >= gap_low)
    u_front = ALONG_FRONT_RANGE[0] + (ALONG_FRONT_RANGE[1] - ALONG_FRONT_RANGE[0]) * second
    x_front = door_line + sign * u_front
    # Extend past the back wall so that its end leaves a closed corner
    u_far = jnp.max(sign * (world[..., 0] - door_line[:, None]), axis=-1) + t
    x_far = door_line + sign * u_far
    low_f, high_f = lateral_bounds(normals, offsets, x_front)
    low_b, high_b = lateral_bounds(normals, offsets, door_line + sign * (u_far - t - ALONG_BACK_CLEAR))
    lo, hi = jnp.maximum(low_f, low_b), jnp.minimum(high_f, high_b)
    centre = 0.5 * (lo + hi)
    line = centre + (2.0 * place - 1.0) * ALONG_OFFSET * 0.5 * (hi - lo)
    along_fits = (line - lo >= MIN_SIDE_WIDTH) & (hi - line >= MIN_SIDE_WIDTH) & (depth - u_front >= MIN_PART_DEPTH)
    kind = jnp.where(allowed & coin & across & across_fits, PART_ACROSS,
                     jnp.where(allowed & coin & ~across & along_fits, PART_ALONG, PART_NONE)).astype(jnp.int32)
    z_centre, z_half = 0.5 * (wall_height - pit_depth), 0.5 * (wall_height + pit_depth)
    seg1_lo, seg1_hi = low - t, gap - half_door
    seg2_lo, seg2_hi = gap + half_door, high + t
    a1 = jnp.stack((x_across, 0.5 * (seg1_lo + seg1_hi), jnp.full((num_envs,), z_centre)), axis=-1)
    a2 = jnp.stack((x_across, 0.5 * (seg2_lo + seg2_hi), jnp.full((num_envs,), z_centre)), axis=-1)
    a1_half = jnp.stack((0.5 * jnp.maximum(seg1_hi - seg1_lo, 0.0), jnp.full((num_envs,), 0.5 * t), jnp.full((num_envs,), z_half)), axis=-1)
    a2_half = jnp.stack((0.5 * jnp.maximum(seg2_hi - seg2_lo, 0.0), jnp.full((num_envs,), 0.5 * t), jnp.full((num_envs,), z_half)), axis=-1)
    b1 = jnp.stack((0.5 * (x_front + x_far), line, jnp.full((num_envs,), z_centre)), axis=-1)
    b1_half = jnp.stack((0.5 * jnp.abs(x_far - x_front), jnp.full((num_envs,), 0.5 * t), jnp.full((num_envs,), z_half)), axis=-1)
    parked = jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), (num_envs, 3))
    parked_half = jnp.full((num_envs, 3), PARK_HALF)
    is_across, is_along = (kind == PART_ACROSS)[:, None], (kind == PART_ALONG)[:, None]
    box1 = jnp.where(is_across, a1, jnp.where(is_along, b1, parked))
    box1_half = jnp.where(is_across, a1_half, jnp.where(is_along, b1_half, parked_half))
    box2 = jnp.where(is_across, a2, parked)
    box2_half = jnp.where(is_across, a2_half, parked_half)
    yaw = jnp.where(kind == PART_ACROSS, 0.5 * math.pi, 0.0)
    far = jnp.full((num_envs, 2), 1.0e3)
    s1_across = jnp.stack((jnp.stack((x_across, seg1_lo), axis=-1), jnp.stack((x_across, seg1_hi), axis=-1)), axis=1)
    s2_across = jnp.stack((jnp.stack((x_across, seg2_lo), axis=-1), jnp.stack((x_across, seg2_hi), axis=-1)), axis=1)
    s1_along = jnp.stack((jnp.stack((x_front, line), axis=-1), jnp.stack((x_far, line), axis=-1)), axis=1)
    none = jnp.stack((far, far), axis=1)
    k3 = kind[:, None, None]
    seg1 = jnp.where(k3 == PART_ACROSS, s1_across, jnp.where(k3 == PART_ALONG, s1_along, none))
    seg2 = jnp.where(k3 == PART_ACROSS, s2_across, none)
    return dict(
        kind=kind,
        line=jnp.where(kind == PART_ACROSS, x_across, jnp.where(kind == PART_ALONG, line, 0.0)),
        gap=jnp.where(kind == PART_ACROSS, gap, 0.0),
        u=jnp.where(kind == PART_ACROSS, u_across, jnp.where(kind == PART_ALONG, u_front, 0.0)),
        segments=jnp.stack((seg1, seg2), axis=1),
        centres=jnp.stack((box1, box2), axis=1),
        halves=jnp.stack((box1_half, box2_half), axis=1),
        yaws=jnp.stack((yaw, yaw), axis=1),
    )


def walkway_boxes(x_start: jax.Array, x_end: jax.Array, y: jax.Array, half_width: jax.Array, used: jax.Array, wall_height: float,
                  t: float, pit_depth: float) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return the floor box and the two side walls of the walkway, parked where used is False."""
    num_envs = y.shape[0]
    x_mid, x_half = 0.5 * (x_start + x_end), 0.5 * jnp.maximum(x_end - x_start, 0.0)
    floor = jnp.stack((x_mid, y, jnp.full((num_envs,), -0.5 * pit_depth)), axis=-1)
    floor_half = jnp.stack((x_half, half_width, jnp.full((num_envs,), 0.5 * pit_depth)), axis=-1)
    z_centre, z_half = 0.5 * (wall_height - pit_depth), 0.5 * (wall_height + pit_depth)
    walls = jnp.stack([jnp.stack((x_mid, y + s * (half_width + 0.5 * t), jnp.full((num_envs,), z_centre)), axis=-1) for s in (-1.0, 1.0)], axis=1)
    wall_half = jnp.broadcast_to(jnp.stack((x_half, jnp.full((num_envs,), 0.5 * t), jnp.full((num_envs,), z_half)), axis=-1)[:, None, :],
                                 (num_envs, 2, 3))
    parked = jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), (num_envs, 3))
    parked_half = jnp.full((num_envs, 3), PARK_HALF)
    use = used[:, None]
    floor = jnp.where(use, floor, parked)
    floor_half = jnp.where(use, floor_half, parked_half)
    walls = jnp.where(use[:, None, :], walls, parked[:, None, :])
    wall_half = jnp.where(use[:, None, :], wall_half, parked_half[:, None, :])
    return floor, floor_half, walls, wall_half
