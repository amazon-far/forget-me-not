"""Arena terrain: a corridor of stepping stones between two walled rooms, drawn anew per episode."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax.terrain import FAR_PLATFORM_HALF_LENGTH, FIRST_STONE, HIDDEN_STONE_TOP, PIT_DEPTH, CorridorTerrain, _per_world, read_box_model, write_box_geom_xpos, write_box_model

TERM_FUNC = "TerrainArena"

WALLS_PER_ROOM = 9  # seven edges and two doorway segments
NUM_ROOMS = 2
DOOR_EDGE = 1
ROOM_DRAWS = 14
DOOR_STUB = 0.3  # m, shortest wall beside a doorway
FLOOR_OVERHANG = 0.05  # m past the walls' outer faces

STAIR_STEPS = 3
FLOOR_BOXES_PER_ROOM = 1 + STAIR_STEPS
FLOOR_DRAWS = 7
PARK_Z = -5.0  # m, where unused boxes are parked
PARK_HALF = 0.05
STAIR_WALL_MARGIN = 0.3  # m
STAIR_TOP_DEPTH = 1.2  # m


def is_arena(config: Any) -> bool:
    return str(config.terrain.terrain_term.func).split(":")[-1] == TERM_FUNC


def query_height_oriented(box_positions: jax.Array, box_half_sizes: jax.Array, box_cos: jax.Array, box_sin: jax.Array,
                          xy: jax.Array) -> jax.Array:
    """Return the top of the highest box under each point, NaN without a box. Boxes turn about z."""
    point_axes = xy.ndim - 2
    box_shape = (box_positions.shape[0], *(1,) * point_axes, box_positions.shape[1])
    centre_x = box_positions[..., 0].reshape(box_shape)
    centre_y = box_positions[..., 1].reshape(box_shape)
    half_x = box_half_sizes[..., 0].reshape(box_shape)
    half_y = box_half_sizes[..., 1].reshape(box_shape)
    top = (box_positions[..., 2] + box_half_sizes[..., 2]).reshape(box_shape)
    cosine = box_cos.reshape(box_shape)
    sine = box_sin.reshape(box_shape)
    dx = xy[..., 0:1] - centre_x
    dy = xy[..., 1:2] - centre_y
    local_x = cosine * dx + sine * dy
    local_y = cosine * dy - sine * dx
    inside = (jnp.abs(local_x) <= half_x) & (jnp.abs(local_y) <= half_y)
    height = jnp.max(jnp.where(inside, top, -jnp.inf), axis=-1)
    return jnp.where(jnp.isfinite(height), height, jnp.nan)


CULL_MARGIN_M = 1e-3


def query_height_oriented_culled(box_positions: jax.Array, box_half_sizes: jax.Array, box_cos: jax.Array, box_sin: jax.Array,
                                 xy: jax.Array, keep: int) -> jax.Array:
    """Return query_height_oriented from the keep boxes nearest to each environment's points."""
    num_envs = box_positions.shape[0]
    points = xy.reshape(num_envs, -1, 2)
    low, high = jnp.min(points, axis=1), jnp.max(points, axis=1)
    centre = 0.5 * (low + high)
    radius = jnp.sqrt(jnp.sum(jnp.square(0.5 * (high - low)), axis=-1))
    box_radius = jnp.sqrt(jnp.square(box_half_sizes[..., 0]) + jnp.square(box_half_sizes[..., 1]))
    distance = jnp.sqrt(jnp.sum(jnp.square(box_positions[..., :2] - centre[:, None, :]), axis=-1))
    gap = distance - radius[:, None] - box_radius
    near = gap <= CULL_MARGIN_M
    score, index = jax.lax.top_k(jnp.where(near, -gap, -jnp.inf), keep)
    taken = jnp.isfinite(score)
    pick = lambda value: jnp.take_along_axis(value, index, axis=1)  # noqa: E731
    halves = jnp.take_along_axis(box_half_sizes, index[..., None], axis=1)
    halves = jnp.where(taken[..., None], halves, -1.0)
    positions = jnp.take_along_axis(box_positions, index[..., None], axis=1)

    def culled():
        return query_height_oriented(positions, halves, pick(box_cos), pick(box_sin), xy)

    def full():
        return query_height_oriented(box_positions, box_half_sizes, box_cos, box_sin, xy)

    # Use every box when a parallel environment has more than keep boxes near its points
    return jax.lax.cond(jnp.any(jnp.sum(near, axis=1) > keep), full, culled)


def yaw_quat_wxyz(yaw: jax.Array) -> jax.Array:
    """Return the wxyz quaternion of a rotation by yaw about z. Shape [..., 4]."""
    half = 0.5 * yaw
    zeros = jnp.zeros_like(half)
    return jnp.stack((jnp.cos(half), zeros, zeros, jnp.sin(half)), axis=-1)


def yaw_matrix(yaw: jax.Array) -> jax.Array:
    """Return the rotation matrix of yaw about z in MuJoCo's xmat layout. Shape [..., 3, 3]."""
    cosine, sine = jnp.cos(yaw), jnp.sin(yaw)
    zeros, ones = jnp.zeros_like(yaw), jnp.ones_like(yaw)
    return jnp.stack((jnp.stack((cosine, -sine, zeros), axis=-1), jnp.stack((sine, cosine, zeros), axis=-1),
                      jnp.stack((zeros, zeros, ones), axis=-1)), axis=-2)


def box_yaw_from_model(mjx_model: Any, ids: np.ndarray, num_envs: int) -> jax.Array:
    quat = _per_world(mjx_model.geom_quat, num_envs)[:, ids]
    return 2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ArenaLayout:
    """The two rooms of an episode in world coordinates, each field [num_envs, NUM_ROOMS, ...]."""

    vertices: jax.Array  # [N, 2, 8, 2]
    normals: jax.Array  # [N, 2, 8, 2] outward unit normals
    offsets: jax.Array
    door_line: jax.Array  # [N, 2] x of the doorway's inner face
    door_y: jax.Array
    lower: jax.Array
    upper: jax.Array
    floors: "FloorLayout | None" = None
    topology: Any = None


# Direction into each room along x from its doorway line
ROOM_SIGNS = (-1.0, 1.0)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FloorLayout:
    """Each room's raised floor and stair, each field [num_envs, NUM_ROOMS]."""

    two_floors: jax.Array
    split: jax.Array  # [N, 2] m, doorway line to ledge
    ledge_x: jax.Array
    height: jax.Array  # [N, 2] top of the raised floor
    risers: jax.Array
    riser: jax.Array
    tread: jax.Array
    run: jax.Array  # [N, 2] (risers - 1) * tread
    stair_y: jax.Array
    half_width: jax.Array


def lateral_extent(normals: jax.Array, offsets: jax.Array, x: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the lowest and highest y of a convex polygon on the line x, each [N]."""
    ny = normals[..., 1]
    bound = (offsets - normals[..., 0] * x[:, None]) / jnp.where(jnp.abs(ny) > 1e-6, ny, 1.0)
    high = jnp.min(jnp.where(ny > 1e-6, bound, jnp.inf), axis=-1)
    low = jnp.max(jnp.where(ny < -1e-6, bound, -jnp.inf), axis=-1)
    return low, high


def room_octagon(length: jax.Array, width: jax.Array, cuts: jax.Array, tilts: jax.Array) -> jax.Array:
    """Return a room's octagon [N, 8, 2] in room frame: u points in from the doorway, v across."""
    tl, tr, tb = tilts[:, 0], tilts[:, 1], tilts[:, 2]
    half = 0.5 * width
    zeros = jnp.zeros_like(length)
    c0 = jnp.stack((zeros, -half), axis=-1)
    c1 = jnp.stack((zeros, half), axis=-1)
    v2 = (half + length * tr) / (1.0 - tb * tr)
    c2 = jnp.stack((length + v2 * tb, v2), axis=-1)
    v3 = (-half - length * tl) / (1.0 + tb * tl)
    c3 = jnp.stack((length + v3 * tb, v3), axis=-1)
    corners = (c0, c1, c2, c3)

    def toward(a, b, distance):
        d = b - a
        norm = jnp.sqrt(jnp.sum(d * d, axis=-1, keepdims=True))
        return a + d * (distance[:, None] / norm)

    vertices = []
    for k in range(4):
        previous, corner, following = corners[(k - 1) % 4], corners[k], corners[(k + 1) % 4]
        vertices.append(toward(corner, previous, cuts[:, 2 * k]))
        vertices.append(toward(corner, following, cuts[:, 2 * k + 1]))
    return jnp.stack(vertices, axis=1)


def edge_frames(vertices: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return each polygon edge's start, unit direction, length and outward normal."""
    following = jnp.roll(vertices, -1, axis=-2)
    edge = following - vertices
    length = jnp.sqrt(jnp.sum(edge * edge, axis=-1))
    direction = edge / length[..., None]
    normal = jnp.stack((direction[..., 1], -direction[..., 0]), axis=-1)
    # Decide outward against the vertices' mean, so the winding does not matter
    centre = jnp.mean(vertices, axis=-2, keepdims=True)
    middle = 0.5 * (vertices + following)
    outward = jnp.sum(normal * (middle - centre), axis=-1, keepdims=True) >= 0.0
    normal = jnp.where(outward, normal, -normal)
    return vertices, direction, length, normal


def segment_hits_rectangle(p: jax.Array, q: jax.Array, low: jax.Array, high: jax.Array) -> jax.Array:
    enter = jnp.zeros(p.shape[:-1])
    leave = jnp.ones(p.shape[:-1])
    for axis in range(2):
        d = q[..., axis] - p[..., axis]
        parallel = jnp.abs(d) < 1e-9
        safe = jnp.where(parallel, 1.0, d)
        t0 = (low[..., axis] - p[..., axis]) / safe
        t1 = (high[..., axis] - p[..., axis]) / safe
        inside = (p[..., axis] >= low[..., axis]) & (p[..., axis] <= high[..., axis])
        t_low = jnp.where(parallel, jnp.where(inside, -jnp.inf, jnp.inf), jnp.minimum(t0, t1))
        t_high = jnp.where(parallel, jnp.where(inside, jnp.inf, -jnp.inf), jnp.maximum(t0, t1))
        enter = jnp.maximum(enter, t_low)
        leave = jnp.minimum(leave, t_high)
    return enter <= leave


def inside_margin(layout: ArenaLayout, room: int, points: jax.Array, margin: float) -> jax.Array:
    normals = layout.normals[:, room]
    offsets = layout.offsets[:, room]
    projection = points[:, :, None, 0] * normals[:, None, :, 0] + points[:, :, None, 1] * normals[:, None, :, 1]
    return jnp.all(projection <= offsets[:, None, :] - margin, axis=-1)


def sample_in_room(layout: ArenaLayout, room: int, key: jax.Array, margin: float, avoid: jax.Array | None = None,
                   avoid_radius: float = 0.0, candidates: int = 48) -> jax.Array:
    num_envs = layout.vertices.shape[0]
    low, high = layout.lower[:, room], layout.upper[:, room]
    draws = jax.random.uniform(key, (num_envs, candidates, 2))
    points = low[:, None, :] + draws * (high - low)[:, None, :]
    accepted = inside_margin(layout, room, points, margin)
    if avoid is not None and avoid_radius > 0.0:
        d = points - avoid[:, None, :]
        accepted = accepted & (jnp.sum(d * d, axis=-1) >= avoid_radius * avoid_radius)
    first = jnp.argmax(accepted, axis=1)
    chosen = jnp.take_along_axis(points, first[:, None, None], axis=1)[:, 0]
    sign = 1.0 if room == 1 else -1.0
    fallback = jnp.stack((layout.door_line[:, room] + sign * 1.5, layout.door_y[:, room]), axis=-1)
    return jnp.where(jnp.any(accepted, axis=1)[:, None], chosen, fallback)


@dataclasses.dataclass(frozen=True)
class ArenaTerrain:
    """Arena terrain from the terrain config. generate draws each episode's boxes and rooms."""

    corridor: CorridorTerrain
    # Geom ids of the corridor's boxes, then the walls, then each room's floor and stair boxes
    box_geom_ids: np.ndarray

    length_range: Tuple[float, float]
    width_range: Tuple[float, float]
    room_offset: float
    cut_range: Tuple[float, float]
    door_cut_range: Tuple[float, float]
    tilt_max: float  # rad
    wall_height: float
    wall_thickness: float
    doorway_width: float
    tile_length: float
    tile_width: float
    door_on_stones: bool = False
    two_floors: bool = False
    two_floor_probability: float = 0.0
    risers_range: Tuple[int, int] = (2, 4)
    riser_range: Tuple[float, float] = (0.13, 0.17)
    tread_range: Tuple[float, float] = (0.28, 0.34)
    stair_width_range: Tuple[float, float] = (1.0, 1.6)
    split_margin: float = 2.4
    upper_depth: float = 2.0
    riser_scale_with_level: bool = False
    floor_min_height: float = 0.0  # m, a lower raised floor is left out
    pillar_geom_ids: np.ndarray | None = None
    distractor_geom_ids: np.ndarray | None = None
    topology: Any = None
    inner_walls: int = 0
    # Number of door frame slots in the wall block, before the inner walls
    narrow_slots: int = 0

    @property
    def num_corridor_boxes(self) -> int:
        return FIRST_STONE + self.corridor.num_stones

    @property
    def num_walls(self) -> int:
        from forget_me_not.environments.jax import arena_topology

        return (NUM_ROOMS * WALLS_PER_ROOM + (arena_topology.EXTRA_WALLS if self.topology is not None else 0) + self.narrow_slots
                + self.inner_walls)

    @property
    def narrow_ids(self) -> np.ndarray:
        end = self.num_corridor_boxes + self.num_walls - self.inner_walls
        return self.box_geom_ids[end - self.narrow_slots : end]

    @property
    def num_floor_boxes(self) -> int:
        return NUM_ROOMS * FLOOR_BOXES_PER_ROOM if self.two_floors else 0

    @property
    def wall_ids(self) -> np.ndarray:
        return self.box_geom_ids[self.num_corridor_boxes : self.num_corridor_boxes + self.num_walls]

    @property
    def floor_box_ids(self) -> np.ndarray:
        first = self.num_corridor_boxes + self.num_walls
        return self.box_geom_ids[first : first + self.num_floor_boxes]

    @property
    def num_extra_floors(self) -> int:
        from forget_me_not.environments.jax import arena_topology

        return arena_topology.EXTRA_FLOORS if self.topology is not None else 0

    @property
    def num_stones(self) -> int:
        return self.corridor.num_stones

    @property
    def num_columns(self) -> int:
        return self.corridor.num_columns

    @property
    def env_origin(self) -> np.ndarray:
        return self.corridor.env_origin

    @property
    def goal_position(self) -> np.ndarray:
        return self.corridor.goal_position

    @property
    def goal_x_offset(self) -> None:
        """Return None because the arena task computes its own goal."""
        return None

    def path_end_offset(self, mjx_model: Any, num_envs: int) -> jax.Array:
        return jnp.zeros((num_envs,))

    def stone_columns(self, mjx_model: Any, num_envs: int) -> jax.Array:
        return self.corridor.stone_columns(mjx_model, num_envs)

    def column_count(self, mjx_model: Any, num_envs: int) -> jax.Array:
        positions, half_sizes = read_box_model(mjx_model, self.box_geom_ids[FIRST_STONE:self.num_corridor_boxes], num_envs)
        top = positions[..., 2] + half_sizes[..., 2]
        used = (top > HIDDEN_STONE_TOP + 0.01).reshape(num_envs, self.num_columns, self.corridor.stone_rows)
        return jnp.sum(jnp.any(used, axis=-1), axis=-1).astype(jnp.int32)

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel) -> ArenaTerrain:
        cfg = config.terrain.terrain_term
        corridor = CorridorTerrain.from_config(config, mj_model)
        two_floors = bool(getattr(cfg, "arena_two_floors", False))
        from forget_me_not.environments.jax import arena_topology

        topology = arena_topology.TopologySpec.from_config(config)
        num_boxes = FIRST_STONE + corridor.num_stones + NUM_ROOMS * WALLS_PER_ROOM + (NUM_ROOMS * FLOOR_BOXES_PER_ROOM if two_floors else 0)
        if topology is not None:
            num_boxes += arena_topology.EXTRA_WALLS + arena_topology.EXTRA_FLOORS
        from forget_me_not.environments.jax.inner_walls import inner_wall_slots

        inner = inner_wall_slots(config)
        if inner and topology is None:
            raise ValueError("arena_inner_walls needs the topology (terrain_config arena_topology)")
        num_boxes += inner
        from forget_me_not.environments.jax.narrow import jamb_slots

        narrow = jamb_slots(config)
        if narrow and topology is None:
            raise ValueError("arena_narrow needs the topology (terrain_config arena_topology)")
        num_boxes += narrow
        names = [cfg.name] + [f"{cfg.name}_box_{index}" for index in range(1, num_boxes)]
        geom_ids = []
        for name in names:
            geom_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id == -1:
                raise ValueError(f"arena box geom '{name}' not found in the model (is the scaffold terrain TerrainArena?)")
            geom_ids.append(geom_id)
        floors = {}
        if two_floors:
            risers = tuple(int(v) for v in cfg.arena_floor_risers_range)
            if not 2 <= risers[0] <= risers[1] <= STAIR_STEPS + 1:
                raise ValueError(f"arena_floor_risers_range must be [low, high] with 2 <= low <= high <= {STAIR_STEPS + 1}, got {risers}")
            floors = dict(
                two_floors=True,
                two_floor_probability=float(cfg.arena_two_floor_probability),
                risers_range=risers,
                riser_range=tuple(float(v) for v in cfg.arena_riser_height_range),
                tread_range=tuple(float(v) for v in cfg.arena_tread_depth_range),
                stair_width_range=tuple(float(v) for v in cfg.arena_stair_width_range),
                split_margin=float(cfg.arena_floor_split_margin),
                upper_depth=float(cfg.arena_upper_floor_depth),
                riser_scale_with_level=bool(getattr(cfg, "arena_riser_scale_with_level", False)),
                floor_min_height=float(getattr(cfg, "arena_floor_min_height", 0.0) or 0.0),
            )
        pillar_ids = None
        if int(getattr(cfg, "arena_pillar_slots", 0) or 0) > 0:
            from forget_me_not.environments.jax.pillars import GEOM_NAME

            pillar_ids = np.asarray([mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, GEOM_NAME.format(terrain=cfg.name, index=k))
                                     for k in range(int(cfg.arena_pillar_slots))])
            if (pillar_ids < 0).any():
                raise ValueError("arena pillar geoms not found in the model (is the scaffold TerrainArena with arena_pillar_slots?)")
        distractor_ids = None
        from forget_me_not.environments.jax import distractors as distractors_module

        if distractors_module.is_distracted(config):
            names = [distractors_module.GEOM_NAME.format(terrain=cfg.name, index=k) for k in range(distractors_module.slots_of(config))]
            distractor_ids = np.asarray([mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names])
            if (distractor_ids < 0).any():
                raise ValueError("arena distractor geoms not found in the model (is the scaffold TerrainArena with arena_distractor_slots?)")
        terrain = cls(
            corridor=corridor,
            box_geom_ids=np.asarray(geom_ids),
            pillar_geom_ids=pillar_ids,
            distractor_geom_ids=distractor_ids,
            length_range=tuple(float(v) for v in cfg.arena_room_length_range),
            width_range=tuple(float(v) for v in cfg.arena_room_width_range),
            room_offset=float(cfg.arena_room_offset),
            cut_range=tuple(float(v) for v in cfg.arena_corner_cut_range),
            door_cut_range=tuple(float(v) for v in cfg.arena_door_corner_cut_range),
            tilt_max=math.radians(float(cfg.arena_side_tilt_deg)),
            wall_height=float(cfg.arena_wall_height),
            wall_thickness=float(cfg.arena_wall_thickness),
            doorway_width=float(cfg.arena_doorway_width),
            tile_length=float(max(1, int(cfg.terrain_length * cfg.scale_factor))),
            tile_width=float(max(1, int(cfg.terrain_width * cfg.scale_factor))),
            door_on_stones=bool(getattr(cfg, "arena_door_on_stones", False)),
            topology=topology,
            inner_walls=inner,
            narrow_slots=narrow,
            **floors,
        )
        terrain.check_fits(float(cfg.platform_size))
        return terrain

    def extent(self) -> Tuple[float, float]:
        tilt = math.tan(self.tilt_max)
        length, half = self.length_range[1], 0.5 * self.width_range[1]
        lateral = half + length * tilt
        depth = length + lateral * tilt
        outer = self.wall_thickness + FLOOR_OVERHANG
        return depth + outer, lateral + self.room_offset + outer

    def check_fits(self, platform_size: float) -> None:
        depth, lateral = self.extent()
        assert depth <= platform_size + 1e-6, f"a {depth:.2f} m deep room does not fit room 1's {platform_size} m slot"
        far_depth = self.corridor.stone_centres[-1, 0] + 0.5 * self.corridor.stone_pitch + depth
        assert far_depth <= self.tile_length + 1e-6, f"room 2 reaches x = {far_depth:.2f} m past the {self.tile_length} m tile"
        centre = 0.5 * self.tile_width
        reach = self.corridor.path_walk_limit + (self.corridor.stone_jitter if self.door_on_stones else 0.0)
        assert lateral + reach <= centre + 1e-6, f"a room reaches {lateral:.2f} m across, the tile {centre}"
        door_room = self.width_range[0] - 2.0 * (self.door_cut_range[1] + DOOR_STUB)
        assert door_room >= self.doorway_width - 1e-6, f"a {self.width_range[0]} m room has no room for a {self.doorway_width} m doorway"
        assert self.cut_range[1] < 0.45 * self.width_range[0] and self.cut_range[1] < 0.45 * self.length_range[0], "cuts overlap"
        if self.two_floors:
            longest_run = (self.risers_range[1] - 1) * self.tread_range[1]
            assert self.length_range[0] - self.upper_depth >= self.split_margin + longest_run - 1e-6, (
                f"a {self.length_range[0]} m room has no room for a {longest_run:.2f} m stair, its {self.split_margin} m margin and a "
                f"{self.upper_depth} m raised floor")
            assert self.stair_width_range[1] + 2.0 * STAIR_WALL_MARGIN < self.width_range[0] - 2.0 * self.cut_range[1], "the stair is too wide"

    def sample_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        return self.corridor.sample_noise(key, num_envs)

    def sample_path_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        return self.corridor.sample_path_noise(key, num_envs)

    def sample_room_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        return jax.random.uniform(key, (num_envs, NUM_ROOMS, ROOM_DRAWS))

    def sample_topology_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        from forget_me_not.environments.jax import arena_topology

        return arena_topology.TopologySpec.sample_noise(key, num_envs)

    def sample_floor_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        return jax.random.uniform(key, (num_envs, NUM_ROOMS, FLOOR_DRAWS))

    def _room(self, draws: jax.Array, door_line: jax.Array, door_y: jax.Array, sign: float, wanted_v: jax.Array | None = None):
        def span(u, low_high):
            return low_high[0] + (low_high[1] - low_high[0]) * u

        length = span(draws[:, 0], self.length_range)
        width = span(draws[:, 1], self.width_range)
        cut_legs = []
        for k in range(8):
            cut_legs.append(span(draws[:, 3 + k], self.door_cut_range if k in (1, 2) else self.cut_range))
        cuts = jnp.stack(cut_legs, axis=-1)
        tilts = jnp.tan((2.0 * draws[:, 11:14] - 1.0) * self.tilt_max)
        local = room_octagon(length, width, cuts, tilts)
        low = local[:, 1, 1] + DOOR_STUB + 0.5 * self.doorway_width
        high = local[:, 2, 1] - DOOR_STUB - 0.5 * self.doorway_width
        wanted = -(2.0 * draws[:, 2] - 1.0) * self.room_offset if wanted_v is None else wanted_v
        door_v = jnp.clip(wanted, low, jnp.maximum(low, high))
        room_y = door_y - door_v
        world = jnp.stack((door_line[:, None] + sign * local[..., 0], room_y[:, None] + local[..., 1]), axis=-1)
        return world, local, room_y, door_v

    def _walls(self, world: jax.Array, door_y: jax.Array, top: jax.Array | None = None) -> Tuple[jax.Array, jax.Array, jax.Array]:
        num_envs = world.shape[0]
        start, direction, length, normal = edge_frames(world)
        t = self.wall_thickness
        if top is None:
            z_centre = 0.5 * (self.wall_height - PIT_DEPTH)
            z_half = 0.5 * (self.wall_height + PIT_DEPTH)
        else:
            z_centre = (0.5 * (top - PIT_DEPTH))[:, None, None]
            z_half = (0.5 * (top + PIT_DEPTH))[:, None, None]
        centres, halves, yaws = [], [], []
        for k in range(8):
            if k == DOOR_EDGE:
                continue
            middle = start[:, k] + 0.5 * length[:, k, None] * direction[:, k]
            centres.append(middle + 0.5 * t * normal[:, k])
            halves.append(jnp.stack((0.5 * length[:, k] + t, jnp.full((num_envs,), 0.5 * t)), axis=-1))
            yaws.append(jnp.arctan2(direction[:, k, 1], direction[:, k, 0]))
        a, b = world[:, 1], world[:, 2]
        low_y, high_y = jnp.minimum(a[:, 1], b[:, 1]), jnp.maximum(a[:, 1], b[:, 1])
        wall_x = a[:, 0] + 0.5 * t * normal[:, DOOR_EDGE, 0]
        gap_low, gap_high = door_y - 0.5 * self.doorway_width, door_y + 0.5 * self.doorway_width
        for seg_low, seg_high in ((low_y - t, gap_low), (gap_high, high_y + t)):
            centres.append(jnp.stack((wall_x, 0.5 * (seg_low + seg_high)), axis=-1))
            halves.append(jnp.stack((0.5 * (seg_high - seg_low), jnp.full((num_envs,), 0.5 * t)), axis=-1))
            yaws.append(jnp.full((num_envs,), 0.5 * math.pi))
        centres = jnp.stack(centres, axis=1)
        halves = jnp.stack(halves, axis=1)
        if top is None:
            centres = jnp.concatenate((centres, jnp.full((*centres.shape[:2], 1), z_centre)), axis=-1)
            halves = jnp.concatenate((halves, jnp.full((*halves.shape[:2], 1), z_half)), axis=-1)
        else:
            centres = jnp.concatenate((centres, jnp.broadcast_to(z_centre, (*centres.shape[:2], 1))), axis=-1)
            halves = jnp.concatenate((halves, jnp.broadcast_to(z_half, (*halves.shape[:2], 1))), axis=-1)
        return centres, halves, jnp.stack(yaws, axis=1)

    def _second_floor(self, draws: jax.Array, world: jax.Array, local: jax.Array, door_line: jax.Array, floor_centre: jax.Array,
                      floor_half: jax.Array, sign: float, difficulty: jax.Array | None = None) -> Tuple[FloorLayout, jax.Array, jax.Array]:
        num_envs = draws.shape[0]

        def span(u, low_high):
            return low_high[0] + (low_high[1] - low_high[0]) * u

        low_r, high_r = self.risers_range
        risers = jnp.minimum(low_r + jnp.floor(draws[:, 1] * (high_r - low_r + 1)).astype(jnp.int32), high_r)
        riser = span(draws[:, 2], self.riser_range)
        if self.riser_scale_with_level:
            if difficulty is None:
                raise ValueError("arena_riser_scale_with_level scales the risers by the level: pass the difficulty")
            riser = riser * jnp.clip(difficulty, 0.0, 1.0)
        tread = span(draws[:, 3], self.tread_range)
        width = span(draws[:, 4], self.stair_width_range)
        run = (risers - 1).astype(jnp.float32) * tread
        depth = self._centre_depth(local)
        split_low = self.split_margin + run
        split_high = depth - self.upper_depth
        split = split_low + draws[:, 5] * jnp.maximum(split_high - split_low, 0.0)
        ledge_x = door_line + sign * split
        _, _, _, normals = edge_frames(world)
        offsets = jnp.sum(normals * world, axis=-1)
        foot_x = door_line + sign * (split - run)
        top_x = door_line + sign * (split + STAIR_TOP_DEPTH)
        low_a, high_a = lateral_extent(normals, offsets, foot_x)
        low_b, high_b = lateral_extent(normals, offsets, top_x)
        y_low = jnp.maximum(low_a, low_b) + STAIR_WALL_MARGIN + 0.5 * width
        y_high = jnp.minimum(high_a, high_b) - STAIR_WALL_MARGIN - 0.5 * width
        stair_y = y_low + draws[:, 6] * jnp.maximum(y_high - y_low, 0.0)
        fits = (split_high >= split_low) & (y_high >= y_low)
        two = (draws[:, 0] < self.two_floor_probability) & fits
        if self.riser_scale_with_level:
            two = two & (risers.astype(jnp.float32) * riser >= self.floor_min_height)
        height = jnp.where(two, risers.astype(jnp.float32) * riser, 0.0)

        # Raised floor
        floor_low_x = floor_centre[:, 0] - floor_half[:, 0]
        floor_high_x = floor_centre[:, 0] + floor_half[:, 0]
        low_x, high_x = (ledge_x, floor_high_x) if sign > 0 else (floor_low_x, ledge_x)
        upper_centre = jnp.stack((0.5 * (low_x + high_x), floor_centre[:, 1], 0.5 * (height - PIT_DEPTH)), axis=-1)
        upper_half = jnp.stack((0.5 * (high_x - low_x), floor_half[:, 1], 0.5 * (height + PIT_DEPTH)), axis=-1)
        parked_centre = jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), (num_envs, 3))
        parked_half = jnp.full((num_envs, 3), PARK_HALF)
        centres = [jnp.where(two[:, None], upper_centre, parked_centre)]
        halves = [jnp.where(two[:, None], upper_half, parked_half)]
        # Treads, lowest first
        for k in range(1, STAIR_STEPS + 1):
            used = two & (k <= risers - 1)
            near_u = split - (risers - k).astype(jnp.float32) * tread
            far_u = near_u + tread
            x_mid = door_line + sign * 0.5 * (near_u + far_u)
            top = k * riser
            centre = jnp.stack((x_mid, stair_y, 0.5 * (top - PIT_DEPTH)), axis=-1)
            half = jnp.stack((0.5 * tread, 0.5 * width, 0.5 * (top + PIT_DEPTH)), axis=-1)
            centres.append(jnp.where(used[:, None], centre, parked_centre))
            halves.append(jnp.where(used[:, None], half, parked_half))
        layout = dict(two_floors=two, split=split, ledge_x=ledge_x, height=height, risers=jnp.where(two, risers, 0),
                      riser=riser, tread=tread, run=run, stair_y=stair_y, half_width=0.5 * width)
        return layout, jnp.stack(centres, axis=1), jnp.stack(halves, axis=1)

    @staticmethod
    def _centre_depth(local: jax.Array) -> jax.Array:
        a, b = local[:, 5], local[:, 6]
        t = a[:, 1] / jnp.where(jnp.abs(a[:, 1] - b[:, 1]) > 1e-6, a[:, 1] - b[:, 1], 1.0)
        return a[:, 0] + t * (b[:, 0] - a[:, 0])

    def _floor(self, world: jax.Array, door_line: jax.Array, sign: float) -> Tuple[jax.Array, jax.Array]:
        grow = self.wall_thickness + FLOOR_OVERHANG
        low = jnp.min(world, axis=1) - grow
        high = jnp.max(world, axis=1) + grow
        edge = door_line - sign * self.wall_thickness
        low_x = jnp.where(sign > 0, edge, low[:, 0])
        high_x = jnp.where(sign > 0, high[:, 0], edge)
        centre = jnp.stack((0.5 * (low_x + high_x), 0.5 * (low[:, 1] + high[:, 1]), jnp.full_like(low_x, -0.5 * PIT_DEPTH)), axis=-1)
        half = jnp.stack((0.5 * (high_x - low_x), 0.5 * (high[:, 1] - low[:, 1]), jnp.full_like(low_x, 0.5 * PIT_DEPTH)), axis=-1)
        return centre, half

    def generate(self, difficulty: jax.Array, noise: jax.Array, path_noise: jax.Array, room_noise: jax.Array,
                 column_limit: jax.Array | None = None, floor_noise: jax.Array | None = None,
                 topology_noise: jax.Array | None = None) -> Tuple[jax.Array, jax.Array, jax.Array, ArenaLayout]:
        """Return (positions [N, B, 3], half_sizes [N, B, 3], yaws [N, B], layout) of all boxes."""
        if self.topology is not None:
            if topology_noise is None:
                raise ValueError("an arena with arena_topology needs topology_noise (ArenaTerrain.sample_topology_noise)")
            return self._generate_topology(difficulty, noise, path_noise, room_noise, column_limit, floor_noise, topology_noise)
        positions, half_sizes = self.corridor.generate(difficulty, noise, path_noise,
                                                       **({} if column_limit is None else {"column_limit": column_limit}))
        t = self.wall_thickness
        start_edge = positions[:, 1, 0] + half_sizes[:, 1, 0]
        far_edge = positions[:, 2, 0] - half_sizes[:, 2, 0]
        door_line = jnp.stack((start_edge - t, far_edge + t), axis=-1)
        door_y = jnp.stack((positions[:, 1, 1], positions[:, 2, 1]), axis=-1)
        if self.door_on_stones:
            door_y = self.end_column_y(positions, path_noise, column_limit)
        if self.two_floors and floor_noise is None:
            raise ValueError("an arena with arena_two_floors needs floor_noise (ArenaTerrain.sample_floor_noise)")
        worlds, walls, floors, seconds = [], [], [], []
        for room, sign in ((0, -1.0), (1, 1.0)):
            world, local, _, _ = self._room(room_noise[:, room], door_line[:, room], door_y[:, room], sign)
            worlds.append(world)
            floors.append(self._floor(world, door_line[:, room], sign))
            if self.two_floors:
                second = self._second_floor(floor_noise[:, room], world, local, door_line[:, room], *floors[-1], sign, difficulty)
                seconds.append(second)
                walls.append(self._walls(world, door_y[:, room], top=self.wall_height + second[0]["height"]))
            else:
                walls.append(self._walls(world, door_y[:, room]))
        positions = positions.at[:, 1].set(floors[0][0]).at[:, 2].set(floors[1][0])
        half_sizes = half_sizes.at[:, 1].set(floors[0][1]).at[:, 2].set(floors[1][1])
        wall_positions = jnp.concatenate((walls[0][0], walls[1][0]), axis=1)
        wall_halves = jnp.concatenate((walls[0][1], walls[1][1]), axis=1)
        wall_yaws = jnp.concatenate((walls[0][2], walls[1][2]), axis=1)
        positions = jnp.concatenate((positions, wall_positions), axis=1)
        half_sizes = jnp.concatenate((half_sizes, wall_halves), axis=1)
        yaws = jnp.concatenate((jnp.zeros(positions.shape[:2])[:, : self.num_corridor_boxes], wall_yaws), axis=1)
        floor_layout = None
        if self.two_floors:
            positions = jnp.concatenate((positions, seconds[0][1], seconds[1][1]), axis=1)
            half_sizes = jnp.concatenate((half_sizes, seconds[0][2], seconds[1][2]), axis=1)
            yaws = jnp.concatenate((yaws, jnp.zeros((positions.shape[0], self.num_floor_boxes))), axis=1)
            floor_layout = FloorLayout(**{name: jnp.stack((seconds[0][0][name], seconds[1][0][name]), axis=1)
                                          for name in seconds[0][0]})

        vertices = jnp.stack(worlds, axis=1)
        _, _, _, normals = edge_frames(vertices)
        offsets = jnp.sum(normals * vertices, axis=-1)
        layout = ArenaLayout(
            vertices=vertices, normals=normals, offsets=offsets, door_line=door_line, door_y=door_y,
            lower=jnp.min(vertices, axis=2), upper=jnp.max(vertices, axis=2), floors=floor_layout,
        )
        return positions, half_sizes, yaws, layout

    def _doorway_walls(self, world: jax.Array, gaps: jax.Array, widths: jax.Array, active: jax.Array, top: jax.Array | None
                       ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        from forget_me_not.environments.jax import arena_topology

        num_envs = world.shape[0]
        start, direction, length, normal = edge_frames(world)
        t = self.wall_thickness
        if top is None:
            z_centre = jnp.full((num_envs,), 0.5 * (self.wall_height - PIT_DEPTH))
            z_half = jnp.full((num_envs,), 0.5 * (self.wall_height + PIT_DEPTH))
        else:
            z_centre, z_half = 0.5 * (top - PIT_DEPTH), 0.5 * (top + PIT_DEPTH)
        centres, halves, yaws = [], [], []
        for k in range(8):
            if k == DOOR_EDGE:
                continue
            middle = start[:, k] + 0.5 * length[:, k, None] * direction[:, k]
            centres.append(middle + 0.5 * t * normal[:, k])
            halves.append(jnp.stack((0.5 * length[:, k] + t, jnp.full((num_envs,), 0.5 * t)), axis=-1))
            yaws.append(jnp.arctan2(direction[:, k, 1], direction[:, k, 0]))
        a, b = world[:, 1], world[:, 2]
        low_y, high_y = jnp.minimum(a[:, 1], b[:, 1]), jnp.maximum(a[:, 1], b[:, 1])
        wall_x = a[:, 0] + 0.5 * t * normal[:, DOOR_EDGE, 0]
        seg_centres, seg_halves, used = arena_topology.doorway_segments(low_y, high_y, wall_x, gaps, widths, active, t)
        for k in range(3):
            centres.append(seg_centres[:, k])
            halves.append(jnp.stack((seg_halves[:, k], jnp.full((num_envs,), 0.5 * t)), axis=-1))
            yaws.append(jnp.full((num_envs,), 0.5 * math.pi))
        centres = jnp.stack(centres, axis=1)
        halves = jnp.stack(halves, axis=1)
        centres = jnp.concatenate((centres, jnp.broadcast_to(z_centre[:, None, None], (*centres.shape[:2], 1))), axis=-1)
        halves = jnp.concatenate((halves, jnp.broadcast_to(z_half[:, None, None], (*halves.shape[:2], 1))), axis=-1)
        parked = jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), (num_envs, 3))
        third = used[:, 2][:, None]
        centres = centres.at[:, 9].set(jnp.where(third, centres[:, 9], parked))
        halves = halves.at[:, 9].set(jnp.where(third, halves[:, 9], PARK_HALF))
        return centres, halves, jnp.stack(yaws, axis=1)

    def _generate_topology(self, difficulty: jax.Array, noise: jax.Array, path_noise: jax.Array, room_noise: jax.Array,
                           column_limit: jax.Array | None, floor_noise: jax.Array | None, topology_noise: jax.Array
                           ) -> Tuple[jax.Array, jax.Array, jax.Array, ArenaLayout]:
        from forget_me_not.environments.jax import arena_topology as topo

        spec = self.topology
        positions, half_sizes = self.corridor.generate(difficulty, noise, path_noise,
                                                       **({} if column_limit is None else {"column_limit": column_limit}))
        num_envs = positions.shape[0]
        t = self.wall_thickness
        start_edge = positions[:, 1, 0] + half_sizes[:, 1, 0]
        far_edge = positions[:, 2, 0] - half_sizes[:, 2, 0]
        door_line = jnp.stack((start_edge - t, far_edge + t), axis=-1)
        door_y = jnp.stack((positions[:, 1, 1], positions[:, 2, 1]), axis=-1)
        if self.door_on_stones:
            door_y = self.end_column_y(positions, path_noise, column_limit)
        link = spec.draw_link(topology_noise)
        layout_class = spec.draw_layout(topology_noise)
        if spec.layout_mix:
            # Layout classes override draws: huge is one wide opening, multi one partition per room
            huge, multi = layout_class == topo.LAYOUT_HUGE, layout_class == topo.LAYOUT_MULTI
            topology_noise = topology_noise.at[:, 2].set(jnp.where(huge, 1.0, topology_noise[:, 2]))
            topology_noise = topology_noise.at[:, 3:5].set(jnp.where(huge[:, None], 1.0, jnp.where(multi[:, None], 0.0, topology_noise[:, 3:5])))
            share = spec.huge_size_share
            sized = jnp.maximum(room_noise[:, :, 0:2], share)
            sized = sized.at[:, 1, 1].set(sized[:, 0, 1])
            room_noise = room_noise.at[:, :, 0:2].set(jnp.where(huge[:, None, None], sized, room_noise[:, :, 0:2]))
            room_noise = room_noise.at[:, :, 4:6].set(jnp.where(huge[:, None, None], 0.0, room_noise[:, :, 4:6]))
            if floor_noise is not None:
                floor_noise = floor_noise.at[:, :, 0].set(jnp.where(multi[:, None], 1.0, floor_noise[:, :, 0]))
        straight = (link == topo.LINK_PLAIN) | (link == topo.LINK_OPEN)
        door_y = door_y.at[:, 1].set(jnp.where(straight, door_y[:, 0], door_y[:, 1]))
        door_line = door_line.at[:, 1].set(jnp.where(link == topo.LINK_OPEN, door_line[:, 0] + 2.0 * t, door_line[:, 1]))
        # Park unused stones under the pit floor
        stone_slice = slice(FIRST_STONE, self.num_corridor_boxes)
        parked = jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), positions[:, stone_slice].shape)
        positions = positions.at[:, stone_slice].set(jnp.where(straight[:, None, None], parked, positions[:, stone_slice]))
        half_sizes = half_sizes.at[:, stone_slice].set(jnp.where(straight[:, None, None], PARK_HALF, half_sizes[:, stone_slice]))
        if self.two_floors and floor_noise is None:
            raise ValueError("an arena with arena_two_floors needs floor_noise (ArenaTerrain.sample_floor_noise)")
        lane_side = jnp.where(door_y[:, 1] - door_y[:, 0] > 0.0, -1.0, 1.0)
        drawn_double = (link == topo.LINK_DOUBLE)[:, None]
        room_noise = room_noise.at[:, :, 1].set(jnp.where(drawn_double, jnp.maximum(room_noise[:, :, 1], topo.DOUBLE_WIDTH_SHARE),
                                                          room_noise[:, :, 1]))
        worlds, locals_, floors, seconds = [], [], [], []
        for room, sign in ((0, -1.0), (1, 1.0)):
            drawn_v = -(2.0 * room_noise[:, room, 2] - 1.0) * self.room_offset
            wanted_v = jnp.where(drawn_double[:, 0], -lane_side * topo.DOUBLE_SHIFT, drawn_v)
            world, local, _, _ = self._room(room_noise[:, room], door_line[:, room], door_y[:, room], sign, wanted_v)
            worlds.append(world)
            locals_.append(local)
            floors.append(self._floor(world, door_line[:, room], sign))
            if self.two_floors:
                seconds.append(self._second_floor(floor_noise[:, room], world, local, door_line[:, room], *floors[-1], sign, difficulty))
        # Doorways
        sides = [(jnp.minimum(w[:, 1, 1], w[:, 2, 1]), jnp.maximum(w[:, 1, 1], w[:, 2, 1])) for w in worlds]
        span = []
        for room in range(2):
            low_y, high_y = sides[room]
            span.append(2.0 * jnp.minimum(door_y[:, room] - (low_y + topo.STUB), (high_y - topo.STUB) - door_y[:, room]))
        open_width = spec.open_width_range[0] + (spec.open_width_range[1] - spec.open_width_range[0]) * topology_noise[:, 2]
        open_width = jnp.minimum(open_width, jnp.minimum(span[0], span[1]))
        if spec.layout_mix:
            open_width = jnp.where(layout_class == topo.LAYOUT_MULTI, jnp.minimum(spec.multi_door_width, jnp.minimum(span[0], span[1])), open_width)
        main_width = jnp.where(link == topo.LINK_OPEN, jnp.maximum(open_width, self.doorway_width), self.doorway_width)
        # Double link: the stones and a walkway side by side behind one wide doorway per room
        lane_half = 0.5 * spec.double_width
        lane_y = door_y[:, 0] + lane_side * (spec.double_offset + 0.5 * t + lane_half)
        outer = lane_y + lane_side * (lane_half + 0.5 * t)
        double_gap, double_width = [], []
        fits = jnp.ones((num_envs,), dtype=bool)
        for room in range(2):
            low_y, high_y = sides[room]
            edge = door_y[:, room] - lane_side * 0.5 * self.doorway_width
            gap_low, gap_high = jnp.minimum(edge, outer), jnp.maximum(edge, outer)
            double_gap.append(0.5 * (gap_low + gap_high))
            double_width.append(gap_high - gap_low)
            low_clear = jnp.where(lane_side < 0.0, topo.LANE_CLEAR, topo.STUB)
            high_clear = jnp.where(lane_side > 0.0, topo.LANE_CLEAR, topo.STUB)
            fits = fits & (gap_low >= low_y + low_clear) & (gap_high <= high_y - high_clear)
        link = jnp.where((link == topo.LINK_DOUBLE) & ~fits, topo.LINK_STONES, link).astype(jnp.int32)
        double = link == topo.LINK_DOUBLE
        second_y = jnp.where(double, lane_y, door_y[:, 0])
        # Walls
        room_walls, thirds, gap_widths = [], [], []
        for room in range(2):
            centre = jnp.where(double, double_gap[room], door_y[:, room])
            width = jnp.where(double, double_width[room], main_width)
            gap_widths.append(width)
            gaps = jnp.stack((centre, centre), axis=-1)
            widths = jnp.stack((width, width), axis=-1)
            top = self.wall_height + seconds[room][0]["height"] if self.two_floors else None
            centres, halves, yaws = self._doorway_walls(worlds[room], gaps, widths, jnp.zeros((num_envs,), dtype=bool), top)
            room_walls.append((centres[:, :WALLS_PER_ROOM], halves[:, :WALLS_PER_ROOM], yaws[:, :WALLS_PER_ROOM]))
            thirds.append((centres[:, WALLS_PER_ROOM:], halves[:, WALLS_PER_ROOM:], yaws[:, WALLS_PER_ROOM:]))
        # Partitions, in single-floor rooms only
        vertices = jnp.stack(worlds, axis=1)
        _, _, _, normals = edge_frames(vertices)
        offsets = jnp.sum(normals * vertices, axis=-1)
        partitions = []
        for room, sign in ((0, -1.0), (1, 1.0)):
            allowed = ~seconds[room][0]["two_floors"] if self.two_floors else jnp.ones((num_envs,), dtype=bool)
            depth = self._centre_depth(locals_[room])
            partitions.append(topo.partition_boxes(spec, worlds[room], normals[:, room], offsets[:, room], door_line[:, room], sign,
                                                   depth, allowed, topology_noise, room, self.wall_height, t, PIT_DEPTH))
        # Walkway
        walkway_used = (link == topo.LINK_PLAIN) | double
        walkway_y = jnp.where(double, lane_y, door_y[:, 0])
        walkway_half = jnp.where(double, lane_half, 0.5 * self.doorway_width)
        walk_floor, walk_floor_half, walk_walls, walk_walls_half = topo.walkway_boxes(
            door_line[:, 0] + t, door_line[:, 1] - t, walkway_y, walkway_half, walkway_used, self.wall_height, t, PIT_DEPTH)
        # Boxes in order: corridor, room walls, extra walls, room floor boxes, walkway
        positions = positions.at[:, 1].set(floors[0][0]).at[:, 2].set(floors[1][0])
        half_sizes = half_sizes.at[:, 1].set(floors[0][1]).at[:, 2].set(floors[1][1])
        extra_positions = jnp.concatenate((thirds[0][0], thirds[1][0], partitions[0]["centres"], partitions[1]["centres"], walk_walls), axis=1)
        extra_halves = jnp.concatenate((thirds[0][1], thirds[1][1], partitions[0]["halves"], partitions[1]["halves"], walk_walls_half), axis=1)
        extra_yaws = jnp.concatenate((thirds[0][2], thirds[1][2], partitions[0]["yaws"], partitions[1]["yaws"],
                                      jnp.zeros((num_envs, 2))), axis=1)
        if self.narrow_slots:
            extra_positions = jnp.concatenate((extra_positions, jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), (num_envs, self.narrow_slots, 3))), axis=1)
            extra_halves = jnp.concatenate((extra_halves, jnp.full((num_envs, self.narrow_slots, 3), PARK_HALF)), axis=1)
            extra_yaws = jnp.concatenate((extra_yaws, jnp.zeros((num_envs, self.narrow_slots))), axis=1)
        if self.inner_walls:
            extra_positions = jnp.concatenate((extra_positions, jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), (num_envs, self.inner_walls, 3))), axis=1)
            extra_halves = jnp.concatenate((extra_halves, jnp.full((num_envs, self.inner_walls, 3), PARK_HALF)), axis=1)
            extra_yaws = jnp.concatenate((extra_yaws, jnp.zeros((num_envs, self.inner_walls))), axis=1)
        positions = jnp.concatenate((positions, room_walls[0][0], room_walls[1][0], extra_positions), axis=1)
        half_sizes = jnp.concatenate((half_sizes, room_walls[0][1], room_walls[1][1], extra_halves), axis=1)
        yaws = jnp.concatenate((jnp.zeros((num_envs, self.num_corridor_boxes)), room_walls[0][2], room_walls[1][2], extra_yaws), axis=1)
        floor_layout = None
        if self.two_floors:
            positions = jnp.concatenate((positions, seconds[0][1], seconds[1][1]), axis=1)
            half_sizes = jnp.concatenate((half_sizes, seconds[0][2], seconds[1][2]), axis=1)
            yaws = jnp.concatenate((yaws, jnp.zeros((num_envs, self.num_floor_boxes))), axis=1)
            floor_layout = FloorLayout(**{name: jnp.stack((seconds[0][0][name], seconds[1][0][name]), axis=1) for name in seconds[0][0]})
        positions = jnp.concatenate((positions, walk_floor[:, None]), axis=1)
        half_sizes = jnp.concatenate((half_sizes, walk_floor_half[:, None]), axis=1)
        yaws = jnp.concatenate((yaws, jnp.zeros((num_envs, 1))), axis=1)
        out_stones = jnp.where(double, topology_noise[:, 13] < 0.5, link == topo.LINK_STONES)
        back_stones = jnp.where(double, topology_noise[:, 14] < 0.5, link == topo.LINK_STONES)
        kind2 = partitions[1]["kind"]
        goal_behind = ((kind2 == topo.PART_ACROSS) & (topology_noise[:, 11] < spec.goal_behind_probability)) | (kind2 == topo.PART_ALONG)
        topology = topo.TopologyLayout(
            link=link, second_y=second_y, gap_width=jnp.stack(gap_widths, axis=-1),
            out_stones=out_stones, back_stones=back_stones,
            part_kind=jnp.stack((partitions[0]["kind"], partitions[1]["kind"]), axis=1),
            part_line=jnp.stack((partitions[0]["line"], partitions[1]["line"]), axis=1),
            part_gap=jnp.stack((partitions[0]["gap"], partitions[1]["gap"]), axis=1),
            part_u=jnp.stack((partitions[0]["u"], partitions[1]["u"]), axis=1),
            segments=jnp.stack((partitions[0]["segments"], partitions[1]["segments"]), axis=1),
            goal_behind=goal_behind, goal_side=jnp.where(topology_noise[:, 12] < 0.5, 1.0, -1.0),
            walkway_y=walkway_y, walkway_half=walkway_half, layout_class=layout_class,
        )
        layout = ArenaLayout(
            vertices=vertices, normals=normals, offsets=offsets, door_line=door_line, door_y=door_y,
            lower=jnp.min(vertices, axis=2), upper=jnp.max(vertices, axis=2), floors=floor_layout, topology=topology,
        )
        return positions, half_sizes, yaws, layout

    def end_column_y(self, positions: jax.Array, path_noise: jax.Array, column_limit: jax.Array | None = None) -> jax.Array:
        corridor = self.corridor
        num_envs = positions.shape[0]
        stones = positions[:, FIRST_STONE : FIRST_STONE + corridor.num_stones]
        column_y = stones[..., 1].reshape(num_envs, corridor.num_columns, corridor.stone_rows).mean(axis=2)
        if corridor.columns_min is None:
            count = jnp.full((num_envs,), corridor.num_columns, dtype=jnp.int32)
        else:
            count = corridor.draw_column_count(path_noise, column_limit).astype(jnp.int32)
        last = jnp.take_along_axis(column_y, jnp.maximum(count - 1, 0)[:, None], axis=1)[:, 0]
        return jnp.stack((column_y[:, 0], last), axis=-1)

    def write_model(self, mjx_model: Any, box_positions: jax.Array, box_half_sizes: jax.Array, box_yaws: jax.Array | None = None) -> Any:
        mjx_model = write_box_model(mjx_model, self.box_geom_ids, box_positions, box_half_sizes)
        if box_yaws is None:
            return mjx_model
        num_envs = box_positions.shape[0]
        geom_quat = _per_world(mjx_model.geom_quat, num_envs).at[:, self.box_geom_ids].set(yaw_quat_wxyz(box_yaws))
        return mjx_model.tree_replace({"geom_quat": geom_quat})

    def write_geom_xpos(self, data: Any, box_positions: jax.Array, box_yaws: jax.Array | None = None) -> Any:
        """Write geom_xpos and, with yaws, geom_xmat, which MuJoCo-Warp reads for world geoms."""
        data = write_box_geom_xpos(data, self.box_geom_ids, box_positions)
        if box_yaws is None:
            return data
        return data.replace(geom_xmat=data.geom_xmat.at[:, self.box_geom_ids].set(yaw_matrix(box_yaws)))

    def read_boxes(self, mjx_model: Any, num_envs: int) -> Tuple[jax.Array, jax.Array]:
        return read_box_model(mjx_model, self.box_geom_ids, num_envs)

    def height_query(self, mjx_model: Any, num_envs: int):
        """Return terrain_height(xy) -> z over all boxes, pillars and distractor boxes."""
        ids = self.box_geom_ids if self.distractor_geom_ids is None else np.concatenate((self.box_geom_ids, self.distractor_geom_ids))
        positions, half_sizes = read_box_model(mjx_model, ids, num_envs)
        yaw = box_yaw_from_model(mjx_model, ids, num_envs)
        cosine, sine = jnp.cos(yaw), jnp.sin(yaw)
        if self.pillar_geom_ids is None:
            def query(xy: jax.Array) -> jax.Array:
                return query_height_oriented(positions, half_sizes, cosine, sine, xy)

            return query
        centre = _per_world(mjx_model.geom_pos, num_envs)[:, self.pillar_geom_ids]
        size = _per_world(mjx_model.geom_size, num_envs)[:, self.pillar_geom_ids]
        top = centre[..., 2] + size[..., 1]

        def query_with_pillars(xy: jax.Array) -> jax.Array:
            boxes = query_height_oriented(positions, half_sizes, cosine, sine, xy)
            point_axes = xy.ndim - 2
            shape = (num_envs, *(1,) * point_axes, self.pillar_geom_ids.shape[0])
            dx = xy[..., 0:1] - centre[..., 0].reshape(shape)
            dy = xy[..., 1:2] - centre[..., 1].reshape(shape)
            radius = size[..., 0].reshape(shape)
            pillar = jnp.max(jnp.where(dx * dx + dy * dy <= radius * radius, top.reshape(shape), -jnp.inf), axis=-1)
            # NaN off the terrain stays NaN, since a pillar always stands on a room's floor
            return jnp.where(jnp.isnan(boxes), boxes, jnp.maximum(boxes, pillar))

        return query_with_pillars
