"""Vertical cylinders that move on closed paths through the rooms of the arena."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax.arena import NUM_ROOMS, ROOM_SIGNS, ArenaLayout, segment_hits_rectangle
from forget_me_not.environments.jax.terrain import _per_world

LOOP_KEY = "pillar_loop"  # [N, P, 3, 2] corners of the closed path
SPEED_KEY = "pillar_speed"  # m/s along the path, signed
START_KEY = "pillar_start"  # arc length at t = 0
ACTIVE_KEY = "pillar_active"
RADIUS_KEY = "pillar_radius"
BASE_KEY = "pillar_base"  # z of the floor under the pillar
HEIGHT_KEY = "pillar_height"
# Keys of terrain_config and the defaults of their values
STATIC_PROBABILITY_KEY = "arena_pillar_static_probability"
DOOR_PATROL_KEY = "arena_pillar_door_patrol"  # number of pillars that patrol a doorway
PATROL_RADIUS = 0.25
PATROL_HEIGHT = 1.7
PATROL_SPEED_RANGE = (0.3, 0.6)
PATROL_HALF_RANGE = (1.5, 2.5)
PATROL_CLEARANCE = 1.0
DOOR_PATROL_ALONG_KEY = "arena_pillar_door_patrol_along"
PATROL_WALL_RANGE = (0.5, 1.0)  # distance of the line from the wall (m)
PATROL_PAST_RANGE = (1.5, 2.5)  # reach past the doorway edges (m)
PATROL_ROOM_MARGIN = 0.35
PATROL_MIN_COVER = 1.0
DOOR_PATROL_DENSE_KEY = "arena_pillar_door_patrol_dense"  # 1 = one at every doorway, with pauses
DENSE_SPEED_RANGE = (0.2, 0.35)
DENSE_RADIUS = 0.35
DENSE_PAUSE_RANGE = (1.0, 2.0)
PAUSE_KEY = "pillar_pause"
PAUSE_AT_KEY = "pillar_pause_at"
PATROL_SPEED_MIN_KEY, PATROL_SPEED_MAX_KEY = "arena_pillar_patrol_speed_min", "arena_pillar_patrol_speed_max"
PATROL_PAUSE_MIN_KEY, PATROL_PAUSE_MAX_KEY = "arena_pillar_patrol_pause_min", "arena_pillar_patrol_pause_max"
PATROL_RADIUS_KEY = "arena_pillar_patrol_radius"
PATROL_WALL_MIN_KEY, PATROL_WALL_MAX_KEY = "arena_pillar_patrol_wall_min", "arena_pillar_patrol_wall_max"
PATROL_PAST_MIN_KEY, PATROL_PAST_MAX_KEY = "arena_pillar_patrol_past_min", "arena_pillar_patrol_past_max"
LOW_MOVING_PROBABILITY_KEY = "arena_pillar_low_moving_probability"
LOW_HEIGHT_MIN_KEY, LOW_HEIGHT_MAX_KEY = "arena_pillar_low_height_min", "arena_pillar_low_height_max"
LOW_SPEED_MIN_KEY, LOW_SPEED_MAX_KEY = "arena_pillar_low_speed_min", "arena_pillar_low_speed_max"
LOW_HEIGHT_RANGE = (0.15, 0.30)
LOW_SPEED_RANGE = (0.15, 0.35)
PATROL_MIX_KEY = "arena_pillar_patrol_mix"  # share of episodes that use the second set
PATROL_B_PREFIX = "arena_pillar_patrol_b_"
WALL_THICKNESS_KEY = "arena_wall_thickness"
PARTITION_DOOR_WIDTH_KEY = "arena_partition_door_width"


def with_door_patrols(config: Any, count: int, along: bool = False, dense: bool = False) -> Any:
    import dataclasses as _dataclasses

    term = config.terrain.terrain_term
    terrain_config = {**dict(term.terrain_config or {}), DOOR_PATROL_KEY: float(count), **({DOOR_PATROL_ALONG_KEY: 1.0} if along else {}),
                      **({DOOR_PATROL_DENSE_KEY: 1.0} if dense else {})}
    return _dataclasses.replace(config, terrain=_dataclasses.replace(config.terrain, terrain_term=_dataclasses.replace(term, terrain_config=terrain_config)))


def with_terrain_settings(config: Any, settings: Mapping[str, Any]) -> Any:
    """Set the settings on the terrain term. Unknown keys go to its terrain_config."""
    import dataclasses as _dataclasses

    term = config.terrain.terrain_term
    fields = {f.name for f in _dataclasses.fields(term)}
    own = {key: value for key, value in settings.items() if key in fields and key != "terrain_config"}
    extra = {key: value for key, value in settings.items() if key not in fields}
    term = _dataclasses.replace(term, **own, terrain_config={**dict(term.terrain_config or {}), **extra})
    return _dataclasses.replace(config, terrain=_dataclasses.replace(config.terrain, terrain_term=term))


def parse_terrain_settings(pairs: Any) -> Dict[str, Any]:
    import json as _json

    out = {}
    for pair in pairs or ():
        key, _, value = str(pair).partition("=")
        if not key or not value:
            raise ValueError(f"--terrain-set takes KEY=VALUE, got {pair!r}")
        out[key] = _json.loads(value)
    return out
STATIC_HEIGHT_MIN_KEY = "arena_pillar_static_height_min"
STATIC_HEIGHT_MAX_KEY = "arena_pillar_static_height_max"
FLOOR_KEY = "pillar_floor"  # 1 = on the raised floor
CLOCK_KEY = "pillar_clock"
CENTRE_KEY = "pillar_centre"
VELOCITY_KEY = "pillar_velocity"
STATE_KEYS = (LOOP_KEY, SPEED_KEY, START_KEY, ACTIVE_KEY, RADIUS_KEY, BASE_KEY, HEIGHT_KEY, FLOOR_KEY, CLOCK_KEY, CENTRE_KEY,
              VELOCITY_KEY)

# Random points per pillar, and how many valid ones become path corners per floor
POINTS = 48
CORNERS = 12
# Clearances beyond the pillar radius (m)
WALL_CLEARANCE = 0.1
LEDGE_CLEARANCE = 0.4
MIN_PERIMETER = 1.5
PARK_Z = -5.0  # z of a pillar that is not in the episode
PARK_SIZE = 0.05
# Keep-out radii around the points of the robot's path, beyond the pillar radius (m)
KEEP_SPAWN = 0.8
KEEP_GOAL = 0.8
KEEP_BOX = 0.6
KEEP_DOOR = 0.8
KEEP_STAIR = 0.7
OBS_PER_PILLAR = 7

GEOM_NAME = "{terrain}_pillar_{index}"


def _design_ranges(values: Mapping[str, Any]) -> Dict[str, Any]:
    def pair(low_key, high_key, default):
        return (float(values.get(low_key, default[0])), float(values.get(high_key, default[1])))

    out = {"patrol_speed_range": pair(PATROL_SPEED_MIN_KEY, PATROL_SPEED_MAX_KEY, DENSE_SPEED_RANGE),
           "patrol_pause_range": pair(PATROL_PAUSE_MIN_KEY, PATROL_PAUSE_MAX_KEY, DENSE_PAUSE_RANGE),
           "patrol_wall_range": pair(PATROL_WALL_MIN_KEY, PATROL_WALL_MAX_KEY, PATROL_WALL_RANGE),
           "patrol_past_range": pair(PATROL_PAST_MIN_KEY, PATROL_PAST_MAX_KEY, PATROL_PAST_RANGE),
           "low_moving_probability": float(values.get(LOW_MOVING_PROBABILITY_KEY, 0.0) or 0.0),
           "low_height_range": pair(LOW_HEIGHT_MIN_KEY, LOW_HEIGHT_MAX_KEY, LOW_HEIGHT_RANGE),
           "low_speed_range": pair(LOW_SPEED_MIN_KEY, LOW_SPEED_MAX_KEY, LOW_SPEED_RANGE)}
    if PATROL_RADIUS_KEY in values:
        out["patrol_radius"] = float(values[PATROL_RADIUS_KEY])
    out["patrol_mix"] = float(values.get(PATROL_MIX_KEY, 0.0) or 0.0)
    b = {key.replace("arena_pillar_patrol_", PATROL_B_PREFIX): value for key, value in
         ((k, values[k]) for k in values if k.startswith("arena_pillar_patrol_") and not k.startswith(PATROL_B_PREFIX) and k != PATROL_MIX_KEY)}
    b.update({k: v for k, v in values.items() if k.startswith(PATROL_B_PREFIX)})
    def b_pair(name, default):
        return (float(b.get(PATROL_B_PREFIX + name + "_min", default[0])), float(b.get(PATROL_B_PREFIX + name + "_max", default[1])))
    out["patrol_b_speed_range"] = b_pair("speed", out["patrol_speed_range"])
    out["patrol_b_pause_range"] = b_pair("pause", out["patrol_pause_range"])
    out["patrol_b_wall_range"] = b_pair("wall", out["patrol_wall_range"])
    out["patrol_b_past_range"] = b_pair("past", out["patrol_past_range"])
    if PATROL_B_PREFIX + "radius" in b:
        out["patrol_b_radius"] = float(b[PATROL_B_PREFIX + "radius"])
    elif "patrol_radius" in out:
        out["patrol_b_radius"] = out["patrol_radius"]
    for name in ("patrol_speed_range", "patrol_pause_range", "patrol_wall_range", "patrol_past_range", "low_height_range", "low_speed_range",
                 "patrol_b_speed_range", "patrol_b_pause_range", "patrol_b_wall_range", "patrol_b_past_range"):
        if not 0.0 <= out[name][0] <= out[name][1]:
            raise ValueError(f"the pillars' {name} must be 0 <= min <= max, got {out[name]}")
    return out


def is_pillared(config: Any) -> bool:
    return int(getattr(config.terrain.terrain_term, "arena_pillar_slots", 0) or 0) > 0


@dataclasses.dataclass(frozen=True)
class Pillars:
    """Hold the pillar geoms of the model and the ranges that each episode draws from."""

    geom_ids: np.ndarray
    per_room: int
    count_range: Tuple[int, int]
    count_fixed: int | None
    radius_range: Tuple[float, float]
    height_range: Tuple[float, float]
    speed_range: Tuple[float, float]
    dt: float
    static_probability: float = 0.0  # share of pillars that are low and do not move
    static_height_range: Tuple[float, float] = (0.10, 0.35)
    door_patrols: int = 0
    door_patrol_along: bool = False
    door_patrol_dense: bool = False
    wall_thickness: float = 0.2
    partition_door_width: float = 1.2
    patrol_speed_range: Tuple[float, float] = DENSE_SPEED_RANGE
    patrol_pause_range: Tuple[float, float] = DENSE_PAUSE_RANGE
    patrol_radius: float | None = None
    patrol_wall_range: Tuple[float, float] = PATROL_WALL_RANGE
    patrol_past_range: Tuple[float, float] = PATROL_PAST_RANGE
    low_moving_probability: float = 0.0
    low_height_range: Tuple[float, float] = LOW_HEIGHT_RANGE
    low_speed_range: Tuple[float, float] = LOW_SPEED_RANGE
    patrol_mix: float = 0.0
    patrol_b_speed_range: Tuple[float, float] = DENSE_SPEED_RANGE
    patrol_b_pause_range: Tuple[float, float] = DENSE_PAUSE_RANGE
    patrol_b_radius: float | None = None
    patrol_b_wall_range: Tuple[float, float] = PATROL_WALL_RANGE
    patrol_b_past_range: Tuple[float, float] = PATROL_PAST_RANGE

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel, dt: float) -> "Pillars | None":
        if not is_pillared(config):
            return None
        cfg = config.terrain.terrain_term
        slots = int(cfg.arena_pillar_slots)
        per_room = int(cfg.arena_pillars_per_room)
        if slots != NUM_ROOMS * per_room:
            raise ValueError(f"arena_pillar_slots ({slots}) must be {NUM_ROOMS} x arena_pillars_per_room ({per_room})")
        ids = []
        for index in range(slots):
            name = GEOM_NAME.format(terrain=cfg.name, index=index)
            geom = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom < 0:
                raise ValueError(f"pillar geom '{name}' not in the model (is the scaffold TerrainArena with arena_pillar_slots?)")
            if int(mj_model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                raise ValueError(f"pillar geom '{name}' is not a cylinder")
            if int(mj_model.geom_contype[geom]) or int(mj_model.geom_conaffinity[geom]):
                raise ValueError(f"pillar geom '{name}' must not collide (contype / conaffinity 0): its touch is a termination")
            if int(mj_model.geom_bodyid[geom]) != 0:
                raise ValueError(f"pillar geom '{name}' must be a geom of the world body")
            ids.append(geom)
        count_range = tuple(int(v) for v in cfg.arena_pillar_count_range)
        if not 0 <= count_range[0] <= count_range[1] <= slots:
            raise ValueError(f"arena_pillar_count_range must be [low, high] within [0, {slots}], got {count_range}")
        return cls(
            geom_ids=np.asarray(ids, dtype=np.int64),
            per_room=per_room,
            count_range=count_range,
            count_fixed=None if cfg.arena_pillar_count is None else int(cfg.arena_pillar_count),
            radius_range=tuple(float(v) for v in cfg.arena_pillar_radius_range),
            height_range=tuple(float(v) for v in cfg.arena_pillar_height_range),
            speed_range=tuple(float(v) for v in cfg.arena_pillar_speed_range),
            dt=float(dt),
            static_probability=float(dict(cfg.terrain_config or {}).get(STATIC_PROBABILITY_KEY, 0.0) or 0.0),
            door_patrols=int(round(float(dict(cfg.terrain_config or {}).get(DOOR_PATROL_KEY, 0.0) or 0.0))),
            door_patrol_along=float(dict(cfg.terrain_config or {}).get(DOOR_PATROL_ALONG_KEY, 0.0) or 0.0) > 0.5,
            door_patrol_dense=float(dict(cfg.terrain_config or {}).get(DOOR_PATROL_DENSE_KEY, 0.0) or 0.0) > 0.5,
            wall_thickness=float(getattr(cfg, "arena_wall_thickness", 0.2)),
            partition_door_width=float(dict(cfg.terrain_config or {}).get(PARTITION_DOOR_WIDTH_KEY, 1.2)),
            static_height_range=(float(dict(cfg.terrain_config or {}).get(STATIC_HEIGHT_MIN_KEY, 0.10)),
                                 float(dict(cfg.terrain_config or {}).get(STATIC_HEIGHT_MAX_KEY, 0.35))),
            **_design_ranges(dict(cfg.terrain_config or {})),
        )

    @property
    def slots(self) -> int:
        return int(self.geom_ids.shape[0])

    @property
    def slot_room(self) -> np.ndarray:
        return np.arange(self.slots) // self.per_room

    def total(self, level: jax.Array) -> jax.Array:
        """Return the number of pillars per episode at the curriculum difficulty. Shape [N]."""
        if self.count_fixed is not None:
            return jnp.full(level.shape, min(self.count_fixed, self.slots), dtype=jnp.int32)
        low, high = self.count_range
        wanted = low + jnp.floor((high - low + 1) * jnp.clip(level, 0.0, 1.0)).astype(jnp.int32)
        return jnp.minimum(wanted, high)

    def split(self, key: jax.Array, total: jax.Array) -> jax.Array:
        """Split the total at random between the two rooms, at most per_room each. Shape [N, 2]."""
        first_low = jnp.maximum(total - self.per_room, 0)
        first_high = jnp.minimum(total, self.per_room)
        first = first_low + jnp.floor(jax.random.uniform(key, total.shape) * (first_high - first_low + 1)).astype(jnp.int32)
        first = jnp.minimum(first, first_high)
        return jnp.stack((first, total - first), axis=-1)

    def draw(self, key: jax.Array, level: jax.Array, layout: ArenaLayout, keepouts: jax.Array) -> Dict[str, jax.Array]:
        """Draw the pillars of every environment for a new episode.
        level: [N], keepouts: [N, NUM_ROOMS, K, 3] disks as (x, y, radius), radius 0 = no disk."""
        num_envs = level.shape[0]
        slots = self.slots
        split_key, size_key, floor_key, loop_key, phase_key = jax.random.split(key, 5)
        counts = self.split(split_key, self.total(level))
        room = jnp.asarray(self.slot_room)
        local_index = jnp.arange(slots) % self.per_room
        wanted = local_index[None, :] < counts[:, room]
        sizes = jax.random.uniform(size_key, (num_envs, slots, 3))

        def span(u, low_high):
            return low_high[0] + (low_high[1] - low_high[0]) * u

        radius = span(sizes[..., 0], self.radius_range)
        height = span(sizes[..., 1], self.height_range)
        speed = span(sizes[..., 2], self.speed_range)
        if self.static_probability > 0.0:
            static = jax.random.uniform(jax.random.fold_in(key, 7), (num_envs, slots)) < self.static_probability
            height = jnp.where(static, span(sizes[..., 1], self.static_height_range), height)
            speed = jnp.where(static, 0.0, speed)
        if self.low_moving_probability > 0.0:
            low_moving = (jax.random.uniform(jax.random.fold_in(key, 11), (num_envs, slots)) < self.low_moving_probability) & (speed > 0.0)
            height = jnp.where(low_moving, span(sizes[..., 1], self.low_height_range), height)
            speed = jnp.where(low_moving, span(sizes[..., 2], self.low_speed_range), speed)

        floors = layout.floors
        two = jnp.zeros((num_envs, slots), dtype=bool) if floors is None else floors.two_floors[:, room]
        upper_first = jax.random.uniform(floor_key, (num_envs, slots)) < 0.5

        # Allowed region per floor, the room without the clearances, the ledge and the stair
        normals = jnp.broadcast_to(layout.normals[:, room][:, :, None], (num_envs, slots, 2, 8, 2))
        offsets = jnp.broadcast_to((layout.offsets[:, room] - (radius + WALL_CLEARANCE)[..., None])[:, :, None], (num_envs, slots, 2, 8))
        sign = jnp.asarray(ROOM_SIGNS)[room][None, :, None]
        door_line = layout.door_line[:, room][..., None]
        low = jnp.broadcast_to(layout.lower[:, room][:, :, None], (num_envs, slots, 2, 2))
        high = jnp.broadcast_to(layout.upper[:, room][:, :, None], (num_envs, slots, 2, 2))
        on_upper = jnp.asarray([False, True])[None, None, :] & two[..., None]
        if floors is None:
            extra_normal = jnp.zeros((num_envs, slots, 2, 2))
            extra_offset = jnp.full((num_envs, slots, 2), 1.0e6)
            stair_low = stair_high = None
        else:
            margin = (radius + LEDGE_CLEARANCE)[..., None]
            split = floors.split[:, room][..., None]
            front = split - margin
            back = split + margin
            # With u = sign * (x - door_line), the doorway floor is u <= front
            # and the raised floor is u >= back
            nx = jnp.where(on_upper, -sign, sign)
            two3 = two[..., None]
            extra_normal = jnp.where(two3[..., None], jnp.stack((nx, jnp.zeros_like(nx)), axis=-1), 0.0)
            extra_offset = jnp.where(two3, jnp.where(on_upper, -(sign * door_line + back), sign * door_line + front), 1.0e6)
            x_a = door_line + sign * jnp.where(on_upper, back, 0.0)
            x_b = door_line + sign * jnp.where(on_upper, 1.0e3, front)
            x_low = jnp.where(two3, jnp.maximum(low[..., 0], jnp.minimum(x_a, x_b)), low[..., 0])
            x_high = jnp.where(two3, jnp.minimum(high[..., 0], jnp.maximum(x_a, x_b)), high[..., 0])
            low = jnp.stack((x_low, low[..., 1]), axis=-1)
            high = jnp.stack((jnp.maximum(x_high, x_low), high[..., 1]), axis=-1)
            foot_u = split - floors.run[:, room][..., None] - margin
            s_x_a = door_line + sign * foot_u
            s_x_b = door_line + sign * split
            half = floors.half_width[:, room][..., None] + margin
            y = floors.stair_y[:, room][..., None]
            keep_stair = two3 & ~on_upper
            stair_low = jnp.where(keep_stair[..., None], jnp.stack((jnp.minimum(s_x_a, s_x_b), y - half), axis=-1), 1.0e6)
            stair_high = jnp.where(keep_stair[..., None], jnp.stack((jnp.maximum(s_x_a, s_x_b), y + half), axis=-1), 1.0e6 - 1.0)
        normals = jnp.concatenate((normals, extra_normal[..., None, :]), axis=3)
        offsets = jnp.concatenate((offsets, extra_offset[..., None]), axis=3)
        disks = keepouts[:, room][:, :, None]
        needed = disks[..., 2] + radius[:, :, None, None]
        has_disk = disks[..., 2] > 0.0

        half_points = POINTS // 2
        points = low[..., None, :] + jax.random.uniform(loop_key, (num_envs, slots, 2, half_points, 2)) * (high - low)[..., None, :]
        projection = points[..., None, 0] * normals[..., None, :, 0] + points[..., None, 1] * normals[..., None, :, 1]
        ok = jnp.all(projection <= offsets[..., None, :], axis=-1)
        d = points[..., None, :] - disks[..., None, :, :2]
        ok = ok & jnp.all((jnp.sqrt(jnp.sum(d * d, axis=-1)) >= needed[..., None, :]) | ~has_disk[..., None, :], axis=-1)
        if stair_low is not None:
            inside_stair = jnp.all((points >= stair_low[..., None, :]) & (points <= stair_high[..., None, :]), axis=-1)
            ok = ok & ~inside_stair
        rank = jnp.cumsum(ok.astype(jnp.int32), axis=-1)
        count = rank[..., -1]
        corner_index = jnp.stack([jnp.argmax(ok & (rank == k + 1), axis=-1) for k in range(CORNERS)], axis=-1)
        corners = jnp.take_along_axis(points, corner_index[..., None], axis=3)
        corner_exists = count[..., None] > jnp.arange(CORNERS)
        # Candidate paths per floor are triangles of three corners and lines of two corners
        triangles = corners.reshape(num_envs, slots, 2, CORNERS // 3, 3, 2)
        triangle_exists = jnp.all(corner_exists.reshape(num_envs, slots, 2, CORNERS // 3, 3), axis=-1)
        pairs = corners.reshape(num_envs, slots, 2, CORNERS // 2, 2, 2)
        shuttles = jnp.concatenate((pairs, pairs[..., :1, :]), axis=-2)
        shuttle_exists = jnp.all(corner_exists.reshape(num_envs, slots, 2, CORNERS // 2, 2), axis=-1)
        loops = jnp.concatenate((triangles, shuttles), axis=3)  # [N, P, 2, T, 3, 2]
        exists = jnp.concatenate((triangle_exists, shuttle_exists), axis=3)
        following = jnp.roll(loops, -1, axis=4)
        edge = following - loops
        lengths = jnp.sqrt(jnp.sum(edge * edge, axis=-1))
        perimeter = jnp.sum(lengths, axis=-1)
        clear = segment_point_distance(loops[..., None, :], following[..., None, :], disks[:, :, :, None, None, :, :2])
        free = jnp.all((clear >= needed[:, :, :, None, None, :]) | ~has_disk[:, :, :, None, None, :], axis=(-1, -2))
        if stair_low is not None:
            crossing = segment_hits_rectangle(loops, following, stair_low[:, :, :, None, None, :], stair_high[:, :, :, None, None, :])
            free = free & ~jnp.any(crossing, axis=-1)
        valid = exists & free & (perimeter >= MIN_PERIMETER)
        # Take the first valid path, triangles before lines and the first floor before the other
        candidates = valid.shape[-1]
        order = jnp.where(upper_first[..., None], jnp.asarray([1, 0]), jnp.asarray([0, 1]))
        valid = jnp.take_along_axis(valid, order[..., None], axis=2)
        loops = jnp.take_along_axis(loops, order[..., None, None, None], axis=2)
        perimeter = jnp.take_along_axis(perimeter, order[..., None], axis=2)
        floor_of = jnp.take_along_axis(on_upper, order, axis=2)
        n_tri = CORNERS // 3
        flat_index = np.concatenate((np.arange(n_tri), candidates + np.arange(n_tri), n_tri + np.arange(candidates - n_tri),
                                     candidates + n_tri + np.arange(candidates - n_tri)))
        valid = valid.reshape(num_envs, slots, 2 * candidates)[..., flat_index]
        loops = loops.reshape(num_envs, slots, 2 * candidates, 3, 2)[:, :, flat_index]
        perimeter = perimeter.reshape(num_envs, slots, 2 * candidates)[..., flat_index]
        chosen_floor_index = jnp.asarray(np.concatenate((np.zeros(n_tri), np.ones(n_tri), np.zeros(candidates - n_tri),
                                                         np.ones(candidates - n_tri))).astype(np.int32))
        first = jnp.argmax(valid, axis=-1)
        found = jnp.any(valid, axis=-1)
        loop = jnp.take_along_axis(loops, first[:, :, None, None, None], axis=2)[:, :, 0]
        loop_perimeter = jnp.take_along_axis(perimeter, first[:, :, None], axis=2)[:, :, 0]
        chosen_upper = jnp.take_along_axis(floor_of, chosen_floor_index[first][..., None], axis=2)[..., 0]
        floor = chosen_upper.astype(jnp.int32)
        base = jnp.zeros((num_envs, slots)) if floors is None else jnp.where(chosen_upper, floors.height[:, room], 0.0)
        phase = jax.random.uniform(phase_key, (num_envs, slots, 2))
        start = phase[..., 0] * loop_perimeter
        direction = jnp.where(phase[..., 1] < 0.5, -1.0, 1.0)
        active = wanted & found
        state = {
            LOOP_KEY: jnp.where(active[..., None, None], loop, 0.0),
            SPEED_KEY: jnp.where(active, direction * speed, 0.0),
            START_KEY: jnp.where(active, start, 0.0),
            ACTIVE_KEY: active,
            RADIUS_KEY: jnp.where(active, radius, PARK_SIZE),
            BASE_KEY: jnp.where(active, base, PARK_Z),
            HEIGHT_KEY: jnp.where(active, height, 2.0 * PARK_SIZE),
            FLOOR_KEY: floor,
            CLOCK_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        }
        centre, velocity = self.along(state, jnp.zeros((num_envs,)))
        return {**state, CENTRE_KEY: centre, VELOCITY_KEY: velocity}

    def patrol(self, key: jax.Array, state: Dict[str, jax.Array], layout: ArenaLayout, avoid: jax.Array) -> Dict[str, jax.Array]:
        """Add the pillars that patrol a doorway. They keep clear of the avoid points [N, Q, 2]."""
        if self.door_patrols <= 0:
            return state
        from forget_me_not.environments.jax import arena_topology

        n = state[ACTIVE_KEY].shape[0]
        doors = []
        main = jnp.stack((0.5 * (layout.door_line[:, 0] + layout.door_line[:, 1]), layout.door_y[:, 0]), axis=-1)
        doors.append((main, jnp.ones((n,), dtype=bool)))
        if self.door_patrols >= 2 and layout.topology is not None:
            kind = layout.topology.part_kind
            across = kind == arena_topology.PART_ACROSS
            room = jnp.where(across[:, 1], 1, 0)
            line = jnp.take_along_axis(layout.topology.part_line, room[:, None], axis=1)[:, 0]
            gap = jnp.take_along_axis(layout.topology.part_gap, room[:, None], axis=1)[:, 0]
            doors.append((jnp.stack((line, gap), axis=-1), across[:, 0] | across[:, 1]))
        if self.door_patrol_dense and not self.door_patrol_along:
            raise ValueError(f"{DOOR_PATROL_DENSE_KEY} needs the patrols along the wall ({DOOR_PATROL_ALONG_KEY})")
        if self.door_patrol_along:
            return self._patrol_along(key, state, layout, avoid)
        out = dict(state)
        for index, (centre, valid) in enumerate(doors):
            slot = (index + 1) * self.per_room - 1
            u = jax.random.uniform(jax.random.fold_in(key, index), (n, 4))
            half = PATROL_HALF_RANGE[0] + (PATROL_HALF_RANGE[1] - PATROL_HALF_RANGE[0]) * u[:, 0]
            a = centre - jnp.stack((half, jnp.zeros_like(half)), axis=-1)
            b = centre + jnp.stack((half, jnp.zeros_like(half)), axis=-1)
            clear = jnp.min(segment_point_distance(a[:, None], b[:, None], avoid), axis=1) >= PATROL_CLEARANCE + PATROL_RADIUS
            use = valid & clear
            loop = jnp.stack((a, b, a), axis=1)
            speed = (PATROL_SPEED_RANGE[0] + (PATROL_SPEED_RANGE[1] - PATROL_SPEED_RANGE[0]) * u[:, 1]) * jnp.where(u[:, 2] < 0.5, -1.0, 1.0)
            start = u[:, 3] * 4.0 * half
            def put(key_name, value):
                current = out[key_name]
                shape = (n,) + (1,) * (current.ndim - 2)
                out[key_name] = current.at[:, slot].set(jnp.where(use.reshape(shape), value, current[:, slot]))
            put(LOOP_KEY, loop)
            put(SPEED_KEY, speed)
            put(START_KEY, start)
            put(ACTIVE_KEY, jnp.ones((n,), dtype=bool))
            put(RADIUS_KEY, jnp.full((n,), PATROL_RADIUS))
            put(BASE_KEY, jnp.zeros((n,)))
            put(HEIGHT_KEY, jnp.full((n,), PATROL_HEIGHT))
            put(FLOOR_KEY, jnp.zeros((n,), dtype=jnp.int32))
        centre, velocity = self.along(out, self.time(out))
        return {**out, CENTRE_KEY: centre, VELOCITY_KEY: velocity}

    def _patrol_along(self, key: jax.Array, state: Dict[str, jax.Array], layout: ArenaLayout, avoid: jax.Array) -> Dict[str, jax.Array]:
        """Return the state with the patrols on lines parallel to the wall behind each doorway."""
        from forget_me_not.environments.jax import arena_topology

        n = state[ACTIVE_KEY].shape[0]
        lines = []
        main_width = layout.topology.gap_width[:, 1] if layout.topology is not None else jnp.full((n,), 2.0)
        lines.append((layout.door_line[:, 1], layout.door_y[:, 1], main_width, jnp.ones((n,), dtype=jnp.int32), jnp.ones((n,), dtype=bool)))
        slots = [self.per_room - 1]
        if self.door_patrols >= 2 and layout.topology is not None:
            across = layout.topology.part_kind == arena_topology.PART_ACROSS
            if self.door_patrol_dense:
                for room_index, slot in ((1, 2 * self.per_room - 1), (0, self.per_room - 2)):
                    if len(slots) >= self.door_patrols:
                        break
                    lines.append((layout.topology.part_line[:, room_index] + 0.5 * self.wall_thickness, layout.topology.part_gap[:, room_index],
                                  jnp.full((n,), self.partition_door_width), jnp.full((n,), room_index, dtype=jnp.int32), across[:, room_index]))
                    slots.append(slot)
            else:
                room = jnp.where(across[:, 1], 1, 0)
                line = jnp.take_along_axis(layout.topology.part_line, room[:, None], axis=1)[:, 0]
                gap = jnp.take_along_axis(layout.topology.part_gap, room[:, None], axis=1)[:, 0]
                lines.append((line + 0.5 * self.wall_thickness, gap, jnp.full((n,), self.partition_door_width), room.astype(jnp.int32),
                              across[:, 0] | across[:, 1]))
                slots.append(2 * self.per_room - 1)
        out = dict(state)
        if self.door_patrol_dense:
            out[PAUSE_KEY] = jnp.zeros_like(out[SPEED_KEY])
            out[PAUSE_AT_KEY] = jnp.zeros_like(out[SPEED_KEY])
        radius_a = self.patrol_radius if self.patrol_radius is not None else (DENSE_RADIUS if self.door_patrol_dense else PATROL_RADIUS)
        radius_b = self.patrol_b_radius if self.patrol_b_radius is not None else radius_a
        use_b = (jax.random.uniform(jax.random.fold_in(key, 199), (n,)) < self.patrol_mix) if self.patrol_mix > 0.0 else jnp.zeros((n,), dtype=bool)

        def mix(a, b_value):
            return jnp.where(use_b, b_value, a)

        radius_world = mix(jnp.full((n,), radius_a), jnp.full((n,), radius_b))
        radius_patrol = max(radius_a, radius_b)
        for index, (face, door_y, width, room, valid) in enumerate(lines):
            slot = slots[index]
            u = jax.random.uniform(jax.random.fold_in(key, 100 + index), (n, 6))
            wa, wb = self.patrol_wall_range, self.patrol_b_wall_range
            pa, pb = self.patrol_past_range, self.patrol_b_past_range
            x = face + mix(wa[0] + (wa[1] - wa[0]) * u[:, 0], wb[0] + (wb[1] - wb[0]) * u[:, 0])
            past_low = mix(pa[0] + (pa[1] - pa[0]) * u[:, 1], pb[0] + (pb[1] - pb[0]) * u[:, 1])
            past_high = mix(pa[0] + (pa[1] - pa[0]) * u[:, 2], pb[0] + (pb[1] - pb[0]) * u[:, 2])
            normals = jnp.take_along_axis(layout.normals, room[:, None, None, None], axis=1)[:, 0]
            offsets = jnp.take_along_axis(layout.offsets, room[:, None, None], axis=1)[:, 0]
            low, high = arena_topology.lateral_bounds(normals, offsets, x)
            y0 = jnp.maximum(door_y - 0.5 * width - past_low, low + PATROL_ROOM_MARGIN)
            y1 = jnp.minimum(door_y + 0.5 * width + past_high, high - PATROL_ROOM_MARGIN)
            a = jnp.stack((x, y0), axis=-1)
            b = jnp.stack((x, y1), axis=-1)
            clear = jnp.min(segment_point_distance(a[:, None], b[:, None], avoid), axis=1) >= PATROL_CLEARANCE + radius_patrol
            # Length of wall that hides the pillar past each doorway edge
            cover = jnp.minimum(door_y - 0.5 * width - y0, y1 - door_y - 0.5 * width)
            use = valid & clear & (cover >= PATROL_MIN_COVER)
            if layout.floors is not None:
                # Keep the line on the doorway floor, clear of the stair
                floors = layout.floors
                pick = lambda field: jnp.take_along_axis(field, room[:, None], axis=1)[:, 0]
                depth = jnp.where(room == 1, 1.0, -1.0) * (x - pick(layout.door_line))
                use = use & (~pick(floors.two_floors) | (depth + radius_patrol + 0.2 <= pick(floors.split) - pick(floors.run)))
            length = jnp.maximum(y1 - y0, 1e-3)
            loop = jnp.stack((a, b, a), axis=1)
            if self.door_patrol_dense:
                sa, sb = self.patrol_speed_range, self.patrol_b_speed_range
                qa, qb = self.patrol_pause_range, self.patrol_b_pause_range
                speed = mix(sa[0] + (sa[1] - sa[0]) * u[:, 3], sb[0] + (sb[1] - sb[0]) * u[:, 3])
                pause = mix(qa[0] + (qa[1] - qa[0]) * u[:, 4], qb[0] + (qb[1] - qb[0]) * u[:, 4])
                start = u[:, 5] * 2.0 * length
            else:
                speed = (PATROL_SPEED_RANGE[0] + (PATROL_SPEED_RANGE[1] - PATROL_SPEED_RANGE[0]) * u[:, 3]) * jnp.where(u[:, 4] < 0.5, -1.0, 1.0)
                start = u[:, 5] * 2.0 * length

            def put(key_name, value):
                current = out[key_name]
                shape = (n,) + (1,) * (current.ndim - 2)
                out[key_name] = current.at[:, slot].set(jnp.where(use.reshape(shape), value, current[:, slot]))
            put(LOOP_KEY, loop)
            put(SPEED_KEY, speed)
            put(START_KEY, start)
            put(ACTIVE_KEY, jnp.ones((n,), dtype=bool))
            put(RADIUS_KEY, radius_world)
            put(BASE_KEY, jnp.zeros((n,)))
            put(HEIGHT_KEY, jnp.full((n,), PATROL_HEIGHT))
            put(FLOOR_KEY, jnp.zeros((n,), dtype=jnp.int32))
            if self.door_patrol_dense:
                put(PAUSE_KEY, pause)
                put(PAUSE_AT_KEY, jnp.clip(door_y - y0, 0.0, length))
        centre, velocity = self.along(out, self.time(out))
        return {**out, CENTRE_KEY: centre, VELOCITY_KEY: velocity}

    def initial_state(self, num_envs: int) -> Dict[str, jax.Array]:
        slots = self.slots
        zeros = jnp.zeros((num_envs, slots))
        return {LOOP_KEY: jnp.zeros((num_envs, slots, 3, 2)), SPEED_KEY: zeros, START_KEY: zeros,
                ACTIVE_KEY: jnp.zeros((num_envs, slots), dtype=bool), RADIUS_KEY: jnp.full((num_envs, slots), PARK_SIZE),
                BASE_KEY: jnp.full((num_envs, slots), PARK_Z), HEIGHT_KEY: jnp.full((num_envs, slots), 2.0 * PARK_SIZE),
                FLOOR_KEY: jnp.zeros((num_envs, slots), dtype=jnp.int32), CLOCK_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
                CENTRE_KEY: jnp.zeros((num_envs, slots, 2)), VELOCITY_KEY: jnp.zeros((num_envs, slots, 2)),
                **({PAUSE_KEY: zeros, PAUSE_AT_KEY: zeros} if self.door_patrol_dense else {})}

    def time(self, state: Mapping[str, jax.Array]) -> jax.Array:
        return state[CLOCK_KEY].astype(jnp.float32) * self.dt

    @staticmethod
    def along(state: Mapping[str, jax.Array], t: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Return the centre and the velocity of every pillar at time t [N]. Shapes [N, P, 2]."""
        loop = state[LOOP_KEY]
        following = jnp.roll(loop, -1, axis=2)
        edge = following - loop
        lengths = jnp.sqrt(jnp.sum(edge * edge, axis=-1))
        perimeter = jnp.maximum(jnp.sum(lengths, axis=-1), 1e-6)
        s = jnp.mod(state[START_KEY] + state[SPEED_KEY] * t[:, None], perimeter)
        speed = state[SPEED_KEY]
        if PAUSE_KEY in state:
            # Stop for PAUSE_KEY seconds at the arc length PAUSE_AT_KEY on each pass
            pause, at = state[PAUSE_KEY], state[PAUSE_AT_KEY]
            has = pause > 0.0
            v = jnp.maximum(jnp.abs(speed), 1e-6)
            half = lengths[..., 0]
            cycle = 2.0 * half / v + 2.0 * pause
            tau = jnp.mod(state[START_KEY] / v + t[:, None], jnp.maximum(cycle, 1e-6))
            t1 = at / v
            t2 = t1 + pause
            t3 = (2.0 * half - at) / v + pause
            t4 = t3 + pause
            s_pause = jnp.where(tau < t1, v * tau, jnp.where(tau < t2, at, jnp.where(tau < t3, v * (tau - pause),
                                jnp.where(tau < t4, 2.0 * half - at, v * (tau - 2.0 * pause)))))
            stopped = ((tau >= t1) & (tau < t2)) | ((tau >= t3) & (tau < t4))
            s = jnp.where(has, jnp.clip(s_pause, 0.0, perimeter - 1e-6), s)
            speed = jnp.where(has & stopped, 0.0, jnp.where(has, v, speed))
        c1 = lengths[..., 0]
        c2 = c1 + lengths[..., 1]
        segment = jnp.where(s < c1, 0, jnp.where(s < c2, 1, 2))
        offset = s - jnp.where(segment == 0, 0.0, jnp.where(segment == 1, c1, c2))
        length = jnp.take_along_axis(lengths, segment[..., None], axis=-1)[..., 0]
        corner = jnp.take_along_axis(loop, segment[..., None, None], axis=2)[:, :, 0]
        step = jnp.take_along_axis(edge, segment[..., None, None], axis=2)[:, :, 0]
        unit = step / jnp.maximum(length, 1e-6)[..., None]
        centre = corner + unit * jnp.minimum(offset, length)[..., None]
        velocity = unit * speed[..., None]
        active = state[ACTIVE_KEY][..., None]
        return jnp.where(active, centre, 0.0), jnp.where(active, velocity, 0.0)

    def advance(self, state: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
        state = {**state, CLOCK_KEY: state[CLOCK_KEY] + 1}
        centre, velocity = self.along(state, self.time(state))
        return {**state, CENTRE_KEY: centre, VELOCITY_KEY: velocity}

    def place(self, mjx_model: Any, data: Any, state: Mapping[str, jax.Array], sizes: bool = False) -> Tuple[Any, Any]:
        """Write the pillar positions into the model and the data, with sizes also their sizes."""
        num_envs = state[CLOCK_KEY].shape[0]
        centre = state[CENTRE_KEY]
        active = state[ACTIVE_KEY]
        half = 0.5 * state[HEIGHT_KEY]
        z = jnp.where(active, state[BASE_KEY] + half, PARK_Z)
        position = jnp.concatenate((jnp.where(active[..., None], centre, 0.0), z[..., None]), axis=-1)
        ids = self.geom_ids
        replace = {"geom_pos": _per_world(mjx_model.geom_pos, num_envs).at[:, ids].set(position)}
        if sizes:
            size = jnp.stack((state[RADIUS_KEY], half, jnp.zeros_like(half)), axis=-1)
            replace["geom_size"] = _per_world(mjx_model.geom_size, num_envs).at[:, ids].set(size)
            replace["geom_rbound"] = _per_world(mjx_model.geom_rbound, num_envs).at[:, ids].set(
                jnp.sqrt(state[RADIUS_KEY] * state[RADIUS_KEY] + half * half))
        mjx_model = mjx_model.tree_replace(replace)
        # MuJoCo Warp and the depth camera read the pose of a world geom from geom_xpos
        data = data.replace(geom_xpos=data.geom_xpos.at[:, ids].set(position))
        return mjx_model, data

    def read(self, mjx_model: Any, num_envs: int) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return centre [N, P, 2], radius, bottom and top [N, P] of the pillars in the model."""
        position = _per_world(mjx_model.geom_pos, num_envs)[:, self.geom_ids]
        size = _per_world(mjx_model.geom_size, num_envs)[:, self.geom_ids]
        return position[..., :2], size[..., 0], position[..., 2] - size[..., 1], position[..., 2] + size[..., 1]

    @staticmethod
    def from_internal_state(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
        extra = (PAUSE_KEY, PAUSE_AT_KEY) if PAUSE_KEY in internal_state else ()
        return {key: internal_state[key] for key in (*STATE_KEYS, *extra)}


def segment_point_distance(a: jax.Array, b: jax.Array, p: jax.Array) -> jax.Array:
    ab = b - a
    ap = p - a
    denominator = jnp.maximum(ab[..., 0] * ab[..., 0] + ab[..., 1] * ab[..., 1], 1e-12)
    t = jnp.clip((ap[..., 0] * ab[..., 0] + ap[..., 1] * ab[..., 1]) / denominator, 0.0, 1.0)
    dx = ap[..., 0] - t * ab[..., 0]
    dy = ap[..., 1] - t * ab[..., 1]
    return jnp.sqrt(dx * dx + dy * dy)


def _point_cylinder_distance(q: jax.Array, centre: jax.Array, radius: jax.Array, bottom: jax.Array, top: jax.Array) -> jax.Array:
    dx = q[..., 0] - centre[..., 0]
    dy = q[..., 1] - centre[..., 1]
    radial = jnp.maximum(jnp.sqrt(dx * dx + dy * dy) - radius, 0.0)
    vertical = jnp.maximum(jnp.maximum(bottom - q[..., 2], q[..., 2] - top), 0.0)
    return jnp.sqrt(radial * radial + vertical * vertical)


GOLDEN = 0.5 * (math.sqrt(5.0) - 1.0)
SEARCH_STEPS = 12


def segment_cylinder_distance(start: jax.Array, end: jax.Array, centre: jax.Array, radius: jax.Array, bottom: jax.Array,
                              top: jax.Array) -> jax.Array:
    """Return the distance from segments [..., 3] to solid vertical cylinders, 0 where they meet."""
    def at(t):
        return _point_cylinder_distance(start + t[..., None] * (end - start), centre, radius, bottom, top)

    shape = jnp.broadcast_shapes(start.shape[:-1], centre.shape[:-1], radius.shape)
    low = jnp.zeros(shape)
    high = jnp.ones(shape)
    # The distance is convex along the segment, so a golden-section search finds its minimum
    for _ in range(SEARCH_STEPS):
        left = high - GOLDEN * (high - low)
        right = low + GOLDEN * (high - low)
        closer_left = at(left) <= at(right)
        high = jnp.where(closer_left, right, high)
        low = jnp.where(closer_left, low, left)
    best = at(0.5 * (low + high))
    return jnp.minimum(best, jnp.minimum(at(jnp.zeros(shape)), at(jnp.ones(shape))))


def capsules_touch_cylinders(start: jax.Array, end: jax.Array, capsule_radius: jax.Array, centre: jax.Array, radius: jax.Array,
                             bottom: jax.Array, top: jax.Array, active: jax.Array) -> jax.Array:
    """Return True where a capsule is within its radius of an active cylinder. Shape [N].
    start, end: [N, G, 3], capsule_radius: [G], centre: [N, P, 2], the other inputs: [N, P]."""
    distance = segment_cylinder_distance(start[:, :, None, :], end[:, :, None, :], centre[:, None], radius[:, None],
                                         bottom[:, None], top[:, None])
    touching = (distance < capsule_radius[None, :, None]) & active[:, None, :]
    return jnp.any(touching, axis=(1, 2))


def box_touches_cylinders(box_centre: jax.Array, box_yaw: jax.Array, box_half: jax.Array, box_bottom: jax.Array,
                          box_top: jax.Array, centre: jax.Array, radius: jax.Array, bottom: jax.Array, top: jax.Array,
                          active: jax.Array) -> jax.Array:
    """Return True where the upright box overlaps an active cylinder. Shape [N].
    box_centre: [N, 2], box_yaw: [N], box_half: [2] or [N, 2], box_bottom, box_top: [N]."""
    cosine, sine = jnp.cos(box_yaw)[:, None], jnp.sin(box_yaw)[:, None]
    dx = centre[..., 0] - box_centre[:, None, 0]
    dy = centre[..., 1] - box_centre[:, None, 1]
    local_x = cosine * dx + sine * dy
    local_y = cosine * dy - sine * dx
    half = jnp.broadcast_to(jnp.asarray(box_half, dtype=centre.dtype), (box_centre.shape[0], 2))
    gap_x = jnp.maximum(jnp.abs(local_x) - half[:, None, 0], 0.0)
    gap_y = jnp.maximum(jnp.abs(local_y) - half[:, None, 1], 0.0)
    flat = gap_x * gap_x + gap_y * gap_y < radius * radius
    overlap = (box_bottom[:, None] < top) & (box_top[:, None] > bottom)
    return jnp.any(flat & overlap & active, axis=1)


def pillars_rel_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the pillars in the robot's yaw frame for the critic. Shape [N, P * OBS_PER_PILLAR]."""
    from forget_me_not.environments.jax.terminations import get_euler_xyz

    state = Pillars.from_internal_state(internal_state)
    centre, velocity = state[CENTRE_KEY], state[VELOCITY_KEY]
    yaw = get_euler_xyz(view.base_quat)[2]
    cosine, sine = jnp.cos(yaw)[:, None], jnp.sin(yaw)[:, None]
    d = centre - view.root_pos[:, None, :2]
    rel_x = cosine * d[..., 0] + sine * d[..., 1]
    rel_y = cosine * d[..., 1] - sine * d[..., 0]
    vel_x = cosine * velocity[..., 0] + sine * velocity[..., 1]
    vel_y = cosine * velocity[..., 1] - sine * velocity[..., 0]
    active = state[ACTIVE_KEY]
    top = state[BASE_KEY] + state[HEIGHT_KEY] - view.root_pos[:, None, 2]
    values = jnp.stack((rel_x, rel_y, vel_x, vel_y, state[RADIUS_KEY], top, active.astype(jnp.float32)), axis=-1)
    values = jnp.where(active[..., None], values, 0.0)
    return values.reshape(values.shape[0], -1)


TERMS = {"arena_pillars_rel_b": pillars_rel_b}
PRIVILEGED_TERMS = ("arena_pillars_rel_b",)
