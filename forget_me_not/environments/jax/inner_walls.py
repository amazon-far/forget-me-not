from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

SLOTS_KEY = "arena_inner_walls"
LENGTH_MIN_KEY = "arena_inner_wall_length_min"
LENGTH_MAX_KEY = "arena_inner_wall_length_max"
CLEAR_ROUTE_KEY = "arena_inner_wall_clear_route"
CLEAR_WALL_KEY = "arena_inner_wall_clear_wall"
CLEAR_POINT_KEY = "arena_inner_wall_clear_point"
CANDIDATES = 64
SEGMENT_KEY = "inner_wall_segment"  # [num_envs, walls, 2, 2], start and end point (x, y)
ACTIVE_KEY = "inner_wall_active"
FAR = 1.0e3  # position of an unused wall (m)


def inner_wall_slots(config: Any) -> int:
    terrain_config = dict(getattr(config.terrain.terrain_term, "terrain_config", None) or {})
    return int(round(float(terrain_config.get(SLOTS_KEY, 0.0))))


def segment_point_distance(a: jax.Array, b: jax.Array, p: jax.Array) -> jax.Array:
    ab = b - a
    ap = p - a
    denominator = jnp.maximum(ab[..., 0] * ab[..., 0] + ab[..., 1] * ab[..., 1], 1e-12)
    t = jnp.clip((ap[..., 0] * ab[..., 0] + ap[..., 1] * ab[..., 1]) / denominator, 0.0, 1.0)
    dx = ap[..., 0] - t * ab[..., 0]
    dy = ap[..., 1] - t * ab[..., 1]
    return jnp.sqrt(dx * dx + dy * dy)


def segment_distance(a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array) -> jax.Array:
    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    crossing = (orient(a, b, c) * orient(a, b, d) < 0.0) & (orient(c, d, a) * orient(c, d, b) < 0.0)
    nearest = jnp.minimum(jnp.minimum(segment_point_distance(a, b, c), segment_point_distance(a, b, d)),
                          jnp.minimum(segment_point_distance(c, d, a), segment_point_distance(c, d, b)))
    return jnp.where(crossing, 0.0, nearest)


@dataclasses.dataclass(frozen=True)
class InnerWalls:
    """Free-standing walls inside the rooms, drawn again at each episode reset."""

    slots: int
    length_range: Tuple[float, float]
    clear_route: float
    clear_wall: float
    clear_point: float
    height: float
    thickness: float
    pit_depth: float
    geom_ids: np.ndarray

    @classmethod
    def from_config(cls, config: Any, terrain: Any) -> "InnerWalls | None":
        slots = inner_wall_slots(config)
        if slots <= 0:
            return None
        from forget_me_not.environments.jax.terrain import PIT_DEPTH

        terrain_config = dict(config.terrain.terrain_term.terrain_config or {})

        def get(key: str, default: float) -> float:
            return float(terrain_config.get(key, default))

        length = (get(LENGTH_MIN_KEY, 1.2), get(LENGTH_MAX_KEY, 3.0))
        if not 0.0 < length[0] <= length[1]:
            raise ValueError(f"{LENGTH_MIN_KEY} / {LENGTH_MAX_KEY} must be positive and ordered, got {length}")
        walls = np.asarray(terrain.wall_ids)
        if walls.shape[0] < slots:
            raise ValueError(f"{SLOTS_KEY} = {slots} needs the arena's wall block to hold the slots")
        return cls(slots=slots, length_range=length, clear_route=get(CLEAR_ROUTE_KEY, 1.2), clear_wall=get(CLEAR_WALL_KEY, 1.0),
                   clear_point=get(CLEAR_POINT_KEY, 1.2), height=float(terrain.wall_height), thickness=float(terrain.wall_thickness),
                   pit_depth=float(PIT_DEPTH), geom_ids=walls[-slots:])

    def initial_state(self, num_envs: int) -> Dict[str, jax.Array]:
        return {SEGMENT_KEY: jnp.full((num_envs, self.slots, 2, 2), FAR), ACTIVE_KEY: jnp.zeros((num_envs, self.slots), dtype=bool)}

    @staticmethod
    def route_points(internal_state: Mapping[str, Any]) -> jax.Array:
        """Return the corner points of the route to the goal and back. Shape [num_envs, 13, 2]."""
        from forget_me_not.environments.jax import arena_task

        spawn = internal_state[arena_task.SPAWN_KEY][:, :2]
        goal = internal_state[arena_task.GOAL_KEY][:, :2]
        out = internal_state[arena_task.DOORS_KEY]
        back = internal_state[arena_task.DOORS_BACK_KEY]
        via = internal_state[arena_task.ROUTE_VIA_KEY]  # [num_envs, room, point, xy]
        needed = internal_state[arena_task.VIA_NEEDED_KEY]
        v1a = jnp.where(needed[:, 0:1], via[:, 0, 1], out[:, 0])
        v1b = jnp.where(needed[:, 0:1], via[:, 0, 0], out[:, 0])
        v2a = jnp.where(needed[:, 1:2], via[:, 1, 0], out[:, 1])
        v2b = jnp.where(needed[:, 1:2], via[:, 1, 1], out[:, 1])
        return jnp.stack((spawn, v1a, v1b, out[:, 0], out[:, 1], v2a, v2b, goal, v2b, v2a, back[:, 1], back[:, 0], spawn), axis=1)

    def draw(self, key: jax.Array, level: jax.Array, layout: Any, internal_state: Mapping[str, Any],
             points: jax.Array) -> Dict[str, jax.Array]:
        """Draw the walls of one episode. points [num_envs, Q, 2] must stay clear of every wall."""
        from forget_me_not.environments.jax import arena_topology
        from forget_me_not.environments.jax.arena import inside_margin

        num_envs = level.shape[0]
        huge = layout.topology.layout_class == arena_topology.LAYOUT_HUGE
        route = self.route_points(internal_state)
        r0, r1 = route[:, :-1], route[:, 1:]
        count = jnp.ceil(self.slots * (0.4 + 0.6 * jnp.clip(level, 0.0, 1.0)))
        floors = layout.floors
        accepted = jnp.full((num_envs, 0, 2, 2), FAR)
        segments, actives = [], []
        for slot in range(self.slots):
            k = jax.random.fold_in(key, slot)
            u = jax.random.uniform(k, (num_envs, CANDIDATES, 5))
            room_low = jnp.where((u[..., 4] < 0.5)[..., None], layout.lower[:, None, 0], layout.lower[:, None, 1])
            room_high = jnp.where((u[..., 4] < 0.5)[..., None], layout.upper[:, None, 0], layout.upper[:, None, 1])
            centre = room_low + u[..., 0:2] * (room_high - room_low)
            half = 0.5 * (self.length_range[0] + (self.length_range[1] - self.length_range[0]) * u[..., 2])
            along_x = u[..., 3] < 0.5
            direction = jnp.stack((jnp.where(along_x, 1.0, 0.0), jnp.where(along_x, 0.0, 1.0)), axis=-1)
            a = centre - half[..., None] * direction
            b = centre + half[..., None] * direction
            ends = jnp.stack((a, centre, b), axis=2)
            flat = ends.reshape(num_envs, CANDIDATES * 3, 2)
            inside = [inside_margin(layout, room, flat, self.clear_wall).reshape(num_envs, CANDIDATES, 3) for room in (0, 1)]
            # Keep a wall inside one room so that none crosses a doorway line
            in_room = jnp.all(inside[0], axis=-1) | jnp.all(inside[1], axis=-1)
            if floors is not None:
                # Keep walls off the stair and the raised floor of a two-floor room
                from forget_me_not.environments.jax.arena import ROOM_SIGNS

                for room in (0, 1):
                    depth = ROOM_SIGNS[room] * (ends[..., 0] - layout.door_line[:, room][:, None, None])
                    start = (floors.split[:, room] - floors.run[:, room] - self.clear_wall)[:, None, None]
                    on_upper = jnp.any(inside[room] & (depth > start), axis=-1) & floors.two_floors[:, room][:, None]
                    in_room = in_room & ~on_upper
            route_clear = jnp.min(segment_distance(a[:, :, None], b[:, :, None], r0[:, None], r1[:, None]), axis=-1) >= self.clear_route
            point_clear = jnp.min(segment_point_distance(a[:, :, None], b[:, :, None], points[:, None]), axis=-1) >= self.clear_point
            if accepted.shape[1]:
                wall_clear = jnp.min(segment_distance(a[:, :, None], b[:, :, None], accepted[:, None, :, 0], accepted[:, None, :, 1]),
                                     axis=-1) >= self.clear_wall
            else:
                wall_clear = jnp.ones((num_envs, CANDIDATES), dtype=bool)
            valid = in_room & route_clear & point_clear & wall_clear
            first = jnp.argmax(valid, axis=1)
            found = jnp.any(valid, axis=1)
            active = huge & found & (slot < count)
            segment = jnp.stack((jnp.take_along_axis(a, first[:, None, None], axis=1)[:, 0],
                                 jnp.take_along_axis(b, first[:, None, None], axis=1)[:, 0]), axis=1)
            segment = jnp.where(active[:, None, None], segment, FAR)
            segments.append(segment)
            actives.append(active)
            accepted = jnp.concatenate((accepted, segment[:, None]), axis=1)
        return {SEGMENT_KEY: jnp.stack(segments, axis=1), ACTIVE_KEY: jnp.stack(actives, axis=1)}

    def boxes(self, state: Mapping[str, jax.Array]) -> Tuple[jax.Array, jax.Array, jax.Array]:
        from forget_me_not.environments.jax.arena import PARK_HALF, PARK_Z

        segment, active = state[SEGMENT_KEY], state[ACTIVE_KEY]
        a, b = segment[:, :, 0], segment[:, :, 1]
        dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
        length = jnp.sqrt(dx * dx + dy * dy)
        z_centre, z_half = 0.5 * (self.height - self.pit_depth), 0.5 * (self.height + self.pit_depth)
        centre = jnp.stack((0.5 * (a[..., 0] + b[..., 0]), 0.5 * (a[..., 1] + b[..., 1]), jnp.full(length.shape, z_centre)), axis=-1)
        half = jnp.stack((0.5 * length + 0.5 * self.thickness, jnp.full(length.shape, 0.5 * self.thickness), jnp.full(length.shape, z_half)), axis=-1)
        yaw = jnp.arctan2(dy, dx)
        parked = jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), centre.shape)
        centre = jnp.where(active[..., None], centre, parked)
        half = jnp.where(active[..., None], half, PARK_HALF)
        yaw = jnp.where(active, yaw, 0.0)
        return centre, half, yaw

    def place(self, mjx_model: Any, data: Any, state: Mapping[str, jax.Array]) -> Tuple[Any, Any]:
        from forget_me_not.environments.jax.arena import yaw_matrix, yaw_quat_wxyz
        from forget_me_not.environments.jax.terrain import _per_world

        centre, half, yaw = self.boxes(state)
        num_envs = centre.shape[0]
        ids = self.geom_ids
        mjx_model = mjx_model.tree_replace({
            "geom_pos": _per_world(mjx_model.geom_pos, num_envs).at[:, ids].set(centre),
            "geom_size": _per_world(mjx_model.geom_size, num_envs).at[:, ids].set(half),
            "geom_quat": _per_world(mjx_model.geom_quat, num_envs).at[:, ids].set(yaw_quat_wxyz(yaw)),
        })
        data = data.replace(geom_xpos=data.geom_xpos.at[:, ids].set(centre), geom_xmat=data.geom_xmat.at[:, ids].set(yaw_matrix(yaw)))
        return mjx_model, data

    def keepout_disks(self, state: Mapping[str, jax.Array], radius: float) -> jax.Array:
        """Return disks (x, y, radius) along each wall. Shape [num_envs, 5 * walls, 3]."""
        segment, active = state[SEGMENT_KEY], state[ACTIVE_KEY]
        disks = []
        for share in (0.0, 0.25, 0.5, 0.75, 1.0):
            point = segment[:, :, 0] + share * (segment[:, :, 1] - segment[:, :, 0])
            disks.append(jnp.concatenate((point, jnp.where(active, radius, 0.0)[..., None]), axis=-1))
        return jnp.concatenate(disks, axis=1)
