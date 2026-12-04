from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax.arena import ArenaLayout, inside_margin
from forget_me_not.environments.jax.terrain import _per_world, write_box_geom_xpos, write_box_model

# The name holds "box" so that the camera noise puts the geoms in the boxes group
GEOM_NAME = "{terrain}_distractor_box_{index}"
SLOTS_PARAM = "arena_distractor_slots"
COUNT_MIN_PARAM = "arena_distractor_count_min"
COUNT_MAX_PARAM = "arena_distractor_count_max"
ROOM1_PARAM = "arena_distractor_room1_probability"
SEPARATION_PARAM = "arena_distractor_separation"
SPAWN_SEPARATION_PARAM = "arena_distractor_spawn_separation"
REACH_PARAM = "arena_distractor_reach"
TOUCH_ONLY_PARAM = "arena_distractor_touch_only"  # 1 = end the episode only on a touch


def with_touch_only(config: Any) -> Any:
    term = config.terrain.terrain_term
    terrain_config = {**dict(term.terrain_config or {}), TOUCH_ONLY_PARAM: 1.0}
    return dataclasses.replace(config, terrain=dataclasses.replace(config.terrain, terrain_term=dataclasses.replace(term, terrain_config=terrain_config)))
TARGET_SIZES_PARAM = "arena_distractor_target_sizes"

# State keys, [N, D, ...] for N environments and D distractor boxes
ACTIVE_KEY = "distractor_active"
CENTRE_KEY = "distractor_centre"
YAW_KEY = "distractor_yaw"
HALF_KEY = "distractor_half"
ROOM_KEY = "distractor_room"
UPPER_KEY = "distractor_upper"
STATE_KEYS = (ACTIVE_KEY, CENTRE_KEY, YAW_KEY, HALF_KEY, ROOM_KEY, UPPER_KEY)
TOLD_AT_KEY = "distractor_told_at"  # index of a distractor box, or TOLD_*
TOLD_TARGET, TOLD_NOWHERE = -1, -2
TAKEN_KEY = "distractor_taken"
PICK_RATE_KEY = "arena_target_pick_rate"
WRONG_RATE_KEY = "arena_wrong_pick_rate"
TOUCH_RATE_KEY = "arena_box_touch_rate"
RATE_KEYS = (PICK_RATE_KEY, WRONG_RATE_KEY, TOUCH_RATE_KEY)

PARK_Z = -5.0  # m, below the pit floor
PARK_HALF = 0.05
CANDIDATES = 64
OBS_PER_BOX = 8
TOLD_EVAL_MODES = ("as_trained", "hidden", "distractor")


def slots_of(config: Any) -> int:
    terrain_config = dict(getattr(config.terrain.terrain_term, "terrain_config", None) or {})
    return int(round(float(terrain_config.get(SLOTS_PARAM, 0.0))))


def is_distracted(config: Any) -> bool:
    return slots_of(config) > 0


@dataclasses.dataclass(frozen=True)
class Distractors:
    """Distractor boxes that look like the target box, with the ranges of their random draw."""

    geom_ids: np.ndarray
    count_range: Tuple[int, int]
    room1_probability: float
    separation: float  # m
    spawn_separation: float  # m
    half_size: Tuple[float, float, float]
    size_scale_range: Tuple[float, float] | None
    reach: float = 0.65  # m, the robot picks a box when its root is this close
    touch_only: bool = False
    target_sizes: bool = False

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel, carry_box: Any = None, pickup: Any = None) -> "Distractors | None":
        slots = slots_of(config)
        if slots <= 0:
            return None
        if (carry_box is None) == (pickup is None):
            raise ValueError("distractor boxes need exactly one target box (the command's carry_box or its pickup_box): they are drawn "
                             "from its family")
        cfg = config.terrain.terrain_term
        values = dict(cfg.terrain_config or {})
        ids = []
        for index in range(slots):
            name = GEOM_NAME.format(terrain=cfg.name, index=index)
            geom = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom < 0:
                raise ValueError(f"distractor geom '{name}' not in the model (is the scaffold TerrainArena with {SLOTS_PARAM}?)")
            if int(mj_model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                raise ValueError(f"distractor geom '{name}' is not a box")
            if int(mj_model.geom_contype[geom]) or int(mj_model.geom_conaffinity[geom]):
                raise ValueError(f"distractor geom '{name}' must not collide (contype / conaffinity 0): its touch is a termination")
            if int(mj_model.geom_bodyid[geom]) != 0:
                raise ValueError(f"distractor geom '{name}' must be a geom of the world body")
            ids.append(geom)
        count_range = (int(round(float(values.get(COUNT_MIN_PARAM, 0.0)))), int(round(float(values.get(COUNT_MAX_PARAM, slots)))))
        if not 0 <= count_range[0] <= count_range[1] <= slots:
            raise ValueError(f"the distractor count range must lie within [0, {slots}], got {count_range}")
        room1 = float(values.get(ROOM1_PARAM, 0.0))
        if not 0.0 <= room1 <= 1.0:
            raise ValueError(f"{ROOM1_PARAM} must be a probability, got {room1}")
        separation = float(values.get(SEPARATION_PARAM, 1.5))
        spawn_separation = float(values.get(SPAWN_SEPARATION_PARAM, separation))
        if carry_box is not None:
            reach, half, scale = float(carry_box.pickup_radius), carry_box.half_size, carry_box.size_scale_range
        else:
            from forget_me_not.environments.jax.pickup import base_half_of  # noqa: PLC0415

            reach, half, scale = float(values.get(REACH_PARAM, 0.65)), base_half_of(pickup), pickup.params.size_scale_range
        if separation < 2.0 * reach:
            raise ValueError(f"a separation of {separation} m lets two boxes' reach ({reach} m each) overlap")
        target_sizes = float(values.get(TARGET_SIZES_PARAM, 0.0)) > 0.5
        if target_sizes and pickup is None:
            raise ValueError(f"{TARGET_SIZES_PARAM}: the decoys take the real box's size draw (pickup)")
        return cls(geom_ids=np.asarray(ids, dtype=np.int64), count_range=count_range, room1_probability=room1, separation=separation,
                   spawn_separation=spawn_separation, half_size=tuple(float(v) for v in half), size_scale_range=scale, reach=reach,
                   touch_only=float(values.get(TOUCH_ONLY_PARAM, 0.0)) > 0.5, target_sizes=target_sizes)

    @property
    def slots(self) -> int:
        return int(self.geom_ids.shape[0])

    def initial_state(self, num_envs: int) -> Dict[str, jax.Array]:
        slots = self.slots
        return {
            ACTIVE_KEY: jnp.zeros((num_envs, slots), dtype=bool),
            CENTRE_KEY: jnp.zeros((num_envs, slots, 3)),
            YAW_KEY: jnp.zeros((num_envs, slots)),
            HALF_KEY: jnp.full((num_envs, slots, 3), PARK_HALF),
            ROOM_KEY: jnp.ones((num_envs, slots), dtype=jnp.int32),
            UPPER_KEY: jnp.zeros((num_envs, slots), dtype=bool),
            **{key: jnp.zeros(()) for key in RATE_KEYS},
        }

    def draw_sizes(self, key: jax.Array, num_envs: int) -> jax.Array:
        base = jnp.broadcast_to(jnp.asarray(self.half_size, dtype=jnp.float32), (num_envs, self.slots, 3))
        if self.size_scale_range is None:
            return base
        low, high = self.size_scale_range
        return base * jax.random.uniform(key, (num_envs, self.slots, 3), minval=low, maxval=high)

    def draw(self, key: jax.Array, spec: Any, layout: ArenaLayout, arena_state: Mapping[str, jax.Array], given: jax.Array,
             half: jax.Array | None = None) -> Dict[str, jax.Array]:
        """Return the distractor state of a new episode. No box where given is False."""
        from forget_me_not.environments.jax import arena_task

        num_envs = given.shape[0]
        slots = self.slots
        count_key, room_key, size_key, place_key = jax.random.split(key, 4)
        low, high = self.count_range
        count = jax.random.randint(count_key, (num_envs,), low, high + 1)
        count = jnp.where(given, count, 0)
        wanted = jnp.arange(slots)[None, :] < count[:, None]
        in_room2 = jax.random.uniform(room_key, (num_envs, slots)) >= self.room1_probability
        half = self.draw_sizes(size_key, num_envs) if half is None else half
        target = arena_state[arena_task.BOX_KEY][:, :2]
        spawn = arena_state[arena_task.SPAWN_KEY][:, :2]
        doors = arena_state[arena_task.DOORS_KEY]
        floors = layout.floors
        ends = arena_state.get(arena_task.STAIR_ENDS_KEY)

        def candidates(room: int, room_key: jax.Array):
            if spec.floors:
                points, accepted, upper = arena_task.floor_candidates(layout, room, room_key, spec.goal_margin, doors[:, room],
                                                                      spec.goal_door_distance, ends[:, room], spec.goal_stair_distance,
                                                                      spec.goal_ledge_margin, CANDIDATES)
                if getattr(layout, "topology", None) is not None:
                    from forget_me_not.environments.jax import arena_topology

                    accepted = accepted & (arena_topology.partition_clearance(layout.topology, room, points) >= spec.goal_margin)
                    back = arena_state[arena_task.DOORS_BACK_KEY][:, room]
                    d = points - back[:, None, :]
                    accepted = accepted & (jnp.sum(d * d, axis=-1) >= spec.goal_door_distance * spec.goal_door_distance)
                return points, accepted, upper
            points, accepted = room_candidates(layout, room, room_key, spec.goal_margin, doors[:, room], spec.goal_door_distance, CANDIDATES)
            return points, accepted, jnp.zeros_like(accepted)

        def far(points: jax.Array, point: jax.Array, distance: float) -> jax.Array:
            d = points - point[:, None, :]
            return jnp.sum(d * d, axis=-1) >= distance * distance

        centres, uppers, actives = [], [], []
        for slot in range(slots):
            key1, key2 = jax.random.split(jax.random.fold_in(place_key, slot))
            points1, accepted1, upper1 = candidates(0, key1)
            points2, accepted2, upper2 = candidates(1, key2)
            room2 = in_room2[:, slot]
            points = jnp.where(room2[:, None, None], points2, points1)
            accepted = jnp.where(room2[:, None], accepted2, accepted1)
            upper = jnp.where(room2[:, None], upper2, upper1)
            accepted = accepted & far(points, target, self.separation) & far(points, spawn, self.spawn_separation)
            for previous in range(slot):
                accepted = accepted & (~actives[previous][:, None] | far(points, centres[previous], self.separation))
            first = jnp.argmax(accepted, axis=1)
            centres.append(jnp.take_along_axis(points, first[:, None, None], axis=1)[:, 0])
            uppers.append(jnp.take_along_axis(upper, first[:, None], axis=1)[:, 0])
            actives.append(wanted[:, slot] & jnp.any(accepted, axis=1))
        centre_xy = jnp.stack(centres, axis=1)
        upper = jnp.stack(uppers, axis=1)
        active = jnp.stack(actives, axis=1)
        room = in_room2.astype(jnp.int32)
        # Yaw along the line from the stair top or the doorway to the box
        if spec.floors:
            top_end = ends[:, :, 1]
            origin_up = jnp.take_along_axis(top_end, room[..., None], axis=1)
            origin_door = jnp.take_along_axis(doors, room[..., None], axis=1)
            origin = jnp.where(upper[..., None], origin_up, origin_door)
            floor = jnp.take_along_axis(floors.height, room, axis=1)
            ground = jnp.where(upper, floor, 0.0)
        else:
            origin = jnp.take_along_axis(doors, room[..., None], axis=1)
            ground = jnp.zeros((num_envs, slots))
        approach = centre_xy - origin
        yaw = jnp.arctan2(approach[..., 1], approach[..., 0])
        z = ground + half[..., 2]
        centre = jnp.concatenate((centre_xy, z[..., None]), axis=-1)
        return {ACTIVE_KEY: active, CENTRE_KEY: centre, YAW_KEY: yaw, HALF_KEY: half, ROOM_KEY: room, UPPER_KEY: upper & active}

    def place(self, mjx_model: Any, data: Any, state: Mapping[str, jax.Array]) -> Tuple[Any, Any]:
        active = state[ACTIVE_KEY]
        num_envs = active.shape[0]
        position = jnp.where(active[..., None], state[CENTRE_KEY], jnp.asarray([0.0, 0.0, PARK_Z]))
        half = jnp.where(active[..., None], state[HALF_KEY], PARK_HALF)
        yaw = jnp.where(active, state[YAW_KEY], 0.0)
        ids = self.geom_ids
        mjx_model = write_box_model(mjx_model, ids, position, half)
        half_yaw = 0.5 * yaw
        zeros = jnp.zeros_like(half_yaw)
        quat = jnp.stack((jnp.cos(half_yaw), zeros, zeros, jnp.sin(half_yaw)), axis=-1)
        mjx_model = mjx_model.tree_replace({"geom_quat": _per_world(mjx_model.geom_quat, num_envs).at[:, ids].set(quat)})
        data = write_box_geom_xpos(data, ids, position)
        cosine, sine = jnp.cos(yaw), jnp.sin(yaw)
        ones = jnp.ones_like(yaw)
        matrix = jnp.stack((jnp.stack((cosine, -sine, zeros), axis=-1), jnp.stack((sine, cosine, zeros), axis=-1),
                            jnp.stack((zeros, zeros, ones), axis=-1)), axis=-2)
        data = data.replace(geom_xmat=data.geom_xmat.at[:, ids].set(matrix))
        return mjx_model, data

    @staticmethod
    def from_internal_state(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
        return {key: internal_state[key] for key in STATE_KEYS}

    @staticmethod
    def reached(state: Mapping[str, jax.Array], root_xy: jax.Array, radius: float) -> jax.Array:
        d = root_xy[:, None, :] - state[CENTRE_KEY][..., :2]
        return state[ACTIVE_KEY] & (jnp.sum(d * d, axis=-1) <= radius * radius)

    @staticmethod
    def wrong_pick(state: Mapping[str, jax.Array], root_xy: jax.Array, radius: float, attached: jax.Array, phase: jax.Array) -> jax.Array:
        """Return True where the robot with empty arms reaches a distractor box. Shape [N]."""
        return ~attached & (phase <= 1) & jnp.any(Distractors.reached(state, root_xy, radius), axis=1)


def room_candidates(layout: ArenaLayout, room: int, key: jax.Array, margin: float, avoid: jax.Array, avoid_radius: float,
                    candidates: int) -> Tuple[jax.Array, jax.Array]:
    """Return candidate points in a room, [N, C, 2], and whether each is accepted, [N, C]."""
    num_envs = layout.vertices.shape[0]
    low, high = layout.lower[:, room], layout.upper[:, room]
    draws = jax.random.uniform(key, (num_envs, candidates, 2))
    points = low[:, None, :] + draws * (high - low)[:, None, :]
    accepted = inside_margin(layout, room, points, margin)
    d = points - avoid[:, None, :]
    return points, accepted & (jnp.sum(d * d, axis=-1) >= avoid_radius * avoid_radius)


def _point_box_distance(q: jax.Array, centre: jax.Array, cosine: jax.Array, sine: jax.Array, half: jax.Array) -> jax.Array:
    """Return the distance from points [..., 3] to solid boxes turned about z, 0 inside."""
    dx = q[..., 0] - centre[..., 0]
    dy = q[..., 1] - centre[..., 1]
    local_x = cosine * dx + sine * dy
    local_y = cosine * dy - sine * dx
    ex = jnp.maximum(jnp.abs(local_x) - half[..., 0], 0.0)
    ey = jnp.maximum(jnp.abs(local_y) - half[..., 1], 0.0)
    ez = jnp.maximum(jnp.abs(q[..., 2] - centre[..., 2]) - half[..., 2], 0.0)
    return jnp.sqrt(ex * ex + ey * ey + ez * ez)


GOLDEN = 0.5 * (math.sqrt(5.0) - 1.0)
SEARCH_STEPS = 12


def segment_box_distance(start: jax.Array, end: jax.Array, centre: jax.Array, cosine: jax.Array, sine: jax.Array,
                         half: jax.Array) -> jax.Array:
    def at(t):
        return _point_box_distance(start + t[..., None] * (end - start), centre, cosine, sine, half)

    shape = jnp.broadcast_shapes(start.shape[:-1], centre.shape[:-1], cosine.shape)
    low = jnp.zeros(shape)
    high = jnp.ones(shape)
    # Golden-section search, the distance is convex along the segment
    for _ in range(SEARCH_STEPS):
        left = high - GOLDEN * (high - low)
        right = low + GOLDEN * (high - low)
        closer_left = at(left) <= at(right)
        high = jnp.where(closer_left, right, high)
        low = jnp.where(closer_left, low, left)
    best = at(0.5 * (low + high))
    return jnp.minimum(best, jnp.minimum(at(jnp.zeros(shape)), at(jnp.ones(shape))))


def capsules_touch_boxes(start: jax.Array, end: jax.Array, capsule_radius: jax.Array, state: Mapping[str, jax.Array]) -> jax.Array:
    """Return True where a capsule of the robot touches an active box. start, end: [N, G, 3]."""
    centre = state[CENTRE_KEY][:, None]
    yaw = state[YAW_KEY][:, None]
    distance = segment_box_distance(start[:, :, None, :], end[:, :, None, :], centre, jnp.cos(yaw), jnp.sin(yaw), state[HALF_KEY][:, None])
    touching = distance < jnp.asarray(capsule_radius)[None, :, None]
    return jnp.any(touching & state[ACTIVE_KEY][:, None, :], axis=(1, 2))


def capsules_clearance(start: jax.Array, end: jax.Array, capsule_radius: jax.Array, state: Mapping[str, jax.Array]) -> jax.Array:
    """Return the least clearance of the capsules from an active box (m), inf without a box."""
    centre = state[CENTRE_KEY][:, None]
    yaw = state[YAW_KEY][:, None]
    distance = segment_box_distance(start[:, :, None, :], end[:, :, None, :], centre, jnp.cos(yaw), jnp.sin(yaw), state[HALF_KEY][:, None])
    clearance = distance - jnp.asarray(capsule_radius)[None, :, None]
    return jnp.min(jnp.where(state[ACTIVE_KEY][:, None, :], clearance, jnp.inf), axis=(1, 2))


def footprint_touches_distractors(footprint: Any, state: Mapping[str, jax.Array]) -> jax.Array:
    from forget_me_not.environments.jax.body_touch import footprint_touches_boxes

    centre, half = state[CENTRE_KEY], state[HALF_KEY]
    plan = footprint_touches_boxes(footprint, centre, half, state[YAW_KEY])
    height = (footprint.z_low[:, None] < centre[..., 2] + half[..., 2]) & (footprint.z_high[:, None] > centre[..., 2] - half[..., 2])
    return jnp.any(plan & height & state[ACTIVE_KEY], axis=1)


def distractors_rel_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return each distractor box's pose and size in the robot's frame, [N, D * OBS_PER_BOX]."""
    from forget_me_not.environments.jax.terminations import get_euler_xyz

    active = internal_state[ACTIVE_KEY]
    robot_yaw = get_euler_xyz(view.base_quat)[2]
    cosine, sine = jnp.cos(robot_yaw)[:, None], jnp.sin(robot_yaw)[:, None]
    d = internal_state[CENTRE_KEY][..., :2] - view.root_pos[:, None, :2]
    rel_x = cosine * d[..., 0] + sine * d[..., 1]
    rel_y = cosine * d[..., 1] - sine * d[..., 0]
    relative_yaw = internal_state[YAW_KEY] - robot_yaw[:, None]
    half = internal_state[HALF_KEY]
    # Position in units of 5 m, half sizes in units of 0.2 m
    features = jnp.stack((0.2 * rel_x, 0.2 * rel_y, jnp.cos(relative_yaw), jnp.sin(relative_yaw), 5.0 * half[..., 0], 5.0 * half[..., 1],
                          5.0 * half[..., 2], jnp.ones_like(rel_x)), axis=-1)
    features = jnp.where(active[..., None], features, 0.0)
    return features.reshape(features.shape[0], -1)


TERMS = {"arena_distractors_rel_b": distractors_rel_b}
PRIVILEGED_TERMS = ("arena_distractors_rel_b",)


def log_terms(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    active = internal_state[ACTIVE_KEY]
    in_room2 = active & (internal_state[ROOM_KEY] == 1)
    terms = {"distractor_count": jnp.mean(jnp.sum(active, axis=1).astype(jnp.float32)),
             "distractor_room2_count": jnp.mean(jnp.sum(in_room2, axis=1).astype(jnp.float32))}
    terms.update({key: internal_state[key] for key in RATE_KEYS})
    return terms


def update_rates(internal_state: Mapping[str, Any], done: jax.Array, episode_length: jax.Array, attached: jax.Array,
                 wrong: jax.Array, touched: jax.Array, episodes: float) -> Dict[str, jax.Array]:
    completed = done & (episode_length > 0)
    count = jnp.sum(completed)
    weight = jnp.where(count > 0, jnp.minimum(count / episodes, 1.0), 0.0)
    out = {}
    for key, event in ((PICK_RATE_KEY, attached), (WRONG_RATE_KEY, wrong), (TOUCH_RATE_KEY, touched)):
        share = jnp.sum(jnp.where(completed, event.astype(jnp.float32), 0.0)) / jnp.maximum(count, 1)
        out[key] = internal_state[key] + weight * (share - internal_state[key])
    return out
