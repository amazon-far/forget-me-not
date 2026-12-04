"""Arena task: start in room 1, walk to the goal in room 2, wait, turn and come back."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from forget_me_not.environments.jax import commands as commands_module
from forget_me_not.environments.jax.arena import ROOM_SIGNS, ArenaLayout, inside_margin, sample_in_room, segment_hits_rectangle
from forget_me_not.environments.jax.terminations import get_euler_xyz, wrap_to_pi

# Keys of internal_state

STAGE_KEY = "arena_stage"
TURNED_KEY = "arena_turned"
TURN_SIGN_KEY = "arena_turn_sign"
SPAWN_KEY = "arena_spawn"  # [N, 3] x, y, yaw
GOAL_KEY = "arena_goal"  # [N, 2] end of the way out
BOX_KEY = "arena_box"  # [N, 3] x, y, approach heading
DOORS_KEY = "arena_doors"
DOOR_LINE_KEY = "arena_door_line"  # [N, 2] x of each doorway's inner face
DOOR_Y_KEY = "arena_door_y"
GOAL_START_KEY = "arena_goal_start_b"
HOME_RATE_KEY = "arena_home_rate"
DOORWAY_RATE_KEY = "arena_doorway_rate"
WALL_TOUCH_RATE_KEY = "arena_wall_touch_rate"
RATE_KEYS = (HOME_RATE_KEY, DOORWAY_RATE_KEY, WALL_TOUCH_RATE_KEY)
TURNING_KEY = "arena_turning"
HOME_STEPS_KEY = "arena_home_steps"
# Told goal [N, 5]: given flag, distance, cos b, sin b, radius of a disk that holds the box
GOAL_TOLD_KEY = "arena_goal_told"
GOAL_TOLD_WIDTH = 5

STATE_KEYS: Tuple[str, ...] = (STAGE_KEY, TURNED_KEY, TURN_SIGN_KEY, SPAWN_KEY, GOAL_KEY, BOX_KEY, DOORS_KEY, DOOR_LINE_KEY,
                               DOOR_Y_KEY, GOAL_START_KEY, TURNING_KEY, HOME_STEPS_KEY)

VIA_KEY = "arena_via"  # [N] int32, 0 / 1 via points, 2 target
TWO_FLOORS_KEY = "arena_two_floors"
LEDGE_KEY = "arena_ledge_x"
FOOT_KEY = "arena_stair_foot_x"
STAIR_Y_KEY = "arena_stair_y"
STAIR_HALF_KEY = "arena_stair_half_width"
FLOOR_HEIGHT_KEY = "arena_floor_height"
STAIR_ENDS_KEY = "arena_stair_ends"  # [N, 2, 2, 2] bottom end, then top end
SPAWN_UPPER_KEY = "arena_spawn_upper"
GOAL_UPPER_KEY = "arena_goal_upper"
FLOOR_STATE_KEYS: Tuple[str, ...] = (VIA_KEY, TWO_FLOORS_KEY, LEDGE_KEY, FOOT_KEY, STAIR_Y_KEY, STAIR_HALF_KEY, FLOOR_HEIGHT_KEY,
                                     STAIR_ENDS_KEY, SPAWN_UPPER_KEY, GOAL_UPPER_KEY)
NUM_VIA = 3

DOORS_BACK_KEY = "arena_doors_back"
DOOR_Y_BACK_KEY = "arena_door_y_back"
OUT_STONES_KEY = "arena_out_stones"
BACK_STONES_KEY = "arena_back_stones"
ROUTE_VIA_KEY = "arena_route_via"  # [N, 2, 2, 2] via points, into the room
VIA_NEEDED_KEY = "arena_via_needed"
PART_KIND_KEY = "arena_part_kind"
LINK_KEY = "arena_link"
LAYOUT_KEY = "arena_layout_class"
TOPOLOGY_STATE_KEYS: Tuple[str, ...] = (DOORS_BACK_KEY, DOOR_Y_BACK_KEY, OUT_STONES_KEY, BACK_STONES_KEY, ROUTE_VIA_KEY, VIA_NEEDED_KEY,
                                        PART_KIND_KEY, LINK_KEY, LAYOUT_KEY)
PARTITION_APPROACH = 0.8  # m
PARTITION_SIDE = 0.8  # m
PARTITION_BAND = 0.3  # m
LANE_BAND = 0.3  # m

TO_DOOR1, CORRIDOR_OUT, TO_GOAL, WAIT, TO_DOOR2, CORRIDOR_BACK, HOME, DONE = range(8)
NUM_STAGES = 8
INSIDE = 0.2  # m past a doorway wall's inner face


def curriculum_phase(stage: jax.Array, success_at_home: bool = False) -> jax.Array:
    """Return the phase that the curriculum reads, where 3 is the success."""
    if success_at_home:
        return phase_of(stage)
    return jnp.where(stage >= HOME, 3, phase_of(stage))


def success_stage(spec: "ArenaSpec") -> int:
    return DONE if spec.success_at_home else HOME


def success_end(spec: "ArenaSpec", internal_state: Mapping[str, Any]) -> jax.Array:
    home = internal_state[STAGE_KEY] == success_stage(spec)
    if spec.end_at_success_steps <= 0:
        return home
    return home & (internal_state[HOME_STEPS_KEY] >= spec.end_at_success_steps)


def phase_of(stage: jax.Array) -> jax.Array:
    """Return the command phase of each stage: 0 out, 1 wait, 2 back, 3 finished."""
    return jnp.where(stage <= TO_GOAL, 0, jnp.where(stage == WAIT, 1, jnp.where(stage == DONE, 3, 2))).astype(jnp.int32)


@dataclasses.dataclass(frozen=True)
class ArenaSpec:
    goal_tolerance: float
    heading_gain: float
    max_linear_velocity: float
    max_yaw_velocity: float
    wait_steps: int
    wait_steps_max: int | None
    waypoint_lookahead: float
    turn_tolerance: float = 0.2
    door_approach: float = 0.8
    pass_radius: float = 0.4
    door_band: float = 0.6
    spawn_margin: float = 0.6
    spawn_door_distance: float = 1.0
    goal_margin: float = 0.7
    goal_door_distance: float = 1.5
    pickup_offset: float = 0.45
    home_tolerance: float = 0.3
    home_rate_episodes: float = 1000.0
    success_at_home: bool = False  # else back through room 1's doorway
    end_at_success: bool = False
    end_at_success_steps: int = 0
    enter_at_approach: bool = False
    floors: bool = False
    stair_approach: float = 0.8
    spawn_ledge_margin: float = 0.6
    goal_ledge_margin: float = 0.9
    spawn_stair_distance: float = 1.0
    goal_stair_distance: float = 1.2
    told_polar: bool = False
    goal_area_radius_max: float = 0.0  # m, radius drawn in U[0, max]
    goal_none_probability: float = 0.0
    topology: bool = False
    told_ramp_m: float = 0.0  # m, 0 = off
    told_stop_speed: float = 0.1  # m/s


def arena_spec(config: Any, dt: float) -> ArenaSpec:
    """Return the ArenaSpec from the command term's params, each field from its arena_<name> key."""
    base = commands_module.command_spec(config, dt)
    params = config.command.setup_terms["locomotion_command"].params or {}
    if base.waypoint_lookahead is None:
        raise ValueError("the arena pursues the stones on the corridor legs: set command waypoint_lookahead")
    if base.backward_start_probability is not None:
        raise ValueError("the arena has no backward start (its goal_start_b would mean something else): drop backward_start_probability")
    fields = {field.name: field.default for field in dataclasses.fields(ArenaSpec) if field.default is not dataclasses.MISSING}
    own = {name: (bool(params[f"arena_{name}"]) if isinstance(default, bool) else float(params[f"arena_{name}"]))
           for name, default in fields.items() if f"arena_{name}" in params and name != "end_at_success_steps"}
    if own.get("end_at_success") and not own.get("success_at_home", False):
        raise ValueError("arena_end_at_success ends the episode at the doorway without arena_success_at_home: the walk home "
                         "would never happen")
    stand_s = float(params.get("arena_end_at_success_seconds") or 0.0)
    if stand_s < 0.0 or (stand_s > 0.0 and not own.get("end_at_success", False)):
        raise ValueError(f"arena_end_at_success_seconds {stand_s} is the stand before arena_end_at_success's truncation: set "
                         "arena_end_at_success, and a stand of 0 s or more")
    own["end_at_success_steps"] = int(round(stand_s / dt))
    if own.get("told_ramp_m", 0.0) < 0.0 or (own.get("told_ramp_m", 0.0) > 0.0
                                              and not 0.0 <= own.get("told_stop_speed", 0.1) < base.max_linear_velocity):
        raise ValueError(f"arena_told_ramp_m must be >= 0, and arena_told_stop_speed in [0, max_linear_velocity {base.max_linear_velocity})")
    own.pop("floors", None)
    own.pop("topology", None)
    floors = bool(getattr(config.terrain.terrain_term, "arena_two_floors", False))
    from forget_me_not.environments.jax import arena_topology

    topology = arena_topology.TopologySpec.from_config(config) is not None
    if topology and not floors:
        raise ValueError("arena_topology keeps the rooms' second floors (its via points ride on theirs): set arena_two_floors")
    return ArenaSpec(
        goal_tolerance=base.goal_tolerance, heading_gain=base.heading_gain, max_linear_velocity=base.max_linear_velocity,
        max_yaw_velocity=base.max_yaw_velocity, wait_steps=base.wait_steps, wait_steps_max=base.wait_steps_max,
        waypoint_lookahead=float(base.waypoint_lookahead), floors=floors, topology=topology, **own,
    )


def _norm(vec: jax.Array) -> jax.Array:
    return jnp.sqrt(jnp.sum(vec * vec, axis=-1))


def yaw_frame(vec: jax.Array, yaw: jax.Array) -> jax.Array:
    """Return the world vectors vec [N, 2] in the yaw frame, x forward and y left."""
    cosine, sine = jnp.cos(yaw), jnp.sin(yaw)
    return jnp.stack((cosine * vec[:, 0] + sine * vec[:, 1], cosine * vec[:, 1] - sine * vec[:, 0]), axis=-1)


def _yaw(root_quat: jax.Array) -> jax.Array:
    return get_euler_xyz(root_quat)[2]


def corridor_pursuit(stone_columns: jax.Array, position: jax.Array, forward: jax.Array, lookahead: float, fallback: jax.Array,
                     far_limit: jax.Array | None = None) -> jax.Array:
    """Return the nearest column at least lookahead ahead, else fallback. Shape [N, 2]."""
    along = (stone_columns[:, :, 0] - position[:, None, 0]) * jnp.where(forward, 1.0, -1.0)[:, None]
    distance = _norm(stone_columns - position[:, None, :])
    candidate = (along > 0.0) & (distance >= lookahead)
    if far_limit is not None:
        candidate = candidate & (stone_columns[:, :, 0] <= far_limit[:, None])
    index = jnp.argmin(jnp.where(candidate, along, jnp.inf), axis=1)
    target = jnp.take_along_axis(stone_columns, index[:, None, None], axis=1)[:, 0]
    return jnp.where(jnp.any(candidate, axis=1)[:, None], target, fallback)


def _targets(state: Mapping[str, jax.Array], stage: jax.Array, position: jax.Array, stone_columns: jax.Array,
             lookahead: float, corridor_only: bool = False) -> Tuple[jax.Array, jax.Array]:
    doors, goal, spawn = state[DOORS_KEY], state[GOAL_KEY], state[SPAWN_KEY][:, :2]
    door1, door2 = doors[:, 0], doors[:, 1]
    back = state[DOORS_BACK_KEY] if DOORS_BACK_KEY in state else doors
    on_corridor = (stage == CORRIDOR_OUT) | (stage == CORRIDOR_BACK)
    leg = jnp.select(
        [(stage == TO_DOOR1)[:, None], (stage == CORRIDOR_OUT)[:, None], (stage <= WAIT)[:, None], (stage == TO_DOOR2)[:, None],
         (stage == CORRIDOR_BACK)[:, None]],
        [door1, door2, goal, back[:, 1], back[:, 0]], spawn)
    if VIA_KEY in state:
        leg = _via_leg(state, stage, state[VIA_KEY], leg)
    far_limit = state[DOOR_LINE_KEY][:, 1] + 0.1 if corridor_only else None
    stones = corridor_pursuit(stone_columns, position, stage == CORRIDOR_OUT, lookahead, leg, far_limit)
    if OUT_STONES_KEY in state:
        use_stones = jnp.where(stage == CORRIDOR_OUT, state[OUT_STONES_KEY], state[BACK_STONES_KEY])
        direction = jnp.where(stage == CORRIDOR_OUT, 1.0, -1.0)
        ahead_x = position[:, 0] + direction * lookahead
        beyond = direction * (ahead_x - leg[:, 0]) >= 0.0
        lane = jnp.where(beyond[:, None], leg, jnp.stack((ahead_x, leg[:, 1]), axis=-1))
        stones = jnp.where(use_stones[:, None], stones, lane)
    return leg, jnp.where(on_corridor[:, None], stones, leg)


def _room_leg(stage: jax.Array) -> jax.Array:
    return (stage == TO_DOOR1) | (stage == TO_GOAL) | (stage == TO_DOOR2) | (stage == HOME)


def _via_leg(state: Mapping[str, jax.Array], stage: jax.Array, via: jax.Array, leg: jax.Array) -> jax.Array:
    ends = state[ROUTE_VIA_KEY] if ROUTE_VIA_KEY in state else state[STAIR_ENDS_KEY]
    bottom1, top1, bottom2, top2 = ends[:, 0, 0], ends[:, 0, 1], ends[:, 1, 0], ends[:, 1, 1]
    # Into a room the route takes the via points in order, toward a doorway in reverse
    cases = [(stage == TO_DOOR1)[:, None], (stage == TO_GOAL)[:, None], (stage == TO_DOOR2)[:, None]]
    first = jnp.select(cases, [top1, bottom2, top2], bottom1)
    second = jnp.select(cases, [bottom1, top2, bottom2], top1)
    room_leg = _room_leg(stage)
    return jnp.where((room_leg & (via == 0))[:, None], first, jnp.where((room_leg & (via == 1))[:, None], second, leg))


def _pick(value: jax.Array, room: jax.Array) -> jax.Array:
    index = room.reshape(room.shape + (1,) * (value.ndim - 1))
    return jnp.take_along_axis(value, index, axis=1)[:, 0]


def _via_advance(spec: ArenaSpec, state: Mapping[str, jax.Array], stage: jax.Array, via: jax.Array, position: jax.Array) -> jax.Array:
    room = jnp.where((stage == TO_GOAL) | (stage == TO_DOOR2), 1, 0)
    sign = jnp.where(room == 1, 1.0, -1.0)
    door_line = _pick(state[DOOR_LINE_KEY], room)
    u = sign * (position[:, 0] - door_line)
    u_ledge = sign * (_pick(state[LEDGE_KEY], room) - door_line)
    u_foot = sign * (_pick(state[FOOT_KEY], room) - door_line)
    in_band = jnp.abs(position[:, 1] - _pick(state[STAIR_Y_KEY], room)) <= _pick(state[STAIR_HALF_KEY], room)
    on_upper = u > u_ledge + 0.05
    on_stair = in_band & (u >= u_foot - 0.05) & ~on_upper
    on_lower = ~on_upper & ~on_stair
    ends = _pick(state[STAIR_ENDS_KEY], room)
    near_bottom = _norm(position - ends[:, 0]) <= spec.pass_radius
    near_top = _norm(position - ends[:, 1]) <= spec.pass_radius
    descending = (stage == TO_DOOR1) | (stage == TO_DOOR2)
    ascending = (stage == TO_GOAL) | (stage == HOME)
    down0 = jnp.where(on_lower, 2, jnp.where(near_top | on_stair, 1, 0))
    down1 = jnp.where(on_lower, 2, 1)
    up0 = jnp.where(on_upper, 2, jnp.where(near_bottom | on_stair, 1, 0))
    up1 = jnp.where(on_upper & ((u >= u_ledge + 0.5 * spec.stair_approach) | ~in_band | near_top), 2,
                    jnp.where(on_lower & ~in_band, 0, 1))
    new = jnp.where(descending, jnp.where(via == 0, down0, jnp.where(via == 1, down1, via)),
                    jnp.where(ascending, jnp.where(via == 0, up0, jnp.where(via == 1, up1, via)), via))
    if PART_KIND_KEY in state:
        kind = _pick(state[PART_KIND_KEY], room)
        points = _pick(state[ROUTE_VIA_KEY], room)
        first = jnp.where(ascending[:, None], points[:, 0], points[:, 1])
        second = jnp.where(ascending[:, None], points[:, 1], points[:, 0])
        way = second - first
        way = way / jnp.maximum(_norm(way), 1e-6)[:, None]

        def passed(point):
            rel = position - point
            along = rel[:, 0] * way[:, 0] + rel[:, 1] * way[:, 1]
            across = jnp.abs(rel[:, 0] * way[:, 1] - rel[:, 1] * way[:, 0])
            return (_norm(rel) <= spec.pass_radius) | ((along >= 0.0) & (across <= PARTITION_BAND))

        part_new = jnp.where(via == 0, jnp.where(passed(first), 1, 0), jnp.where(via == 1, jnp.where(passed(second), 2, 1), via))
        new = jnp.where(kind != 0, part_new, new)
    return new.astype(jnp.int32)


def sample_on_floors(layout: ArenaLayout, room: int, key: jax.Array, margin: float, door: jax.Array, door_distance: float,
                     ends: jax.Array, stair_distance: float, ledge_margin: float, candidates: int = 64) -> Tuple[jax.Array, jax.Array]:
    """Return the first accepted candidate [N, 2] and whether it is on a raised floor [N]."""
    points, accepted, upper = floor_candidates(layout, room, key, margin, door, door_distance, ends, stair_distance, ledge_margin,
                                               candidates)
    first = jnp.argmax(accepted, axis=1)
    chosen = jnp.take_along_axis(points, first[:, None, None], axis=1)[:, 0]
    chosen_upper = jnp.take_along_axis(upper, first[:, None], axis=1)[:, 0]
    fallback = jnp.stack((layout.door_line[:, room] + ROOM_SIGNS[room] * 1.5, layout.door_y[:, room]), axis=-1)
    found = jnp.any(accepted, axis=1)
    return jnp.where(found[:, None], chosen, fallback), found & chosen_upper


def sample_in_topology(layout: ArenaLayout, room: int, key: jax.Array, margin: float, door: jax.Array, door_distance: float,
                       ends: jax.Array, stair_distance: float, ledge_margin: float, behind: jax.Array | None = None,
                       side: jax.Array | None = None, candidates: int = 96) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return a point as sample_on_floors that also keeps margin from the room's partition walls."""
    from forget_me_not.environments.jax import arena_topology

    topology = layout.topology
    points, accepted, upper = floor_candidates(layout, room, key, margin, door, door_distance, ends, stair_distance, ledge_margin,
                                               candidates)
    accepted = accepted & (arena_topology.partition_clearance(topology, room, points) >= margin)
    sign = ROOM_SIGNS[room]
    point_behind, point_side = arena_topology.part_of(topology, room, points, layout.door_line[:, room], sign)
    if behind is not None:
        partitioned = (topology.part_kind[:, room] != arena_topology.PART_NONE)[:, None]
        wanted = point_behind == behind[:, None]
        if side is not None:
            along = (topology.part_kind[:, room] == arena_topology.PART_ALONG)[:, None]
            wanted = wanted & (~along | ~behind[:, None] | (point_side == side[:, None]))
        accepted = accepted & jnp.where(partitioned, wanted, True)
    first = jnp.argmax(accepted, axis=1)
    pick = lambda value: jnp.take_along_axis(value, first[:, None], axis=1)[:, 0]  # noqa: E731
    chosen = jnp.take_along_axis(points, first[:, None, None], axis=1)[:, 0]
    fallback = jnp.stack((layout.door_line[:, room] + sign * 1.5, layout.door_y[:, room]), axis=-1)
    found = jnp.any(accepted, axis=1)
    return (jnp.where(found[:, None], chosen, fallback), found & pick(upper), found & pick(point_behind),
            jnp.where(found, pick(point_side), 1.0))


def floor_candidates(layout: ArenaLayout, room: int, key: jax.Array, margin: float, door: jax.Array, door_distance: float,
                     ends: jax.Array, stair_distance: float, ledge_margin: float, candidates: int = 64
                     ) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return candidate points [N, C, 2], their accepted flags and raised-floor flags [N, C]."""
    floors = layout.floors
    num_envs = layout.vertices.shape[0]
    low, high = layout.lower[:, room], layout.upper[:, room]
    draws = jax.random.uniform(key, (num_envs, candidates, 2))
    points = low[:, None, :] + draws * (high - low)[:, None, :]
    accepted = inside_margin(layout, room, points, margin)
    d = points - door[:, None, :]
    accepted = accepted & (jnp.sum(d * d, axis=-1) >= door_distance * door_distance)
    sign = ROOM_SIGNS[room]
    door_line = layout.door_line[:, room][:, None]
    u = sign * (points[..., 0] - door_line)
    split = floors.split[:, room][:, None]
    run = floors.run[:, room][:, None]
    two = floors.two_floors[:, room][:, None]
    stair_y = floors.stair_y[:, room][:, None]
    half = floors.half_width[:, room][:, None]
    far_from_ends = jnp.all(jnp.sum((points[:, :, None, :] - ends[:, None, :, :]) ** 2, axis=-1) >= stair_distance * stair_distance, axis=-1)
    off_ledge = jnp.abs(u - split) >= ledge_margin
    in_stair_zone = (u >= split - run - ledge_margin) & (u <= split) & (jnp.abs(points[..., 1] - stair_y) <= half + ledge_margin)
    upper = two & (u > split)
    p_uy = jnp.stack((u, points[..., 1]), axis=-1)
    q_uy = jnp.stack((sign * (door[:, None, 0] - door_line), door[:, None, 1]), axis=-1) * jnp.ones_like(p_uy)
    rect_low = jnp.concatenate((split - run - 0.3, stair_y - half - 0.3), axis=-1)[:, None, :]
    rect_high = jnp.concatenate((split, stair_y + half + 0.3), axis=-1)[:, None, :]
    blocked = segment_hits_rectangle(p_uy, q_uy, rect_low, rect_high)
    accepted = accepted & jnp.where(two, far_from_ends & off_ledge & ~in_stair_zone & (upper | ~blocked), True)
    return points, accepted, upper


def stair_ends(layout: ArenaLayout, approach: float) -> jax.Array:
    """Return each room's stair ends on its centre line, bottom then top. Shape [N, 2, 2, 2]."""
    floors = layout.floors
    ends = []
    for room, sign in enumerate(ROOM_SIGNS):
        door_line = layout.door_line[:, room]
        split, run = floors.split[:, room], floors.run[:, room]
        y = floors.stair_y[:, room]
        bottom = jnp.stack((door_line + sign * (split - run - approach), y), axis=-1)
        top = jnp.stack((door_line + sign * (split + approach), y), axis=-1)
        ends.append(jnp.stack((bottom, top), axis=1))
    return jnp.stack(ends, axis=1)


def _command(spec: ArenaSpec, target: jax.Array, position: jax.Array, yaw: jax.Array, turned: jax.Array,
             turn_sign: jax.Array, standing: jax.Array) -> Tuple[jax.Array, jax.Array]:
    error = target - position
    bearing = wrap_to_pi(jnp.arctan2(error[:, 1], error[:, 0]) - yaw)
    # While turning on the spot keep the latched direction, so the turn never reverses near +-pi
    against = (jnp.sign(bearing) != turn_sign) & (jnp.abs(bearing) > 0.5 * math.pi)
    heading = jnp.where(~turned & against, bearing + turn_sign * 2.0 * math.pi, bearing)
    yaw_rate = jnp.clip(spec.heading_gain * heading, -spec.max_yaw_velocity, spec.max_yaw_velocity)
    speed = jnp.where(turned, spec.max_linear_velocity, 0.0)
    command = jnp.stack((speed * jnp.cos(bearing), speed * jnp.sin(bearing), yaw_rate), axis=-1)
    return jnp.where(standing[:, None], 0.0, command), bearing


GOAL_APPROACH_RADIUS = 1.0  # m
GOAL_APPROACH_GAIN = 1.0  # 1/s


def _goal_approach_command(spec: ArenaSpec, state: Mapping[str, jax.Array], position: jax.Array, yaw: jax.Array,
                           face_point: jax.Array) -> jax.Array:
    error = state[GOAL_KEY][:, :2] - position
    distance = _norm(error)
    bearing = wrap_to_pi(jnp.arctan2(error[:, 1], error[:, 0]) - yaw)
    speed = jnp.minimum(spec.max_linear_velocity, GOAL_APPROACH_GAIN * jnp.maximum(distance - spec.goal_tolerance, 0.0))
    to_box = face_point - position
    face = wrap_to_pi(jnp.arctan2(to_box[:, 1], to_box[:, 0]) - yaw)
    yaw_rate = jnp.where(distance <= spec.goal_tolerance, 0.0, jnp.clip(spec.heading_gain * face, -spec.max_yaw_velocity, spec.max_yaw_velocity))
    return jnp.stack((speed * jnp.cos(bearing), speed * jnp.sin(bearing), yaw_rate), axis=-1)


HOME_APPROACH_GAIN = 1.0  # 1/s
HOME_APPROACH_STOP = 0.05  # m


def _approach_command(spec: ArenaSpec, state: Mapping[str, jax.Array], position: jax.Array, yaw: jax.Array,
                      place_point: jax.Array, stand_point: jax.Array | None = None) -> jax.Array:
    error = (state[SPAWN_KEY][:, :2] if stand_point is None else stand_point) - position
    distance = _norm(error)
    bearing = wrap_to_pi(jnp.arctan2(error[:, 1], error[:, 0]) - yaw)
    speed = jnp.minimum(spec.max_linear_velocity, HOME_APPROACH_GAIN * jnp.maximum(distance - HOME_APPROACH_STOP, 0.0))
    to_target = place_point - position
    face = wrap_to_pi(jnp.arctan2(to_target[:, 1], to_target[:, 0]) - yaw)
    yaw_rate = jnp.clip(spec.heading_gain * face, -spec.max_yaw_velocity, spec.max_yaw_velocity)
    return jnp.stack((speed * jnp.cos(bearing), speed * jnp.sin(bearing), yaw_rate), axis=-1)


def told_cap(spec: ArenaSpec, distance: jax.Array, stop_radius: jax.Array) -> jax.Array:
    """Return the speed cap of the gentle stop at distance from the leg's end, in m/s. Shape [N]."""
    x = jnp.clip((distance - stop_radius) / spec.told_ramp_m, 0.0, 1.0)
    v0, v1 = spec.told_stop_speed, spec.max_linear_velocity
    return jnp.sqrt(v0 * v0 + (v1 * v1 - v0 * v0) * x)


def told_ramp(spec: ArenaSpec, state: Mapping[str, jax.Array], stage: jax.Array, leg: jax.Array, position: jax.Array,
              standing: jax.Array, commands: jax.Array) -> jax.Array:
    """Cap the planar speed of commands [N, 3] by told_cap on the last leg to the goal or spawn."""
    before = stage <= WAIT
    end = jnp.where(before[:, None], state[GOAL_KEY][:, :2], state[SPAWN_KEY][:, :2])
    final = jnp.all(jnp.abs(leg - end) < 1e-6, axis=-1) & ~standing
    cap = told_cap(spec, _norm(leg - position), jnp.where(before, spec.goal_tolerance, HOME_APPROACH_STOP))
    speed = _norm(commands[:, :2])
    scale = jnp.where(final & (speed > cap), cap / jnp.maximum(speed, 1e-9), 1.0)
    return jnp.concatenate((commands[:, :2] * scale[:, None], commands[:, 2:]), axis=-1)


def _publish(spec: ArenaSpec, state: Dict[str, jax.Array], stage: jax.Array, turned: jax.Array, turn_sign: jax.Array,
             root_pos: jax.Array, root_quat: jax.Array, stone_columns: jax.Array, approach: jax.Array | None = None,
             place_point: jax.Array | None = None, goal_approach: jax.Array | None = None,
             goal_face: jax.Array | None = None, stand_point: jax.Array | None = None) -> Dict[str, jax.Array]:
    position, yaw = root_pos[:, :2], _yaw(root_quat)
    leg, pursuit = _targets(state, stage, position, stone_columns, spec.waypoint_lookahead, spec.enter_at_approach)
    standing = (stage == WAIT) | (stage == DONE)
    waypoint_commands, bearing = _command(spec, pursuit, position, yaw, turned, turn_sign, standing)
    commands, _ = _command(spec, leg, position, yaw, turned, turn_sign, standing)
    if approach is not None and place_point is not None:
        approach_commands = _approach_command(spec, state, position, yaw, place_point, stand_point)
        waypoint_commands = jnp.where(approach[:, None], approach_commands, waypoint_commands)
        commands = jnp.where(approach[:, None], approach_commands, commands)
    if goal_approach is not None and goal_face is not None:
        goal_commands = _goal_approach_command(spec, state, position, yaw, goal_face)
        waypoint_commands = jnp.where(goal_approach[:, None], goal_commands, waypoint_commands)
        commands = jnp.where(goal_approach[:, None], goal_commands, commands)
    if spec.told_ramp_m > 0.0:
        waypoint_commands = told_ramp(spec, state, stage, leg, position, standing, waypoint_commands)
        commands = told_ramp(spec, state, stage, leg, position, standing, commands)
    zeros = jnp.zeros_like(position[:, :1])
    state = dict(state)
    state.update({
        STAGE_KEY: stage,
        TURNED_KEY: turned,
        TURN_SIGN_KEY: turn_sign,
        TURNING_KEY: ~turned & ~standing,
        commands_module.COMMANDS_KEY: commands,
        commands_module.WAYPOINT_COMMANDS_KEY: waypoint_commands,
        commands_module.PHASE_KEY: phase_of(stage),
        commands_module.GOAL_POSITION_KEY: jnp.concatenate((leg, zeros), axis=-1),
        commands_module.DISTANCE_TO_GOAL_KEY: _norm(leg - position),
    })
    return state


def reset(spec: ArenaSpec, key: jax.Array, layout: ArenaLayout, root_z: float, stone_columns: jax.Array
          ) -> Tuple[Dict[str, jax.Array], jax.Array, jax.Array]:
    """Return a new episode as (internal_state entries, root position [N, 3], root yaw [N])."""
    spawn_key, yaw_key, box_key, wait_key = jax.random.split(key, 4)
    num_envs = layout.vertices.shape[0]
    door1 = jnp.stack((layout.door_line[:, 0] - spec.door_approach, layout.door_y[:, 0]), axis=-1)
    door2 = jnp.stack((layout.door_line[:, 1] + spec.door_approach, layout.door_y[:, 1]), axis=-1)
    floor_state = {}
    topology_state = {}
    if spec.topology:
        from forget_me_not.environments.jax import arena_topology

        topology = layout.topology
        double = topology.link == arena_topology.LINK_DOUBLE
        walk1 = jnp.stack((layout.door_line[:, 0] - spec.door_approach, topology.second_y), axis=-1)
        walk2 = jnp.stack((layout.door_line[:, 1] + spec.door_approach, topology.second_y), axis=-1)
        out_walk = (double & ~topology.out_stones)[:, None]
        back_walk = (double & ~topology.back_stones)[:, None]
        door1, door2, back1, back2 = (jnp.where(out_walk, walk1, door1), jnp.where(out_walk, walk2, door2),
                                      jnp.where(back_walk, walk1, door1), jnp.where(back_walk, walk2, door2))
        ends = stair_ends(layout, spec.stair_approach)
        spawn, spawn_upper, spawn_behind, spawn_side = sample_in_topology(
            layout, 0, spawn_key, spec.spawn_margin, door1, spec.spawn_door_distance, ends[:, 0], spec.spawn_stair_distance,
            spec.spawn_ledge_margin)
        box, goal_upper, goal_behind, goal_side = sample_in_topology(
            layout, 1, box_key, spec.goal_margin, back2, spec.goal_door_distance, ends[:, 1], spec.goal_stair_distance,
            spec.goal_ledge_margin, behind=topology.goal_behind, side=topology.goal_side)
        vias = [arena_topology.via_points(topology, room, layout.door_line[:, room], ROOM_SIGNS[room], side, PARTITION_APPROACH,
                                          PARTITION_SIDE) for room, side in ((0, spawn_side), (1, goal_side))]
        partitioned = topology.part_kind != arena_topology.PART_NONE
        route_via = jnp.where(partitioned[:, :, None, None], jnp.stack(vias, axis=1), ends)
        needed = jnp.stack((spawn_upper | spawn_behind, goal_upper | goal_behind), axis=-1)
        topology_state = {
            DOORS_BACK_KEY: jnp.stack((back1, back2), axis=1),
            DOOR_Y_BACK_KEY: jnp.stack((back1[:, 1], back2[:, 1]), axis=-1),
            OUT_STONES_KEY: topology.out_stones, BACK_STONES_KEY: topology.back_stones,
            ROUTE_VIA_KEY: route_via, VIA_NEEDED_KEY: needed, PART_KIND_KEY: topology.part_kind, LINK_KEY: topology.link,
            LAYOUT_KEY: topology.layout_class,
        }
        origin = jnp.where(goal_behind[:, None], route_via[:, 1, 1], jnp.where(goal_upper[:, None], ends[:, 1, 1], door2))
        floors = layout.floors
        foot = jnp.stack((layout.door_line[:, 0] - (floors.split[:, 0] - floors.run[:, 0]),
                          layout.door_line[:, 1] + (floors.split[:, 1] - floors.run[:, 1])), axis=-1)
        floor_state = {
            VIA_KEY: jnp.where(needed[:, 0], 0, 2).astype(jnp.int32),
            TWO_FLOORS_KEY: floors.two_floors, LEDGE_KEY: floors.ledge_x, FOOT_KEY: foot, STAIR_Y_KEY: floors.stair_y,
            STAIR_HALF_KEY: floors.half_width, FLOOR_HEIGHT_KEY: floors.height, STAIR_ENDS_KEY: ends,
            SPAWN_UPPER_KEY: spawn_upper, GOAL_UPPER_KEY: goal_upper,
        }
        spawn_z = root_z + jnp.where(spawn_upper, floors.height[:, 0], 0.0)
    elif spec.floors:
        ends = stair_ends(layout, spec.stair_approach)
        spawn, spawn_upper = sample_on_floors(layout, 0, spawn_key, spec.spawn_margin, door1, spec.spawn_door_distance, ends[:, 0],
                                              spec.spawn_stair_distance, spec.spawn_ledge_margin)
        box, goal_upper = sample_on_floors(layout, 1, box_key, spec.goal_margin, door2, spec.goal_door_distance, ends[:, 1],
                                           spec.goal_stair_distance, spec.goal_ledge_margin)
        origin = jnp.where(goal_upper[:, None], ends[:, 1, 1], door2)
        floors = layout.floors
        foot = jnp.stack((layout.door_line[:, 0] - (floors.split[:, 0] - floors.run[:, 0]),
                          layout.door_line[:, 1] + (floors.split[:, 1] - floors.run[:, 1])), axis=-1)
        floor_state = {
            VIA_KEY: jnp.where(spawn_upper, 0, 2).astype(jnp.int32),
            TWO_FLOORS_KEY: floors.two_floors,
            LEDGE_KEY: floors.ledge_x,
            FOOT_KEY: foot,
            STAIR_Y_KEY: floors.stair_y,
            STAIR_HALF_KEY: floors.half_width,
            FLOOR_HEIGHT_KEY: floors.height,
            STAIR_ENDS_KEY: ends,
            SPAWN_UPPER_KEY: spawn_upper,
            GOAL_UPPER_KEY: goal_upper,
        }
        spawn_z = root_z + jnp.where(spawn_upper, floors.height[:, 0], 0.0)
    else:
        spawn = sample_in_room(layout, 0, spawn_key, spec.spawn_margin, avoid=door1, avoid_radius=spec.spawn_door_distance)
        box = sample_in_room(layout, 1, box_key, spec.goal_margin, avoid=door2, avoid_radius=spec.goal_door_distance)
        origin = door2
        spawn_z = jnp.full((num_envs,), root_z)
    yaw = jax.random.uniform(yaw_key, (num_envs,), minval=-math.pi, maxval=math.pi)
    # The goal lies pickup_offset before the box, on the side that the robot comes from
    approach = box - origin
    heading = jnp.arctan2(approach[:, 1], approach[:, 0])
    goal = box - spec.pickup_offset * approach / jnp.maximum(_norm(approach), 1e-6)[:, None]
    if spec.wait_steps_max is None:
        wait_target = jnp.full((num_envs,), spec.wait_steps, dtype=jnp.int32)
    else:
        wait_target = jax.random.randint(wait_key, (num_envs,), spec.wait_steps, spec.wait_steps_max + 1, dtype=jnp.int32)
    root_pos = jnp.concatenate((spawn, spawn_z[:, None]), axis=-1)
    if spec.told_polar:
        floor_state = {**floor_state, GOAL_TOLD_KEY: told_area(spec, jax.random.fold_in(key, 17), box, spawn, yaw)}
    state = {
        **floor_state,
        **topology_state,
        SPAWN_KEY: jnp.concatenate((spawn, yaw[:, None]), axis=-1),
        GOAL_KEY: goal,
        BOX_KEY: jnp.concatenate((box, heading[:, None]), axis=-1),
        DOORS_KEY: jnp.stack((door1, door2), axis=1),
        DOOR_LINE_KEY: layout.door_line,
        DOOR_Y_KEY: jnp.stack((door1[:, 1], door2[:, 1]), axis=-1) if spec.topology else layout.door_y,
        GOAL_START_KEY: yaw_frame(goal - spawn, yaw),
        commands_module.WAIT_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        commands_module.WAIT_TARGET_KEY: wait_target,
        commands_module.START_POSITION_KEY: jnp.concatenate((spawn, jnp.zeros((num_envs, 1))), axis=-1),
        commands_module.CORRIDOR_HEADING_KEY: jnp.zeros((num_envs,)),
        commands_module.STARTED_BACKWARD_KEY: jnp.zeros((num_envs,), dtype=bool),
        HOME_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
    }
    stage = jnp.zeros((num_envs,), dtype=jnp.int32)
    _, pursuit = _targets(state, stage, spawn, stone_columns, spec.waypoint_lookahead, spec.enter_at_approach)
    bearing = wrap_to_pi(jnp.arctan2(pursuit[:, 1] - spawn[:, 1], pursuit[:, 0] - spawn[:, 0]) - yaw)
    turned = jnp.abs(bearing) < spec.turn_tolerance
    # Use float32 as step does, so that step is not traced again
    turn_sign = jnp.where(bearing >= 0.0, 1.0, -1.0).astype(jnp.float32)
    root_quat = yaw_quat_xyzw(yaw)
    return _publish(spec, state, stage, turned, turn_sign, root_pos, root_quat, stone_columns), root_pos, yaw


def step(spec: ArenaSpec, internal_state: Mapping[str, Any], root_pos: jax.Array, root_quat: jax.Array,
         stone_columns: jax.Array, pick_gate: jax.Array | None = None, place_gate: jax.Array | None = None,
         place_point: jax.Array | None = None, goal_face: jax.Array | None = None,
         stand_point: jax.Array | None = None) -> Dict[str, jax.Array]:
    """Advance each parallel environment's stage by at most one and update the task command."""
    keys = (*STATE_KEYS, commands_module.WAIT_STEPS_KEY, commands_module.WAIT_TARGET_KEY, commands_module.START_POSITION_KEY,
            commands_module.CORRIDOR_HEADING_KEY, commands_module.STARTED_BACKWARD_KEY, *(FLOOR_STATE_KEYS if spec.floors else ()),
            *((GOAL_TOLD_KEY,) if spec.told_polar else ()), *(TOPOLOGY_STATE_KEYS if spec.topology else ()))
    state = {key: internal_state[key] for key in keys}
    stage, turned, turn_sign = state[STAGE_KEY], state[TURNED_KEY], state[TURN_SIGN_KEY]
    position, yaw = root_pos[:, :2], _yaw(root_quat)
    doors, lines, door_y = state[DOORS_KEY], state[DOOR_LINE_KEY], state[DOOR_Y_KEY]
    wait_steps = state[commands_module.WAIT_STEPS_KEY] + (stage == WAIT).astype(jnp.int32)

    def near(point, radius):
        return _norm(position - point) <= radius

    if spec.floors:
        via = _via_advance(spec, state, stage, state[VIA_KEY], position)

        def through(condition):
            return condition & (via == 2)
    else:
        def through(condition):
            return condition
    at_goal = (stage == TO_GOAL) & near(state[GOAL_KEY], spec.goal_tolerance)
    if pick_gate is not None:
        at_goal = at_goal & pick_gate
    band1 = jnp.abs(position[:, 1] - door_y[:, 0]) <= spec.door_band
    band2 = jnp.abs(position[:, 1] - door_y[:, 1]) <= spec.door_band
    back = state[DOORS_BACK_KEY] if spec.topology else doors
    back_y = state[DOOR_Y_BACK_KEY] if spec.topology else door_y
    back_band = spec.door_band
    if spec.topology:
        from forget_me_not.environments.jax import arena_topology

        double = state[LINK_KEY] == arena_topology.LINK_DOUBLE
        out_band = jnp.where(double & ~state[OUT_STONES_KEY], LANE_BAND, spec.door_band)
        back_band = jnp.where(double & ~state[BACK_STONES_KEY], LANE_BAND, spec.door_band)
        band1 = jnp.abs(position[:, 1] - door_y[:, 0]) <= out_band
        band2 = jnp.abs(position[:, 1] - door_y[:, 1]) <= out_band
    back_band1 = jnp.abs(position[:, 1] - back_y[:, 0]) <= back_band
    back_band2 = jnp.abs(position[:, 1] - back_y[:, 1]) <= back_band
    if spec.enter_at_approach:
        entered2 = near(doors[:, 1], spec.pass_radius) | (band2 & (position[:, 0] >= doors[:, 1, 0]))
        entered1 = near(back[:, 0], spec.pass_radius) | (back_band1 & (position[:, 0] <= back[:, 0, 0]))
    else:
        entered2 = position[:, 0] >= lines[:, 1] + INSIDE
        entered1 = position[:, 0] <= lines[:, 0] - INSIDE
    advance = (
        through((stage == TO_DOOR1) & (near(doors[:, 0], spec.pass_radius) | (band1 & (position[:, 0] >= doors[:, 0, 0]))))
        | ((stage == CORRIDOR_OUT) & entered2)
        | through(at_goal)
        | ((stage == WAIT) & (wait_steps >= state[commands_module.WAIT_TARGET_KEY]))
        | through((stage == TO_DOOR2) & turned & (near(back[:, 1], spec.pass_radius) | (back_band2 & (position[:, 0] <= back[:, 1, 0]))))
        | ((stage == CORRIDOR_BACK) & entered1)
        | through((stage == HOME) & near(state[SPAWN_KEY][:, :2], spec.home_tolerance))
    )
    new_stage = stage + advance.astype(jnp.int32)
    home = new_stage == DONE
    if place_gate is not None:
        home = home & place_gate
    state[HOME_STEPS_KEY] = jnp.where(home, state[HOME_STEPS_KEY] + 1, 0).astype(jnp.int32)
    if spec.floors:
        goal_via = jnp.where(state[VIA_NEEDED_KEY][:, 1] if spec.topology else state[GOAL_UPPER_KEY], 0, 2)
        home_via = jnp.where(state[VIA_NEEDED_KEY][:, 0] if spec.topology else state[SPAWN_UPPER_KEY], 0, 2)
        via = jnp.where(advance & ((new_stage == TO_GOAL) | (new_stage == TO_DOOR2)), goal_via, via)
        via = jnp.where(advance & (new_stage == HOME), home_via, via)
        state[VIA_KEY] = via.astype(jnp.int32)
    turning_back = advance & (stage == WAIT)
    _, pursuit = _targets(state, new_stage, position, stone_columns, spec.waypoint_lookahead, spec.enter_at_approach)
    bearing = wrap_to_pi(jnp.arctan2(pursuit[:, 1] - position[:, 1], pursuit[:, 0] - position[:, 0]) - yaw)
    turn_sign = jnp.where(turning_back, jnp.where(bearing >= 0.0, 1.0, -1.0), turn_sign)
    turned = jnp.where(turning_back, False, turned) | (jnp.abs(bearing) < spec.turn_tolerance)
    state[commands_module.WAIT_STEPS_KEY] = wait_steps
    approach = None
    if place_gate is not None and place_point is not None:
        approach = (new_stage == DONE) & ~place_gate
    goal_approach = None
    if pick_gate is not None and goal_face is not None:
        goal_approach = (new_stage == TO_GOAL) & ~pick_gate & (_norm(state[GOAL_KEY][:, :2] - position) <= GOAL_APPROACH_RADIUS)
    return _publish(spec, state, new_stage, turned, turn_sign, root_pos, root_quat, stone_columns, approach, place_point,
                    goal_approach, goal_face, stand_point=stand_point)


def restart(spec: ArenaSpec, state: Mapping[str, jax.Array], where: jax.Array, stage: jax.Array, via: jax.Array, root_pos: jax.Array,
            yaw: jax.Array, stone_columns: jax.Array, pick_gate: jax.Array | None = None,
            goal_face: jax.Array | None = None) -> Dict[str, jax.Array]:
    """Restart the masked parallel environments at a given stage and via index."""
    state = dict(state)
    position = root_pos[:, :2]
    stage = jnp.where(where, stage, state[STAGE_KEY]).astype(jnp.int32)
    if VIA_KEY in state:
        state[VIA_KEY] = jnp.where(where, via, state[VIA_KEY]).astype(jnp.int32)
    _, pursuit = _targets(state, stage, position, stone_columns, spec.waypoint_lookahead, spec.enter_at_approach)
    bearing = wrap_to_pi(jnp.arctan2(pursuit[:, 1] - position[:, 1], pursuit[:, 0] - position[:, 0]) - yaw)
    turned = jnp.where(where, jnp.abs(bearing) < spec.turn_tolerance, state[TURNED_KEY])
    turn_sign = jnp.where(where, jnp.where(bearing >= 0.0, 1.0, -1.0), state[TURN_SIGN_KEY])
    goal_approach = None
    if pick_gate is not None and goal_face is not None:
        goal_approach = (stage == TO_GOAL) & ~pick_gate & (_norm(state[GOAL_KEY][:, :2] - position) <= GOAL_APPROACH_RADIUS)
    return _publish(spec, state, stage, turned, turn_sign, root_pos, yaw_quat_xyzw(yaw), stone_columns, goal_approach=goal_approach,
                    goal_face=goal_face)


def pursuit_point(spec: ArenaSpec, state: Mapping[str, jax.Array], stage: jax.Array, via: jax.Array, position: jax.Array,
                  stone_columns: jax.Array) -> jax.Array:
    state = dict(state)
    if VIA_KEY in state:
        state[VIA_KEY] = via.astype(jnp.int32)
    _, pursuit = _targets(state, stage.astype(jnp.int32), position, stone_columns, spec.waypoint_lookahead, spec.enter_at_approach)
    return pursuit


def told_area(spec: ArenaSpec, key: jax.Array, box: jax.Array, spawn: jax.Array, yaw: jax.Array,
              given: jax.Array | None = None) -> jax.Array:
    """Return the told goal: a random disk that holds the box. Shape [N, GOAL_TOLD_WIDTH]."""
    num_envs = box.shape[0]
    radius_key, rho_key, phi_key, none_key = jax.random.split(key, 4)
    radius = spec.goal_area_radius_max * jax.random.uniform(radius_key, (num_envs,))
    rho = radius * jnp.sqrt(jax.random.uniform(rho_key, (num_envs,)))
    phi = jax.random.uniform(phi_key, (num_envs,), minval=-math.pi, maxval=math.pi)
    centre = box + jnp.stack((rho * jnp.cos(phi), rho * jnp.sin(phi)), axis=-1)
    if given is None:
        given = jax.random.uniform(none_key, (num_envs,)) >= spec.goal_none_probability
    return polar_told(centre, radius, spawn, yaw, given)


def polar_told(centre: jax.Array, radius: jax.Array, spawn: jax.Array, yaw: jax.Array, given: jax.Array) -> jax.Array:
    offset = yaw_frame(centre - spawn, yaw)
    distance = _norm(offset)
    safe = jnp.maximum(distance, 1e-6)
    told = jnp.stack((jnp.ones_like(distance), distance, offset[:, 0] / safe, offset[:, 1] / safe, radius), axis=-1)
    return jnp.where(given[:, None], told, 0.0)


def yaw_quat_xyzw(yaw: jax.Array) -> jax.Array:
    half = 0.5 * yaw
    zeros = jnp.zeros_like(half)
    return jnp.stack((zeros, zeros, jnp.sin(half), jnp.cos(half)), axis=-1)


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    """Return every arena key at a placeholder of its final shape."""
    return {
        STAGE_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        TURNED_KEY: jnp.zeros((num_envs,), dtype=bool),
        TURN_SIGN_KEY: jnp.ones((num_envs,)),
        TURNING_KEY: jnp.zeros((num_envs,), dtype=bool),
        SPAWN_KEY: jnp.zeros((num_envs, 3)),
        GOAL_KEY: jnp.zeros((num_envs, 2)),
        BOX_KEY: jnp.zeros((num_envs, 3)),
        DOORS_KEY: jnp.zeros((num_envs, 2, 2)),
        DOOR_LINE_KEY: jnp.zeros((num_envs, 2)),
        DOOR_Y_KEY: jnp.zeros((num_envs, 2)),
        GOAL_START_KEY: jnp.zeros((num_envs, 2)),
        HOME_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        HOME_RATE_KEY: jnp.zeros(()),
        DOORWAY_RATE_KEY: jnp.zeros(()),
        WALL_TOUCH_RATE_KEY: jnp.zeros(()),
    }


def initial_told_state(num_envs: int) -> Dict[str, jax.Array]:
    return {GOAL_TOLD_KEY: jnp.zeros((num_envs, GOAL_TOLD_WIDTH))}


def initial_floor_state(num_envs: int) -> Dict[str, jax.Array]:
    zeros = jnp.zeros((num_envs, 2))
    return {
        VIA_KEY: jnp.full((num_envs,), 2, dtype=jnp.int32),
        TWO_FLOORS_KEY: jnp.zeros((num_envs, 2), dtype=bool),
        LEDGE_KEY: zeros, FOOT_KEY: zeros, STAIR_Y_KEY: zeros, STAIR_HALF_KEY: zeros, FLOOR_HEIGHT_KEY: zeros,
        STAIR_ENDS_KEY: jnp.zeros((num_envs, 2, 2, 2)),
        SPAWN_UPPER_KEY: jnp.zeros((num_envs,), dtype=bool),
        GOAL_UPPER_KEY: jnp.zeros((num_envs,), dtype=bool),
    }


def initial_topology_state(num_envs: int) -> Dict[str, jax.Array]:
    return {
        DOORS_BACK_KEY: jnp.zeros((num_envs, 2, 2)), DOOR_Y_BACK_KEY: jnp.zeros((num_envs, 2)),
        OUT_STONES_KEY: jnp.ones((num_envs,), dtype=bool), BACK_STONES_KEY: jnp.ones((num_envs,), dtype=bool),
        ROUTE_VIA_KEY: jnp.zeros((num_envs, 2, 2, 2)), VIA_NEEDED_KEY: jnp.zeros((num_envs, 2), dtype=bool),
        PART_KIND_KEY: jnp.zeros((num_envs, 2), dtype=jnp.int32), LINK_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        LAYOUT_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
    }


def box_ground_height(internal_state: Mapping[str, Any]) -> jax.Array:
    return jnp.where(internal_state[GOAL_UPPER_KEY], internal_state[FLOOR_HEIGHT_KEY][:, 1], 0.0)


def _update_rate(spec: ArenaSpec, rate: jax.Array, done: jax.Array, episode_length: jax.Array, event: jax.Array) -> jax.Array:
    completed = done & (episode_length > 0)
    count = jnp.sum(completed)
    share = jnp.sum(jnp.where(completed, event.astype(jnp.float32), 0.0)) / jnp.maximum(count, 1)
    weight = jnp.where(count > 0, jnp.minimum(count / spec.home_rate_episodes, 1.0), 0.0)
    return rate + weight * (share - rate)


def update_rates(spec: ArenaSpec, internal_state: Mapping[str, Any], done: jax.Array, episode_length: jax.Array,
                 wall_touch: jax.Array | None) -> Dict[str, jax.Array]:
    stage = internal_state[STAGE_KEY]
    touched = jnp.zeros_like(done) if wall_touch is None else wall_touch
    return {
        HOME_RATE_KEY: _update_rate(spec, internal_state[HOME_RATE_KEY], done, episode_length, stage == DONE),
        DOORWAY_RATE_KEY: _update_rate(spec, internal_state[DOORWAY_RATE_KEY], done, episode_length, stage >= HOME),
        WALL_TOUCH_RATE_KEY: _update_rate(spec, internal_state[WALL_TOUCH_RATE_KEY], done, episode_length, touched),
    }


def stage_log(stage: jax.Array) -> Dict[str, jax.Array]:
    names = ("door1", "corridor_out", "to_goal", "wait", "door2", "corridor_back", "home", "done")
    return {f"arena_at_{name}": jnp.mean((stage >= index).astype(jnp.float32)) for index, name in enumerate(names) if index > 0}


def goal_start_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the goal relative to the spawn in the spawn's yaw frame. Shape [N, 2]."""
    return internal_state[GOAL_START_KEY]


# Scale of the told goal for the policy, the distance in units of 5 m
GOAL_TOLD_SCALE = (1.0, 0.2, 1.0, 1.0, 1.0)


def goal_told_polar(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the scaled told goal, zeros when no goal is told. Shape [N, GOAL_TOLD_WIDTH]."""
    told = internal_state.get(GOAL_TOLD_KEY)
    if told is None:
        return jnp.zeros((internal_state[STAGE_KEY].shape[0], GOAL_TOLD_WIDTH))
    return told * jnp.asarray(GOAL_TOLD_SCALE, dtype=jnp.float32)


def _relative(view: Any, point: jax.Array) -> jax.Array:
    yaw = _yaw(view.base_quat)
    return yaw_frame(point - view.root_pos[:, :2], yaw)


def arena_target_rel_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    return _relative(view, internal_state[commands_module.GOAL_POSITION_KEY][:, :2])


def arena_home_rel_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    return _relative(view, internal_state[SPAWN_KEY][:, :2])


def arena_goal_rel_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    return _relative(view, internal_state[GOAL_KEY])


def arena_stage(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the stage as a one-hot vector. Shape [N, NUM_STAGES]."""
    return jax.nn.one_hot(internal_state[STAGE_KEY], NUM_STAGES, dtype=jnp.float32)


def arena_via(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    via = internal_state.get(VIA_KEY)
    if via is None:
        via = jnp.full((internal_state[STAGE_KEY].shape[0],), 2, dtype=jnp.int32)
    return jax.nn.one_hot(via, NUM_VIA, dtype=jnp.float32)


ROUTE_SUFFIX_KEY = "arena_route_suffix"  # [N, 7] m to the spawn from each waypoint
ROUTE_LENGTH_KEY = "arena_route_length"  # [N] m, whole route from the goal
ROUTE_POINTS = 7


def route_home(state: Mapping[str, jax.Array], goal: jax.Array) -> Dict[str, jax.Array]:
    doors = state[DOORS_BACK_KEY] if DOORS_BACK_KEY in state else state[DOORS_KEY]
    door1, door2 = doors[:, 0], doors[:, 1]
    spawn = state[SPAWN_KEY][:, :2]
    if ROUTE_VIA_KEY in state:
        ends = state[ROUTE_VIA_KEY]
        up2, up1 = state[VIA_NEEDED_KEY][:, 1:2], state[VIA_NEEDED_KEY][:, 0:1]
        top2, bottom2 = jnp.where(up2, ends[:, 1, 1], door2), jnp.where(up2, ends[:, 1, 0], door2)
        bottom1, top1 = jnp.where(up1, ends[:, 0, 0], door1), jnp.where(up1, ends[:, 0, 1], door1)
        first = jnp.where(state[VIA_NEEDED_KEY][:, 1], 0, 2)
    elif STAIR_ENDS_KEY in state:
        ends = state[STAIR_ENDS_KEY]
        up2, up1 = state[GOAL_UPPER_KEY][:, None], state[SPAWN_UPPER_KEY][:, None]
        top2, bottom2 = jnp.where(up2, ends[:, 1, 1], door2), jnp.where(up2, ends[:, 1, 0], door2)
        bottom1, top1 = jnp.where(up1, ends[:, 0, 0], door1), jnp.where(up1, ends[:, 0, 1], door1)
        first = jnp.where(state[GOAL_UPPER_KEY], 0, 2)
    else:
        top2 = bottom2 = door2
        bottom1 = top1 = door1
        first = jnp.full((door1.shape[0],), 2, dtype=jnp.int32)
    points = jnp.stack((top2, bottom2, door2, door1, bottom1, top1, spawn), axis=1)
    segments = _norm(points[:, 1:] - points[:, :-1])
    suffix = jnp.concatenate((jnp.flip(jnp.cumsum(jnp.flip(segments, axis=1), axis=1), axis=1), jnp.zeros_like(segments[:, :1])), axis=1)
    start = jnp.take_along_axis(points, first[:, None, None], axis=1)[:, 0]
    length = _norm(goal - start) + jnp.take_along_axis(suffix, first[:, None], axis=1)[:, 0]
    return {ROUTE_SUFFIX_KEY: suffix, ROUTE_LENGTH_KEY: length}


def route_progress(internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the walked share of the way back, 0 until the turn back is done. Shape [N]."""
    stage = internal_state[STAGE_KEY]
    via = internal_state[VIA_KEY] if VIA_KEY in internal_state else jnp.full_like(stage, 2)
    index = jnp.where(stage == TO_DOOR2, via, jnp.where(stage == CORRIDOR_BACK, 3, jnp.where(stage == HOME, 4 + via, ROUTE_POINTS - 1)))
    rest = jnp.take_along_axis(internal_state[ROUTE_SUFFIX_KEY], jnp.clip(index, 0, ROUTE_POINTS - 1)[:, None], axis=1)[:, 0]
    remaining = jnp.where(stage == DONE, 0.0, internal_state[commands_module.DISTANCE_TO_GOAL_KEY] + rest)
    walk = jnp.clip(1.0 - remaining / jnp.maximum(internal_state[ROUTE_LENGTH_KEY], 0.5), 0.0, 1.0)
    homeward = (stage >= TO_DOOR2) & (internal_state[TURNED_KEY] | (stage > TO_DOOR2))
    return jnp.where(homeward, walk, 0.0)


def pk_route_progress(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return 0 before the pick, then the share of the way back, 1 once placed. Shape [N]."""
    v = task.box
    # Use the capped route share when the environment wrote one
    walk = internal_state["pickup_tn_route_paid"] if "pickup_tn_route_paid" in internal_state else route_progress(internal_state)
    return jnp.where(v.placed, 1.0, jnp.where(v.picked, walk, 0.0))


REWARD_TERMS = {"pk_route_progress": pk_route_progress}


TERMS = {
    "goal_start_b": goal_start_b,
    "goal_told_polar": goal_told_polar,
    "arena_target_rel_b": arena_target_rel_b,
    "arena_home_rel_b": arena_home_rel_b,
    "arena_goal_rel_b": arena_goal_rel_b,
    "arena_stage": arena_stage,
    "arena_via": arena_via,
}
PRIVILEGED_TERMS = ("arena_target_rel_b", "arena_home_rel_b", "arena_goal_rel_b", "arena_stage")
FLOOR_PRIVILEGED_TERMS = ("arena_via",)
