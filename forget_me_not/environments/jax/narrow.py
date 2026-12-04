"""Narrow door frames and low headers in the doorways of the arena task."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

PARAM = "arena_narrow"
FRAMES = 3
LINK, ROOM1, ROOM2 = range(FRAMES)
JAMB_SLOTS = 2 * FRAMES
HEADER_NAME = "{terrain}_header_{index}"

# Size of the robot with the box in its arms (m)
ARMS_OUTSIDE = 0.08  # arms beyond the box's side faces
ROBOT_HALF_WIDTH = 0.28
SIDE_EXTRA = 0.265  # robot depth beyond the box's depth
HEAD_TOP = 1.29
FORCE_MARGIN = 0.03
FORCE_WINDOW = 0.02
NOMINAL_HALF = (0.18, 0.23, 0.15)

# State keys, each of shape [num_envs, FRAMES] unless noted
ACTIVE_KEY = "narrow_active"
JAMB_KEY = "narrow_jamb"
HEADER_KEY = "narrow_header"
ROUTE_KEY = "narrow_route"
CENTRE_KEY = "narrow_centre"
DEPTH_KEY = "narrow_depth"  # half depth of the wall along x (m)
OPEN_KEY = "narrow_open_half"
WIDTH_KEY = "narrow_width"
HEIGHT_KEY = "narrow_height"  # header underside (m), inf = none
HEADER_DEPTH_KEY = "narrow_header_depth"
FORCED_KEY = "narrow_forced"  # True where the box fits only when the robot turns sideways
SIDE_KEY = "narrow_side"  # +1 or -1, the side of the frame that the robot is on
PASSED_KEY = "narrow_passed"  # bits: 1 passed without the box, 2 passed with the box
REACHED_KEY = "narrow_reached"
TURN_SUM_KEY, TURN_N_KEY = "narrow_turn_sum", "narrow_turn_n"
HEAD_SUM_KEY, HEAD_N_KEY = "narrow_head_sum", "narrow_head_n"
TOUCH_KEY = "narrow_touch"  # [num_envs], bits: 1 the robot touches, 2 the box touches
STATE_KEYS = (ACTIVE_KEY, JAMB_KEY, HEADER_KEY, ROUTE_KEY, CENTRE_KEY, DEPTH_KEY, OPEN_KEY, WIDTH_KEY, HEIGHT_KEY, HEADER_DEPTH_KEY,
              FORCED_KEY, SIDE_KEY, PASSED_KEY, REACHED_KEY, TURN_SUM_KEY, TURN_N_KEY, HEAD_SUM_KEY, HEAD_N_KEY, TOUCH_KEY)
RATE_KEYS = ("narrow_reach_rate", "narrow_pass_out_rate", "narrow_pass_box_rate", "narrow_forced_pass_rate", "narrow_header_pass_rate",
             "narrow_touch_rate", "narrow_touch_box_rate", "narrow_turn_at_forced", "narrow_head_clearance")
REACH_RADIUS = 1.0
PASS_BAND = 0.2  # m, margin around the gap for a pass
KEEP = 0.5  # m, free space around the points that draw receives
FAR = 1.0e3


def is_narrow(config: Any) -> bool:
    terrain_config = dict(getattr(config.terrain.terrain_term, "terrain_config", None) or {})
    return float(terrain_config.get(PARAM, 0.0)) > 0.5


def jamb_slots(config: Any) -> int:
    return JAMB_SLOTS if is_narrow(config) else 0


def need_width(half: jax.Array, clearance: float) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return the smallest gap, the front width and the side depth of the robot with its box."""
    front = 2.0 * jnp.maximum(half[:, 1] + ARMS_OUTSIDE, ROBOT_HALF_WIDTH)
    side = 2.0 * half[:, 0] + SIDE_EXTRA
    return jnp.minimum(front, side) + 2.0 * clearance, front, side


def rotated_need(half: jax.Array, clearance: float) -> jax.Array:
    return 2.0 * half[:, 0] + SIDE_EXTRA + 2.0 * clearance


def rotate_widths(key: jax.Array, half: jax.Array, clearance: float, probability: float, width: jax.Array,
                  open_half: jax.Array) -> jax.Array:
    """With the given probability per frame, redraw the gap so that the box fits only sideways."""
    n, k = width.shape
    u = jax.random.uniform(key, (n, k, 2))
    _, front, _ = need_width(half, clearance)
    rotated = rotated_need(half, clearance)
    high = front - FORCE_MARGIN
    forced = rotated[:, None] + u[..., 0] * (high - rotated)[:, None]
    force = (u[..., 1] < probability) & (high > rotated + FORCE_WINDOW)[:, None] & (forced < 2.0 * open_half - 0.02)
    return jnp.where(force, forced, width)


@dataclasses.dataclass(frozen=True)
class Narrow:
    link_probability: float
    partition_probability: float
    jamb_probability: float
    header_probability: float
    clearance: float  # m per side
    # Slack over the needed gap and lowest header underside, at curriculum difficulty 0 and 1 (m)
    slack_easy: float
    slack_hard: float
    header_easy: float
    header_hard: float
    header_span: float
    header_extra: float  # m per side, extra depth at curriculum difficulty 1
    header_thickness: float
    uniform: bool  # draw a random difficulty for each frame
    partition_door_width: float
    wall_thickness: float
    wall_height: float
    pit_depth: float
    jamb_ids: np.ndarray
    header_ids: np.ndarray
    turn_command: bool = False  # command a sideways heading at forced gaps
    turn_zone: float = 1.0
    turn_speed: float = 0.35
    force_probability: float = 0.0

    @classmethod
    def from_config(cls, config: Any, mj_model: Any, terrain: Any) -> "Narrow | None":
        if not is_narrow(config):
            return None
        import mujoco

        from forget_me_not.environments.jax.terrain import PIT_DEPTH

        if terrain.topology is None:
            raise ValueError("arena_narrow needs the topology (terrain_config arena_topology): its frames sit in its doorways")
        if terrain.narrow_slots != JAMB_SLOTS:
            raise ValueError(f"arena_narrow needs {JAMB_SLOTS} jamb slots in the arena's wall block, the terrain has {terrain.narrow_slots}")
        cfg = config.terrain.terrain_term
        terrain_config = dict(cfg.terrain_config or {})

        def get(name: str, default: float) -> float:
            return float(terrain_config.get(f"{PARAM}_{name}", default))

        names = [HEADER_NAME.format(terrain=cfg.name, index=k) for k in range(FRAMES)]
        header_ids = np.asarray([mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names])
        if (header_ids < 0).any():
            raise ValueError("arena_narrow: the header geoms are not in the model (is the scaffold TerrainArena with arena_narrow?)")
        out = cls(
            link_probability=get("link_probability", 0.8), partition_probability=get("partition_probability", 0.8),
            jamb_probability=get("jamb_probability", 0.75), header_probability=get("header_probability", 0.6),
            clearance=get("clearance", 0.06), slack_easy=get("slack_easy", 1.0), slack_hard=get("slack_hard", 0.12),
            header_easy=get("header_easy", 1.45), header_hard=get("header_hard", 1.10), header_span=get("header_span", 0.2),
            header_extra=get("header_extra", 0.4), header_thickness=get("header_thickness", 0.2), uniform=get("uniform", 0.0) > 0.5,
            partition_door_width=float(terrain.topology.partition_door_width), wall_thickness=float(terrain.wall_thickness),
            wall_height=float(terrain.wall_height), pit_depth=float(PIT_DEPTH), jamb_ids=np.asarray(terrain.narrow_ids),
            header_ids=header_ids, turn_command=get("turn_command", 0.0) > 0.5, turn_zone=get("turn_zone", 1.0),
            turn_speed=get("turn_speed", 0.35), force_probability=get("force", 0.0))
        if not 0.0 <= out.force_probability <= 1.0:
            raise ValueError("arena_narrow: need 0 <= force <= 1")
        if not 0.0 <= out.slack_hard <= out.slack_easy or out.clearance < 0.0:
            raise ValueError("arena_narrow: need 0 <= slack_hard <= slack_easy and clearance >= 0")
        if not 0.0 < out.header_hard <= out.header_easy or out.header_span < 0.0 or out.header_thickness <= 0.0:
            raise ValueError("arena_narrow: need 0 < header_hard <= header_easy, header_span >= 0 and header_thickness > 0")
        return out

    def initial_state(self, num_envs: int) -> Dict[str, jax.Array]:
        n, k = num_envs, FRAMES
        false = jnp.zeros((n, k), dtype=bool)
        state = {ACTIVE_KEY: false, JAMB_KEY: false, HEADER_KEY: false, ROUTE_KEY: false, FORCED_KEY: false, REACHED_KEY: false,
                 CENTRE_KEY: jnp.full((n, k, 2), FAR), DEPTH_KEY: jnp.zeros((n, k)), OPEN_KEY: jnp.zeros((n, k)),
                 WIDTH_KEY: jnp.zeros((n, k)), HEIGHT_KEY: jnp.full((n, k), jnp.inf), HEADER_DEPTH_KEY: jnp.zeros((n, k)),
                 SIDE_KEY: jnp.zeros((n, k)), PASSED_KEY: jnp.zeros((n, k), dtype=jnp.int32),
                 TURN_SUM_KEY: jnp.zeros((n,)), TURN_N_KEY: jnp.zeros((n,)), HEAD_SUM_KEY: jnp.zeros((n,)), HEAD_N_KEY: jnp.zeros((n,)),
                 TOUCH_KEY: jnp.zeros((n,), dtype=jnp.int32)}
        state.update({key: jnp.zeros(()) for key in RATE_KEYS})
        return state

    def draw(self, key: jax.Array, level: jax.Array, layout: Any, internal_state: Mapping[str, Any], half: jax.Array,
             points: jax.Array) -> Dict[str, jax.Array]:
        """Draw the frames of a new episode. half [num_envs, 3] holds the half sizes of the box.
        points [num_envs, Q, 2] are positions that no frame may cover."""
        from forget_me_not.environments.jax import arena_task
        from forget_me_not.environments.jax import arena_topology as topo

        topology = layout.topology
        n = level.shape[0]
        t = self.wall_thickness
        u = jax.random.uniform(key, (n, FRAMES, 7))
        link_ok = (topology.link == topo.LINK_OPEN) & (topology.layout_class != topo.LAYOUT_HUGE)
        part_ok = topology.part_kind == topo.PART_ACROSS
        exists = jnp.stack((link_ok, part_ok[:, 0], part_ok[:, 1]), axis=1)
        probability = jnp.asarray([self.link_probability, self.partition_probability, self.partition_probability])
        cx = jnp.stack((layout.door_line[:, 0] + t, topology.part_line[:, 0], topology.part_line[:, 1]), axis=1)
        cy = jnp.stack((layout.door_y[:, 0], topology.part_gap[:, 0], topology.part_gap[:, 1]), axis=1)
        depth = jnp.broadcast_to(jnp.asarray([t, 0.5 * t, 0.5 * t]), (n, FRAMES))
        open_half = jnp.stack((0.5 * topology.gap_width[:, 0], jnp.full((n,), 0.5 * self.partition_door_width),
                               jnp.full((n,), 0.5 * self.partition_door_width)), axis=1)
        # A frame without a header always has jambs
        jamb = u[..., 1] < self.jamb_probability
        header = u[..., 2] < self.header_probability
        jamb = jamb | ~header
        lvl = u[..., 6] if self.uniform else jnp.broadcast_to(jnp.clip(level, 0.0, 1.0)[:, None], (n, FRAMES))
        need, front, _ = need_width(half, self.clearance)
        slack = u[..., 3] * (self.slack_easy + (self.slack_hard - self.slack_easy) * lvl)
        width = jnp.minimum(need[:, None] + slack, 2.0 * open_half)
        if self.force_probability > 0.0:
            width = rotate_widths(jax.random.fold_in(key, 1), half, self.clearance, self.force_probability, width, open_half)
        # Drop the jambs when the gap fills the doorway
        jamb = jamb & (width < 2.0 * open_half - 0.02)
        width = jnp.where(jamb, width, 2.0 * open_half)
        low = self.header_easy + (self.header_hard - self.header_easy) * lvl
        height = jnp.where(header, low + u[..., 4] * self.header_span, jnp.inf)
        header_depth = depth + u[..., 5] * self.header_extra * lvl
        reach_x = jnp.maximum(depth, jnp.where(header, header_depth, 0.0)) + KEEP
        reach_y = open_half + t + KEEP
        dx = jnp.abs(points[:, None, :, 0] - cx[:, :, None])
        dy = jnp.abs(points[:, None, :, 1] - cy[:, :, None])
        clear = ~jnp.any((dx < reach_x[..., None]) & (dy < reach_y[..., None]), axis=-1)
        active = exists & (u[..., 0] < probability[None, :]) & clear
        jamb, header = jamb & active, header & active
        needed = internal_state[arena_task.VIA_NEEDED_KEY]
        route = active & jnp.stack((jnp.ones((n,), dtype=bool), needed[:, 0], needed[:, 1]), axis=1)
        return {ACTIVE_KEY: active, JAMB_KEY: jamb, HEADER_KEY: header, ROUTE_KEY: route,
                CENTRE_KEY: jnp.stack((cx, cy), axis=-1), DEPTH_KEY: depth, OPEN_KEY: open_half,
                WIDTH_KEY: jnp.where(jamb, width, 2.0 * open_half), HEIGHT_KEY: jnp.where(header, height, jnp.inf),
                HEADER_DEPTH_KEY: header_depth, FORCED_KEY: jamb & (width < front[:, None]),
                SIDE_KEY: jnp.zeros((n, FRAMES)), PASSED_KEY: jnp.zeros((n, FRAMES), dtype=jnp.int32),
                REACHED_KEY: jnp.zeros((n, FRAMES), dtype=bool), TURN_SUM_KEY: jnp.zeros((n,)), TURN_N_KEY: jnp.zeros((n,)),
                HEAD_SUM_KEY: jnp.zeros((n,)), HEAD_N_KEY: jnp.zeros((n,)), TOUCH_KEY: jnp.zeros((n,), dtype=jnp.int32)}

    def jamb_boxes(self, state: Mapping[str, jax.Array]) -> Tuple[jax.Array, jax.Array, jax.Array]:
        from forget_me_not.environments.jax.arena import PARK_HALF, PARK_Z

        t = self.wall_thickness
        centre, depth, open_half, width = state[CENTRE_KEY], state[DEPTH_KEY], state[OPEN_KEY], state[WIDTH_KEY]
        on = state[JAMB_KEY]
        cx, cy = centre[..., 0], centre[..., 1]
        z_centre, z_half = 0.5 * (self.wall_height - self.pit_depth), 0.5 * (self.wall_height + self.pit_depth)
        boxes, halves = [], []
        for sign in (-1.0, 1.0):
            inner = cy + sign * 0.5 * width
            outer = cy + sign * (open_half + t)
            mid = 0.5 * (inner + outer)
            half_len = 0.5 * jnp.abs(outer - inner)
            boxes.append(jnp.stack((cx, mid, jnp.full(cx.shape, z_centre)), axis=-1))
            halves.append(jnp.stack((depth, half_len, jnp.full(cx.shape, z_half)), axis=-1))
        # Jamb slot = 2 * frame + side
        centres = jnp.stack(boxes, axis=2).reshape(cx.shape[0], JAMB_SLOTS, 3)
        halves = jnp.stack(halves, axis=2).reshape(cx.shape[0], JAMB_SLOTS, 3)
        used = jnp.repeat(on, 2, axis=1)
        parked = jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), centres.shape)
        return (jnp.where(used[..., None], centres, parked), jnp.where(used[..., None], halves, PARK_HALF),
                jnp.zeros(used.shape))

    def header_boxes(self, state: Mapping[str, jax.Array]) -> Tuple[jax.Array, jax.Array, jax.Array]:
        from forget_me_not.environments.jax.arena import PARK_HALF, PARK_Z

        centre, on = state[CENTRE_KEY], state[HEADER_KEY]
        height = jnp.where(on, state[HEIGHT_KEY], 0.0)
        z = height + 0.5 * self.header_thickness
        centres = jnp.stack((centre[..., 0], centre[..., 1], z), axis=-1)
        halves = jnp.stack((state[HEADER_DEPTH_KEY], state[OPEN_KEY] + self.wall_thickness,
                            jnp.full(z.shape, 0.5 * self.header_thickness)), axis=-1)
        parked = jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), centres.shape)
        return jnp.where(on[..., None], centres, parked), jnp.where(on[..., None], halves, PARK_HALF), jnp.zeros(on.shape)

    def place(self, mjx_model: Any, data: Any, state: Mapping[str, jax.Array]) -> Tuple[Any, Any]:
        from forget_me_not.environments.jax.arena import yaw_matrix, yaw_quat_wxyz
        from forget_me_not.environments.jax.terrain import _per_world

        jc, jh, jy = self.jamb_boxes(state)
        hc, hh, hy = self.header_boxes(state)
        ids = np.concatenate((self.jamb_ids, self.header_ids))
        centre, half, yaw = (jnp.concatenate(pair, axis=1) for pair in ((jc, hc), (jh, hh), (jy, hy)))
        num_envs = centre.shape[0]
        mjx_model = mjx_model.tree_replace({
            "geom_pos": _per_world(mjx_model.geom_pos, num_envs).at[:, ids].set(centre),
            "geom_size": _per_world(mjx_model.geom_size, num_envs).at[:, ids].set(half),
            "geom_quat": _per_world(mjx_model.geom_quat, num_envs).at[:, ids].set(yaw_quat_wxyz(yaw)),
        })
        data = data.replace(geom_xpos=data.geom_xpos.at[:, ids].set(centre), geom_xmat=data.geom_xmat.at[:, ids].set(yaw_matrix(yaw)))
        return mjx_model, data

    def header_touch(self, geometry: Mapping[str, Any], state: Mapping[str, jax.Array], radii: Any) -> Tuple[jax.Array, jax.Array]:
        from forget_me_not.environments.jax.body_touch import footprint_touches_boxes
        from forget_me_not.environments.jax.distractors import segment_box_distance

        centre, half, yaw = self.header_boxes(state)
        on = state[HEADER_KEY]
        distance = segment_box_distance(geometry["start"][:, :, None, :], geometry["end"][:, :, None, :], centre[:, None],
                                        jnp.cos(yaw)[:, None], jnp.sin(yaw)[:, None], half[:, None])
        robot = jnp.any((distance < jnp.asarray(radii)[None, :, None]) & on[:, None, :], axis=(1, 2))
        box = jnp.zeros_like(robot)
        footprint = geometry.get("footprint")
        if footprint is not None:
            plan = footprint_touches_boxes(footprint, centre, half, yaw)
            height = (footprint.z_low[:, None] < centre[..., 2] + half[..., 2]) & (footprint.z_high[:, None] > centre[..., 2] - half[..., 2])
            box = geometry["attached"] & jnp.any(plan & height & on, axis=1)
        return robot, box

    def jamb_touch(self, geometry: Mapping[str, Any], state: Mapping[str, jax.Array], radii: Any) -> Tuple[jax.Array, jax.Array]:
        from forget_me_not.environments.jax.body_touch import capsules_touch_boxes, footprint_touches_boxes

        centre, half, yaw = self.jamb_boxes(state)
        robot = capsules_touch_boxes(geometry["start"], geometry["end"], radii, centre, half, yaw)
        box = jnp.zeros_like(robot)
        footprint = geometry.get("footprint")
        if footprint is not None:
            box = geometry["attached"] & jnp.any(footprint_touches_boxes(footprint, centre, half, yaw), axis=1)
        return robot, box

    def turn_zone_mask(self, state: Mapping[str, jax.Array], root_xy: jax.Array, in_arms: jax.Array) -> jax.Array:
        rel = root_xy[:, None, :] - state[CENTRE_KEY]
        near = (jnp.abs(rel[..., 0]) <= self.turn_zone) & (jnp.abs(rel[..., 1]) <= state[OPEN_KEY] + 0.5)
        return in_arms & jnp.any(near & state[FORCED_KEY] & state[ROUTE_KEY], axis=1)

    def turn_commands(self, state: Mapping[str, Any], root_xy: jax.Array, yaw: jax.Array, in_arms: jax.Array, heading_gain: float,
                      max_yaw: float) -> Dict[str, jax.Array]:
        """Inside the turn zone, command a sideways heading and cap the speed of both commands."""
        from forget_me_not.environments.jax import commands as commands_module
        from forget_me_not.environments.jax.terminations import wrap_to_pi

        zone = self.turn_zone_mask(state, root_xy, in_arms)
        target = jnp.where(jnp.sin(yaw) >= 0.0, 0.5 * np.pi, -0.5 * np.pi)
        rate = jnp.clip(heading_gain * wrap_to_pi(target - yaw), -max_yaw, max_yaw)
        out = {}
        for key in (commands_module.COMMANDS_KEY, commands_module.WAYPOINT_COMMANDS_KEY):
            cmd = state[key]
            speed = jnp.sqrt(jnp.sum(cmd[:, :2] * cmd[:, :2], axis=-1))
            cap = jnp.minimum(1.0, self.turn_speed / jnp.maximum(speed, 1e-6))
            lin = jnp.where(zone[:, None], cmd[:, :2] * cap[:, None], cmd[:, :2])
            out[key] = jnp.concatenate([lin, jnp.where(zone, rate, cmd[:, 2])[:, None]], axis=-1)
        return out

    def step(self, state: Mapping[str, Any], root_xy: jax.Array, yaw: jax.Array, head_top: jax.Array, in_arms: jax.Array,
             touch_robot: jax.Array, touch_box: jax.Array) -> Dict[str, jax.Array]:
        centre = state[CENTRE_KEY]
        active = state[ACTIVE_KEY]
        rel = root_xy[:, None, :] - centre
        side = jnp.where(rel[..., 0] >= 0.0, 1.0, -1.0)
        prev = state[SIDE_KEY]
        gap = jnp.where(state[JAMB_KEY], 0.5 * state[WIDTH_KEY], state[OPEN_KEY]) + PASS_BAND
        crossed = active & (prev != 0.0) & (side != prev) & (jnp.abs(rel[..., 1]) <= gap)
        boxed = crossed & in_arms[:, None]
        bits = jnp.where(boxed, 2, jnp.where(crossed, 1, 0)).astype(jnp.int32)
        reached = state[REACHED_KEY] | (active & (rel[..., 0] * rel[..., 0] + rel[..., 1] * rel[..., 1] <= REACH_RADIUS * REACH_RADIUS))
        forced = boxed & state[FORCED_KEY]
        turn = jnp.abs(jnp.sin(yaw))
        under = crossed & state[HEADER_KEY]
        clearance = jnp.where(state[HEADER_KEY], state[HEIGHT_KEY], 0.0) - head_top[:, None]
        return {SIDE_KEY: jnp.where(active, side, 0.0), PASSED_KEY: state[PASSED_KEY] | bits, REACHED_KEY: reached,
                TURN_SUM_KEY: state[TURN_SUM_KEY] + jnp.sum(jnp.where(forced, turn[:, None], 0.0), axis=1),
                TURN_N_KEY: state[TURN_N_KEY] + jnp.sum(forced, axis=1).astype(jnp.float32),
                HEAD_SUM_KEY: state[HEAD_SUM_KEY] + jnp.sum(jnp.where(under, clearance, 0.0), axis=1),
                HEAD_N_KEY: state[HEAD_N_KEY] + jnp.sum(under, axis=1).astype(jnp.float32),
                TOUCH_KEY: (touch_robot.astype(jnp.int32) + 2 * touch_box.astype(jnp.int32)).astype(jnp.int32)}

    @staticmethod
    def update_rates(state: Mapping[str, Any], done: jax.Array, episode_length: jax.Array, frame_end: jax.Array,
                     episodes: float) -> Dict[str, jax.Array]:
        completed = done & (episode_length > 0)
        route = state[ROUTE_KEY] & completed[:, None]
        jamb_route = route & state[JAMB_KEY]
        passed = state[PASSED_KEY]
        has_frame = completed & jnp.any(route, axis=1)
        box_end = frame_end & ((state[TOUCH_KEY] & 2) > 0)
        sums = {
            "narrow_reach_rate": (route & state[REACHED_KEY], route),
            "narrow_pass_out_rate": (route & ((passed & 1) > 0), route),
            "narrow_pass_box_rate": (route & ((passed & 2) > 0), route),
            "narrow_forced_pass_rate": (jamb_route & state[FORCED_KEY] & ((passed & 2) > 0), jamb_route & state[FORCED_KEY]),
            "narrow_header_pass_rate": (route & state[HEADER_KEY] & (passed > 0), route & state[HEADER_KEY]),
            "narrow_touch_rate": (has_frame & frame_end, has_frame),
            "narrow_touch_box_rate": (has_frame & box_end, has_frame),
        }
        count = jnp.sum(completed)
        weight = jnp.where(count > 0, jnp.minimum(count / episodes, 1.0), 0.0)
        out = {}
        for key, (num, den) in sums.items():
            num_s, den_s = jnp.sum(num.astype(jnp.float32)), jnp.sum(den.astype(jnp.float32))
            out[key] = jnp.where(den_s > 0, state[key] + weight * (num_s / jnp.maximum(den_s, 1.0) - state[key]), state[key])
        for key, (total, n) in (("narrow_turn_at_forced", (TURN_SUM_KEY, TURN_N_KEY)), ("narrow_head_clearance", (HEAD_SUM_KEY, HEAD_N_KEY))):
            num_s = jnp.sum(jnp.where(completed, state[total], 0.0))
            den_s = jnp.sum(jnp.where(completed, state[n], 0.0))
            out[key] = jnp.where(den_s > 0, state[key] + weight * (num_s / jnp.maximum(den_s, 1.0) - state[key]), state[key])
        return out


def log_terms(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    active, jamb, header = internal_state[ACTIVE_KEY], internal_state[JAMB_KEY], internal_state[HEADER_KEY]
    route = internal_state[ROUTE_KEY]

    def per_world(mask):
        return jnp.mean(jnp.sum(mask, axis=1).astype(jnp.float32))

    def mean_of(value, mask):
        return jnp.sum(jnp.where(mask, value, 0.0)) / jnp.maximum(jnp.sum(mask), 1).astype(jnp.float32)

    terms = {"narrow_frames": per_world(active), "narrow_jambs": per_world(jamb), "narrow_headers": per_world(header),
             "narrow_forced": per_world(internal_state[FORCED_KEY]), "narrow_route_frames": per_world(route),
             "narrow_width": mean_of(internal_state[WIDTH_KEY], jamb), "narrow_height": mean_of(internal_state[HEIGHT_KEY], header)}
    terms.update({key: internal_state[key] for key in RATE_KEYS})
    return terms


def narrow_rel_b(view: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the door frames relative to the robot. This is a privileged critic observation."""
    from forget_me_not.environments.jax.terminations import get_euler_xyz

    active = internal_state[ACTIVE_KEY]
    robot_yaw = get_euler_xyz(view.base_quat)[2]
    cosine, sine = jnp.cos(robot_yaw)[:, None], jnp.sin(robot_yaw)[:, None]
    d = internal_state[CENTRE_KEY] - view.root_pos[:, None, :2]
    rel_x = cosine * d[..., 0] + sine * d[..., 1]
    rel_y = cosine * d[..., 1] - sine * d[..., 0]
    jamb, header = internal_state[JAMB_KEY], internal_state[HEADER_KEY]
    width = jnp.minimum(internal_state[WIDTH_KEY], 2.0)
    height = jnp.where(header, 5.0 * (internal_state[HEIGHT_KEY] - 1.2), 0.0)
    features = jnp.stack((jnp.ones_like(rel_x), 0.1 * rel_x, 0.1 * rel_y, jnp.broadcast_to(cosine, rel_x.shape),
                          jnp.broadcast_to(-sine, rel_x.shape), jamb.astype(jnp.float32), width, header.astype(jnp.float32), height), axis=-1)
    features = jnp.where(active[..., None], features, 0.0)
    return features.reshape(features.shape[0], -1)


OBS_PER_FRAME = 9
TERMS = {"arena_narrow_rel_b": narrow_rel_b}
PRIVILEGED_TERMS = ("arena_narrow_rel_b",)
