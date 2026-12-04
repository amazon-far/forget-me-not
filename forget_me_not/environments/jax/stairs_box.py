from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax import commands as commands_module
from forget_me_not.environments.jax.stairs import LANDING, START, StairsHeightQuery, StairsTerrain
from forget_me_not.environments.jax.terminations import get_euler_xyz, wrap_to_pi
from forget_me_not.environments.jax.terrain import FIRST_STONE, PIT_DEPTH, _per_world, read_box_model
from forget_me_not.managers.command.terms.stairs_box import uses_stage_latch  # noqa: F401 - re-exported for env.py
from forget_me_not.managers.command.terms.stairs_box import APPROACH, CARRY, DONE, LIFT, PLACE, SAME_SURFACE, TURN, WALK_BACK, WALK_FORWARD, PAD_CORNER_SIGNS, FOOTPRINT_GRID, BoxTaskParams

TERM_FUNC = "TerrainStairsBox"
COMMAND_FUNC = "StairsBoxCommand"

STAGE_KEY = "box_stage"
HOLD_STEPS_KEY = "box_hold_steps"
PLACE_STEPS_KEY = "box_place_steps"
STARTED_HOLDING_KEY = "box_started_holding"
LIFT_POINTS_KEY = "box_lift_points"
TURN_POINTS_KEY = "box_turn_points"
PLACE_POINTS_KEY = "box_place_points"
LIFT_BOX_KEY = "box_lift_box"
PLACE_BOX_KEY = "box_place_box"
STAGE_STEPS_KEY = "box_stage_steps"
STATE_KEYS = (STAGE_KEY, HOLD_STEPS_KEY, PLACE_STEPS_KEY, STARTED_HOLDING_KEY, LIFT_POINTS_KEY, TURN_POINTS_KEY, PLACE_POINTS_KEY, LIFT_BOX_KEY, PLACE_BOX_KEY, STAGE_STEPS_KEY)
MASS_LEVEL_KEY = "box_mass_level"
MASS_STREAK_KEY = "box_mass_streak"
STAGE_DONE_KEY = "box_stage_done"
HELPER_LEVEL_KEY = "box_helper_level"
HELPER_STREAK_KEY = "box_helper_streak"
START_TYPE_KEY = "box_start_type"
START_TYPES = ("spawn", "lift", "rising", "hold")
TYPE_SPAWN, TYPE_LIFT, TYPE_RISING, TYPE_HOLD = range(4)
START_FAIL_KEYS = tuple(f"box_start_fail_{name}" for name in START_TYPES)


def is_stairs_box(config: Any) -> bool:
    return str(config.terrain.terrain_term.func).split(":")[-1] == TERM_FUNC


class StairsBoxHeightQuery(StairsHeightQuery):
    """Height query of the staircase whose stair surface leaves out the pedestals."""


@dataclasses.dataclass(frozen=True)
class StairsBoxTerrain(StairsTerrain):
    """Staircase terrain with a lift pedestal and a place pedestal after the stair boxes."""

    pedestal_height: float
    pedestal_half_x: float
    pedestal_half_y: float
    lift_offset: float
    setback: float
    place_x: float
    turn_top_offset: float

    NUM_EXTRA_BOXES = 2

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel) -> StairsBoxTerrain:
        cfg = config.terrain.terrain_term
        fields = cls._fields_from_config(config, mj_model)
        fields.update(
            pedestal_height=float(cfg.box_pedestal_height),
            pedestal_half_x=0.5 * float(cfg.box_pedestal_size[0]),
            pedestal_half_y=0.5 * float(cfg.box_pedestal_size[1]),
            lift_offset=float(cfg.box_lift_offset),
            setback=float(cfg.box_pedestal_setback),
            place_x=float(cfg.box_place_x),
            turn_top_offset=float(cfg.box_turn_top_offset),
        )
        return cls(**fields)

    @property
    def num_stair_boxes(self) -> int:
        return FIRST_STONE + self.num_treads

    def generate(self, difficulty: jax.Array, noise: jax.Array, path_noise: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        positions, half_sizes = super().generate(difficulty, noise, path_noise)
        landing_nosing = positions[:, LANDING, 0] - half_sizes[:, LANDING, 0]
        landing_top = positions[:, LANDING, 2] + half_sizes[:, LANDING, 2]
        lift_top = landing_top + self.pedestal_height
        centre = jnp.full_like(lift_top, self.centre_y)
        lift_position = jnp.stack([landing_nosing + (self.lift_offset + self.setback), centre, (lift_top - PIT_DEPTH) / 2.0], axis=-1)
        lift_half = jnp.stack([jnp.full_like(lift_top, self.pedestal_half_x), jnp.full_like(lift_top, self.pedestal_half_y), (lift_top + PIT_DEPTH) / 2.0], axis=-1)
        place_top = jnp.full_like(landing_top, self.pedestal_height)
        place_position = jnp.stack([jnp.full_like(place_top, self.place_x - self.setback), centre, (place_top - PIT_DEPTH) / 2.0], axis=-1)
        place_half = jnp.stack([jnp.full_like(place_top, self.pedestal_half_x), jnp.full_like(place_top, self.pedestal_half_y), (place_top + PIT_DEPTH) / 2.0], axis=-1)
        positions = jnp.concatenate([positions, lift_position[:, None], place_position[:, None]], axis=1)
        half_sizes = jnp.concatenate([half_sizes, lift_half[:, None], place_half[:, None]], axis=1)
        return positions, half_sizes

    def height_query(self, mjx_model: Any, num_envs: int) -> StairsBoxHeightQuery:
        return StairsBoxHeightQuery(*self.read_boxes(mjx_model, num_envs), num_stair_boxes=self.num_stair_boxes)

    def stone_columns(self, mjx_model: Any, num_envs: int) -> jax.Array:
        return _per_world(mjx_model.geom_pos, num_envs)[:, self.box_geom_ids[FIRST_STONE : self.num_stair_boxes], :2]

    def task_points(self, mjx_model: Any, num_envs: int) -> Dict[str, jax.Array]:
        positions, half_sizes = read_box_model(mjx_model, self.box_geom_ids, num_envs)
        return task_points_from_boxes(positions, half_sizes, self.num_stair_boxes, self.setback, self.centre_y, self.turn_top_offset)


def task_points_from_boxes(positions: jax.Array, half_sizes: jax.Array, lift: int, setback: float, centre_y: float, turn_top_offset: float) -> Dict[str, jax.Array]:
    place = lift + 1
    lift_top = positions[:, lift, 2] + half_sizes[:, lift, 2]
    place_top = positions[:, place, 2] + half_sizes[:, place, 2]
    landing_nosing = positions[:, LANDING, 0] - half_sizes[:, LANDING, 0]
    landing_top = positions[:, LANDING, 2] + half_sizes[:, LANDING, 2]
    centre = jnp.full_like(lift_top, centre_y)
    return {
        "lift_box": jnp.stack([positions[:, lift, 0] - setback, centre, lift_top], axis=-1),
        "place_box": jnp.stack([positions[:, place, 0] + setback, centre, place_top], axis=-1),
        "landing_nosing": jnp.stack([landing_nosing, centre, landing_top], axis=-1),
        "top_turn": jnp.stack([landing_nosing + turn_top_offset, centre, landing_top], axis=-1),
    }


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BoxView:
    box_pos: jax.Array
    box_quat: jax.Array
    box_lin_vel: jax.Array
    box_ang_vel: jax.Array
    half: jax.Array
    rel: jax.Array
    axes_rel: jax.Array
    vel_rel: jax.Array
    bottom: jax.Array
    up: jax.Array
    support: jax.Array
    palm_local: jax.Array
    yaw: jax.Array
    pad_depth: Any = None  # [N, 2]


def _cross(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.stack(
        [a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]],
        axis=-1,
    )


def quat_rotate_xyzw(quat: jax.Array, vec: jax.Array) -> jax.Array:
    xyz, w = quat[..., :3], quat[..., 3:4]
    t = 2.0 * _cross(xyz, vec)
    return vec + w * t + _cross(xyz, t)


def quat_rotate_inverse_xyzw(quat: jax.Array, vec: jax.Array) -> jax.Array:
    xyz, w = quat[..., :3], quat[..., 3:4]
    t = 2.0 * _cross(xyz, vec)
    return vec - w * t + _cross(xyz, t)


def yaw_of(quat: jax.Array) -> jax.Array:
    _, _, yaw = get_euler_xyz(quat)
    return wrap_to_pi(yaw)


def yaw_frame(vec: jax.Array, yaw: jax.Array) -> jax.Array:
    cos_yaw, sin_yaw = jnp.cos(yaw), jnp.sin(yaw)
    return jnp.stack([cos_yaw * vec[:, 0] + sin_yaw * vec[:, 1], -sin_yaw * vec[:, 0] + cos_yaw * vec[:, 1], vec[:, 2]], axis=-1)


def box_axes(quat: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    axis_x = jnp.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], axis=-1)
    axis_z = jnp.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1)
    z_row = jnp.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1)
    return axis_x, axis_z, z_row


def pad_depth(
    box_pos: jax.Array,
    box_quat: jax.Array,
    wrist_pos: jax.Array,
    wrist_quat: jax.Array,
    half: jax.Array,
    palm_offsets: jax.Array,
    pad_half: jax.Array,
) -> jax.Array:
    """Return each palm pad's deepest corner inside the side slab. Shape [N, 2]."""
    num = wrist_pos.shape[0]
    signs = jnp.asarray(PAD_CORNER_SIGNS, dtype=wrist_pos.dtype)
    corners = palm_offsets[:, None, :] + signs[None, :, :] * pad_half[None, None, :]
    corners = jnp.broadcast_to(corners[None], (num, 2, 8, 3))
    world = wrist_pos[:, :, None, :] + quat_rotate_xyzw(jnp.broadcast_to(wrist_quat[:, :, None, :], (num, 2, 8, 4)), corners)
    local = quat_rotate_inverse_xyzw(jnp.broadcast_to(box_quat[:, None, None, :], (num, 2, 8, 4)), world - box_pos[:, None, None, :])
    side = jnp.array([1.0, -1.0], dtype=local.dtype)
    over = (jnp.abs(local[..., 0]) <= half[0]) & (jnp.abs(local[..., 2]) <= half[2]) & (local[..., 1] * side[None, :, None] > 0.0)
    depth = half[1] - jnp.abs(local[..., 1])
    return jnp.max(jnp.where(over, depth, jnp.full_like(depth, -1.0)), axis=-1)


def compute_box_view(
    box_state: jax.Array,
    root_state: jax.Array,
    wrist_pos: jax.Array,
    wrist_quat: jax.Array,
    half: jax.Array,
    palm_offsets: jax.Array,
    support: jax.Array,
    pad_half: jax.Array | None = None,
) -> BoxView:
    box_pos, box_quat, lin_vel, ang_vel = box_state[:, 0:3], box_state[:, 3:7], box_state[:, 7:10], box_state[:, 10:13]
    yaw = yaw_of(root_state[:, 3:7])
    rel = yaw_frame(box_pos - root_state[:, :3], yaw)
    axis_x, axis_z, z_row = box_axes(box_quat)
    axes_rel = jnp.concatenate([yaw_frame(axis_x, yaw), yaw_frame(axis_z, yaw)], axis=-1)
    vel_rel = jnp.concatenate([yaw_frame(lin_vel, yaw), yaw_frame(ang_vel, yaw)], axis=-1)
    bottom = box_pos[:, 2] - (jnp.abs(z_row[:, 0]) * half[0] + jnp.abs(z_row[:, 1]) * half[1] + jnp.abs(z_row[:, 2]) * half[2])
    offsets = jnp.broadcast_to(palm_offsets[None], (wrist_pos.shape[0], 2, 3))
    palm_pos = wrist_pos + quat_rotate_xyzw(wrist_quat, offsets)
    palm_local = quat_rotate_inverse_xyzw(jnp.broadcast_to(box_quat[:, None, :], (box_quat.shape[0], 2, 4)), palm_pos - box_pos[:, None, :])
    pads = None if pad_half is None else pad_depth(box_pos, box_quat, wrist_pos, wrist_quat, half, palm_offsets, pad_half)
    return BoxView(box_pos, box_quat, lin_vel, ang_vel, half, rel, axes_rel, vel_rel, bottom, z_row[:, 2], support, palm_local, yaw, pads)


def palm_clearance(view: BoxView) -> jax.Array:
    outside = jnp.maximum(jnp.abs(view.palm_local) - view.half[None, None, :], 0.0)
    return jnp.sqrt(jnp.sum(outside * outside, axis=-1))


def grasp_targets(half: jax.Array, grasp_x: float, palm_thickness: float) -> jax.Array:
    y = half[1] + palm_thickness
    zero = jnp.zeros_like(y)
    return jnp.stack([jnp.stack([zero + grasp_x, y, zero]), jnp.stack([zero + grasp_x, -y, zero])])


def _norm(vec: jax.Array, axis: int = -1) -> jax.Array:
    return jnp.sqrt(jnp.sum(vec * vec, axis=axis))


def advance(
    params: BoxTaskParams,
    carry: jax.Array,
    view: BoxView,
    phase: jax.Array,
    stage: jax.Array,
    hold_steps: jax.Array,
    place_steps: jax.Array,
    arrived: jax.Array,
    lift_box: jax.Array,
    place_box: jax.Array,
) -> Dict[str, jax.Array]:
    half_z = view.half[2]
    in_carry_pose = _norm(view.rel - carry[None, :], axis=1) <= params.hold_tolerance
    lifted = (phase == LIFT) & (view.bottom - (lift_box[:, 2] - half_z) >= params.lift_height) & in_carry_pose
    hold_steps = jnp.where(lifted, hold_steps + 1, jnp.zeros_like(hold_steps))
    placing = (phase == CARRY) & (stage == PLACE)
    resting = (
        (jnp.max(jnp.abs(view.box_pos[:, :2] - place_box[:, :2]), axis=1) <= params.place_footprint)
        & (jnp.abs(view.bottom - (place_box[:, 2] - half_z)) <= params.place_height_tolerance)
        & (_norm(view.box_lin_vel, axis=1) <= params.place_speed)
        & (view.up >= math.cos(params.place_tilt))
    )
    released = jnp.all(palm_clearance(view) >= params.release_distance, axis=1)
    place_steps = jnp.where(placing & resting & released, place_steps + 1, jnp.zeros_like(place_steps))
    facing = jnp.abs(wrap_to_pi(jnp.full_like(view.yaw, math.pi) - view.yaw)) <= params.turn_tolerance
    picked = (phase == LIFT) & (hold_steps >= params.lift_steps)
    # Stage 1 trains the reach only, so the phase stays at the lift
    if params.training_stage == 1:
        picked = jnp.zeros_like(picked)
    out = {
        "hold_steps": hold_steps,
        "place_steps": place_steps,
        "at_box": (phase == APPROACH) & arrived,
        "picked": picked,
        "to_turn": (phase == CARRY) & (stage == WALK_BACK) & arrived,
        "turned": (phase == CARRY) & (stage == TURN) & facing,
        "to_place": (phase == CARRY) & (stage == WALK_FORWARD) & arrived,
        "done": placing & (place_steps >= params.place_steps),
    }
    if params.training_stage == 2:
        # Stage 2 trains the lift only, so a lifted box is held in place
        for key in ("to_turn", "turned", "to_place", "done"):
            out[key] = jnp.zeros_like(out[key])
    return out


def footprint_xy(box_pos: jax.Array, box_quat: jax.Array, half: jax.Array) -> jax.Array:
    local = jnp.asarray(FOOTPRINT_GRID, dtype=box_pos.dtype) * half[None, :]
    n, k = box_pos.shape[0], local.shape[0]
    world = box_pos[:, None, :] + quat_rotate_xyzw(jnp.broadcast_to(box_quat[:, None, :], (n, k, 4)), jnp.broadcast_to(local[None], (n, k, 3)))
    return world[..., :2]


def stage_complete(params: BoxTaskParams, out: Mapping[str, jax.Array], turn_at_bottom: bool = True) -> jax.Array:
    if params.training_stage == 2:
        return out["picked"]
    if params.training_stage == 3:
        return out["turned"]
    if params.training_stage == 4:
        return out["to_turn"] if turn_at_bottom else out["to_place"]
    if params.training_stage == 0:
        return out["done"]
    return jnp.zeros_like(out["picked"])


def end_transitions(params: BoxTaskParams, out: Mapping[str, jax.Array], turn_at_bottom: bool = True) -> Dict[str, jax.Array]:
    if params.training_stage == 3:
        off = ("to_place", "done")
    elif params.training_stage == 4:
        off = ("to_turn", "turned", "to_place", "done") if turn_at_bottom else ("to_place", "done")
    else:
        return dict(out)
    return {key: (jnp.zeros_like(value) if key in off else value) for key, value in out.items()}


def hold_start_places(draw: jax.Array, hold_start: jax.Array, at_turn_share: float) -> jax.Array:
    return hold_start & (draw < at_turn_share)


def carry_box_position(root_pos: jax.Array, yaw: jax.Array, carry: jax.Array) -> jax.Array:
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    offset = jnp.stack([c * carry[0] - s * carry[1], s * carry[0] + c * carry[1], jnp.broadcast_to(carry[2], yaw.shape)], axis=-1)
    return root_pos + offset


def curriculum_phase(phase: jax.Array, stage_done: jax.Array, truncated: jax.Array) -> jax.Array:
    return jnp.where(stage_done & truncated, jnp.full_like(phase, DONE), jnp.minimum(phase, CARRY))


def curriculum_excluded(params: BoxTaskParams, started_backward: jax.Array) -> jax.Array:
    if params.stage_curriculum_starts not in ("spawn", "all"):
        raise ValueError(f"stage_curriculum_starts must be 'spawn' or 'all', got {params.stage_curriculum_starts!r}")
    if params.stage_curriculum and params.stage_curriculum_starts == "all":
        return jnp.zeros_like(started_backward)
    return started_backward


def lift_assist(params: BoxTaskParams, mass: float, gravity: float, view: BoxView, phase: jax.Array, started_at_box: jax.Array,
                episode_length: jax.Array) -> jax.Array:
    if params.lift_assist_steps <= 0 or params.lift_assist_fraction <= 0.0 or view.pad_depth is None:
        return jnp.zeros_like(view.box_pos)
    fade = jnp.maximum(1.0 - episode_length.astype(view.bottom.dtype) / float(params.lift_assist_steps), 0.0)
    pressing = jnp.all(view.pad_depth >= params.lift_assist_press, axis=1)
    active = (started_at_box & ((phase == LIFT) | (phase == CARRY)) & pressing).astype(view.bottom.dtype) * fade
    up = jnp.stack([jnp.zeros_like(fade), jnp.zeros_like(fade), jnp.full_like(fade, gravity * params.lift_assist_fraction)], axis=-1)
    return mass * up * active[:, None]


def rise_assist(params: BoxTaskParams, mass: float, gravity: float, view: BoxView, lift_box: jax.Array, phase: jax.Array,
                started_holding: jax.Array, episode_length: jax.Array) -> jax.Array:
    """Return the world force and torque of the rise helper. Shape [N, 6]."""
    t = episode_length.astype(view.bottom.dtype)
    rise = jnp.clip(t / float(max(params.rise_steps, 1)), 0.0, 1.0) * params.rise_height
    fade = jnp.clip(1.0 - (t - float(params.rise_steps + params.rise_hold_steps)) / float(max(params.rise_fade_steps, 1)), 0.0, 1.0)
    reference = lift_box + jnp.stack([jnp.zeros_like(rise), jnp.zeros_like(rise), rise], axis=-1)
    error = reference - view.box_pos
    near = _norm(error, axis=1) <= params.assist_reach
    active = (started_holding & ((phase == LIFT) | (phase == CARRY)) & near).astype(view.bottom.dtype) * fade
    weight = jnp.stack([jnp.zeros_like(fade), jnp.zeros_like(fade), jnp.full_like(fade, gravity)], axis=-1)
    force = mass * (weight + params.rise_stiffness * error - params.rise_damping * view.box_lin_vel)
    sign = jnp.where(view.box_quat[:, 3:4] < 0.0, -1.0, 1.0)
    rotation = 2.0 * sign * view.box_quat[:, 0:3]
    half2 = view.half * view.half
    inertia = jnp.broadcast_to(mass / 3.0 * jnp.stack([half2[1] + half2[2], half2[0] + half2[2], half2[0] + half2[1]]), view.box_pos.shape)
    torque = inertia * (-params.rise_rot_stiffness * rotation - params.rise_rot_damping * view.box_ang_vel)
    return jnp.concatenate([force, torque], axis=-1) * active[:, None]


def assist_force(params: BoxTaskParams, mass: float, gravity: float, view: BoxView, root_lin_vel: jax.Array, carry: jax.Array, phase: jax.Array,
                 started_holding: jax.Array, episode_length: jax.Array, started_at_box: jax.Array | None = None) -> jax.Array:
    extra = jnp.zeros_like(view.box_pos) if started_at_box is None else lift_assist(params, mass, gravity, view, phase, started_at_box, episode_length)
    # A rising start gets its helper from rise_assist
    if params.hold_start_assist_steps <= 0 or params.hold_start_rising:
        return extra
    fade = jnp.maximum(1.0 - episode_length.astype(view.bottom.dtype) / float(params.hold_start_assist_steps), 0.0)
    error_rel = carry[None, :] - view.rel
    cos_yaw, sin_yaw = jnp.cos(view.yaw), jnp.sin(view.yaw)
    error = jnp.stack([cos_yaw * error_rel[:, 0] - sin_yaw * error_rel[:, 1], sin_yaw * error_rel[:, 0] + cos_yaw * error_rel[:, 1], error_rel[:, 2]], axis=-1)
    velocity = view.box_lin_vel - root_lin_vel
    pull = params.assist_stiffness * error - params.assist_damping * velocity
    lift = jnp.stack([jnp.zeros_like(fade), jnp.zeros_like(fade), jnp.full_like(fade, gravity)], axis=-1)
    near = _norm(error_rel, axis=1) <= params.assist_reach
    active = (started_holding & (phase == CARRY) & near).astype(view.bottom.dtype) * fade
    return mass * (lift + pull) * active[:, None] + extra


def transition(out: Mapping[str, jax.Array], phase: jax.Array, stage: jax.Array, heading: jax.Array, goal: jax.Array,
               turn_points: jax.Array, place_points: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    phase = jnp.where(out["at_box"], LIFT, phase)
    phase = jnp.where(out["picked"], CARRY, phase)
    stage = jnp.where(out["picked"], WALK_BACK, stage)
    goal = jnp.where(out["picked"][:, None], turn_points, goal)
    stage = jnp.where(out["to_turn"], TURN, stage)
    heading = jnp.where(out["to_turn"], jnp.full_like(heading, math.pi), heading)
    stage = jnp.where(out["turned"], WALK_FORWARD, stage)
    goal = jnp.where(out["turned"][:, None], place_points, goal)
    stage = jnp.where(out["to_place"], PLACE, stage)
    phase = jnp.where(out["done"], DONE, phase)
    return phase, stage, heading, goal


def count_stage_steps(stage_steps: jax.Array, old_phase: jax.Array, old_stage: jax.Array, phase: jax.Array, stage: jax.Array) -> jax.Array:
    changed = (phase != old_phase) | (stage != old_stage)
    return jnp.where(changed, jnp.zeros_like(stage_steps), stage_steps + 1)


def mask_commands(values: jax.Array, phase: jax.Array, stage: jax.Array, heading: jax.Array, yaw: jax.Array, heading_gain: float, max_yaw_velocity: float,
                  stand_in_carry: bool = False, stand: jax.Array | None = None) -> jax.Array:
    standing = (phase == LIFT) | (phase == DONE) | ((phase == CARRY) & (stage == PLACE))
    turning = (phase == CARRY) & (stage == TURN)
    if stand_in_carry:
        standing = standing | (phase == CARRY)
        turning = jnp.zeros_like(turning)
    if stand is not None:
        standing = standing | stand
        turning = turning & ~stand
    yaw_command = jnp.clip(heading_gain * wrap_to_pi(heading - yaw), -max_yaw_velocity, max_yaw_velocity)
    turn_values = jnp.stack([jnp.zeros_like(yaw_command), jnp.zeros_like(yaw_command), yaw_command], axis=-1)
    values = jnp.where(standing[:, None], jnp.zeros_like(values), values)
    return jnp.where(turning[:, None], turn_values, values)


def task_geometry(points: Mapping[str, jax.Array], start: jax.Array, half_z: jax.Array, carry: jax.Array, turn: str, standoff: float = 0.0):
    offset = jnp.stack([jnp.zeros_like(half_z), jnp.zeros_like(half_z), half_z])
    lift_box = points["lift_box"] + offset
    place_box = points["place_box"] + offset
    lift_x = lift_box[:, 0] - carry[0]
    if standoff != 0.0:
        lift_x = lift_x - standoff
    lift_points = jnp.stack([lift_x, lift_box[:, 1] - carry[1], points["landing_nosing"][:, 2]], axis=-1)
    place_points = jnp.stack([place_box[:, 0] + carry[0], place_box[:, 1] + carry[1], start[:, 2]], axis=-1)
    turn_points = start if turn == "bottom" else points["top_turn"]
    return lift_box, place_box, lift_points, place_points, turn_points


def mass_of_level(params: BoxTaskParams, level: jax.Array) -> jax.Array:
    return params.mass_min + (params.mass_max - params.mass_min) * level


def mass_curriculum_update(params: BoxTaskParams, level: jax.Array, streak: jax.Array, done: jax.Array, truncated: jax.Array,
                           phase: jax.Array, started_holding: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the mass level and streak. A success is a timeout with the box lifted."""
    relevant = done & (phase >= LIFT) & ~started_holding
    success = relevant & (phase >= CARRY) & truncated
    failure = relevant & ~success
    new_streak = jnp.where(success, jnp.maximum(streak, 0) + 1, jnp.where(failure, jnp.minimum(streak, 0) - 1, streak))
    new_level = jnp.clip(level + jnp.where(success | failure, new_streak.astype(level.dtype) * params.mass_degree, 0.0), 0.0, 1.0)
    return new_level, new_streak.astype(streak.dtype)


def helper_fade_update(params: BoxTaskParams, level: jax.Array, streak: jax.Array, done: jax.Array, truncated: jax.Array, phase: jax.Array,
                       started_backward: jax.Array, started_holding: jax.Array) -> Tuple[jax.Array, jax.Array]:
    if params.helper_fade == "episodes":
        step = 1.0 / float(max(params.helper_fade_episodes, 1))
        return jnp.clip(level + jnp.where(done, step, 0.0), 0.0, 1.0), streak
    if params.helper_fade != "lift_rate":
        raise ValueError(f"helper_fade must be 'none', 'episodes' or 'lift_rate', got {params.helper_fade!r}")
    relevant = done & started_backward & ~started_holding
    success = relevant & (phase >= CARRY) & truncated
    failure = relevant & ~success
    new_streak = jnp.where(success, jnp.maximum(streak, 0) + 1, jnp.where(failure, jnp.minimum(streak, 0) - 1, streak))
    new_level = jnp.clip(level + jnp.where(success | failure, new_streak.astype(level.dtype) * params.helper_fade_degree, 0.0), 0.0, 1.0)
    return new_level, new_streak.astype(streak.dtype)


def faded_start_probabilities(params: BoxTaskParams, lift_probability: float, level):
    hold = params.hold_start_probability
    return lift_probability + hold * level, hold * (1.0 - level)


def adaptive_probabilities(params: BoxTaskParams, fails: jax.Array) -> jax.Array:
    """Return each start type's probability: a floor plus a share by its failure average, [4]."""
    floor = params.adaptive_floor
    total = jnp.sum(fails)
    share = jnp.where(total > 0.0, fails / jnp.maximum(total, 1e-9), jnp.full_like(fails, 0.25))
    return floor + (1.0 - 4.0 * floor) * share


def adaptive_update(params: BoxTaskParams, fails: jax.Array, done: jax.Array, truncated: jax.Array, phase: jax.Array,
                    types: jax.Array) -> jax.Array:
    goal = jnp.array([LIFT, CARRY, CARRY, CARRY])
    out = []
    for k in range(4):
        ended = done & (types == k)
        n = jnp.sum(ended)
        failed = jnp.sum(ended & ~(truncated & (phase >= goal[k])))
        weight = jnp.minimum(n / float(max(params.adaptive_averaging, 1)), 1.0)
        rate = failed / jnp.maximum(n, 1)
        out.append(jnp.where(n > 0, fails[k] + weight * (rate - fails[k]), fails[k]))
    return jnp.stack(out)


def start_draws(draw: jax.Array, lift_probability, hold_probability) -> Tuple[jax.Array, jax.Array]:
    lift_start = draw < lift_probability
    hold_start = (draw >= lift_probability) & (draw < lift_probability + hold_probability)
    return lift_start, hold_start


def lift_start_back(draw: jax.Array, lift_start: jax.Array, back: float) -> jax.Array:
    return jnp.where(lift_start, draw * back, jnp.zeros_like(draw))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BoxContext:
    view: BoxView
    phase: jax.Array
    stage: jax.Array
    heading: jax.Array
    goal: jax.Array
    lift_box: jax.Array
    place_box: jax.Array
    carry: jax.Array
    root_pos: jax.Array
    torso_yaw: jax.Array
    stage_steps: jax.Array  # [N] steps in this phase and stage
    lift_height: jax.Array  # scalar
    place_footprint: jax.Array  # scalar


def _plateau(value: jax.Array, active: jax.Array, after: jax.Array) -> jax.Array:
    return jnp.where(active, value, jnp.where(after, jnp.ones_like(value), jnp.zeros_like(value)))


def reach_value(view: BoxView, phase: jax.Array, sigma: float, grasp_x: float, palm_thickness: float) -> jax.Array:
    error = view.palm_local - grasp_targets(view.half, grasp_x, palm_thickness)[None]
    value = jnp.exp(-jnp.sum(jnp.sum(error * error, axis=-1), axis=-1) / (sigma * sigma))
    return _plateau(value, phase == LIFT, phase > LIFT)


def squeeze_value(view: BoxView, phase: jax.Array, palm_thickness: float, depth_scale: float, close_range: float = 0.02,
                  pad_corners: bool = False) -> jax.Array:
    local = view.palm_local
    half = view.half
    if pad_corners:
        if view.pad_depth is None:
            raise ValueError("box_squeeze(pad_corners=True) needs simulator.config.grasp_contacts.pad_depth")
        depth = view.pad_depth
        over = depth > -0.5
    else:
        side = jnp.array([1.0, -1.0], dtype=local.dtype)
        over = (jnp.abs(local[..., 0]) <= half[0]) & (jnp.abs(local[..., 2]) <= half[2]) & (local[..., 1] * side[None, :] > 0.0)
        depth = (half[1] + palm_thickness) - jnp.abs(local[..., 1])
    closed = jnp.clip((depth + close_range) / close_range, 0.0, 1.0)
    pressed = jnp.clip(depth / depth_scale, 0.0, 1.0)
    value = 0.5 * (closed + pressed) * over.astype(local.dtype)
    return _plateau(jnp.min(value, axis=-1), phase == LIFT, phase > LIFT)


def hand_face_distance(view: BoxView, face_x: float, face_hx: float, face_hz: float, pad_half_y: float, press_allow: float) -> jax.Array:
    local = view.palm_local
    side = jnp.array([1.0, -1.0], dtype=local.dtype)
    gap = local[..., 1] * side[None, :] - (view.half[1] + pad_half_y)
    off_y = jnp.maximum(gap, 0.0) + jnp.maximum(-gap - press_allow, 0.0)
    off_x = jnp.maximum(jnp.abs(local[..., 0] - face_x) - face_hx, 0.0)
    off_z = jnp.maximum(jnp.abs(local[..., 2]) - face_hz, 0.0)
    return jnp.sqrt(off_x * off_x + off_y * off_y + off_z * off_z)


def hand_reach_value(view: BoxView, phase: jax.Array, sigma: float, face_x: float, face_hx: float, face_hz: float, pad_half_y: float,
                     press_allow: float) -> jax.Array:
    distance = hand_face_distance(view, face_x, face_hx, face_hz, pad_half_y, press_allow)
    value = jnp.mean(jnp.exp(-(distance * distance) / (sigma * sigma)), axis=-1)
    return _plateau(value, phase == LIFT, phase > LIFT)


def contact_sequence_value(view: BoxView, phase: jax.Array, sigma: float, clear: float, face_tol: float, face_x: float, face_hx: float,
                           face_hz: float, pad_half_y: float, press_allow: float) -> jax.Array:
    distance = hand_face_distance(view, face_x, face_hx, face_hz, pad_half_y, press_allow)
    on_faces = jnp.all(distance <= face_tol, axis=-1)
    clearance = view.bottom - view.support
    lifted = on_faces & (clearance >= clear)
    held = lifted & (phase >= CARRY)
    goals = on_faces.astype(clearance.dtype) + lifted.astype(clearance.dtype) + held.astype(clearance.dtype)
    towards_faces = jnp.mean(jnp.exp(-(distance * distance) / (sigma * sigma)), axis=-1)
    towards_clear = jnp.clip(clearance / clear, 0.0, 1.0)
    progress = jnp.where(~on_faces, towards_faces, jnp.where(~lifted, towards_clear, jnp.where(~held, jnp.full_like(clearance, 0.5), jnp.zeros_like(clearance))))
    return jnp.where(phase >= LIFT, goals + progress, jnp.zeros_like(clearance))


def steady_value(view: BoxView, phase: jax.Array, lift_box: jax.Array, sigma_xy: float, sigma_tilt: float, lift_opens: float = 0.0) -> jax.Array:
    shift = view.box_pos[:, :2] - lift_box[:, :2]
    value = jnp.exp(-jnp.sum(shift * shift, axis=-1) / (sigma_xy * sigma_xy) - (1.0 - view.up) / sigma_tilt)
    if lift_opens > 0.0:
        rise = view.bottom - (lift_box[:, 2] - view.half[2])
        value = jnp.maximum(value, jnp.clip(rise / lift_opens, 0.0, 1.0))
    return _plateau(value, phase == LIFT, phase > LIFT)


def press_value(view: BoxView, phase: jax.Array, press_lo: float, press_hi: float, press_fall: float) -> jax.Array:
    if view.pad_depth is None:
        raise ValueError("box_press needs simulator.config.grasp_contacts.pad_depth")
    depth = view.pad_depth
    rise = jnp.clip(depth / press_lo, 0.0, 1.0)
    fall = jnp.clip(1.0 - (depth - press_hi) / press_fall, 0.0, 1.0)
    value = jnp.mean(rise * fall, axis=-1)
    return _plateau(value, phase == LIFT, phase > LIFT)


def lift_value(view: BoxView, phase: jax.Array, lift_box: jax.Array, lift_height: float) -> jax.Array:
    value = jnp.clip((view.bottom - (lift_box[:, 2] - view.half[2])) / lift_height, 0.0, 1.0)
    return _plateau(value, phase == LIFT, phase > LIFT)


def hold_value(view: BoxView, phase: jax.Array, stage: jax.Array, carry: jax.Array, sigma: float, clearance: float) -> jax.Array:
    error = view.rel - carry[None, :]
    off_surfaces = (view.bottom - view.support >= clearance).astype(view.rel.dtype)
    value = jnp.exp(-jnp.sum(error * error, axis=-1) / (sigma * sigma)) * off_surfaces
    carrying = (phase == CARRY) & (stage < PLACE)
    return _plateau(value, carrying, ((phase == CARRY) & (stage == PLACE)) | (phase == DONE))


def place_value(view: BoxView, phase: jax.Array, stage: jax.Array, place_box: jax.Array, sigma: float, footprint: float) -> jax.Array:
    over = (jnp.max(jnp.abs(view.box_pos[:, :2] - place_box[:, :2]), axis=1) <= footprint).astype(view.rel.dtype)
    value = jnp.exp(-jnp.abs(view.bottom - (place_box[:, 2] - view.half[2])) / sigma) * over
    return _plateau(value, (phase == CARRY) & (stage == PLACE), phase == DONE)


def dropped_mask(view: BoxView, phase, stage, carry, lift_box, place_box, moved, moved_tilt, carry_distance, carry_tilt, touch,
                 rest_on_lift_pedestal: float = 1.0) -> jax.Array:
    pre_lift = (phase == APPROACH) | (phase == LIFT)
    off_rest = _norm(view.box_pos - lift_box, axis=1) > moved
    lost_before = pre_lift & (off_rest | (view.up < math.cos(moved_tilt)))
    lift_top = lift_box[:, 2] - view.half[2]
    place_top = place_box[:, 2] - view.half[2]
    on_place_pedestal = jnp.abs(view.support - place_top) <= SAME_SURFACE
    on_lift_pedestal = jnp.abs(view.support - lift_top) <= SAME_SURFACE
    if rest_on_lift_pedestal >= 0.5:
        on_pedestal = on_lift_pedestal | on_place_pedestal
    else:
        on_pedestal = on_place_pedestal & (phase == CARRY) & (stage == PLACE)
    on_ground = (view.bottom - view.support < touch) & ~on_pedestal
    tipped = view.up < math.cos(carry_tilt)
    carrying = (phase == CARRY) & (stage < PLACE)
    far = _norm(view.rel - carry[None, :], axis=1) > carry_distance
    lost_carrying = carrying & (far | tipped | on_ground)
    lost_placing = (phase == CARRY) & (stage == PLACE) & (tipped | on_ground)
    return lost_before | lost_carrying | lost_placing


def deadline_mask(phase, stage, stage_steps, lift_steps: float, turn_steps: float, place_steps: float) -> jax.Array:
    none = jnp.zeros(phase.shape, dtype=bool)
    lift = (phase == LIFT) & (stage_steps >= lift_steps) if lift_steps > 0 else none
    turn = (phase == CARRY) & (stage == TURN) & (stage_steps >= turn_steps) if turn_steps > 0 else none
    place = (phase == CARRY) & (stage == PLACE) & (stage_steps >= place_steps) if place_steps > 0 else none
    return lift | turn | place


def carry_mask(view: BoxView, phase, stage, carry, max_distance: float, carry_stage: int) -> jax.Array:
    return (phase == CARRY) & (stage == int(carry_stage)) & (_norm(view.rel - carry[None, :], axis=1) > max_distance)


def heading_mask(yaw, heading, phase, stage, max_error: float) -> jax.Array:
    turning = (phase == CARRY) & (stage == TURN)
    return (jnp.abs(wrap_to_pi(yaw - heading)) > max_error) & ~turning


def visible(view: BoxView, max_range: float, min_forward: float, half_fov: float) -> jax.Array:
    forward, lateral = view.rel[:, 0], view.rel[:, 1]
    distance = jnp.sqrt(forward * forward + lateral * lateral)
    bearing = jnp.arctan2(lateral, forward)
    return ((forward >= min_forward) & (distance <= max_range) & (jnp.abs(bearing) <= half_fov)).astype(view.rel.dtype)


def pose_value(view: BoxView, max_range: float, min_forward: float, half_fov: float) -> jax.Array:
    flag = visible(view, max_range, min_forward, half_fov)
    return jnp.concatenate([view.rel * flag[:, None], view.axes_rel * flag[:, None], flag[:, None]], axis=-1)


@dataclasses.dataclass(frozen=True)
class BoxTask:
    params: BoxTaskParams
    carry: np.ndarray
    turn: str
    lift_start_probability: float
    heading_gain: float
    max_yaw_velocity: float
    goal_tolerance: float
    box_qpos: slice
    box_qvel: slice
    box_body: int
    mass: float
    gravity: float
    half: np.ndarray
    wrist_ids: np.ndarray  # [2] mujoco body ids, left and right
    torso_id: int
    palm_offsets: np.ndarray
    arm_dofs: np.ndarray  # indices into the DOF vector, both arms
    pad_half: np.ndarray | None = None  # [3] half extents of the palm pads
    inertia: np.ndarray | None = None

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel, robot_root_body: int, body_prefix: str) -> BoxTask:
        grasp = config.simulator.config.grasp_contacts
        if grasp is None:
            raise ValueError("the staircase with a box needs simulator.config.grasp_contacts (the box and its contacts)")
        term = config.command.setup_terms.get("locomotion_command")
        if term is None or str(term.func).split(":")[-1] != COMMAND_FUNC:
            raise NotImplementedError(f"the staircase with a box needs the {COMMAND_FUNC} command")
        command_params = dict(term.params or {})
        free = [j for j in range(mj_model.njnt) if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and int(mj_model.jnt_bodyid[j]) != robot_root_body]
        boxes = [j for j in free if (mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, int(mj_model.jnt_bodyid[j])) or "").startswith(f"{grasp.object}_")]
        if len(boxes) != 1:
            raise ValueError(f"expected one free joint on the '{grasp.object}' object's body, found {len(boxes)} (free joints {free})")
        joint = boxes[0]
        body = int(mj_model.jnt_bodyid[joint])
        geoms = [g for g in range(mj_model.ngeom) if int(mj_model.geom_bodyid[g]) == body]
        if len(geoms) != 1 or mj_model.geom_type[geoms[0]] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError(f"the carried object '{grasp.object}' must be exactly one box geom; its body has {geoms}")
        qpos, qvel = int(mj_model.jnt_qposadr[joint]), int(mj_model.jnt_dofadr[joint])
        wrists = []
        for side in ("left", "right"):
            body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{body_prefix}{side}_{grasp.palm_body}")
            if body_id == -1:
                raise ValueError(f"wrist body '{body_prefix}{side}_{grasp.palm_body}' not found")
            wrists.append(body_id)
        torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{body_prefix}{config.robot.torso_name}")
        x, y, z = (float(v) for v in grasp.palm_offset)
        names = list(config.robot.dof_names)
        arm_names = list(config.robot.upper_left_arm_dof_names) + list(config.robot.upper_right_arm_dof_names)
        terrain_cfg = config.terrain.terrain_term
        return cls(
            params=BoxTaskParams.from_params(command_params),
            carry=np.asarray([float(v) for v in terrain_cfg.box_carry_offset], dtype=np.float32),
            turn=str(terrain_cfg.box_turn),
            lift_start_probability=float(terrain_cfg.box_lift_start_probability),
            heading_gain=float(command_params["heading_gain"]),
            max_yaw_velocity=float(command_params["max_yaw_velocity"]),
            goal_tolerance=float(command_params["goal_tolerance"]),
            box_qpos=slice(qpos, qpos + 7),
            box_qvel=slice(qvel, qvel + 6),
            box_body=body,
            mass=float(mj_model.body_mass[body]),
            gravity=float(-mj_model.opt.gravity[2]),
            half=np.asarray(mj_model.geom_size[geoms[0]], dtype=np.float32),
            wrist_ids=np.asarray(wrists),
            torso_id=int(torso_id),
            palm_offsets=np.asarray([[x, -y, z], [x, y, z]], dtype=np.float32),
            arm_dofs=np.asarray([names.index(name) for name in arm_names]),
            pad_half=np.asarray([float(v) for v in grasp.palm_half_size], dtype=np.float32) if getattr(grasp, "pad_depth", False) else None,
            inertia=np.asarray(mj_model.body_inertia[body], dtype=np.float32),
        )

    def write_mass(self, mjx_model: Any, level: jax.Array, num_envs: int) -> Any:
        mass = mass_of_level(self.params, level).astype(jnp.float32)
        from forget_me_not.environments.jax.randomization import _per_world as per_world_leaf

        body_mass = per_world_leaf(mjx_model.body_mass, num_envs, 1)
        body_inertia = per_world_leaf(mjx_model.body_inertia, num_envs, 2)
        body_mass = body_mass.at[:, self.box_body].set(mass)
        body_inertia = body_inertia.at[:, self.box_body, :].set(jnp.asarray(self.inertia)[None, :] * (mass / self.mass)[:, None])
        return mjx_model.tree_replace({"body_mass": body_mass, "body_inertia": body_inertia})

    def world_mass(self, internal_state: Mapping[str, Any]) -> Any:
        """Return the box's mass for the helpers, [N, 1] with the mass curriculum, else a float."""
        if not self.params.mass_curriculum:
            return self.mass
        return mass_of_level(self.params, internal_state[MASS_LEVEL_KEY])[:, None]

    def initial_state(self, num_envs: int, is_evaluating: bool = False) -> Dict[str, jax.Array]:
        zeros3 = jnp.zeros((num_envs, 3))
        extra = {}
        if self.params.mass_curriculum:
            start = self.params.mass_eval_level if is_evaluating else 0.0
            extra = {MASS_LEVEL_KEY: jnp.full((num_envs,), start, dtype=jnp.float32), MASS_STREAK_KEY: jnp.zeros((num_envs,), dtype=jnp.int32)}
        if uses_stage_latch(self.params):
            extra[STAGE_DONE_KEY] = jnp.zeros((num_envs,), dtype=bool)
        if self.params.helper_fade != "none":
            start = self.params.helper_eval_level if is_evaluating else 0.0
            extra[HELPER_LEVEL_KEY] = jnp.full((num_envs,), start, dtype=jnp.float32)
            extra[HELPER_STREAK_KEY] = jnp.zeros((num_envs,), dtype=jnp.int32)
        if self.params.adaptive_starts:
            extra[START_TYPE_KEY] = jnp.zeros((num_envs,), dtype=jnp.int32)
            extra.update({key: jnp.array(0.5, dtype=jnp.float32) for key in START_FAIL_KEYS})
        return {
            **extra,
            STAGE_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
            HOLD_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
            PLACE_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
            STARTED_HOLDING_KEY: jnp.zeros((num_envs,), dtype=bool),
            LIFT_POINTS_KEY: zeros3,
            TURN_POINTS_KEY: zeros3,
            PLACE_POINTS_KEY: zeros3,
            LIFT_BOX_KEY: zeros3,
            PLACE_BOX_KEY: zeros3,
            STAGE_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        }

    def box_state(self, data: Any) -> jax.Array:
        """Return the box's position, xyzw quaternion, linear and angular velocity, [N, 13]."""
        qpos = data.qpos[:, self.box_qpos]
        qvel = data.qvel[:, self.box_qvel]
        quat = qpos[:, jnp.array([4, 5, 6, 3])]
        ang_world = quat_rotate_xyzw(quat, qvel[:, 3:6])
        return jnp.concatenate([qpos[:, 0:3], quat, qvel[:, 0:3], ang_world], axis=-1)

    def view(self, data: Any, root_pos: jax.Array, root_quat: jax.Array, terrain_height: Any) -> BoxView:
        box_state = self.box_state(data)
        if self.params.support_footprint:
            support = jnp.max(terrain_height(footprint_xy(box_state[:, 0:3], box_state[:, 3:7], jnp.asarray(self.half))), axis=1)
        else:
            support = terrain_height(box_state[:, None, 0:2])[:, 0]
        wrist_pos = data.xpos[:, jnp.asarray(self.wrist_ids)]
        wrist_quat = data.xquat[:, jnp.asarray(self.wrist_ids)][..., jnp.array([1, 2, 3, 0])]
        root_state = jnp.concatenate([root_pos, root_quat], axis=-1)
        pad_half = None if self.pad_half is None else jnp.asarray(self.pad_half)
        return compute_box_view(box_state, root_state, wrist_pos, wrist_quat, jnp.asarray(self.half), jnp.asarray(self.palm_offsets), support, pad_half)

    def context(self, data: Any, root_pos: jax.Array, root_quat: jax.Array, terrain_height: Any, internal_state: Mapping[str, Any]) -> BoxContext:
        torso_quat = data.xquat[:, self.torso_id][:, jnp.array([1, 2, 3, 0])]
        return BoxContext(
            view=self.view(data, root_pos, root_quat, terrain_height),
            phase=internal_state[commands_module.PHASE_KEY],
            stage=internal_state[STAGE_KEY],
            heading=internal_state[commands_module.CORRIDOR_HEADING_KEY],
            goal=internal_state[commands_module.GOAL_POSITION_KEY],
            lift_box=internal_state[LIFT_BOX_KEY],
            place_box=internal_state[PLACE_BOX_KEY],
            carry=jnp.asarray(self.carry),
            root_pos=root_pos,
            torso_yaw=yaw_of(torso_quat),
            stage_steps=internal_state[STAGE_STEPS_KEY],
            lift_height=jnp.float32(self.params.lift_height),
            place_footprint=jnp.float32(self.params.place_footprint),
        )

    def reset(
        self,
        key: jax.Array,
        terrain: StairsBoxTerrain,
        mjx_model: Any,
        num_envs: int,
        command_state: commands_module.CommandState,
        default_dof_pos: jax.Array,
        dof_pos: jax.Array,
        dof_vel: jax.Array,
        is_evaluating: bool,
        root_pos: jax.Array | None = None,
        root_quat: jax.Array | None = None,
        helper_level: jax.Array | None = None,
        start_probabilities: jax.Array | None = None,
    ):
        """Reset the box task in every environment. root_quat is xyzw.
        Returns (command_state, box_state, root_delta, dof_pos, dof_vel, box_qpos, root_yaw).
        """
        points = terrain.task_points(mjx_model, num_envs)
        start = command_state.start_position
        half_z = jnp.asarray(self.half)[2]
        carry = jnp.asarray(self.carry)
        lift_box, place_box, lift_points, place_points, turn_points = task_geometry(points, start, half_z, carry, self.turn, self.params.lift_standoff)
        phase = jnp.full((num_envs,), APPROACH, dtype=jnp.int32)
        stage = jnp.full((num_envs,), WALK_BACK, dtype=jnp.int32)
        goal = lift_points
        box = lift_box
        started_backward = jnp.zeros((num_envs,), dtype=bool)
        started_holding = jnp.zeros((num_envs,), dtype=bool)
        root_delta = jnp.zeros_like(start)
        root_yaw = jnp.zeros((num_envs,))
        heading = jnp.zeros((num_envs,))
        start_types = jnp.zeros((num_envs,), dtype=jnp.int32)
        starts = not is_evaluating or self.params.starts_in_eval
        if starts and (self.lift_start_probability > 0.0 or self.params.hold_start_probability > 0.0):
            draw = jax.random.uniform(key, (num_envs,))
            types = None
            if self.params.adaptive_starts and not is_evaluating:
                if start_probabilities is None:
                    raise ValueError("the adaptive start mix needs the start probabilities at reset")
                edges = jnp.cumsum(start_probabilities)
                types = jnp.sum(draw[:, None] >= edges[None, :3], axis=1).astype(jnp.int32)
                lift_start, hold_start = types == TYPE_LIFT, (types == TYPE_RISING) | (types == TYPE_HOLD)
            elif self.params.helper_fade != "none":
                if helper_level is None:
                    raise ValueError("the helper fade needs the per-world helper level at reset")
                lift_start, hold_start = start_draws(draw, *faded_start_probabilities(self.params, self.lift_start_probability, helper_level))
            else:
                lift_start, hold_start = start_draws(draw, self.lift_start_probability, self.params.hold_start_probability)
            moved = lift_start | hold_start
            started_backward = moved
            started_holding = hold_start
            delta = lift_points - start
            if self.params.start_drop != 0.0:
                delta = delta.at[:, 2].add(-self.params.start_drop)
            if self.params.lift_start_back > 0.0:
                back = lift_start_back(jax.random.uniform(jax.random.fold_in(key, 1), (num_envs,)), lift_start, self.params.lift_start_back)
                delta = delta.at[:, 0].add(-back)
            root_delta = jnp.where(moved[:, None], delta, 0.0)
            phase = jnp.where(moved, LIFT, phase)
            if types is not None:
                # Only the hold type starts in the carry phase with the box raised
                holding = types == TYPE_HOLD
                phase = jnp.where(holding, CARRY, phase)
                goal = jnp.where(holding[:, None], turn_points, goal)
            elif not self.params.hold_start_rising:
                phase = jnp.where(hold_start, CARRY, phase)
                goal = jnp.where(hold_start[:, None], turn_points, goal)
            if self.params.start_default_pose:
                dof_pos = jnp.where(moved[:, None], default_dof_pos, dof_pos)
                dof_vel = jnp.where(moved[:, None], 0.0, dof_vel)
            else:
                arms = jnp.asarray(self.arm_dofs)
                dof_pos = dof_pos.at[:, arms].set(jnp.where(hold_start[:, None], default_dof_pos[:, arms], dof_pos[:, arms]))
                dof_vel = dof_vel.at[:, arms].set(jnp.where(hold_start[:, None], 0.0, dof_vel[:, arms]))
            if types is not None:
                box = box.at[:, 2].add(jnp.where(types == TYPE_HOLD, self.params.hold_start_lift, 0.0))
            elif not self.params.hold_start_rising:
                box = box.at[:, 2].add(jnp.where(hold_start, self.params.hold_start_lift, 0.0))
            if types is not None:
                start_types = types
            if self.params.hold_start_at_turn > 0.0:
                # Some hold starts begin at the turn point with the box in the carry pose
                if root_pos is None or root_quat is None:
                    raise ValueError("a hold start at the turn point needs the reset's root_pos and root_quat")
                at_turn = hold_start_places(jax.random.uniform(jax.random.fold_in(key, 2), (num_envs,)), hold_start, self.params.hold_start_at_turn)
                root_delta = jnp.where(at_turn[:, None], root_delta + (turn_points - lift_points), root_delta)
                if self.params.hold_start_turned:
                    stage = jnp.where(at_turn, WALK_FORWARD, stage)
                    goal = jnp.where(at_turn[:, None], place_points, goal)
                    heading = jnp.where(at_turn, math.pi, heading)
                    root_yaw = jnp.where(at_turn, math.pi, root_yaw)
                box = jnp.where(at_turn[:, None], carry_box_position(root_pos + root_delta, yaw_of(root_quat) + root_yaw, carry), box)
        command_state = command_state.replace(
            phase=phase,
            goal_position=goal,
            corridor_heading=heading,
            started_backward=started_backward,
            wait_steps=jnp.zeros((num_envs,), dtype=jnp.int32),
        )
        box_qpos = jnp.concatenate([box, jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (num_envs, 4))], axis=-1)
        box_state = {
            STAGE_KEY: stage,
            HOLD_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
            PLACE_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
            STARTED_HOLDING_KEY: started_holding,
            LIFT_POINTS_KEY: lift_points,
            TURN_POINTS_KEY: turn_points,
            PLACE_POINTS_KEY: place_points,
            LIFT_BOX_KEY: lift_box,
            PLACE_BOX_KEY: place_box,
            STAGE_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        }
        if uses_stage_latch(self.params):
            box_state[STAGE_DONE_KEY] = jnp.zeros((num_envs,), dtype=bool)
        if self.params.adaptive_starts:
            box_state[START_TYPE_KEY] = start_types
        return command_state, box_state, root_delta, dof_pos, dof_vel, box_qpos, root_yaw

    def step(
        self,
        spec: commands_module.CommandSpec,
        internal_state: Mapping[str, Any],
        view: BoxView,
        root_pos: jax.Array,
        root_quat: jax.Array,
        stone_columns: jax.Array,
    ) -> Tuple[commands_module.CommandState, Dict[str, jax.Array]]:
        state = commands_module.from_internal_state(internal_state)
        arrived = _norm(state.goal_position[:, :2] - root_pos[:, :2], axis=1) <= spec.goal_tolerance
        phase, stage = state.phase, internal_state[STAGE_KEY]
        out = advance(self.params, jnp.asarray(self.carry), view, phase, stage, internal_state[HOLD_STEPS_KEY], internal_state[PLACE_STEPS_KEY],
                      arrived, internal_state[LIFT_BOX_KEY], internal_state[PLACE_BOX_KEY])
        stage_done = None
        if uses_stage_latch(self.params):
            stage_done = internal_state[STAGE_DONE_KEY] | stage_complete(self.params, out, self.turn == "bottom")
            out = end_transitions(self.params, out, self.turn == "bottom")
        old_phase, old_stage = phase, stage
        phase, stage, heading, goal = transition(out, phase, stage, state.corridor_heading, state.goal_position,
                                                 internal_state[TURN_POINTS_KEY], internal_state[PLACE_POINTS_KEY])
        stage_steps = count_stage_steps(internal_state[STAGE_STEPS_KEY], old_phase, old_stage, phase, stage)
        advanced = state.replace(phase=phase.astype(state.phase.dtype), goal_position=goal, corridor_heading=heading)
        commanded = commands_module.update_commands(spec, advanced, root_pos, root_quat, stone_columns)
        commanded = self.masked(commanded, stage, root_quat, stage_done if self.params.training_stage in (3, 4) else None)
        box_state = {STAGE_KEY: stage.astype(jnp.int32), HOLD_STEPS_KEY: out["hold_steps"], PLACE_STEPS_KEY: out["place_steps"],
                     STAGE_STEPS_KEY: stage_steps.astype(jnp.int32)}
        if stage_done is not None:
            box_state[STAGE_DONE_KEY] = stage_done
        return commanded, box_state

    def apply_assist(self, data: Any, root_pos: jax.Array, root_quat: jax.Array, root_lin_vel: jax.Array, terrain_height: Any,
                     internal_state: Mapping[str, Any]) -> Any:
        lift_on = self.params.lift_assist_steps > 0 and self.params.lift_assist_fraction > 0.0
        if self.params.hold_start_assist_steps <= 0 and not lift_on and not self.params.hold_start_rising and not self.params.adaptive_starts:
            return data
        view = self.view(data, root_pos, root_quat, terrain_height)
        at_box = (internal_state[commands_module.STARTED_BACKWARD_KEY] & ~internal_state[STARTED_HOLDING_KEY]) if lift_on else None
        mass = self.world_mass(internal_state)
        if self.params.adaptive_starts and START_TYPE_KEY in internal_state:
            # Per environment: the hold start's pull to the carry pose or the rising start's helper
            rising = internal_state[START_TYPE_KEY] == TYPE_RISING
            hold_params = dataclasses.replace(self.params, hold_start_rising=False)
            force = assist_force(hold_params, mass, self.gravity, view, root_lin_vel, jnp.asarray(self.carry), internal_state[commands_module.PHASE_KEY],
                                 internal_state[STARTED_HOLDING_KEY] & ~rising, internal_state["episode_length"], at_box)
            wrench = jnp.concatenate([force, jnp.zeros_like(force)], axis=-1)
            wrench = wrench + rise_assist(self.params, mass, self.gravity, view, internal_state[LIFT_BOX_KEY], internal_state[commands_module.PHASE_KEY],
                                          internal_state[STARTED_HOLDING_KEY] & rising, internal_state["episode_length"])
            return data.replace(xfrc_applied=data.xfrc_applied.at[:, self.box_body, :].set(wrench))
        force = assist_force(self.params, mass, self.gravity, view, root_lin_vel, jnp.asarray(self.carry), internal_state[commands_module.PHASE_KEY],
                             internal_state[STARTED_HOLDING_KEY], internal_state["episode_length"], at_box)
        wrench = jnp.concatenate([force, jnp.zeros_like(force)], axis=-1)
        if self.params.hold_start_rising:
            wrench = wrench + rise_assist(self.params, mass, self.gravity, view, internal_state[LIFT_BOX_KEY], internal_state[commands_module.PHASE_KEY],
                                          internal_state[STARTED_HOLDING_KEY], internal_state["episode_length"])
        return data.replace(xfrc_applied=data.xfrc_applied.at[:, self.box_body, :].set(wrench))

    def masked(self, state: commands_module.CommandState, stage: jax.Array, root_quat: jax.Array,
               stage_done: jax.Array | None = None) -> commands_module.CommandState:
        yaw = yaw_of(root_quat)
        stand = self.params.training_stage == 2
        commands = mask_commands(state.commands, state.phase, stage, state.corridor_heading, yaw, self.heading_gain, self.max_yaw_velocity, stand, stage_done)
        waypoint = mask_commands(state.waypoint_commands, state.phase, stage, state.corridor_heading, yaw, self.heading_gain, self.max_yaw_velocity, stand,
                                 stage_done)
        return state.replace(commands=commands, waypoint_commands=waypoint)


def phase_log(phase: jax.Array, stage: jax.Array, started_holding: jax.Array | None = None,
              stage_done: jax.Array | None = None) -> Dict[str, jax.Array]:
    carrying = phase == CARRY
    extra = {}
    if started_holding is not None:
        extra["box_carry_lifted"] = jnp.mean((carrying & ~started_holding).astype(jnp.float32))
    if stage_done is not None:
        extra["box_stage_done"] = jnp.mean(stage_done.astype(jnp.float32))
    return {
        **extra,
        "box_phase_approach": jnp.mean((phase == APPROACH).astype(jnp.float32)),
        "box_phase_lift": jnp.mean((phase == LIFT).astype(jnp.float32)),
        "box_phase_carry": jnp.mean(carrying.astype(jnp.float32)),
        "box_phase_done": jnp.mean((phase == DONE).astype(jnp.float32)),
        "box_stage_walk_back": jnp.mean((carrying & (stage == WALK_BACK)).astype(jnp.float32)),
        "box_stage_turn": jnp.mean((carrying & (stage == TURN)).astype(jnp.float32)),
        "box_stage_walk_forward": jnp.mean((carrying & (stage == WALK_FORWARD)).astype(jnp.float32)),
        "box_stage_place": jnp.mean((carrying & (stage == PLACE)).astype(jnp.float32)),
    }
