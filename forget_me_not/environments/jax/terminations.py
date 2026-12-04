from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Dict, Tuple

import jax
import jax.numpy as jnp

# terrain_height(xy) returns z, and NaN where the point is off the terrain
TerrainHeightFn = Callable[[jax.Array], jax.Array]


def flat_terrain_height(height: float = 0.0) -> TerrainHeightFn:
    def query(xy: jax.Array) -> jax.Array:
        return jnp.full(xy.shape[:-1], height)

    return query


def get_euler_xyz(quat: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return roll, pitch and yaw of xyzw quaternions, each in [0, 2 pi)."""
    qx, qy, qz, qw = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]

    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = qw * qw - qx * qx - qy * qy + qz * qz
    roll = jnp.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = jnp.where(jnp.abs(sinp) >= 1.0, jnp.copysign(jnp.pi / 2.0, sinp), jnp.arcsin(sinp))

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = qw * qw + qx * qx - qy * qy - qz * qz
    yaw = jnp.arctan2(siny_cosp, cosy_cosp)

    two_pi = 2.0 * jnp.pi
    return jnp.mod(roll, two_pi), jnp.mod(pitch, two_pi), jnp.mod(yaw, two_pi)


def wrap_to_pi(angles: jax.Array) -> jax.Array:
    return jnp.mod(angles + jnp.pi, 2 * jnp.pi) - jnp.pi


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TerminationView:
    # All arrays start with [num_envs]. Quaternions are xyzw, velocities are in the world frame.
    torso_pos: jax.Array
    torso_quat: jax.Array
    dof_vel: jax.Array
    root_lin_vel: jax.Array
    root_ang_vel: jax.Array
    episode_length: jax.Array  # includes the current step
    # Optional fields, None unless their term is configured
    feet_pos: jax.Array | None = None
    feet_quat: jax.Array | None = None
    command_phase: jax.Array | None = None
    corridor_heading: jax.Array | None = None  # world yaw from the start to the goal
    box: Any = None  # stairs_box.BoxContext
    wall_touch: jax.Array | None = None
    pillar_touch: jax.Array | None = None
    wrong_box: jax.Array | None = None
    box_touch: jax.Array | None = None
    turned_steps: jax.Array | None = None
    home_distance: jax.Array | None = None  # m, distance from the start
    overhang_steps: jax.Array | None = None
    no_progress: jax.Array | None = None
    return_over: jax.Array | None = None
    handle_touch: jax.Array | None = None
    pick_over: jax.Array | None = None
    unplaced_over: jax.Array | None = None
    left_early: jax.Array | None = None
    depart_over: jax.Array | None = None
    watchdog_torque_steps: jax.Array | None = None
    watchdog_limit_steps: jax.Array | None = None
    watchdog_speed_steps: jax.Array | None = None
    pelvis_quat: jax.Array | None = None
    tilt_grace: jax.Array | None = None
    motor_thermal_cut: jax.Array | None = None


# Every term takes (view, terrain_height, **params) and returns [num_envs] bool


def timeout(view: TerminationView, terrain_height: TerrainHeightFn, max_episode_length: int = 0) -> jax.Array:
    return view.episode_length >= max_episode_length


def torso_height(
    view: TerminationView, terrain_height: TerrainHeightFn, min_height: float = 0.5
) -> jax.Array:
    """Return True where the torso is under min_height above the ground or off the terrain."""
    ground = terrain_height(view.torso_pos[:, :2])
    return ((view.torso_pos[:, 2] - ground) < min_height) | ~jnp.isfinite(ground)


def torso_tilt(
    view: TerminationView, terrain_height: TerrainHeightFn, max_roll: float = 1.0, max_pitch: float = 1.0
) -> jax.Array:
    roll, pitch, _ = get_euler_xyz(view.torso_quat)
    return (jnp.abs(wrap_to_pi(roll)) > max_roll) | (jnp.abs(wrap_to_pi(pitch)) > max_pitch)


def torso_tilt_angle(view: TerminationView, terrain_height: TerrainHeightFn, max_angle: float = 1.9) -> jax.Array:
    """Return True where the torso's z axis is more than max_angle from the vertical."""
    qx, qy = view.torso_quat[:, 0], view.torso_quat[:, 1]
    cos_tilt = 1.0 - 2.0 * (qx * qx + qy * qy)
    return cos_tilt < math.cos(max_angle)


def torso_off_axis(view: TerminationView, terrain_height: TerrainHeightFn, max_angle: float = 0.785) -> jax.Array:
    """Return True where the torso's yaw is over max_angle off the heading from start to goal."""
    if view.corridor_heading is None:
        raise ValueError("torso_off_axis needs TerminationView.corridor_heading")
    _, _, yaw = get_euler_xyz(view.torso_quat)
    return jnp.abs(wrap_to_pi(yaw - view.corridor_heading)) > max_angle


TURNED_STEPS_KEY = "turned_steps"


def turned_count(previous: jax.Array, torso_quat: jax.Array, corridor_heading: jax.Array, command_phase: jax.Array,
                 max_angle: float, phases: Tuple[int, ...]) -> jax.Array:
    """Return previous + 1 where the torso is turned past max_angle in one of phases, else 0."""
    _, _, yaw = get_euler_xyz(torso_quat)
    off = (jnp.abs(wrap_to_pi(yaw - corridor_heading)) > max_angle) & in_phases(command_phase, phases)
    return jnp.where(off, previous + 1, 0).astype(jnp.int32)


def turned(view: TerminationView, terrain_height: TerrainHeightFn, max_angle: float = 1.0472, hold_steps: float = 25,
           phases: Tuple[int, ...] | None = (2,)) -> jax.Array:
    if view.turned_steps is None:
        raise ValueError("turned needs TerminationView.turned_steps (env.py counts it when the term is configured)")
    return view.turned_steps >= hold_steps


def left_home(view: TerminationView, terrain_height: TerrainHeightFn, radius: float = 0.5,
              phases: Tuple[int, ...] | None = (3,)) -> jax.Array:
    if view.home_distance is None or view.command_phase is None:
        raise ValueError("left_home needs TerminationView.home_distance and command_phase (env.py fills both when it is configured)")
    return (view.home_distance > radius) & in_phases(view.command_phase, (3,) if phases is None else phases)


def sole_overhang(view: TerminationView, terrain_height: TerrainHeightFn, max_overhang: float = 0.025, hold_steps: float = 5) -> jax.Array:
    if view.overhang_steps is None:
        raise ValueError("sole_overhang needs TerminationView.overhang_steps (env.py counts it when the term is configured)")
    return view.overhang_steps >= hold_steps


def no_progress(view: TerminationView, terrain_height: TerrainHeightFn, distance: float = 0.3, seconds: float = 5.0,
                pay_gate_start_s: float = 0.0, pay_gate_end_s: float = 0.0) -> jax.Array:
    if view.no_progress is None:
        raise ValueError("no_progress needs TerminationView.no_progress (env.py judges it when the term is configured)")
    return view.no_progress


def return_timeout(view: TerminationView, terrain_height: TerrainHeightFn, seconds: float = 5.0) -> jax.Array:
    """Return True where the robot reached the start platform seconds ago but not the start."""
    if view.return_over is None:
        raise ValueError("return_timeout needs TerminationView.return_over (env.py judges it when the term is configured)")
    return view.return_over


def pick_timeout(view: TerminationView, terrain_height: TerrainHeightFn, seconds: float = 4.0, start: str = "zone") -> jax.Array:
    """Return True where the pick window ran out before the return began. start: zone, stand."""
    if view.pick_over is None:
        raise ValueError("pick_timeout needs TerminationView.pick_over (env.py judges it when the term is configured)")
    return view.pick_over


def unplaced_timeout(view: TerminationView, terrain_height: TerrainHeightFn, seconds: float = 8.0) -> jax.Array:
    """Return True where the box is not placed seconds after the robot is back at the start mat."""
    if view.unplaced_over is None:
        raise ValueError("unplaced_timeout needs TerminationView.unplaced_over (env.py judges it when the term is configured)")
    return view.unplaced_over


def stood_far(view: TerminationView, terrain_height: TerrainHeightFn, seconds: float = 10.0) -> jax.Array:
    """Return True where the robot is on the second platform seconds after the return began."""
    if view.depart_over is None:
        raise ValueError("stood_far needs TerminationView.depart_over (env.py judges it when the term is configured)")
    return view.depart_over


def left_early(view: TerminationView, terrain_height: TerrainHeightFn) -> jax.Array:
    if view.left_early is None:
        raise ValueError("left_early needs TerminationView.left_early (env.py judges it when the term is configured)")
    return view.left_early


def handle_touch(view: TerminationView, terrain_height: TerrainHeightFn) -> jax.Array:
    if view.handle_touch is None:
        raise ValueError("handle_touch needs TerminationView.handle_touch (env.py reads the contacts when the term is configured)")
    return view.handle_touch


def in_pit(
    view: TerminationView, terrain_height: TerrainHeightFn, floor_level: float = -0.3, max_torso_height: float = 0.35
) -> jax.Array:
    """Return True where the torso is over the pit floor and below max_torso_height."""
    ground = terrain_height(view.torso_pos[:, :2])
    return jnp.isfinite(ground) & (ground < floor_level) & (view.torso_pos[:, 2] < max_torso_height)


def feet_in_pit(view: TerminationView, terrain_height: TerrainHeightFn, depth_below_plane: float = 0.2) -> jax.Array:
    if view.feet_pos is None:
        raise ValueError("feet_in_pit needs TerminationView.feet_pos")
    return jnp.any(view.feet_pos[:, :, 2] < -depth_below_plane, axis=1)


def feet_off_stairs(view: TerminationView, terrain_height: TerrainHeightFn, depth_below_surface: float = 0.2) -> jax.Array:
    if view.feet_pos is None:
        raise ValueError("feet_off_stairs needs TerminationView.feet_pos")
    surface_fn = getattr(terrain_height, "surface", None)
    if surface_fn is None:
        raise ValueError("feet_off_stairs needs the staircase's height query (terrain.terrain_term.func: TerrainStairs)")
    surface = _stair_surface(terrain_height, surface_fn, view.feet_pos)
    return jnp.any(view.feet_pos[:, :, 2] < surface - depth_below_surface, axis=1)


def _stair_surface(terrain_height: Any, surface_fn: Any, points: jax.Array) -> jax.Array:
    path_surface = getattr(terrain_height, "path_surface", None)
    return surface_fn(points[:, :, 0]) if path_surface is None else path_surface(points[:, :, :2])


def torso_height_stairs(view: TerminationView, terrain_height: TerrainHeightFn, min_height: float = 0.5) -> jax.Array:
    """Like torso_height, but also measured from the stairs under each foot."""
    if view.feet_pos is None:
        raise ValueError("torso_height_stairs needs TerminationView.feet_pos")
    surface_fn = getattr(terrain_height, "surface", None)
    if surface_fn is None:
        raise ValueError("torso_height_stairs needs the staircase's height query (terrain.terrain_term.func: TerrainStairs)")
    ground_torso = terrain_height(view.torso_pos[:, :2])
    ground = jnp.minimum(ground_torso, jnp.min(_stair_surface(terrain_height, surface_fn, view.feet_pos), axis=1))
    return ((view.torso_pos[:, 2] - ground) < min_height) | ~jnp.isfinite(ground_torso)


def torso_height_floors(
    view: TerminationView, terrain_height: TerrainHeightFn, min_height: float = 0.5, pit_level: float = -0.3
) -> jax.Array:
    """Like torso_height, but also measured from the ground under each foot."""
    if view.feet_pos is None:
        raise ValueError("torso_height_floors needs TerminationView.feet_pos")
    ground_torso = terrain_height(view.torso_pos[:, :2])
    ground_feet = terrain_height(view.feet_pos[:, :, :2])
    on_a_floor = jnp.isfinite(ground_feet) & (ground_feet >= pit_level)
    ground_feet = jnp.where(on_a_floor, ground_feet, ground_torso[:, None])
    ground = jnp.minimum(ground_torso, jnp.min(ground_feet, axis=1))
    return ((view.torso_pos[:, 2] - ground) < min_height) | ~jnp.isfinite(ground_torso)


def _quat_apply(quat: jax.Array, vec: jax.Array) -> jax.Array:
    xyz, w = quat[..., :3], quat[..., 3:4]
    t = jnp.cross(xyz, vec) * 2.0
    return vec + w * t + jnp.cross(xyz, t)


def sole_points(
    feet_pos: jax.Array, feet_quat: jax.Array, sole_back: float, sole_front: float, sole_depth: float, num_points: int
) -> jax.Array:
    """Return test points along each sole from heel to toe, [num_envs, feet, num_points, 3]."""
    along = jnp.linspace(-sole_back, sole_front, num_points, dtype=feet_pos.dtype)
    offsets = jnp.stack([along, jnp.zeros_like(along), jnp.full_like(along, -sole_depth)], axis=-1)
    num_envs, num_feet = feet_pos.shape[:2]
    quat = jnp.broadcast_to(feet_quat[:, :, None, :], (num_envs, num_feet, num_points, 4))
    return feet_pos[:, :, None, :] + _quat_apply(quat, jnp.broadcast_to(offsets, (num_envs, num_feet, num_points, 3)))


SAME_SURFACE = 1e-3  # m, closer surfaces count as one


def in_phases(command_phase: jax.Array, phases: Tuple[int, ...]) -> jax.Array:
    counted = jnp.zeros(command_phase.shape, dtype=bool)
    for phase in phases:
        counted = counted | (command_phase == phase)
    return counted


def missed_step(
    view: TerminationView,
    terrain_height: TerrainHeightFn,
    min_edge_height: float = 0.0375,
    contact_height: float = 0.02,
    sole_back: float = 0.05,
    sole_front: float = 0.12,
    sole_depth: float = 0.035,
    num_points: float = 5,
    phases: Tuple[int, ...] | None = None,
) -> jax.Array:
    """Return True where a foot rests across a step edge of min_edge_height or more."""
    if view.feet_pos is None or view.feet_quat is None:
        raise ValueError("missed_step needs TerminationView.feet_pos and feet_quat")
    points = sole_points(view.feet_pos, view.feet_quat, sole_back, sole_front, sole_depth, int(num_points))
    num_envs, num_feet, count = points.shape[:3]
    ground = terrain_height(points[..., :2].reshape(num_envs, num_feet * count, 2)).reshape(num_envs, num_feet, count)
    ground = jnp.where(jnp.isnan(ground), -jnp.inf, ground)
    high = jnp.max(ground, axis=-1)
    low = jnp.min(ground, axis=-1)
    on_high = ground >= high[..., None] - SAME_SURFACE
    clearance = jnp.min(jnp.where(on_high, points[..., 2] - ground, jnp.inf), axis=-1)
    missed = ((high - low) >= min_edge_height) & (clearance <= contact_height) & (clearance >= -0.5 * min_edge_height)
    missed = jnp.any(missed, axis=1)
    if phases is None:
        return missed
    if view.command_phase is None:
        raise ValueError("missed_step with phases needs TerminationView.command_phase")
    return missed & in_phases(view.command_phase, phases)


def _box(view: TerminationView) -> Any:
    if view.box is None:
        raise ValueError("a box termination term needs TerminationView.box (the staircase with a box, envs/jax/stairs_box.py)")
    return view.box


def box_dropped(
    view: TerminationView,
    terrain_height: TerrainHeightFn,
    moved: float = 0.15,
    moved_tilt: float = 0.52,
    carry_distance: float = 0.25,
    carry_tilt: float = 0.785,
    touch: float = 0.005,
    rest_on_lift_pedestal: float = 1.0,
) -> jax.Array:
    from forget_me_not.environments.jax import stairs_box

    box = _box(view)
    return stairs_box.dropped_mask(box.view, box.phase, box.stage, box.carry, box.lift_box, box.place_box, moved, moved_tilt, carry_distance, carry_tilt, touch,
                                   rest_on_lift_pedestal)


def box_deadline(view: TerminationView, terrain_height: TerrainHeightFn, lift_steps: float = 250, turn_steps: float = 300, place_steps: float = 400) -> jax.Array:
    from forget_me_not.environments.jax import stairs_box

    box = _box(view)
    return stairs_box.deadline_mask(box.phase, box.stage, box.stage_steps, lift_steps, turn_steps, place_steps)


def box_carry(view: TerminationView, terrain_height: TerrainHeightFn, max_distance: float = 0.15, stage: float = 2) -> jax.Array:
    """Return True where the box is over max_distance from the carry pose in one carry stage."""
    from forget_me_not.environments.jax import stairs_box

    box = _box(view)
    return stairs_box.carry_mask(box.view, box.phase, box.stage, box.carry, max_distance, int(stage))


def heading(view: TerminationView, terrain_height: TerrainHeightFn, max_error: float = 0.785) -> jax.Array:
    """Return True where the yaw is over max_error off the command's heading, except in the turn."""
    from forget_me_not.environments.jax import stairs_box

    box = _box(view)
    return stairs_box.heading_mask(box.torso_yaw, box.heading, box.phase, box.stage, max_error)


def wall_touch(view: TerminationView, terrain_height: TerrainHeightFn) -> jax.Array:
    if view.wall_touch is None:
        raise ValueError("the wall_touch term needs TerminationView.wall_touch (the arena's walls, envs/jax/env.py)")
    return view.wall_touch


def pillar_touch(view: TerminationView, terrain_height: TerrainHeightFn) -> jax.Array:
    if view.pillar_touch is None:
        raise ValueError("pillar_touch needs TerminationView.pillar_touch (env.py fills it with the term configured)")
    return view.pillar_touch


def wrong_box(view: TerminationView, terrain_height: TerrainHeightFn) -> jax.Array:
    """Return True where the robot takes a distractor box."""
    if view.wrong_box is None:
        raise ValueError("wrong_box needs TerminationView.wrong_box (env.py fills it with the arena's distractor boxes)")
    return view.wrong_box


def box_touch(view: TerminationView, terrain_height: TerrainHeightFn) -> jax.Array:
    """Return True where the robot or the carried box touches a distractor box."""
    if view.box_touch is None:
        raise ValueError("box_touch needs TerminationView.box_touch (env.py fills it with the arena's distractor boxes)")
    return view.box_touch


def _watchdog_counted(view: TerminationView, steps: jax.Array | None, name: str, hold_steps: float) -> jax.Array:
    if steps is None:
        raise ValueError(f"{name} needs its count in the TerminationView (env.py counts it when the term is configured)")
    return jnp.any(steps >= hold_steps, axis=-1)


def watchdog_torque(view: TerminationView, terrain_height: TerrainHeightFn, frac: float = 0.95, hold_steps: float = 25,
                    torque_source: str = "applied") -> jax.Array:
    """Return True where a joint's torque is above frac of its effort limit for hold_steps steps."""
    return _watchdog_counted(view, view.watchdog_torque_steps, "watchdog_torque", hold_steps)


def watchdog_joint_limit(view: TerminationView, terrain_height: TerrainHeightFn, margin: float = 0.1, hold_steps: float = 3) -> jax.Array:
    """Return True where a joint is margin (rad) past its position limit for hold_steps steps."""
    return _watchdog_counted(view, view.watchdog_limit_steps, "watchdog_joint_limit", hold_steps)


def watchdog_joint_speed(view: TerminationView, terrain_height: TerrainHeightFn, frac: float = 1.0, hold_steps: float = 3) -> jax.Array:
    return _watchdog_counted(view, view.watchdog_speed_steps, "watchdog_joint_speed", hold_steps)


def watchdog_tilt(view: TerminationView, terrain_height: TerrainHeightFn, max_angle: float = 0.6, squat_grace_s: float = 0.0,
                  walk_grace_s: float = 0.0) -> jax.Array:
    """Return True where the pelvis is tilted more than max_angle (rad) from upright."""
    if view.pelvis_quat is None:
        raise ValueError("watchdog_tilt needs TerminationView.pelvis_quat (env.py fills it when the term is configured)")
    from forget_me_not.environments.jax import watchdog

    exceeded = watchdog.pelvis_tilt_exceeded(view.pelvis_quat, max_angle)
    if squat_grace_s > 0.0 or walk_grace_s > 0.0:
        if view.tilt_grace is None:
            raise ValueError("watchdog_tilt squat_grace_s needs TerminationView.tilt_grace (env.py fills it with the pickup's start type)")
        exceeded = exceeded & ~view.tilt_grace
    return exceeded


def motor_thermal(view: TerminationView, terrain_height: TerrainHeightFn) -> jax.Array:
    if view.motor_thermal_cut is None:
        raise ValueError("motor_thermal needs TerminationView.motor_thermal_cut (env.py fills it with randomization.reset_terms.motor_thermal)")
    return view.motor_thermal_cut


def velocity(view: TerminationView, terrain_height: TerrainHeightFn, threshold: float = 100.0) -> jax.Array:
    return (
        jnp.any(jnp.abs(view.dof_vel) > threshold, axis=1)
        | jnp.any(jnp.abs(view.root_lin_vel) > threshold, axis=1)
        | jnp.any(jnp.abs(view.root_ang_vel) > threshold, axis=1)
    )


TermFn = Callable[..., jax.Array]

TERMS: Dict[str, TermFn] = {
    "timeout": timeout,
    "torso_height": torso_height,
    "torso_tilt": torso_tilt,
    "torso_tilt_angle": torso_tilt_angle,
    "velocity": velocity,
    "pit": in_pit,
    "feet_pit": feet_in_pit,
    "feet_off_stairs": feet_off_stairs,
    "missed_step": missed_step,
    "torso_off_axis": torso_off_axis,
    "torso_height_stairs": torso_height_stairs,
    "torso_height_floors": torso_height_floors,
    "box_dropped": box_dropped,
    "box_carry": box_carry,
    "box_deadline": box_deadline,
    "heading": heading,
    "wall_touch": wall_touch,
    "pillar_touch": pillar_touch,
    "wrong_box": wrong_box,
    "box_touch": box_touch,
    "turned": turned,
    "left_home": left_home,
    "sole_overhang": sole_overhang,
    "no_progress": no_progress,
    "return_timeout": return_timeout,
    "handle_touch": handle_touch,
    "pick_timeout": pick_timeout,
    "unplaced_timeout": unplaced_timeout,
    "left_early": left_early,
    "stood_far": stood_far,
    "watchdog_torque": watchdog_torque,
    "watchdog_joint_limit": watchdog_joint_limit,
    "watchdog_joint_speed": watchdog_joint_speed,
    "watchdog_tilt": watchdog_tilt,
    "motor_thermal": motor_thermal,
}


def _pickup_terms() -> Dict[str, TermFn]:
    from forget_me_not.environments.jax import pickup

    return dict(pickup.TERMINATION_TERMS)


TERMS.update(_pickup_terms())


# Terms whose view field is filled only when one of them is configured
FEET_QUAT_TERMS = ("missed_step",)
CORRIDOR_HEADING_TERMS = ("torso_off_axis",)
TURNED_TERMS = ("turned",)
HOME_DISTANCE_TERMS = ("left_home",)

PHASES_PARAM = "phases"

# The config function name that each term may resolve to, so that a renamed term is caught
TERM_FUNCS: Dict[str, str] = {
    "timeout": "timeout_exceeded",
    "torso_height": "torso_height",
    "torso_tilt": "torso_tilt",
    "torso_tilt_angle": "torso_tilt_angle",
    "velocity": "velocity_exceeded",
    "pit": "in_pit",
    "feet_pit": "feet_in_pit",
    "feet_off_stairs": "feet_off_stairs",
    "missed_step": "missed_step",
    "torso_off_axis": "torso_off_axis",
    "torso_height_stairs": "torso_height_stairs",
    "torso_height_floors": "torso_height_floors",
    "box_dropped": "box_dropped",
    "box_carry": "box_carry",
    "box_deadline": "box_deadline",
    "heading": "heading",
    "wall_touch": "wall_touch",
    "pillar_touch": "pillar_touch",
    "pk_dropped": "pk_dropped",
    "pk_knocked": "pk_knocked",
    "pk_box_lost": "pk_box_lost",
    "pk_carry_zone": "pk_carry_zone",
    "pk_torso_height": "pk_torso_height",
    "pk_torso_tilt": "pk_torso_tilt",
    "pk_torso_height_floors": "pk_torso_height_floors",
    "sb_linger": "sb_linger",
    "wrong_box": "wrong_box",
    "box_touch": "box_touch",
    "turned": "turned_back",
    "left_home": "left_home",
    "sole_overhang": "sole_overhang",
    "no_progress": "no_progress",
    "return_timeout": "return_timeout",
    "handle_touch": "handle_touch",
    "pick_timeout": "pick_timeout",
    "unplaced_timeout": "unplaced_timeout",
    "left_early": "left_early",
    "stood_far": "stood_far",
    "watchdog_torque": "watchdog_torque",
    "watchdog_joint_limit": "watchdog_joint_limit",
    "watchdog_joint_speed": "watchdog_joint_speed",
    "watchdog_tilt": "watchdog_tilt",
    "motor_thermal": "motor_thermal",
}

# The truncation by return_timeout is logged as its own end cause
RETURN_TERM = "return_timeout"


@dataclasses.dataclass(frozen=True)
class TerminationTermSpec:
    name: str
    is_timeout: bool
    params: Dict[str, Any]


@dataclasses.dataclass(frozen=True)
class TerminationSpec:
    terms: Tuple[TerminationTermSpec, ...]
    max_episode_length: int

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(term.name for term in self.terms)


def max_episode_length(config: Any, dt: float) -> int:
    return math.ceil(float(config.simulator.config.sim.max_episode_length_s) / float(dt))


STRING_PARAMS: Tuple[str, ...] = ("torque_source", "start")


def term_parameter(name: str, value: Any) -> Any:
    if name == PHASES_PARAM:
        return None if value is None else tuple(int(phase) for phase in value)
    if name in STRING_PARAMS:
        return str(value)
    return float(value)


def needs_command_phase(spec: TerminationSpec) -> bool:
    return any(term.params.get(PHASES_PARAM) is not None for term in spec.terms)


def termination_spec(config: Any, dt: float) -> TerminationSpec:
    steps = max_episode_length(config, dt)
    terms = []
    for name, term_cfg in config.termination.terms.items():
        if name not in TERMS:
            raise NotImplementedError(f"termination term '{name}' ({term_cfg.func}) is not ported")
        func_name = str(term_cfg.func).split(":")[-1]
        if func_name != TERM_FUNCS[name]:
            raise NotImplementedError(
                f"termination term '{name}' resolves to '{func_name}', expected '{TERM_FUNCS[name]}'"
            )
        params = {key: term_parameter(key, value) for key, value in (term_cfg.params or {}).items()}
        if name == "timeout":
            params["max_episode_length"] = steps
        terms.append(TerminationTermSpec(name=name, is_timeout=bool(term_cfg.is_timeout), params=params))
    return TerminationSpec(terms=tuple(terms), max_episode_length=steps)


def non_finite_state(view: TerminationView, dof_pos: jax.Array, root_pos: jax.Array, root_quat: jax.Array) -> jax.Array:
    finite = (
        jnp.all(jnp.isfinite(root_pos), axis=1)
        & jnp.all(jnp.isfinite(root_quat), axis=1)
        & jnp.all(jnp.isfinite(view.root_lin_vel), axis=1)
        & jnp.all(jnp.isfinite(view.root_ang_vel), axis=1)
        & jnp.all(jnp.isfinite(dof_pos), axis=1)
        & jnp.all(jnp.isfinite(view.dof_vel), axis=1)
    )
    return ~finite


def check(
    spec: TerminationSpec, view: TerminationView, terrain_height: TerrainHeightFn
) -> Tuple[jax.Array, jax.Array, Dict[str, jax.Array]]:
    """Return the OR of the failure terms, the OR of the timeout terms and each term's flags."""
    num_envs = view.episode_length.shape[0]
    reset_flags = jnp.zeros((num_envs,), dtype=bool)
    timeout_flags = jnp.zeros((num_envs,), dtype=bool)
    per_term: Dict[str, jax.Array] = {}
    for term in spec.terms:
        result = TERMS[term.name](view, terrain_height, **term.params)
        per_term[term.name] = result
        if term.is_timeout:
            timeout_flags = timeout_flags | result
        else:
            reset_flags = reset_flags | result
    return reset_flags, timeout_flags, per_term


def reset_flags_except(spec: TerminationSpec, per_term: Dict[str, jax.Array], excluded: Tuple[str, ...]) -> jax.Array:
    num_envs = next(iter(per_term.values())).shape[0]
    flags = jnp.zeros((num_envs,), dtype=bool)
    for term in spec.terms:
        if not term.is_timeout and term.name not in excluded:
            flags = flags | per_term[term.name]
    return flags


END_CAUSE_KEY = "end_cause"


def end_cause(spec: TerminationSpec, per_term: Dict[str, jax.Array], num_envs: int) -> jax.Array:
    """Return 1 + the index of the first failure term that fired, 0 for none. Shape [N] int32."""
    cause = jnp.zeros((num_envs,), dtype=jnp.int32)
    for index in reversed(range(len(spec.terms))):
        term = spec.terms[index]
        if not term.is_timeout:
            cause = jnp.where(per_term[term.name], index + 1, cause)
    return cause


# Legs of a round trip, by the phase of the task command at the end of the episode
END_CAUSE_LEGS: Tuple[str, ...] = ("out", "wait", "back", "home")
# Log causes of an episode that no failure term ended
END_CAUSE_TIMEOUT, END_CAUSE_HOME, END_CAUSE_NONFINITE = "timeout", "home", "nonfinite"
END_CAUSE_UNPLACED = "unplaced"
END_CAUSE_RETURN = RETURN_TERM
END_CAUSE_PREFIX = "EndCause/"


def _has_return(spec: TerminationSpec) -> bool:
    return any(term.name == RETURN_TERM and term.is_timeout for term in spec.terms)


def end_cause_names(spec: TerminationSpec, with_placed: bool = False) -> Tuple[str, ...]:
    """Return the end cause names in order: the failure terms, then timeout, home and nonfinite."""
    names = tuple(term.name for term in spec.terms if not term.is_timeout) + (END_CAUSE_TIMEOUT, END_CAUSE_HOME, END_CAUSE_NONFINITE)
    return names + ((END_CAUSE_UNPLACED,) if with_placed else ()) + ((END_CAUSE_RETURN,) if _has_return(spec) else ())


def end_cause_code(spec: TerminationSpec, per_term: Dict[str, jax.Array], truncated: jax.Array, phase: jax.Array,
                   placed: jax.Array | None = None) -> jax.Array:
    """Return the index into end_cause_names of what ends each episode now. Shape [N] int32."""
    fired = [term for term in spec.terms if not term.is_timeout]
    count = len(fired)
    code = jnp.where(truncated, jnp.where(phase == 3, count + 1, count), count + 2).astype(jnp.int32)
    if placed is not None:
        code = jnp.where(truncated & (phase == 3) & ~placed, count + 3, code)
    if _has_return(spec):
        code = jnp.where(truncated & per_term[RETURN_TERM], count + (4 if placed is not None else 3), code)
    for index in reversed(range(count)):
        code = jnp.where(per_term[fired[index].name], index, code)
    return code


def end_cause_info(spec: TerminationSpec, per_term: Dict[str, jax.Array], truncated: jax.Array, phase: jax.Array,
                   placed: jax.Array | None = None) -> Dict[str, jax.Array]:
    """Return {"EndCause/<cause>@<leg>": [N] float32} with 1 at the cause and leg of each end."""
    code = end_cause_code(spec, per_term, truncated, phase, placed)
    leg = jnp.clip(phase.astype(jnp.int32), 0, len(END_CAUSE_LEGS) - 1)
    return {key: ((code == index) & (leg == leg_index)).astype(jnp.float32)
            for key, index, leg_index in _end_cause_cells(spec, placed is not None)}


def _end_cause_cells(spec: TerminationSpec, with_placed: bool = False) -> Tuple[Tuple[str, int, int], ...]:
    cells = []
    for index, name in enumerate(end_cause_names(spec, with_placed)):
        for leg_index, leg_name in enumerate(END_CAUSE_LEGS):
            if name in (END_CAUSE_HOME, END_CAUSE_TIMEOUT, END_CAUSE_UNPLACED) and (name != END_CAUSE_TIMEOUT) != (leg_name == "home"):
                continue
            if name == END_CAUSE_RETURN and leg_name not in ("back", "home") and _has_return(spec):
                continue
            cells.append((f"{END_CAUSE_PREFIX}{name}@{leg_name}", index, leg_index))
    return tuple(cells)


def end_cause_blank(spec: TerminationSpec, num_envs: int, with_placed: bool = False) -> Dict[str, jax.Array]:
    return {key: jnp.zeros((num_envs,), dtype=jnp.float32) for key, _, _ in _end_cause_cells(spec, with_placed)}


def aggregate(
    reset_flags: jax.Array,
    timeout_flags: jax.Array,
    manual_reset: jax.Array | None = None,
    non_finite: jax.Array | None = None,
) -> Tuple[jax.Array, jax.Array]:
    """Return (terminated, truncated). Truncated is a timeout with no other end of the episode."""
    truncated = timeout_flags & ~reset_flags
    reset = reset_flags | truncated
    if non_finite is not None:
        reset = reset | non_finite
        truncated = truncated & ~non_finite
    if manual_reset is not None:
        reset = reset | manual_reset
        truncated = truncated & ~manual_reset
    return reset & ~truncated, truncated


def done(terminated: jax.Array, truncated: jax.Array) -> jax.Array:
    return terminated | truncated
