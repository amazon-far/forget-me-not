"""Motion tracking environment with a box that the robot picks up, carries and puts down."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from forget_me_not.environments.jax import randomization as randomization_module
from forget_me_not.environments.jax import terrain as terrain_module
from forget_me_not.environments.jax.tracking import box_retarget
from forget_me_not.environments.jax.tracking import box_contact as bx_module
from forget_me_not.environments.jax.tracking import command as command_module
from forget_me_not.environments.jax.tracking import motion as motion_module
from forget_me_not.environments.jax.tracking import fk_frames as fk_frames_module
from forget_me_not.environments.jax.tracking import obstacles as obstacles_module
from forget_me_not.environments.jax.tracking import rotations
from forget_me_not.environments.jax.tracking.config import TRACKER_PARAMS_KEY, motion_command_params
from forget_me_not.environments.jax.tracking.env import EVAL_CAUSES, LOG_KEYS_PREFIX, TERMINATION_CAUSES, RewardTerm, TrackingEnvJax
from forget_me_not.environments.jax.tracking.terms import TrackingView

BOX_PARAMS_KEY = "box"
REWARD_MODULE = "holosoma.managers.reward.terms.box_tracking"
OBSERVATION_MODULE = "holosoma.managers.observation.terms.box_tracking"
TERMINATION_MODULE = "holosoma.managers.termination.terms.box_tracking"

GRAVITY = 9.81
FLOOR_Z = 0.0
PICK_CLEARANCE_M = 0.05
PALM_NEAR_M = 0.01
PICK_TILT_RAD = float(np.deg2rad(30.0))
HOLD_STEPS = 25
DROP_FLOOR_M = 0.02
DROP_CENTRE_M = 0.25
DROP_TILT_RAD = float(np.deg2rad(45.0))
PLACE_SPEED = 0.05  # m/s
PLACE_FLOOR_M = 0.02
PLACE_TILT_RAD = float(np.deg2rad(15.0))
PLACE_RADIUS_M = 0.15
PLACE_PALM_OFF_M = 0.03
STAT_EPISODES = 1000.0
# Where the box rests during a motion without a box (m)
PARK_XY = (15.0, 15.0)
PARK_MIN_DISTANCE_M = 10.0
PARK_FLOOR_MARGIN_M = 1.0
PARK_OBSTACLE_GAP_M = 3.0

# Keys of internal_state
HALF_KEY = "box_half"
MASS_KEY = "box_mass"
HELPER_STEPS_KEY = "box_helper_steps"  # scalar, time steps so far
FULL_KEY = "box_full_episode"  # the episode started before the grasp
REST_SHIFT_KEY = "box_rest_shift"
PICK_HOLD_KEY = "box_pick_hold"  # time steps for which the pick-up test has held
PICKED_KEY = "box_picked"
PICK_STEP_KEY = "box_pick_step"  # -1 before the pick-up
DROPPED_KEY = "box_dropped"
PLACE_HOLD_KEY = "box_place_hold"
PLACED_KEY = "box_placed"
PLACE_ERROR_KEY = "box_place_error"  # horizontal distance to the target (m)
PLACE_YAW_KEY = "box_place_yaw_error"  # absolute yaw error (rad)
LIFT_MAX_KEY = "box_lift_max"  # peak height of the box bottom (m)
LIFT_LOG = "bx/lift_max_m"
TASK_KEYS = (FULL_KEY, PICK_HOLD_KEY, PICKED_KEY, PICK_STEP_KEY, DROPPED_KEY, PLACE_HOLD_KEY, PLACED_KEY, PLACE_ERROR_KEY, PLACE_YAW_KEY)

# Statistics at the end of episodes that started before the grasp
STAT_NAMES = ("box/pickup_rate", "box/drop_rate", "box/place_rate", "box/place_error_m", "box/pickup_time_s", "box/full_episodes")
# Means over the environments at every time step
METRIC_NAMES = ("box/error_pos", "box/error_ori", "box/palm_gap_left", "box/palm_gap_right", "box/helper_strength", "box/lowest_point",
                "box/ref_contact")


@dataclasses.dataclass(frozen=True)
class BoxSpec:
    """Settings of motion tracking with a box, config key tracker.box."""

    ref_half: Tuple[float, float, float]  # half sizes of the reference box (m)
    ref_offset_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # box origin in the mesh frame
    ref_offset_quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # wxyz, mesh frame
    object: str = "object"
    axes: Tuple[int, int, int] = (0, 1, 2)  # grasp, depth and up axis of the box
    depth_sign: float = 1.0  # +1 = the +depth face points to the robot
    nominal_half: Tuple[float, float, float] | None = None  # None = ref_half
    size_scale_range: Tuple[float, float] | None = None
    size_grid: int = 1
    retarget: bool = True
    mass_range: Tuple[float, float] = (1.0, 1.0)  # kg
    mass_ramp_steps: int = 0  # time steps to the full range, 0 = off
    mass_per_friction: float = 4.0  # mass cap per unit friction, 0 = off
    start_noise_xy: float = 0.0  # m
    start_noise_yaw: float = 0.0  # rad
    helper_fade_steps: int = 0  # time steps until the helper force is zero, 0 = off
    # Gains of the helper force, per unit mass and per unit inertia
    helper_kp: float = 100.0
    helper_kd: float = 20.0
    helper_rot_kp: float = 60.0
    helper_rot_kd: float = 12.0
    helper_gravity: float = 1.0
    helper_engage_m: float = 0.3
    seat_rest: bool = False
    seat_reset: bool = False
    calibrate_width: bool = True
    squeeze_m: float = 0.0
    contact_tolerance: float = 0.03  # palm to side face (m)
    approach_lengths: Tuple[float, ...] = ()  # walk lengths before each motion (m)
    approach_walks: Tuple[str, ...] = ("walk1_subject1", "walk1_subject2", "walk1_subject5", "walk3_subject1", "walk4_subject1")
    approach_max_turn_deg: float = 60.0
    approach_blend_s: float = 0.6
    approach_keep_direct: bool = True
    carry_lengths: Tuple[float, ...] = ()  # walk lengths inside the carry (m)
    carry_max_turn_deg: float = 90.0
    tail_s: float = 1.0
    squeeze_target_m: float = 0.0
    squeeze_ramp_s: float = 0.2
    residual_actions: bool = False  # PD target = reference + scaled action
    retarget_near_m: float = 0.10
    retarget_far_m: float = 0.25
    retarget_max_mean_m: float = 0.02
    retarget_max_peak_m: float = 0.06
    seat_palms: bool = False
    seat_upright: bool = False
    seat_flat: bool = True
    seat_tilt_deg: float = 12.0
    seat_ramp_s: float = 0.5
    seat_smooth_s: float = 0.2
    seat_lift_m: float = 0.02
    seat_edge_m: float = 0.02
    seat_iterations: int = 60
    dead_starts: bool = False
    set_down_rule: bool = False
    set_down_radius_m: float = 0.5
    set_down_lead_s: float = 1.0
    contact_curriculum: str | None = None  # None, switch, soft, stage
    contact_degree: float = 0.01
    contact_stage_start: float = 0.5
    contact_stage_end: float = 0.95
    contact_stage_min_scale: float = 0.05
    contact_soft_initial: float = 1.0
    contact_soft_end: float = 0.9
    contact_soft_solimp: Tuple[float, float, float] = (0.015, 1.0, 0.03)
    window_logs: bool = False
    lift_log: bool = False  # needs window_logs
    success_pos_scale: float = 1.0  # factor on the position tolerances
    success_scale: float = 1.0  # factor on the other tolerances

    def __post_init__(self) -> None:
        if self.contact_curriculum is not None and self.contact_curriculum not in ("switch", "soft", "stage"):
            raise ValueError(f"box contact_curriculum must be None, 'switch', 'soft' or 'stage', got {self.contact_curriculum!r}")
        if not (self.set_down_radius_m > 0.0 and self.set_down_lead_s >= 0.0 and self.contact_degree > 0.0
                and 0.0 <= self.contact_stage_start < self.contact_stage_end <= 1.0 and 0.0 < self.contact_stage_min_scale <= 1.0
                and self.contact_soft_end > 0.0 and 0.0 <= self.contact_soft_initial <= 1.0):
            raise ValueError(f"box set_down_* / contact_*: bad values {self}")
        if not (self.success_pos_scale >= 1.0 and self.success_scale >= 1.0):
            raise ValueError(f"box success_pos_scale / success_scale loosen the box success tests: they must be >= 1, got {self}")
        if self.lift_log and not self.window_logs:
            raise ValueError("box lift_log is one of the window logs: it needs window_logs")
        if self.seat_upright and not self.seat_palms:
            raise ValueError("box seat_upright turns the box the pads are seated on: it needs seat_palms")
        if self.seat_ramp_s < 0.0 or self.seat_smooth_s < 0.0 or self.seat_lift_m < 0.0 or self.seat_edge_m < 0.0 or self.seat_iterations < 1:
            raise ValueError("box seat_ramp_s / seat_smooth_s / seat_lift_m / seat_edge_m must be >= 0 and seat_iterations >= 1")
        if sorted(self.axes) != [0, 1, 2]:
            raise ValueError(f"box axes must be a permutation of 0, 1, 2, got {self.axes}")
        if self.size_grid < 1:
            raise ValueError("box size_grid must be >= 1")
        if self.size_scale_range is not None and not 0.0 < self.size_scale_range[0] <= self.size_scale_range[1]:
            raise ValueError(f"box size_scale_range must be 0 < lo <= hi, got {self.size_scale_range}")
        if not 0.0 < self.mass_range[0] <= self.mass_range[1]:
            raise ValueError(f"box mass_range must be 0 < lo <= hi, got {self.mass_range}")

    @property
    def nominal(self) -> np.ndarray:
        return np.asarray(self.nominal_half if self.nominal_half is not None else self.ref_half, dtype=np.float64)

    def cells(self) -> np.ndarray:
        """Return the half sizes [C, 3] of the size cells along the grasp axis."""
        if self.size_scale_range is None or self.size_grid == 1:
            return self.nominal[None, :]
        lo, hi = self.size_scale_range
        grasp = self.axes[0]
        cells = []
        for factor in np.linspace(lo, hi, self.size_grid):
            half = self.nominal.copy()
            half[grasp] *= factor
            cells.append(half)
        return np.asarray(cells)

    def cell_halfwidth(self) -> float:
        """Return half the grid spacing, in scale units."""
        if self.size_scale_range is None:
            return 0.0
        lo, hi = self.size_scale_range
        if self.size_grid == 1:
            return 0.0
        return 0.5 * (hi - lo) / (self.size_grid - 1)


def box_spec(params: Mapping[str, Any] | None) -> BoxSpec:
    if not params:
        raise ValueError("a box tracking config needs params['tracker']['box']")
    fields = dict(params)
    for name in ("ref_half", "ref_offset_pos", "ref_offset_quat", "axes", "nominal_half", "size_scale_range", "mass_range", "approach_lengths", "approach_walks",
                 "carry_lengths", "contact_soft_solimp"):
        if fields.get(name) is not None:
            fields[name] = tuple(fields[name])
    unknown = set(fields) - {field.name for field in dataclasses.fields(BoxSpec)}
    if unknown:
        raise ValueError(f"unknown box settings {sorted(unknown)}")
    return BoxSpec(**fields)


@dataclasses.dataclass(frozen=True)
class SuccessTolerances:
    place_radius_m: float = PLACE_RADIUS_M
    place_floor_m: float = PLACE_FLOOR_M
    drop_centre_m: float = DROP_CENTRE_M
    palm_near_m: float = PALM_NEAR_M
    place_speed: float = PLACE_SPEED
    place_tilt_rad: float = PLACE_TILT_RAD
    pick_tilt_rad: float = PICK_TILT_RAD
    drop_tilt_rad: float = DROP_TILT_RAD
    place_palm_off_m: float = PLACE_PALM_OFF_M
    hold_steps: int = HOLD_STEPS


SHARED_TOLERANCES = SuccessTolerances()


def success_tolerances(spec: "BoxSpec | None") -> SuccessTolerances:
    pos = float(getattr(spec, "success_pos_scale", 1.0))
    other = float(getattr(spec, "success_scale", 1.0))
    if pos == 1.0 and other == 1.0:
        return SHARED_TOLERANCES
    return SuccessTolerances(
        place_radius_m=PLACE_RADIUS_M * pos, place_floor_m=PLACE_FLOOR_M * pos, drop_centre_m=DROP_CENTRE_M * pos, palm_near_m=PALM_NEAR_M * pos,
        place_speed=PLACE_SPEED * other, place_tilt_rad=PLACE_TILT_RAD * other, pick_tilt_rad=PICK_TILT_RAD * other,
        drop_tilt_rad=DROP_TILT_RAD * other, place_palm_off_m=PLACE_PALM_OFF_M / other, hold_steps=int(round(HOLD_STEPS / other)))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BoxFrames:
    """Pose and velocity of the reference box at every frame of the motion library."""

    pos: jax.Array
    quat: jax.Array  # xyzw
    lin_vel: jax.Array
    ang_vel: jax.Array  # world frame
    contact: jax.Array  # [T, 2], left and right hand


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BoxTrackingView(TrackingView):
    box_pos: jax.Array = None
    box_quat: jax.Array = None  # xyzw
    box_lin_vel: jax.Array = None
    box_ang_vel: jax.Array = None  # world frame
    box_half: jax.Array = None
    ref_box_pos: jax.Array = None
    ref_box_quat: jax.Array = None
    ref_box_lin_vel: jax.Array = None
    ref_box_ang_vel: jax.Array = None
    ref_contact: jax.Array = None  # [num_envs, 2], left and right hand
    palm_pos: jax.Array = None
    palm_gap: jax.Array = None  # gap to the side face (m)
    palm_inside: jax.Array = None  # the palm centre is within the side face
    palm_clearance: jax.Array = None  # distance to the box (m)
    target_pos: jax.Array = None  # where the reference puts the box down
    target_quat: jax.Array = None
    body_depth: jax.Array = None  # deepest body sphere inside the box (m)
    arm_depth: jax.Array = None  # deepest arm sphere inside the box (m)


def _mat_vec(mat: jax.Array, vec: jax.Array) -> jax.Array:
    return jnp.sum(mat * vec[..., None, :], axis=-1)


def _mat_t_vec(mat: jax.Array, vec: jax.Array) -> jax.Array:
    return jnp.sum(mat * vec[..., :, None], axis=-2)


def _lowest_point(pos: jax.Array, mat: jax.Array, half: jax.Array) -> jax.Array:
    return pos[..., 2] - jnp.sum(jnp.abs(mat[..., 2, :]) * half, axis=-1)


def box_down(view: Any, picked: jax.Array, dropped: jax.Array, up: int, fallen_m: float, tilt_rad: float) -> jax.Array:
    """Return True where the box was dropped after the pick-up, or fell or tipped before it."""
    mat = rotations.quaternion_to_matrix(view.box_quat)
    low = _lowest_point(view.box_pos, mat, view.box_half)
    before = (~picked) & ((low < FLOOR_Z - fallen_m) | (_tilt(mat, up) > tilt_rad))
    return dropped | before


def _tilt(mat: jax.Array, up: int) -> jax.Array:
    return jnp.arccos(jnp.clip(mat[..., 2, up], -1.0, 1.0))


def _yaw_of_axis(mat: jax.Array, axis: int) -> jax.Array:
    return jnp.arctan2(mat[..., 1, axis], mat[..., 0, axis])


def _wrap(angle: jax.Array) -> jax.Array:
    return jnp.remainder(angle + jnp.pi, 2.0 * jnp.pi) - jnp.pi


def box_position_error_exp(view: BoxTrackingView, sigma: float = 0.3, relative: bool = False) -> jax.Array:
    """Return exp(-distance^2 / sigma^2) of the box to the reference box.
    relative takes the better of that box in the world and moved to the robot in x, y and yaw."""
    def pay(ref_pos: jax.Array) -> jax.Array:
        diff = ref_pos - view.box_pos
        return jnp.exp(-jnp.sum(diff * diff, axis=-1) / sigma**2)

    out = pay(view.ref_box_pos)
    return jnp.maximum(out, pay(relative_ref_box(view)[0])) if relative else out


def upright_rest_quat(axes: Sequence[int]) -> np.ndarray:
    """Return the xyzw quaternion of an upright box with its grasp axis along world x."""
    grasp, depth, up = (int(a) for a in axes)
    mat = np.zeros((3, 3))
    mat[:, grasp] = (1.0, 0.0, 0.0)
    mat[:, up] = (0.0, 0.0, 1.0)
    mat[:, depth] = np.cross(mat[:, (depth + 1) % 3], mat[:, (depth + 2) % 3])
    wxyz = np.empty(4)
    mujoco.mju_mat2Quat(wxyz, mat.reshape(-1))
    return np.asarray([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])


def box_turn(spec: "BoxSpec", turn_deg: float) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float]]:
    """Return (offset quat wxyz, half) of the box frame turned by turn_deg about its up axis."""
    if turn_deg == 0.0:
        return tuple(spec.ref_offset_quat), tuple(spec.ref_half)
    grasp, depth, up = (int(a) for a in spec.axes)
    angle = np.deg2rad(turn_deg)
    turn = np.eye(3)
    a, b = (up + 1) % 3, (up + 2) % 3
    turn[a, a], turn[a, b], turn[b, a], turn[b, b] = np.cos(angle), -np.sin(angle), np.sin(angle), np.cos(angle)
    offset = box_retarget.quat_wxyz_to_mat(np.asarray(spec.ref_offset_quat, dtype=np.float64)[None])[0] @ turn
    half = np.asarray(spec.ref_half, dtype=np.float64).copy()
    if abs(turn_deg) == 90.0:
        half[grasp], half[depth] = half[depth], half[grasp]
    quat = box_retarget.mat_to_quat_wxyz(offset[None])[0]
    return tuple(float(v) for v in quat), tuple(float(v) for v in half)


def parked_box_path(frames: int, half: Sequence[float], axes: Sequence[int]) -> box_retarget.BoxPath:
    half = np.asarray(half, dtype=np.float64)
    up = int(axes[2])
    mat = np.zeros((3, 3))  # world from box
    mat[:, up] = (0.0, 0.0, 1.0)
    mat[:, (up + 1) % 3] = (1.0, 0.0, 0.0)
    mat[:, (up + 2) % 3] = (0.0, 1.0, 0.0)
    wxyz = np.empty(4)
    mujoco.mju_mat2Quat(wxyz, mat.reshape(-1))
    pos = np.tile(np.asarray([PARK_XY[0], PARK_XY[1], float(half[up])]), (int(frames), 1))
    return box_retarget.BoxPath(pos=pos, quat=np.tile(wxyz, (int(frames), 1)), half=half.copy())


def upright_box_quat(ref_quat: jax.Array, axes: Sequence[int]) -> jax.Array:
    """Return the reference box orientation with the tilt removed and the yaw kept, xyzw."""
    mat = rotations.quaternion_to_matrix(ref_quat)
    yaw = _yaw_of_axis(mat, int(axes[0]))
    zeros = jnp.zeros_like(yaw)
    turn = jnp.stack([zeros, zeros, jnp.sin(0.5 * yaw), jnp.cos(0.5 * yaw)], axis=-1)
    rest = jnp.broadcast_to(jnp.asarray(upright_rest_quat(axes), dtype=ref_quat.dtype), ref_quat.shape)
    return rotations.quat_mul(turn, rest)


def box_orientation_error_exp(view: BoxTrackingView, sigma: float = 0.4, relative: bool = False, upright: bool = False,
                              axes: Sequence[int] = (0, 1, 2)) -> jax.Array:
    """Return exp(-angle^2 / sigma^2) of the box to the reference box.
    relative works as in box_position_error_exp. upright keeps only the yaw of the reference."""
    def pay(ref_quat: jax.Array) -> jax.Array:
        if upright:
            ref_quat = upright_box_quat(ref_quat, axes)
        error = rotations.quat_error_magnitude(ref_quat, view.box_quat) ** 2
        return jnp.exp(-error / sigma**2)

    out = pay(view.ref_box_quat)
    return jnp.maximum(out, pay(relative_ref_box(view)[1])) if relative else out


def box_palm_contact(view: BoxTrackingView, sigma: float = 0.02) -> jax.Array:
    """Return exp(-gap^2 / sigma^2) of the palms on the hands that hold the box in the reference."""
    close = jnp.exp(-(view.palm_gap * view.palm_gap) / sigma**2) * view.palm_inside
    weight = view.ref_contact
    return jnp.sum(close * weight, axis=-1) / jnp.maximum(jnp.sum(weight, axis=-1), 1.0)


def box_palm_release(view: BoxTrackingView, distance: float = 0.05) -> jax.Array:
    """Return a ramp to 1 at distance for each palm that left the box as in the reference."""
    free = 1.0 - view.ref_contact
    off = jnp.clip(view.palm_gap / distance, 0.0, 1.0)
    return jnp.sum(off * free, axis=-1) / jnp.maximum(jnp.sum(free, axis=-1), 1.0)


REWARD_TERMS = {
    "box_position_error_exp": box_position_error_exp,
    "box_orientation_error_exp": box_orientation_error_exp,
    "box_palm_contact": box_palm_contact,
    "box_palm_release": box_palm_release,
}


def box_at_rest(view: BoxTrackingView, up: int) -> jax.Array:
    mat = rotations.quaternion_to_matrix(view.box_quat)
    low = _lowest_point(view.box_pos, mat, view.box_half)
    speed = rotations.norm(view.box_lin_vel)
    return (low <= FLOOR_Z + PLACE_FLOOR_M) & (speed < PLACE_SPEED) & (_tilt(mat, up) < PLACE_TILT_RAD)


def box_place_exp(view: BoxTrackingView, window: jax.Array, sigma: float = 0.1, up: int = 2) -> jax.Array:
    """Return window * exp(-d^2 / sigma^2) for a resting box at planar distance d to the target."""
    planar = (view.box_pos - view.target_pos)[:, :2]
    close = jnp.exp(-jnp.sum(planar * planar, axis=-1) / sigma**2)
    return window * box_at_rest(view, up).astype(close.dtype) * close


def box_palm_off(view: BoxTrackingView, window: jax.Array, distance: float = 0.03) -> jax.Array:
    """Return clip(clearance / distance, 0, 1) of the palms that the reference took off the box."""
    free = (1.0 - view.ref_contact) * window[:, None]
    off = jnp.clip(view.palm_clearance / distance, 0.0, 1.0)
    return jnp.sum(off * free, axis=-1) / jnp.maximum(jnp.sum(free, axis=-1), 1.0)


WINDOW_REWARD_TERMS = {"box_place_exp": box_place_exp, "box_palm_off": box_palm_off}
PLACE_WINDOW_PHASES = ("set_down", "stand")


def place_window_frames(env: Any) -> np.ndarray:
    """Return [T]: 1 on the frames where the reference sets the box down or stands after it."""
    from forget_me_not.environments.jax.tracking import clip_metrics as clip_metrics_module

    out = np.zeros(len(np.asarray(env.library.frame_clip)), dtype=np.float32)
    for pieces in clip_metrics_module.library_phase_pieces(env, np.asarray(env.clip_has_box, dtype=bool)):
        for name, first, last in pieces:
            if name in PLACE_WINDOW_PHASES:
                out[int(first):int(last) + 1] = 1.0
    return out


def _in_anchor(view: BoxTrackingView, vec: jax.Array) -> jax.Array:
    return rotations.quat_rotate_inverse(view.robot_ref_quat, vec)


def box_pos_b(view: BoxTrackingView) -> jax.Array:
    """Return the box centre in the torso frame."""
    return _in_anchor(view, view.box_pos - view.robot_ref_pos)


def box_ori_b(view: BoxTrackingView) -> jax.Array:
    """Return the first two columns of the box rotation matrix in the torso frame."""
    _, orientation = rotations.subtract_frame_transforms(view.robot_ref_pos, view.robot_ref_quat, view.box_pos, view.box_quat)
    return rotations.rot6d(orientation)


def box_lin_vel_b(view: BoxTrackingView) -> jax.Array:
    return _in_anchor(view, view.box_lin_vel)


def relative_ref_box(view: BoxTrackingView) -> Tuple[jax.Array, jax.Array]:
    """Return (pos, quat) of the reference box moved to the robot in x, y and yaw."""
    anchor_pos, anchor_quat = view.reference.ref_pos, view.reference.ref_quat
    delta = rotations.yaw_quat(rotations.quat_mul(view.robot_ref_quat, rotations.quat_conjugate(anchor_quat)))
    height = (anchor_pos - view.robot_ref_pos).at[..., :2].set(0.0)
    pos = view.robot_ref_pos + height + rotations.quat_apply(delta, view.ref_box_pos - anchor_pos)
    return pos, rotations.quat_mul(delta, view.ref_box_quat)


def box_ang_vel_b(view: BoxTrackingView) -> jax.Array:
    return _in_anchor(view, view.box_ang_vel)


def box_size(view: BoxTrackingView) -> jax.Array:
    """Return the full sizes of the box along its own axes (m)."""
    return 2.0 * view.box_half


def box_ref_pos_b(view: BoxTrackingView) -> jax.Array:
    return _in_anchor(view, view.ref_box_pos - view.robot_ref_pos)


def box_palm_gaps(view: BoxTrackingView) -> jax.Array:
    """Return [gap_left, gap_right, ref_left, ref_right]: palm gaps and reference contact flags."""
    return jnp.concatenate([view.palm_gap, view.ref_contact], axis=-1)


OBSERVATION_TERMS = {
    "box_pos_b": box_pos_b,
    "box_ori_b": box_ori_b,
    "box_lin_vel_b": box_lin_vel_b,
    "box_ang_vel_b": box_ang_vel_b,
    "box_size": box_size,
    "box_ref_pos_b": box_ref_pos_b,
    "box_palm_gaps": box_palm_gaps,
}
OBSERVATION_DIMS = {"box_pos_b": 3, "box_ori_b": 6, "box_lin_vel_b": 3, "box_ang_vel_b": 3, "box_size": 3, "box_ref_pos_b": 3, "box_palm_gaps": 4}


class BoxTrackingEnvJax(TrackingEnvJax):
    def __init__(self, config: Any, mj_model: mujoco.MjModel, num_envs: int, impl: str = "jax", device: Any = None,
                 naconmax: int | None = None, njmax: int | None = None, is_evaluating: bool = False, battery: str | None = None,
                 candidates: Any = None):
        params = dict(motion_command_params(config).get(TRACKER_PARAMS_KEY) or {})
        self.box = box_spec(params.get(BOX_PARAMS_KEY))
        grasp = getattr(config.simulator.config, "grasp_contacts", None)
        if grasp is None or not grasp.palms:
            raise ValueError("the box tracker needs simulator.config.grasp_contacts with palms (the paddles the metrics read)")
        if grasp.object != self.box.object:
            raise ValueError(f"grasp_contacts.object {grasp.object!r} is not the box {self.box.object!r}")
        self.grasp = grasp
        self.palm_half = np.asarray(grasp.palm_half_size, dtype=np.float64)
        self.palm_offset = np.asarray(grasp.palm_offset, dtype=np.float64)
        self.palm_yaw = float(getattr(grasp, "palm_yaw", 0.0) or 0.0)
        self._box_lost: Dict[str, float] | None = None
        if self.box.squeeze_target_m > 0.0 and not self.box.residual_actions:
            raise ValueError("box.squeeze_target_m moves the PD target at action 0: it needs box.residual_actions")
        if not bool(dict(params).get("recompute_velocities", True)):
            raise ValueError("the box tracker recomputes every velocity from the positions (its slim clips store none)")
        super().__init__(config, mj_model, num_envs, impl=impl, device=device, naconmax=naconmax, njmax=njmax, is_evaluating=is_evaluating,
                         battery=battery, candidates=candidates)
        if battery is not None:
            raise NotImplementedError("the memory battery is not built for the box tracker")
        if self.draw_tables is not None:
            # The box tests assume a floor at z = 0, so obstacles need a motion without a box
            self._check_obstacles_off_the_box()
        elif getattr(self, "lt", None) is not None:
            self._check_lt_off_the_box()
        elif len(self.obstacle_geom_ids) and not getattr(self, "scene_terrain", False):
            raise NotImplementedError("the box tracker runs on the plane, without obstacles")
        if not bool(np.all(self.clip_has_box)):
            terrain_cfg = config.terrain.terrain_term
            floor = float(terrain_cfg.tracker_floor_half_extent) if self.terrain_mesh_type == "boxes" else float("inf")
            reach = max(abs(PARK_XY[0]), abs(PARK_XY[1])) + float(np.linalg.norm(self.box.ref_half))
            if reach > floor - PARK_FLOOR_MARGIN_M:
                raise ValueError(f"ClipSpec.no_box: the parked box at {PARK_XY} reaches {reach:.1f} m, past the floor's "
                                 f"{floor:.1f} m half extent (minus {PARK_FLOOR_MARGIN_M} m)")
        extra = ("box_lost",) if self._box_lost is not None else ()
        self.termination_causes = tuple(self.termination_causes) + extra
        self.eval_causes = tuple(self.eval_causes) + extra
        self._set_down = jnp.asarray(bx_module.set_down_frames(self, self.box.set_down_lead_s)) if self.box.set_down_rule else None
        self._place_window = jnp.asarray(place_window_frames(self)) if getattr(self, "_place_terms", ()) else None
        self._contact = bx_module.contact_setup(self) if self.box.contact_curriculum is not None else None
        self._window_logs = bool(self.box.window_logs)
        self._lift_log = bool(self.box.lift_log)
        self._spheres = None
        self.dead_start_report = None
        if self._window_logs:
            self._spheres = bx_module.sphere_table(self.mj_model, self.joint_prefix)
            if self.tracker.frame_storage == "fk":
                self._window_clips = tuple(int(k) for k in np.flatnonzero(self.clip_has_box))
            else:
                self._window_clips = tuple(range(self.library.num_clips))
            self._windows = bx_module.window_names([self.library.clip_names[k] for k in self._window_clips])
            ref = bx_module.reference_box(self)
            frame_clip = np.asarray(self.library.frame_clip)
            held_up = ref["holding"] & ref["up"]
            puts_down = bx_module.set_down_frames(self, 0.0)
            clips = range(self.library.num_clips)
            held_count = np.bincount(frame_clip, weights=np.asarray(held_up, dtype=np.float64), minlength=len(clips))
            down_frames = int(round(bx_module.PUT_DOWN_S * float(self.library.fps)))
            down_count = np.bincount(frame_clip, weights=np.asarray(puts_down, dtype=np.float64), minlength=len(clips))
            starts = np.asarray(self.library.clip_start)
            self._held_clip = jnp.asarray(held_count > 0)
            self._putdown_clip = jnp.asarray(down_count >= down_frames)
            self._lift_clip = jnp.asarray((held_count > 0) & ~np.asarray(ref["up"], dtype=bool)[starts.astype(np.int64)])

    def _check_lt_off_the_box(self) -> None:
        """Check that static obstacles stay off motions with a box and off the parked box."""
        if not all(spec.no_box for spec in self.tracker.clips):
            raise NotImplementedError("tracker.long_horizon: LT's landmarks are built for clips without a box only (ClipSpec.no_box)")
        if self.lt_table is not None:
            table = self.lt_table
            used = np.arange(table.centre.shape[1])[None, :] < table.rows[:, None]
            gaps = np.linalg.norm(table.centre[..., :2] - np.asarray(PARK_XY)[None, None, :], axis=-1) - np.linalg.norm(table.half[..., :2], axis=-1)
            if np.any(used & (gaps < PARK_OBSTACLE_GAP_M)):
                raise ValueError(f"tracker.long_horizon: a landmark place is within {PARK_OBSTACLE_GAP_M} m of the parked box at {PARK_XY}")
        near = getattr(self, "near_table", None)
        if near is not None:
            used = np.arange(near.centre.shape[2])[None, None, :] < near.rows[:, :, None]
            gaps = np.linalg.norm(near.centre[..., :2] - np.asarray(PARK_XY), axis=-1) - np.linalg.norm(near.half[..., :2], axis=-1)
            if np.any(used & (gaps < PARK_OBSTACLE_GAP_M)):
                raise ValueError(f"tracker.long_horizon.near: a place is within {PARK_OBSTACLE_GAP_M} m of the parked box at {PARK_XY}")

    def _obstacle_sphere_skip_geoms(self, mj_model: mujoco.MjModel) -> Tuple[int, ...]:
        return obstacles_module.grasp_geom_ids(mj_model, self.grasp)

    def _check_obstacles_off_the_box(self) -> None:
        if self.obstacles.landmarks > 0 or self.obstacles.doorway or self.obstacles.hide_from_camera_on_return:
            raise NotImplementedError("the box tracker's obstacles: no landmarks, doorway or hide_from_camera_on_return")
        if self.spheres is None:
            raise ValueError("the box tracker's obstacles need the robot spheres")
        boxed = np.flatnonzero(self.clip_has_box & ~self._clip_no_obstacles)
        if len(boxed):
            names = [self.library.clip_names[int(k)] for k in boxed]
            raise NotImplementedError(f"the box tracker draws obstacles on box-free clips only: set ClipSpec.no_obstacles on {names}")
        clips = np.asarray(self.candidates.clip)
        if np.any(self._clip_no_obstacles[clips]):
            raise ValueError("an obstacle candidate on a ClipSpec.no_obstacles clip")
        if len(clips) and not bool(self.clip_has_box.all()):
            centre = np.asarray(self.candidates.centre, dtype=np.float64)[:, :2]
            half = (np.asarray(self.candidates.half, dtype=np.float64)[:, :2] if self.candidates.half is not None
                    else np.broadcast_to(np.asarray(self.obstacles.size, dtype=np.float64)[:2] / 2.0, centre.shape))
            gap = np.maximum(np.abs(centre - np.asarray(PARK_XY)[None, :]) - half, 0.0)
            nearest = float(np.min(np.linalg.norm(gap, axis=-1)))
            if nearest < PARK_OBSTACLE_GAP_M:
                raise ValueError(f"an obstacle candidate comes {nearest:.2f} m from the parked box at {PARK_XY} (needs {PARK_OBSTACLE_GAP_M} m)")

    def _resolve_addresses(self) -> None:
        model = self.mj_model
        prefix = None
        first = self.dof_names[0]
        for candidate in ("", "robot_"):
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, candidate + first) != -1:
                prefix = candidate
                break
        if prefix is None:
            raise ValueError(f"no joint in the model matches DOF name '{first}'")
        self.joint_prefix = prefix
        qpos_addrs, qvel_addrs = [], []
        for name in self.dof_names:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
            if joint_id == -1:
                raise ValueError(f"DOF joint '{prefix + name}' not found in the model")
            qpos_addrs.append(int(model.jnt_qposadr[joint_id]))
            qvel_addrs.append(int(model.jnt_dofadr[joint_id]))
        self.dof_qpos_addrs = np.asarray(qpos_addrs)
        self.dof_qvel_addrs = np.asarray(qvel_addrs)
        free_joints = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        body = int(model.jnt_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + first)])
        while int(model.body_parentid[body]) != 0:
            body = int(model.body_parentid[body])
        robot = [j for j in free_joints if int(model.jnt_bodyid[j]) == body]
        others = [j for j in free_joints if int(model.jnt_bodyid[j]) != body]
        if len(robot) != 1 or len(others) != 1:
            raise NotImplementedError(f"the box tracker expects the robot's free joint and one box's; found {len(free_joints)} free joints")
        root_qpos, root_qvel = int(model.jnt_qposadr[robot[0]]), int(model.jnt_dofadr[robot[0]])
        self.root_pos_slice = slice(root_qpos, root_qpos + 3)
        self.root_quat_slice = slice(root_qpos + 3, root_qpos + 7)
        self.root_lin_vel_slice = slice(root_qvel, root_qvel + 3)
        self.root_ang_vel_slice = slice(root_qvel + 3, root_qvel + 6)
        if model.nu != self.num_dof:
            raise NotImplementedError(f"model has {model.nu} actuators for {self.num_dof} DOFs")
        for index, name in enumerate(self.dof_names):
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + name) != index:
                raise NotImplementedError(f"actuator order does not match DOF order at '{name}'")
        self.box_body = int(model.jnt_bodyid[others[0]])
        self.box_qpos = int(model.jnt_qposadr[others[0]])
        self.box_qvel = int(model.jnt_dofadr[others[0]])
        geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == self.box_body]
        if len(geoms) != 1 or int(model.geom_type[geoms[0]]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            raise NotImplementedError(f"the box body must hold exactly one box geom, found {len(geoms)}")
        self.box_geom = int(geoms[0])
        self.box_geom_pos = np.asarray(model.geom_pos[self.box_geom], dtype=np.float32)
        if np.any(np.abs(self.box_geom_pos) > 1e-9) or np.any(np.abs(np.asarray(model.geom_quat[self.box_geom]) - np.array([1.0, 0, 0, 0])) > 1e-9):
            raise NotImplementedError("the box geom must sit at its body's origin, unrotated (the body frame is the box frame)")
        palm_ids = []
        for side in ("left", "right"):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}{side}_palm_collision")
            if gid == -1:
                raise ValueError(f"palm geom {prefix}{side}_palm_collision not in the model (grasp_contacts.palms)")
            palm_ids.append(gid)
        self.palm_geoms = np.asarray(palm_ids)
        arm_names = [f"{side}_{joint}_joint" for side in ("left", "right") for joint in box_retarget.ARM_JOINTS]
        self.arm_dof_index = np.asarray([self.dof_names.index(name) for name in arm_names])
        self.arm_qpos_addrs = self.dof_qpos_addrs[self.arm_dof_index]
        # Waist and arm joints, which start on the reference when the box is held
        upper = [self.dof_names.index(name) for name in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")] + list(self.arm_dof_index)
        self.upper_dof_index = np.asarray(upper)
        self.upper_qpos_addrs = self.dof_qpos_addrs[self.upper_dof_index]

    def _build_library(self, body_names: Tuple[str, ...], body_ids: np.ndarray):
        fk = self.reference_fk(body_names, body_ids)
        spec_box = self.box
        cells = spec_box.cells()
        retargeter = box_retarget.BoxRetargeter(
            self.mj_model, self.dof_names, self.root_pos_slice.start, self.dof_qpos_addrs, self.joint_prefix, self.palm_offset,
            axes=spec_box.axes, near_m=spec_box.retarget_near_m, far_m=spec_box.retarget_far_m, palm_yaw=self.palm_yaw,
        )
        names = list(body_names)
        wrist_index = {side: names.index(f"{side}_wrist_yaw_link") for side in ("left", "right")}
        clips, specs, boxes, halves, contacts, reports = [], [], [], [], [], []
        squeezes = []
        seat_weights, seat_diagnostics = [], []
        self.calibrated_half = []
        has_box = []
        no_obstacles = []
        fk_mode = self.tracker.frame_storage == "fk"
        for spec in self.tracker.clips:
            if spec.file.startswith("bones:") and not spec.no_box:
                raise ValueError(f"clip {spec.label}: a Bones-SEED motion has no box track; set tracker.bones.clip.no_box: true")
            if fk_mode and not spec.no_box:
                raise NotImplementedError(f"clip {spec.label}: tracker.frame_storage fk is built for clips without a box (ClipSpec.no_box)")
            if spec.no_box:
                if spec_box.squeeze_target_m > 0.0 or spec_box.approach_lengths or spec_box.carry_lengths:
                    raise NotImplementedError(f"clip {spec.label}: ClipSpec.no_box with the box's squeeze, approach or carry clips")
                if fk_mode:
                    clip = motion_module.build_clip(spec, body_names[:1], self.dof_names, False, fk=fk_frames_module.root_fk)
                else:
                    clip = motion_module.build_clip(spec, body_names, self.dof_names, self.tracker.recompute_velocities, fk=fk)
                path = parked_box_path(clip.num_frames, spec_box.ref_half, spec_box.axes)
                nearest = float(np.min(np.linalg.norm(np.asarray(clip.body_pos_w)[:, 0, :2] - np.asarray(PARK_XY)[None, :], axis=-1)))
                if nearest < PARK_MIN_DISTANCE_M:
                    raise ValueError(f"clip {spec.label}: its reference passes {nearest:.1f} m from the parked box at {PARK_XY} "
                                     f"(ClipSpec.no_box needs {PARK_MIN_DISTANCE_M} m)")
                self.calibrated_half.append([float(v) for v in path.half])
                clips.append(clip)
                specs.append(spec)
                boxes.append(path)
                halves.append(np.asarray(path.half, dtype=np.float32))
                contacts.append(np.zeros((clip.num_frames, 2), dtype=bool))
                if spec_box.seat_palms:
                    seat_weights.append(np.zeros(clip.num_frames))
                    seat_diagnostics.append(None)
                reports.append({"clip": clip.name, "no_box": True, "park_xy": list(PARK_XY)})
                has_box.append(False)
                no_obstacles.append(bool(spec.no_obstacles))
                continue
            if spec.mode != "forward" or spec.chain > 1:
                raise NotImplementedError(f"the box tracker takes forward clips only (clip {spec.label}: mode {spec.mode}, chain {spec.chain})")
            if float(spec.box_turn_deg) != 0.0 and not spec.file.startswith(box_retarget.OMNIRETARGET_PREFIX):
                raise NotImplementedError(f"clip {spec.label}: ClipSpec.box_turn_deg is built for OmniRetarget clips only")
            if spec.pieces:
                from forget_me_not.environments.jax.tracking import box_reference_sequence

                feet = [names.index(foot) for foot in ("left_ankle_roll_link", "right_ankle_roll_link")]
                clip, obj_pos, obj_quat = box_reference_sequence.box_sequence(spec, body_names, self.dof_names, fk, 1.0 / float(self.dt),
                                                                 np.asarray(self.default_dof_pos), wrist_index, feet)
                if spec.segment is not None:
                    a = int(round(float(spec.segment[0]) / float(self.dt)))
                    b = min(int(round(float(spec.segment[1]) / float(self.dt))), clip.num_frames)
                    clip = motion_module.segment_clip(clip, spec.segment, spec.stand_s if any(p.get("wait") for p in spec.pieces) else 0.0,
                                                      keep_stand=spec.segment_stand)
                    obj_pos, obj_quat = obj_pos[a:b], obj_quat[a:b]
                box = box_retarget.box_path_from_pose(obj_pos, obj_quat, spec_box.ref_offset_pos, spec_box.ref_offset_quat, spec_box.ref_half)
            elif spec.file.startswith(box_retarget.OMNIRETARGET_PREFIX):
                clip, box = self._omniretarget_clip(spec, fk)
            else:
                clip = motion_module.build_clip(spec, body_names, self.dof_names, self.tracker.recompute_velocities, fk=fk)
                frames = self._file_frames(spec, clip)
                box = box_retarget.load_box_path(spec.file, spec_box.ref_offset_pos, spec_box.ref_offset_quat, spec_box.ref_half, frames=frames)
            if spec_box.seat_rest:
                box = box_retarget.seat_resting(box, floor_z=FLOOR_Z)
            if spec_box.calibrate_width:
                try:
                    box = self._calibrated(clip, box, wrist_index)
                except ValueError as error:
                    # Leave out a motion in which both hands never hold the box
                    reports.append({"clip": clip.name, "excluded": str(error)})
                    continue
            self.calibrated_half.append([float(v) for v in box.half])
            cells = spec_box.cells() if not (spec_box.calibrate_width and spec_box.nominal_half is None) else box.half[None, :]
            if abs(float(spec.box_turn_deg)) == 90.0 and not (spec_box.calibrate_width and spec_box.nominal_half is None):
                # For the turned box, swap the grasp and depth half sizes
                cells = cells.copy()
                cells[:, [spec_box.axes[0], spec_box.axes[1]]] = cells[:, [spec_box.axes[1], spec_box.axes[0]]]
            for clip, box, index, half in self._variants(clip, box, fk, cells, len(self.calibrated_half)):
                name = clip.name if len(cells) == 1 else f"{clip.name}_cell{index}"
                if spec_box.retarget:
                    adapted, path, report = retargeter.adapt(clip, box, half, spec_box.depth_sign, fk, name)
                    if report["ik_residual_mean_m"] > spec_box.retarget_max_mean_m or report["ik_residual_max_m"] > spec_box.retarget_max_peak_m:
                        reports.append({"clip": name, "half": [float(v) for v in half], **report, "excluded": True})
                        continue
                else:
                    adapted, path, report = clip.replace(name=name), box_retarget.moved_box_path(box, half, spec_box.axes, spec_box.depth_sign), {}
                if spec_box.seat_palms:
                    weight = box_retarget.box_up_weight(path, 1.0 / float(self.dt), spec_box.seat_lift_m, spec_box.seat_ramp_s, FLOOR_Z)
                    if spec_box.seat_upright:
                        path = box_retarget.upright_box_path(path, spec_box.axes, weight)
                    adapted, seat_report = retargeter.seat_palms(adapted, path, weight, self.palm_half, fk, spec_box.seat_edge_m,
                                                                 int(round(spec_box.seat_smooth_s / float(self.dt))), spec_box.seat_iterations,
                                                                 flat=spec_box.seat_flat, clear=self._seat_clear_pairs(retargeter),
                                                                 box_qpos=self.box_qpos, box_geom=self.box_geom, tilt_rad=float(np.deg2rad(spec_box.seat_tilt_deg)))
                    report = {**report, **seat_report}
                    seat_weights.append(weight)
                    seat_diagnostics.append(retargeter.last_seat)
                clips.append(adapted)
                specs.append(spec)
                has_box.append(True)
                no_obstacles.append(bool(spec.no_obstacles))
                boxes.append(path)
                halves.append(np.asarray(half, dtype=np.float32))
                contacts.append(box_retarget.reference_contacts(adapted, path, wrist_index, self.palm_offset, spec_box.axes, spec_box.contact_tolerance,
                                                                pad_half=self.palm_half, palm_yaw=self.palm_yaw))
                if spec_box.squeeze_target_m > 0.0:
                    ramp = box_retarget.contact_ramp(contacts[-1], int(round(spec_box.squeeze_ramp_s / self.dt)))
                    squeezes.append(retargeter.squeeze_joints(adapted, path, ramp, spec_box.squeeze_target_m))
                reports.append({"clip": name, "half": [float(v) for v in half], **report})
        if not clips:
            raise ValueError("every adapted clip was left out (retarget_max_mean_m / retarget_max_peak_m): no box width the arms can hold")
        library = motion_module.assemble_library(self.tracker, clips, specs, self.dt,
                                                 frames_builder=self.fk_frames_builder(body_names, body_ids) if fk_mode else None)
        fps = library.fps
        pos, quat, lin, ang = [], [], [], []
        for path in boxes:
            lin_vel, ang_vel = box_retarget.box_velocities(path, fps)
            pos.append(path.pos)
            quat.append(path.quat[:, [1, 2, 3, 0]])
            lin.append(lin_vel)
            ang.append(ang_vel)
        contact = np.concatenate(contacts).astype(np.float32)
        if fk_mode:
            # A field that is the same on every frame is stored as one row
            self.box_frames = BoxFrames(
                pos=fk_frames_module.rows_or_const(np.concatenate(pos).astype(np.float32)),
                quat=fk_frames_module.rows_or_const(np.concatenate(quat).astype(np.float32)),
                lin_vel=fk_frames_module.rows_or_const(np.concatenate(lin).astype(np.float32)),
                ang_vel=fk_frames_module.rows_or_const(np.concatenate(ang).astype(np.float32)),
                contact=fk_frames_module.rows_or_const(contact),
            )
        else:
            self.box_frames = BoxFrames(
                pos=jnp.asarray(np.concatenate(pos), dtype=jnp.float32),
                quat=jnp.asarray(np.concatenate(quat), dtype=jnp.float32),
                lin_vel=jnp.asarray(np.concatenate(lin), dtype=jnp.float32),
                ang_vel=jnp.asarray(np.concatenate(ang), dtype=jnp.float32),
                contact=jnp.asarray(contact),
            )
        self.clip_half = jnp.asarray(np.stack(halves))
        self.squeeze_joint_pos = jnp.asarray(np.concatenate(squeezes)) if squeezes else None
        self.seat_weight = np.concatenate(seat_weights) if seat_weights else None
        self.seat_diagnostics = tuple(seat_diagnostics)
        ends = library.clip_end - 1
        self.target_frame = jnp.asarray(ends, dtype=jnp.int32)
        grasp_frames = []
        for start, end in zip(library.clip_start, library.clip_end):
            both = np.nonzero(contact[start:end].min(axis=1) > 0.5)[0]
            grasp_frames.append(start + (int(both[0]) if len(both) else end - start))
        self.grasp_frame = jnp.asarray(np.asarray(grasp_frames, dtype=np.int32))
        self.retarget_reports = tuple(reports)
        self.clip_has_box = np.asarray(has_box, dtype=bool)
        self._clip_no_obstacles = np.asarray(no_obstacles, dtype=bool)
        self._box_clip_mask = None
        self._box_frame_mask = None
        if not bool(self.clip_has_box.all()):
            self._box_clip_mask = jnp.asarray(self.clip_has_box)
            self._box_frame_mask = jnp.asarray(self.clip_has_box[np.asarray(library.frame_clip)].astype(np.float32))
        return library

    def _virtual_library_built(self) -> None:
        """Build the box tables of the chains drawn per environment, which all park the box."""
        if bool(np.any(self.clip_has_box)):
            raise NotImplementedError("tracker.chain_draw: the store's clips must all be box-free (ClipSpec.no_box)")
        frames, count, clips = self.box_frames, self.library.num_frames, self.library.num_clips

        def row(rows):
            if isinstance(rows, fk_frames_module.ConstRows):
                return rows.row
            values = np.asarray(rows)
            if not np.array_equal(values, np.broadcast_to(values[:1], values.shape)):
                raise ValueError("tracker.chain_draw: the store's box rows differ between frames (a box clip)")
            return values[0]

        rows = {name: row(getattr(frames, name)) for name in ("pos", "quat", "lin_vel", "ang_vel", "contact")}
        self.box_frames = BoxFrames(**{name: fk_frames_module.ConstRows(value, count) for name, value in rows.items()})
        half = np.asarray(self.clip_half)[0]
        self.clip_half = jnp.asarray(np.broadcast_to(half, (clips, 3)).copy())
        self.squeeze_joint_pos = None
        self.seat_weight = None
        ends = np.asarray(self.library.clip_end, dtype=np.int32)
        self.target_frame = jnp.asarray(ends - 1)
        self.grasp_frame = jnp.asarray(ends)
        self.clip_has_box = np.zeros(clips, dtype=bool)
        self._clip_no_obstacles = np.zeros(clips, dtype=bool)
        self._box_clip_mask = jnp.zeros((clips,), dtype=bool)
        self._box_frame_mask = jnp.zeros((count,), dtype=jnp.float32)
        x, y, z, w = (float(v) for v in rows["quat"])
        mat = np.asarray([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        up = int(self.box.axes[2])
        low = float(rows["pos"][2]) - float(np.sum(np.abs(mat[2, :]) * half))
        if self.box.seat_reset:
            low = max(low, FLOOR_Z)
        full = lambda value, dtype=np.float64: np.full(count, value, dtype=dtype)  # noqa: E731
        holding = bool(np.max(rows["contact"]) > 0.5)
        self._bx_reference_box = {"low": full(low), "tilt": full(float(np.arccos(np.clip(mat[2, up], -1.0, 1.0)))), "holding": full(holding, bool),
                                  "picked": full(False, bool), "up": full(low > FLOOR_Z + PICK_CLEARANCE_M, bool), "palm_dist": full(99.0),
                                  "planar_target": full(0.0), "tilt_margin": full(0.0)}

    def _seat_clear_pairs(self, retargeter: box_retarget.BoxRetargeter) -> Dict[str, Tuple[Tuple[int, int], ...]]:
        if getattr(self, "_seat_clear", None) is not None:
            return self._seat_clear
        model = self.mj_model
        box = int(self.box_geom)
        arm_bodies = {side: {int(model.dof_bodyid[a]) for a in arm.dof_addrs} | {int(arm.body_id)} for side, arm in retargeter.arms.items()}
        all_arms = set().union(*arm_bodies.values())
        root = int(model.body_rootid[int(model.dof_bodyid[int(self.dof_qvel_addrs[0])])])
        robot = {b for b in range(model.nbody) if int(model.body_rootid[b]) == root}
        pads = {int(g) for g in self.palm_geoms}
        out = {}
        for side, bodies in arm_bodies.items():
            geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies and g not in pads
                     and ((model.geom_contype[g] & model.geom_conaffinity[box]) or (model.geom_contype[box] & model.geom_conaffinity[g]))]
            pairs = [(g, box) for g in geoms]
            for index in range(model.npair):
                g1, g2 = int(model.pair_geom1[index]), int(model.pair_geom2[index])
                b1, b2 = int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])
                if b1 in bodies and b2 in robot and b2 not in all_arms:
                    pairs.append((g1, g2))
                elif b2 in bodies and b1 in robot and b1 not in all_arms:
                    pairs.append((g2, g1))
            out[side] = tuple(dict.fromkeys(pairs))
        self._seat_clear = out
        return out

    def _variants(self, clip: motion_module.Clip, box: box_retarget.BoxPath, fk, cells: np.ndarray, number: int):
        """Return (clip, box, cell index, cell half) for each approach walk and size cell."""
        spec = self.box
        variants = [(clip, box)] if (spec.approach_keep_direct or not spec.approach_lengths) else []
        for length in spec.approach_lengths:
            stretches = self._stretches(float(length))
            # Choose the walk by a fixed hash so that a config always builds the same motions
            walk_name, (start, end) = stretches[(number * 7919 + int(round(length * 100)) * 104729) % len(stretches)]
            walk = box_retarget._qpos_clip(self._walks[walk_name][start : end + 1], self.dof_names, fk, 1.0 / self.dt, f"{walk_name}_{start}")
            joined, path = box_retarget.with_approach(clip, box, walk, int(round(spec.approach_blend_s / self.dt)), fk, f"{clip.name}_walk{length:g}")
            variants.append((joined, path))
        if spec.carry_lengths:
            names = list(self.robot_body_names)
            wrist_index = {side: names.index(f"{side}_wrist_yaw_link") for side in ("left", "right")}
            carried = []
            for base_clip, base_box in variants:
                contact = box_retarget.reference_contacts(base_clip, base_box, wrist_index, self.palm_offset, spec.axes, spec.contact_tolerance,
                                                          pad_half=self.palm_half, palm_yaw=self.palm_yaw)
                split = box_retarget.carry_split(base_box, contact)
                if split is None:
                    continue
                for length in spec.carry_lengths:
                    stretches = self._stretches(float(length), spec.carry_max_turn_deg)
                    walk_name, (start, end) = stretches[(number * 104723 + int(round(length * 100)) * 7907) % len(stretches)]
                    walk = box_retarget._qpos_clip(self._walks[walk_name][start : end + 1], self.dof_names, fk, 1.0 / self.dt, f"{walk_name}_{start}")
                    carried.append(box_retarget.with_carry(base_clip, base_box, split, walk, self.dof_names, int(round(spec.approach_blend_s / self.dt)), fk,
                                                           f"{base_clip.name}_carry{length:g}", wrist_index))
            variants = variants + carried
        if spec.tail_s > 0.0:
            frames = int(round(spec.tail_s / self.dt))
            held = []
            for variant_clip, variant_box in variants:
                tail = motion_module.hold_last_frame(variant_clip, frames)
                joined = motion_module.concatenate([variant_clip, tail], variant_clip.name).replace(reversal=variant_clip.reversal, replays=variant_clip.replays)
                path = box_retarget.BoxPath(pos=np.concatenate([variant_box.pos, np.repeat(variant_box.pos[-1:], frames, axis=0)]),
                                            quat=np.concatenate([variant_box.quat, np.repeat(variant_box.quat[-1:], frames, axis=0)]),
                                            half=variant_box.half.copy())
                held.append((motion_module.recompute_velocities(joined), path))
            variants = held
        for variant_clip, variant_box in variants:
            for index, half in enumerate(cells):
                yield variant_clip, variant_box, index, half

    def _stretches(self, length: float, max_turn_deg: float | None = None):
        """Return [(walk, (start, end))] of the forward stretches of this length in the walks."""
        turn = self.box.approach_max_turn_deg if max_turn_deg is None else float(max_turn_deg)
        if not hasattr(self, "_walks"):
            self._walks = {name: box_retarget.load_lafan_qpos(name, 1.0 / self.dt) for name in self.box.approach_walks}
            self._stretch_cache = {}
        if (length, turn) not in self._stretch_cache:
            pool = []
            for name, qpos in self._walks.items():
                pool += [(name, window) for window in box_retarget.walk_stretches(qpos, 1.0 / self.dt, length, np.deg2rad(turn))]
            if not pool:
                raise ValueError(f"no LAFAN walk stretch of {length} m turning at most {turn} deg in {self.box.approach_walks}")
            self._stretch_cache[(length, turn)] = pool
        return self._stretch_cache[(length, turn)]

    def _calibrated(self, clip: motion_module.Clip, box: box_retarget.BoxPath, wrist_index: Dict[str, int]) -> box_retarget.BoxPath:
        """Return the box with its grasp half size set from the gap between the reference palms."""
        spec = self.box
        grasp = spec.axes[0]
        contact = box_retarget.reference_contacts(clip, box, wrist_index, self.palm_offset, spec.axes, spec.contact_tolerance + 0.02,
                                                  pad_half=self.palm_half, palm_yaw=self.palm_yaw)
        both = contact.min(axis=1)
        if not both.any():
            raise ValueError(f"clip {clip.name}: the reference never holds the box with both hands (width calibration)")
        gaps, _ = box_retarget.clip_pad_gaps(clip, box, wrist_index, self.palm_offset, self.palm_half, self.palm_yaw, spec.axes)
        inner = gaps[both] + box.half[grasp]
        half = box.half.copy()
        half[grasp] = float(np.median(inner)) + spec.squeeze_m
        return dataclasses.replace(box, half=half)

    def _omniretarget_clip(self, spec: Any, fk) -> Tuple[motion_module.Clip, box_retarget.BoxPath]:
        member = spec.file[len(box_retarget.OMNIRETARGET_PREFIX) :]
        clip, obj_pos, obj_quat = box_retarget.load_omniretarget_clip(member, self.dof_names, fk, 1.0 / self.dt, spec.label)
        fps = clip.fps
        frames = np.arange(clip.num_frames)
        if spec.start_s > 0.0 or spec.end_s is not None:
            end = clip.num_frames if spec.end_s is None else int(round(spec.end_s * fps))
            frames = frames[int(round(spec.start_s * fps)) : end]
        if spec.lead_s > 0.0:
            frames = np.concatenate([np.full(int(round(spec.lead_s * fps)), frames[0]), frames])
        if len(frames) != clip.num_frames or np.any(frames != np.arange(clip.num_frames)):
            picked = clip.replace(
                joint_pos=clip.joint_pos[frames], body_pos_w=clip.body_pos_w[frames], body_quat_w=clip.body_quat_w[frames],
                joint_vel=clip.joint_vel[frames], body_lin_vel_w=clip.body_lin_vel_w[frames], body_ang_vel_w=clip.body_ang_vel_w[frames],
            )
            clip = motion_module.recompute_velocities(picked)
        spec_box = self.box
        offset_quat, half = box_turn(spec_box, float(spec.box_turn_deg))
        box = box_retarget.box_path_from_pose(obj_pos[frames], obj_quat[frames], spec_box.ref_offset_pos, offset_quat, half)
        return clip, box

    @staticmethod
    def _file_frames(spec: Any, clip: motion_module.Clip) -> np.ndarray:
        """Return for each frame of the built motion its frame index in the motion file."""
        from forget_me_not.environments.jax.tracking.motion import resolve_clip_file

        with np.load(resolve_clip_file(spec.file)) as data:
            count = int(data["joint_pos"].shape[0])
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        frames = np.arange(count)
        if spec.start_s > 0.0 or spec.end_s is not None:
            end = count if spec.end_s is None else int(round(spec.end_s * fps))
            frames = frames[int(round(spec.start_s * fps)) : end]
        if spec.lead_s > 0.0:
            frames = np.concatenate([np.full(int(round(spec.lead_s * fps)), frames[0]), frames])
        if len(frames) != clip.num_frames:
            raise ValueError(f"clip {spec.label}: {len(frames)} file frames for {clip.num_frames} clip frames")
        return frames

    def _extra_reward_term(self, name: str, term: Any) -> RewardTerm | None:
        func = str(term.func)
        if not func.startswith(REWARD_MODULE + ":"):
            return None
        short = func.rsplit(":", 1)[1]
        if short not in REWARD_TERMS and short not in WINDOW_REWARD_TERMS:
            raise NotImplementedError(f"box reward term {name!r} ({short}) is not built")
        params = dict(term.params or {})
        if short == "box_orientation_error_exp" and params.get("upright"):
            if "axes" in params:
                raise ValueError(f"box reward term {name!r}: 'axes' comes from the box (BoxSpec.axes), not the config")
            params["axes"] = tuple(int(a) for a in self.box.axes)
        base = REWARD_TERMS.get(short)
        if short in WINDOW_REWARD_TERMS:
            if short == "box_place_exp":
                if "up" in params:
                    raise ValueError(f"box reward term {name!r}: 'up' comes from the box (BoxSpec.axes), not the config")
                params["up"] = int(self.box.axes[2])
            self._place_terms = getattr(self, "_place_terms", ()) + (name,)

            def base(view, _fn=WINDOW_REWARD_TERMS[short], **term_params):
                return _fn(view, self._place_window[view.motion_time], **term_params)

        fn = base
        if getattr(self, "_box_frame_mask", None) is not None:
            mask = self._box_frame_mask

            def fn(view, _fn=base, **term_params):
                return _fn(view, **term_params) * mask[view.motion_time]

        return RewardTerm(name=name, fn=fn, weight=float(term.weight), params=params)

    def _extra_termination_term(self, name: str, term: Any) -> bool:
        if str(term.func) != f"{TERMINATION_MODULE}:box_lost":
            return False
        params = dict(term.params or {})
        self._box_lost = {"max_pos_m": float(params.get("max_pos_m", 0.25)), "max_ori_rad": float(params.get("max_ori_rad", 0.8)),
                          "relative": bool(params.get("relative", False))}
        return True

    def _extra_observation_term(self, name: str, term_cfg: Any, params: Dict[str, Any]):
        func = str(term_cfg.func)
        if func != f"{OBSERVATION_MODULE}:{name}" or name not in OBSERVATION_TERMS:
            return None
        term = OBSERVATION_TERMS[name]
        return lambda view, internal_state, term=term: term(view)  # noqa: E731

    def initial_internal_state(self, dr_key: jax.Array) -> Dict[str, Any]:
        state = super().initial_internal_state(dr_key)
        n = self.num_envs
        state[HALF_KEY] = jnp.broadcast_to(self.clip_half[0], (n, 3))
        state[MASS_KEY] = jnp.full((n,), float(self.box.mass_range[0]))
        state[HELPER_STEPS_KEY] = jnp.zeros((), dtype=jnp.int32)
        state[FULL_KEY] = jnp.zeros((n,), dtype=bool)
        state[PICK_HOLD_KEY] = jnp.zeros((n,), dtype=jnp.int32)
        state[PICKED_KEY] = jnp.zeros((n,), dtype=bool)
        state[PICK_STEP_KEY] = jnp.full((n,), -1, dtype=jnp.int32)
        state[DROPPED_KEY] = jnp.zeros((n,), dtype=bool)
        state[PLACE_HOLD_KEY] = jnp.zeros((n,), dtype=jnp.int32)
        state[PLACED_KEY] = jnp.zeros((n,), dtype=bool)
        state[PLACE_ERROR_KEY] = jnp.zeros((n,))
        state[PLACE_YAW_KEY] = jnp.zeros((n,))
        if getattr(self, "_contact", None) is not None:
            state.update(bx_module.contact_initial(n, self.is_evaluating))
        if getattr(self, "_window_logs", False):
            state[bx_module.BOX_OK_KEY] = jnp.zeros((n,), dtype=bool)
        if getattr(self, "_lift_log", False):
            state[LIFT_MAX_KEY] = jnp.zeros((n,))
        if self.is_evaluating:
            for key in TASK_KEYS:
                state[f"eval/{key}"] = jnp.zeros_like(state[key])
            state.update({f"eval/{name}": jnp.zeros((n,)) for name in METRIC_NAMES})
            extra = (bx_module.CONTACT_LOGS if getattr(self, "_contact", None) is not None else ()) + (
                bx_module.DEPTH_METRICS if getattr(self, "_window_logs", False) else ())
            state.update({f"eval/{name}": jnp.zeros((n,)) for name in extra})
        return state

    def extra_log_names(self) -> Tuple[str, ...]:
        extra: Tuple[str, ...] = ()
        if getattr(self, "_contact", None) is not None:
            extra = extra + bx_module.CONTACT_LOGS
        if getattr(self, "_window_logs", False):
            extra = extra + bx_module.DEPTH_METRICS + bx_module.OVERALL_LOGS + tuple(
                name.format(window) for window in self._windows for name in bx_module.WINDOW_LOGS)
        if getattr(self, "_lift_log", False):
            extra = extra + (LIFT_LOG,)
        return METRIC_NAMES + STAT_NAMES + extra

    def _apply_dead_starts(self, dead: np.ndarray, label: str) -> None:
        """Remove the start frames at which the reference box would end the episode at once."""
        self.dead_start_report = bx_module.drop_dead_starts(self, dead, label)

    def _far_platform_shift(self, time: jax.Array, clip: jax.Array, key: jax.Array, internal_state: Dict[str, Any]):
        """Return None, or (box shift, on_far) where on_far marks a start on the second platform."""
        return None

    def _episode_box(self, time: jax.Array, half: jax.Array, clip: jax.Array, rest_shift: jax.Array | None = None):
        """Return (pos, quat, lin_vel, ang_vel, target_pos, target_quat) of the reference box."""
        frames = self.box_frames
        cell = self.clip_half[clip]
        axes = self.box.axes
        grasp, depth, up = axes
        shift = jnp.zeros_like(half)
        shift = shift.at[:, up].set(half[:, up] - cell[:, up])
        shift = shift.at[:, depth].set(self.box.depth_sign * (cell[:, depth] - half[:, depth]))
        quat = frames.quat[time]
        pos = frames.pos[time] + rotations.quat_apply(quat, shift)
        if rest_shift is not None:
            resting = (time <= self.grasp_frame[clip]).astype(pos.dtype)[:, None]
            pos = pos.at[:, :2].add(rest_shift * resting)
        target_time = self.target_frame[clip]
        target_quat = frames.quat[target_time]
        target_pos = frames.pos[target_time] + rotations.quat_apply(target_quat, shift)
        return pos, quat, frames.lin_vel[time], frames.ang_vel[time], target_pos, target_quat

    def _reset_objects(self, mjx_model: mjx.Model, qpos: jax.Array, qvel: jax.Array, time: jax.Array, clip: jax.Array, key: jax.Array,
                       internal_state: Dict[str, Any]):
        n = self.num_envs
        spec = self.box
        size_key, mass_key, xy_key, yaw_key = jax.random.split(jax.random.fold_in(key, 0xB0C5), 4)
        cell = self.clip_half[clip]
        if spec.size_scale_range is None:
            half = cell
        else:
            lo, hi = spec.size_scale_range
            nominal = jnp.asarray(spec.nominal, dtype=jnp.float32)[None, :]
            half = nominal * jax.random.uniform(size_key, (n, 3), minval=lo, maxval=hi)
            if spec.size_grid > 1:
                grasp = spec.axes[0]
                width = spec.cell_halfwidth()
                jitter = jax.random.uniform(jax.random.fold_in(size_key, 1), (n,), minval=-width, maxval=width)
                half = half.at[:, grasp].set(cell[:, grasp] + nominal[:, grasp] * jitter)
        lo, hi = spec.mass_range
        top = jnp.full((n,), float(hi))
        if spec.mass_ramp_steps > 0 and not self.is_evaluating:
            progress = jnp.clip(internal_state[HELPER_STEPS_KEY].astype(jnp.float32) / float(spec.mass_ramp_steps), 0.0, 1.0)
            top = lo + (top - lo) * progress
        if spec.mass_per_friction > 0.0:
            # Read the friction of this episode, which the base reset has already drawn
            friction = randomization_module._per_world(mjx_model.geom_friction, n, 2)[:, self.box_geom, 0]
            top = jnp.minimum(top, jnp.maximum(float(lo), spec.mass_per_friction * friction))
        mass = lo + (top - lo) * jax.random.uniform(mass_key, (n,))
        mjx_model = terrain_module.write_box_model(mjx_model, np.asarray([self.box_geom]), jnp.zeros((n, 1, 3)), half[:, None, :])
        body_mass = randomization_module._per_world(mjx_model.body_mass, n, 1).at[:, self.box_body].set(mass)
        full = 2.0 * half
        sq = full * full
        inertia = (mass[:, None] / 12.0) * jnp.stack([sq[:, 1] + sq[:, 2], sq[:, 0] + sq[:, 2], sq[:, 0] + sq[:, 1]], axis=-1)
        body_inertia = randomization_module._per_world(mjx_model.body_inertia, n, 2).at[:, self.box_body].set(inertia)
        mjx_model = mjx_model.tree_replace({"body_mass": body_mass, "body_inertia": body_inertia})
        far = self._far_platform_shift(time, clip, key, internal_state)
        rest_shift = None
        if far is not None:
            rest_shift, on_far = far
            root_xy = qpos[:, self.root_pos_slice.start : self.root_pos_slice.start + 2] + rest_shift * on_far.astype(qpos.dtype)[:, None]
            qpos = qpos.at[:, self.root_pos_slice.start : self.root_pos_slice.start + 2].set(root_xy)
            internal_state = dict(internal_state)
            internal_state[REST_SHIFT_KEY] = rest_shift
        pos, quat, lin_vel, ang_vel, _, _ = self._episode_box(time, half, clip)
        holding = jnp.max(self.box_frames.contact[time], axis=-1) > 0.5
        # At a start with the box held, the box follows the root noise and stays between the hands
        ref = command_module.reference(self.command_spec, time)
        root_pos = qpos[:, self.root_pos_slice]
        root_quat = qpos[:, self.root_quat_slice][:, jnp.array([1, 2, 3, 0])]
        noise_quat = rotations.quat_mul(root_quat, rotations.quat_conjugate(ref.root_quat))
        moved_pos = root_pos + rotations.quat_apply(noise_quat, pos - ref.root_pos)
        moved_quat = rotations.quat_mul(noise_quat, quat)
        hold = holding[:, None]
        if rest_shift is not None:
            pos = pos.at[:, :2].add(rest_shift * (time <= self.grasp_frame[clip]).astype(pos.dtype)[:, None])
        pos = jnp.where(hold, moved_pos, pos)
        quat = jnp.where(hold, moved_quat, quat)
        root_vel_noise = qvel[:, self.root_lin_vel_slice] - ref.root_lin_vel
        lin_vel = jnp.where(hold, lin_vel + root_vel_noise, lin_vel)
        upper = jnp.asarray(self.upper_qpos_addrs)
        qpos = qpos.at[:, upper].set(jnp.where(hold, ref.joint_pos[:, jnp.asarray(self.upper_dof_index)], qpos[:, upper]))
        if spec.start_noise_xy > 0.0 or spec.start_noise_yaw > 0.0:
            free = (~holding).astype(jnp.float32)[:, None]
            offset = jax.random.uniform(xy_key, (n, 2), minval=-spec.start_noise_xy, maxval=spec.start_noise_xy)
            pos = pos.at[:, :2].add(offset * free)
            yaw = jax.random.uniform(yaw_key, (n,), minval=-spec.start_noise_yaw, maxval=spec.start_noise_yaw) * free[:, 0]
            half_yaw = 0.5 * yaw
            delta = jnp.stack([jnp.zeros_like(yaw), jnp.zeros_like(yaw), jnp.sin(half_yaw), jnp.cos(half_yaw)], axis=-1)
            quat = rotations.quat_mul(delta, quat)
        if spec.seat_reset:
            low = _lowest_point(pos, rotations.quaternion_to_matrix(quat), half)
            pos = pos.at[:, 2].add(jnp.maximum(FLOOR_Z - low, 0.0))
        qpos = qpos.at[:, self.box_qpos : self.box_qpos + 3].set(pos)
        qpos = qpos.at[:, self.box_qpos + 3 : self.box_qpos + 7].set(quat[:, jnp.array([3, 0, 1, 2])])
        qvel = qvel.at[:, self.box_qvel : self.box_qvel + 3].set(lin_vel)
        qvel = qvel.at[:, self.box_qvel + 3 : self.box_qvel + 6].set(rotations.quat_rotate_inverse(quat, ang_vel))
        internal_state = dict(internal_state)
        internal_state[HALF_KEY] = half
        internal_state[MASS_KEY] = mass
        internal_state[FULL_KEY] = time <= self.grasp_frame[clip]
        if getattr(self, "_box_clip_mask", None) is not None:
            internal_state[FULL_KEY] = internal_state[FULL_KEY] & self._box_clip_mask[clip]
        internal_state[PICK_HOLD_KEY] = jnp.zeros((n,), dtype=jnp.int32)
        internal_state[PICKED_KEY] = holding & (pos[:, 2] - half[:, self.box.axes[2]] > FLOOR_Z + PICK_CLEARANCE_M)
        internal_state[PICK_STEP_KEY] = jnp.full((n,), -1, dtype=jnp.int32)
        internal_state[DROPPED_KEY] = jnp.zeros((n,), dtype=bool)
        internal_state[PLACE_HOLD_KEY] = jnp.zeros((n,), dtype=jnp.int32)
        internal_state[PLACED_KEY] = jnp.zeros((n,), dtype=bool)
        internal_state[PLACE_ERROR_KEY] = jnp.zeros((n,))
        internal_state[PLACE_YAW_KEY] = jnp.zeros((n,))
        if getattr(self, "_contact", None) is not None:
            mjx_model = bx_module.contact_write(self.box, self._contact, mjx_model, internal_state, n)
        if getattr(self, "_window_logs", False):
            internal_state[bx_module.BOX_OK_KEY] = jnp.zeros((n,), dtype=bool)
        if getattr(self, "_lift_log", False):
            internal_state[LIFT_MAX_KEY] = jnp.zeros((n,))
        return mjx_model, qpos, qvel, internal_state

    def torques(self, data: mjx.Data, actions_after_delay: jax.Array, internal_state: Dict[str, Any]) -> jax.Array:
        """Return the PD torques. residual_actions adds the scaled action to the reference pose."""
        if not self.box.residual_actions:
            return super().torques(data, actions_after_delay, internal_state)
        table = self.squeeze_joint_pos if self.squeeze_joint_pos is not None else self.command_spec.library.frames.joint_pos
        ref = table[internal_state[command_module.TIME_KEY]]
        dof_pos = data.qpos[:, self.dof_qpos_addrs]
        dof_vel = data.qvel[:, self.dof_qvel_addrs]
        scaled = actions_after_delay * self.action_scales
        torques = internal_state["kp_scale"] * self.p_gains * (scaled + ref - dof_pos) - internal_state["kd_scale"] * self.d_gains * dof_vel
        if self.clip_torques:
            limits = self.torque_clip_limits(internal_state)
            torques = jnp.clip(torques, -limits, limits)
            torques = self.ankle_motor_clip(torques, data, internal_state)
        return torques

    def helper_strength(self, internal_state: Dict[str, Any]) -> jax.Array:
        if self.box.helper_fade_steps <= 0 or self.is_evaluating:
            return jnp.zeros(())
        steps = internal_state[HELPER_STEPS_KEY].astype(jnp.float32)
        return jnp.clip(1.0 - steps / float(self.box.helper_fade_steps), 0.0, 1.0)

    def _pre_substep(self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any]) -> mjx.Data:
        if self.box.helper_fade_steps <= 0 or self.is_evaluating:
            return data
        spec = self.box
        strength = self.helper_strength(internal_state)
        time = internal_state[command_module.TIME_KEY]
        clip = internal_state[command_module.CLIP_KEY]
        half = internal_state[HALF_KEY]
        mass = internal_state[MASS_KEY]
        ref_pos, ref_quat, ref_lin, ref_ang, _, _ = self._episode_box(time, half, clip, internal_state.get(REST_SHIFT_KEY))
        pos = data.qpos[:, self.box_qpos : self.box_qpos + 3]
        quat = data.qpos[:, self.box_qpos + 3 : self.box_qpos + 7][:, jnp.array([1, 2, 3, 0])]
        lin = data.qvel[:, self.box_qvel : self.box_qvel + 3]
        ang = rotations.quat_apply(quat, data.qvel[:, self.box_qvel + 3 : self.box_qvel + 6])
        ref_mat = rotations.quaternion_to_matrix(ref_quat)
        ref_low = _lowest_point(ref_pos, ref_mat, half)
        error = ref_pos - pos
        engaged = (jnp.sum(error * error, axis=-1) < spec.helper_engage_m**2) & (ref_low > FLOOR_Z + DROP_FLOOR_M)
        gain = strength * engaged.astype(jnp.float32)
        force = mass[:, None] * (spec.helper_kp * error + spec.helper_kd * (ref_lin - lin))
        force = force.at[:, 2].add(mass * spec.helper_gravity * GRAVITY)
        # Rotation vector of ref * q^-1
        delta = rotations.quat_mul(ref_quat, rotations.quat_conjugate(quat))
        delta = jnp.where(delta[:, 3:4] < 0.0, -delta, delta)
        sin_half = rotations.norm(delta[:, :3])
        angle = 2.0 * jnp.arctan2(sin_half, delta[:, 3])
        rotvec = delta[:, :3] * (angle / jnp.maximum(sin_half, 1e-9))[:, None]
        full = 2.0 * half
        # Mean principal moment of a solid box
        inertia = mass * jnp.sum(full * full, axis=-1) / 18.0
        torque = inertia[:, None] * (spec.helper_rot_kp * rotvec + spec.helper_rot_kd * (ref_ang - ang))
        wrench = gain[:, None] * jnp.concatenate([force, torque], axis=-1)
        return data.replace(xfrc_applied=data.xfrc_applied.at[:, self.box_body].set(wrench))

    def view(self, data: mjx.Data, internal_state: Dict[str, Any], mjx_model: mjx.Model | None = None) -> BoxTrackingView:
        base = super().view(data, internal_state, mjx_model)
        fields = {field.name: getattr(base, field.name) for field in dataclasses.fields(TrackingView)}
        time = internal_state[command_module.TIME_KEY]
        clip = internal_state[command_module.CLIP_KEY]
        half = internal_state[HALF_KEY]
        pos = data.qpos[:, self.box_qpos : self.box_qpos + 3]
        quat = rotations.normalize(data.qpos[:, self.box_qpos + 3 : self.box_qpos + 7][:, jnp.array([1, 2, 3, 0])])
        lin = data.qvel[:, self.box_qvel : self.box_qvel + 3]
        ang = rotations.quat_apply(quat, data.qvel[:, self.box_qvel + 3 : self.box_qvel + 6])
        ref_pos, ref_quat, ref_lin, ref_ang, target_pos, target_quat = self._episode_box(time, half, clip, internal_state.get(REST_SHIFT_KEY))
        mat = rotations.quaternion_to_matrix(quat)
        palm_pos = data.geom_xpos[:, jnp.asarray(self.palm_geoms)]
        palm_mat = data.geom_xmat[:, jnp.asarray(self.palm_geoms)].reshape(self.num_envs, 2, 3, 3)
        local = _mat_t_vec(mat[:, None], palm_pos - pos[:, None, :])  # box frame
        grasp = self.box.axes[0]
        # Gap from the nearest palm corner to the side face, negative when the palm presses in
        offsets = jnp.asarray(box_retarget.CORNER_SIGNS * self.palm_half, dtype=jnp.float32)
        corners = palm_pos[:, :, None, :] + jnp.sum(palm_mat[:, :, None, :, :] * offsets[None, None, :, None, :], axis=-1)
        corner_local = jnp.sum(mat[:, None, None, :, :] * (corners - pos[:, None, None, :])[..., :, None], axis=-2)
        gap = jnp.min(jnp.abs(corner_local[..., grasp]), axis=-1) - half[:, None, grasp]
        outside = jnp.maximum(jnp.abs(corner_local) - half[:, None, None, :], 0.0)
        clearance = jnp.min(jnp.sqrt(jnp.sum(outside * outside, axis=-1)), axis=-1)
        inside = jnp.ones(gap.shape, dtype=bool)
        for axis in range(3):
            if axis != grasp:
                inside = inside & (jnp.abs(local[..., axis]) <= half[:, None, axis])
        return BoxTrackingView(
            **fields,
            box_pos=pos,
            box_quat=quat,
            box_lin_vel=lin,
            box_ang_vel=ang,
            box_half=half,
            ref_box_pos=ref_pos,
            ref_box_quat=ref_quat,
            ref_box_lin_vel=ref_lin,
            ref_box_ang_vel=ref_ang,
            ref_contact=self.box_frames.contact[time],
            palm_pos=palm_pos,
            palm_gap=gap,
            palm_inside=inside.astype(jnp.float32),
            palm_clearance=clearance,
            target_pos=target_pos,
            target_quat=target_quat,
            **self._depth_fields(data, pos, mat, half),
        )

    def _depth_fields(self, data: mjx.Data, pos: jax.Array, mat: jax.Array, half: jax.Array) -> Dict[str, jax.Array]:
        table = getattr(self, "_spheres", None)
        if table is None:
            return {}
        depth = bx_module.sphere_penetration(bx_module.sphere_centres(data, table), jnp.asarray(table["radii"]), pos, mat, half)
        body = jnp.max(jnp.where(jnp.asarray(table["is_body"])[None], depth, 0.0), axis=-1)
        arm = jnp.max(jnp.where(jnp.asarray(table["is_arm"])[None], depth, 0.0), axis=-1)
        return {"body_depth": body, "arm_depth": arm}

    def _set_down_rows(self, internal_state: Dict[str, Any]) -> jax.Array:
        """Return the mask of environments to which the set-down rule applies."""
        return jnp.ones((self.num_envs,), dtype=bool)

    def _set_down_ok(self, view: BoxTrackingView, internal_state: Dict[str, Any], low: jax.Array, tilt: jax.Array) -> jax.Array:
        """Return True where the box is set down where and when the reference sets it down."""
        if getattr(self, "_set_down", None) is None:
            return jnp.zeros((self.num_envs,), dtype=bool)
        ok = bx_module.set_down_ok(view, self._set_down, internal_state[command_module.TIME_KEY], float(self.box.set_down_radius_m), low, tilt)
        return ok & self._set_down_rows(internal_state)

    def _pre_terminations(self, view: BoxTrackingView, internal_state: Dict[str, Any], data: mjx.Data):
        internal_state = dict(internal_state)
        axes = self.box.axes
        tol = success_tolerances(self.box)
        mat = rotations.quaternion_to_matrix(view.box_quat)
        low = _lowest_point(view.box_pos, mat, view.box_half)
        tilt = _tilt(mat, axes[2])
        near = (jnp.abs(view.palm_gap) <= tol.palm_near_m) & (view.palm_inside > 0.5)
        both_near = jnp.all(near, axis=-1)
        picked, placed = internal_state[PICKED_KEY], internal_state[PLACED_KEY]
        pick_ok = (low >= FLOOR_Z + PICK_CLEARANCE_M) & both_near & (tilt < tol.pick_tilt_rad)
        pick_hold = jnp.where(pick_ok, internal_state[PICK_HOLD_KEY] + 1, 0)
        newly_picked = (~picked) & (pick_hold >= tol.hold_steps)
        picked = picked | newly_picked
        pick_step = jnp.where(newly_picked, internal_state["episode_length"], internal_state[PICK_STEP_KEY])
        planar = rotations.norm((view.box_pos - view.target_pos)[:, :2])
        at_target = planar <= tol.place_radius_m
        palms_mid = jnp.mean(view.palm_pos, axis=1)
        far_from_palms = rotations.norm(view.box_pos - palms_mid) > tol.drop_centre_m
        on_floor_elsewhere = (low <= FLOOR_Z + DROP_FLOOR_M) & ~at_target
        speed = rotations.norm(view.box_lin_vel)
        # A box that rests on the target is no drop when the hands leave it
        resting_on_target = at_target & (low <= FLOOR_Z + tol.place_floor_m) & (speed < tol.place_speed) & (tilt < tol.place_tilt_rad)
        drop_now = on_floor_elsewhere | (far_from_palms & ~resting_on_target) | (tilt > tol.drop_tilt_rad)
        if getattr(self, "_set_down", None) is not None:
            drop_now = drop_now & ~self._set_down_ok(view, internal_state, low, tilt)
        dropped = internal_state[DROPPED_KEY] | (picked & ~placed & drop_now)
        palms_off = jnp.all(view.palm_clearance >= tol.place_palm_off_m, axis=-1)
        place_ok = picked & (speed < tol.place_speed) & (low <= FLOOR_Z + tol.place_floor_m) & (tilt < tol.place_tilt_rad) & at_target & palms_off
        place_hold = jnp.where(place_ok, internal_state[PLACE_HOLD_KEY] + 1, 0)
        newly_placed = (~placed) & (place_hold >= tol.hold_steps)
        target_mat = rotations.quaternion_to_matrix(view.target_quat)
        yaw_error = jnp.abs(_wrap(_yaw_of_axis(mat, axes[0]) - _yaw_of_axis(target_mat, axes[0])))
        # A box that is turned by half a turn stands the same way
        yaw_error = jnp.minimum(yaw_error, jnp.pi - yaw_error)
        internal_state[PLACE_ERROR_KEY] = jnp.where(newly_placed, planar, internal_state[PLACE_ERROR_KEY])
        internal_state[PLACE_YAW_KEY] = jnp.where(newly_placed, yaw_error, internal_state[PLACE_YAW_KEY])
        internal_state[PICK_HOLD_KEY] = pick_hold
        internal_state[PICKED_KEY] = picked
        internal_state[PICK_STEP_KEY] = pick_step
        internal_state[DROPPED_KEY] = dropped
        internal_state[PLACE_HOLD_KEY] = place_hold
        internal_state[PLACED_KEY] = placed | newly_placed
        internal_state[HELPER_STEPS_KEY] = internal_state[HELPER_STEPS_KEY] + 1
        if getattr(self, "_window_logs", False):
            internal_state[bx_module.BOX_OK_KEY] = bx_module.box_kept(view, low, tilt, success_tolerances(self.box)) | self._set_down_ok(view, internal_state, low, tilt)
        if getattr(self, "_lift_log", False):
            up = low - FLOOR_Z
            internal_state[LIFT_MAX_KEY] = jnp.where(jnp.isfinite(up), jnp.maximum(internal_state[LIFT_MAX_KEY], up), internal_state[LIFT_MAX_KEY])
        if self.is_evaluating:
            for key in TASK_KEYS:
                internal_state[f"eval/{key}"] = internal_state[key]
        return view, internal_state

    def _extra_terminations(self, view: BoxTrackingView, internal_state: Dict[str, Any], data: Any) -> Dict[str, jax.Array]:
        if self._box_lost is None:
            return {}
        def lost(ref_pos: jax.Array, ref_quat: jax.Array) -> jax.Array:
            diff = ref_pos - view.box_pos
            far = jnp.sum(diff * diff, axis=-1) > self._box_lost["max_pos_m"] ** 2
            return far | (rotations.quat_error_magnitude(ref_quat, view.box_quat) > self._box_lost["max_ori_rad"])

        out = lost(view.ref_box_pos, view.ref_box_quat)
        if self._box_lost["relative"]:
            out = out & lost(*relative_ref_box(view))
        if getattr(self, "_box_clip_mask", None) is not None:
            out = out & self._box_clip_mask[internal_state[command_module.CLIP_KEY]]
        return {"box_lost": out}

    def _extra_ending_value_names(self) -> Tuple[str, ...]:
        return ("box_pos_m", "box_ori_deg", "box_rel_pos_m", "box_rel_ori_deg", "box_dz_m") if self._box_lost is not None else ()

    def _extra_ending_values(self, view: BoxTrackingView, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        if self._box_lost is None:
            return {}
        rel_pos, rel_quat = relative_ref_box(view)
        return {"box_pos_m": rotations.norm(view.ref_box_pos - view.box_pos),
                "box_ori_deg": jnp.degrees(rotations.quat_error_magnitude(view.ref_box_quat, view.box_quat)),
                "box_rel_pos_m": rotations.norm(rel_pos - view.box_pos),
                "box_rel_ori_deg": jnp.degrees(rotations.quat_error_magnitude(rel_quat, view.box_quat)),
                "box_dz_m": view.box_pos[:, 2] - view.ref_box_pos[:, 2]}  # + = above the reference

    def _extra_metrics(self, view: BoxTrackingView, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        mat = rotations.quaternion_to_matrix(view.box_quat)
        out = {
            "box/error_pos": rotations.norm(view.ref_box_pos - view.box_pos),
            "box/error_ori": rotations.quat_error_magnitude(view.ref_box_quat, view.box_quat),
            "box/palm_gap_left": view.palm_gap[:, 0],
            "box/palm_gap_right": view.palm_gap[:, 1],
            "box/helper_strength": jnp.broadcast_to(self.helper_strength(internal_state), (self.num_envs,)),
            "box/lowest_point": _lowest_point(view.box_pos, mat, view.box_half),
            "box/ref_contact": jnp.mean(view.ref_contact, axis=-1),
        }
        if getattr(self, "_contact", None) is not None:
            out.update(bx_module.contact_metrics(self.box, self._contact, internal_state))
        if getattr(self, "_window_logs", False):
            out["box/body_depth_cm"] = 100.0 * view.body_depth
            out["box/arm_depth_cm"] = 100.0 * view.arm_depth
            out["box/body_in_box"] = (view.body_depth > bx_module.BODY_IN_BOX_M).astype(jnp.float32)
        return out

    def _episode_end(self, internal_state: Dict[str, Any], done: jax.Array, terminated: jax.Array, truncated: jax.Array,
                     causes: Dict[str, jax.Array]) -> Dict[str, Any]:
        internal_state = dict(internal_state)
        full = done & internal_state[FULL_KEY]
        count = jnp.sum(full).astype(jnp.float32)
        picked = full & internal_state[PICKED_KEY]
        placed = full & internal_state[PLACED_KEY]
        n_picked = jnp.sum(picked).astype(jnp.float32)
        n_placed = jnp.sum(placed).astype(jnp.float32)
        weight = jnp.minimum(count / STAT_EPISODES, 1.0)

        def ema(name: str, value: jax.Array, active: jax.Array, w: jax.Array) -> None:
            key = f"{LOG_KEYS_PREFIX}{name}"
            internal_state[key] = jnp.where(active, internal_state[key] * (1.0 - w) + w * value, internal_state[key])

        ema("box/pickup_rate", n_picked / jnp.maximum(count, 1.0), count > 0, weight)
        ema("box/place_rate", n_placed / jnp.maximum(count, 1.0), count > 0, weight)
        weight_picked = jnp.minimum(n_picked / STAT_EPISODES, 1.0)
        n_dropped = jnp.sum(picked & internal_state[DROPPED_KEY]).astype(jnp.float32)
        ema("box/drop_rate", n_dropped / jnp.maximum(n_picked, 1.0), n_picked > 0, weight_picked)
        pick_time = jnp.sum(jnp.where(picked, internal_state[PICK_STEP_KEY], 0)).astype(jnp.float32) * self.dt / jnp.maximum(n_picked, 1.0)
        ema("box/pickup_time_s", pick_time, n_picked > 0, weight_picked)
        weight_placed = jnp.minimum(n_placed / STAT_EPISODES, 1.0)
        error = jnp.sum(jnp.where(placed, internal_state[PLACE_ERROR_KEY], 0.0)) / jnp.maximum(n_placed, 1.0)
        ema("box/place_error_m", error, n_placed > 0, weight_placed)
        key = f"{LOG_KEYS_PREFIX}box/full_episodes"
        internal_state[key] = internal_state[key] + count
        if getattr(self, "_window_logs", False) or getattr(self, "_contact", None) is not None:
            internal_state = self._bx_episode_end(internal_state, done, terminated, truncated, causes)
        return internal_state

    def _bx_episode_end(self, internal_state: Dict[str, Any], done: jax.Array, terminated: jax.Array, truncated: jax.Array,
                        causes: Dict[str, jax.Array]) -> Dict[str, Any]:
        """Update the per-motion box logs and the contact curriculum for the episodes that ended."""
        clip = internal_state[command_module.CLIP_KEY]
        rows = self._bx_rows(internal_state)
        ended = done & rows
        ok = internal_state.get(bx_module.BOX_OK_KEY, jnp.zeros_like(done))
        held = self._held_clip[clip] if getattr(self, "_window_logs", False) else jnp.ones_like(done)
        putdown = self._putdown_clip[clip] if getattr(self, "_window_logs", False) else jnp.zeros_like(done)
        # Success: the motion ends without a drop and the box is placed if the reference places it
        success = truncated & causes["clip_end"] & ok & ~internal_state[DROPPED_KEY] & (internal_state[PLACED_KEY] | ~putdown)
        if getattr(self, "_window_logs", False):
            length = internal_state["episode_length"].astype(jnp.float32) * float(self.dt)
            for k, window in zip(self._window_clips, self._windows):
                mine = ended & (clip == k)
                for name, value in (("bx/box_success_{}", success), ("bx/box_fail_{}", terminated), ("bx/try_s_{}", length)):
                    key = f"{LOG_KEYS_PREFIX}{name.format(window)}"
                    internal_state[key] = bx_module.ended_ema(internal_state[key], jnp.asarray(value, dtype=jnp.float32), mine)
            lift = self._lift_clip[clip] & internal_state[FULL_KEY]
            for name, value, ends in (("bx/put_down", internal_state[PLACED_KEY], ended & putdown), ("bx/pick_up", internal_state[PICKED_KEY], ended & lift),
                                      ("bx/try_s", length, ended)):
                key = f"{LOG_KEYS_PREFIX}{name}"
                internal_state[key] = bx_module.ended_ema(internal_state[key], jnp.asarray(value, dtype=jnp.float32), ends)
            if getattr(self, "_lift_log", False):
                key = f"{LOG_KEYS_PREFIX}{LIFT_LOG}"
                internal_state[key] = bx_module.ended_ema(internal_state[key], internal_state[LIFT_MAX_KEY].astype(jnp.float32), ended & lift)
        if getattr(self, "_contact", None) is not None:
            state = {key: internal_state[key] for key in bx_module.CONTACT_KEYS}
            state = bx_module.contact_update(self.box, state, ended & held, success, terminated, self.is_evaluating)
            internal_state.update(state)
        return internal_state

    def _bx_rows(self, internal_state: Dict[str, Any]) -> jax.Array:
        """Return the mask of environments that the box logs and the contact curriculum count."""
        return jnp.ones((self.num_envs,), dtype=bool)
