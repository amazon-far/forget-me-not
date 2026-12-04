from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.tracking import command as command_module
from forget_me_not.environments.jax.tracking import legs_swing as legs_swing_module
from forget_me_not.environments.jax.tracking import rotations

PARAMS_KEY = "clip_metrics"
SECTION = "Clips"
SUMS_LOG = "clip_metrics_sums"
SUMS_KEY = "clip_metrics_sums"  # [1, C, K] per-clip sums of this step
PREV_VEL_KEY = "clip_metrics_prev_dof_vel"
PREV_ACC_KEY = "clip_metrics_prev_dof_acc"
RETURN_KEY = "clip_metrics_return"  # [N] episode reward so far
LIFT_KEY = "clip_metrics_lift_max"  # [N] highest box of the episode (m)
HELD_KEY = "clip_metrics_held"  # [N] bool, box up at the hold's end
SEG_OK_KEY = "clip_metrics_seg_ok"  # [N, S] bool, phase exit passed
EVAL_KEY = "eval/clip_metrics_x"  # [N, K] rows per environment, evaluation only
CUE_KEY = "clip_metrics_cue"  # [N] int32 clip ids shown to the inputs

KINDS = ("walk", "box", "chain", "seq")
# Clips of the tracking task: LAFAN1 walks and OMOMO large-box pick-ups, durations in s
CLIP_TABLE: Tuple[Dict[str, Any], ...] = (
    {"id": 0, "name": "walk1_subject5", "kind": "walk", "duration_s": 261.32},
    {"id": 1, "name": "walk2_subject4", "kind": "walk", "duration_s": 238.18},
    {"id": 2, "name": "walk3_subject2", "kind": "walk", "duration_s": 246.62},
    {"id": 3, "name": "walk3_subject5", "kind": "walk", "duration_s": 246.62},
    {"id": 4, "name": "walk4_subject1", "kind": "walk", "duration_s": 163.92},
    {"id": 5, "name": "sub3_largebox_003", "kind": "box", "duration_s": 6.53},
    {"id": 6, "name": "sub3_largebox_028", "kind": "box", "duration_s": 6.43},
    {"id": 7, "name": "sub7_largebox_027", "kind": "box", "duration_s": 6.13},
    {"id": 8, "name": "sub7_largebox_029", "kind": "box", "duration_s": 6.93},
    {"id": 9, "name": "sub7_largebox_043", "kind": "box", "duration_s": 7.47},
    {"id": 10, "name": "sub8_largebox_006", "kind": "box", "duration_s": 7.2},
    {"id": 11, "name": "sub8_largebox_047", "kind": "box", "duration_s": 6.27},
    {"id": 12, "name": "sub10_largebox_081", "kind": "box", "duration_s": 4.17},
    {"id": 13, "name": "sub10_largebox_087", "kind": "box", "duration_s": 5.67},
    {"id": 14, "name": "sub12_largebox_077", "kind": "box", "duration_s": 7.97},
    {"id": 15, "name": "sub12_largebox_072", "kind": "box", "duration_s": 12.37},
    {"id": 16, "name": "sub12_largebox_080", "kind": "box", "duration_s": 10.6},
    {"id": 17, "name": "sub16_largebox_046", "kind": "box", "duration_s": 4.6},
    {"id": 18, "name": "sub16_largebox_028", "kind": "box", "duration_s": 8.0},
    {"id": 19, "name": "sub16_largebox_043", "kind": "box", "duration_s": 4.7},
)


# Box phases in their order in a clip
PHASES = ("approach", "lift", "hold", "turn", "carry", "set_down", "stand")
# Log names of the termination causes, any other cause keeps its own name
CAUSE_NAMES = {"bad_ref_pos": "height", "bad_ref_ori": "tilt", "bad_body_pos": "wrist_ankle", "lane": "off_path", "yaw": "heading",
               "box_lost": "box_lost", "obstacle": "obstacle"}
HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")

FLOOR_Z = 0.0
PICK_CLEARANCE_M = 0.05
DROP_CENTRE_M = 0.25
PALM_NEAR_M = 0.01
PLACE_TILT_RAD = float(np.deg2rad(15.0))
APPROACH_KEEP_M = 0.15
SET_DOWN_RADIUS_M = 0.5
TORQUE_SAT = 0.95
# Thresholds of the phase pieces
CARRY_HEIGHT_SHARE = 0.8
CARRY_SPEED = 0.25
TURN_RATE = 0.5
PHASE_SMOOTH_S = 0.5
PHASE_MIN_S = 0.4
PHASE_ENTER_S = 0.5


@dataclasses.dataclass(frozen=True)
class ClipMetricsParams:
    """Settings of the per-clip logs, read from tracker.clip_metrics."""

    clips: Tuple[Dict[str, Any], ...]  # {"id": int, "name": str, "kind": str}
    foot_contact_z: float = 0.07
    lag_window_s: float = 1.0  # search window on each side (s)
    lag_stride: int = 2  # frames between candidates
    lag_zero_cost: float = 0.002  # rad per frame of lag
    body_depth: bool = True
    drift_logs: bool = False  # drift and reach logs per episode
    drift_at_s: Tuple[float, ...] = ()  # drift logged at these times (s)
    lt_trace: bool = False  # per-step heading error and positions
    legs_swing: bool = True

    def __post_init__(self) -> None:
        ids = [int(c["id"]) for c in self.clips]
        if not ids or sorted(ids) != list(range(len(ids))):
            raise ValueError(f"clip_metrics.clips: the ids must be 0 ... n-1 once each, got {ids}")
        for clip in self.clips:
            if clip.get("kind") not in KINDS:
                raise ValueError(f"clip_metrics.clips: kind must be one of {KINDS}, got {clip}")
            if not str(clip.get("name") or ""):
                raise ValueError(f"clip_metrics.clips: every clip needs its name, got {clip}")
        if any(float(t) <= 0.0 for t in self.drift_at_s):
            raise ValueError(f"clip_metrics.drift_at_s must be > 0 s, got {self.drift_at_s}")
        if self.lag_window_s <= 0.0 or self.lag_stride < 1 or self.lag_zero_cost < 0.0 or self.foot_contact_z <= 0.0:
            raise ValueError(f"clip_metrics: bad lag / foot settings {self}")

    @property
    def num_clips(self) -> int:
        return len(self.clips)


def params_from(raw: Mapping[str, Any] | None) -> ClipMetricsParams | None:
    if not raw:
        return None
    fields = dict(raw)
    fields["clips"] = tuple(
        {"id": int(c["id"]), "name": str(c["name"]), "kind": str(c["kind"]), **({"match": tuple(c["match"])} if c.get("match") else {})}
        for c in fields.get("clips") or ())
    unknown = set(fields) - {f.name for f in dataclasses.fields(ClipMetricsParams)}
    if unknown:
        raise ValueError(f"unknown clip_metrics settings {sorted(unknown)}")
    return ClipMetricsParams(**fields)


def params_from_config(config: Any) -> ClipMetricsParams | None:
    from forget_me_not.environments.jax.tracking.config import TRACKER_PARAMS_KEY, motion_command_params

    return params_from(dict(motion_command_params(config).get(TRACKER_PARAMS_KEY) or {}).get(PARAMS_KEY))


def clip_key(clip_id: int) -> str:
    return f"clip_{int(clip_id):02d}"


def match_clip_ids(library_names: Sequence[str], clips: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Return the tracking id of each library clip. Shape [library clips].
    A clip matches when its name is a whole word of the library clip's name. Longest match wins."""
    out = []
    for library_name in library_names:
        best: List[Tuple[int, int]] = []
        for clip in clips:
            for name in (clip["name"], *clip.get("match", ())):
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(str(name))}(?![A-Za-z0-9])", str(library_name)):
                    best.append((len(str(name)), int(clip["id"])))
        if not best:
            raise ValueError(f"clip_metrics: library clip {library_name!r} matches no clip name")
        best.sort(reverse=True)
        if len(best) > 1 and best[0][0] == best[1][0] and best[0][1] != best[1][1]:
            raise ValueError(f"clip_metrics: library clip {library_name!r} matches two clips equally ({best[:2]})")
        out.append(best[0][1])
    return np.asarray(out, dtype=np.int32)


def cue_ids(internal_state: Mapping[str, Any], library_to_id: Any) -> jax.Array:
    if CUE_KEY in internal_state:
        return jnp.asarray(internal_state[CUE_KEY], dtype=jnp.int32)
    return jnp.asarray(library_to_id, dtype=jnp.int32)[internal_state[command_module.CLIP_KEY]]


def _smooth(values: np.ndarray, frames: int) -> np.ndarray:
    if frames <= 1 or len(values) < 2:
        return np.asarray(values, dtype=np.float64)
    kernel = np.ones(frames) / frames
    padded = np.pad(np.asarray(values, dtype=np.float64), (frames // 2, frames - 1 - frames // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _runs(labels: Sequence[int]) -> List[List[int]]:
    """Return the runs of equal labels as [[label, first, last], ...] with inclusive indices."""
    runs: List[List[int]] = []
    for index, label in enumerate(labels):
        if runs and runs[-1][0] == label:
            runs[-1][2] = index
        else:
            runs.append([int(label), index, index])
    return runs


def _merge_short(runs: List[List[int]], min_frames: int) -> List[List[int]]:
    runs = [list(r) for r in runs]
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for k, (label, first, last) in enumerate(runs):
            if last - first + 1 < min_frames:
                if k > 0:
                    runs[k - 1][2] = last
                else:
                    runs[k + 1][1] = first
                del runs[k]
                changed = True
                break
        merged: List[List[int]] = []
        for run in runs:
            if merged and merged[-1][0] == run[0]:
                merged[-1][2] = run[2]
            else:
                merged.append(run)
        runs = merged
    return runs


def phase_segments(low: np.ndarray, both: np.ndarray, anyhand: np.ndarray, root_xy: np.ndarray, root_yaw: np.ndarray,
                   fps: float) -> List[Tuple[str, int, int]]:
    """Return the phase pieces of one box clip as [(phase, first, last)] in clip frames (inclusive).
    low: [F] lowest point of the box above the floor (m), both, anyhand: [F] hands on the box."""
    low = np.asarray(low, dtype=np.float64)
    both = np.asarray(both, dtype=bool)
    anyhand = np.asarray(anyhand, dtype=bool)
    frames = len(low)
    up = low > PICK_CLEARANCE_M
    grasp = int(np.argmax(both)) if both.any() else (int(np.argmax(up)) if up.any() else frames)
    if grasp >= frames:
        return [("approach", 0, frames - 1)]
    after = np.nonzero(up[grasp:])[0]
    if not len(after):
        return [s for s in (("approach", 0, grasp - 1), ("lift", grasp, frames - 1)) if s[2] >= s[1]]
    lift_off = grasp + int(after[0])
    last_up = int(np.nonzero(up)[0][-1])
    carry_height = float(np.median(low[lift_off:last_up + 1]))
    high = low >= CARRY_HEIGHT_SHARE * carry_height
    reached = np.nonzero(high[lift_off:last_up + 1])[0]
    lift_end = lift_off + int(reached[0]) if len(reached) else last_up
    lift_end = max(lift_end, grasp + 1)
    put_down = last_up < frames - 1 and not up[-1]
    segments: List[Tuple[str, int, int]] = [("approach", 0, grasp - 1), ("lift", grasp, lift_end - 1)]
    if put_down:
        still_high = np.nonzero(high[lift_end:last_up + 1])[0]
        set_down = lift_end + int(still_high[-1]) + 1 if len(still_high) else lift_end
        set_down = min(max(set_down, lift_end), last_up + 1)
        off = np.nonzero(~anyhand[last_up + 1:])[0]
        release = last_up + 1 + int(off[0]) if len(off) else frames - 1
        held = (lift_end, set_down - 1)
    else:
        set_down, release, held = None, None, (lift_end, frames - 1)
    if held[1] >= held[0]:
        smooth = max(int(round(PHASE_SMOOTH_S * fps)), 1)
        xy = np.asarray(root_xy, dtype=np.float64)
        speed = _smooth(np.linalg.norm(np.gradient(xy, 1.0 / fps, axis=0), axis=-1), smooth)
        rate = _smooth(np.gradient(np.unwrap(np.asarray(root_yaw, dtype=np.float64)), 1.0 / fps), smooth)
        # A turn takes priority over a carry, and a carry over a hold
        labels = np.where(np.abs(rate) > TURN_RATE, PHASES.index("turn"), np.where(speed > CARRY_SPEED, PHASES.index("carry"), PHASES.index("hold")))
        runs = _merge_short(_runs(labels[held[0]:held[1] + 1]), max(int(round(PHASE_MIN_S * fps)), 1))
        segments += [(PHASES[label], held[0] + first, held[0] + last) for label, first, last in runs]
    if put_down:
        segments.append(("set_down", set_down, release))
        segments.append(("stand", release + 1, frames - 1))
    return [s for s in segments if s[2] >= s[1]]


def library_phase_pieces(env: Any, is_box: Sequence[bool]) -> List[List[Tuple[str, int, int]]]:
    """Return the phase pieces of every library clip in library frames, [] where is_box is False."""
    from forget_me_not.environments.jax.tracking import box_contact as bx_module

    ref = bx_module.reference_box(env)
    contact = np.asarray(env.box_frames.contact) > 0.5
    library = env.library
    frames = library.frames
    root_xy = np.asarray(frames.body_pos_w)[:, 0, :2]
    quat = np.asarray(frames.body_quat_w)[:, 0]  # xyzw
    root_yaw = np.arctan2(2.0 * (quat[:, 3] * quat[:, 2] + quat[:, 0] * quat[:, 1]), 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2))
    fps = float(library.fps)
    pieces = []
    for clip, (first, end) in enumerate(zip(np.asarray(library.clip_start), np.asarray(library.clip_end))):
        if not is_box[clip]:
            pieces.append([])
            continue
        span = slice(int(first), int(end))
        segs = phase_segments(ref["low"][span], contact[span].all(axis=1), contact[span].any(axis=1), root_xy[span], root_yaw[span], fps)
        pieces.append([(name, int(first) + a, int(first) + b) for name, a, b in segs])
    return pieces


def lag_match(time: jax.Array, first: jax.Array, last: jax.Array, robot_joints: jax.Array, table: jax.Array, window: int, stride: int,
              zero_cost: float) -> Tuple[jax.Array, jax.Array]:
    """Return the lag (frames, + = robot ahead) and the joint distance (rad) of the best match [N].
    The search covers -window to window in steps of stride, kept inside first to last [N].
    table: [T, J] reference joints, robot_joints: [N, J], zero_cost: rad added per frame of lag."""
    offsets = jnp.arange(-window, window + 1, stride, dtype=jnp.int32)
    if 0 not in range(-window, window + 1, stride):
        offsets = jnp.concatenate([offsets, jnp.zeros((1,), dtype=jnp.int32)])
    frames = jnp.clip(time[:, None] + offsets[None, :], first[:, None], last[:, None])
    diff = table[frames] - robot_joints[:, None, :]
    distance = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
    moved = (frames - time[:, None]).astype(jnp.int32)
    cost = distance + zero_cost * jnp.abs(moved).astype(distance.dtype)
    best = jnp.argmin(cost, axis=-1)
    pick = lambda x: jnp.take_along_axis(x, best[:, None], axis=-1)[:, 0]  # noqa: E731
    return pick(moved), pick(distance)


# Metric tables: (name, numerator column, count column).
# The count n_world is per environment step and n_try is per ended episode.

STEP_METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("reward_rate", "x_reward_rate", "n_world"),
    ("err_joint_rad", "x_err_joint_rad", "n_world"),
    ("err_joint_deg", "x_err_joint_deg", "n_world"),
    ("err_joint_lower_deg", "x_err_joint_lower_deg", "n_world"),
    ("err_joint_upper_deg", "x_err_joint_upper_deg", "n_world"),
    ("err_joint_vel", "x_err_joint_vel", "n_world"),
    ("err_body_local_m", "x_err_body_local_m", "n_world"),
    ("err_body_global_m", "x_err_body_global_m", "n_world"),
    ("err_body_rot_rad", "x_err_body_rot_rad", "n_world"),
    ("err_body_lin_vel", "x_err_body_lin_vel", "n_world"),
    ("err_body_ang_vel", "x_err_body_ang_vel", "n_world"),
    ("err_torso_m", "x_err_torso_m", "n_world"),
    ("err_torso_rot_rad", "x_err_torso_rot_rad", "n_world"),
    ("err_root_xy_m", "x_err_root_xy_m", "n_world"),
    ("err_root_height_m", "x_err_root_height_m", "n_world"),
    ("err_heading_deg", "x_err_heading_deg", "n_world"),
    ("drift_along_m", "x_drift_along_m", "n_world"),
    ("err_hands_m", "x_err_hands_m", "n_world"),
    ("err_feet_m", "x_err_feet_m", "n_world"),
    ("lag_s", "x_lag_s", "n_world"),
    ("lag_abs_s", "x_lag_abs_s", "n_world"),
    ("err_joint_lag_rad", "x_err_joint_lag_rad", "n_world"),
    ("lag_edge", "x_lag_edge", "n_world"),
    ("action_rate", "x_action_rate", "n_world"),
    ("joint_acc", "x_joint_acc", "n_acc"),
    ("joint_jerk", "x_joint_jerk", "n_jerk"),
    ("torque_nm", "x_torque_nm", "n_world"),
    ("torque_frac", "x_torque_frac", "n_world"),
    ("torque_sat", "x_torque_sat", "n_world"),
    ("power_w", "x_power_w", "n_world"),
    ("foot_slip_ms", "x_foot_slip", "n_contact"),
    ("foot_slip_ref_ms", "x_foot_slip_ref", "n_contact_ref"),
    ("contact_match", "x_contact_match", "n_feet"),
    ("flight", "x_flight", "n_world"),
    ("flight_ref", "x_flight_ref", "n_world"),
)
BOX_STEP_METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("box_err_m", "x_box_err_m", "n_box"),
    ("box_err_rad", "x_box_err_rad", "n_box"),
    ("palm_contact", "x_palm_contact", "n_hold"),
    ("body_depth_cm", "x_body_depth_cm", "n_box"),
    ("arm_depth_cm", "x_arm_depth_cm", "n_box"),
)
TRY_METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("success", "x_success", "n_try"),
    ("survived", "x_survived", "n_try"),
    ("completed", "x_completed", "n_try"),
    ("try_s", "x_try_s", "n_try"),
    ("return", "x_return", "n_try"),
    ("fails_per_min", "x_failed", "n_try_min"),
    ("lag_end_abs_s", "x_lag_end_abs_s", "n_try"),
)
BOX_TRY_METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("pick_up", "x_pick_up", "n_full"),
    ("lift_max_m", "x_lift_max_m", "n_full"),
    ("box_success", "x_box_success", "n_full"),
    ("held_end", "x_held_end", "n_held"),
    ("held_end_any", "x_held_end_any", "n_held_any"),
    ("drop", "x_drop", "n_picked"),
    ("place", "x_place", "n_putdown"),
    ("place_err_m", "x_place_err_m", "n_placed"),
)
DRIFT_STEP_METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("drift_across_m", "x_drift_across_m", "n_world"),
    ("drift_along_abs_m", "x_drift_along_abs_m", "n_world"),
    ("drift_across_abs_m", "x_drift_across_abs_m", "n_world"),
)
LT_TRACE_METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("trace_yaw_signed_deg", "x_trace_yaw_signed_deg", "n_world"),
    ("trace_robot_x_m", "x_trace_robot_x_m", "n_world"),
    ("trace_robot_y_m", "x_trace_robot_y_m", "n_world"),
    ("trace_ref_x_m", "x_trace_ref_x_m", "n_world"),
    ("trace_ref_y_m", "x_trace_ref_y_m", "n_world"),
    ("trace_ref_heading_deg", "x_trace_ref_heading_deg", "n_world"),
)
DRIFT_TRY_METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("drift_end_xy_m", "x_drift_end_xy_m", "n_try"),
    ("drift_end_yaw_deg", "x_drift_end_yaw_deg", "n_try"),
    ("drift_end_along_m", "x_drift_end_along_m", "n_try"),
    ("drift_end_across_m", "x_drift_end_across_m", "n_try"),
    ("reach_s", "x_reach_s", "n_try"),
    ("reach_frac", "x_reach_frac", "n_try"),
    ("start_s", "x_start_s", "n_try"),
)
# Count columns whose per-clip share is logged
SHARES = (("worlds_share", "n_world"), ("tries_share", "n_try"))
CLIP_METRICS = (("sampler_weight", "x_sampler_weight", "n_step"), ("sampler_peak_s", "x_sampler_peak_s", "n_step"))


def end_names(termination_causes: Sequence[str]) -> Tuple[str, ...]:
    return (*(CAUSE_NAMES.get(c, c) for c in termination_causes), "nonfinite", "time_limit", "clip_end")


def lt_drift_tag(seconds: float) -> str:
    return f"at_{int(round(float(seconds))):02d}s"


def lt_drift_metrics(times_s: Sequence[float]) -> Tuple[Tuple[str, str, str], ...]:
    out = []
    for t in times_s:
        tag = lt_drift_tag(t)
        out += [(f"drift_xy_m_{tag}", f"x_drift_xy_m_{tag}", f"n_{tag}"), (f"drift_yaw_deg_{tag}", f"x_drift_yaw_deg_{tag}", f"n_{tag}"),
                (f"alive_{tag}", f"n_{tag}", "n_try_started")]
    return tuple(out)


def metric_table(termination_causes: Sequence[str], box: bool, phases: bool, drift_logs: bool = False,
                 drift_at_s: Sequence[float] = (), lt_trace: bool = False, legs: bool = False) -> Tuple[Tuple[str, str, str], ...]:
    table = list(STEP_METRICS) + list(TRY_METRICS)
    if drift_logs:
        table += list(DRIFT_STEP_METRICS) + list(DRIFT_TRY_METRICS)
    if drift_at_s:
        table += list(lt_drift_metrics(drift_at_s))
    if lt_trace:
        table += list(LT_TRACE_METRICS)
    if legs:
        table += list(legs_swing_module.TABLE)
    table += [(f"end_{name}", f"x_end_{name}", "n_try") for name in end_names(termination_causes)]
    table += list(CLIP_METRICS)
    if box:
        table += list(BOX_STEP_METRICS) + list(BOX_TRY_METRICS)
        if phases:
            table += [(f"phase_{name}", f"x_phase_{name}", f"n_phase_{name}") for name in PHASES]
    return tuple(table)


def column_names(table: Sequence[Tuple[str, str, str]]) -> Tuple[str, ...]:
    """Return the columns of the sums in a fixed order: numerators, counts, then n_step."""
    names: List[str] = []
    for _, num, den in table:
        for name in (num, den):
            if name not in names and name != "n_step":
                names.append(name)
    return (*names, "n_step")


def ratios(sums: np.ndarray, columns: Sequence[str], table: Sequence[Tuple[str, str, str]]) -> Dict[str, float]:
    index = {name: k for k, name in enumerate(columns)}
    out = {}
    for name, num, den in table:
        count = float(sums[index[den]])
        if count > 0.0:
            out[name] = float(sums[index[num]]) / count
    out.update(legs_swing_module.derived(sums, index))
    return out


def host_log(sums: Any, columns: Sequence[str], table: Sequence[Tuple[str, str, str]], kinds: Sequence[str]) -> Dict[str, float]:
    """Return the log values per clip, the shares and the means over the clips from sums [C, K]."""
    sums = np.asarray(sums, dtype=np.float64).reshape(len(kinds), len(columns))
    index = {name: k for k, name in enumerate(columns)}
    out: Dict[str, float] = {}
    per_clip: Dict[str, Dict[int, float]] = {}
    for clip in range(len(kinds)):
        for name, value in ratios(sums[clip], columns, table).items():
            if math.isfinite(value):
                out[f"{name}/{clip_key(clip)}"] = value
                per_clip.setdefault(name, {})[clip] = value
    for name, den in SHARES:
        counts = sums[:, index[den]]
        total = float(counts.sum())
        if total > 0.0:
            for clip in np.nonzero(counts > 0)[0]:
                out[f"{name}/{clip_key(int(clip))}"] = float(counts[clip]) / total
    for name, values in per_clip.items():
        out[f"{name}/all"] = float(np.mean(list(values.values())))
        for kind in KINDS:
            mine = [v for c, v in values.items() if kinds[c] == kind]
            if mine:
                out[f"{name}/{kind}"] = float(np.mean(mine))
    return out


def sampler_values_traced(spec: Any, failures: jax.Array, frame_tid: np.ndarray, num_clips: int, clip_first: np.ndarray, frame_clip: np.ndarray,
                          fps: float) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return the start sampler's mass, peak offset (s) and presence per tracking clip, each [C]."""
    weights = command_module._frame_weights(spec, failures)
    tid = jnp.asarray(frame_tid)
    mass = jax.ops.segment_sum(weights, tid, num_segments=num_clips)
    offset = (jnp.arange(weights.shape[0]) - jnp.asarray(clip_first)[jnp.asarray(frame_clip)]).astype(jnp.float32) / fps
    mine = tid[None, :] == jnp.arange(num_clips)[:, None]
    peak = jnp.argmax(jnp.where(mine, weights[None, :], -1.0), axis=-1)
    present = jnp.any(mine, axis=-1)
    return mass, offset[peak], present


def sampler_constants(library: Any, frame_tid: np.ndarray, num_clips: int, clip_first: np.ndarray, frame_clip: np.ndarray,
                      fps: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the values of sampler_values_traced for a uniform sampler, computed on the host."""
    allowed = np.asarray(library.start_allowed, dtype=np.float32)
    lengths = (np.asarray(library.start_last) - np.asarray(library.clip_start) + 1).astype(np.float32)
    frame_clip = np.asarray(frame_clip)
    weights = allowed / lengths[frame_clip]
    tid = np.asarray(frame_tid)
    mass = np.bincount(tid, weights=weights.astype(np.float64), minlength=num_clips)[:num_clips].astype(np.float32)
    present = np.bincount(tid, minlength=num_clips)[:num_clips] > 0
    peak_s = np.zeros((num_clips,), np.float32)
    for k in np.flatnonzero(present):
        idx = np.flatnonzero(tid == k)
        peak = int(idx[int(np.argmax(weights[idx]))])
        peak_s[k] = np.float32(peak - int(np.asarray(clip_first)[frame_clip[peak]])) / np.float32(fps)
    return mass, peak_s, present


def joint_split(env: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Return the indices of the leg joints and of the waist and arm joints in joint order."""
    names = list(getattr(env, "dof_names", None) or ())
    robot = getattr(getattr(env, "config", None), "robot", None)

    def index(key: str) -> np.ndarray:
        return np.asarray([names.index(n) for n in (getattr(robot, key, None) or ()) if n in names], dtype=np.int32)

    return index("lower_dof_names"), index("upper_dof_names")


class ClipMetrics:
    """Per-clip logs of one tracking environment."""

    def __init__(self, env: Any, params: ClipMetricsParams):
        self.params = params
        self.num_clips = params.num_clips
        library = env.library
        self.dt = float(env.dt)
        self.fps = float(library.fps)
        self.library_ids = match_clip_ids(library.clip_names, params.clips)
        kind_of = {int(c["id"]): c["kind"] for c in params.clips}
        self.kinds = tuple(kind_of[i] for i in range(self.num_clips))
        self.library_is_box = np.asarray([kind_of[int(i)] == "box" for i in self.library_ids], dtype=bool)
        self.clip_first = np.asarray(library.clip_start, dtype=np.int32)
        self.clip_last = np.asarray(library.clip_end, dtype=np.int32) - 1
        self.frame_clip = np.asarray(library.frame_clip, dtype=np.int32)
        self.frame_tid = self.library_ids[self.frame_clip]
        self.max_episode_length = int(env.max_episode_length)
        self.lag_frames = max(int(round(params.lag_window_s * self.fps)), 1)
        self.torque_limits = np.asarray(env.torque_limits, dtype=np.float32)
        tracked = list(env.tracker.motion.body_names_to_track)
        self.hand_index = np.asarray([tracked.index(n) for n in HANDS if n in tracked], dtype=np.int32)
        self.foot_index = np.asarray([tracked.index(n) for n in FEET if n in tracked], dtype=np.int32)
        self.lower_joint_index, self.upper_joint_index = joint_split(env)
        self.has_box = hasattr(env, "box_frames") and bool(self.library_is_box.any())
        self.termination_causes = tuple(env.termination_causes)
        self.segments = None
        self.spheres = None
        # Use the environment's own box tolerances for box_success
        from forget_me_not.environments.jax.tracking import box as box_module

        self.box_tolerances = box_module.success_tolerances(getattr(env, "box", None)) if hasattr(env, "box_frames") else box_module.SHARED_TOLERANCES
        if self.has_box:
            self._build_box(env)
        self.legs_index = legs_swing_module.joint_index(getattr(env, "dof_names", None) or ()) if params.legs_swing else None
        self.legs = self.legs_index is not None and len(self.foot_index) == 2
        self.legs_window = max(int(round(legs_swing_module.WINDOW_S / self.dt)), 1)
        self.table = metric_table(self.termination_causes, self.has_box, self.segments is not None, bool(params.drift_logs), tuple(params.drift_at_s),
                                  bool(params.lt_trace), legs=self.legs)
        self.columns = column_names(self.table)
        self.index = {name: k for k, name in enumerate(self.columns)}

    def _build_box(self, env: Any) -> None:
        from forget_me_not.environments.jax.tracking import box_contact as bx_module

        total = len(self.frame_clip)
        seg_of_frame = np.full(total, -1, dtype=np.int32)
        exit_of_frame = np.full(total, -1, dtype=np.int32)
        pieces = library_phase_pieces(env, self.library_is_box)
        hold_end = np.full(len(self.clip_first), -1, dtype=np.int32)
        put_down = np.zeros(len(self.clip_first), dtype=bool)
        for clip, last in enumerate(self.clip_last):
            if not self.library_is_box[clip]:
                continue
            kinds = [name for name, _, _ in pieces[clip]]
            put_down[clip] = "set_down" in kinds
            if put_down[clip]:
                hold_end[clip] = [a for name, a, _ in pieces[clip] if name == "set_down"][0]
            elif any(name in ("hold", "turn", "carry") for name in kinds):
                hold_end[clip] = int(last)
        width = max(1, max(len(p) for p in pieces))
        seg_first = np.full((len(pieces), width), -1, dtype=np.int32)
        seg_last = np.full((len(pieces), width), -1, dtype=np.int32)
        seg_type = np.full((len(pieces), width), -1, dtype=np.int32)
        for clip, segs in enumerate(pieces):
            for k, (name, a, b) in enumerate(segs):
                seg_first[clip, k], seg_last[clip, k], seg_type[clip, k] = a, b, PHASES.index(name)
                seg_of_frame[a:b + 1] = k
                exit_of_frame[b] = k
        self.segments = {"pieces": pieces, "width": width, "first": seg_first, "last": seg_last, "type": seg_type,
                         "of_frame": seg_of_frame, "exit_of_frame": exit_of_frame}
        self.hold_end = hold_end
        self.put_down = put_down
        self.box_axes = tuple(int(a) for a in env.box.axes)
        if self.params.body_depth:
            self.spheres = getattr(env, "_spheres", None) or bx_module.sphere_table(env.mj_model, env.joint_prefix)

    def initial_state(self, num_envs: int, num_dof: int) -> Dict[str, jax.Array]:
        state = {
            SUMS_KEY: jnp.zeros((1, self.num_clips, len(self.columns)), dtype=jnp.float32),
            PREV_VEL_KEY: jnp.zeros((num_envs, num_dof)),
            PREV_ACC_KEY: jnp.zeros((num_envs, num_dof)),
            RETURN_KEY: jnp.zeros((num_envs,)),
        }
        if self.legs:
            state.update(legs_swing_module.initial_state(num_envs))
        if self.has_box:
            state[LIFT_KEY] = jnp.zeros((num_envs,))
            state[HELD_KEY] = jnp.zeros((num_envs,), dtype=bool)
            state[SEG_OK_KEY] = jnp.zeros((num_envs, self.segments["width"]), dtype=bool)
        return state

    def eval_state(self, num_envs: int) -> Dict[str, jax.Array]:
        return {EVAL_KEY: jnp.zeros((num_envs, len(self.columns)), dtype=jnp.float32)}

    def columns_of(self, env: Any, view: Any, internal_state: Dict[str, Any], data: Any, causes: Mapping[str, jax.Array], terminated: jax.Array,
                   truncated: jax.Array, reward: jax.Array, metrics: Mapping[str, jax.Array]) -> Tuple[Dict[str, jax.Array], Dict[str, Any]]:
        """Return the columns {name: [N]} of this step and the state updates, before the reset."""
        n = terminated.shape[0]
        f32 = lambda x: jnp.asarray(x, dtype=jnp.float32)  # noqa: E731
        ones = jnp.ones((n,), dtype=jnp.float32)
        done = terminated | truncated
        clip = internal_state[command_module.CLIP_KEY]
        time = internal_state[command_module.TIME_KEY]
        steps = internal_state["episode_length"]
        start = time - steps
        first = jnp.asarray(self.clip_first)[clip]
        last = jnp.asarray(self.clip_last)[clip]
        is_box = jnp.asarray(self.library_is_box)[clip]
        ref = view.reference
        cols: Dict[str, jax.Array] = {"n_world": ones}
        new: Dict[str, Any] = {}

        # Tracking errors
        joint_diff = ref.joint_pos - view.dof_pos
        cols["x_reward_rate"] = f32(reward) / self.dt
        cols["x_err_joint_rad"] = metrics["motion/error_joint_pos"]
        cols["x_err_joint_deg"] = jnp.degrees(jnp.mean(jnp.abs(joint_diff), axis=-1))
        for key, index in (("x_err_joint_lower_deg", self.lower_joint_index), ("x_err_joint_upper_deg", self.upper_joint_index)):
            cols[key] = jnp.degrees(jnp.mean(jnp.abs(joint_diff)[:, jnp.asarray(index)], axis=-1)) if len(index) else jnp.zeros((n,))
        cols["x_err_joint_vel"] = metrics["motion/error_joint_vel"]
        cols["x_err_body_local_m"] = metrics["motion/error_body_pos"]
        cols["x_err_body_global_m"] = metrics["motion/error_body_pos_global"]
        cols["x_err_body_rot_rad"] = metrics["motion/error_body_rot"]
        cols["x_err_body_lin_vel"] = metrics["motion/error_body_lin_vel"]
        cols["x_err_body_ang_vel"] = metrics["motion/error_body_ang_vel"]
        cols["x_err_torso_m"] = metrics["motion/error_ref_pos"]
        cols["x_err_torso_rot_rad"] = metrics["motion/error_ref_rot"]
        cols["x_err_root_xy_m"] = metrics["motion/drift_xy"]
        cols["x_err_root_height_m"] = jnp.abs(ref.ref_pos[:, 2] - view.robot_ref_pos[:, 2])
        cols["x_err_heading_deg"] = metrics["motion/drift_yaw_deg"]
        cols["x_drift_along_m"] = metrics["motion/drift_along"]
        local = rotations.norm(view.body_pos_relative - view.robot_body_pos)
        zero = jnp.zeros((n,))
        cols["x_err_hands_m"] = jnp.mean(local[:, jnp.asarray(self.hand_index)], axis=-1) if len(self.hand_index) else zero
        cols["x_err_feet_m"] = jnp.mean(local[:, jnp.asarray(self.foot_index)], axis=-1) if len(self.foot_index) else zero

        # Timing
        lag, distance = lag_match(time, first, last, view.dof_pos, env.library.frames.joint_pos, self.lag_frames, int(self.params.lag_stride),
                                  float(self.params.lag_zero_cost))
        lag_s = f32(lag) * self.dt
        cols["x_lag_s"], cols["x_lag_abs_s"], cols["x_err_joint_lag_rad"] = lag_s, jnp.abs(lag_s), distance
        cols["x_lag_edge"] = f32(jnp.abs(lag) >= self.lag_frames - int(self.params.lag_stride) + 1)

        # Smoothness and effort
        action_diff = view.actions - view.prev_actions
        cols["x_action_rate"] = jnp.sum(action_diff * action_diff, axis=-1)
        acc = (view.dof_vel - internal_state[PREV_VEL_KEY]) / self.dt
        jerk = (acc - internal_state[PREV_ACC_KEY]) / self.dt
        cols["n_acc"], cols["n_jerk"] = f32(steps >= 2), f32(steps >= 3)
        cols["x_joint_acc"] = jnp.sqrt(jnp.mean(acc * acc, axis=-1)) * cols["n_acc"]
        cols["x_joint_jerk"] = jnp.sqrt(jnp.mean(jerk * jerk, axis=-1)) * cols["n_jerk"]
        new[PREV_VEL_KEY] = jnp.where(done[:, None], 0.0, view.dof_vel)
        new[PREV_ACC_KEY] = jnp.where(done[:, None], 0.0, acc)
        torques = internal_state["torques"]
        limits = jnp.asarray(self.torque_limits)
        cols["x_torque_nm"] = jnp.sqrt(jnp.mean(torques * torques, axis=-1))
        cols["x_torque_frac"] = jnp.mean(jnp.abs(torques) / limits, axis=-1)
        cols["x_torque_sat"] = jnp.mean(f32(jnp.abs(torques) >= TORQUE_SAT * limits), axis=-1)
        cols["x_power_w"] = jnp.sum(jnp.abs(torques * view.dof_vel), axis=-1)

        # Foot contacts
        if len(self.foot_index):
            feet = jnp.asarray(self.foot_index)
            z_limit = float(self.params.foot_contact_z)
            robot_on = view.robot_body_pos[:, feet, 2] <= z_limit
            reference_on = ref.body_pos[:, feet, 2] <= z_limit
            robot_speed = rotations.norm(view.robot_body_lin_vel[:, feet, :2])
            reference_speed = rotations.norm(ref.body_lin_vel[:, feet, :2])
            cols["x_foot_slip"] = jnp.sum(f32(robot_on) * robot_speed, axis=-1)
            cols["n_contact"] = jnp.sum(f32(robot_on), axis=-1)
            cols["x_foot_slip_ref"] = jnp.sum(f32(reference_on) * reference_speed, axis=-1)
            cols["n_contact_ref"] = jnp.sum(f32(reference_on), axis=-1)
            cols["x_contact_match"] = jnp.sum(f32(robot_on == reference_on), axis=-1)
            cols["n_feet"] = jnp.full((n,), float(len(self.foot_index)))
            cols["x_flight"] = f32(~jnp.any(robot_on, axis=-1))
            cols["x_flight_ref"] = f32(~jnp.any(reference_on, axis=-1))
        else:
            for name in ("x_foot_slip", "n_contact", "x_foot_slip_ref", "n_contact_ref", "x_contact_match", "n_feet", "x_flight", "x_flight_ref"):
                cols[name] = zero
        if self.legs:
            # Leg swing
            li, feet2 = jnp.asarray(self.legs_index), jnp.asarray(self.foot_index)
            cmd4 = None
            if hasattr(env, "pd_target") and "actions" in internal_state and hasattr(env, "action_scales"):
                act = internal_state["actions"][:, : int(env.action_scales.shape[-1])]
                if getattr(env, "clip_actions", False):
                    act = jnp.clip(act, -env.action_clip_value, env.action_clip_value)
                cmd4 = env.pd_target(act, internal_state)[:, li]
            feet_z = jnp.stack([view.robot_body_pos[:, feet2, 2], ref.body_pos[:, feet2, 2]], axis=1)
            feet_xy = jnp.stack([view.robot_body_pos[:, feet2, :2], ref.body_pos[:, feet2, :2]], axis=1)
            feet_v = jnp.stack([rotations.norm(view.robot_body_lin_vel[:, feet2, :2]), rotations.norm(ref.body_lin_vel[:, feet2, :2])], axis=1)
            legs_cols, legs_new = legs_swing_module.step(internal_state, view.dof_pos[:, li], cmd4, ref.joint_pos[:, li], feet_z, feet_xy, feet_v,
                                                         done, self.legs_window, float(self.params.foot_contact_z))
            cols.update(legs_cols)
            new.update(legs_new)

        # Episode end
        possible = jnp.maximum(jnp.minimum(last - start, self.max_episode_length), 1)
        ended_return = internal_state[RETURN_KEY] + f32(reward)
        new[RETURN_KEY] = jnp.where(done, 0.0, ended_return)
        success = truncated & causes.get("success", causes["clip_end"])
        dn = f32(done)
        cols["n_try"] = dn
        cols["x_success"] = f32(success)
        cols["x_survived"] = f32(done & ~terminated)
        cols["x_completed"] = dn * jnp.minimum(f32(steps) / f32(possible), 1.0)
        cols["x_try_s"] = dn * f32(steps) * self.dt
        cols["n_try_min"] = dn * f32(steps) * self.dt / 60.0
        cols["x_failed"] = f32(terminated)
        cols["x_return"] = dn * ended_return
        cols["x_lag_end_abs_s"] = dn * jnp.abs(lag_s)
        if self.params.drift_logs:
            # Drift
            along, across = metrics["motion/drift_along"], metrics["motion/drift_cross"]
            cols["x_drift_across_m"] = across
            cols["x_drift_along_abs_m"] = jnp.abs(along)
            cols["x_drift_across_abs_m"] = jnp.abs(across)
            cols["x_drift_end_xy_m"] = dn * metrics["motion/drift_xy"]
            cols["x_drift_end_yaw_deg"] = dn * metrics["motion/drift_yaw_deg"]
            cols["x_drift_end_along_m"] = dn * along
            cols["x_drift_end_across_m"] = dn * across
            cols["x_reach_s"] = dn * f32(time - first) / self.fps
            cols["x_reach_frac"] = dn * f32(time - first) / f32(jnp.maximum(last - first, 1))
            cols["x_start_s"] = dn * f32(start - first) / self.fps
        if self.params.drift_at_s:
            # Drift at fixed times after the episode's start, over the episodes that still run then
            cols["n_try_started"] = f32(steps == 1)
            for t in self.params.drift_at_s:
                tag = lt_drift_tag(t)
                at = f32(steps == int(round(float(t) / self.dt)))
                cols[f"n_{tag}"] = at
                cols[f"x_drift_xy_m_{tag}"] = at * metrics["motion/drift_xy"]
                cols[f"x_drift_yaw_deg_{tag}"] = at * metrics["motion/drift_yaw_deg"]
        if self.params.lt_trace:
            from forget_me_not.environments.jax.tracking import terms as terms_module

            signed = terms_module.wrap_to_pi(terms_module.lateral_heading(view.robot_ref_quat) - terms_module.lateral_heading(ref.ref_quat))
            cols["x_trace_yaw_signed_deg"] = f32(jnp.degrees(signed))
            cols["x_trace_robot_x_m"], cols["x_trace_robot_y_m"] = f32(view.robot_ref_pos[:, 0]), f32(view.robot_ref_pos[:, 1])
            cols["x_trace_ref_x_m"], cols["x_trace_ref_y_m"] = f32(ref.ref_pos[:, 0]), f32(ref.ref_pos[:, 1])
            cols["x_trace_ref_heading_deg"] = f32(jnp.degrees(terms_module.wrap_to_pi(terms_module.lateral_heading(ref.ref_quat))))
        names = end_names(self.termination_causes)
        code = jnp.where(truncated, jnp.where(success, names.index("clip_end"), names.index("time_limit")), names.index("nonfinite"))
        for k in reversed(range(len(self.termination_causes))):
            code = jnp.where(terminated & causes[self.termination_causes[k]], k, code)
        for k, name in enumerate(names):
            cols[f"x_end_{name}"] = f32(done & (code == k))

        if self.has_box:
            cols.update(self._box_columns(view, internal_state, data, terminated, done, success, is_box, start, time, clip, new))
        return cols, new

    def _box_columns(self, view: Any, internal_state: Dict[str, Any], data: Any, terminated: jax.Array, done: jax.Array, success: jax.Array,
                     is_box: jax.Array, start: jax.Array, time: jax.Array, clip: jax.Array, new: Dict[str, Any]) -> Dict[str, jax.Array]:
        from forget_me_not.environments.jax.tracking import box as box_module
        from forget_me_not.environments.jax.tracking import box_contact as bx_module

        f32 = lambda x: jnp.asarray(x, dtype=jnp.float32)  # noqa: E731
        cols: Dict[str, jax.Array] = {}
        box = f32(is_box)
        mat = rotations.quaternion_to_matrix(view.box_quat)
        low = box_module._lowest_point(view.box_pos, mat, view.box_half)
        tilt = box_module._tilt(mat, self.box_axes[2])
        cols["n_box"] = box
        cols["x_box_err_m"] = box * rotations.norm(view.ref_box_pos - view.box_pos)
        cols["x_box_err_rad"] = box * rotations.quat_error_magnitude(view.ref_box_quat, view.box_quat)
        holds = is_box & (jnp.min(view.ref_contact, axis=-1) > 0.5)
        near = jnp.all((jnp.abs(view.palm_gap) <= PALM_NEAR_M) & (view.palm_inside > 0.5), axis=-1)
        cols["n_hold"] = f32(holds)
        cols["x_palm_contact"] = f32(holds & near)
        body_depth, arm_depth = getattr(view, "body_depth", None), getattr(view, "arm_depth", None)
        if body_depth is None and self.spheres is not None:
            table = self.spheres
            depth = bx_module.sphere_penetration(bx_module.sphere_centres(data, table), jnp.asarray(table["radii"]), view.box_pos, mat, view.box_half)
            body_depth = jnp.max(jnp.where(jnp.asarray(table["is_body"])[None], depth, 0.0), axis=-1)
            arm_depth = jnp.max(jnp.where(jnp.asarray(table["is_arm"])[None], depth, 0.0), axis=-1)
        zero = jnp.zeros_like(box)
        cols["x_body_depth_cm"] = box * 100.0 * (body_depth if body_depth is not None else zero)
        cols["x_arm_depth_cm"] = box * 100.0 * (arm_depth if arm_depth is not None else zero)

        up = low >= FLOOR_Z + PICK_CLEARANCE_M
        in_hands = rotations.norm(view.box_pos - jnp.mean(view.palm_pos, axis=1)) <= DROP_CENTRE_M
        lift = jnp.where(jnp.isfinite(low), jnp.maximum(internal_state[LIFT_KEY], low - FLOOR_Z), internal_state[LIFT_KEY])
        new[LIFT_KEY] = jnp.where(done, 0.0, lift)
        hold_end = jnp.asarray(self.hold_end)[clip]
        held = internal_state[HELD_KEY] | ((time == hold_end) & up & in_hands & ~terminated)
        new[HELD_KEY] = jnp.where(done, False, held)

        full = done & is_box & internal_state.get(box_module.FULL_KEY, jnp.ones_like(done))
        picked = internal_state[box_module.PICKED_KEY]
        dropped = internal_state[box_module.DROPPED_KEY]
        placed = internal_state[box_module.PLACED_KEY]
        put_down = jnp.asarray(self.put_down)[clip]
        kept = bx_module.box_kept(view, low, tilt, self.box_tolerances)
        cols["n_full"] = f32(full)
        cols["x_pick_up"] = f32(full & picked)
        cols["x_lift_max_m"] = f32(full) * lift
        cols["x_box_success"] = f32(full & success & ~dropped & kept & (placed | ~put_down))
        n_held = full & (hold_end >= 0) & (start < hold_end)
        cols["n_held"] = f32(n_held)
        cols["x_held_end"] = f32(n_held & held)
        # The same over every box episode that starts before the hold's end
        n_held_any = done & is_box & (hold_end >= 0) & (start < hold_end)
        cols["n_held_any"] = f32(n_held_any)
        cols["x_held_end_any"] = f32(n_held_any & held)
        cols["n_picked"] = f32(full & picked)
        cols["x_drop"] = f32(full & picked & dropped)
        cols["n_putdown"] = f32(full & put_down)
        cols["x_place"] = f32(full & put_down & placed)
        cols["n_placed"] = f32(full & placed)
        cols["x_place_err_m"] = f32(full & placed) * internal_state[box_module.PLACE_ERROR_KEY]

        if self.segments is not None:
            seg = self.segments
            width = seg["width"]
            exit_seg = jnp.asarray(seg["exit_of_frame"])[time]  # [N] piece that just ended, else -1
            exit_type = jnp.where(exit_seg >= 0, jnp.asarray(seg["type"])[clip, jnp.maximum(exit_seg, 0)], -1)
            near_ref = rotations.norm(view.box_pos - view.ref_box_pos) <= APPROACH_KEEP_M
            resting = (low <= FLOOR_Z + PICK_CLEARANCE_M) & (tilt < PLACE_TILT_RAD) & (rotations.norm((view.box_pos - view.target_pos)[:, :2]) <= SET_DOWN_RADIUS_M)
            held_up = up & in_hands
            condition = jnp.select(
                [exit_type == PHASES.index("approach"), exit_type == PHASES.index("set_down"), exit_type == PHASES.index("stand"), exit_type >= 0],
                [near_ref, resting, placed, held_up], False)
            passed_now = (exit_seg >= 0) & condition & ~terminated
            hot = jnp.arange(width)[None, :] == exit_seg[:, None]
            seg_ok = internal_state[SEG_OK_KEY] | (hot & passed_now[:, None])
            new[SEG_OK_KEY] = jnp.where(done[:, None], False, seg_ok)
            seg_first = jnp.asarray(seg["first"])[clip]
            seg_last = jnp.asarray(seg["last"])[clip]
            seg_type = jnp.asarray(seg["type"])[clip]
            margin = int(round(PHASE_ENTER_S * self.fps))
            enter_at = jnp.minimum(seg_first + margin, seg_last)
            entered = (seg_type >= 0) & (start[:, None] <= enter_at) & (time[:, None] >= enter_at) & (done & is_box)[:, None]
            passed = entered & seg_ok
            for k, name in enumerate(PHASES):
                mine = seg_type == k
                cols[f"n_phase_{name}"] = jnp.sum(f32(entered & mine), axis=-1)
                cols[f"x_phase_{name}"] = jnp.sum(f32(passed & mine), axis=-1)
        return cols

    def clip_values(self, env: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        """Return each clip's start chance and the time of the sampler's peak bin, {name: [C]}."""
        spec = env.command_spec
        if not spec.adaptive:
            if getattr(self, "_sampler_host", None) is None:
                self._sampler_host = sampler_constants(spec.library, self.frame_tid, self.num_clips, self.clip_first, self.frame_clip, self.fps)
            mass_host, peak_s, present_host = self._sampler_host
            mass, present = jnp.asarray(mass_host), jnp.asarray(present_host)
            offset_peak = jnp.asarray(peak_s)
        else:
            mass, offset_peak, present = sampler_values_traced(spec, internal_state[command_module.SAMPLER_KEY], self.frame_tid, self.num_clips,
                                                               self.clip_first, self.frame_clip, self.fps)
        split = getattr(getattr(env, "tracker", None), "clip_split", None)
        if split is not None:
            # With a clip split the clip is drawn first, from the split's own weights
            library_clips = len(self.library_ids)
            if split == "even":
                clip_mass = jnp.full((library_clips,), 1.0 / library_clips)
            else:
                clip_mass = command_module.clip_split_weights(internal_state[command_module.CLIP_HAZARD_KEY], env.tracker.clip_split_floor)
            mass = jax.ops.segment_sum(clip_mass, jnp.asarray(self.library_ids), num_segments=self.num_clips)
        mass = mass / jnp.maximum(jnp.sum(mass), 1e-30)
        return {"x_sampler_weight": jnp.where(present, mass, 0.0), "x_sampler_peak_s": jnp.where(present, offset_peak, 0.0),
                "n_step": present.astype(jnp.float32)}

    def step(self, env: Any, view: Any, internal_state: Dict[str, Any], data: Any, causes: Mapping[str, jax.Array], terminated: jax.Array,
             truncated: jax.Array, reward: jax.Array, metrics: Mapping[str, jax.Array]) -> Dict[str, Any]:
        cols, new = self.columns_of(env, view, internal_state, data, causes, terminated, truncated, reward, metrics)
        clip_cols = self.clip_values(env, internal_state)
        n = terminated.shape[0]
        rows = jnp.stack([jnp.asarray(cols[name], dtype=jnp.float32) if name in cols else jnp.zeros((n,), dtype=jnp.float32)
                          for name in self.columns], axis=-1)
        rows = jnp.nan_to_num(rows, nan=0.0, posinf=0.0, neginf=0.0)
        tid = jnp.asarray(self.library_ids)[internal_state[command_module.CLIP_KEY]]
        sums = jax.ops.segment_sum(rows, tid, num_segments=self.num_clips)  # [C, K]
        extra = jnp.stack([clip_cols[name] if name in clip_cols else jnp.zeros((self.num_clips,)) for name in self.columns], axis=-1)
        internal_state = dict(internal_state)
        internal_state.update(new)
        internal_state[SUMS_KEY] = (sums + extra)[None]
        if env.is_evaluating:
            internal_state[EVAL_KEY] = rows
        return internal_state

    def log_terms(self, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
        return {SUMS_LOG: internal_state[SUMS_KEY][0]}

    def host_log(self, sums: Any) -> Dict[str, float]:
        return host_log(sums, self.columns, self.table, self.kinds)

    def odometry_log(self, values: Mapping[str, float], prefix: str) -> Dict[str, float]:
        """Return the error of the auxiliary pose head per clip, its means and the row shares."""
        out: Dict[str, float] = {}
        parts = [("odom_err_m", "xy"), ("odom_yaw_err_deg", "yaw")]
        if f"{prefix}txy_0" in values:
            parts += [("odom_target_err_m", "txy"), ("odom_target_yaw_err_deg", "tyaw")]
        per_clip: Dict[str, Dict[int, float]] = {name: {} for name, _ in parts}
        counts = {c: float(values.get(f"{prefix}n_{c}", 0.0)) for c in range(self.num_clips)}
        total = sum(counts.values())
        for c, count in counts.items():
            if count <= 0.0:
                continue
            for name, key in parts:
                value = float(values[f"{prefix}{key}_{c}"]) / count
                if math.isfinite(value):
                    out[f"{name}/{clip_key(c)}"] = value
                    per_clip[name][c] = value
            out[f"odom_rows_share/{clip_key(c)}"] = count / total
        for name, mine_all in per_clip.items():
            if mine_all:
                out[f"{name}/all"] = float(np.mean(list(mine_all.values())))
            for kind in KINDS:
                mine = [v for c, v in mine_all.items() if self.kinds[c] == kind]
                if mine:
                    out[f"{name}/{kind}"] = float(np.mean(mine))
        return out

    def describe(self) -> Dict[str, Any]:
        out = {"library_ids": [int(i) for i in self.library_ids], "kinds": list(self.kinds), "metrics": [m for m, _, _ in self.table],
               "columns": list(self.columns)}
        if self.segments is not None:
            out["phases"] = {str(k): [(name, round((a - int(self.clip_first[k])) / self.fps, 2), round((b - int(self.clip_first[k])) / self.fps, 2))
                                      for name, a, b in segs] for k, segs in enumerate(self.segments["pieces"]) if segs}
            out["hold_end_s"] = {str(k): round((int(h) - int(self.clip_first[k])) / self.fps, 2) for k, h in enumerate(self.hold_end) if h >= 0}
        return out
