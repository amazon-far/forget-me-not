from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax import search as search_module
from forget_me_not.environments.jax.tracking import rotations
from forget_me_not.environments.jax.tracking.config import TrackerConfig
from forget_me_not.environments.jax.tracking.motion import MotionLibrary

TIME_KEY = "motion_time"
CLIP_KEY = "motion_clip"
BODY_POS_RELATIVE_KEY = "body_pos_relative"
BODY_QUAT_RELATIVE_KEY = "body_quat_relative"
SAMPLER_KEY = "sampler_failures"
SKIP_KEY = "motion_skip"  # [N] frame where a drawn stand ends

ADAPTIVE_KERNEL_SIZE = 1
ADAPTIVE_LAMBDA = 0.8
ADAPTIVE_UNIFORM_RATIO = 0.1
ADAPTIVE_ALPHA = 0.001


def robot_bodies(mj_model: mujoco.MjModel, torso_name: str) -> Tuple[Tuple[str, ...], np.ndarray]:
    prefix = None
    for body_id in range(1, mj_model.nbody):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if name.endswith(torso_name):
            prefix = name[: len(name) - len(torso_name)]
            break
    if prefix is None:
        raise ValueError(f"no body ends with '{torso_name}' in the model")
    names, ids = [], []
    for body_id in range(1, mj_model.nbody):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if name.startswith(prefix):
            names.append(name[len(prefix) :])
            ids.append(body_id)
    return tuple(names), np.asarray(ids, dtype=np.int32)


@dataclasses.dataclass(frozen=True)
class NoiseSpec:
    dof_pos: float
    root_pos: Tuple[float, float, float]
    root_rot: Tuple[float, float, float]
    root_lin_vel: Tuple[float, float, float]
    root_ang_vel: Tuple[float, float, float]


@dataclasses.dataclass(frozen=True)
class CommandSpec:
    """Static part of the reference: the library, tracked bodies, sampler bins and reset noise."""

    library: MotionLibrary
    body_names: Tuple[str, ...]
    tracked: np.ndarray  # [K] indices into body_names
    ref_body: int  # index of the reference body (torso)
    root_body: int  # index of the root (pelvis)
    adaptive: bool
    num_bins: int
    frame_bin: np.ndarray
    bin_frames: np.ndarray  # [bins] frames per bin
    start_at_zero_prob: float
    noise: NoiseSpec
    soft_dof_limits: np.ndarray
    # Evaluation only: environment w starts on the library frame eval_start_frames[w % len]
    eval_start_frames: np.ndarray | None = None
    # Evaluation only: number of obstacle draws to find one that is clear of the start pose, 0 = off
    eval_obstacle_redraws: int = 0
    start_draw: str = "cdf"
    adaptive_kernel: Tuple[float, ...] = (1.0,)  # look-ahead weights, normalised
    own_slot: bool = False  # environment w always starts on clip w


def command_spec(tracker: TrackerConfig, library: MotionLibrary, body_names: Sequence[str], robot_cfg: Any, dt: float) -> CommandSpec:
    motion = tracker.motion
    if motion.freeze_at_timestep_zero_prob > 0.0:
        raise NotImplementedError("motion_config.freeze_at_timestep_zero_prob is not ported")
    if motion.enable_default_pose_prepend or motion.enable_default_pose_append:
        raise NotImplementedError("the default-pose transitions are IsaacSim-only in torch; build them into the clip instead")
    names = list(body_names)
    tracked = np.asarray([names.index(name) for name in motion.body_names_to_track], dtype=np.int32)
    ref_body = names.index(motion.body_name_ref[0])
    env_fps = int(1.0 / dt)
    total = library.num_frames
    num_bins = int(total // max(env_fps, 1)) + 1
    frame_bin = np.clip((np.arange(total) * num_bins) // max(total, 1), 0, num_bins - 1).astype(np.int32)
    bin_frames = np.bincount(frame_bin, minlength=num_bins).astype(np.float32)
    noise_cfg = tracker.noise
    scale = float(noise_cfg.overall_noise_scale)
    noise = NoiseSpec(
        dof_pos=float(noise_cfg.dof_pos) * scale,
        root_pos=tuple(float(v) * scale for v in noise_cfg.root_pos),
        root_rot=tuple(float(v) * scale for v in noise_cfg.root_rot),
        root_lin_vel=tuple(float(v) * scale for v in noise_cfg.root_lin_vel),
        root_ang_vel=tuple(float(v) * scale for v in noise_cfg.root_ang_vel),
    )
    lower = np.asarray(robot_cfg.dof_pos_lower_limit_list, dtype=np.float32)
    upper = np.asarray(robot_cfg.dof_pos_upper_limit_list, dtype=np.float32)
    middle, span = (lower + upper) / 2, upper - lower
    soft = float(robot_cfg.soft_dof_pos_limit)
    soft_limits = np.stack([middle - 0.5 * span * soft, middle + 0.5 * span * soft], axis=-1).astype(np.float32)
    return CommandSpec(
        library=library,
        body_names=tuple(names),
        tracked=tracked,
        ref_body=int(ref_body),
        root_body=0,
        adaptive=bool(motion.use_adaptive_timesteps_sampler),
        num_bins=num_bins,
        frame_bin=frame_bin,
        bin_frames=bin_frames,
        start_at_zero_prob=float(motion.start_at_timestep_zero_prob),
        noise=noise,
        soft_dof_limits=soft_limits,
        adaptive_kernel=adaptive_kernel(getattr(tracker, "adaptive_kernel_size", ADAPTIVE_KERNEL_SIZE), getattr(tracker, "adaptive_lambda", ADAPTIVE_LAMBDA)),
        **_start_draw(tracker, library, motion),
    )


def _start_draw(tracker: TrackerConfig, library: MotionLibrary, motion: Any) -> Dict[str, Any]:
    draw = getattr(tracker, "start_draw", "cdf")
    if draw == "cdf":
        return {}
    if bool(motion.use_adaptive_timesteps_sampler):
        raise ValueError("tracker.start_draw two_stage is the uniform path's draw: not with use_adaptive_timesteps_sampler")
    frame_index = np.arange(library.num_frames)
    if not np.array_equal(np.asarray(library.start_allowed, dtype=bool), frame_index <= np.asarray(library.start_last)[np.asarray(library.frame_clip)]):
        raise ValueError("tracker.start_draw two_stage draws among each clip's first frames up to its last start: the allowed starts must be those")
    return {"start_draw": draw}


def adaptive_kernel(size: int, decay: float) -> Tuple[float, ...]:
    weights = np.asarray([float(decay) ** i for i in range(int(size))], dtype=np.float64)
    return tuple(float(w) for w in weights / weights.sum())


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Reference:
    """Reference at the current frame of every environment, in the world frame."""

    joint_pos: jax.Array
    joint_vel: jax.Array
    body_pos: jax.Array  # [N, K, 3] tracked bodies
    body_quat: jax.Array
    body_lin_vel: jax.Array
    body_ang_vel: jax.Array
    ref_pos: jax.Array  # [N, 3] the reference body (torso)
    ref_quat: jax.Array
    ref_lin_vel: jax.Array
    ref_ang_vel: jax.Array
    root_pos: jax.Array  # [N, 3] the root (pelvis)
    root_quat: jax.Array
    root_lin_vel: jax.Array
    root_ang_vel: jax.Array


def reference_body_poses(spec: CommandSpec, time: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return body_pos [N, B, 3] and body_quat [N, B, 4] xyzw of every body at time, world frame."""
    frames = spec.library.frames
    if hasattr(frames, "traced_all") and isinstance(time, jax.core.Tracer):
        fields = frames.traced_all(time)
        return fields["body_pos_w"], fields["body_quat_w"]
    return frames.body_pos_w[time], frames.body_quat_w[time]


def reference(spec: CommandSpec, time: jax.Array) -> Reference:
    frames = spec.library.frames
    tracked = jnp.asarray(spec.tracked)
    if hasattr(frames, "traced_all") and isinstance(time, jax.core.Tracer):
        fields = frames.traced_all(time)
        pos, quat, lin, ang = fields["body_pos_w"], fields["body_quat_w"], fields["body_lin_vel_w"], fields["body_ang_vel_w"]
        joint_pos, joint_vel = fields["joint_pos"], fields["joint_vel"]
    else:
        pos = frames.body_pos_w[time]
        quat = frames.body_quat_w[time]
        lin = frames.body_lin_vel_w[time]
        ang = frames.body_ang_vel_w[time]
        joint_pos, joint_vel = frames.joint_pos[time], frames.joint_vel[time]
    return Reference(
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        body_pos=pos[:, tracked],
        body_quat=quat[:, tracked],
        body_lin_vel=lin[:, tracked],
        body_ang_vel=ang[:, tracked],
        ref_pos=pos[:, spec.ref_body],
        ref_quat=quat[:, spec.ref_body],
        ref_lin_vel=lin[:, spec.ref_body],
        ref_ang_vel=ang[:, spec.ref_body],
        root_pos=pos[:, spec.root_body],
        root_quat=quat[:, spec.root_body],
        root_lin_vel=lin[:, spec.root_body],
        root_ang_vel=ang[:, spec.root_body],
    )


def relative_poses(
    ref: Reference,
    robot_ref_pos: jax.Array,
    robot_ref_quat: jax.Array,
    robot_root_pos: jax.Array,
    robot_root_quat: jax.Array,
    episode_length: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Return the tracked body poses of the reference, moved to the robot's xy and yaw."""
    # Anchor at the root on an episode's first step, since a reset leaves stale body poses
    use_root = (episode_length == 0).astype(jnp.float32)[:, None]
    anchor_pos = ref.root_pos * use_root + ref.ref_pos * (1 - use_root)
    anchor_quat = ref.root_quat * use_root + ref.ref_quat * (1 - use_root)
    robot_anchor_pos = robot_root_pos * use_root + robot_ref_pos * (1 - use_root)
    robot_anchor_quat = robot_root_quat * use_root + robot_ref_quat * (1 - use_root)

    count = ref.body_pos.shape[1]
    anchor_pos = jnp.broadcast_to(anchor_pos[:, None, :], (anchor_pos.shape[0], count, 3))
    anchor_quat = jnp.broadcast_to(anchor_quat[:, None, :], (anchor_quat.shape[0], count, 4))
    robot_anchor_pos = jnp.broadcast_to(robot_anchor_pos[:, None, :], anchor_pos.shape)
    robot_anchor_quat = jnp.broadcast_to(robot_anchor_quat[:, None, :], anchor_quat.shape)

    delta_quat = rotations.yaw_quat(rotations.quat_mul(robot_anchor_quat, rotations.quat_conjugate(anchor_quat)))
    body_quat_relative = rotations.quat_mul(delta_quat, ref.body_quat)
    delta_pos_height = (anchor_pos - robot_anchor_pos).at[..., :2].set(0.0)
    body_pos_relative = robot_anchor_pos + delta_pos_height + rotations.quat_apply(delta_quat, ref.body_pos - anchor_pos)
    return body_pos_relative, body_quat_relative


def initial_sampler_state(spec: CommandSpec) -> jax.Array:
    return jnp.zeros((1, spec.num_bins), dtype=jnp.float32)


def sampling_probabilities(spec: CommandSpec, failures: jax.Array) -> jax.Array:
    weights = failures[0] + ADAPTIVE_UNIFORM_RATIO / float(spec.num_bins)
    kernel = spec.adaptive_kernel
    if len(kernel) > 1:
        padded = jnp.concatenate([weights, jnp.broadcast_to(weights[-1:], (len(kernel) - 1,))])
        weights = sum(weight * padded[offset : offset + spec.num_bins] for offset, weight in enumerate(kernel))
    return weights / jnp.sum(weights)


def failure_counts(spec: CommandSpec, failed: jax.Array, time: jax.Array) -> jax.Array:
    bins = jnp.clip((time * spec.num_bins) // max(spec.library.num_frames, 1), 0, spec.num_bins - 1)
    return jnp.zeros((spec.num_bins,), dtype=jnp.float32).at[bins].add(failed.astype(jnp.float32))


def fold_failures(failures: jax.Array, counts: jax.Array) -> jax.Array:
    return (ADAPTIVE_ALPHA * counts + (1 - ADAPTIVE_ALPHA) * failures[0])[None, :]


def sample_start(spec: CommandSpec, key: jax.Array, failures: jax.Array, num_envs: int, is_evaluating: bool) -> Tuple[jax.Array, jax.Array]:
    """Return the start frame and the clip of a new episode for every environment, each [N]."""
    library = spec.library
    clip_start = jnp.asarray(library.clip_start)
    if is_evaluating:
        if spec.eval_start_frames is not None:
            frames = np.asarray(spec.eval_start_frames, dtype=np.int32)
            time = jnp.asarray(frames[np.arange(num_envs) % len(frames)])
            return time, jnp.asarray(library.frame_clip)[time]
        clip = jnp.arange(num_envs, dtype=jnp.int32) % library.num_clips
        return clip_start[clip], clip
    frame_key, zero_key = jax.random.split(key)
    if spec.start_draw == "two_stage" and not spec.adaptive:
        clip_key, phase_key = jax.random.split(frame_key)
        if spec.own_slot:
            clip = jnp.arange(num_envs, dtype=jnp.int32)
        else:
            clip = jax.random.randint(clip_key, (num_envs,), 0, int(np.shape(library.clip_start)[0]), dtype=jnp.int32)
        span = jnp.asarray((library.start_last - library.clip_start + 1).astype(np.int32))[clip]
        phase = jnp.floor(jax.random.uniform(phase_key, (num_envs,)) * span.astype(jnp.float32)).astype(jnp.int32)
        time = clip_start[clip] + jnp.clip(phase, 0, span - 1)
        if spec.start_at_zero_prob > 0.0:
            zero = jax.random.uniform(zero_key, (num_envs,)) < spec.start_at_zero_prob
            time = jnp.where(zero, clip_start[clip], time)
        return time.astype(jnp.int32), clip
    allowed = jnp.asarray(library.start_allowed, dtype=jnp.float32)
    frame_bin = jnp.asarray(spec.frame_bin)
    if spec.adaptive:
        per_bin = sampling_probabilities(spec, failures) / jnp.asarray(spec.bin_frames)
        weights = per_bin[frame_bin] * allowed
    else:
        # Weight each frame by 1 / clip length, so every clip is equally likely
        lengths = jnp.asarray((library.start_last - library.clip_start + 1).astype(np.float32))
        weights = allowed / lengths[jnp.asarray(library.frame_clip)]
    cdf = jnp.cumsum(weights)
    draw = jax.random.uniform(frame_key, (num_envs,)) * cdf[-1]
    time = jnp.clip(search_module.searchsorted(cdf, draw, side="right"), 0, library.num_frames - 1).astype(jnp.int32)
    clip = jnp.asarray(library.frame_clip)[time]
    if spec.start_at_zero_prob > 0.0:
        zero = jax.random.uniform(zero_key, (num_envs,)) < spec.start_at_zero_prob
        time = jnp.where(zero, clip_start[clip], time)
    return time, clip


def sample_clip(spec: CommandSpec, key: jax.Array, failures: jax.Array, num_envs: int, is_evaluating: bool) -> jax.Array:
    library = spec.library
    if is_evaluating:
        return jnp.arange(num_envs, dtype=jnp.int32) % library.num_clips
    if spec.adaptive:
        weights = _frame_weights(spec, failures)
        mass = jnp.zeros((library.num_clips,)).at[jnp.asarray(library.frame_clip)].add(weights)
    else:
        mass = jnp.ones((library.num_clips,))
    return jax.random.categorical(key, jnp.log(jnp.maximum(mass, 1e-30)), shape=(num_envs,)).astype(jnp.int32)


def _frame_weights(spec: CommandSpec, failures: jax.Array) -> jax.Array:
    library = spec.library
    allowed = jnp.asarray(library.start_allowed, dtype=jnp.float32)
    if spec.adaptive:
        per_bin = sampling_probabilities(spec, failures) / jnp.asarray(spec.bin_frames)
        return per_bin[jnp.asarray(spec.frame_bin)] * allowed
    lengths = jnp.asarray((library.start_last - library.clip_start + 1).astype(np.float32))
    return allowed / lengths[jnp.asarray(library.frame_clip)]


def sample_start_before(spec: CommandSpec, key: jax.Array, failures: jax.Array, clip: jax.Array, latest: jax.Array, is_evaluating: bool) -> jax.Array:
    """Return a start frame inside clip [N] at or before latest [N]. Shape [N]."""
    library = spec.library
    clip_start = jnp.asarray(library.clip_start)[clip]
    if is_evaluating:
        return clip_start
    frame_key, zero_key = jax.random.split(key)
    last = jnp.minimum(jnp.asarray(library.start_last)[clip], latest)
    last = jnp.maximum(last, clip_start)
    cdf = jnp.cumsum(_frame_weights(spec, failures))
    below = jnp.where(clip_start > 0, cdf[jnp.maximum(clip_start - 1, 0)], 0.0)
    upper = cdf[last]
    draw = below + jax.random.uniform(frame_key, clip.shape) * (upper - below)
    time = jnp.clip(search_module.searchsorted(cdf, draw, side="right"), clip_start, last).astype(jnp.int32)
    if spec.start_at_zero_prob > 0.0:
        zero = jax.random.uniform(zero_key, clip.shape) < spec.start_at_zero_prob
        time = jnp.where(zero, clip_start, time)
    return time


CLIP_HAZARD_KEY = "clip_split_hazard"  # [1, C] failure rate per environment step


# Failure rate per environment step that every clip starts from, so the split starts even
CLIP_HAZARD_PRIOR = 0.002


def initial_clip_hazard(num_clips: int) -> jax.Array:
    return jnp.full((1, int(num_clips)), CLIP_HAZARD_PRIOR, dtype=jnp.float32)


def clip_split_weights(hazard: jax.Array, floor: float) -> jax.Array:
    rates = hazard[0]
    count = rates.shape[0]
    total = jnp.sum(rates)
    share = jnp.where(total > 0.0, rates / jnp.maximum(total, 1e-30), 1.0 / count)
    return float(floor) / count + (1.0 - float(floor)) * share


def split_clips(key: jax.Array, num_envs: int, num_clips: int, mode: str, hazard: jax.Array | None, floor: float) -> jax.Array:
    if mode == "even":
        return jnp.arange(num_envs, dtype=jnp.int32) % int(num_clips)
    if mode != "failure":
        raise ValueError(f"clip_split {mode!r}")
    weights = clip_split_weights(hazard, floor)
    return jax.random.categorical(key, jnp.log(jnp.maximum(weights, 1e-30)), shape=(num_envs,)).astype(jnp.int32)


def fold_clip_hazard(hazard: jax.Array, failed: jax.Array, clip: jax.Array, alpha: float) -> jax.Array:
    count = hazard.shape[1]
    fails = jnp.zeros((count,), dtype=jnp.float32).at[clip].add(failed.astype(jnp.float32))
    worlds = jnp.zeros((count,), dtype=jnp.float32).at[clip].add(1.0)
    rate = fails / jnp.maximum(worlds, 1.0)
    return jnp.where(worlds > 0.0, (1.0 - float(alpha)) * hazard[0] + float(alpha) * rate, hazard[0])[None, :]


def advance(time: jax.Array, skip: jax.Array | None = None, reversal: jax.Array | None = None) -> jax.Array:
    """Return the next frame [N]. A drawn stand ends at skip, where the frame jumps to reversal."""
    step = time + 1
    if skip is None:
        return step
    return jnp.where(step == skip, reversal, step)


def ahead(time: jax.Array, frames: int, skip: jax.Array | None = None, reversal: jax.Array | None = None) -> jax.Array:
    """Return the frame that is frames steps after time [N]. It can lie past the clip's end."""
    later = time + frames
    if skip is None:
        return later
    return jnp.where((time < skip) & (later >= skip), reversal + (later - skip), later)


def draw_skip(library: MotionLibrary, key: jax.Array, clip: jax.Array, frames_range: Tuple[int, int]) -> jax.Array:
    """Return the frame where a stand of a length drawn from frames_range ends. Shape [N]."""
    lo, hi = frames_range
    drawn = jax.random.randint(key, clip.shape, lo, hi + 1, dtype=jnp.int32)
    reversal = jnp.asarray(library.clip_reversal)[clip]
    stand = jnp.asarray(library.clip_stand)[clip]
    return (reversal - stand + jnp.minimum(drawn, stand)).astype(jnp.int32)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class InitialState:
    root_pos: jax.Array
    root_quat: jax.Array  # [N, 4] xyzw
    root_lin_vel: jax.Array  # [N, 3] world
    root_ang_vel: jax.Array  # [N, 3] world
    dof_pos: jax.Array
    dof_vel: jax.Array


def _symmetric(key: jax.Array, shape: Tuple[int, ...], scale: jax.Array | float) -> jax.Array:
    return (jax.random.uniform(key, shape) - 0.5) * 2 * scale


def initial_state(spec: CommandSpec, key: jax.Array, ref: Reference) -> InitialState:
    num_envs, num_dof = ref.joint_pos.shape
    noise = spec.noise
    keys = jax.random.split(key, 5)
    limits = jnp.asarray(spec.soft_dof_limits)
    dof_pos = jnp.clip(ref.joint_pos + _symmetric(keys[0], (num_envs, num_dof), noise.dof_pos), limits[:, 0], limits[:, 1])
    root_pos = ref.root_pos + _symmetric(keys[1], (num_envs, 3), jnp.asarray(noise.root_pos))
    rpy = _symmetric(keys[2], (num_envs, 3), jnp.asarray(noise.root_rot))
    delta = rotations.quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
    root_quat = rotations.quat_mul(delta, ref.root_quat)
    root_lin_vel = ref.root_lin_vel + _symmetric(keys[3], (num_envs, 3), jnp.asarray(noise.root_lin_vel))
    root_ang_vel = ref.root_ang_vel + _symmetric(keys[4], (num_envs, 3), jnp.asarray(noise.root_ang_vel))
    return InitialState(root_pos=root_pos, root_quat=root_quat, root_lin_vel=root_lin_vel, root_ang_vel=root_ang_vel, dof_pos=dof_pos, dof_vel=ref.joint_vel)


def anchor_start_yaw(init: InitialState, ref_torso_quat: jax.Array, torso_pos: jax.Array, torso_quat: jax.Array) -> Tuple[InitialState, jax.Array]:
    """Turn the reset state about the vertical axis through its torso to the reference's heading.
    Quaternions are xyzw. Returns the turned state and the removed heading offset [N] (rad)."""
    from forget_me_not.environments.jax.tracking import terms as terms_module

    offset = terms_module.wrap_to_pi(terms_module.lateral_heading(torso_quat) - terms_module.lateral_heading(ref_torso_quat))
    zero = jnp.zeros_like(offset)
    turn = rotations.quat_from_euler_xyz(zero, zero, -offset)  # [N, 4] xyzw

    def about_z(vec: jax.Array) -> jax.Array:
        c, s = jnp.cos(-offset), jnp.sin(-offset)
        return jnp.stack([c * vec[:, 0] - s * vec[:, 1], s * vec[:, 0] + c * vec[:, 1], vec[:, 2]], axis=-1)

    root_pos = torso_pos + about_z(init.root_pos - torso_pos)
    root_quat = rotations.quat_mul(turn, init.root_quat)
    turned = dataclasses.replace(init, root_pos=root_pos, root_quat=root_quat, root_lin_vel=about_z(init.root_lin_vel),
                                 root_ang_vel=about_z(init.root_ang_vel))
    return turned, offset


def command_state(time: jax.Array, clip: jax.Array, body_pos_relative: jax.Array, body_quat_relative: jax.Array, failures: jax.Array) -> Dict[str, jax.Array]:
    return {TIME_KEY: time, CLIP_KEY: clip, BODY_POS_RELATIVE_KEY: body_pos_relative, BODY_QUAT_RELATIVE_KEY: body_quat_relative, SAMPLER_KEY: failures}


def from_internal_state(internal_state: Mapping[str, Any]) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return (internal_state[TIME_KEY], internal_state[CLIP_KEY], internal_state[BODY_POS_RELATIVE_KEY], internal_state[BODY_QUAT_RELATIVE_KEY])
