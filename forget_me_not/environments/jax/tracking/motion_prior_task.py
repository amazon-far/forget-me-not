"""Motion tracking mixed with task episodes that follow a velocity command, not a reference."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.tracking import command as command_module
from forget_me_not.environments.jax.tracking import rotations
from forget_me_not.environments.jax.tracking import motion_prior_box_reward
from forget_me_not.environments.jax.tracking.config import TRACKER_PARAMS_KEY, motion_command_params
from forget_me_not.environments.jax.tracking.env import LOG_KEYS_PREFIX, TrackingEnvJax
from forget_me_not.environments.jax.tracking.scene import BOX_DOWN, FEET_GAP, START_TIME_KEY, SceneMixin

TASK_KEY = "xy_task"
PHASE_KEY = "xy_phase"
WAIT_TARGET_KEY = "xy_wait_target"
WAIT_COUNT_KEY = "xy_wait_count"
HOME_COUNT_KEY = "xy_home_count"
OFF_AXIS_KEY = "xy_off_axis"
COMMAND_KEY = "xy_command"
RETURN_KEY = "xy_return"
MASK_KEY = "xy_mask_left"
MASK_LOG = "x/mask_share"
# Observation terms of the reference, hidden in task episodes and in masked windows
MOTION_TERMS = ("motion_command", "motion_ref_ori_b", "motion_future", "motion_ref_pos_b", "motion_place")
OBS_MODULE = "forget_me_not.managers.observation.terms.motion_prior_task"
FLAG_TERM, STATE_TERM = "x_mode_flag", "x_task_state"
WAIT_LEFT_TERM = "x_wait_left"
TASK_INPUTS_TERM = "x_task_inputs"
TASK_INPUTS_DIM = 11
TASK_TARGET_SCALE = 0.1
LOGS = ("x/task_share", "x/task_success", "x/task_return", "x/task_far_reached", "x/task_prob", "x/task_len_s", "x/track_len_s")
POSTURE = ("x/task_torso_z", "x/task_knee_deg")
PROB_RANGE = (0.05, 0.95)
SUCCESS_EPISODES = 1000.0  # window of the running means, in episodes
# Logs with copy in the name cover the tracking episodes only
COPY_STEP_LOGS = ("xy/copy_body_pos_err_cm", "xy/copy_joint_err_deg", "xy/copy_body_rot_err_deg", "xy/copy_root_pos_err_cm")
COPY_GROUP_LOG = "xy/copy_{}_err_cm"
COPY_BOX_LOG = "xy/copy_box_pos_err_cm"
COPY_PROGRESS = "xy/copy_progress"
COPY_SUCCESS_LOG = "xy/copy_success_{}"
TASK_BOX_LOGS = ("xy/task_box_dist_end_m", "xy/task_hand_box_min_m", "xy/task_box_lift_max_m", "xy/task_time_to_box_s")
TASK_BOX_DIST_KEY, TASK_HAND_KEY, TASK_LIFT_KEY, TASK_REACH_KEY = "xy_box_dist", "xy_hand_box_min", "xy_box_lift_max", "xy_reach_step"
TASK_HAND_START = 10.0


def masked_world_mean(value: jax.Array, mask: jax.Array) -> jax.Array:
    """Scale value so that the mean over all environments is the mean over the mask."""
    ok = mask & jnp.isfinite(value)
    share = jnp.maximum(jnp.mean(ok.astype(jnp.float32)), 1.0 / value.shape[0])
    return jnp.where(ok, value, 0.0) / share


def ended_ema(old: jax.Array, value: jax.Array, ends: jax.Array) -> jax.Array:
    ok = ends & jnp.isfinite(value)
    count = jnp.sum(ok).astype(jnp.float32)
    mean = jnp.sum(jnp.where(ok, value, 0.0)) / jnp.maximum(count, 1.0)
    weight = jnp.minimum(count / SUCCESS_EPISODES, 1.0)
    return jnp.where(count > 0, old * (1 - weight) + weight * mean, old)


def copy_step_metrics(view: Any, groups: Tuple[Tuple[str, np.ndarray], ...], copying: jax.Array) -> Dict[str, jax.Array]:
    ref = view.reference
    local = jnp.linalg.norm(view.body_pos_relative - view.robot_body_pos, axis=-1)
    rot = rotations.quat_error_magnitude(view.body_quat_relative, view.robot_body_quat)
    values = {
        "xy/copy_body_pos_err_cm": 100.0 * jnp.mean(local, axis=-1),
        "xy/copy_joint_err_deg": jnp.degrees(jnp.mean(jnp.abs(ref.joint_pos - view.dof_pos), axis=-1)),
        "xy/copy_body_rot_err_deg": jnp.degrees(jnp.mean(rot, axis=-1)),
        "xy/copy_root_pos_err_cm": 100.0 * jnp.linalg.norm(ref.ref_pos - view.robot_ref_pos, axis=-1),
    }
    for group, index in groups:
        values[COPY_GROUP_LOG.format(group)] = 100.0 * jnp.mean(local[:, index], axis=-1)
    return {name: masked_world_mean(value, copying) for name, value in values.items()}


def piece_names(clip_names: Tuple[str, ...]) -> Tuple[str, ...]:
    out = []
    for name in clip_names:
        name = str(name).lower()
        for prefix in ("xyb_", "xy_"):
            if name.startswith(prefix):
                name = name[len(prefix):]
        name = "".join(c if c.isalnum() else "_" for c in name)
        out.append(name if name not in out else f"{name}_{len(out)}")
    return tuple(out)


def clip_progress(time: jax.Array, clip: jax.Array, clip_start: np.ndarray, clip_end: np.ndarray) -> jax.Array:
    start = jnp.asarray(np.asarray(clip_start))[clip]
    last = jnp.asarray(np.asarray(clip_end) - 1)[clip]
    return jnp.clip((time - start).astype(jnp.float32) / jnp.maximum(last - start, 1).astype(jnp.float32), 0.0, 1.0)


@dataclasses.dataclass(frozen=True)
class XYConfig:
    """Settings of the task episodes, read from params["tracker"]["xy"]."""

    task_share: float = 0.25
    sample_share: float | None = None  # share of task steps, replaces task_share
    task_clip: int = 0
    max_speed: float = 0.7
    max_yaw: float = 1.0  # rad/s
    heading_gain: float = 2.0
    goal_tolerance: float = 0.2
    wait_s: Tuple[float, float] = (0.0, 20.0)
    home_hold_s: float = 5.0
    lin_weight: float = 2.5
    lin_sigma: float = 0.25
    ang_weight: float = 1.0
    ang_sigma: float = 0.25
    torso_min_z: float = 0.45
    tilt_max: float = 1.0
    off_axis_deg: float = 60.0
    off_axis_s: float = 0.5
    eval_task: bool = False
    mask_share: float = 0.0  # share of tracking steps with the reference hidden
    mask_window_s: Tuple[float, float] = (0.5, 2.0)
    mask_groups: Tuple[str, ...] = ("actor_obs",)
    level_from: str = "all"
    track_sample_share: float | None = None  # exact share of tracking steps, None = off
    task_reference: bool = False  # task episodes also see the reference

    def __post_init__(self) -> None:
        if self.level_from not in ("all", "task"):
            raise ValueError(f"xy.level_from must be 'all' or 'task', got {self.level_from!r}")
        if not 0.0 <= self.task_share <= 1.0:
            raise ValueError(f"xy.task_share must be in [0, 1], got {self.task_share}")
        if self.sample_share is not None and not 0.0 < self.sample_share < 1.0:
            raise ValueError(f"xy.sample_share must be in (0, 1), got {self.sample_share}")
        if self.track_sample_share is not None:
            if not 0.0 < self.track_sample_share < 1.0:
                raise ValueError(f"xy.track_sample_share must be in (0, 1), got {self.track_sample_share}")
            if self.sample_share is not None:
                raise ValueError("xy.track_sample_share and xy.sample_share cannot both be set")
        if not 0.0 <= self.mask_share < 1.0:
            raise ValueError(f"xy.mask_share must be in [0, 1), got {self.mask_share}")
        if not 0.0 < self.mask_window_s[0] <= self.mask_window_s[1]:
            raise ValueError(f"xy.mask_window_s must be (shortest, longest) > 0, got {self.mask_window_s}")


def xy_config(value: Mapping[str, Any] | None) -> XYConfig | None:
    if not value:
        return None
    fields = dict(value)
    fields.pop("box", None)  # read by XYBoxConfig
    if "wait_s" in fields:
        fields["wait_s"] = tuple(float(v) for v in fields["wait_s"])
    if "mask_window_s" in fields:
        fields["mask_window_s"] = tuple(float(v) for v in fields["mask_window_s"])
    if "mask_groups" in fields:
        fields["mask_groups"] = tuple(str(v) for v in fields["mask_groups"])
    return XYConfig(**fields)


def _wrap(angle: jax.Array) -> jax.Array:
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def _yaw(quat_xyzw: jax.Array) -> jax.Array:
    x, y, z, w = quat_xyzw[..., 0], quat_xyzw[..., 1], quat_xyzw[..., 2], quat_xyzw[..., 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class XYMixin(SceneMixin):
    """Add task episodes to the tracking environment with the stepping stones scene."""

    _wait_phase = 1

    def __init__(self, config: Any, mj_model: Any, num_envs: int, *args: Any, **kwargs: Any):
        params = dict(motion_command_params(config).get(TRACKER_PARAMS_KEY) or {})
        self.xy = xy_config(params.get("xy"))
        if self.xy is None:
            raise ValueError("XYTrackingEnvJax needs params['tracker']['xy']")
        super().__init__(config, mj_model, num_envs, *args, **kwargs)
        self.termination_causes = tuple(self.termination_causes) + ("xy_fall",)
        self.eval_causes = tuple(self.eval_causes) + ("xy_fall", "xy_success")
        k = int(self.xy.task_clip)
        centres = np.asarray(self.scene_tables.centres[k])
        self._home_xy = jnp.asarray(centres[0, :2], dtype=jnp.float32)
        self._far_xy = jnp.asarray(centres[1, :2], dtype=jnp.float32)
        self._task_start = int(self.library.clip_start[k])
        self._knees = jnp.asarray([list(self.dof_names).index(n) for n in ("left_knee_joint", "right_knee_joint")], dtype=jnp.int32)
        # Holds the task values of the step that is traced, for rewards and check_terminations
        self._xy_step = None
        self._pieces = piece_names(self.library.clip_names)
        self._held = self.xy.track_sample_share is not None and not self.is_evaluating
        self._xy_done = None
        self._masking = float(self.xy.mask_share) > 0.0 and not self.is_evaluating
        if self._masking:
            lo, hi = (max(1, int(round(v / float(self.dt)))) for v in self.xy.mask_window_s)
            self._mask_steps = (lo, hi)
            # Chance per unmasked step to start a window, so that mask_share of the steps is masked
            share = float(self.xy.mask_share)
            self._mask_start = share / ((1.0 - share) * 0.5 * (lo + hi))

    def initial_internal_state(self, dr_key: jax.Array) -> Dict[str, Any]:
        state = super().initial_internal_state(dr_key)
        n = self.num_envs
        state.update({TASK_KEY: jnp.zeros((n,), dtype=bool), PHASE_KEY: jnp.zeros((n,), dtype=jnp.int32),
                      WAIT_TARGET_KEY: jnp.zeros((n,), dtype=jnp.int32), WAIT_COUNT_KEY: jnp.zeros((n,), dtype=jnp.int32),
                      HOME_COUNT_KEY: jnp.zeros((n,), dtype=jnp.int32), OFF_AXIS_KEY: jnp.zeros((n,), dtype=jnp.int32),
                      COMMAND_KEY: jnp.zeros((n, 3)), RETURN_KEY: jnp.zeros((n,))})
        if self._masking:
            state[MASK_KEY] = jnp.zeros((n,), dtype=jnp.int32)
        return state

    def extra_log_names(self) -> Tuple[str, ...]:
        return (*super().extra_log_names(), *LOGS, *POSTURE, *((MASK_LOG,) if self._masking else ()), *self._copy_step_names(),
                COPY_PROGRESS, *(COPY_SUCCESS_LOG.format(piece) for piece in self._pieces))

    def scene_metric_names(self) -> Tuple[str, ...]:
        return (*super().scene_metric_names(), *POSTURE, *((MASK_LOG,) if self._masking else ()), *self._copy_step_names())

    def _copy_step_names(self) -> Tuple[str, ...]:
        return (*COPY_STEP_LOGS, *(COPY_GROUP_LOG.format(group) for group, _ in self.scene_groups))

    def _tracked_episodes(self, internal_state: Dict[str, Any]) -> jax.Array:
        return ~internal_state[TASK_KEY]

    def task_probability(self, internal_state: Dict[str, Any]) -> jax.Array:
        if self.is_evaluating:
            return jnp.asarray(1.0 if self.xy.eval_task else 0.0)
        if self._held:
            return jnp.asarray(1.0 - float(self.xy.track_sample_share))
        if self.xy.sample_share is None:
            return jnp.asarray(float(self.xy.task_share))
        s = float(self.xy.sample_share)
        task_len, track_len = internal_state[f"{LOG_KEYS_PREFIX}x/task_len_s"], internal_state[f"{LOG_KEYS_PREFIX}x/track_len_s"]
        known = (task_len > 0) & (track_len > 0)
        p = jnp.where(known, s * track_len / jnp.maximum(s * track_len + (1.0 - s) * task_len, 1e-6), s)
        return jnp.clip(p, *PROB_RANGE)

    def held_task_mode(self, internal_state: Dict[str, Any], key: jax.Array) -> jax.Array:
        """Pick which resetting environments start a task episode to hold the task share."""
        n = self.num_envs
        resetting = jnp.ones((n,), dtype=bool) if self._xy_done is None else self._xy_done
        target = int(round((1.0 - float(self.xy.track_sample_share)) * n))
        staying = jnp.sum(internal_state[TASK_KEY] & ~resetting).astype(jnp.int32)
        need = jnp.maximum(target - staying, 0)
        order = jnp.argsort(jnp.where(resetting, jax.random.uniform(key, (n,)), 2.0))
        rank = jnp.zeros((n,), dtype=jnp.int32).at[order].set(jnp.arange(n, dtype=jnp.int32))
        return resetting & (rank < need)

    def _extra_observation_term(self, name: str, term_cfg: Any, params: Dict[str, Any]):
        if str(term_cfg.func) == f"{OBS_MODULE}:{FLAG_TERM}":
            return lambda view, internal_state: internal_state[TASK_KEY].astype(jnp.float32)[:, None]
        if str(term_cfg.func) == f"{OBS_MODULE}:{STATE_TERM}":
            phases = int(dict(params or {}).get("phases", 4))

            def state(view, internal_state):
                task = internal_state[TASK_KEY].astype(jnp.float32)[:, None]
                phase = jax.nn.one_hot(internal_state[PHASE_KEY], phases)
                return task * jnp.concatenate([internal_state[COMMAND_KEY], phase], axis=-1)

            return state
        if str(term_cfg.func) == f"{OBS_MODULE}:{WAIT_LEFT_TERM}":
            return self._wait_left_term(params)
        return super()._extra_observation_term(name, term_cfg, params)

    def wait_left(self, internal_state: Dict[str, Any]) -> jax.Array:
        """Return the waiting time that is left, in time steps."""
        phase = internal_state[PHASE_KEY]
        task_left = jnp.where(phase > self._wait_phase, 0,
                              jnp.maximum(internal_state[WAIT_TARGET_KEY] - internal_state[WAIT_COUNT_KEY], 0))
        if self.stand_draw is None:
            track_left = jnp.zeros_like(task_left)
        else:
            clip = internal_state[command_module.CLIP_KEY]
            time = internal_state[command_module.TIME_KEY]
            skip = internal_state[command_module.SKIP_KEY]
            reversal = self.reversal_frames[clip]
            begin = reversal - jnp.asarray(self.library.clip_stand)[clip]
            left = jnp.where(time < begin, skip - begin, skip - time)
            track_left = jnp.where((reversal >= 0) & (time < skip), jnp.maximum(left, 0), 0)
        return jnp.where(internal_state[TASK_KEY], task_left, track_left).astype(jnp.float32)

    def _wait_left_term(self, params: Dict[str, Any]):
        from forget_me_not.environments.jax.observations import wait_encoding

        encode = wait_encoding(params)
        return lambda view, internal_state: encode(self.wait_left(internal_state))[:, None]

    def raw_observation_terms(self, data: Any, internal_state: Dict[str, Any], mjx_model: Any = None) -> Dict[str, Dict[str, jax.Array]]:
        raw = super().raw_observation_terms(data, internal_state, mjx_model)
        task = internal_state[TASK_KEY]
        masked = (task | (internal_state[MASK_KEY] > 0)) if self._masking else task
        if self.xy.task_reference:
            task = jnp.zeros_like(task)
            masked = (internal_state[MASK_KEY] > 0) if self._masking else task
        out = {}
        for group, terms in raw.items():
            hide = masked if self._masking and group in self.xy.mask_groups else task
            out[group] = {name: (jnp.where(hide.reshape((-1,) + (1,) * (value.ndim - 1)), 0.0, value) if name in MOTION_TERMS else value)
                          for name, value in terms.items()}
        return out

    def _reset(self, mjx_model: Any, data: Any, internal_state: Dict[str, Any], key: jax.Array):
        mjx_model, data, internal_state = super()._reset(mjx_model, data, internal_state, key)
        n = self.num_envs
        task_key, wait_key, rsi_key = jax.random.split(jax.random.fold_in(key, 0x7A5C), 3)
        if self._held:
            task = self.held_task_mode(internal_state, task_key)
        else:
            task = jax.random.uniform(task_key, (n,)) < self.task_probability(internal_state)
        start, start_clip, start_phase = self._task_starts(key)
        init = command_module.initial_state(self.command_spec, rsi_key, command_module.reference(self.command_spec, start))
        qpos, qvel = data.qpos, data.qvel
        tq = task[:, None]
        qpos = qpos.at[:, self.root_pos_slice].set(jnp.where(tq, init.root_pos, qpos[:, self.root_pos_slice]))
        qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(tq, init.root_quat[:, jnp.array([3, 0, 1, 2])], qpos[:, self.root_quat_slice]))
        qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(tq, init.dof_pos, qpos[:, self.dof_qpos_addrs]))
        qvel = jnp.where(tq, 0.0, qvel)
        data = self._kinematics(mjx_model, data.replace(qpos=qpos, qvel=qvel))
        lo, hi = (int(round(v / float(self.dt))) for v in self.xy.wait_s)
        internal_state = dict(internal_state)
        internal_state[command_module.TIME_KEY] = jnp.where(task, start, internal_state[command_module.TIME_KEY])
        internal_state[command_module.CLIP_KEY] = jnp.where(task, start_clip, internal_state[command_module.CLIP_KEY])
        # Task episodes must not count as starts at the start platform in the logs of the scene
        internal_state[START_TIME_KEY] = jnp.where(task, jnp.iinfo(jnp.int32).max, internal_state[START_TIME_KEY])
        internal_state.update({TASK_KEY: task, PHASE_KEY: jnp.where(task, start_phase, 0).astype(jnp.int32),
                               WAIT_TARGET_KEY: jax.random.randint(wait_key, (n,), lo, hi + 1, dtype=jnp.int32),
                               WAIT_COUNT_KEY: jnp.zeros((n,), dtype=jnp.int32), HOME_COUNT_KEY: jnp.zeros((n,), dtype=jnp.int32),
                               OFF_AXIS_KEY: jnp.zeros((n,), dtype=jnp.int32), COMMAND_KEY: jnp.zeros((n, 3)), RETURN_KEY: jnp.zeros((n,))})
        if self._masking:
            internal_state[MASK_KEY] = jnp.zeros((n,), dtype=jnp.int32)
        return mjx_model, data, internal_state

    def _task_starts(self, key: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Return the start frame, clip and phase of a task episode for every environment."""
        n = self.num_envs
        return (jnp.full((n,), self._task_start, dtype=jnp.int32), jnp.full((n,), int(self.xy.task_clip), dtype=jnp.int32),
                jnp.zeros((n,), dtype=jnp.int32))

    def _home_tries(self, internal_state: Dict[str, Any]) -> jax.Array | None:
        """Return the task episodes that began at the start platform, or None when all do."""
        return None

    def advance_mask(self, internal_state: Dict[str, Any], key: jax.Array) -> Dict[str, Any]:
        left = internal_state[MASK_KEY]
        start_key, length_key = jax.random.split(key)
        n = left.shape[0]
        opens = (~internal_state[TASK_KEY]) & (jax.random.uniform(start_key, (n,)) < self._mask_start)
        length = jax.random.randint(length_key, (n,), self._mask_steps[0], self._mask_steps[1] + 1, dtype=jnp.int32)
        internal_state = dict(internal_state)
        internal_state[MASK_KEY] = jnp.where(left > 0, left - 1, jnp.where(opens, length, 0)).astype(jnp.int32)
        return internal_state

    def step(self, state: Any, action: jax.Array):
        if self._masking:
            state = state.replace(internal_state=self.advance_mask(state.internal_state, jax.random.fold_in(state.key, 0x3A5C)))
        out = super().step(state, action)
        self._xy_step = None
        self._xy_done = None
        return out

    def _extra_metrics(self, view: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        out = dict(super()._extra_metrics(view, internal_state))
        tracking = (~internal_state[TASK_KEY]).astype(jnp.float32)
        scale = tracking / jnp.maximum(jnp.mean(tracking), 1e-6)
        for name in list(out):
            if name.startswith("x/err_"):
                out[name] = out[name] * scale
        task = internal_state[TASK_KEY].astype(jnp.float32)
        task_scale = task / jnp.maximum(jnp.mean(task), 1e-6)
        out["x/task_torso_z"] = view.robot_ref_pos[:, 2] * task_scale
        out["x/task_knee_deg"] = jnp.degrees(jnp.mean(view.dof_pos[:, self._knees], axis=-1)) * task_scale
        if self._masking:
            out[MASK_LOG] = (internal_state[MASK_KEY] > 0).astype(jnp.float32) * scale
        out.update(copy_step_metrics(view, self.scene_groups, ~internal_state[TASK_KEY]))
        return out

    def next_time(self, internal_state: Dict[str, Any]) -> jax.Array:
        time = super().next_time(internal_state)
        last = jnp.asarray(np.asarray(self.library.clip_end) - 1)[internal_state[command_module.CLIP_KEY]]
        return jnp.where(internal_state[TASK_KEY], jnp.minimum(time, last), time)

    def _pre_terminations(self, view: Any, internal_state: Dict[str, Any], data: Any):
        view, internal_state = super()._pre_terminations(view, internal_state, data)
        return view, self._task_step(view, internal_state)

    def _velocity_pay(self, view: Any, command: jax.Array, yaw: jax.Array) -> jax.Array:
        """Return the reward for following the velocity command, multiplied by dt."""
        cfg = self.xy
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        v_world = view.root_lin_vel[:, :2]
        v_heading = jnp.stack([c * v_world[:, 0] + s * v_world[:, 1], -s * v_world[:, 0] + c * v_world[:, 1]], axis=-1)
        lin = jnp.exp(-jnp.sum(jnp.square(command[:, :2] - v_heading), axis=-1) / cfg.lin_sigma)
        ang = jnp.exp(-jnp.square(command[:, 2] - view.root_ang_vel[:, 2]) / cfg.ang_sigma) * lin
        return (cfg.lin_weight * lin + cfg.ang_weight * ang) * float(self.dt)

    def _falls(self, view: Any, internal_state: Dict[str, Any], yaw: jax.Array, heading: float | jax.Array = 0.0,
               heading_free: jax.Array | None = None, squat: Tuple[jax.Array, float, float] | None = None) -> Tuple[jax.Array, jax.Array]:
        """Return the fall mask and the new count of steps with a wrong heading, both [N]."""
        cfg = self.xy
        torso_z = view.robot_ref_pos[:, 2]
        gravity_z = rotations.quat_rotate_inverse(view.root_quat, jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0]), view.root_pos.shape))[:, 2]
        tilted = gravity_z > -jnp.cos(cfg.tilt_max)
        low = torso_z < cfg.torso_min_z
        if squat is not None:
            # Inside the squat zone the tilt is the angle of the torso z axis to the vertical
            zone, squat_tilt, squat_min_z = squat
            q = view.robot_ref_quat
            torso_cos = 1.0 - 2.0 * (q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1])
            tilted = jnp.where(zone, torso_cos < float(np.cos(squat_tilt)), tilted)
            low = jnp.where(zone, torso_z < squat_min_z, low)
        off = jnp.abs(_wrap(yaw - heading)) > np.radians(cfg.off_axis_deg)
        if heading_free is not None:
            off = off & ~heading_free
        off_count = jnp.where(off, internal_state[OFF_AXIS_KEY] + 1, 0)
        return low | tilted | (off_count >= int(round(cfg.off_axis_s / float(self.dt)))), off_count

    def _task_step(self, view: Any, internal_state: Dict[str, Any]) -> Dict[str, Any]:
        """Advance the task phases: walk out, wait, walk back with the same heading, stand."""
        cfg = self.xy
        task = internal_state[TASK_KEY]
        phase = internal_state[PHASE_KEY]
        xy = view.root_pos[:, :2]
        yaw = _yaw(view.root_quat)
        goal = jnp.where((phase <= 1)[:, None], self._far_xy[None], self._home_xy[None])
        delta = goal - xy
        distance = rotations.norm(delta)
        near = distance < cfg.goal_tolerance
        wait = internal_state[WAIT_COUNT_KEY] + ((phase == 1) & near).astype(jnp.int32)
        home = internal_state[HOME_COUNT_KEY] + ((phase == 3) & near).astype(jnp.int32)
        phase = jnp.where((phase == 0) & near, 1, phase)
        phase = jnp.where((phase == 1) & (wait >= internal_state[WAIT_TARGET_KEY]), 2, phase)
        home_xy_distance = rotations.norm(self._home_xy[None] - xy)
        phase = jnp.where((phase == 2) & (home_xy_distance < cfg.goal_tolerance), 3, phase)
        moving = (phase == 0) | (phase == 2)
        goal = jnp.where((phase <= 1)[:, None], self._far_xy[None], self._home_xy[None])
        delta = goal - xy
        bearing = jnp.arctan2(delta[:, 1], delta[:, 0])
        speed = jnp.where(moving, cfg.max_speed, 0.0)
        vx, vy = speed * jnp.cos(bearing - yaw), speed * jnp.sin(bearing - yaw)
        # The heading stays along +x, so the walk back is backward
        heading_error = _wrap(0.0 - yaw)
        wz = jnp.clip(cfg.heading_gain * heading_error, -cfg.max_yaw, cfg.max_yaw)
        command = jnp.stack([vx, vy, wz], axis=-1)
        reward = self._velocity_pay(view, command, yaw)
        fallen, off_count = self._falls(view, internal_state, yaw)
        fall = task & fallen
        success = task & (phase == 3) & (home >= int(round(cfg.home_hold_s / float(self.dt))))
        internal_state = dict(internal_state)
        internal_state.update({PHASE_KEY: jnp.where(task, phase, 0), WAIT_COUNT_KEY: wait, HOME_COUNT_KEY: home, OFF_AXIS_KEY: off_count,
                               COMMAND_KEY: jnp.where(task[:, None], command, 0.0),
                               RETURN_KEY: internal_state[RETURN_KEY] + jnp.where(task, reward, 0.0)})
        self._xy_step = {"task": task, "reward": reward, "fall": fall, "success": success}
        return internal_state

    def _extra_terminations(self, view: Any, internal_state: Dict[str, Any], data: Any) -> Dict[str, jax.Array]:
        out = dict(super()._extra_terminations(view, internal_state, data))
        out["xy_fall"] = self._xy_step["fall"] if self._xy_step is not None else jnp.zeros((self.num_envs,), dtype=bool)
        return out

    def check_terminations(self, view: Any, internal_state: Dict[str, Any], data: Any = None):
        reset, timeout, causes = super().check_terminations(view, internal_state, data)
        if self._xy_step is None:
            return reset, timeout, causes
        task, fall, success = self._xy_step["task"], self._xy_step["fall"], self._xy_step["success"]
        # A task episode ends only on the task's own fall, its success or the timeout
        kept = ("timeout", "xy_fall", "xy_dropped")
        if self.scene.task_endings:
            kept = kept + tuple(name for name in (FEET_GAP, BOX_DOWN) if name in causes)
            for name in kept[3:]:
                fall = fall | (task & causes[name])
        causes = {name: (value & ~task if name not in kept else value) for name, value in causes.items()}
        causes["xy_success"] = success
        reset = jnp.where(task, fall, reset)
        timeout = jnp.where(task, causes["timeout"] | success, timeout)
        return reset, timeout, causes

    def curriculum_update(self, internal_state, done, terminated, truncated, clip_end, obstacle=None):
        if self._xy_step is not None:
            clip_end = clip_end | self._xy_step["success"]
        if self.xy.level_from == "task":
            done = done & internal_state[TASK_KEY]
        home = self._home_tries(internal_state)
        if home is not None:
            done = done & (~internal_state[TASK_KEY] | home)
        return super().curriculum_update(internal_state, done, terminated, truncated, clip_end, obstacle)

    def rewards(self, view: Any):
        total, raw, scaled, non_finite = super().rewards(view)
        if self._xy_step is None:
            return total, raw, scaled, non_finite
        task = self._xy_step["task"]
        scaled = {name: jnp.where(task, 0.0, value) for name, value in scaled.items()}
        # A non-finite task reward becomes 0 and ends the episode as non-finite
        task_reward = self._xy_step["reward"]
        non_finite = non_finite | (task & ~jnp.isfinite(task_reward))
        total = jnp.where(task, jnp.nan_to_num(task_reward, nan=0.0, posinf=0.0, neginf=0.0), total)
        return total, raw, scaled, non_finite

    def _episode_end(self, internal_state: Dict[str, Any], done: jax.Array, terminated: jax.Array, truncated: jax.Array,
                     causes: Dict[str, jax.Array]) -> Dict[str, Any]:
        internal_state = dict(super()._episode_end(internal_state, done, terminated, truncated, causes))
        if self._held:
            self._xy_done = done  # read by the reset of this step
        task = internal_state[TASK_KEY]
        ended = done & task
        home = self._home_tries(internal_state)
        logged = ended if home is None else ended & home
        finished = jnp.sum(logged).astype(jnp.float32)
        weight = jnp.minimum(finished / SUCCESS_EPISODES, 1.0)
        for name, value in (("x/task_success", (truncated & causes.get("xy_success", jnp.zeros_like(done))).astype(jnp.float32)),
                            ("x/task_return", internal_state[RETURN_KEY]),
                            ("x/task_far_reached", (internal_state[PHASE_KEY] >= 1).astype(jnp.float32))):
            mean = jnp.sum(jnp.where(logged, value, 0.0)) / jnp.maximum(finished, 1.0)
            old = internal_state[f"{LOG_KEYS_PREFIX}{name}"]
            internal_state[f"{LOG_KEYS_PREFIX}{name}"] = jnp.where(finished > 0, old * (1 - weight) + weight * mean, old)
        internal_state[f"{LOG_KEYS_PREFIX}x/task_share"] = jnp.mean(task.astype(jnp.float32))
        length = internal_state["episode_length"].astype(jnp.float32) * float(self.dt)
        for name, ends in (("x/task_len_s", ended), ("x/track_len_s", done & ~task)):
            count = jnp.sum(ends).astype(jnp.float32)
            mean = jnp.sum(jnp.where(ends, length, 0.0)) / jnp.maximum(count, 1.0)
            old = internal_state[f"{LOG_KEYS_PREFIX}{name}"]
            w = jnp.minimum(count / SUCCESS_EPISODES, 1.0)
            internal_state[f"{LOG_KEYS_PREFIX}{name}"] = jnp.where(count > 0, jnp.where(old > 0, old * (1 - w) + w * mean, mean), old)
        internal_state[f"{LOG_KEYS_PREFIX}x/task_prob"] = self.task_probability(internal_state)
        copied = done & ~task
        clip = internal_state[command_module.CLIP_KEY]
        progress = clip_progress(internal_state[command_module.TIME_KEY], clip, self.library.clip_start, self.library.clip_end)
        internal_state[f"{LOG_KEYS_PREFIX}{COPY_PROGRESS}"] = ended_ema(internal_state[f"{LOG_KEYS_PREFIX}{COPY_PROGRESS}"], progress, copied)
        reached = (truncated & causes["clip_end"]).astype(jnp.float32)
        for k, piece in enumerate(self._pieces):
            key = f"{LOG_KEYS_PREFIX}{COPY_SUCCESS_LOG.format(piece)}"
            internal_state[key] = ended_ema(internal_state[key], reached, copied & (clip == k))
        return internal_state


class XYTrackingEnvJax(XYMixin, TrackingEnvJax):
    """Motion tracking with task episodes that walk to the second platform and back."""


BOX_PHASES = ("approach", "lift", "wait", "turn", "carry", "place")

# Start kinds of a task episode with the box (start_mix) and the clips that hold their frames
START_KINDS = ("home", "at_box", "held", "turning", "turned", "carry", "place")
START_PIECES = ("pick_hold", "turn", "carry", "set_down")
START_KIND_KEY = "xy_start_kind"
START_LOGS = ("xy/task_start_held", "xy/task_success_mixed")
START_REST_RISE_M = 0.02
KNOCKED = "xy_knocked"
KNOCK_KEY = "xy_knock_steps"
COPY_BOX_SUCCESS_LOG = "xy/copy_box_success_{}"
COPY_BOX_OK_KEY = "xy_copy_box_ok"
COPY_START_UP_KEY = "xy_copy_start_up"  # [N] bool, the box starts above the floor
COPY_LOST_KEY = "xy_copy_box_lost"
COPY_BOX_DOWN = "xy_copy_box_down"
BOX_PIT_Z = -0.3


@dataclasses.dataclass(frozen=True)
class StartTable:
    # One entry per kind in START_KINDS. lo and hi are its first and last library frame.
    prob: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    clip: np.ndarray
    phase: np.ndarray
    held: np.ndarray


def start_pieces(clip_names: Tuple[str, ...], explicit: Tuple[Tuple[str, int], ...] | None = None) -> Dict[str, int]:
    """Return the clip index of each start piece, from explicit or else from the clip names."""
    names = [str(name).lower() for name in clip_names]
    out = {}
    given = dict(explicit or ())
    for piece in START_PIECES:
        if piece in given:
            index = int(given[piece])
            if not 0 <= index < len(names):
                raise ValueError(f"xy.box.start_clips[{piece!r}] = {index} is not a clip index (0..{len(names) - 1})")
        else:
            found = [k for k, name in enumerate(names) if name in (f"xyb_{piece}", f"xy2_{piece}")]
            if len(found) != 1:
                raise ValueError(f"xy.box.start_mix needs one clip named xyb_{piece} or xy2_{piece} (or xy.box.start_clips), "
                                 f"found {[clip_names[k] for k in found]} in {tuple(clip_names)}")
            index = found[0]
        out[piece] = index
    return out


def start_table(mix: Tuple[Tuple[str, float], ...], pieces: Mapping[str, int], clip_start: np.ndarray, clip_end: np.ndarray,
                box_z: np.ndarray, root_xy: np.ndarray, home_xy: np.ndarray, task_clip: int, goal_tolerance: float) -> StartTable:
    """Build the table of the start kinds. box_z [T] and root_xy [T, 2] cover the library frames."""
    clip_start, clip_end = np.asarray(clip_start), np.asarray(clip_end)
    span = {piece: (int(clip_start[k]), int(clip_end[k])) for piece, k in pieces.items()}
    s, e = span["pick_hold"]
    rose = np.flatnonzero(box_z[s:e] > box_z[s] + START_REST_RISE_M)
    if len(rose) == 0 or rose[0] == 0:
        raise ValueError("xy.box.start_mix: the pick_hold piece's box never rests then rises (no at_box frames)")
    cs, ce = span["carry"]
    near = np.flatnonzero(np.linalg.norm(root_xy[cs:ce] - np.asarray(home_xy)[None], axis=-1) <= goal_tolerance)
    carry_last = cs + (int(near[0]) - 1 if len(near) else ce - cs - 1)
    if carry_last < cs:
        raise ValueError("xy.box.start_mix: the carry piece starts inside home's goal circle")
    ts, te = span["turn"]
    ds, _ = span["set_down"]
    k = int(task_clip)
    rows = {"home": (int(clip_start[k]), int(clip_start[k]), k, 0, False),
            "at_box": (s, s + int(rose[0]) - 1, pieces["pick_hold"], 1, False),
            "held": (e - 1, e - 1, pieces["pick_hold"], 2, True),
            "turning": (ts, te - 1, pieces["turn"], 3, True),
            "turned": (te - 1, te - 1, pieces["turn"], 4, True),
            "carry": (cs, carry_last, pieces["carry"], 4, True),
            "place": (ds, ds, pieces["set_down"], 5, True)}
    shares = dict(mix)
    prob = np.asarray([0.0] + [float(shares.get(kind, 0.0)) for kind in START_KINDS[1:]], dtype=np.float64)
    prob[0] = 1.0 - prob[1:].sum()
    columns = list(zip(*(rows[kind] for kind in START_KINDS)))
    return StartTable(prob=prob, lo=np.asarray(columns[0], dtype=np.int32), hi=np.asarray(columns[1], dtype=np.int32),
                      clip=np.asarray(columns[2], dtype=np.int32), phase=np.asarray(columns[3], dtype=np.int32),
                      held=np.asarray(columns[4], dtype=bool))


def draw_start_kinds(table: StartTable, key: jax.Array, n: int) -> Tuple[jax.Array, jax.Array]:
    kind_key, frame_key = jax.random.split(key)
    cum = np.cumsum(table.prob)
    cum[-1] = 1.0
    kind = jnp.minimum(jnp.searchsorted(jnp.asarray(cum, dtype=jnp.float32), jax.random.uniform(kind_key, (n,)), side="right"),
                       len(cum) - 1).astype(jnp.int32)
    lo, hi = jnp.asarray(table.lo)[kind], jnp.asarray(table.hi)[kind]
    frame = jnp.minimum(lo + jnp.floor(jax.random.uniform(frame_key, (n,)) * (hi - lo + 1).astype(jnp.float32)).astype(jnp.int32), hi)
    return kind, frame


@dataclasses.dataclass(frozen=True)
class XYBoxConfig:
    """Settings of the task episodes with the box, read from params["tracker"]["xy"]["box"]."""

    hold_height: float | None = None
    place_height: float | None = None
    height_weight: float = 2.0
    height_sigma: float = 0.1
    pick_speed_gain: float = 1.0
    turn_tolerance: float = 0.2
    place_offset: float = 0.3
    pick_time_s: float | None = None
    start_mix: Any = None  # {kind: share} over START_KINDS[1:]
    start_clips: Any = None  # {piece: clip index}, None = by name
    # Fall limits near the box before the pick-up, during the lift and at the put-down, None = off
    squat_tilt_max: float | None = None
    squat_torso_min_z: float = 0.3
    squat_reach_m: float = 1.0
    squat_clearance_m: float = 0.5
    # A box that lies tipped over on the floor before the pick-up ends a task episode, None = off
    knock_tilt_max: float | None = None
    knock_floor_m: float = 0.03
    knock_rest_s: float = 0.5
    flat_far: bool = False  # keep the top of the second platform at z = 0
    copy_box_endings: bool = False  # a dropped box ends a tracking episode
    s_box_pay: bool = False  # use the reward terms of motion_prior_box_reward.py
    eval_start_mix: bool = False
    pick_only: bool = False  # success is to hold the box for the waiting time

    def __post_init__(self) -> None:
        for name in ("start_mix", "start_clips"):
            value = getattr(self, name)
            if value is not None:
                cast = float if name == "start_mix" else int
                object.__setattr__(self, name, tuple((str(k), cast(v)) for k, v in dict(value).items()))
        if self.start_mix is not None:
            unknown = sorted(set(dict(self.start_mix)) - set(START_KINDS[1:]))
            if unknown:
                raise ValueError(f"xy.box.start_mix: unknown kinds {unknown} (known: {START_KINDS[1:]})")
            shares = [v for _, v in self.start_mix]
            if any(not 0.0 <= v <= 1.0 for v in shares) or sum(shares) > 1.0 + 1e-9:
                raise ValueError(f"xy.box.start_mix: shares must be in [0, 1] and sum to 1 at most, got {dict(self.start_mix)}")
        if self.start_clips is not None:
            unknown = sorted(set(dict(self.start_clips)) - set(START_PIECES))
            if unknown:
                raise ValueError(f"xy.box.start_clips: unknown pieces {unknown} (known: {START_PIECES})")
        if self.squat_tilt_max is not None and not (0.0 < self.squat_tilt_max <= np.pi and self.squat_reach_m >= 0.0 and self.squat_clearance_m >= 0.0):
            raise ValueError(f"xy.box.squat_*: squat_tilt_max in (0, pi], squat_reach_m and squat_clearance_m >= 0, got {self}")
        if self.knock_tilt_max is not None and not (0.0 < self.knock_tilt_max < np.pi and self.knock_floor_m >= 0.0 and self.knock_rest_s > 0.0):
            raise ValueError(f"xy.box.knock_*: knock_tilt_max in (0, pi), knock_floor_m >= 0, knock_rest_s > 0, got {self}")


class XYBoxMixin(XYMixin):
    """Add the box task: approach, lift, wait, turn, carry to the start platform and put down."""

    _wait_phase = 2

    def __init__(self, config: Any, mj_model: Any, num_envs: int, *args: Any, **kwargs: Any):
        super().__init__(config, mj_model, num_envs, *args, **kwargs)
        params = dict(motion_command_params(config).get(TRACKER_PARAMS_KEY) or {})
        self.xy_box = XYBoxConfig(**dict(dict(params.get("xy") or {}).get("box") or {}))
        k = int(self.xy.task_clip)
        start, end = int(self.library.clip_start[k]), int(self.library.clip_end[k])
        root = np.asarray(self.library.frames.body_pos_w)[start:end, self.command_spec.root_body]
        pick = len(root) - 1 if self.xy_box.pick_time_s is None else int(round(float(self.xy_box.pick_time_s) * float(self.library.fps)))
        if not 0 <= pick < len(root):
            raise ValueError(f"xy.box.pick_time_s {self.xy_box.pick_time_s} is outside the task clip ({len(root)} frames)")
        self._pick_xy = jnp.asarray(root[pick, :2], dtype=jnp.float32)
        box = np.asarray(self.box_frames.pos)
        hold = self.xy_box.hold_height
        if hold is None:
            hold = float(np.percentile(box[:, 2], 95))
        self._hold_height = float(hold)
        self._place_height = float(self.xy_box.place_height) if self.xy_box.place_height is not None else float(np.asarray(self.clip_half)[k, 2])
        home = np.asarray(self._home_xy)
        self._place_target = jnp.asarray([home[0] - self.xy_box.place_offset, home[1], 0.0], dtype=jnp.float32)
        self.termination_causes = tuple(self.termination_causes) + ("xy_dropped",)
        self.eval_causes = tuple(self.eval_causes) + ("xy_dropped",)
        if self.xy_box.flat_far:
            # SceneMixin._reset reads this flag
            self.realism_flat_far = True
        self._knock_steps = None
        if self.xy_box.knock_tilt_max is not None:
            if getattr(self, "scene_realism", None) is not None and not self.realism_flat_far:
                raise ValueError("xy.box.knock_tilt_max reads the box's lowest point against z 0: W's realism scene needs xy.box.flat_far")
            self._knock_steps = max(1, int(round(float(self.xy_box.knock_rest_s) / float(self.dt))))
            self.termination_causes = tuple(self.termination_causes) + (KNOCKED,)
            self.eval_causes = tuple(self.eval_causes) + (KNOCKED,)
        self._copy_box_endings = bool(self.xy_box.copy_box_endings)
        if self._copy_box_endings:
            self.termination_causes = tuple(self.termination_causes) + (COPY_BOX_DOWN,)
            self.eval_causes = tuple(self.eval_causes) + (COPY_BOX_DOWN,)
        if self.box.dead_starts:
            self._apply_dead_starts(self.reference_copy_down(), "xy_copy_box_down")
        self._s_box_pay = bool(self.xy_box.s_box_pay)
        if self._s_box_pay:
            names = list(self.dof_names)
            self._stand_dofs = jnp.asarray([names.index(f"{side}_{joint}_joint") for side in ("left", "right")
                                            for joint in ("hip_pitch", "knee")], dtype=jnp.int32)
        self._box_start_z = float(box[start, 2])
        groups = dict(self.scene_groups)
        self._hands = jnp.asarray(groups["hands"] if "hands" in groups else np.arange(len(np.asarray(self.command_spec.tracked))), dtype=jnp.int32)
        self._start_table = None
        if self.xy_box.start_mix is not None and (not self.is_evaluating or self.xy_box.eval_start_mix):
            pieces = start_pieces(tuple(self.library.clip_names), self.xy_box.start_clips)
            body = np.asarray(self.library.frames.body_pos_w)[:, self.command_spec.root_body]
            self._start_table = start_table(self.xy_box.start_mix, pieces, np.asarray(self.library.clip_start), np.asarray(self.library.clip_end),
                                            box[:, 2], body[:, :2], np.asarray(self._home_xy), k, float(self.xy.goal_tolerance))

    def reference_copy_down(self) -> np.ndarray:
        """Mark the library frames [T] where the reference box itself ends a tracking episode."""
        from forget_me_not.environments.jax.tracking import box as box_module
        from forget_me_not.environments.jax.tracking import box_contact as bx_module

        ref = bx_module.reference_box(self)
        if not self.xy_box.copy_box_endings:
            return np.zeros(len(ref["low"]), dtype=bool)
        had = ref["picked"] | ref["up"]
        out_of_hands = ((ref["low"] <= box_module.FLOOR_Z + box_module.DROP_FLOOR_M) | (ref["palm_dist"] > box_module.DROP_CENTRE_M)
                        | (ref["tilt"] > box_module.DROP_TILT_RAD - ref["tilt_margin"]))
        dead = had & ref["up"] & out_of_hands
        if self.xy_box.knock_tilt_max is not None:
            dead = dead | (~ref["picked"] & (ref["tilt"] > float(self.xy_box.knock_tilt_max) - ref["tilt_margin"])
                           & (ref["low"] <= box_module.FLOOR_Z + float(self.xy_box.knock_floor_m)))
        return dead

    def _set_down_rows(self, internal_state: Dict[str, Any]) -> jax.Array:
        return ~internal_state[TASK_KEY]

    def _bx_rows(self, internal_state: Dict[str, Any]) -> jax.Array:
        return ~internal_state[TASK_KEY]

    def _start_kinds(self, key: jax.Array) -> Tuple[jax.Array, jax.Array]:
        return draw_start_kinds(self._start_table, jax.random.fold_in(key, 0x57A7), self.num_envs)

    def _task_starts(self, key: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        if self._start_table is None:
            return super()._task_starts(key)
        kind, frame = self._start_kinds(key)
        return frame, jnp.asarray(self._start_table.clip)[kind], jnp.asarray(self._start_table.phase)[kind]

    def _home_tries(self, internal_state: Dict[str, Any]) -> jax.Array | None:
        if self._start_table is None:
            return None
        return internal_state[START_KIND_KEY] == 0

    def extra_log_names(self) -> Tuple[str, ...]:
        return (*super().extra_log_names(), "x/task_picked", COPY_BOX_LOG, *TASK_BOX_LOGS,
                *(START_LOGS if getattr(self, "_start_table", None) is not None else ()),
                *(COPY_BOX_SUCCESS_LOG.format(piece) for piece in self._pieces),
                *(motion_prior_box_reward.LOG_NAMES if getattr(self, "_s_box_pay", False) else ()))

    def scene_metric_names(self) -> Tuple[str, ...]:
        return (*super().scene_metric_names(), COPY_BOX_LOG, *(motion_prior_box_reward.LOG_NAMES if getattr(self, "_s_box_pay", False) else ()))

    def initial_internal_state(self, dr_key: jax.Array) -> Dict[str, Any]:
        state = super().initial_internal_state(dr_key)
        state.update(self._task_box_start())
        state[COPY_START_UP_KEY] = jnp.zeros((self.num_envs,), dtype=bool)
        if getattr(self, "_start_table", None) is not None:
            state[START_KIND_KEY] = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        if getattr(self, "_s_box_pay", False):
            state.update(motion_prior_box_reward.initial_state(self.num_envs))
        return state

    def _task_box_start(self) -> Dict[str, jax.Array]:
        """Return the start values of the per-episode records of the task with the box."""
        n = self.num_envs
        out = {TASK_BOX_DIST_KEY: jnp.zeros((n,)), TASK_HAND_KEY: jnp.full((n,), TASK_HAND_START), TASK_LIFT_KEY: jnp.zeros((n,)),
               TASK_REACH_KEY: jnp.zeros((n,), dtype=jnp.int32)}
        if getattr(self, "_knock_steps", None) is not None:
            out[KNOCK_KEY] = jnp.zeros((n,), dtype=jnp.int32)
        out[COPY_BOX_OK_KEY] = jnp.zeros((n,), dtype=bool)
        out[COPY_LOST_KEY] = jnp.zeros((n,), dtype=bool)
        return out

    def _copy_box_state(self, view: Any, internal_state: Dict[str, Any], picked: jax.Array, placed: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Return box_ok (the box is where the reference has it) and copy_down (the box is lost)."""
        from forget_me_not.environments.jax.tracking import box as box_module

        up_axis = self.box.axes[2]
        mat = rotations.quaternion_to_matrix(view.box_quat)
        low = box_module._lowest_point(view.box_pos, mat, view.box_half)
        tilt = box_module._tilt(mat, up_axis)
        ref_low = box_module._lowest_point(view.ref_box_pos, rotations.quaternion_to_matrix(view.ref_box_quat), view.box_half)
        reference_up = ref_low > box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M
        in_hands = rotations.norm(view.box_pos - jnp.mean(view.palm_pos, axis=1)) <= box_module.DROP_CENTRE_M
        up = low >= box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M
        let_go = jnp.all(view.palm_clearance >= box_module.PLACE_PALM_OFF_M, axis=-1)
        resting = (jnp.abs(low - box_module.FLOOR_Z) <= box_module.PLACE_FLOOR_M) & (tilt < box_module.PLACE_TILT_RAD) & let_go
        box_ok = jnp.where(reference_up, up & in_hands, resting)
        had = picked | internal_state[COPY_START_UP_KEY]
        out_of_hands = (low <= box_module.FLOOR_Z + box_module.DROP_FLOOR_M) | ~in_hands | (tilt > box_module.DROP_TILT_RAD)
        if getattr(self, "_set_down", None) is not None:
            # A box put down where the reference puts it down still counts as in the hands
            out_of_hands = out_of_hands & ~self._set_down_ok(view, internal_state, low, tilt)
        copy_down = (had & ~placed & reference_up & out_of_hands) | (view.box_pos[:, 2] < BOX_PIT_Z)
        return box_ok, copy_down

    def _extra_metrics(self, view: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        out = dict(super()._extra_metrics(view, internal_state))
        out[COPY_BOX_LOG] = masked_world_mean(100.0 * rotations.norm(view.ref_box_pos - view.box_pos), ~internal_state[TASK_KEY])
        if getattr(self, "_s_box_pay", False):
            terms = self._xy_step["spay"] if self._xy_step is not None and "spay" in self._xy_step else None
            task = internal_state[TASK_KEY]
            for name in motion_prior_box_reward.LOG_NAMES:
                term = name[len("xy/spay_"):]
                value = jnp.zeros((self.num_envs,)) if terms is None else terms[term] / float(self.dt)
                out[name] = masked_world_mean(value, task)
        return out

    def _reset(self, mjx_model: Any, data: Any, internal_state: Dict[str, Any], key: jax.Array):
        mjx_model, data, internal_state = super()._reset(mjx_model, data, internal_state, key)
        task = internal_state[TASK_KEY]
        start = self._task_start
        pos = jnp.broadcast_to(self.box_frames.pos[start], (self.num_envs, 3))
        quat = jnp.broadcast_to(self.box_frames.quat[start][jnp.array([3, 0, 1, 2])], (self.num_envs, 4))
        qpos, qvel = data.qpos, data.qvel
        held = None
        if self._start_table is not None:
            qpos, pos, quat, kind, held = self._mixed_start_box(qpos, pos, quat, internal_state, key)
        qpos = qpos.at[:, self.box_qpos : self.box_qpos + 3].set(jnp.where(task[:, None], pos, qpos[:, self.box_qpos : self.box_qpos + 3]))
        qpos = qpos.at[:, self.box_qpos + 3 : self.box_qpos + 7].set(jnp.where(task[:, None], quat, qpos[:, self.box_qpos + 3 : self.box_qpos + 7]))
        qvel = qvel.at[:, self.box_qvel : self.box_qvel + 6].set(jnp.where(task[:, None], 0.0, qvel[:, self.box_qvel : self.box_qvel + 6]))
        data = self._kinematics(mjx_model, data.replace(qpos=qpos, qvel=qvel))
        from forget_me_not.environments.jax.tracking.box import FULL_KEY, PICKED_KEY

        internal_state = dict(internal_state)
        internal_state[PICKED_KEY] = internal_state[PICKED_KEY] & ~task
        internal_state[FULL_KEY] = internal_state[FULL_KEY] | task
        if held is not None:
            # A start with the box held counts as picked and is left out of the pick-up statistics
            internal_state[PICKED_KEY] = jnp.where(task, held, internal_state[PICKED_KEY])
            internal_state[FULL_KEY] = jnp.where(task, ~held, internal_state[FULL_KEY])
            internal_state[START_KIND_KEY] = jnp.where(task, kind, 0).astype(jnp.int32)
        internal_state.update(self._task_box_start())
        from forget_me_not.environments.jax.tracking import box as box_module

        box_quat = data.qpos[:, self.box_qpos + 3 : self.box_qpos + 7][:, jnp.array([1, 2, 3, 0])]
        low = box_module._lowest_point(data.qpos[:, self.box_qpos : self.box_qpos + 3], rotations.quaternion_to_matrix(box_quat),
                                       internal_state[box_module.HALF_KEY])
        internal_state[COPY_START_UP_KEY] = low > box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M
        if getattr(self, "_s_box_pay", False):
            internal_state.update(motion_prior_box_reward.initial_state(self.num_envs))
            internal_state[motion_prior_box_reward.REST_KEY] = motion_prior_box_reward.rest_pose(data.qpos[:, self.box_qpos : self.box_qpos + 3],
                                                                 rotations.quaternion_to_matrix(box_quat), self.box.axes)
        return mjx_model, data, internal_state

    def task_inputs(self, view: Any, internal_state: Dict[str, Any]) -> jax.Array:
        """Return the place target in the heading frame, the picked and placed flags and phase."""
        from forget_me_not.environments.jax.tracking.box import PICKED_KEY, PLACED_KEY

        task = internal_state[TASK_KEY].astype(jnp.float32)[:, None]
        goal = jnp.broadcast_to(self._place_target.at[2].set(self._place_height), view.root_pos.shape)
        target_b = rotations.quat_rotate_inverse(rotations.yaw_quat(view.root_quat), goal - view.root_pos)
        flags = jnp.stack([internal_state[PICKED_KEY], internal_state[PLACED_KEY]], axis=-1).astype(jnp.float32)
        phase = jax.nn.one_hot(internal_state[PHASE_KEY], len(BOX_PHASES))
        return task * jnp.concatenate([TASK_TARGET_SCALE * target_b, flags, phase], axis=-1)

    def _extra_observation_term(self, name: str, term_cfg: Any, params: Dict[str, Any]):
        if str(term_cfg.func) == f"{OBS_MODULE}:{TASK_INPUTS_TERM}":
            return self.task_inputs
        return super()._extra_observation_term(name, term_cfg, params)

    def _mixed_start_box(self, qpos: jax.Array, pos: jax.Array, quat: jax.Array, internal_state: Dict[str, Any], key: jax.Array):
        """Place the box for the drawn start kind. quat goes in and comes out in wxyz order."""
        from forget_me_not.environments.jax.tracking import box as box_module

        table = self._start_table
        kind, frame = self._start_kinds(key)
        clip = jnp.asarray(table.clip)[kind]
        held = jnp.asarray(table.held)[kind]
        half = internal_state[box_module.HALF_KEY]
        box_pos, box_quat, _, _, _, _ = self._episode_box(frame, half, clip)  # quat xyzw
        ref = command_module.reference(self.command_spec, frame)
        root_pos = qpos[:, self.root_pos_slice]
        root_quat = qpos[:, self.root_quat_slice][:, jnp.array([1, 2, 3, 0])]
        noise_quat = rotations.quat_mul(root_quat, rotations.quat_conjugate(ref.root_quat))
        hold = held[:, None]
        box_pos = jnp.where(hold, root_pos + rotations.quat_apply(noise_quat, box_pos - ref.root_pos), box_pos)
        box_quat = jnp.where(hold, rotations.quat_mul(noise_quat, box_quat), box_quat)
        if self.box.seat_reset:
            low = box_module._lowest_point(box_pos, rotations.quaternion_to_matrix(box_quat), half)
            box_pos = box_pos.at[:, 2].add(jnp.maximum(box_module.FLOOR_Z - low, 0.0))
        mixed = (internal_state[TASK_KEY] & (kind > 0))[:, None]
        upper = jnp.asarray(self.upper_qpos_addrs)
        qpos = qpos.at[:, upper].set(jnp.where(mixed & hold, ref.joint_pos[:, jnp.asarray(self.upper_dof_index)], qpos[:, upper]))
        pos = jnp.where(mixed, box_pos, pos)
        quat = jnp.where(mixed, box_quat[:, jnp.array([3, 0, 1, 2])], quat)
        return qpos, pos, quat, kind, held

    def _episode_end(self, internal_state: Dict[str, Any], done: jax.Array, terminated: jax.Array, truncated: jax.Array,
                     causes: Dict[str, jax.Array]) -> Dict[str, Any]:
        from forget_me_not.environments.jax.tracking.box import PICKED_KEY

        internal_state = dict(super()._episode_end(internal_state, done, terminated, truncated, causes))
        copied = done & ~internal_state[TASK_KEY]
        clip = internal_state[command_module.CLIP_KEY]
        with_box = (truncated & causes["clip_end"] & internal_state[COPY_BOX_OK_KEY]).astype(jnp.float32)
        for k, piece in enumerate(self._pieces):
            key = f"{LOG_KEYS_PREFIX}{COPY_BOX_SUCCESS_LOG.format(piece)}"
            internal_state[key] = ended_ema(internal_state[key], with_box, copied & (clip == k))
        ended = done & internal_state[TASK_KEY]
        home = self._home_tries(internal_state)
        if home is not None:
            kind = internal_state[START_KIND_KEY]
            held = jnp.asarray(self._start_table.held)[kind].astype(jnp.float32)
            success = (truncated & causes.get("xy_success", jnp.zeros_like(done))).astype(jnp.float32)
            for name, value, ends in (("xy/task_start_held", held, ended), ("xy/task_success_mixed", success, ended & ~home)):
                internal_state[f"{LOG_KEYS_PREFIX}{name}"] = ended_ema(internal_state[f"{LOG_KEYS_PREFIX}{name}"], value, ends)
            ended = ended & home
        finished = jnp.sum(ended).astype(jnp.float32)
        weight = jnp.minimum(finished / SUCCESS_EPISODES, 1.0)
        mean = jnp.sum(jnp.where(ended, internal_state[PICKED_KEY].astype(jnp.float32), 0.0)) / jnp.maximum(finished, 1.0)
        old = internal_state[f"{LOG_KEYS_PREFIX}x/task_picked"]
        internal_state[f"{LOG_KEYS_PREFIX}x/task_picked"] = jnp.where(finished > 0, old * (1 - weight) + weight * mean, old)
        reach = internal_state[TASK_REACH_KEY]
        for name, value, ends in (("xy/task_box_dist_end_m", internal_state[TASK_BOX_DIST_KEY], ended),
                                  ("xy/task_hand_box_min_m", internal_state[TASK_HAND_KEY], ended),
                                  ("xy/task_box_lift_max_m", internal_state[TASK_LIFT_KEY], ended),
                                  ("xy/task_time_to_box_s", reach.astype(jnp.float32) * float(self.dt), ended & (reach > 0))):
            internal_state[f"{LOG_KEYS_PREFIX}{name}"] = ended_ema(internal_state[f"{LOG_KEYS_PREFIX}{name}"], value, ends)
        return internal_state

    def _pre_terminations(self, view: Any, internal_state: Dict[str, Any], data: Any):
        task = internal_state[TASK_KEY][:, None]
        target = jnp.broadcast_to(self._place_target, view.target_pos.shape)
        view = dataclasses.replace(view, target_pos=jnp.where(task, target.at[:, 2].set(view.target_pos[:, 2]), view.target_pos))
        return super()._pre_terminations(view, internal_state, data)

    def _task_step(self, view: Any, internal_state: Dict[str, Any]) -> Dict[str, Any]:
        from forget_me_not.environments.jax.tracking.box import DROPPED_KEY, PICKED_KEY, PLACED_KEY

        cfg, bcfg = self.xy, self.xy_box
        task = internal_state[TASK_KEY]
        phase = internal_state[PHASE_KEY]
        xy = view.root_pos[:, :2]
        yaw = _yaw(view.root_quat)
        picked, placed, dropped = internal_state[PICKED_KEY], internal_state[PLACED_KEY], internal_state[DROPPED_KEY]
        pick_distance = rotations.norm(self._pick_xy[None] - xy)
        home_distance = rotations.norm(self._home_xy[None] - xy)
        heading_home = jnp.pi
        wait = internal_state[WAIT_COUNT_KEY] + (phase == 2).astype(jnp.int32)
        home = internal_state[HOME_COUNT_KEY] + ((phase == 5) & placed).astype(jnp.int32)
        turned = jnp.abs(_wrap(heading_home - yaw)) < bcfg.turn_tolerance
        phase = jnp.where((phase == 0) & (pick_distance < cfg.goal_tolerance), 1, phase)
        phase = jnp.where((phase <= 1) & picked, 2, phase)
        phase = jnp.where((phase == 2) & (wait >= internal_state[WAIT_TARGET_KEY]), 3, phase)
        phase = jnp.where((phase == 3) & turned, 4, phase)
        phase = jnp.where((phase == 4) & (home_distance < cfg.goal_tolerance), 5, phase)
        heading = jnp.where(phase >= 3, heading_home, 0.0)
        goal = jnp.where((phase <= 1)[:, None], self._pick_xy[None], self._home_xy[None])
        delta = goal - xy
        bearing = jnp.arctan2(delta[:, 1], delta[:, 0])
        distance = rotations.norm(delta)
        speed = jnp.where(phase == 0, jnp.minimum(cfg.max_speed, bcfg.pick_speed_gain * distance), jnp.where(phase == 4, cfg.max_speed, 0.0))
        vx, vy = speed * jnp.cos(bearing - yaw), speed * jnp.sin(bearing - yaw)
        wz = jnp.clip(cfg.heading_gain * _wrap(heading - yaw), -cfg.max_yaw, cfg.max_yaw)
        command = jnp.stack([vx, vy, wz], axis=-1)
        reward = self._velocity_pay(view, command, yaw)
        spay = None
        if getattr(self, "_s_box_pay", False):
            from forget_me_not.environments.jax.tracking.box import PICK_STEP_KEY

            stand_err = view.dof_pos[:, self._stand_dofs] - view.default_dof_pos[:, self._stand_dofs]
            inputs = {"task": task, "phase": jnp.where(task, phase, 0), "picked": picked, "placed": placed,
                      "pick_step": internal_state[PICK_STEP_KEY], "episode_length": internal_state["episode_length"],
                      "box_pos": view.box_pos, "box_mat": rotations.quaternion_to_matrix(view.box_quat), "half": view.box_half,
                      "box_lin_vel": view.box_lin_vel, "palm_pos": view.palm_pos, "palm_gap": view.palm_gap,
                      "palm_inside": view.palm_inside, "palm_clearance": view.palm_clearance, "root_pos": view.root_pos,
                      "yaw": yaw, "yaw_rate": view.root_ang_vel[:, 2], "stand_err_sq": jnp.sum(stand_err * stand_err, axis=-1),
                      "place_target": jnp.broadcast_to(self._place_target, view.box_pos.shape), "velocity_pay": reward}
            state_in = {key: internal_state[key] for key in motion_prior_box_reward.STATE_KEYS}
            reward, spay_terms, spay_state = motion_prior_box_reward.s_box_pay(inputs, state_in, tuple(self.box.axes), float(self.dt))
            spay = (spay_terms, spay_state)
        else:
            target = jnp.where(phase == 5, self._place_height, self._hold_height)
            height = jnp.exp(-jnp.square(view.box_pos[:, 2] - target) / (bcfg.height_sigma ** 2))
            reward = reward + jnp.where(phase >= 1, bcfg.height_weight * height * float(self.dt), 0.0)
        squat = None
        if bcfg.squat_tilt_max is not None:
            near_box = ~picked & (rotations.norm(view.box_pos[:, :2] - xy) <= bcfg.squat_reach_m)
            rising = picked & ~placed & (view.box_pos[:, 2] - self._box_start_z < bcfg.squat_clearance_m)
            squat = (near_box | rising | (phase == 5) | placed, float(bcfg.squat_tilt_max), float(bcfg.squat_torso_min_z))
        # The turn starts opposite to the new heading, so it has no heading check
        fallen, off_count = self._falls(view, internal_state, yaw, heading, heading_free=phase == 3, squat=squat)
        lost = dropped | (view.box_pos[:, 2] < -0.3)
        fall = task & fallen
        success = task & (phase == 5) & placed & (home >= int(round(cfg.home_hold_s / float(self.dt))))
        if bcfg.pick_only:
            success = task & (phase >= 3) & picked & ~dropped
        knock_limit = getattr(self, "_knock_steps", None)
        knock_steps = None
        if knock_limit is not None:
            from forget_me_not.environments.jax.tracking import box as box_module

            box_mat = rotations.quaternion_to_matrix(view.box_quat)
            box_low = box_module._lowest_point(view.box_pos, box_mat, view.box_half)
            rows = jnp.ones_like(task) if getattr(self, "_copy_box_endings", False) else task
            tipped = (rows & ~picked & (box_module._tilt(box_mat, self.box.axes[2]) > float(bcfg.knock_tilt_max))
                      & (box_low <= box_module.FLOOR_Z + float(bcfg.knock_floor_m)))
            knock_steps = jnp.where(tipped, internal_state[KNOCK_KEY] + 1, 0).astype(jnp.int32)
        copy_box = self._copy_box_state(view, internal_state, picked, placed) if getattr(view, "palm_clearance", None) is not None else None
        internal_state = dict(internal_state)
        internal_state.update({PHASE_KEY: jnp.where(task, phase, 0), WAIT_COUNT_KEY: wait, HOME_COUNT_KEY: home, OFF_AXIS_KEY: off_count,
                               COMMAND_KEY: jnp.where(task[:, None], command, 0.0),
                               RETURN_KEY: internal_state[RETURN_KEY] + jnp.where(task, reward, 0.0)})
        if copy_box is not None:
            lost = internal_state[COPY_LOST_KEY] | copy_box[1]
            internal_state[COPY_LOST_KEY] = lost
            internal_state[COPY_BOX_OK_KEY] = copy_box[0] & ~lost
        self._xy_step = {"task": task, "reward": reward, "fall": fall, "success": success, "dropped": task & lost & ~fallen}
        if spay is not None:
            internal_state.update(spay[1])
            self._xy_step["spay"] = {**spay[0], "total": jnp.where(task, reward, 0.0)}
        if knock_steps is not None:
            internal_state[KNOCK_KEY] = knock_steps
            self._xy_step["knocked"] = task & (knock_steps >= knock_limit) & ~fallen & ~lost
        if getattr(self, "_copy_box_endings", False):
            knocked_copy = (knock_steps >= knock_limit) if knock_steps is not None else jnp.zeros_like(task)
            self._xy_step["copy_box_down"] = ~task & (copy_box[1] | knocked_copy)
        hand = jnp.min(rotations.norm(view.robot_body_pos[:, self._hands] - view.box_pos[:, None]), axis=-1)
        lift = view.box_pos[:, 2] - self._box_start_z
        dist = rotations.norm(view.box_pos[:, :2] - xy)
        old_hand, old_lift, old_dist = internal_state[TASK_HAND_KEY], internal_state[TASK_LIFT_KEY], internal_state[TASK_BOX_DIST_KEY]
        reach = internal_state[TASK_REACH_KEY]
        internal_state[TASK_HAND_KEY] = jnp.where(jnp.isfinite(hand), jnp.minimum(old_hand, hand), old_hand)
        internal_state[TASK_LIFT_KEY] = jnp.where(jnp.isfinite(lift), jnp.maximum(old_lift, lift), old_lift)
        internal_state[TASK_BOX_DIST_KEY] = jnp.where(jnp.isfinite(dist), dist, old_dist)
        internal_state[TASK_REACH_KEY] = jnp.where((reach == 0) & (phase >= 1), internal_state["episode_length"], reach).astype(jnp.int32)
        return internal_state

    def _extra_terminations(self, view: Any, internal_state: Dict[str, Any], data: Any) -> Dict[str, jax.Array]:
        out = dict(super()._extra_terminations(view, internal_state, data))
        out["xy_dropped"] = self._xy_step["dropped"] if self._xy_step is not None else jnp.zeros((self.num_envs,), dtype=bool)
        if getattr(self, "_knock_steps", None) is not None:
            out[KNOCKED] = self._xy_step["knocked"] if self._xy_step is not None else jnp.zeros((self.num_envs,), dtype=bool)
        if getattr(self, "_copy_box_endings", False):
            out[COPY_BOX_DOWN] = self._xy_step["copy_box_down"] if self._xy_step is not None else jnp.zeros((self.num_envs,), dtype=bool)
        return out

    def check_terminations(self, view: Any, internal_state: Dict[str, Any], data: Any = None):
        reset, timeout, causes = super().check_terminations(view, internal_state, data)
        if self._xy_step is None:
            return reset, timeout, causes
        task = self._xy_step["task"]
        causes["xy_dropped"] = self._xy_step["dropped"]
        ended = self._xy_step["dropped"]
        if "knocked" in self._xy_step:
            # XYMixin.check_terminations cleared this cause in the task rows
            causes[KNOCKED] = self._xy_step["knocked"]
            ended = ended | self._xy_step["knocked"]
        return jnp.where(task, reset | ended, reset), timeout, causes


def _xy_box_class():
    from forget_me_not.environments.jax.tracking.box import BoxTrackingEnvJax

    class XYBoxTrackingEnvJax(XYBoxMixin, BoxTrackingEnvJax):
        """Motion tracking with task episodes that carry the box back to the start platform."""

    return XYBoxTrackingEnvJax


XYBoxTrackingEnvJax = _xy_box_class()
