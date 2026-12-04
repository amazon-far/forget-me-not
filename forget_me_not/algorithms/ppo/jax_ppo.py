import functools
import math
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from forget_me_not.algorithms.modules.memory import AUX_STATIONARY_SPEED
from forget_me_not.algorithms.ppo import speed_switches
from forget_me_not.algorithms.ppo.jax_network import JaxNetwork, JaxOptions


def clipped_surrogate(advantages, ratio, clip_param, clip_param_outer):
    clipped = jnp.clip(ratio, 1 - clip_param, 1 + clip_param)
    outer = ratio if clip_param_outer is None else jnp.clip(ratio, 1 - clip_param_outer, 1 + clip_param_outer)
    loss = jnp.maximum(-advantages * outer, -advantages * clipped)
    return loss, jnp.mean((ratio != clipped).astype(loss.dtype)), jnp.mean((ratio != outer).astype(loss.dtype))


def aux_terrain_losses(prediction, target, front, behind):
    error = jnp.square(prediction - target)
    return jnp.mean(error), jnp.mean(error[:, front]), jnp.mean(error[:, behind])


CLIP_LOG_PREFIX = "clip_odom_"
POSE_SCALE_M = 4.0


def pose_head_errors(prediction, target):
    """Return the position error (m) and the heading error (deg) of the pose head, each [B]."""
    prediction = prediction.astype(jnp.float32)
    target = target.astype(jnp.float32)
    xy = POSE_SCALE_M * jnp.sqrt(jnp.sum((prediction[:, :2] - target[:, :2]) ** 2, axis=-1))
    sin_p, cos_p, sin_t, cos_t = prediction[:, 3], prediction[:, 4], target[:, 3], target[:, 4]
    yaw = jnp.degrees(jnp.abs(jnp.arctan2(sin_p * cos_t - cos_p * sin_t, cos_p * cos_t + sin_p * sin_t)))
    return xy, yaw


def aux_moving_loss(prediction, target):
    return jnp.mean(jnp.square(prediction - target))


AUX_CRITIC_METRIC = "aux_critic"


AUX_TOUCH_METRIC = "aux_touch"
AUX_TOUCH_FLAGS_KEY = "aux_touch_flags"
AUX_TOUCH_LABEL_KEY = "aux_touch_label"
AUX_TOUCH_MASK_KEY = "aux_touch_mask"


def aux_touch_labels(flags, dones, window):
    """Return the label [T, N, G] and the mask [T, N] of a collision within window steps."""
    steps = flags.shape[0]
    flags = flags.astype(jnp.float32)
    dones = dones.astype(bool)

    def back(carry, inputs):
        distance, seen, end_flags = carry
        done, flag = inputs
        distance = jnp.where(done, 0, distance + 1)
        end_flags = jnp.where(done[:, None], flag, end_flags)
        seen = seen | done
        return (distance, seen, end_flags), (distance, seen, end_flags)

    start = (jnp.zeros(dones.shape[1:], dtype=jnp.int32), jnp.zeros(dones.shape[1:], dtype=bool), jnp.zeros(flags.shape[1:], dtype=jnp.float32))
    _, (distance, seen, end_flags) = jax.lax.scan(back, start, (dones, flags), reverse=True)
    near = seen & (distance <= window - 1)
    label = jnp.where(near[..., None], end_flags, 0.0)
    inside = (jnp.arange(steps) + window - 1 <= steps - 1)[:, None]
    mask = (seen | inside).astype(jnp.float32)
    return label, mask


def aux_touch_loss(logits, label, mask, pos_weight):
    logits = logits.astype(jnp.float32)
    label = label.astype(jnp.float32)
    keep = mask.astype(jnp.float32)[:, None]
    per = -(pos_weight * label * jax.nn.log_sigmoid(logits) + (1.0 - label) * jax.nn.log_sigmoid(-logits))
    rows = jnp.maximum(jnp.sum(keep), 1.0)
    loss = jnp.sum(per * keep) / (rows * logits.shape[-1])
    # Loss of the best constant prediction per group
    rate = jnp.clip(jnp.sum(label * keep, axis=0) / rows, 1e-6, 1.0 - 1e-6)
    best = pos_weight * rate / (pos_weight * rate + 1.0 - rate)
    base = -(pos_weight * rate * jnp.log(best) + (1.0 - rate) * jnp.log(1.0 - best))
    return loss, jnp.mean(base) - loss


def aux_critic_losses(prediction, target, widths, keep=None):
    error = jnp.square(prediction.astype(jnp.float32) - target.astype(jnp.float32))
    if keep is None:
        per_column = jnp.mean(error, axis=0)
    else:
        weights = keep.astype(jnp.float32)
        per_column = jnp.sum(error * weights[:, None], axis=0) / jnp.maximum(jnp.sum(weights), 1.0)
    starts = [sum(widths[:index]) for index in range(len(widths))]
    return jnp.mean(per_column), tuple(jnp.mean(per_column[start : start + int(width)]) for start, width in zip(starts, widths))


def aux_stationary_target(critic_obs, target):
    forward = critic_obs[:, target.column] / target.scale
    lateral = critic_obs[:, target.column + 1] / target.lateral_scale
    return (jnp.square(forward) + jnp.square(lateral) < AUX_STATIONARY_SPEED**2).astype(critic_obs.dtype)


def aux_stationary_loss(logits, standing):
    return jnp.mean(optax.sigmoid_binary_cross_entropy(logits, standing))


def aux_odometry_target(critic_obs, target):
    """Return the target of the linear velocity head: forward [rows] or planar [rows, 2], in m/s."""
    forward = critic_obs[:, target.column] / target.scale
    if not target.lateral_scale:
        return forward
    return jnp.stack((forward, critic_obs[:, target.column + 1] / target.lateral_scale), axis=-1)


def aux_odometry_loss(prediction, target):
    squares = jnp.square(prediction - target)
    return jnp.mean(squares) if squares.ndim == 1 else jnp.mean(jnp.sum(squares, axis=-1))


def odometry_closure_loss(error, dones, dt):
    """Return the mean square of the position error that velocity errors sum to in each episode."""
    if not speed_switches.on("HOLOSOMA_CLOSURE_ASSOCIATIVE"):
        return _odometry_closure_loss_sequential(error, dones, dt)
    # Compute e_t = keep_(t-1) e_(t-1) + dt error_t for all steps with an associative scan.
    keep = (~dones).astype(error.dtype)
    previous_keep = jnp.concatenate((jnp.zeros_like(keep[:1]), keep[:-1]), axis=0)
    if error.ndim == 3:
        previous_keep = previous_keep[..., None]
    increment = dt * error

    def combine(earlier, later):
        keep_earlier, sum_earlier = earlier
        keep_later, sum_later = later
        return keep_earlier * keep_later, keep_later * sum_earlier + sum_later

    _, accumulated = jax.lax.associative_scan(combine, (jnp.broadcast_to(previous_keep, increment.shape), increment), axis=0)
    squares = jnp.square(accumulated)
    return jnp.mean(squares) if error.ndim == 2 else jnp.mean(jnp.sum(squares, axis=-1))


def _odometry_closure_loss_sequential(error, dones, dt):
    def step(accumulated, inputs):
        increment, done = inputs
        accumulated = accumulated + dt * increment
        keep = (~done).astype(accumulated.dtype)
        return accumulated * (keep if accumulated.ndim == 1 else keep[:, None]), accumulated

    _, accumulated = jax.lax.scan(step, jnp.zeros(error.shape[1:], dtype=error.dtype), (error, dones))
    squares = jnp.square(accumulated)
    return jnp.mean(squares) if error.ndim == 2 else jnp.mean(jnp.sum(squares, axis=-1))


NOISE_STD_BOUNDS = ("clamp", "project")


def clamp_log_std(log_std, low, high):
    if low is not None:
        log_std = jnp.maximum(log_std, low)
    if high is not None:
        log_std = jnp.minimum(log_std, high)
    return log_std


@functools.partial(jax.custom_jvp, nondiff_argnums=(1, 2))
def clamp_log_std_passing_gradient(log_std, low, high):
    return clamp_log_std(log_std, low, high)


@clamp_log_std_passing_gradient.defjvp
def _clamp_log_std_passing_gradient_jvp(low, high, primals, tangents):
    (log_std,), (tangent,) = primals, tangents
    return clamp_log_std(log_std, low, high), tangent


def teacher_loss(mean, teacher_action):
    return jnp.mean(jnp.sum(jnp.square(mean - teacher_action), axis=-1))


TEACHER_ACTION_KEY = "teacher_action"  # [steps, envs, actions]
MIRROR_HIDDEN_KEY = "mirror_initial_hidden"  # [1, envs, state]
CRITIC_HIDDEN_KEY = "critic_initial_hidden"  # [1, envs, critic state]
CRITIC_MIRROR_HIDDEN_KEY = "critic_mirror_initial_hidden"  # [1, envs, critic state]
LT_TARGET_MIRROR_SIGNS = (1.0, -1.0, -1.0, 1.0, -1.0, -1.0)
LT_ESTIMATE_MIRROR_SIGNS = (1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
MIRROR_REPLACE_FOLD = 0x6D72
MIRROR_ROWS_KEY = "mirror_rows"
RECOMPUTE_FOLD = 0x7070
SPLIT_RATIO_METRICS = ("KL_original", "KL_mirrored", "clip_fraction_original", "clip_fraction_mirrored")
OLD_LOG_PROB_METRICS = ("old_log_prob_kl", "old_log_prob_clip")


def ratio_metrics(logratio, clip_param):
    ratio = jnp.exp(logratio)
    outside = ratio != jnp.clip(ratio, 1 - clip_param, 1 + clip_param)
    return jnp.stack((jnp.mean((ratio - 1) - logratio), jnp.mean(outside.astype(jnp.float32))))


def split_ratio_metrics(ratio, logratio, mirrored_rows, clip_param):
    mirrored = mirrored_rows.astype(jnp.float32)
    original = 1.0 - mirrored
    kl = (ratio - 1) - logratio
    outside = (ratio != jnp.clip(ratio, 1 - clip_param, 1 + clip_param)).astype(jnp.float32)

    def mean(values, weight):
        return jnp.sum(values * weight) / jnp.maximum(jnp.sum(weight), 1.0)

    return mean(kl, original), mean(kl, mirrored), mean(outside, original), mean(outside, mirrored)


def all_finite(tree) -> jax.Array:
    leaves = [jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(tree) if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating)]
    return jnp.all(jnp.stack(leaves)) if leaves else jnp.array(True)


class JaxTeacher:
    def __init__(self, teacher):
        self.network = JaxNetwork(teacher.actor.actor_module, JaxOptions(bf16=teacher.bf16))
        self.recurrent = self.network.recurrent
        self.state_dim = self.network.state_dim
        self.runs = tuple(teacher.observation_map.runs)
        self.mean_clip = teacher.actor.mean_clip

    def parameters(self, teacher):
        parameters = {"network": self.network.parameters(teacher.actor.actor_module)}
        if teacher.normalizer is not None:
            mean, denominator = teacher.normalizer
            parameters["normalizer"] = {"mean": jnp.asarray(mean.cpu().numpy()), "denominator": jnp.asarray(denominator.cpu().numpy())}
        return parameters

    def observation(self, parameters, critic_obs):
        pieces = [critic_obs[..., start:stop] for start, stop in self.runs]
        observation = pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces, axis=-1)
        if "normalizer" in parameters:
            observation = (observation - parameters["normalizer"]["mean"]) / parameters["normalizer"]["denominator"]
        return observation

    def action(self, parameters, critic_obs):
        if self.recurrent:
            raise ValueError("a recurrent teacher's action depends on its memory of the episode: JaxTeacher.sequence_action over the "
                             "rollout (JaxPPO.teacher_actions), whose actions the batch carries as TEACHER_ACTION_KEY")
        action, _ = self.network.forward(parameters["network"], self.observation(parameters, critic_obs), jnp.zeros((0, 0), dtype=jnp.float32))
        if self.mean_clip is not None:
            action = jnp.clip(action, -self.mean_clip, self.mean_clip)
        return action

    def sequence_action(self, parameters, critic_obs, dones, hidden):
        steps, envs = dones.shape
        observation = self.observation(parameters, critic_obs.reshape((steps * envs, critic_obs.shape[-1])))
        action, hidden = self.network.forward(parameters["network"], observation, hidden, dones)
        if self.mean_clip is not None:
            action = jnp.clip(action, -self.mean_clip, self.mean_clip)
        return action.reshape((steps, envs, action.shape[-1])), hidden


def scheduled_learning_rates(config, update_index):
    span = config.lr_schedule_iterations or config.num_learning_iterations
    fraction = jnp.minimum(update_index / max(span * config.num_learning_epochs * config.num_mini_batches - 1, 1), 1.0)
    fraction = 0.5 * (1.0 - jnp.cos(math.pi * fraction))
    return jnp.array((config.actor_learning_rate, config.critic_learning_rate)) * (1 - fraction) + jnp.array((config.actor_learning_rate_end, config.critic_learning_rate_end)) * fraction


class OptimizerState(NamedTuple):
    parameters: dict
    optimizer: object



OBSERVATION_KEYS = ("actor_obs", "critic_obs")


def float32_observations(tree):
    return {name: value.astype(jnp.float32) if name in OBSERVATION_KEYS and value.dtype == jnp.float16 else value for name, value in tree.items()}


def float32_array(value):
    return value.astype(jnp.float32) if value.dtype == jnp.float16 else value


class JaxPPO:
    metric_names = ("Value", "Surrogate", "Entropy", "KL", "actor_loss", "clip_fraction", "outer_clip_fraction", "critic_loss")
    data_parallel_metric_names = ("grad_sq_device", "grad_sq_global")
    odometer = None  # set when the actor itself is an odometer
    side_odometer = None  # settings of the learned odometer
    noise_std_project = False

    def __init__(self, actor, critic, config, options=JaxOptions(), device=None, symmetry=None, axis_name=None, teacher=None):
        self.config = config
        self.options = options
        self.axis_name = axis_name
        self.device = jax.devices()[0] if device is None else device
        self.actor = JaxNetwork(actor.actor_module, options)
        self.critic = JaxNetwork(critic.critic_module, options)
        # The asymmetric critic has its own memory backbone and memory.
        self.critic_memory = bool(self.critic.recurrent)
        # With use_symmetry, a policy with memory replays each trajectory plain and mirrored.
        self.mirrors_memory = bool(config.use_symmetry) and self.actor.recurrent
        # The policy update uses the replay masks that the rollout recorded.
        self.replay_masks = bool(self.actor.recurrent and getattr(getattr(self.actor, "backbone", None), "replay_masks", False))
        # None appends the mirror of each minibatch, a probability mirrors single samples instead.
        self.symmetry_replace = getattr(config, "symmetry_replace", None)
        if self.symmetry_replace is not None:
            if not config.use_symmetry:
                raise ValueError("symmetry_replace is use_symmetry's mode: set use_symmetry True with it")
            if isinstance(self.symmetry_replace, bool) or not 0.0 <= float(self.symmetry_replace) <= 1.0:
                raise ValueError(f"symmetry_replace is a probability in [0, 1] (or None: append), got {self.symmetry_replace!r}")
            self.symmetry_replace = float(self.symmetry_replace)
        self.mirror_append = bool(config.use_symmetry) and self.symmetry_replace is None
        assert config.actor_optimizer._target_ in ("torch.optim.Adam", "torch.optim.AdamW", "torch.optim.SGD")
        assert config.critic_optimizer._target_ in ("torch.optim.Adam", "torch.optim.AdamW", "torch.optim.SGD")
        assert config.lr_schedule_iterations is None or config.lr_schedule_iterations > 0, f"lr_schedule_iterations {config.lr_schedule_iterations}: a positive span, or None for the run's"
        # JaxRollout sets this when the memory is also reset at steps that are no episode end.
        self.hold_memory_resets = False
        self.symmetry = symmetry
        self.adam = optax.scale_by_adam(b1=0.9, b2=0.999, eps=1e-8)
        actor_parameters = {"network": self.actor.parameters(actor.actor_module), "log_std": jnp.array(actor.log_std.detach().cpu().numpy(), copy=True)}
        critic_parameters = self.critic.parameters(critic.critic_module)
        self.actor_state = OptimizerState(actor_parameters, self.adam.init(actor_parameters))
        self.critic_state = OptimizerState(critic_parameters, self.adam.init(critic_parameters))
        self.previous_actor_state = jax.tree.map(lambda array: jnp.array(array, copy=True), self.actor_state)
        self.actor_state, self.critic_state, self.previous_actor_state = jax.device_put((self.actor_state, self.critic_state, self.previous_actor_state), self.device)
        self.mean_clip = actor.mean_clip
        self.std_min = actor.min_noise_std
        self.std_max = actor.max_noise_std
        self.std_mean_min = actor.min_mean_noise_std
        noise_std_bound = getattr(config, "noise_std_bound", "clamp")
        if noise_std_bound not in NOISE_STD_BOUNDS:
            raise ValueError(f"PPOConfig.noise_std_bound: {noise_std_bound!r} is none of {NOISE_STD_BOUNDS}")
        self.noise_std_project = noise_std_bound == "project"
        if self.noise_std_project and self.std_min is None and self.std_max is None:
            raise ValueError("PPOConfig.noise_std_bound 'project' needs an actor noise bound (ModuleConfig.min_noise_std / max_noise_std)")
        # Each auxiliary head stores the columns of its privileged information target in the critic
        # observation, or None when the head is off.
        self.aux_terrain = None
        aux_terrain_target = getattr(actor.actor_module, "aux_terrain_target", None)
        has_head = getattr(actor.actor_module, "aux_terrain_decoder", None) is not None
        if aux_terrain_target is not None and has_head and config.aux_terrain_coef > 0.0:
            self.aux_terrain = aux_terrain_target
            self.aux_terrain_front = jnp.array(aux_terrain_target.front, dtype=jnp.int32)
            self.aux_terrain_behind = jnp.array(aux_terrain_target.behind, dtype=jnp.int32)
            self.metric_names = (*self.metric_names[:-1], "aux_terrain", "aux_terrain_front", "aux_terrain_behind", "critic_loss")
        self.aux_moving = None
        moving_target = getattr(actor.actor_module, "aux_moving_target", None)
        if getattr(self.actor, "aux_moving", False) and moving_target is not None and getattr(config, "aux_moving_coef", 0.0) > 0.0:
            self.aux_moving = moving_target
            self.metric_names = (*self.metric_names[:-1], "aux_moving", "critic_loss")
        # Columns of the height samples that read 0 in every input of the critic, or None.
        self.critic_hidden_terrain = None
        if getattr(config, "aux_terrain_hide_from_critic", False):
            terrain_target = self.aux_terrain if self.aux_terrain is not None and config.aux_terrain_coef > 0.0 else None
            if terrain_target is None:
                raise ValueError("aux_terrain_hide_from_critic hides the height head's target from the critic: it needs a height head "
                                 "(aux_terrain_decoder with aux_terrain_coef > 0)")
            self.critic_hidden_terrain = (int(terrain_target.start), int(terrain_target.dim))
        self.aux_moving_clip = getattr(actor.actor_module, "aux_moving_clip_target", None) if self.aux_moving is not None else None
        self.aux_moving_clip_target_part = (self.aux_moving_clip is not None
                                            and getattr(actor.actor_module, "aux_moving_clip_layout", "pose_from_start") == "pose_and_target")
        if self.aux_moving_clip is not None:
            clips = range(int(self.aux_moving_clip.dim))
            names = (*(f"{CLIP_LOG_PREFIX}xy_{c}" for c in clips), *(f"{CLIP_LOG_PREFIX}yaw_{c}" for c in clips), *(f"{CLIP_LOG_PREFIX}n_{c}" for c in clips))
            if self.aux_moving_clip_target_part:
                names = (*names, *(f"{CLIP_LOG_PREFIX}txy_{c}" for c in clips), *(f"{CLIP_LOG_PREFIX}tyaw_{c}" for c in clips))
            self.metric_names = (*self.metric_names[:-1], *names, "critic_loss")
        self.aux_odometry = None
        odometry_target = getattr(actor.actor_module, "aux_odometry_target", None)
        if self.actor.recurrent and self.actor.aux_odometry and odometry_target is not None and getattr(config, "aux_odometry_coef", 0.0) > 0.0:
            self.aux_odometry = odometry_target
            self.metric_names = (*self.metric_names[:-1], "aux_odometry", "critic_loss")
        self.aux_odometry_closure_dt = None
        if self.aux_odometry is not None and getattr(config, "aux_odometry_closure_coef", 0.0) > 0.0:
            self.aux_odometry_closure_dt = float(self.actor.config.dmap_dt)
            self.metric_names = (*self.metric_names[:-1], "aux_odometry_closure", "critic_loss")
        self.aux_stationary = None
        stationary_target = getattr(actor.actor_module, "aux_stationary_target", None)
        if self.actor.recurrent and self.actor.aux_stationary and stationary_target is not None and getattr(config, "aux_stationary_coef", 0.0) > 0.0:
            self.aux_stationary = stationary_target
            self.metric_names = (*self.metric_names[:-1], "aux_stationary", "critic_loss")
        self.aux_critic = None
        critic_target = getattr(actor.actor_module, "aux_critic_target", None)
        if getattr(self.actor, "aux_critic", False) and critic_target is not None and getattr(config, "aux_critic_coef", 0.0) > 0.0:
            self.aux_critic = critic_target
            self.aux_critic_columns = jnp.asarray(critic_target.columns, dtype=jnp.int32)
            names = (AUX_CRITIC_METRIC, *(f"{AUX_CRITIC_METRIC}_{name}" for name in critic_target.names))
            self.metric_names = (*self.metric_names[:-1], *names, "critic_loss")
        self.aux_touch_on = bool(getattr(self.actor, "aux_touch", False)) and float(getattr(config, "aux_touch_coef", 0.0) or 0.0) > 0.0
        # With the height samples head on, the collision logits are an output of their own.
        self.aux_touch_own = self.aux_touch_on and bool(getattr(self.actor, "aux_terrain", False))
        if self.aux_touch_on:
            self.metric_names = (*self.metric_names[:-1], AUX_TOUCH_METRIC, f"{AUX_TOUCH_METRIC}_gain", "critic_loss")
        self.side_odometer = None
        if self.actor.side_odometer_width:
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            self.side_odometer = odometer_module.side_settings(actor.actor_module)
            self.metric_names = (*self.metric_names[:-1], *odometer_module.LOSS_METRICS, "critic_loss")
        self.teacher = None
        self.teacher_parameters = None
        self.teacher_pull = teacher is not None and config.teacher_coef > 0.0
        # A teacher with memory labels the whole rollout first, because its actions need its memory.
        self.teacher_recurrent = False
        if self.teacher_pull:
            self.teacher = JaxTeacher(teacher)
            self.teacher_parameters = jax.device_put(self.teacher.parameters(teacher), self.device)
            self.teacher_recurrent = self.teacher.recurrent
            self.metric_names = (*self.metric_names[:-1], "teacher", "critic_loss")
        if config.use_symmetry:
            self.metric_names = (*self.metric_names[:-1], *SPLIT_RATIO_METRICS, "critic_loss")
        self.gradient_metric_count = len(self.metric_names)
        if axis_name is not None:
            self.metric_names = (*self.metric_names, *self.data_parallel_metric_names)
        self.update_metric_count = len(self.metric_names)
        self.metric_names = (*self.metric_names, *OLD_LOG_PROB_METRICS)
        if self.side_odometer is not None:
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            odometer_module.check(self, config, teacher, "the side odometer (ModuleConfig.odometer on a memory backbone)",
                                  mirror_ok=self._mirror_odometer_ok())
            self.metric_names = (*self.metric_names, *odometer_module.rollout_metric_names(self.side_odometer))
        self.actor_forward = self.actor.forward_with_aux
        if self.aux_odometry is not None:
            self.actor_forward_odometry = self.actor.forward_with_odometry
        if self.aux_stationary is not None:
            self.actor_forward_stationary = self.actor.forward_with_stationary
        if self.aux_moving is not None:
            self.actor_forward_moving = self.actor.forward_with_moving
        if self.side_odometer is not None:
            self.actor_forward_side = self.actor.forward_with_side_odometer
        if getattr(self, "aux_touch_own", False):
            if self.side_odometer is None:
                raise ValueError("the touch head beside the height decoder is built on the side odometer's forward alone "
                                 "(ModuleConfig.odometer on a memory backbone)")
            self.actor_forward_side_touch = self.actor.forward_with_side_touch
        if self.aux_critic is not None:
            self.actor_forward_critic = self.actor.forward_with_critic_terms
            if self.side_odometer is not None:
                self.actor_forward_side_critic = self.actor.forward_with_side_odometer_and_critic_terms
        self.critic_forward = self.critic.forward
        if self.critic_memory:
            self._check_critic_memory(config)
        self.mirror_odometer = self._mirror_odometer_ok()
        if self.mirrors_memory:
            self._check_mirrored_memory(replace=self.symmetry_replace is not None)
        if self.symmetry_replace is not None and (self.symmetry is None or getattr(self, "teacher_recurrent", False)):
            raise ValueError("symmetry_replace needs the mirror tables and no recurrent teacher's pull (teacher_coef > 0) or odometer")
        self.act = jax.jit(self.act)
        self.act_with_mean = jax.jit(self.act_with_mean)
        # The hidden state and the rollout buffer are donated. Use only the returned arrays.
        self.act_with_rollout_buffer = jax.jit(self.act_with_rollout_buffer, donate_argnums=(4, 7))
        self.act_with_rollout_buffer_and_mean = jax.jit(self.act_with_rollout_buffer_and_mean, donate_argnums=(4, 7))
        self.rollout_buffer = jax.jit(self.rollout_buffer)
        self.value = jax.jit(self.value)
        if self.critic_memory:
            self.critic_step = jax.jit(self.critic_step)
            self.critic_peek = jax.jit(self.critic_peek)
            self.critic_rollout_buffer = jax.jit(self.critic_rollout_buffer)
        self.gae = jax.jit(self.gae)
        self.update = jax.jit(self.update, donate_argnums=(0, 1, 2))
        self.gradients = jax.jit(self.gradients)
        self.apply_gradients = jax.jit(self.apply_gradients)
        self.rebuild_hidden = jax.jit(self.rebuild_hidden)
        self.rebuild_hidden_chunked = jax.jit(self.rebuild_hidden_chunked, static_argnames=("chunks",))
        self._write_rows = jax.jit(self._write_rows, donate_argnums=(0,))
        self.scan_update = jax.jit(self.scan_update, static_argnames=("rebuild_chunks",))
        self.teacher_actions = jax.jit(self.teacher_actions, static_argnames=("chunks",))

    def distribution(self, parameters, observations, hidden, dones=None, key=None):
        mean, log_std, hidden, _ = self.distribution_with_aux(parameters, observations, hidden, dones, key)
        return mean, log_std, hidden

    def distribution_with_aux(self, parameters, observations, hidden, dones=None, key=None):
        mean, hidden, prediction = self.actor_forward(parameters["network"], observations, hidden, dones, key)
        mean, log_std = self._bounded(parameters, mean)
        return mean, log_std, hidden, prediction

    def _bounded(self, parameters, mean):
        if self.mean_clip is not None:
            mean = jnp.clip(mean, -self.mean_clip, self.mean_clip)
        log_std = parameters["log_std"]
        if getattr(self, "noise_std_project", False):
            log_std = clamp_log_std_passing_gradient(log_std, *JaxPPO.log_std_bounds(self))
        else:
            if self.std_min is not None:
                log_std = jnp.maximum(log_std, math.log(self.std_min))
            if self.std_max is not None:
                log_std = jnp.minimum(log_std, math.log(self.std_max))
        if self.std_min is None and self.std_mean_min is not None:
            std = jnp.exp(log_std)
            std = jnp.where(jnp.mean(std) < self.std_mean_min, std * self.std_mean_min / (jnp.mean(std) + 1e-6), std)
            log_std = jnp.log(std)
        return mean, log_std

    def log_std_bounds(self):
        return (math.log(self.std_min) if self.std_min is not None else None, math.log(self.std_max) if self.std_max is not None else None)

    def project_log_std(self, actor_state):
        parameters = {**actor_state.parameters, "log_std": clamp_log_std(actor_state.parameters["log_std"], *self.log_std_bounds())}
        return actor_state._replace(parameters=parameters)

    def log_probability(self, mean, log_std, actions):
        return jnp.sum(-0.5 * jnp.square((actions - mean) * jnp.exp(-log_std)) - log_std - 0.5 * math.log(2 * math.pi), axis=-1)

    def rollout_actions(self, mean, log_std, key):
        if self.config.deterministic_rollout:
            return mean
        return mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)

    def act(self, actor_parameters, critic_parameters, actor_obs, critic_obs, hidden, dones, key):
        key, action_key, actor_key, critic_key = jax.random.split(key, 4)
        hidden = self.actor.reset_state(hidden, dones)
        mean, log_std, hidden = self.distribution(actor_parameters, actor_obs, hidden, key=actor_key)
        actions = self.rollout_actions(mean, log_std, action_key)
        # A critic with memory computes its values in critic_step.
        values = None if self.critic_memory else self.value(critic_parameters, critic_obs, critic_key)
        return actions, values, self.log_probability(mean, log_std, actions), hidden, key

    def act_with_mean(self, actor_parameters, critic_parameters, actor_obs, critic_obs, hidden, dones, key):
        key, action_key, actor_key, critic_key = jax.random.split(key, 4)
        hidden = self.actor.reset_state(hidden, dones)
        mean, log_std, hidden = self.distribution(actor_parameters, actor_obs, hidden, key=actor_key)
        actions = self.rollout_actions(mean, log_std, action_key)
        values = None if self.critic_memory else self.value(critic_parameters, critic_obs, critic_key)
        return actions, values, self.log_probability(mean, log_std, actions), hidden, key, mean

    def act_with_rollout_buffer(self, actor_parameters, critic_parameters, actor_obs, critic_obs, hidden, dones, key, buffer):
        outputs = self._act_with_buffer(actor_parameters, critic_parameters, actor_obs, critic_obs, hidden, dones, key, buffer)
        return outputs[:6]  # without the mean

    def act_with_rollout_buffer_and_mean(self, actor_parameters, critic_parameters, actor_obs, critic_obs, hidden, dones, key, buffer):
        return self._act_with_buffer(actor_parameters, critic_parameters, actor_obs, critic_obs, hidden, dones, key, buffer)

    def _act_with_buffer(self, actor_parameters, critic_parameters, actor_obs, critic_obs, hidden, dones, key, buffer):
        key, action_key, actor_key, critic_key = jax.random.split(key, 4)
        hidden = self.actor.reset_state(hidden, dones)
        mean, hidden, buffer = self.actor.forward_with_buffer(actor_parameters["network"], actor_obs, hidden, buffer, actor_key)
        mean, log_std = self._bounded(actor_parameters, mean)
        actions = self.rollout_actions(mean, log_std, action_key)
        values = None if self.critic_memory else self.value(critic_parameters, critic_obs, critic_key)
        return actions, values, self.log_probability(mean, log_std, actions), hidden, key, buffer, mean

    def rollout_buffer(self, actor_parameters, hidden):
        return self.actor.rollout_buffer(actor_parameters["network"], hidden)

    def replay_resets(self, batch):
        return batch["memory_resets"] if self.hold_memory_resets else batch["dones"]

    def value(self, parameters, observations, key=None):
        terrain = getattr(self, "critic_hidden_terrain", None)
        if terrain is not None:
            observations = observations.at[..., terrain[0] : terrain[0] + terrain[1]].set(0)
        return self.critic_forward(parameters, observations, jnp.zeros((0, 0), dtype=jnp.float32), key=key)[0][..., 0]

    # Asymmetric critic with its own memory

    def _check_critic_memory(self, config):
        from forget_me_not.algorithms.modules.critic_memory import CRITIC_MEMORY_MODES, check_critic_memory

        if check_critic_memory(config) not in CRITIC_MEMORY_MODES:
            raise ValueError("a memory-core critic is PPOConfig.critic_memory 'copy_actor' or 'copy_actor_raw' (forget_me_not.algorithms.modules.critic_memory)")
        if not self.actor.recurrent:
            raise ValueError("PPOConfig.critic_memory: the memory critic copies a memory actor (minibatches of whole trajectories)")
        if not self.critic.peek_ready():
            raise ValueError("PPOConfig.critic_memory: the critic's memory pipeline has a head or input the critic step does not run")
        if any(rate > 0 for rate in self.critic.dropout_rates.values()):
            raise ValueError("PPOConfig.critic_memory: no dropout in the memory critic (its steps and replays draw no masks)")

    def critic_input(self, observations):
        terrain = getattr(self, "critic_hidden_terrain", None)
        if terrain is not None:
            observations = observations.at[..., terrain[0] : terrain[0] + terrain[1]].set(0)
        return observations

    def critic_values(self, output):
        return output[..., 0]

    def critic_step(self, parameters, observations, hidden, dones, key=None, buffer=None):
        """Run one rollout step of the critic. dones zero its memory before the step."""
        hidden = self.critic.reset_state(hidden, dones)
        observations = self.critic_input(observations)
        if buffer is None:
            output, hidden = self.critic.forward(parameters, observations, hidden, key=key)
        else:
            output, hidden, buffer = self.critic.forward_with_buffer(parameters, observations, hidden, buffer, key)
        return self.critic_values(output), hidden, buffer

    def critic_peek(self, parameters, observations, hidden, dones=None, key=None, buffer=None):
        return self.critic_values(self.critic.forward_peek(parameters, self.critic_input(observations), hidden, dones, key, buffer))

    def critic_rollout_buffer(self, parameters, hidden):
        return self.critic.rollout_buffer(parameters, hidden)

    def critic_replay(self, parameters, observations, hidden, dones, key=None):
        """Return the values [steps * envs] of a replayed segment from time-major rows."""
        output, _ = self.critic_forward(parameters, self.critic_input(observations), hidden, dones, key)
        return self.critic_values(output)

    def critic_mirror_rollout_hidden(self, parameters, observations, resets, initial, chunks=1):
        steps, envs = resets.shape
        size = envs // chunks
        state_dim = self.critic.state_dim

        def transform(rows):
            return self.critic_input(self.mirror(float32_array(rows), "critic_obs"))

        if speed_switches.on("HOLOSOMA_MIRROR_TOKEN_ROWS") and self.critic.frame_rows_ready():
            def frame_chunk(index):
                chunk_observations = jax.lax.dynamic_slice_in_dim(observations, index * size, size, axis=1)
                chunk_resets = jax.lax.dynamic_slice_in_dim(resets, index * size, size, axis=1)
                chunk_initial = jax.lax.dynamic_slice_in_dim(initial, index * size, size, axis=0).astype(jnp.float32)
                if self.critic.pose_step_indices:
                    indices, signs = self.symmetry["critic_obs"]
                    columns = jnp.asarray(self.critic.pose_step_indices, dtype=jnp.int32)
                    return self.critic.frame_rows_hidden(parameters, chunk_observations, chunk_resets, chunk_initial, transform=transform,
                                                         pose_columns=(indices[columns], signs[columns]))
                return self.critic.frame_rows_hidden(parameters, chunk_observations, chunk_resets, chunk_initial, transform=transform)

            return jax.lax.map(frame_chunk, jnp.arange(chunks)).reshape(envs, state_dim)

        def chunk(index):
            chunk_observations = transform(jax.lax.dynamic_slice_in_dim(observations, index * size, size, axis=1))
            chunk_resets = jax.lax.dynamic_slice_in_dim(resets, index * size, size, axis=1)
            chunk_initial = jax.lax.dynamic_slice_in_dim(initial, index * size, size, axis=0).astype(jnp.float32)
            return self.critic.forward(parameters, chunk_observations.reshape(-1, chunk_observations.shape[-1]), chunk_initial, chunk_resets)[1]

        return jax.lax.map(chunk, jnp.arange(chunks)).reshape(envs, state_dim)

    def memory_critic_loss(self, parameters, minibatch, key=None):
        observations, returns = minibatch["critic_obs"], minibatch["returns"]
        hidden = minibatch[CRITIC_HIDDEN_KEY].astype(jnp.float32)
        worlds = hidden.shape[0]
        dones = self.replay_resets(minibatch).reshape(-1, worlds)
        steps = dones.shape[0]
        if self.mirror_append:
            mirrored = self.mirror(observations, "critic_obs")
            paired = jnp.concatenate((observations.reshape(steps, worlds, -1), mirrored.reshape(steps, worlds, -1)), axis=1).reshape(steps * 2 * worlds, -1)
            paired_hidden = jnp.concatenate((hidden, minibatch[CRITIC_MIRROR_HIDDEN_KEY].astype(jnp.float32)), axis=0)
            values = self.mirror_unpair(self.critic_replay(parameters, paired, paired_hidden, jnp.concatenate((dones, dones), axis=1), key), steps, worlds)
            returns = jnp.concatenate((returns, returns))
        else:
            values = self.critic_replay(parameters, observations, hidden, dones, key)
        value_losses = jnp.square(values - returns)
        value_loss = jnp.mean(value_losses)
        return self.config.value_loss_coef * value_loss, value_loss

    def gae(self, rewards, values, dones, last_values):
        gamma = self.config.gamma
        next_values = jnp.concatenate((values[1:], last_values[None]), axis=0)
        delta = rewards + gamma * next_values * (~dones) - values

        def step(next_advantage, inputs):
            delta, done = inputs
            advantage = delta + gamma * self.config.lam * (~done) * next_advantage
            return advantage, advantage

        _, advantages = jax.lax.scan(step, jnp.zeros(values.shape[1:], dtype=jnp.float32), (delta, dones), reverse=True)
        return advantages + values, advantages

    def mirror(self, array, name):
        indices, signs = self.symmetry[name]
        return array[..., indices] * signs.astype(array.dtype)

    # Mirrored memory: the mirrored replay starts from the policy's memory of the mirrored history.

    def _mirror_odometer_ok(self):
        side = self.side_odometer
        if getattr(self.actor, "odometer_mirror", None) is None:
            return (side is not None and bool(getattr(self.actor, "recurrent", False))
                    and side.get("integrate") == "lt_pose" and side.get("target") == "lt" and side.get("start", "home") == "home")
        if side is not None and not (side.get("integrate") == "lt_pose" and side.get("target") == "lt" and side.get("start", "home") == "home"):
            return False
        return side is not None

    def _check_mirrored_memory(self, replace=False):
        if self.symmetry is None:
            raise ValueError("use_symmetry on a memory backbone needs the mirror tables (JaxPPO(symmetry=...))")
        replace_ok = ("aux_odometry", "aux_stationary", "aux_critic") if replace else ()
        if replace:
            replace_ok = (*replace_ok, "aux_moving")
        if replace and getattr(self, "mirror_odometer", False):
            replace_ok = (*replace_ok, "a side odometer")
        unsupported = {
            "a side odometer": self.side_odometer is not None,
            "aux_moving": self.aux_moving is not None, "aux_odometry": self.aux_odometry is not None,
            "aux_stationary": self.aux_stationary is not None,
            "aux_critic": getattr(self, "aux_critic", None) is not None,
            "a memory-core critic": bool(self.critic.recurrent) and not getattr(self, "critic_memory", False),
        }
        named = [name for name, on in unsupported.items() if on and name not in replace_ok]
        if named:
            raise ValueError(f"use_symmetry on a memory backbone (the mirrored replay) does not support {', '.join(named)}")

    def mirror_replace(self, minibatch, hidden, key):
        """Mirror each trajectory (each row without memory) with probability symmetry_replace."""
        p = self.symmetry_replace
        if self.actor.recurrent:
            worlds = hidden.shape[0]
            flip = jax.random.uniform(key, (worlds,)) < p
            rows = jnp.tile(flip, minibatch["actor_obs"].shape[0] // worlds)
            hidden = jnp.where(flip[:, None], minibatch[MIRROR_HIDDEN_KEY].astype(hidden.dtype), hidden)
        else:
            rows = jax.random.uniform(key, (minibatch["actor_obs"].shape[0],)) < p
        out = dict(minibatch)
        for name in ("actor_obs", "critic_obs", "actions"):
            out[name] = jnp.where(rows[:, None], self.mirror(minibatch[name], name), minibatch[name])
        if CRITIC_HIDDEN_KEY in minibatch and self.actor.recurrent:
            out[CRITIC_HIDDEN_KEY] = jnp.where(flip[:, None], minibatch[CRITIC_MIRROR_HIDDEN_KEY].astype(minibatch[CRITIC_HIDDEN_KEY].dtype), minibatch[CRITIC_HIDDEN_KEY])
        if getattr(self, "mirror_odometer", False):
            # Mirror the stored target and estimate of the learned odometer
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            tables = ((odometer_module.TARGET_KEY, LT_TARGET_MIRROR_SIGNS), (odometer_module.ESTIMATE_KEY, LT_ESTIMATE_MIRROR_SIGNS))
            if self.side_odometer is not None and self.side_odometer.get("target") == "self_pose":
                from forget_me_not.algorithms.modules.memory_backbones.odometer import SELF_MIRROR_SIGNS

                tables = ((odometer_module.TARGET_KEY, SELF_MIRROR_SIGNS), (odometer_module.ESTIMATE_KEY, SELF_MIRROR_SIGNS))
            for key_name, signs in tables:
                if key_name in minibatch:
                    value = minibatch[key_name]
                    if value.shape[-1] != len(signs):
                        raise ValueError(f"symmetry_replace: the odometer's {key_name} is {value.shape[-1]} wide, its mirror {len(signs)}")
                    out[key_name] = jnp.where(rows[:, None], value * jnp.asarray(signs, dtype=value.dtype), value)
        out[MIRROR_ROWS_KEY] = rows
        return out, hidden

    def mirror_pair(self, observations, hidden, dones, mirror_hidden):
        """Put the originals and their mirrors side by side on the environment axis."""
        steps, worlds = dones.shape
        mirrored = self.mirror(observations, "actor_obs")
        paired = jnp.concatenate((observations.reshape(steps, worlds, -1), mirrored.reshape(steps, worlds, -1)), axis=1)
        return (paired.reshape(steps * 2 * worlds, -1), jnp.concatenate((hidden, mirror_hidden.astype(hidden.dtype)), axis=0),
                jnp.concatenate((dones, dones), axis=1))

    @staticmethod
    def mirror_unpair(array, steps, worlds):
        """Return the rows of a paired replay as the originals, then the mirrors."""
        if array is None:
            return None
        paired = array.reshape((steps, 2 * worlds) + array.shape[1:])
        tail = array.shape[1:]
        return jnp.concatenate((paired[:, :worlds].reshape((steps * worlds,) + tail), paired[:, worlds:].reshape((steps * worlds,) + tail)), axis=0)

    def mirror_rollout_hidden(self, parameters, observations, resets, initial, key=None, chunks=1, keep=None):
        """Return the policy's memory after a replay of the mirrored rollout [steps, envs, obs]."""
        steps, envs = resets.shape
        size = envs // chunks
        if speed_switches.on("HOLOSOMA_MIRROR_TOKEN_ROWS") and self.actor.frame_rows_ready():
            # Mirror and encode only the time steps that the memory backbone reads.
            def frame_chunk(index):
                chunk_observations = jax.lax.dynamic_slice_in_dim(observations, index * size, size, axis=1)
                chunk_resets = jax.lax.dynamic_slice_in_dim(resets, index * size, size, axis=1)
                chunk_key = None if key is None else jax.random.fold_in(key, index)
                chunk_initial = jax.lax.dynamic_slice_in_dim(initial, index * size, size, axis=0).astype(jnp.float32)
                # The mirrored memory uses the replay masks of the original environments.
                with self._keep_context(None if keep is None else jax.lax.dynamic_slice_in_dim(keep, index * size, size, axis=1)):
                    return self.actor.frame_rows_hidden(parameters["network"], chunk_observations, chunk_resets, chunk_initial,
                                                        transform=lambda rows: self.mirror(float32_array(rows), "actor_obs"), key=chunk_key)

            return jax.lax.map(frame_chunk, jnp.arange(chunks)).reshape(envs, self.actor.state_dim)

        def chunk(index):
            chunk_observations = self.mirror(float32_array(jax.lax.dynamic_slice_in_dim(observations, index * size, size, axis=1)), "actor_obs")
            chunk_resets = jax.lax.dynamic_slice_in_dim(resets, index * size, size, axis=1)
            chunk_key = None if key is None else jax.random.fold_in(key, index)
            chunk_initial = jax.lax.dynamic_slice_in_dim(initial, index * size, size, axis=0)
            chunk_keep = {} if keep is None else {"keep": jax.lax.dynamic_slice_in_dim(keep, index * size, size, axis=1)}
            return self.rebuild_hidden(parameters, chunk_observations, chunk_resets, chunk_key, chunk_initial, **chunk_keep)

        return jax.lax.map(chunk, jnp.arange(chunks)).reshape(envs, self.actor.state_dim)

    def _keep_context(self, entries):
        """Return the context that applies the replay masks [steps, envs] in the memory backbone."""
        import contextlib

        if not self.replay_masks or entries is None:
            return contextlib.nullcontext()
        return self.actor.backbone.replay_mask_stream(entries)

    def _actor_outputs(self, parameters, minibatch, observations, hidden, dones, key):
        if self.replay_masks and dones is not None:
            from forget_me_not.algorithms.ppo.jax_memory_backbones.forget_me_not_memory import REPLAY_MASK_KEY

            if REPLAY_MASK_KEY not in minibatch:
                raise ValueError("txl_replay_masks: the minibatch carries no rollout keep decisions (the JAX rollout stores them)")
            entries = minibatch[REPLAY_MASK_KEY].reshape(dones.shape[0], -1)
            if self.mirror_append and self.mirrors_memory:
                entries = jnp.concatenate((entries, entries), axis=1)
            with self._keep_context(entries):
                return self._actor_outputs_replayed(parameters, minibatch, observations, hidden, dones, key)
        return self._actor_outputs_replayed(parameters, minibatch, observations, hidden, dones, key)

    def _actor_outputs_replayed(self, parameters, minibatch, observations, hidden, dones, key):
        original_size = observations.shape[0]
        paired = None
        if self.mirror_append:
            if self.mirrors_memory:
                paired = dones.shape
                observations, hidden, dones = self.mirror_pair(observations, hidden, dones, minibatch[MIRROR_HIDDEN_KEY])
            else:
                observations = jnp.concatenate((observations, self.mirror(observations, "actor_obs")))
        stationary = features = moving = side_increments = side_estimate = critic_terms = None
        touch = None
        stationary = features = moving = side_increments = side_estimate = critic_terms = None
        if self.side_odometer is not None:
            start = self._side_odometer_start(minibatch)
            if getattr(self, "aux_touch_own", False):
                mean, _, prediction, odometry, stationary, features, moving, side_increments, side_estimate, touch = self.actor_forward_side_touch(
                    parameters["network"], observations, hidden, dones, key, *(() if start is None else (start,)))
            elif getattr(self, "aux_critic", None) is not None:
                mean, _, prediction, odometry, stationary, features, moving, side_increments, side_estimate, critic_terms = self.actor_forward_side_critic(
                    parameters["network"], observations, hidden, dones, key, *(() if start is None else (start,)))
            else:
                mean, _, prediction, odometry, stationary, features, moving, side_increments, side_estimate = self.actor_forward_side(
                    parameters["network"], observations, hidden, dones, key, *(() if start is None else (start,)))
            mean, log_std = self._bounded(parameters, mean)
            odometry = odometry if self.aux_odometry is not None else None
            stationary = stationary if self.aux_stationary is not None else None
            moving = moving if self.aux_moving is not None else None
        elif getattr(self, "aux_critic", None) is not None:
            mean, _, prediction, odometry, stationary, features, moving, critic_terms = self.actor_forward_critic(
                parameters["network"], observations, hidden, dones, key)
            mean, log_std = self._bounded(parameters, mean)
            odometry = odometry if self.aux_odometry is not None else None
            stationary = stationary if self.aux_stationary is not None else None
            moving = moving if self.aux_moving is not None else None
        elif self.aux_moving is not None:
            mean, _, prediction, odometry, stationary, features, moving = self.actor_forward_moving(parameters["network"], observations, hidden, dones, key)
            mean, log_std = self._bounded(parameters, mean)
            odometry = odometry if self.aux_odometry is not None else None
            stationary = stationary if self.aux_stationary is not None else None
        elif self.aux_stationary is not None:
            mean, _, prediction, odometry, stationary = self.actor_forward_stationary(parameters["network"], observations, hidden, dones, key)
            mean, log_std = self._bounded(parameters, mean)
            odometry = None if self.aux_odometry is None else odometry
        elif self.aux_odometry is None:
            mean, log_std, _, prediction = self.distribution_with_aux(parameters, observations, hidden, dones, key)
            odometry = None
        else:
            mean, _, prediction, odometry = self.actor_forward_odometry(parameters["network"], observations, hidden, dones, key)
            mean, log_std = self._bounded(parameters, mean)
        if paired is not None:
            mean, prediction = (self.mirror_unpair(array, *paired) for array in (mean, prediction))
            touch = self.mirror_unpair(touch, *paired)
            hidden, dones = hidden[: paired[1]], dones[:, : paired[1]]
        return {"observations": observations, "hidden": hidden, "dones": dones, "mean": mean, "log_std": log_std, "prediction": prediction,
                "odometry": odometry, "stationary": stationary, "features": features, "moving": moving,
                "side_increments": side_increments, "side_estimate": side_estimate, "critic_terms": critic_terms,
                "touch": touch}

    def actor_loss(self, parameters, minibatch, hidden, dones, normalize_advantages=True, key=None, teacher_parameters=None):  # noqa: D102
        observations, actions, old_log_prob = minibatch["actor_obs"], minibatch["actions"], minibatch["actions_log_prob"]
        advantages = minibatch["advantages"]
        if normalize_advantages:
            advantages = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + 1e-8)
        original_size = observations.shape[0]
        if self.mirror_append:
            actions = jnp.concatenate((actions, self.mirror(actions, "actions")))
            advantages = jnp.tile(advantages, 2)
            old_log_prob = jnp.tile(old_log_prob, 2)
        # Policy loss
        outputs = self._actor_outputs(parameters, minibatch, observations, hidden, dones, key)
        observations, hidden, dones, mean, log_std = (outputs[name] for name in ("observations", "hidden", "dones", "mean", "log_std"))
        prediction, odometry, stationary = (outputs[name] for name in ("prediction", "odometry", "stationary"))
        features, moving, side_increments, side_estimate = (outputs[name] for name in ("features", "moving", "side_increments", "side_estimate"))
        logratio = self.log_probability(mean, log_std, actions) - old_log_prob
        ratio = jnp.exp(logratio)
        per_sample, clip_fraction, outer_clip_fraction = clipped_surrogate(advantages, ratio, self.config.clip_param, self.config.clip_param_outer)
        surrogate = jnp.mean(per_sample)
        entropy = jnp.sum(log_std + 0.5 * math.log(2 * math.pi * math.e))
        kl = jnp.mean(((ratio - 1) - logratio)[:original_size])
        entropy_coef = self.config.entropy_coef
        if self.config.actor_surrogate_coef == 0.0:
            loss = -entropy_coef * entropy
        else:
            policy = surrogate if self.config.actor_surrogate_coef == 1.0 else self.config.actor_surrogate_coef * surrogate
            loss = policy - entropy_coef * entropy
        loss, aux_metrics = self._aux_terms(loss, minibatch, original_size, prediction, odometry, stationary, dones, moving,
                                            outputs["critic_terms"], outputs.get("touch"))
        if self.side_odometer is not None:
            loss, aux_metrics = self._side_odometer_terms(loss, aux_metrics, side_increments, side_estimate, minibatch, dones, hidden)
        if self.teacher_pull:
            if teacher_parameters is None:
                raise ValueError("this learner distils from a teacher (PPOConfig.teacher_coef > 0): pass JaxPPO.teacher_parameters as `teacher_parameters`")
            # Teacher loss
            if self.teacher_recurrent:
                teacher_action = jax.lax.stop_gradient(self.stored_teacher_action(minibatch)[:original_size])
            else:
                teacher_action = jax.lax.stop_gradient(self.teacher.action(teacher_parameters, minibatch["critic_obs"][:original_size]))
            distillation = teacher_loss(mean[:original_size], teacher_action)
            loss = loss + self.config.teacher_coef * distillation
            aux_metrics = (*aux_metrics, distillation)
        if self.config.use_symmetry:
            if self.mirror_append:
                mirrored_rows = jnp.arange(ratio.shape[0]) >= original_size
            else:
                mirrored_rows = minibatch[MIRROR_ROWS_KEY]
            aux_metrics = (*aux_metrics, *split_ratio_metrics(ratio, logratio, mirrored_rows, self.config.clip_param))
        metrics = jnp.stack((surrogate, entropy, kl, loss, clip_fraction, outer_clip_fraction, *aux_metrics))
        return loss, metrics

    def _aux_terms(self, loss, minibatch, original_size, prediction, odometry, stationary, dones, moving=None, critic_terms=None,
                   touch=None):
        aux_metrics = ()
        if self.aux_terrain is not None:
            # Height samples
            target = minibatch["critic_obs"][:original_size, self.aux_terrain.start : self.aux_terrain.start + self.aux_terrain.dim]
            aux, aux_front, aux_behind = aux_terrain_losses(prediction[:original_size], target, self.aux_terrain_front, self.aux_terrain_behind)
            loss = loss + self.config.aux_terrain_coef * aux
            aux_metrics = (aux, aux_front, aux_behind)
        if moving is not None:
            start, width = self.aux_moving.start, self.aux_moving.dim
            aux_moving = aux_moving_loss(moving[:original_size], minibatch["critic_obs"][:original_size, start : start + width])
            loss = loss + self.config.aux_moving_coef * aux_moving
            aux_metrics = (*aux_metrics, aux_moving)
            if getattr(self, "aux_moving_clip", None) is not None:
                clip_start, clip_dim = self.aux_moving_clip.start, self.aux_moving_clip.dim
                onehot = jax.lax.stop_gradient(minibatch["critic_obs"][:original_size, clip_start : clip_start + clip_dim]).astype(jnp.float32)
                if getattr(self, "aux_moving_clip_target_part", False):
                    from forget_me_not.environments.jax.tracking.long_horizon import pose_and_target_errors

                    xy, yaw, txy, tyaw = pose_and_target_errors(jax.lax.stop_gradient(moving[:original_size]),
                                                                minibatch["critic_obs"][:original_size, start : start + width])
                    aux_metrics = (*aux_metrics, *(onehot.T @ xy), *(onehot.T @ yaw), *jnp.sum(onehot, axis=0), *(onehot.T @ txy), *(onehot.T @ tyaw))
                else:
                    xy, yaw = pose_head_errors(jax.lax.stop_gradient(moving[:original_size]), minibatch["critic_obs"][:original_size, start : start + width])
                    aux_metrics = (*aux_metrics, *(onehot.T @ xy), *(onehot.T @ yaw), *jnp.sum(onehot, axis=0))
        if odometry is not None:
            # Linear velocity
            target = aux_odometry_target(minibatch["critic_obs"][:original_size], self.aux_odometry)
            odometry_loss = aux_odometry_loss(odometry[:original_size], target)
            loss = loss + self.config.aux_odometry_coef * odometry_loss
            aux_metrics = (*aux_metrics, odometry_loss)
            if self.aux_odometry_closure_dt is not None:
                step = odometry[:original_size]
                if stationary is not None:
                    keep = 1.0 - jax.nn.sigmoid(jax.lax.stop_gradient(stationary[:original_size]))
                    step = step * (keep if step.ndim == 1 else keep[:, None])
                error = (step - target).reshape(*dones.shape, *odometry.shape[1:])
                closure_loss = odometry_closure_loss(error, dones, self.aux_odometry_closure_dt)
                loss = loss + self.config.aux_odometry_closure_coef * closure_loss
                aux_metrics = (*aux_metrics, closure_loss)
        if stationary is not None:
            # Standing flag
            stationary_loss = aux_stationary_loss(stationary[:original_size], aux_stationary_target(minibatch["critic_obs"][:original_size], self.aux_stationary))
            loss = loss + self.config.aux_stationary_coef * stationary_loss
            aux_metrics = (*aux_metrics, stationary_loss)
        if critic_terms is not None:
            # Critic observation terms
            critic = minibatch["critic_obs"][:original_size]
            keep = None if self.aux_critic.mask_column < 0 else critic[:, self.aux_critic.mask_column] > 0.5
            critic_loss_value, per_term = aux_critic_losses(critic_terms[:original_size], critic[:, self.aux_critic_columns], self.aux_critic.widths, keep)
            loss = loss + self.config.aux_critic_coef * critic_loss_value
            aux_metrics = (*aux_metrics, critic_loss_value, *per_term)
        if getattr(self, "aux_touch_on", False):
            # Collision within the next window
            if getattr(self, "aux_touch_own", False) and touch is None:
                raise ValueError("the touch head beside the height decoder: this loss's forward does not return the touch logits")
            touch_logits = prediction if touch is None else touch
            touch_loss, touch_rel = aux_touch_loss(touch_logits[:original_size], minibatch[AUX_TOUCH_LABEL_KEY], minibatch[AUX_TOUCH_MASK_KEY],
                                                   float(self.config.aux_touch_pos_weight))
            loss = loss + float(self.config.aux_touch_coef) * touch_loss
            aux_metrics = (*aux_metrics, touch_loss, touch_rel)
        return loss, aux_metrics

    def _side_odometer_terms(self, loss, aux_metrics, increments, estimate, minibatch, dones, hidden=None):
        """Add the supervised loss of the learned odometer on the replayed rows to loss."""
        from forget_me_not.algorithms.ppo import odometer as odometer_module

        shape = (*dones.shape, -1)
        target = minibatch[odometer_module.TARGET_KEY].astype(jnp.float32).reshape(shape)
        if self.side_odometer.get("integrate", "sum") == "lt_pose":
            # Integrate episodes that began before the segment again from the true pose.
            increments, estimate = increments.reshape(shape), estimate.reshape(shape)
            _, started_col = self.actor.side_odometer_layout()
            carried = hidden[:, started_col] > 0.5
            estimate = odometer_module.lt_segment_anchored_estimate(increments, estimate, target, dones, carried)
            sum_loss, increment_loss = odometer_module.lt_pose_losses(increments, estimate, target, dones, self.side_odometer["increment_scale"])
            odometer_loss = self.side_odometer["sum_coef"] * sum_loss + self.side_odometer["increment_coef"] * increment_loss
            return loss + odometer_loss, (*aux_metrics, odometer_loss, sum_loss, increment_loss)
        loss_of = odometer_module.pose_losses if self.side_odometer.get("integrate", "sum") == "pose" else odometer_module.losses
        increments, estimate = increments.reshape(shape), estimate.reshape(shape)
        estimate = odometer_module.segment_anchored_estimate(increments, estimate, target, dones, hidden[:, -1] > 0.5, self.actor.odometer_core.start)
        sum_loss, increment_loss = loss_of(increments, estimate, target, dones, self.side_odometer["increment_scale"])
        odometer_loss = self.side_odometer["sum_coef"] * sum_loss + self.side_odometer["increment_coef"] * increment_loss
        return loss + odometer_loss, (*aux_metrics, odometer_loss, sum_loss, increment_loss)

    def _side_odometer_start(self, rows):
        if self.side_odometer is None or self.side_odometer.get("start", "home") != "pose":
            return None
        from forget_me_not.algorithms.ppo import odometer as odometer_module

        if odometer_module.START_KEY not in rows:
            raise ValueError("OdometerConfig.start 'pose' replays the start poses the JAX rollout stored (odometer.START_KEY): this batch has none")
        return rows[odometer_module.START_KEY].astype(jnp.float32)

    def critic_loss(self, parameters, minibatch, key=None):
        if self.critic_memory:
            return self.memory_critic_loss(parameters, minibatch, key)
        observations, returns = minibatch["critic_obs"], minibatch["returns"]
        if self.mirror_append:
            observations = jnp.concatenate((observations, self.mirror(observations, "critic_obs")))
            returns = jnp.tile(returns, 2)
        values = self.value(parameters, observations, key)
        value_losses = jnp.square(values - returns)
        value_loss = jnp.mean(value_losses)
        return self.config.value_loss_coef * value_loss, value_loss

    def optimizer_step(self, state, gradients, learning_rate, optimizer_config):
        # This head's gradient is clipped on its own to leave the policy's clipping unchanged.
        selection_head = None
        if isinstance(gradients, dict) and isinstance(gradients.get("network"), dict) and "selection_head" in gradients["network"]:
            selection_head = gradients["network"]["selection_head"]
            gradients = {**gradients, "network": {key: value for key, value in gradients["network"].items() if key != "selection_head"}}
        gradients = self._clipped(gradients)
        if selection_head is not None:
            head_scale = jnp.minimum(1.0, self.config.max_grad_norm / (optax.global_norm(selection_head) + 1e-6))
            gradients = {**gradients, "network": {**gradients["network"], "selection_head": selection_head * head_scale}}
        return self._apply_update(state, gradients, learning_rate, optimizer_config)

    def _clipped(self, gradients):
        if getattr(self, "side_odometer", None) is not None and isinstance(gradients, dict) and "network" in gradients:
            # Clip the learned odometer's gradient on its own to keep the policy's step unchanged.
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            network, odometer = odometer_module.split_network(gradients["network"])
            scale = jnp.minimum(1.0, self.config.max_grad_norm / (optax.global_norm({**gradients, "network": network}) + 1e-6))
            odometer_scale = jnp.minimum(1.0, self.config.max_grad_norm / (optax.global_norm(odometer) + 1e-6))
            gradients = {name: (jax.tree.map(lambda gradient: gradient * scale, tree) if name != "network" else
                                {key: value * (odometer_scale if key.startswith(odometer_module.PREFIX) else scale) for key, value in tree.items()})
                         for name, tree in gradients.items()}
        else:
            scale = jnp.minimum(1.0, self.config.max_grad_norm / (optax.global_norm(gradients) + 1e-6))
            gradients = jax.tree.map(lambda gradient: gradient * scale, gradients)
        return gradients

    def _apply_update(self, state, gradients, learning_rate, optimizer_config):
        if optimizer_config._target_ != "torch.optim.AdamW":
            gradients = jax.tree.map(lambda gradient, parameter: gradient + optimizer_config.weight_decay * parameter, gradients, state.parameters)
        if optimizer_config._target_ == "torch.optim.SGD":
            updates, optimizer = gradients, state.optimizer
        else:
            updates, optimizer = self.adam.update(gradients, state.optimizer, state.parameters)
        if optimizer_config._target_ == "torch.optim.AdamW":
            updates = jax.tree.map(lambda update, parameter: update + optimizer_config.weight_decay * parameter, updates, state.parameters)
        parameters = jax.tree.map(lambda parameter, update: parameter - learning_rate * update, state.parameters, updates)
        return OptimizerState(parameters, optimizer)

    def gradients(self, actor_parameters, critic_parameters, batch, initial_hidden, indices, key, teacher_parameters=None):
        advantages = batch["advantages"][:, indices] if self.actor.recurrent else batch["advantages"][indices]
        if self.axis_name is None:
            mean_advantage, std_advantage = jnp.mean(advantages), jnp.std(advantages)
        else:
            mean_advantage = jax.lax.pmean(jnp.mean(advantages), self.axis_name)
            std_advantage = jnp.sqrt(jax.lax.pmean(jnp.mean(jnp.square(advantages - mean_advantage)), self.axis_name))

        def accumulate(carry, inputs):
            actor_gradients, critic_gradients, totals = carry
            chunk_index, chunk_indices = inputs
            if self.actor.recurrent:
                minibatch = {name: array[:, chunk_indices].reshape((-1,) + array.shape[2:]) for name, array in batch.items()}
                hidden, dones = initial_hidden[chunk_indices], self.replay_resets(batch)[:, chunk_indices]
            else:
                minibatch = {name: array[chunk_indices] for name, array in batch.items()}
                hidden, dones = initial_hidden, None
            minibatch = float32_observations(minibatch)
            if self.symmetry_replace is not None:
                minibatch, hidden = self.mirror_replace(minibatch, hidden, jax.random.fold_in(jax.random.fold_in(key, MIRROR_REPLACE_FOLD), chunk_index))
            minibatch["advantages"] = (minibatch["advantages"] - mean_advantage) / (std_advantage + 1e-8)
            actor_key, critic_key = jax.random.split(jax.random.fold_in(key, chunk_index))
            if self.split_all_reduce():
                (critic_loss, value_loss), critic_gradient = jax.value_and_grad(self.critic_loss, has_aux=True)(critic_parameters, minibatch, critic_key)
                critic_gradient = jax.lax.pmean(critic_gradient, self.axis_name)
                (_, actor_metrics), actor_gradient = jax.value_and_grad(self.actor_loss, has_aux=True)(actor_parameters, minibatch, hidden, dones, False, actor_key, teacher_parameters)
                return (jax.tree.map(jnp.add, actor_gradients, actor_gradient), jax.tree.map(jnp.add, critic_gradients, critic_gradient), totals + jnp.concatenate((value_loss[None], actor_metrics, critic_loss[None]))), None
            (_, actor_metrics), actor_gradient = jax.value_and_grad(self.actor_loss, has_aux=True)(actor_parameters, minibatch, hidden, dones, False, actor_key, teacher_parameters)
            (critic_loss, value_loss), critic_gradient = jax.value_and_grad(self.critic_loss, has_aux=True)(critic_parameters, minibatch, critic_key)
            return (jax.tree.map(jnp.add, actor_gradients, actor_gradient), jax.tree.map(jnp.add, critic_gradients, critic_gradient), totals + jnp.concatenate((value_loss[None], actor_metrics, critic_loss[None]))), None

        gradients_and_metrics, _ = jax.lax.scan(accumulate, (jax.tree.map(jnp.zeros_like, actor_parameters), jax.tree.map(jnp.zeros_like, critic_parameters), jnp.zeros(self.gradient_metric_count)), (jnp.arange(self.options.gradient_microbatches), indices.reshape(self.options.gradient_microbatches, -1)))
        return jax.tree.map(lambda array: array / self.options.gradient_microbatches, gradients_and_metrics)

    def apply_gradients(self, actor_state, critic_state, actor_gradients, critic_gradients, update_index):
        learning_rates = scheduled_learning_rates(self.config, update_index)
        new_actor = self.optimizer_step(actor_state, actor_gradients, learning_rates[0], self.config.actor_optimizer)
        if self.noise_std_project:
            new_actor = self.project_log_std(new_actor)
        return new_actor, self.optimizer_step(critic_state, critic_gradients, learning_rates[1], self.config.critic_optimizer), learning_rates

    def prepare_batch(self, batch):
        steps, envs = batch["dones"].shape
        if getattr(self, "aux_touch_on", False):
            label, mask = aux_touch_labels(batch[AUX_TOUCH_FLAGS_KEY], batch["dones"], int(self.config.aux_touch_window_steps))
            batch = {**batch, AUX_TOUCH_LABEL_KEY: label, AUX_TOUCH_MASK_KEY: mask}
        sample_count = envs if self.actor.recurrent else steps * envs
        assert self.options.gradient_microbatches > 0 and sample_count % (self.config.num_mini_batches * self.options.gradient_microbatches) == 0, "Minibatches/chunks must evenly divide samples, or whole trajectories for a memory backbone."
        if not self.actor.recurrent:
            batch = {name: array.reshape((sample_count,) + array.shape[2:]) for name, array in batch.items()}
        return batch, sample_count

    def minibatch_indices(self, key, epoch_index, sample_count):
        return jax.random.permutation(jax.random.fold_in(key, epoch_index), sample_count).reshape(self.config.num_mini_batches, -1)

    def split_all_reduce(self):
        """Return whether the critic's gradient is all-reduced during the actor's backward pass."""
        if self.axis_name is None or not speed_switches.on("HOLOSOMA_SPLIT_ALLREDUCE"):
            return False
        if self.options.gradient_microbatches != 1:
            return False
        return True

    def all_reduce(self, actor_gradients, critic_gradients, metrics):
        if speed_switches.on("HOLOSOMA_ALLREDUCE_BF16") and not self.split_all_reduce():
            device_square = sum(jnp.sum(jnp.square(gradient)) for gradient in jax.tree.leaves(actor_gradients))
            low = jax.tree.map(lambda gradient: gradient.astype(jnp.bfloat16), (actor_gradients, critic_gradients))
            low, metrics, device_square = jax.lax.pmean((low, metrics, device_square), self.axis_name)
            actor_gradients, critic_gradients = jax.tree.map(lambda gradient: gradient.astype(jnp.float32), low)
            global_square = sum(jnp.sum(jnp.square(gradient)) for gradient in jax.tree.leaves(actor_gradients))
            return actor_gradients, critic_gradients, jnp.concatenate((metrics, jnp.stack((device_square, global_square))))
        if self.split_all_reduce():
            device_square = sum(jnp.sum(jnp.square(gradient)) for gradient in jax.tree.leaves(actor_gradients))
            # The barrier keeps XLA from merging the two all-reduces into one.
            actor_gradients, critic_gradients = jax.lax.optimization_barrier((actor_gradients, critic_gradients))
            actor_gradients, metrics, device_square = jax.lax.pmean((actor_gradients, metrics, device_square), self.axis_name)
            global_square = sum(jnp.sum(jnp.square(gradient)) for gradient in jax.tree.leaves(actor_gradients))
            return actor_gradients, critic_gradients, jnp.concatenate((metrics, jnp.stack((device_square, global_square))))
        device_square = sum(jnp.sum(jnp.square(gradient)) for gradient in jax.tree.leaves(actor_gradients))
        actor_gradients, critic_gradients, metrics, device_square = jax.lax.pmean((actor_gradients, critic_gradients, metrics, device_square), self.axis_name)
        global_square = sum(jnp.sum(jnp.square(gradient)) for gradient in jax.tree.leaves(actor_gradients))
        return actor_gradients, critic_gradients, jnp.concatenate((metrics, jnp.stack((device_square, global_square))))

    def recomputed_log_probs(self, actor_parameters, batch, initial_hidden, key):
        chunks = self.config.num_mini_batches * self.options.gradient_microbatches
        recurrent = self.actor.recurrent
        resets = self.replay_resets(batch) if recurrent else None
        count = batch["dones"].shape[1] if recurrent else batch["actions_log_prob"].shape[0]
        size = count // chunks

        def chunk(index):
            start = index * size
            if recurrent:
                minibatch = {name: jax.lax.dynamic_slice_in_dim(array, start, size, axis=1).reshape((-1,) + array.shape[2:]) for name, array in batch.items()}
                hidden = jax.lax.dynamic_slice_in_dim(initial_hidden, start, size, axis=0)
                dones = jax.lax.dynamic_slice_in_dim(resets, start, size, axis=1)
            else:
                minibatch = {name: jax.lax.dynamic_slice_in_dim(array, start, size, axis=0) for name, array in batch.items()}
                hidden, dones = initial_hidden, None
            minibatch = float32_observations(minibatch)
            outputs = self._actor_outputs(actor_parameters, minibatch, minibatch["actor_obs"], hidden, dones, jax.random.fold_in(key, index))
            rows = minibatch["actions"].shape[0]
            return self.log_probability(outputs["mean"][:rows], outputs["log_std"], minibatch["actions"])

        log_probs = jax.lax.map(chunk, jnp.arange(chunks))
        stored = batch["actions_log_prob"]
        if recurrent:
            # [chunks, steps * size] -> [steps, envs]
            log_probs = log_probs.reshape(chunks, stored.shape[0], size).transpose(1, 0, 2).reshape(stored.shape)
        return log_probs.reshape(stored.shape).astype(stored.dtype)

    def update(self, actor_state, critic_state, previous_actor_state, batch, initial_hidden, key, iteration, learning_rates, teacher_parameters=None, accept_kl=None):
        """Run one PPO update with its KL rollback. accept_kl keeps a finite update at any KL."""
        batch, sample_count = self.prepare_batch(batch)
        nr_updates = self.config.num_learning_epochs * self.config.num_mini_batches
        # Compute the old log-probabilities again at the start of the update for the loss.
        recomputed = self.recomputed_log_probs(actor_state.parameters, batch, initial_hidden, jax.random.fold_in(key, RECOMPUTE_FOLD))
        old_log_prob_metrics = ratio_metrics(recomputed.astype(jnp.float32) - batch["actions_log_prob"].astype(jnp.float32), self.config.clip_param)
        if self.axis_name is not None:
            old_log_prob_metrics = jax.lax.pmean(old_log_prob_metrics, self.axis_name)
        batch = {**batch, "actions_log_prob": recomputed}

        def epoch(carry, epoch_index):
            indices = self.minibatch_indices(key, epoch_index, sample_count)

            def minibatch_step(carry, inputs):
                actor_state, critic_state, totals, learning_rates = carry
                index, indices = inputs
                update_index = iteration * nr_updates + epoch_index * self.config.num_mini_batches + index
                actor_gradients, critic_gradients, metrics = self.gradients(actor_state.parameters, critic_state.parameters, batch, initial_hidden, indices, jax.random.fold_in(key, update_index + nr_updates), teacher_parameters)
                if self.axis_name is not None:
                    actor_gradients, critic_gradients, metrics = self.all_reduce(actor_gradients, critic_gradients, metrics)
                actor_state, critic_state, learning_rates = self.apply_gradients(actor_state, critic_state, actor_gradients, critic_gradients, update_index)
                return (actor_state, critic_state, totals + metrics, learning_rates), None

            return jax.lax.scan(minibatch_step, carry, (jnp.arange(self.config.num_mini_batches), indices))[0], None

        (new_actor, new_critic, totals, learning_rates), _ = jax.lax.scan(epoch, (actor_state, critic_state, jnp.zeros(self.update_metric_count), learning_rates), jnp.arange(self.config.num_learning_epochs))
        metrics = totals / nr_updates
        metrics = jnp.concatenate((metrics, old_log_prob_metrics))
        finite = all_finite(metrics) & all_finite(new_actor.parameters) & all_finite(new_critic.parameters)
        new_critic = jax.lax.cond(finite, lambda: new_critic, lambda: critic_state)
        if self.config.kl_rollback_threshold is None:
            new_actor = jax.lax.cond(finite, lambda: new_actor, lambda: actor_state)
        rollback = ~finite
        if self.config.kl_rollback_threshold is not None:
            if accept_kl is None:
                rollback = (~jnp.isfinite(metrics[3])) | (metrics[3] > self.config.kl_rollback_threshold)
            else:
                rollback = (~jnp.isfinite(metrics[3])) | ((metrics[3] > self.config.kl_rollback_threshold) & ~accept_kl)
            rollback = rollback | ~finite
            new_actor = jax.lax.cond(rollback, lambda: previous_actor_state, lambda: new_actor)
        previous_actor_state = jax.lax.cond(rollback, lambda: previous_actor_state, lambda: actor_state)
        return new_actor, new_critic, previous_actor_state, metrics, rollback, learning_rates

    def stored_teacher_action(self, batch):
        if TEACHER_ACTION_KEY not in batch:
            raise ValueError(f"this learner's teacher is a memory backbone: its actions along the rollout must be in the batch as {TEACHER_ACTION_KEY!r} "
                             "(JaxRollout.with_teacher_actions -> JaxPPO.teacher_actions, the JAX-environment driver)")
        return batch[TEACHER_ACTION_KEY]

    def teacher_actions(self, teacher_parameters, critic_obs, dones, hidden, chunks=1):
        """Return (actions [steps, envs, actions], memory) of a teacher with memory on a rollout."""
        if not self.teacher_recurrent:
            raise ValueError("teacher_actions labels the rollout for a recurrent teacher; a feed-forward teacher acts row by row")
        steps, envs = dones.shape
        if chunks == 1:
            actions, hidden = self.teacher.sequence_action(teacher_parameters, float32_array(critic_obs), dones, hidden)
            return jax.lax.stop_gradient(actions), jax.lax.stop_gradient(hidden)
        if envs % chunks:
            raise ValueError(f"teacher_actions: {envs} environments do not split into {chunks} chunks")
        size = envs // chunks

        def chunk(index):
            chunk_observations = float32_array(jax.lax.dynamic_slice_in_dim(critic_obs, index * size, size, axis=1))
            chunk_dones = jax.lax.dynamic_slice_in_dim(dones, index * size, size, axis=1)
            chunk_hidden = jax.lax.dynamic_slice_in_dim(hidden, index * size, size, axis=0)
            return self.teacher.sequence_action(teacher_parameters, chunk_observations, chunk_dones, chunk_hidden)

        # actions: [chunks, steps, size, actions], hidden: [chunks, size, state_dim]
        actions, hidden = jax.lax.map(chunk, jnp.arange(chunks))
        actions = jnp.moveaxis(actions, 0, 1).reshape((steps, envs, actions.shape[-1]))
        return jax.lax.stop_gradient(actions), jax.lax.stop_gradient(hidden.reshape((envs, hidden.shape[-1])))

    def rebuild_hidden(self, parameters, observations, dones, key=None, initial=None, odometer_start=None, keep=None):
        """Return the memory after a replay of observations [steps, envs, obs] from initial."""
        hidden = jnp.zeros((dones.shape[1], self.actor.state_dim), dtype=jnp.float32) if initial is None else initial.astype(jnp.float32)
        with self._keep_context(keep):
            if odometer_start is not None:
                return self.actor.forward(parameters["network"], observations.reshape(-1, observations.shape[-1]), hidden, dones, key,
                                          odometer_start=odometer_start.reshape(-1, odometer_start.shape[-1]))[1]
            return self.actor.forward(parameters["network"], observations.reshape(-1, observations.shape[-1]), hidden, dones, key)[1]

    def rebuild_hidden_rows(self, parameters, observations, dones, key, rows, into=None, initial=None, keep=None):
        """Run rebuild_hidden in chunks of rows environments and write into one buffer."""
        envs = dones.shape[1]
        if initial is not None and into is not None and initial is into:
            raise ValueError("rebuild_hidden_rows: `into` is donated and overwritten, it cannot also be the `initial` state the replay reads")
        rebuilt = jnp.zeros((envs, self.actor.state_dim), dtype=jnp.float32) if into is None else into
        for index, start in enumerate(range(0, envs, rows)):
            stop = min(start + rows, envs)
            chunk = self.rebuild_hidden(parameters, observations[:, start:stop], dones[:, start:stop], None if key is None else jax.random.fold_in(key, index),
                                        None if initial is None else initial[start:stop], keep=None if keep is None else keep[:, start:stop])
            rebuilt = self._write_rows(rebuilt, chunk, jnp.asarray(start, dtype=jnp.int32))
        return rebuilt

    def _write_rows(self, buffer, rows, start):
        return jax.lax.dynamic_update_slice_in_dim(buffer, rows, start, axis=0)

    def rebuild_hidden_chunked(self, parameters, observations, dones, key=None, chunks=1, initial=None, odometer_start=None, keep=None):
        steps, envs = dones.shape
        size = envs // chunks

        # Slice each chunk inside the map, because a transposed copy would double the peak memory.
        def chunk(index):
            chunk_observations = float32_array(jax.lax.dynamic_slice_in_dim(observations, index * size, size, axis=1))
            chunk_dones = jax.lax.dynamic_slice_in_dim(dones, index * size, size, axis=1)
            chunk_key = None if key is None else jax.random.fold_in(key, index)
            chunk_initial = None if initial is None else jax.lax.dynamic_slice_in_dim(initial, index * size, size, axis=0)
            chunk_keep = {} if keep is None else {"keep": jax.lax.dynamic_slice_in_dim(keep, index * size, size, axis=1)}
            if odometer_start is not None:
                chunk_start = jax.lax.dynamic_slice_in_dim(odometer_start, index * size, size, axis=1)
                return self.rebuild_hidden(parameters, chunk_observations, chunk_dones, chunk_key, chunk_initial, odometer_start=chunk_start, **chunk_keep)
            return self.rebuild_hidden(parameters, chunk_observations, chunk_dones, chunk_key, chunk_initial, **chunk_keep)

        return jax.lax.map(chunk, jnp.arange(chunks)).reshape(envs, self.actor.state_dim)

    def _keep_argument(self, batch):
        if not self.replay_masks:
            return {}
        from forget_me_not.algorithms.ppo.jax_memory_backbones.forget_me_not_memory import REPLAY_MASK_KEY

        if REPLAY_MASK_KEY not in batch:
            raise ValueError("txl_replay_masks: the batch carries no rollout keep decisions (the JAX rollout stores them)")
        return {"keep": batch[REPLAY_MASK_KEY]}

    def scan_update(
        self,
        actor_state,
        critic_state,
        previous_actor_state,
        hidden,
        batch,
        initial_hidden,
        last_values,
        key,
        iteration,
        learning_rates,
        rebuild_chunks=1,
        teacher_parameters=None,
        accept_kl=None,
    ):
        """Run GAE, the update and the memory rebuild after a rollback in one compiled program.
        batch holds rewards in place of returns and advantages."""
        returns, advantages = self.gae(batch["rewards"], batch["values"], batch["dones"], last_values)
        batch = {name: array for name, array in batch.items() if name != "rewards"}
        batch["returns"], batch["advantages"] = returns, advantages
        update_key, hidden_key = jax.random.split(key)
        actor_state, critic_state, previous_actor_state, metrics, rollback, learning_rates = self.update(
            actor_state,
            critic_state,
            previous_actor_state,
            batch,
            initial_hidden,
            update_key,
            iteration,
            learning_rates,
            teacher_parameters,
            accept_kl,
        )
        if self.side_odometer is not None:
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            errors = jnp.stack(odometer_module.side_rollout_errors(self.side_odometer, batch[odometer_module.ESTIMATE_KEY], batch[odometer_module.TARGET_KEY]))
            metrics = jnp.concatenate((metrics, jax.lax.pmean(errors, self.axis_name) if self.axis_name is not None else errors))
        # After a rollback, compute the memory again with the restored parameters.
        if self.actor.recurrent and self.config.kl_rollback_threshold is not None:
            hidden = jax.lax.cond(
                rollback,
                lambda: self.rebuild_hidden_chunked(
                    actor_state.parameters,
                    batch["actor_obs"],
                    self.replay_resets(batch),
                    hidden_key,
                    chunks=rebuild_chunks,
                    initial=initial_hidden,
                    **({} if self._side_odometer_start(batch) is None else {"odometer_start": self._side_odometer_start(batch)}),
                    **self._keep_argument(batch),
                ),
                lambda: hidden,
            )
        return actor_state, critic_state, previous_actor_state, metrics, rollback, learning_rates, hidden
