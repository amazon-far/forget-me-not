from __future__ import annotations

import dataclasses
import itertools
import math
import os
from copy import deepcopy
from typing import TypedDict

import torch
import torch.distributed as dist
import torch.nn.functional as F
from loguru import logger
from rich.console import Console
from torch import nn
from torch.utils.tensorboard import SummaryWriter as TensorboardSummaryWriter

from holosoma.agents.base_algo.base_algo import BaseAlgo
from holosoma.agents.callbacks.base_callback import RLEvalCallback
from forget_me_not.algorithms.modules.augmentation_utils import SymmetryUtils
from forget_me_not.algorithms.modules.cnn_observation_encoder import CNNObservationEncoder
from forget_me_not.algorithms.modules.data_utils import RolloutStorage
from forget_me_not.algorithms.modules.logging_utils import LoggingHelper
from forget_me_not.algorithms.modules.memory import AUX_STATIONARY_SPEED, AuxCriticTarget, AuxMovingTarget, AuxOdometryTarget, AuxStationaryTarget, AuxTerrainTarget, MemoryModule
from forget_me_not.algorithms.modules.module_utils import setup_ppo_actor_module, setup_ppo_critic_module
from holosoma.config_types.algo import PPOConfig
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.utils.helpers import instantiate
from holosoma.utils.inference_helpers import (
    attach_onnx_metadata,
    export_motion_and_policy_as_onnx,
    export_policy_as_onnx,
    get_command_ranges_from_env,
    get_control_gains_from_config,
    get_urdf_text_from_robot_config,
)

console = Console()


def clipped_surrogate(advantages: torch.Tensor, ratio: torch.Tensor, clip_param: float, clip_param_outer: float | None):
    clipped = torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param)
    outer = ratio if clip_param_outer is None else torch.clamp(ratio, 1.0 - clip_param_outer, 1.0 + clip_param_outer)
    loss = torch.maximum(-advantages * outer, -advantages * clipped)
    return loss, (ratio != clipped).float().mean(), (ratio != outer).float().mean()


def aux_terrain_losses(prediction: torch.Tensor, target: torch.Tensor, front: torch.Tensor, behind: torch.Tensor):
    error = (prediction - target).square()
    return error.mean(), error[:, front].mean(), error[:, behind].mean()


def aux_moving_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (prediction - target).square().mean()


def aux_stationary_target(critic_obs: torch.Tensor, target: AuxStationaryTarget) -> torch.Tensor:
    """Return the standing flag, 1 where the planar base speed is below AUX_STATIONARY_SPEED."""
    forward = critic_obs[:, target.column] / target.scale
    lateral = critic_obs[:, target.column + 1] / target.lateral_scale
    return (forward.square() + lateral.square() < AUX_STATIONARY_SPEED**2).to(critic_obs.dtype)


def aux_stationary_loss(logits: torch.Tensor, standing: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, standing)


def project_log_std_(actor: nn.Module) -> None:
    low = math.log(actor.min_noise_std) if actor.min_noise_std is not None else None
    high = math.log(actor.max_noise_std) if actor.max_noise_std is not None else None
    if low is None and high is None:
        return
    with torch.no_grad():
        actor.log_std.clamp_(min=low, max=high)


def teacher_loss(mean: torch.Tensor, teacher_action: torch.Tensor) -> torch.Tensor:
    return (mean - teacher_action).square().sum(dim=-1).mean()


def check_actor_objective(config: PPOConfig) -> None:
    problems = []
    surrogate = config.actor_surrogate_coef
    if surrogate < 0.0:
        problems.append(f"actor_surrogate_coef must be >= 0, got {surrogate}")
    if surrogate == 0.0 and config.teacher_coef <= 0.0:
        problems.append("actor_surrogate_coef 0 without a teacher (teacher_coef 0): nothing would train the policy")
    if config.deterministic_rollout:
        if surrogate != 0.0:
            problems.append(
                f"deterministic_rollout with actor_surrogate_coef {surrogate}: a rollout that does not explore gives the "
                "surrogate no policy gradient; set actor_surrogate_coef 0 and train the actor with teacher_coef"
            )
        if config.kl_rollback_threshold is not None:
            problems.append(
                f"deterministic_rollout with kl_rollback_threshold {config.kl_rollback_threshold}: the KL is read at the old "
                "mean, not at samples of the old policy, and must not roll an update back; set kl_rollback_threshold null"
            )
        if config.entropy_coef != 0.0:
            problems.append(
                f"deterministic_rollout with entropy_coef {config.entropy_coef}: nothing samples from the noise std, so the "
                "bonus would only inflate it; set entropy_coef 0"
            )
    if problems:
        raise ValueError("the actor objective (PPOConfig.actor_surrogate_coef / deterministic_rollout) cannot train:\n  " + "\n  ".join(problems))


def check_noise_std_bound(config: PPOConfig) -> None:
    bound = getattr(config, "noise_std_bound", "clamp")
    if bound not in ("clamp", "project"):
        raise ValueError(f"PPOConfig.noise_std_bound: {bound!r} is neither 'clamp' nor 'project'")
    actor = config.module_dict.actor
    if bound == "project" and actor.min_noise_std is None and actor.max_noise_std is None:
        raise ValueError("PPOConfig.noise_std_bound 'project' needs an actor noise bound (ModuleConfig.min_noise_std / max_noise_std)")


def configure_noise_std_bound(actor: nn.Module, config: PPOConfig) -> None:
    if getattr(config, "noise_std_bound", "clamp") == "project":
        actor.noise_std_pass_gradient = True


def check_kl_rollback_streak_backend(config: PPOConfig) -> None:
    if getattr(config, "kl_rollback_max_streak", None) is not None and config.backend != "jax":
        raise NotImplementedError("kl_rollback_max_streak is implemented on the JAX-environment driver only (forget_me_not.environments.jax.rollout). "
                                  "Set algo.config.backend: jax")


def check_aux_stationary_coef(config: PPOConfig) -> None:
    actor = config.module_dict.actor
    if getattr(config, "aux_stationary_coef", 0.0) > 0.0 and not getattr(actor, "aux_standing_head", False):
        raise ValueError("aux_stationary_coef > 0 needs module_dict.actor.aux_standing_head: there is no standing head to train.")


def check_aux_odometry_closure_coef(config: PPOConfig) -> None:
    if getattr(config, "aux_odometry_closure_coef", 0.0) <= 0.0:
        return
    actor = config.module_dict.actor
    if not getattr(actor, "aux_odometry_head", 0) or getattr(config, "aux_odometry_coef", 0.0) <= 0.0:
        raise ValueError("aux_odometry_closure_coef > 0 needs module_dict.actor.aux_odometry_head and aux_odometry_coef > 0: "
                         "the closure constrains the sum of a velocity estimate that the per-step loss trains.")
    if getattr(actor, "aux_standing_head", False) and getattr(config, "aux_stationary_coef", 0.0) <= 0.0:
        raise ValueError("aux_odometry_closure_coef > 0 with aux_standing_head needs aux_stationary_coef > 0: "
                         "the closure integrates the gated steps, and an untrained head halves them.")


def aux_odometry_target(critic_obs: torch.Tensor, target: AuxOdometryTarget) -> torch.Tensor:
    """Return the forward base velocity [rows], or the forward and lateral one [rows, 2], in m/s."""
    forward = critic_obs[:, target.column] / target.scale
    if not target.lateral_scale:
        return forward
    return torch.stack((forward, critic_obs[:, target.column + 1] / target.lateral_scale), dim=-1)


def aux_odometry_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    squares = (prediction - target).square()
    return squares.mean() if squares.dim() == 1 else squares.sum(dim=-1).mean()


def odometry_closure_loss(error: torch.Tensor, dones: torch.Tensor, dt: float) -> torch.Tensor:
    """Return the mean squared time integral of the velocity error, restarted at episode ends."""
    keep = (~dones.bool()).to(error.dtype)
    if error.dim() == 3:
        keep = keep[..., None]  # [T, B, 1]
    accumulated = torch.zeros_like(error[0])
    squares = []
    for step in range(error.shape[0]):
        accumulated = accumulated + dt * error[step]
        squares.append(accumulated.square())
        accumulated = accumulated * keep[step]
    squares = torch.stack(squares)
    return squares.mean() if error.dim() == 2 else squares.sum(dim=-1).mean()


class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    def __init__(self, shape, device, eps=1e-2, until=None):
        super().__init__()
        self.eps = eps
        self.until = until
        self.device = device
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0).to(device))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long).to(device))

    @torch.no_grad()
    def forward(self, x: torch.Tensor, center: bool = True, update: bool = True) -> torch.Tensor:
        if x.shape[1:] != self._mean.shape[1:]:
            raise ValueError(f"Expected input of shape (*,{self._mean.shape[1:]}), got {x.shape}")

        if self.training and update:
            self.update(x)
        if center:
            return (x - self._mean) / (self._std + self.eps)
        return x / (self._std + self.eps)

    @torch.jit.unused
    def update(self, x):
        if self.until is not None and self.count >= self.until:
            return

        if dist.is_available() and dist.is_initialized():
            local_batch_size = x.shape[0]
            world_size = dist.get_world_size()
            global_batch_size = world_size * local_batch_size

            x_shifted = x - self._mean
            local_sum_shifted = torch.sum(x_shifted, dim=0, keepdim=True)
            local_sum_sq_shifted = torch.sum(x_shifted.pow(2), dim=0, keepdim=True)

            stats_to_sync = torch.cat([local_sum_shifted, local_sum_sq_shifted], dim=0)
            dist.all_reduce(stats_to_sync, op=dist.ReduceOp.SUM)
            global_sum_shifted, global_sum_sq_shifted = stats_to_sync

            batch_mean_shifted = global_sum_shifted / global_batch_size
            batch_var = global_sum_sq_shifted / global_batch_size - batch_mean_shifted.pow(2)
            batch_mean = batch_mean_shifted + self._mean
        else:
            global_batch_size = x.shape[0]
            batch_mean = torch.mean(x, dim=0, keepdim=True)
            batch_var = torch.var(x, dim=0, keepdim=True, unbiased=False)

        new_count = self.count + global_batch_size

        delta = batch_mean - self._mean
        self._mean.copy_(self._mean + delta * (global_batch_size / new_count))

        delta2 = batch_mean - self._mean
        m_a = self._var * self.count
        m_b = batch_var * global_batch_size
        M2 = m_a + m_b + delta2.pow(2) * (self.count * global_batch_size / new_count)
        self._var.copy_(M2 / new_count)
        self._std.copy_(self._var.sqrt())
        self.count.copy_(new_count)


class Minibatch(TypedDict):
    """A minibatch of data for training a PPO agent."""

    actor_obs: torch.Tensor
    """The observation of the actor.

    Shape: (mini_batch_size, actor_obs_dim), dtype: torch.float32
    """

    critic_obs: torch.Tensor
    """The observation of the critic.

    Shape: (mini_batch_size, critic_obs_dim), dtype: torch.float32
    """

    actions: torch.Tensor
    """The actions taken by the agent.

    Shape: (mini_batch_size, num_act), dtype: torch.float32
    """

    rewards: torch.Tensor
    """The rewards received from the environment.

    Shape: (mini_batch_size, 1), dtype: torch.float32
    """

    dones: torch.Tensor
    """Whether each episode is done after taking the action.

    Shape: (mini_batch_size, 1), dtype: torch.bool
    """

    values: torch.Tensor
    """The value estimates from the critic.

    Shape: (mini_batch_size, 1), dtype: torch.float32
    """

    returns: torch.Tensor
    """The computed (unnormalized) returns for each step.

    The returns are computed following Generalized Advantage Estimation (GAE).

    Shape: (mini_batch_size, 1), dtype: torch.float32
    """

    advantages: torch.Tensor
    """The raw advantages for each step, normalized within each training minibatch.

    The advantages are computed following Generalized Advantage Estimation (GAE).

    Shape: (mini_batch_size, 1), dtype: torch.float32
    """

    actions_log_prob: torch.Tensor
    """The log probabilities of the actions.

    Shape: (mini_batch_size, 1), dtype: torch.float32
    """

class MemoryPPO(BaseAlgo):
    config: PPOConfig

    def __init__(self, env: BaseTask, config: PPOConfig, log_dir, device="cpu", multi_gpu_cfg: dict | None = None):
        super().__init__(env, config, device, multi_gpu_cfg)
        self.log_dir = log_dir
        self.writer = TensorboardSummaryWriter(log_dir=self.log_dir, flush_secs=10)
        self.logging_helper = LoggingHelper(
            self.writer,
            self.log_dir,
            device=self.device,
            num_envs=self.env.num_envs,
            num_steps_per_env=self.config.num_steps_per_env,
            num_learning_iterations=self.config.num_learning_iterations,
            is_main_process=self.is_main_process,
            num_gpus=self.gpu_world_size,
        )

        self._init_config()

        self.current_learning_iteration = 0
        self.previous_policy_state = None
        self.policy_rollback_count = 0
        self.eval_callbacks: list[RLEvalCallback] = []
        _ = self.env.reset_all()

    def _init_config(self) -> None:
        self.bf16_mixed_precision = self.config.bf16_mixed_precision and self.device.startswith("cuda")
        self.algo_obs_dim_dict = self.env.observation_manager.get_obs_dims()

        # Observation manager system - history is defined per-module in module_dict
        assert self.env.observation_manager is not None
        self.algo_history_length_dict = {
            "actor_obs": self.env.observation_manager.cfg.groups["actor_obs"].history_length,
            "critic_obs": self.env.observation_manager.cfg.groups["critic_obs"].history_length,
        }

        self.num_act = self.env.action_manager.total_action_dim

        self.actor_learning_rate = self.config.actor_learning_rate
        self.critic_learning_rate = self.config.critic_learning_rate

        # Observation related Config
        self.use_symmetry = self.config.use_symmetry
        self.empirical_normalization = self.config.empirical_normalization
        self._init_obs_keys()
        self.aux_terrain_target: AuxTerrainTarget | None = None
        self.teacher = None
        self.aux_odometry_target: AuxOdometryTarget | None = None
        self.aux_stationary_target: AuxStationaryTarget | None = None
        self.aux_moving_target: AuxMovingTarget | None = None
        self.aux_critic_target: AuxCriticTarget | None = None

    def _init_obs_keys(self):
        self.actor_obs_keys = self.config.module_dict.actor.input_dim
        self.critic_obs_keys = self.config.module_dict.critic.input_dim

    def setup(self):
        logger.info("Setting up PPO")
        self._setup_models_and_optimizer()
        logger.info("Setting up Storage")
        self._setup_storage()

        if self.config.compile_mode is not None and self.device.startswith("cuda"):
            self._rollout_forward = torch.compile(self._rollout_forward, mode=self.config.compile_mode)
            self._compute_actor_loss = torch.compile(self._compute_actor_loss, mode=self.config.compile_mode)
            self._compute_critic_loss = torch.compile(self._compute_critic_loss, mode=self.config.compile_mode)
            self._compute_returns_and_advantages = torch.compile(self._compute_returns_and_advantages, fullgraph=True)

        # Log curriculum synchronization status for multi-GPU training
        if self.is_multi_gpu:
            if self.has_curricula_enabled():
                logger.info(f"Multi-GPU curriculum synchronization enabled across {self.gpu_world_size} GPUs")

    def _critic_module_config(self):
        """Return the critic's module config, with its own memory backbone under critic_memory."""
        from forget_me_not.algorithms.modules.critic_memory import check_critic_memory, check_critic_memory_tag, critic_memory_config

        mode = check_critic_memory(self.config)
        tag = check_critic_memory_tag(self.config)
        if tag is None:
            config = critic_memory_config(self.config.module_dict.actor, self.config.module_dict.critic, mode)
        else:
            config = critic_memory_config(self.config.module_dict.actor, self.config.module_dict.critic, mode, tag)
        if config is not self.config.module_dict.critic and getattr(self.config, "backend", "torch") != "jax":
            raise ValueError("PPOConfig.critic_memory: the memory critic trains in the JAX learner only (PPOConfig.backend jax)")
        return config

    def _setup_models_and_optimizer(self):
        check_actor_objective(self.config)
        check_kl_rollback_streak_backend(self.config)
        check_noise_std_bound(self.config)
        check_aux_stationary_coef(self.config)
        check_aux_odometry_closure_coef(self.config)
        obs_term_dims = {}
        obs_term_shapes = {}
        for module_config in (self.config.module_dict.actor, self.config.module_dict.critic):
            if module_config.observation_encoders:
                for group_name in module_config.input_dim:
                    obs_term_dims[group_name] = {
                        term_name: self.env.observation_manager._compute_term(group_name, term_name, term_config).shape[-1] * self.algo_history_length_dict[group_name]
                        for term_name, term_config in sorted(self.env.observation_manager.cfg.groups[group_name].terms.items())
                    }
                    if module_config.observation_encoder_type == "CNN":
                        if group_name not in obs_term_shapes:
                            obs_term_shapes[group_name] = {}
                        for term_name in module_config.observation_encoders:
                            if term_name in self.env.observation_manager.cfg.groups[group_name].terms:
                                term = self.env.observation_manager._term_instances[group_name][term_name]
                                obs_term_shapes[group_name][term_name] = (
                                    self.algo_history_length_dict[group_name] * int(getattr(term, "channels", 1)),
                                    *term.grid_shape,
                                )
        # A policy with a memory backbone always needs the term layout of its observation groups
        actor_config = self.config.module_dict.actor
        from forget_me_not.algorithms.modules.module_utils import MEMORY_MODULES

        if not actor_config.observation_encoders and actor_config.type in MEMORY_MODULES:
            for group_name in actor_config.input_dim:
                if group_name not in obs_term_dims and group_name in self.env.observation_manager.cfg.groups:
                    obs_term_dims[group_name] = {
                        term_name: self.env.observation_manager._compute_term(group_name, term_name, term_config).shape[-1] * self.algo_history_length_dict[group_name]
                        for term_name, term_config in sorted(self.env.observation_manager.cfg.groups[group_name].terms.items())
                    }
        if self.config.module_dict.actor.aux_terrain_decoder:
            self.aux_terrain_target = self._aux_terrain_target()
            self.aux_terrain_front = torch.tensor(self.aux_terrain_target.front, device=self.device, dtype=torch.long)
            self.aux_terrain_behind = torch.tensor(self.aux_terrain_target.behind, device=self.device, dtype=torch.long)
            if self.config.aux_terrain_coef <= 0.0:
                logger.warning("aux_terrain_decoder is built but aux_terrain_coef is 0: the head exists and nothing trains it.")
        elif self.config.aux_terrain_coef > 0.0:
            raise ValueError("aux_terrain_coef > 0 needs module_dict.actor.aux_terrain_decoder: there is no head to train.")
        wants_moving = bool(getattr(self.config.module_dict.actor, "aux_moving_decoder", False))
        if getattr(self.config, "aux_moving_coef", 0.0) > 0.0 and not wants_moving:
            raise ValueError("aux_moving_coef > 0 needs module_dict.actor.aux_moving_decoder: there is no moving-stone head to train.")
        if wants_moving:
            self.aux_moving_target = self._aux_moving_target()
            if getattr(self.config, "aux_moving_coef", 0.0) <= 0.0:
                logger.warning("aux_moving_decoder is built but aux_moving_coef is 0: the head exists and nothing trains it.")
        wants_critic_terms = bool(tuple(getattr(self.config.module_dict.actor, "aux_critic_terms", ()) or ()))
        if getattr(self.config, "aux_critic_coef", 0.0) > 0.0 and not wants_critic_terms:
            raise ValueError("aux_critic_coef > 0 needs module_dict.actor.aux_critic_terms: there is no critic-term head to train.")
        if wants_critic_terms:
            if getattr(self.config, "aux_critic_coef", 0.0) > 0.0 and getattr(self.config, "backend", "torch") != "jax":
                raise ValueError("aux_critic_coef trains the critic-term head in the JAX learner only (PPOConfig.backend jax)")
            self.aux_critic_target = self._aux_critic_target()
            if getattr(self.config, "aux_critic_coef", 0.0) <= 0.0:
                logger.warning("aux_critic_terms builds the critic-term head but aux_critic_coef is 0: the head exists and nothing trains it.")
        if getattr(self.config, "aux_terrain_hide_from_critic", False):
            if not self.config.module_dict.actor.aux_terrain_decoder or self.config.aux_terrain_coef <= 0.0:
                raise ValueError("aux_terrain_hide_from_critic needs a height head: aux_terrain_decoder and aux_terrain_coef > 0")
            groups = self.env.observation_manager.cfg.groups
            if any(int(groups[name].history_length) != 1 for name in self.critic_obs_keys):
                raise ValueError("aux_terrain_hide_from_critic hides the target's newest frame: the critic's groups must have no history")
        self.actor = setup_ppo_actor_module(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config=self.config.module_dict.actor,
            num_actions=self.num_act,
            init_noise_std=self.config.init_noise_std,
            device=self.device,
            history_length=self.algo_history_length_dict,
            obs_term_dims=obs_term_dims,
            obs_term_shapes=obs_term_shapes,
            aux_terrain_target=self.aux_terrain_target,
            aux_moving_target=self.aux_moving_target,
            **({"aux_critic_target": self.aux_critic_target} if self.aux_critic_target is not None else {}),
        )
        configure_noise_std_bound(self.actor, self.config)
        # The same for a critic with its own memory backbone
        critic_config = self._critic_module_config()
        if critic_config is not self.config.module_dict.critic:
            for group_name in critic_config.input_dim:
                if group_name not in obs_term_dims and group_name in self.env.observation_manager.cfg.groups:
                    obs_term_dims[group_name] = {
                        term_name: self.env.observation_manager._compute_term(group_name, term_name, term_config).shape[-1] * self.algo_history_length_dict[group_name]
                        for term_name, term_config in sorted(self.env.observation_manager.cfg.groups[group_name].terms.items())
                    }
        self.critic = setup_ppo_critic_module(
            obs_dim_dict=self.algo_obs_dim_dict,
            module_config=critic_config,
            device=self.device,
            history_length=self.algo_history_length_dict,
            obs_term_dims=obs_term_dims,
            obs_term_shapes=obs_term_shapes,
        )
        actor_config = self.config.module_dict.actor
        if getattr(actor_config, "odometer", None) is not None:
            from forget_me_not.algorithms.modules.memory_backbones.odometer import ODOMETER_TERMS

            if getattr(self.config, "backend", "torch") != "jax":
                raise ValueError("ModuleConfig.odometer trains its odometer in the JAX learner only (PPOConfig.backend jax)")
            columns = []
            # Targets that come from the environment state need no columns of the critic observation
            still = str(getattr(actor_config.odometer, "reference_step", "learned")) == "none"
            for term in (ODOMETER_TERMS if str(getattr(actor_config.odometer, "target", "lt")) == "lt" and not still else ()):
                try:
                    target = self._aux_moving_target(term)
                except ValueError as error:
                    raise ValueError(f"the odometer's target {term} must be a critic term, unscaled, unclipped and without noise: {error}") from error
                columns.append((int(target.start), int(target.dim)))
            self.actor.actor_module.odometer_target_columns = tuple(columns) if columns else None
        clip_log = getattr(self.config, "aux_moving_clip_log", None)
        if clip_log:
            layout = str(getattr(actor_config, "aux_moving_term", ""))
            if self.aux_moving_target is None or layout not in ("pose_from_start", "pose_and_target"):
                raise ValueError("aux_moving_clip_log logs the pose head's error: it needs aux_moving_decoder with aux_moving_term pose_from_start or pose_and_target")
            self.actor.actor_module.aux_moving_clip_target = self._aux_moving_target(str(clip_log))
            self.actor.actor_module.aux_moving_clip_layout = layout
        if getattr(actor_config, "aux_odometry_head", 0):
            self.aux_odometry_target = self._aux_odometry_target_for(self.actor.actor_module)
            self.actor.actor_module.aux_odometry_target = self.aux_odometry_target
            if self.config.aux_odometry_coef <= 0.0:
                logger.warning("aux_odometry_head is built but aux_odometry_coef is 0: the head exists and nothing trains it.")
        elif getattr(self.config, "aux_odometry_coef", 0.0) > 0.0:
            raise ValueError("aux_odometry_coef > 0 needs module_dict.actor.aux_odometry_head: "
                             "there is no velocity estimate to train.")
        if getattr(actor_config, "aux_standing_head", False):
            odometry = getattr(self, "aux_odometry_target", None) or self._aux_odometry_target()
            self.aux_stationary_target = self._aux_stationary_target(odometry)
            self.actor.actor_module.aux_stationary_target = self.aux_stationary_target
            if self.config.aux_stationary_coef <= 0.0:
                logger.warning("aux_standing_head is built but aux_stationary_coef is 0: the head exists and nothing trains it.")

        if self.config.cnn_channels_last and self.device.startswith("cuda"):
            for model in (self.actor, self.critic):
                for module in model.modules():
                    if isinstance(module, CNNObservationEncoder):
                        module.channels_last = True
                        module.to(memory_format=torch.channels_last)

        actor_obs_dim = self._get_obs_dim(self.actor_obs_keys)
        critic_obs_dim = self._get_obs_dim(self.critic_obs_keys)
        if self.empirical_normalization:
            self.actor_obs_normalizer: nn.Module = EmpiricalNormalization(shape=actor_obs_dim, device=self.device)
            self.critic_obs_normalizer: nn.Module = EmpiricalNormalization(shape=critic_obs_dim, device=self.device)
        else:
            self.actor_obs_normalizer = nn.Identity()
            self.critic_obs_normalizer = nn.Identity()

        if self.use_symmetry:
            if self.num_act != self.env.robot_config.actions_dim:
                raise ValueError(
                    "Symmetry augmentation mirrors joint actions only; it does not support extra action terms "
                    f"(action dim {self.num_act}, joints {self.env.robot_config.actions_dim})."
                )
            self.symmetry_utils = SymmetryUtils(self.env)

        # Synchronize model weights across GPUs after initialization
        if self.is_multi_gpu:
            self._synchronize_model_weights()

        self.actor_optimizer = instantiate(
            self.config.actor_optimizer, params=self.actor.parameters(), lr=self.actor_learning_rate,
            **({"fused": self.config.fused_optimizer and self.device.startswith("cuda")} if self.config.actor_optimizer._target_ in ("torch.optim.Adam", "torch.optim.AdamW") else {}),
        )
        self.critic_optimizer = instantiate(
            self.config.critic_optimizer, params=self.critic.parameters(), lr=self.critic_learning_rate,
            **({"fused": self.config.fused_optimizer and self.device.startswith("cuda")} if self.config.critic_optimizer._target_ in ("torch.optim.Adam", "torch.optim.AdamW") else {}),
        )
        self.teacher = self._setup_teacher()

    def _setup_teacher(self):
        coefficient, source = self.config.teacher_coef, self.config.teacher_checkpoint
        if coefficient < 0.0:
            raise ValueError(f"teacher_coef must be >= 0, got {coefficient}")
        if coefficient == 0.0:
            if source is not None:
                logger.warning(f"teacher_checkpoint is set ({source}) but teacher_coef is 0: no teacher is loaded and nothing is distilled.")
            return None
        if source is None:
            raise ValueError("teacher_coef > 0 needs teacher_checkpoint: there is no teacher to distil from.")
        if self.empirical_normalization:
            raise NotImplementedError(
                "teacher distillation feeds the teacher from the stored critic observation, which empirical_normalization "
                "normalizes with running statistics; train the student with empirical_normalization: false"
            )
        from forget_me_not.algorithms.ppo.teacher import load_teacher

        if self.config.kl_rollback_threshold is not None:
            logger.warning(
                f"teacher_coef {coefficient} with kl_rollback_threshold {self.config.kl_rollback_threshold}: distillation pulls "
                "the policy mean outside PPO's trust region, and an update whose KL passes the threshold is rolled back whole "
                "(PPOConfig.teacher_coef); watch Loss/policy_rollback_count."
            )
        teacher = load_teacher(source, self.env, self.critic_obs_keys, self.num_act, self.device)
        if getattr(teacher, "recurrent", False) and self.config.backend != "jax":
            raise NotImplementedError(f"the teacher at {source} is a memory backbone: a recurrent teacher is implemented in the JAX-environment "
                                      "driver only (forget_me_not.algorithms.ppo.jax_env_trainer); set algo.config.backend: jax")
        return teacher

    def _aux_terrain_target(self) -> AuxTerrainTarget:
        """Locate the height samples in the critic observation, the target of an auxiliary loss."""
        manager = self.env.observation_manager
        offset = 0
        target = None
        # The terms are concatenated in alphabetical order, each with its newest frame last
        for group_name in self.critic_obs_keys:
            group = manager.cfg.groups[group_name]
            assert group.concatenate, f"the critic observation group {group_name} must be concatenated"
            for term_name in sorted(group.terms):
                term_cfg = group.terms[term_name]
                dim = manager._compute_term(group_name, term_name, term_cfg).shape[-1]
                if term_name == "terrain_height_samples" and target is None:
                    x = manager._term_instances[group_name][term_name].points[:, 0]
                    target = AuxTerrainTarget(
                        start=offset + (group.history_length - 1) * dim,
                        dim=dim,
                        front=tuple((x > 1e-3).nonzero().flatten().tolist()),
                        behind=tuple((x < -1e-3).nonzero().flatten().tolist()),
                    )
                    if term_cfg.scale == 1.0 and term_cfg.clip is None and not (group.enable_noise and term_cfg.noise > 0):
                        observed = torch.cat([manager.compute_group(name, modify_history=False) for name in self.critic_obs_keys], dim=-1)
                        if not torch.equal(observed[:, target.start : target.start + dim], manager._compute_term(group_name, term_name, term_cfg)):
                            raise RuntimeError("terrain_height_samples is not where the critic observation layout says it is")
                offset += dim * group.history_length
        if target is None:
            raise ValueError(f"aux_terrain_decoder needs the critic to observe terrain_height_samples; its groups {list(self.critic_obs_keys)} do not")
        return target

    def _aux_moving_target(self, wanted_term: str | None = None) -> AuxMovingTarget:
        manager = self.env.observation_manager
        actor_config = getattr(getattr(getattr(self, "config", None), "module_dict", None), "actor", None)
        wanted = wanted_term or str(getattr(actor_config, "aux_moving_term", "") or "moving_stone_state")
        offset = 0
        for group_name in self.critic_obs_keys:
            group = manager.cfg.groups[group_name]
            assert group.concatenate, f"the critic observation group {group_name} must be concatenated"
            for term_name in sorted(group.terms):
                term_cfg = group.terms[term_name]
                dim = manager._compute_term(group_name, term_name, term_cfg).shape[-1]
                if term_name == wanted:
                    if term_cfg.scale != 1.0 or term_cfg.clip is not None or (group.enable_noise and term_cfg.noise > 0):
                        raise ValueError(f"the moving-stone target {wanted} must reach the critic unscaled, unclipped and without noise")
                    target = AuxMovingTarget(start=offset + (group.history_length - 1) * dim, dim=dim)
                    observed = torch.cat([manager.compute_group(name, modify_history=False) for name in self.critic_obs_keys], dim=-1)
                    if not torch.equal(observed[:, target.start : target.start + dim], manager._compute_term(group_name, term_name, term_cfg)):
                        raise RuntimeError(f"{wanted} is not where the critic observation layout says it is")
                    return target
                offset += dim * group.history_length
        raise ValueError(f"aux_moving_decoder needs the critic to observe {wanted} (ModuleConfig.aux_moving_term); its groups {list(self.critic_obs_keys)} do not")

    def _aux_critic_target(self) -> AuxCriticTarget:
        manager = self.env.observation_manager
        actor_config = self.config.module_dict.actor
        wanted = tuple(actor_config.aux_critic_terms)
        mask_term = str(getattr(actor_config, "aux_critic_mask_term", "") or "")
        if len(set(wanted)) != len(wanted):
            raise ValueError(f"aux_critic_terms names a term twice: {list(wanted)}")
        if mask_term and mask_term in wanted:
            raise ValueError(f"aux_critic_mask_term {mask_term} is the mask, not a target: drop it from aux_critic_terms")
        found: dict[str, tuple[int, int]] = {}
        offset = 0
        observed = None
        for group_name in self.critic_obs_keys:
            group = manager.cfg.groups[group_name]
            assert group.concatenate, f"the critic observation group {group_name} must be concatenated"
            for term_name in sorted(group.terms):
                term_cfg = group.terms[term_name]
                raw = manager._compute_term(group_name, term_name, term_cfg)
                dim = raw.shape[-1]
                if (term_name in wanted or term_name == mask_term) and term_name not in found:
                    if group.enable_noise and term_cfg.noise > 0:
                        raise ValueError(f"the critic-term head's {term_name} must reach the critic without noise")
                    start = offset + (group.history_length - 1) * dim
                    processed = raw if term_cfg.scale == 1.0 else raw * torch.as_tensor(term_cfg.scale, dtype=raw.dtype, device=raw.device)
                    if term_cfg.clip is not None:
                        processed = processed.clip(term_cfg.clip[0], term_cfg.clip[1])
                    if observed is None:
                        observed = torch.cat([manager.compute_group(name, modify_history=False) for name in self.critic_obs_keys], dim=-1)
                    if not torch.equal(observed[:, start : start + dim], processed.to(observed.dtype)):
                        raise RuntimeError(f"{term_name} is not where the critic observation layout says it is")
                    found[term_name] = (start, dim)
                offset += dim * group.history_length
        missing = [name for name in (*wanted, *((mask_term,) if mask_term else ())) if name not in found]
        if missing:
            raise ValueError(f"aux_critic_terms needs the critic to observe {missing}; its groups {list(self.critic_obs_keys)} do not")
        if mask_term and found[mask_term][1] != 1:
            raise ValueError(f"aux_critic_mask_term {mask_term} must be one column wide, it is {found[mask_term][1]}")
        return AuxCriticTarget(names=wanted, starts=tuple(found[name][0] for name in wanted), widths=tuple(found[name][1] for name in wanted),
                               mask_column=found[mask_term][0] if mask_term else -1)

    def _aux_odometry_target(self) -> AuxOdometryTarget:
        manager = self.env.observation_manager
        offset = 0
        for group_name in self.critic_obs_keys:
            group = manager.cfg.groups[group_name]
            assert group.concatenate, f"the critic observation group {group_name} must be concatenated"
            for term_name in sorted(group.terms):
                term_cfg = group.terms[term_name]
                dim = manager._compute_term(group_name, term_name, term_cfg).shape[-1]
                if term_name == "base_lin_vel":
                    if term_cfg.clip is not None or (group.enable_noise and term_cfg.noise > 0):
                        raise ValueError("the odometry target must reach the critic unclipped and without noise")
                    scale = term_cfg.scale[0] if isinstance(term_cfg.scale, (tuple, list)) else term_cfg.scale
                    target = AuxOdometryTarget(column=offset + (group.history_length - 1) * dim, scale=float(scale))
                    observed = torch.cat([manager.compute_group(name, modify_history=False) for name in self.critic_obs_keys], dim=-1)
                    if not torch.allclose(observed[:, target.column], manager._compute_term(group_name, term_name, term_cfg)[:, 0] * target.scale):
                        raise RuntimeError("base_lin_vel is not where the critic observation layout says it is")
                    return target
                offset += dim * group.history_length
        raise ValueError(f"aux_odometry_head needs the critic to observe base_lin_vel; its groups {list(self.critic_obs_keys)} do not")

    def _aux_odometry_target_for(self, module) -> AuxOdometryTarget:
        target = self._aux_odometry_target()
        width = module.odometry_estimate_width() if hasattr(module, "odometry_estimate_width") else 1
        if width != 2:
            return target
        return dataclasses.replace(target, lateral_scale=self._aux_stationary_target(target).lateral_scale)

    def _aux_stationary_target(self, odometry: AuxOdometryTarget) -> AuxStationaryTarget:
        manager = self.env.observation_manager
        for group_name in self.critic_obs_keys:
            term_cfg = manager.cfg.groups[group_name].terms.get("base_lin_vel")
            if term_cfg is None:
                continue
            scale = term_cfg.scale[1] if isinstance(term_cfg.scale, (tuple, list)) else term_cfg.scale
            target = AuxStationaryTarget(column=odometry.column, scale=odometry.scale, lateral_scale=float(scale))
            observed = torch.cat([manager.compute_group(name, modify_history=False) for name in self.critic_obs_keys], dim=-1)
            if not torch.allclose(observed[:, target.column + 1], manager._compute_term(group_name, "base_lin_vel", term_cfg)[:, 1] * target.lateral_scale):
                raise RuntimeError("the lateral component of base_lin_vel is not where the critic observation layout says it is")
            return target
        raise ValueError(f"aux_standing_head needs the critic to observe base_lin_vel; its groups {list(self.critic_obs_keys)} do not")

    def _get_obs_dim(self, obs_keys: list[str]) -> int:
        """Compute total observation dimension for given observation keys."""
        obs_dim = 0
        for obs_key in obs_keys:
            key_dim = self.algo_obs_dim_dict[obs_key]
            assert isinstance(key_dim, int), f"Observation dimension for {obs_key} is not an integer: {key_dim}"
            # Note: algo_obs_dim_dict from observation_manager.get_obs_dims() already includes history
            obs_dim += key_dim
        return obs_dim

    def _get_zero_input(self):
        """
        Create a dummy (all-zero) input for the actor.

        During training, we cannot use the logic in `self.get_example_obs()`, since it resets environments mid-rollout.
        """
        actor_obs_dim = self._get_obs_dim(self.actor_obs_keys)
        return torch.zeros(1, actor_obs_dim, device=self.device)

    def _normalize_actor_obs(self, actor_obs: torch.Tensor, update: bool = True) -> torch.Tensor:
        if self.empirical_normalization:
            return self.actor_obs_normalizer(actor_obs, update=update)
        return actor_obs

    def _normalize_critic_obs(self, critic_obs: torch.Tensor, update: bool = True) -> torch.Tensor:
        if self.empirical_normalization:
            return self.critic_obs_normalizer(critic_obs, update=update)
        return critic_obs

    def _setup_storage(self):
        self.storage = RolloutStorage(self.env.num_envs, self.config.num_steps_per_env, device=self.device)
        actor_obs_dim = self._get_obs_dim(self.actor_obs_keys)
        print(f"Registering key: actor_obs with shape: {actor_obs_dim}")
        self.storage.register("actor_obs", shape=(actor_obs_dim,), dtype=torch.float)

        critic_obs_dim = self._get_obs_dim(self.critic_obs_keys)
        print(f"Registering key: critic_obs with shape: {critic_obs_dim}")
        self.storage.register("critic_obs", shape=(critic_obs_dim,), dtype=torch.float)

        # Register others based on Minibatch structure
        minibatch_keys = [
            ("actions", (self.num_act,), torch.float),
            ("rewards", (1,), torch.float),
            ("dones", (1,), torch.bool),
            ("values", (1,), torch.float),
            ("returns", (1,), torch.float),
            ("advantages", (1,), torch.float),
            ("actions_log_prob", (1,), torch.float),
        ]
        for key, shape, dtype in minibatch_keys:
            self.storage.register(key, shape=shape, dtype=dtype)

    def _eval_mode(self):
        self.actor.eval()
        self.critic.eval()
        self.actor_obs_normalizer.eval()
        self.critic_obs_normalizer.eval()

    def _train_mode(self):
        self.actor.train()
        self.critic.train()
        self.actor_obs_normalizer.train()
        self.critic_obs_normalizer.train()

    def learn(self):
        self._train_mode()

        obs_dict = self.env.reset_all()

        # Initialize environments with different episode length buffers
        # Must happen AFTER reset_all() to avoid being overwritten by reset
        if self.config.init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        for obs_key in obs_dict:
            obs_dict[obs_key] = obs_dict[obs_key].to(self.device)

        for it in range(
            self.current_learning_iteration,
            self.config.num_learning_iterations,
        ):
            self.current_learning_iteration = it

            # Synchronize curriculum metrics across GPUs before rollout
            if self.is_multi_gpu:
                self._synchronize_curriculum_metrics()

            with self.logging_helper.record_collection_time():
                obs_dict = self._rollout_step(obs_dict)

            with self.logging_helper.record_learn_time():
                loss_dict = self._training_step()

            if self.is_main_process:
                self._post_epoch_logging(it, loss_dict)

            if it % self.config.save_interval == 0 and self.is_main_process:
                self.save(os.path.join(self.log_dir, f"model_{it:05d}.pt"))
                self.export(onnx_file_path=os.path.join(self.log_dir, f"model_{it:05d}.onnx"))

        if self.is_main_process:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration:05d}.pt"))
            self.export(onnx_file_path=os.path.join(self.log_dir, f"model_{self.current_learning_iteration:05d}.onnx"))

    def _rollout_forward(self, actor_obs, critic_obs):
        actions = self.actor.act({"actor_obs": actor_obs})
        if self.config.deterministic_rollout:
            actions = self.actor.action_mean
        values = self.critic.evaluate({"critic_obs": critic_obs}).float()
        return actions, values, self.actor.get_actions_log_prob(actions).unsqueeze(1)

    def _rollout_step(self, obs_dict):
        with torch.no_grad(), torch.inference_mode(self.config.compile_mode not in ("reduce-overhead", "max-autotune")):
            for _ in range(self.config.num_steps_per_env):
                # Environment step
                actor_obs_raw = torch.cat([obs_dict[k] for k in self.actor_obs_keys], dim=1)
                critic_obs_raw = torch.cat([obs_dict[k] for k in self.critic_obs_keys], dim=1)
                actor_obs = self._normalize_actor_obs(actor_obs_raw)
                critic_obs = self._normalize_critic_obs(critic_obs_raw)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.bf16_mixed_precision):
                    torch.compiler.cudagraph_mark_step_begin()
                    actions, values, actions_log_prob = self._rollout_forward(actor_obs, critic_obs)

                obs_dict, rewards, dones, infos = self.env.step({"actions": actions})

                for obs_key in obs_dict:
                    obs_dict[obs_key] = obs_dict[obs_key].to(self.device)
                rewards, dones = rewards.to(self.device), dones.to(self.device)

                # Compute bootstrap value for timeouts
                final_rewards = torch.zeros_like(rewards)
                if infos["time_outs"].any():
                    final_critic_obs = torch.cat([infos["final_observations"][k][infos["time_outs"]] for k in self.critic_obs_keys], dim=1)
                    final_critic_obs = self._normalize_critic_obs(final_critic_obs, update=False)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.bf16_mixed_precision):
                        final_values = self.critic.evaluate({"critic_obs": final_critic_obs}).float()
                    final_rewards[infos["time_outs"]] = self.config.gamma * final_values.squeeze(1)

                # Add transition to storage
                self.storage.add(
                    actor_obs=actor_obs,
                    critic_obs=critic_obs,
                    actions=actions,
                    values=values,
                    actions_log_prob=actions_log_prob,
                    rewards=(rewards + final_rewards).view(-1, 1),
                    dones=dones.view(-1, 1),
                )

                # Reset actor and critic for completed envs
                self.actor.reset(dones)
                self.critic.reset(dones)

                if self.log_dir is not None:
                    # Update episode stats using logging helper
                    self.logging_helper.update_episode_stats(rewards, dones, infos)

            # Return / Advantage computation
            last_critic_obs = torch.cat([obs_dict[k] for k in self.critic_obs_keys], dim=1)
            last_critic_obs = self._normalize_critic_obs(last_critic_obs, update=False)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.bf16_mixed_precision):
                last_values = self.critic.evaluate({"critic_obs": last_critic_obs}).float()
            returns, advantages = self._compute_returns_and_advantages(
                last_values,
                self.storage["values"].to(self.device),
                self.storage["dones"].to(self.device),
                self.storage["rewards"].to(self.device),
            )

            self.storage["returns"] = returns
            self.storage["advantages"] = advantages

        return obs_dict

    def _compute_returns_and_advantages(self, last_values, values, dones, rewards):
        advantage = 0
        returns = torch.zeros_like(values)
        num_steps = returns.shape[0]
        for step in reversed(range(num_steps)):
            if step == num_steps - 1:
                next_values = last_values
            else:
                next_values = values[step + 1]
            next_is_not_terminal = 1.0 - dones[step].float()
            delta = rewards[step] + next_is_not_terminal * self.config.gamma * next_values - values[step]
            advantage = delta + next_is_not_terminal * self.config.gamma * self.config.lam * advantage
            returns[step] = advantage + values[step]
        advantages = returns - values

        return returns, advantages

    def _training_step(self) -> dict[str, float]:
        if self.config.kl_rollback_threshold is not None:
            policy_state = deepcopy({
                "actor": self.actor.state_dict(),
                "optimizer": self.actor_optimizer.state_dict(),
                "normalizer": self.actor_obs_normalizer.state_dict(),
            })
            if self.previous_policy_state is None:
                self.previous_policy_state = policy_state

        generator = self._mini_batch_generator()
        num_updates = self.config.num_learning_epochs * self.config.num_mini_batches

        minibatch: Minibatch
        loss_dict = {"Value": 0.0, "Surrogate": 0.0, "Entropy": 0.0, "KL": 0.0}
        for update_index, minibatch in enumerate(generator):
            self._update_scheduled_learning_rates(self.current_learning_iteration * num_updates + update_index)
            loss_dict = self._update_algo_step(minibatch, loss_dict)

        loss_values = torch.stack([value / num_updates for value in loss_dict.values()]).cpu().tolist()
        loss_dict = dict(zip(loss_dict, loss_values))
        if self.config.kl_rollback_threshold is not None:
            rollback = not math.isfinite(loss_dict["KL"]) or loss_dict["KL"] > self.config.kl_rollback_threshold
            if rollback:
                self.actor.load_state_dict(self.previous_policy_state["actor"])
                self.actor_optimizer.load_state_dict(deepcopy(self.previous_policy_state["optimizer"]))
                self.actor_obs_normalizer.load_state_dict(self.previous_policy_state["normalizer"])
                for param_group in self.actor_optimizer.param_groups:
                    param_group["lr"] = self.actor_learning_rate
                    if "fused" in param_group:
                        param_group["fused"] = self.config.fused_optimizer and self.device.startswith("cuda")
                self.policy_rollback_count += 1
                logger.warning(f"Policy rollback at iteration {self.current_learning_iteration}: KL={loss_dict['KL']:.6g}")
            else:
                self.previous_policy_state = policy_state
            loss_dict["policy_rollback"] = float(rollback)
            loss_dict["policy_rollback_count"] = float(self.policy_rollback_count)
        self.storage.clear()
        return loss_dict

    def _mini_batch_generator(self):
        return self.storage.mini_batch_generator(self.config.num_mini_batches, self.config.num_learning_epochs)

    def _update_algo_step(self, minibatch: Minibatch, loss_dict: dict[str, float]):
        torch.compiler.cudagraph_mark_step_begin()
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.bf16_mixed_precision):
            ppo_loss_dict = self._compute_actor_loss(minibatch)
        ppo_loss_dict["actor_loss"].backward()
        # Free the actor's activations before the critic's forward pass
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.bf16_mixed_precision):
            ppo_loss_dict.update(self._compute_critic_loss(minibatch))
        ppo_loss_dict["critic_loss"].backward()

        if self.is_multi_gpu:
            self._reduce_parameters()

        # Gradient step
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)

        self.actor_optimizer.step()
        self.critic_optimizer.step()
        if getattr(self.config, "noise_std_bound", "clamp") == "project":
            project_log_std_(self.actor)

        loss_dict["Value"] += ppo_loss_dict.pop("value_loss").detach()
        loss_dict["Surrogate"] += ppo_loss_dict.pop("surrogate_loss").detach()
        loss_dict["Entropy"] += ppo_loss_dict.pop("entropy_loss").detach()
        loss_dict["KL"] += ppo_loss_dict.pop("kl_mean").detach()
        for key, loss in ppo_loss_dict.items():
            if key not in loss_dict:
                loss_dict[key] = 0.0
            loss_dict[key] += loss.detach()
        return loss_dict

    def _compute_ppo_loss(self, minibatch: Minibatch):
        return {**self._compute_actor_loss(minibatch), **self._compute_critic_loss(minibatch)}

    def _compute_actor_loss(self, minibatch: Minibatch):
        actions_batch = minibatch["actions"]
        advantages_batch = minibatch["advantages"]
        advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std(correction=0) + 1e-8)
        old_actions_log_prob_batch = minibatch["actions_log_prob"]

        # Symmetry augmentation
        original_batch_size = actions_batch.shape[0]
        if self.use_symmetry:
            actor_obs = self.symmetry_utils.augment_observations(
                obs=minibatch["actor_obs"],
                env=self.env,
                obs_list=self.actor_obs_keys,
            )
            actions_batch = self.symmetry_utils.augment_actions(
                actions=actions_batch,
            )
            num_aug = int(actor_obs.shape[0] / original_batch_size)
            old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
            advantages_batch = advantages_batch.repeat(num_aug, 1)
        else:
            actor_obs = minibatch["actor_obs"]
        self.actor.update_distribution(actor_obs)
        actions_log_prob_batch = self.actor.get_actions_log_prob(actions_batch)
        entropy_batch = self.actor.entropy[:original_batch_size]

        logratio = actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
        ratio = torch.exp(logratio)
        kl_mean = self._compute_kl_div(logratio[:original_batch_size])

        # Surrogate loss
        per_sample, clip_fraction, outer_clip_fraction = clipped_surrogate(
            torch.squeeze(advantages_batch), ratio, self.config.clip_param, self.config.clip_param_outer
        )
        surrogate_loss = per_sample.mean()

        entropy_loss = entropy_batch.mean()
        if self.config.actor_surrogate_coef == 0.0:
            actor_loss = -self.config.entropy_coef * entropy_loss
        else:
            policy_loss = surrogate_loss if self.config.actor_surrogate_coef == 1.0 else self.config.actor_surrogate_coef * surrogate_loss
            actor_loss = policy_loss - self.config.entropy_coef * entropy_loss
        aux_losses = self._compute_aux_terrain_loss(minibatch, original_batch_size)
        if aux_losses:
            actor_loss = actor_loss + self.config.aux_terrain_coef * aux_losses["aux_terrain"]
        moving_losses = self._compute_aux_moving_loss(minibatch, original_batch_size)
        if moving_losses:
            actor_loss = actor_loss + self.config.aux_moving_coef * moving_losses["aux_moving"]
        odometry_losses = self._compute_aux_odometry_loss(minibatch, original_batch_size)
        if odometry_losses:
            actor_loss = actor_loss + self.config.aux_odometry_coef * odometry_losses["aux_odometry"]
            if "aux_odometry_closure" in odometry_losses:
                actor_loss = actor_loss + self.config.aux_odometry_closure_coef * odometry_losses["aux_odometry_closure"]
        stationary_losses = self._compute_aux_stationary_loss(minibatch, original_batch_size)
        if stationary_losses:
            actor_loss = actor_loss + self.config.aux_stationary_coef * stationary_losses["aux_stationary"]
        teacher_losses = self._compute_teacher_loss(minibatch, original_batch_size)
        if teacher_losses:
            actor_loss = actor_loss + self.config.teacher_coef * teacher_losses["teacher"]

        return {
            "actor_loss": actor_loss,
            "surrogate_loss": surrogate_loss,
            "entropy_loss": entropy_loss,
            "kl_mean": kl_mean,
            "clip_fraction": clip_fraction,
            "outer_clip_fraction": outer_clip_fraction,
            **aux_losses,
            **moving_losses,
            **odometry_losses,
            **stationary_losses,
            **teacher_losses,
        }

    def _compute_aux_moving_loss(self, minibatch: Minibatch, original_batch_size: int) -> dict[str, torch.Tensor]:
        moving_target = getattr(self, "aux_moving_target", None)
        prediction = getattr(self.actor.actor_module, "aux_moving_prediction", None)
        if moving_target is None or prediction is None or getattr(self.config, "aux_moving_coef", 0.0) <= 0.0:
            return {}
        target = minibatch["critic_obs"][:original_batch_size, moving_target.start : moving_target.start + moving_target.dim]
        return {"aux_moving": aux_moving_loss(prediction[:original_batch_size], target)}

    def _compute_aux_odometry_loss(self, minibatch: Minibatch, original_batch_size: int) -> dict[str, torch.Tensor]:
        odometry_target = getattr(self, "aux_odometry_target", None)
        if odometry_target is None or getattr(self.config, "aux_odometry_coef", 0.0) <= 0.0:
            return {}
        prediction = self.actor.actor_module.aux_odometry_prediction[:original_batch_size]
        target = aux_odometry_target(minibatch["critic_obs"][:original_batch_size], odometry_target)
        losses = {"aux_odometry": aux_odometry_loss(prediction, target)}
        if getattr(self.config, "aux_odometry_closure_coef", 0.0) > 0.0:
            # The rows are time-major, so the error reshapes to the [T, B] layout of dones
            dones = self.actor.actor_module.sequence_dones
            if dones is None:
                raise ValueError("aux_odometry_closure_coef needs the recurrent learner's segments (RecurrentPPO): there are no dones to restart the place at")
            dones = dones.reshape(dones.shape[0], dones.shape[1])
            step = prediction
            logit = getattr(self.actor.actor_module, "aux_stationary_logit", None)
            if logit is not None:
                # Scale each step by the predicted probability that the robot moves
                keep = 1.0 - torch.sigmoid(logit[:original_batch_size].detach())
                step = prediction * (keep if prediction.ndim == 1 else keep[:, None])
            error = (step - target).reshape(*dones.shape, *prediction.shape[1:])
            losses["aux_odometry_closure"] = odometry_closure_loss(error, dones, self.actor.actor_module.odometry_dt())
        return losses

    def _compute_aux_stationary_loss(self, minibatch: Minibatch, original_batch_size: int) -> dict[str, torch.Tensor]:
        stationary_target = getattr(self, "aux_stationary_target", None)
        if stationary_target is None or getattr(self.config, "aux_stationary_coef", 0.0) <= 0.0:
            return {}
        logits = self.actor.actor_module.aux_stationary_logit[:original_batch_size]
        standing = aux_stationary_target(minibatch["critic_obs"][:original_batch_size], stationary_target)
        return {"aux_stationary": aux_stationary_loss(logits, standing)}

    def _compute_teacher_loss(self, minibatch: Minibatch, original_batch_size: int) -> dict[str, torch.Tensor]:
        if self.teacher is None:
            return {}
        teacher_action = self.teacher.act(minibatch["critic_obs"][:original_batch_size])
        return {"teacher": teacher_loss(self.actor.action_mean[:original_batch_size], teacher_action)}

    def _compute_aux_terrain_loss(self, minibatch: Minibatch, original_batch_size: int) -> dict[str, torch.Tensor]:
        if self.aux_terrain_target is None or self.config.aux_terrain_coef <= 0.0:
            return {}
        prediction = self.actor.actor_module.aux_terrain_prediction[:original_batch_size]
        target = minibatch["critic_obs"][:, self.aux_terrain_target.start : self.aux_terrain_target.start + self.aux_terrain_target.dim]
        aux, front, behind = aux_terrain_losses(prediction, target, self.aux_terrain_front, self.aux_terrain_behind)
        return {"aux_terrain": aux, "aux_terrain_front": front, "aux_terrain_behind": behind}

    def _compute_critic_loss(self, minibatch: Minibatch):
        critic_obs = minibatch["critic_obs"]
        returns = minibatch["returns"]
        if self.use_symmetry:
            critic_obs = self.symmetry_utils.augment_observations(obs=critic_obs, env=self.env, obs_list=self.critic_obs_keys)
            num_aug = critic_obs.shape[0] // returns.shape[0]
            returns = returns.repeat(num_aug, 1)
        values = self.critic.evaluate({"critic_obs": critic_obs}).float()
        value_losses = (values - returns).square()
        value_loss = value_losses.mean()
        return {"critic_loss": self.config.value_loss_coef * value_loss, "value_loss": value_loss}

    def _compute_kl_div(self, logratio) -> torch.Tensor:
        with torch.no_grad():
            kl_mean = ((logratio.exp() - 1.0) - logratio).mean()

            # Reduce the KL divergence across all GPUs
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                kl_mean /= self.gpu_world_size
        return kl_mean

    def _update_scheduled_learning_rates(self, update_index: int):
        span = self.config.lr_schedule_iterations or self.config.num_learning_iterations
        total_updates = span * self.config.num_learning_epochs * self.config.num_mini_batches
        progress = min(update_index / max(total_updates - 1, 1), 1.0)
        progress = 0.5 * (1.0 - math.cos(math.pi * progress))
        self.actor_learning_rate = (1.0 - progress) * self.config.actor_learning_rate + progress * self.config.actor_learning_rate_end
        self.critic_learning_rate = (1.0 - progress) * self.config.critic_learning_rate + progress * self.config.critic_learning_rate_end
        for param_group in self.actor_optimizer.param_groups:
            param_group["lr"] = self.actor_learning_rate
        for param_group in self.critic_optimizer.param_groups:
            param_group["lr"] = self.critic_learning_rate

    def load(self, ckpt_path: str | None) -> dict | None:
        if ckpt_path is not None:
            logger.info(f"Loading checkpoint from {ckpt_path}")
            loaded_dict = torch.load(ckpt_path, map_location=self.device)
            self.actor.load_state_dict(loaded_dict["actor_model_state_dict"])
            self.critic.load_state_dict(loaded_dict["critic_model_state_dict"])
            if self.empirical_normalization and loaded_dict.get("actor_obs_normalizer_state_dict") is not None:
                self.actor_obs_normalizer.load_state_dict(loaded_dict["actor_obs_normalizer_state_dict"])
            if self.empirical_normalization and loaded_dict.get("critic_obs_normalizer_state_dict") is not None:
                self.critic_obs_normalizer.load_state_dict(loaded_dict["critic_obs_normalizer_state_dict"])
            if self.config.load_optimizer:
                self.actor_optimizer.load_state_dict(loaded_dict["actor_optimizer_state_dict"])
                self.critic_optimizer.load_state_dict(loaded_dict["critic_optimizer_state_dict"])
                for optimizer in (self.actor_optimizer, self.critic_optimizer):
                    for param_group in optimizer.param_groups:
                        if "fused" in param_group:
                            param_group["fused"] = self.config.fused_optimizer and self.device.startswith("cuda")
                self.actor_learning_rate = loaded_dict["actor_optimizer_state_dict"]["param_groups"][0]["lr"]
                self.critic_learning_rate = loaded_dict["critic_optimizer_state_dict"]["param_groups"][0]["lr"]
                logger.info("Optimizer loaded from checkpoint")
            self.current_learning_iteration = loaded_dict["iter"] + 1
            self.previous_policy_state = None
            self.policy_rollback_count = 0
            if self.config.kl_rollback_threshold is not None and self.config.load_optimizer and "previous_policy_state" in loaded_dict:
                self.previous_policy_state = loaded_dict["previous_policy_state"]
                self.policy_rollback_count = loaded_dict["policy_rollback_count"]
            self._restore_env_state(loaded_dict.get("env_state"))
            return loaded_dict.get("infos")
        return None

    def save(self, path, infos=None):
        checkpoint_dict = {
            "actor_model_state_dict": self.actor.state_dict(),
            "critic_model_state_dict": self.critic.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "actor_obs_normalizer_state_dict": (
                self.actor_obs_normalizer.state_dict() if self.empirical_normalization else None
            ),
            "critic_obs_normalizer_state_dict": (
                self.critic_obs_normalizer.state_dict() if self.empirical_normalization else None
            ),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        checkpoint_dict.update(self._checkpoint_metadata(iteration=self.current_learning_iteration))
        if self.config.kl_rollback_threshold is not None:
            checkpoint_dict["previous_policy_state"] = self.previous_policy_state
            checkpoint_dict["policy_rollback_count"] = self.policy_rollback_count
        env_state = self._collect_env_state()
        if env_state:
            checkpoint_dict["env_state"] = env_state
        self.logging_helper.save_checkpoint_artifact(checkpoint_dict, path)

    def export(self, onnx_file_path: str):
        """Export the `.onnx` of the policy to & save it to `path`.

        This is intended to enable deployment, but not resuming training.
        For storing checkpoints to resume training, see `PPO.save()`
        """
        # Save current training state
        was_training = self.actor.training

        # Set model to evaluation mode for export so we don't affect gradients mid-rollout
        self._eval_mode()

        self._export_onnx_graph(onnx_file_path)

        # Extract control gains and velocity limits & attach to onnx as metadata
        kp_list, kd_list = get_control_gains_from_config(self.env.robot_config)
        cmd_ranges = get_command_ranges_from_env(self.env)
        action_scales = getattr(self.env, "action_scales", None)
        if action_scales is None:
            action_scale_metadata: float | list[float] = float(self.env.robot_config.control.action_scale)
        else:
            action_scale_metadata = action_scales.detach().cpu().tolist()
        # Extract URDF text from the robot config
        urdf_file_path, urdf_str = get_urdf_text_from_robot_config(self.env.robot_config)

        metadata = {
            "dof_names": self.env.robot_config.dof_names,
            "kp": kp_list,
            "kd": kd_list,
            "action_scale": action_scale_metadata,
            "command_ranges": cmd_ranges,
            "robot_urdf": urdf_str,
            "robot_urdf_path": urdf_file_path,
        }
        from forget_me_not.utils.residual_to_reference import metadata as residual_metadata

        metadata.update(residual_metadata(self.env.robot_config.control, self.env.robot_config.dof_names))
        metadata.update(self._checkpoint_metadata(iteration=self.current_learning_iteration))

        attach_onnx_metadata(
            onnx_path=onnx_file_path,
            metadata=metadata,
        )

        # Upload the .onnx file to wandb
        self.logging_helper.save_to_wandb(onnx_file_path)

        # Restore original training state
        if was_training:
            self._train_mode()

    def _export_onnx_graph(self, onnx_file_path):
        motion_command = self.env.command_manager.get_state("motion_command")
        if motion_command is not None:
            export_motion_and_policy_as_onnx(
                self.actor_onnx_wrapper,
                motion_command,
                onnx_file_path,
                self.device,
            )
        else:
            export_policy_as_onnx(
                wrapper=self.actor_onnx_wrapper,
                onnx_file_path=onnx_file_path,
                example_obs_dict={"actor_obs": self._get_zero_input()},
            )

    def _post_epoch_logging(self, it, loss_dict):
        extra_log_dicts = {
            "Policy": {
                "mean_noise_std": self.actor.noise_std.mean().item(),
                "min_noise_std": self.actor.noise_std.min().item(),
                "max_noise_std": self.actor.noise_std.max().item(),
            },
        }
        loss_dict["actor_learning_rate"] = self.actor_learning_rate
        loss_dict["critic_learning_rate"] = self.critic_learning_rate
        # Use logging helper
        self.logging_helper.post_epoch_logging(it=it, loss_dict=loss_dict, extra_log_dicts=extra_log_dicts)

    def _reduce_parameters(self):
        grads = [
            param.grad.reshape(-1)
            for model in [self.actor, self.critic]
            for param in model.parameters()
            if param.grad is not None
        ]
        if not grads:
            return
        all_grads = torch.cat(grads)

        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        offset = 0
        for model in [self.actor, self.critic]:
            for param in model.parameters():
                if param.grad is not None:
                    numel = param.numel()
                    param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad))
                    offset += numel

    def _synchronize_model_weights(self):
        """Synchronize actor and critic weights across all GPUs."""
        # Broadcast actor weights from rank 0 to all other ranks
        for param in self.actor.parameters():
            torch.distributed.broadcast(param.data, src=0)

        # Broadcast critic weights from rank 0 to all other ranks
        for param in self.critic.parameters():
            torch.distributed.broadcast(param.data, src=0)

        logger.info(f"Synchronized model weights across {self.gpu_world_size} GPUs")

    ##########################################################################################
    # Code for Evaluation
    ##########################################################################################

    @property
    def actor_onnx_wrapper(self):
        class ActorWrapper(nn.Module):
            def __init__(self, actor, actor_obs_normalizer, empirical_normalization):
                super().__init__()
                self.actor = actor
                self.actor_obs_normalizer = actor_obs_normalizer
                self.empirical_normalization = empirical_normalization

            def forward(self, actor_obs):
                if self.empirical_normalization:
                    actor_obs = self.actor_obs_normalizer(actor_obs, update=False)
                return self.actor.act_inference({"actor_obs": actor_obs})

        return ActorWrapper(self.actor, self.actor_obs_normalizer, self.empirical_normalization)

    def env_step(self, actor_state):
        obs_dict, rewards, dones, extras = self.env.step(actor_state)
        actor_state.update({"obs": obs_dict, "rewards": rewards, "dones": dones, "extras": extras})
        return actor_state

    @torch.no_grad()
    def get_example_obs(self):
        """Used for exporting policy as onnx."""
        obs_dict = self.env.reset_all()
        return {
            "actor_obs": torch.cat([obs_dict[k] for k in self.actor_obs_keys], dim=1),
            "critic_obs": torch.cat([obs_dict[k] for k in self.critic_obs_keys], dim=1),
        }

    @torch.no_grad()
    def evaluate_policy(self, max_eval_steps: int | None = None):
        self._create_eval_callbacks()
        self._pre_evaluate_policy()
        actor_state = self._create_actor_state()
        self.eval_policy = self.get_inference_policy()

        obs_dict = self.env.reset_all()
        init_actions = torch.zeros(self.env.num_envs, self.num_act, device=self.device)
        actor_state.update({"obs": obs_dict, "actions": init_actions})

        critic_obs = torch.cat([actor_state["obs"][k] for k in self.critic_obs_keys], dim=1)
        actor_state["obs"]["critic_obs"] = critic_obs

        for step in itertools.islice(itertools.count(), max_eval_steps):
            actor_state["step"] = step
            actor_state = self._pre_eval_env_step(actor_state)
            actor_state = self.env_step(actor_state)
            actor_state = self._post_eval_env_step(actor_state)

        self._post_evaluate_policy()

    def _create_actor_state(self):
        return {"done_indices": [], "stop": False}

    def _create_eval_callbacks(self):
        if self.config.eval_callbacks is not None:
            for cb in self.config.eval_callbacks:
                self.eval_callbacks.append(instantiate(self.config.eval_callbacks[cb], training_loop=self))

    def _pre_evaluate_policy(self, reset_env=True):
        self._eval_mode()
        self.env.set_is_evaluating()
        if reset_env:
            _ = self.env.reset_all()

        for c in self.eval_callbacks:
            c.on_pre_evaluate_policy()

    def _post_evaluate_policy(self):
        for c in self.eval_callbacks:
            c.on_post_evaluate_policy()

    def _pre_eval_env_step(self, actor_state: dict):
        actor_obs = torch.cat([actor_state["obs"][k] for k in self.actor_obs_keys], dim=1)
        actions = self.eval_policy({"actor_obs": actor_obs})
        actor_state.update({"actions": actions})
        for c in self.eval_callbacks:
            actor_state = c.on_pre_eval_env_step(actor_state)
        return actor_state

    def _post_eval_env_step(self, actor_state):
        for c in self.eval_callbacks:
            actor_state = c.on_post_eval_env_step(actor_state)
        return actor_state

    def get_inference_policy(self, device=None):
        self.actor.eval()  # switch to evaluation mode (dropout for example)
        self.actor_obs_normalizer.eval()
        if device is not None:
            self.actor.to(device)
            self.actor_obs_normalizer.to(device)

        def policy_fn(obs: dict[str, torch.Tensor]) -> torch.Tensor:
            actor_obs = self._normalize_actor_obs(obs["actor_obs"], update=False)
            return self.actor.act_inference({"actor_obs": actor_obs})

        return policy_fn
