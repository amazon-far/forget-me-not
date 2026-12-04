from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import nn
from torch.distributions import Normal

from holosoma.config_types.algo import ModuleConfig

from forget_me_not.algorithms.modules.modules import BaseModule


class ClampPassingGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, low, high):
        return x.clamp(min=low, max=high)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None, None


class PPOActor(nn.Module):
    def __init__(
        self,
        obs_dim_dict,
        module_config_dict: ModuleConfig,
        num_actions,
        init_noise_std,
        history_length: dict[str, int],
        obs_term_dims=None,
        obs_term_shapes=None,
        aux_moving_target=None,
    ):
        super().__init__()

        module_config_dict = self._process_module_config(module_config_dict, num_actions)

        self.actor_module = BaseModule(obs_dim_dict, module_config_dict, history_length, obs_term_dims, obs_term_shapes)
        for layer in self.actor_module.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(layer.weight, gain=0.01 if layer is self.actor_module.module[-1] else 2**0.5)
                nn.init.zeros_(layer.bias)
        if getattr(module_config_dict, "aux_moving_decoder", False):
            if aux_moving_target is None:
                raise ValueError("aux_moving_decoder needs its target in the critic (ModuleConfig.aux_moving_term); PPO builds it from the observation manager.")
            last = self.actor_module.module[-1]
            assert isinstance(last, nn.Linear), type(last)
            decoder = nn.Linear(last.in_features, aux_moving_target.dim)
            nn.init.orthogonal_(decoder.weight, gain=2**0.5)
            nn.init.zeros_(decoder.bias)
            self.actor_module.aux_moving_target = aux_moving_target
            self.actor_module.aux_moving_decoder = decoder

        self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        self.mean_clip = module_config_dict.mean_clip
        self.min_noise_std = module_config_dict.min_noise_std
        self.max_noise_std = module_config_dict.max_noise_std
        self.min_mean_noise_std = module_config_dict.min_mean_noise_std
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)
        print(f"Actor Module: {self.actor_module}")

    def _process_module_config(self, module_config_dict, num_actions):
        for idx, output_dim in enumerate(module_config_dict.output_dim):
            if output_dim == "robot_action_dim":
                module_config_dict.output_dim[idx] = num_actions
        return module_config_dict

    @property
    def actor(self):
        return self.actor_module

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    @property
    def noise_std(self):
        if getattr(self, "noise_std_pass_gradient", False) and (self.min_noise_std is not None or self.max_noise_std is not None):
            std = ClampPassingGradient.apply(
                self.log_std,
                math.log(self.min_noise_std) if self.min_noise_std is not None else None,
                math.log(self.max_noise_std) if self.max_noise_std is not None else None,
            ).exp()
        elif self.min_noise_std is not None or self.max_noise_std is not None:
            std = self.log_std.clamp(
                min=math.log(self.min_noise_std) if self.min_noise_std is not None else None,
                max=math.log(self.max_noise_std) if self.max_noise_std is not None else None,
            ).exp()
        else:
            std = self.log_std.exp()
        if self.min_noise_std is None and self.min_mean_noise_std is not None:
            if std.mean() < self.min_mean_noise_std:
                std = std * (self.min_mean_noise_std / (std.mean() + 1e-6))
        return std

    def update_distribution(self, actor_obs):
        mean = self.actor(actor_obs).float()
        if self.mean_clip is not None:
            mean = mean.clamp(-self.mean_clip, self.mean_clip)
        self.distribution = Normal(mean, self.noise_std.expand_as(mean))

    def act(self, policy_state_dict):
        self.update_distribution(policy_state_dict["actor_obs"])
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, policy_state_dict):
        mean = self.actor(policy_state_dict["actor_obs"]).float()
        if self.mean_clip is not None:
            mean = mean.clamp(-self.mean_clip, self.mean_clip)
        return mean

    def to_cpu(self):
        self.actor = deepcopy(self.actor).to("cpu")
        self.log_std.to("cpu")


class PPOCritic(nn.Module):
    def __init__(self, obs_dim_dict, module_config_dict, history_length: dict[str, int], obs_term_dims=None, obs_term_shapes=None):
        super().__init__()
        self.critic_module = BaseModule(obs_dim_dict, module_config_dict, history_length, obs_term_dims, obs_term_shapes)
        for layer in self.critic_module.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(layer.weight, gain=1.0 if layer is self.critic_module.module[-1] else 2**0.5)
                nn.init.zeros_(layer.bias)
        print(f"Critic Module: {self.critic_module}")

    @property
    def critic(self):
        return self.critic_module

    def reset(self, dones=None):
        pass

    def evaluate(self, policy_state_dict):
        critic_obs = policy_state_dict["critic_obs"]
        return self.critic(critic_obs)

    def get_hidden_states(self):
        return None

    def set_hidden_states(self, hidden_states):
        pass


class PPOActorEncoder(PPOActor):
    def __init__(self, obs_dim_dict, module_config_dict, num_actions, init_noise_std):
        super().__init__(obs_dim_dict, module_config_dict, num_actions, init_noise_std)
        self.module_input_name = module_config_dict.layer_config.module_input_name
        self.encoder_input_name = module_config_dict.layer_config.encoder_input_name

    def _get_input(self, actor_obs: torch.Tensor) -> torch.Tensor:
        if actor_obs.shape[-1] != self.actor_module.input_dim:
            raise ValueError(f"Actor Obs must be {self.actor_module.input_dim}, got {actor_obs.shape[-1]}")
        self.encoder_obs = actor_obs[..., self.actor_module.input_indices_dict[self.encoder_input_name]]
        self.actor_encoder_obs = (
            self.actor_module.encoder(self.encoder_obs) if self.actor_module.encoder is not None else self.encoder_obs
        )
        self.actor_state_obs = torch.cat(
            [
                actor_obs[..., self.actor_module.input_indices_dict[actor_input_name]]
                for actor_input_name in self.module_input_name
            ],
            -1,
        )
        return torch.cat((self.actor_encoder_obs, self.actor_state_obs), dim=-1)

    def act(self, policy_state_dict):
        actor_obs = policy_state_dict["actor_obs"]
        input_actor = self._get_input(actor_obs)
        return super().act({"actor_obs": input_actor})

    def act_inference(self, policy_state_dict):
        actor_obs = policy_state_dict["actor_obs"]
        input_actor = self._get_input(actor_obs)
        return super().act_inference({"actor_obs": input_actor})


class PPOCriticEncoder(PPOCritic):
    def __init__(self, obs_dim_dict, module_config_dict):
        super().__init__(obs_dim_dict, module_config_dict)
        self.module_input_name = module_config_dict.layer_config.module_input_name
        self.encoder_input_name = module_config_dict.layer_config.encoder_input_name

    def _get_input(self, critic_obs: torch.Tensor) -> torch.Tensor:
        if critic_obs.shape[-1] != self.critic_module.input_dim:
            raise ValueError(f"Critic Obs must be {self.critic_module.input_dim}, got {critic_obs.shape[-1]}")
        self.encoder_obs = critic_obs[..., self.critic_module.input_indices_dict[self.encoder_input_name]]
        self.critic_encoder_obs = (
            self.critic_module.encoder(self.encoder_obs) if self.critic_module.encoder is not None else self.encoder_obs
        )
        self.critic_state_obs = torch.cat(
            [
                critic_obs[..., self.critic_module.input_indices_dict[critic_input_name]]
                for critic_input_name in self.module_input_name
            ],
            -1,
        )
        return torch.cat((self.critic_encoder_obs, self.critic_state_obs), dim=-1)

    def evaluate(self, policy_state_dict):
        critic_obs = policy_state_dict["critic_obs"]
        input_critic = self._get_input(critic_obs)
        return super().evaluate({"critic_obs": input_critic})
