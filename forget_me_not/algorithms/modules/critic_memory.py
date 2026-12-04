from __future__ import annotations

import dataclasses

from torch import nn

from forget_me_not.algorithms.modules.memory import load_backbones

CRITIC_MEMORY_MODES = ("copy_actor", "copy_actor_raw")

CRITIC_MEMORY_TAGS = ("true_step",)
# Observation of the critic that holds the true robot displacement per time step
TRUE_STEP_TERM = "odometer_step_true"

CRITIC_OWN_FIELDS = (
    "input_dim", "output_dim", "layer_config", "observation_encoders", "observation_encoder_type", "observation_encoder_cnn_channels",
    "observation_encoder_cnn_strides", "observation_encoder_checkpoint_size",
)

ACTOR_ONLY_FIELDS = (
    "aux_terrain_decoder", "aux_terrain_hidden_dim",
    "aux_moving_decoder", "aux_moving_term", "aux_odometry_head", "aux_standing_head",
    "aux_critic_terms", "aux_critic_mask_term",
    "odometer", "min_noise_std", "max_noise_std", "mean_clip", "min_mean_noise_std",
    "txl_pose_code", "txl_pose_tag", "txl_age_head", "txl_age_head_code", "txl_age_code",
)


# Pose tag fields that the critic copies from the actor
TAG_FIELDS = tuple(name for name in ("txl_pose_code", "txl_pose_tag") if name in ACTOR_ONLY_FIELDS)


def memory_types() -> frozenset:
    return frozenset(load_backbones())


def check_critic_memory(config) -> str | None:
    mode = getattr(config, "critic_memory", None)
    if mode is not None and mode not in CRITIC_MEMORY_MODES:
        raise ValueError(f"PPOConfig.critic_memory is None (off) or one of {CRITIC_MEMORY_MODES}, got {mode!r}")
    return mode


def check_critic_memory_tag(config) -> str | None:
    tag = getattr(config, "critic_memory_tag", None)
    if tag is None:
        return None
    if tag not in CRITIC_MEMORY_TAGS:
        raise ValueError(f"PPOConfig.critic_memory_tag is None (off) or one of {CRITIC_MEMORY_TAGS}, got {tag!r}")
    if getattr(config, "critic_memory", None) is None:
        raise ValueError("PPOConfig.critic_memory_tag gives the critic's memory copy its place tag: it needs PPOConfig.critic_memory")
    return tag


def critic_memory_config(actor_config, critic_config, mode="copy_actor", tag=None):
    """Return the actor's memory config with the critic's own inputs, outputs and heads."""
    if mode is None or actor_config.type not in memory_types():
        if tag is not None:
            raise ValueError("PPOConfig.critic_memory_tag needs PPOConfig.critic_memory and a memory actor (there is no memory copy to tag)")
        return critic_config
    if mode not in CRITIC_MEMORY_MODES:
        raise ValueError(f"PPOConfig.critic_memory {mode!r}: one of {CRITIC_MEMORY_MODES}")
    names = {item.name for item in dataclasses.fields(actor_config)}
    unknown = [name for name in (*CRITIC_OWN_FIELDS, *ACTOR_ONLY_FIELDS) if name not in names]
    assert not unknown, f"critic_memory: fields not in ModuleConfig {unknown}"
    kept = {name: getattr(critic_config, name) for name in (*CRITIC_OWN_FIELDS, *ACTOR_ONLY_FIELDS)}
    kept["input_dim"] = list(critic_config.input_dim)
    kept["output_dim"] = list(critic_config.output_dim)
    if mode == "copy_actor_raw":
        kept["memory_combine_method"] = "raw"
    if tag is not None:
        # The critic keeps the actor's pose tags and updates them with the true robot displacements
        if tag not in CRITIC_MEMORY_TAGS:
            raise ValueError(f"PPOConfig.critic_memory_tag {tag!r}: one of {CRITIC_MEMORY_TAGS}")
        if not str(getattr(actor_config, "txl_pose_code", "") or ""):
            raise ValueError("PPOConfig.critic_memory_tag copies the actor's place tag: the actor's memory has none (ModuleConfig.txl_pose_code)")
        for name in TAG_FIELDS:
            del kept[name]
        kept["txl_pose_step_term"] = TRUE_STEP_TERM
    return dataclasses.replace(actor_config, **kept)


class RecurrentCritic(nn.Module):
    """Asymmetric critic with its own memory backbone and memory."""

    def __init__(self, obs_dim_dict, module_config_dict, history_length, obs_term_dims=None, obs_term_shapes=None):
        super().__init__()
        modules = load_backbones()
        if module_config_dict.type not in modules:
            raise ValueError(f"RecurrentCritic needs a memory backbone type, got {module_config_dict.type}")
        self.critic_module = modules[module_config_dict.type](obs_dim_dict, module_config_dict, history_length, obs_term_dims, obs_term_shapes)
        for layer in self.critic_module.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(layer.weight, gain=1.0 if layer is self.critic_module.module[-1] else 2**0.5)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        self.critic_module.init_backbone_parameters()
        print(f"Critic Module (critic_memory copy_actor): {self.critic_module}")

    @property
    def critic(self):
        return self.critic_module

    def reset(self, dones=None):
        pass

    def evaluate(self, policy_state_dict):
        raise NotImplementedError("the memory critic (PPOConfig.critic_memory) runs in the JAX learner only (JaxPPO)")

    def get_hidden_states(self):
        return None

    def set_hidden_states(self, hidden_states):
        pass
