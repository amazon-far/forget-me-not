from __future__ import annotations

from forget_me_not.algorithms.modules.ppo_modules import PPOActor, PPOActorEncoder, PPOCritic, PPOCriticEncoder
from forget_me_not.algorithms.modules.recurrent_actor import MEMORY_MODULES, RecurrentActor


def setup_ppo_actor_module(
    obs_dim_dict,
    module_config,
    num_actions,
    init_noise_std,
    device,
    history_length: dict[str, int],
    obs_term_dims=None,
    obs_term_shapes=None,
    aux_terrain_target=None,
    aux_moving_target=None,
    aux_critic_target=None,
):
    module_type = module_config.type
    if module_type in MEMORY_MODULES:
        return RecurrentActor(obs_dim_dict, module_config, num_actions, init_noise_std, history_length, obs_term_dims, obs_term_shapes, aux_terrain_target,
                              aux_moving_target=aux_moving_target, aux_critic_target=aux_critic_target).to(device)
    if tuple(getattr(module_config, "aux_critic_terms", ()) or ()):
        raise ValueError(f"aux_critic_terms decodes the actor's memory vector, and a {module_type} actor has none; use a memory backbone.")
    if module_config.aux_terrain_decoder:
        raise ValueError(f"aux_terrain_decoder decodes the actor's memory vector, and a {module_type} actor has none; use a memory backbone.")
    if getattr(module_config, "aux_moving_decoder", False) and module_type != "MLP":
        raise ValueError(f"aux_moving_decoder decodes the actor's memory vector, and a {module_type} actor has none; use a memory backbone.")
    if getattr(module_config, "aux_odometry_head", 0) or getattr(module_config, "aux_standing_head", False):
        raise ValueError(f"aux_odometry_head and aux_standing_head decode the actor's memory vector, and a {module_type} actor has none; use a memory backbone.")
    if module_type in ["MLPEncoder", "CNNEncoder"]:
        return PPOActorEncoder(
            obs_dim_dict=obs_dim_dict,
            module_config_dict=module_config,
            num_actions=num_actions,
            init_noise_std=init_noise_std,
        ).to(device)
    if module_type == "MLP":
        return PPOActor(
            obs_dim_dict=obs_dim_dict,
            module_config_dict=module_config,
            num_actions=num_actions,
            init_noise_std=init_noise_std,
            history_length=history_length,
            obs_term_dims=obs_term_dims,
            obs_term_shapes=obs_term_shapes,
            **({"aux_moving_target": aux_moving_target} if getattr(module_config, "aux_moving_decoder", False) else {}),
        ).to(device)

    raise ValueError(f"Invalid actor type: {module_type}")


def setup_ppo_critic_module(
    obs_dim_dict,
    module_config,
    device,
    history_length: dict[str, int],
    obs_term_dims=None,
    obs_term_shapes=None,
):
    module_type = module_config.type
    if module_type in MEMORY_MODULES:
        from forget_me_not.algorithms.modules.critic_memory import RecurrentCritic

        return RecurrentCritic(obs_dim_dict, module_config, history_length, obs_term_dims, obs_term_shapes).to(device)
    if module_type in ["MLPEncoder", "CNNEncoder"]:
        return PPOCriticEncoder(
            obs_dim_dict=obs_dim_dict,
            module_config_dict=module_config,
        ).to(device)
    if module_type == "MLP":
        return PPOCritic(
            obs_dim_dict=obs_dim_dict,
            module_config_dict=module_config,
            history_length=history_length,
            obs_term_dims=obs_term_dims,
            obs_term_shapes=obs_term_shapes,
        ).to(device)
    raise ValueError(f"Invalid critic type: {module_type}")
