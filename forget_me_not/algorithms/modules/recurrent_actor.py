import torch
from torch import nn
from torch.distributions import Normal

from forget_me_not.algorithms.modules.memory import load_backbones
from forget_me_not.algorithms.modules.ppo_modules import PPOActor

MEMORY_MODULES = load_backbones()


class RecurrentActor(PPOActor):
    def __init__(self, obs_dim_dict, module_config_dict, num_actions, init_noise_std, history_length, obs_term_dims=None, obs_term_shapes=None, aux_terrain_target=None,
                 aux_moving_target=None, aux_critic_target=None):
        nn.Module.__init__(self)
        module_config_dict = self._process_module_config(module_config_dict, num_actions)
        self.actor_module = MEMORY_MODULES[module_config_dict.type](obs_dim_dict, module_config_dict, history_length, obs_term_dims, obs_term_shapes, aux_terrain_target=aux_terrain_target,
                                                                    aux_moving_target=aux_moving_target,
                                                                    **({"aux_critic_target": aux_critic_target} if aux_critic_target is not None else {}))
        for layer in self.actor_module.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(layer.weight, gain=0.01 if layer is self.actor_module.module[-1] else 2**0.5)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        self.actor_module.init_backbone_parameters()
        if getattr(self.actor_module, "odometer_side_state_dim", 0):
            self.actor_module.init_side_odometer()
        self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        self.mean_clip = module_config_dict.mean_clip
        self.min_noise_std = module_config_dict.min_noise_std
        self.max_noise_std = module_config_dict.max_noise_std
        self.min_mean_noise_std = module_config_dict.min_mean_noise_std
        self.distribution = None
        Normal.set_default_validate_args(False)

    def reset(self, dones=None):
        self.actor_module.reset(dones)
