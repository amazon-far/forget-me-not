import torch

from holosoma.managers.randomization.base import RandomizationTermBase


class PushRandomizer(RandomizationTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.max_push_vel = torch.tensor(cfg.params["max_push_vel"], dtype=torch.float32, device=env.device)
        self.env_ids = torch.arange(env.num_envs, device=env.device)
        self.last_push_step = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)

    def setup(self, sampler):
        pass

    def reset(self, env_ids, sampler):
        if env_ids is None:
            self.last_push_step[:] = -1
        else:
            self.last_push_step[env_ids] = -1

    def step(self, sampler):
        if self.env.is_evaluating or not self.cfg.params["enabled"]:
            return
        # Include the time step of the episode so that the keyed sampler draws a new value each step
        samples = sampler.draw([0.0, 1.0], env_ids=self.env_ids, coords=(self.env.episode_length_buf,), device=self.env.device)
        push_env_ids = self.env_ids[samples < self.cfg.params["probability"]]
        if push_env_ids.numel() == 0:
            return
        self.env._push_robots(push_env_ids)
        self.last_push_step[push_env_ids] = self.env.episode_length_buf[push_env_ids]
