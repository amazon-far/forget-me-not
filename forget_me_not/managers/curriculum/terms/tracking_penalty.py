import torch

from holosoma.managers.curriculum.base import CurriculumTermBase


class TrackingPenaltyCurriculum(CurriculumTermBase):
    """Scale the penalty rewards of each environment by its episode length and velocity error."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.scale = torch.full((env.num_envs,), cfg.params["initial_scale"], device=env.device)
        self.levels_in_a_row = torch.zeros((env.num_envs,), dtype=torch.long, device=env.device)
        self.episode_steps = torch.zeros((env.num_envs,), dtype=torch.long, device=env.device)
        self.episode_xy_error = torch.zeros((env.num_envs,), device=env.device)
        self.xy_tracking_error = torch.zeros((), device=env.device)
        self.success_rate = torch.zeros((), device=env.device)

    def setup(self):
        self.env.reward_manager.tag_scales[self.cfg.params["tag"]] = self.scale

    def record_tracking_error(self, xy_velocity_difference):
        if self.env.is_evaluating:
            return
        self.episode_xy_error += torch.linalg.vector_norm(xy_velocity_difference, dim=1)
        self.episode_steps += 1

    def pre_reset(self, env_ids):
        completed_ids = env_ids[(self.episode_steps[env_ids] > 0) & ~self.env.manual_reset_buf[env_ids]]
        if self.env.is_evaluating or completed_ids.numel() == 0:
            return
        mean_xy_error = self.episode_xy_error[completed_ids] / self.episode_steps[completed_ids]
        long_enough = self.episode_steps[completed_ids] >= self.cfg.params["level_success_episode_length"]
        if self.cfg.params.get("truncation_is_success", False):
            long_enough = long_enough | self.env.time_out_buf[completed_ids].bool()
        success = long_enough & (mean_xy_error <= self.cfg.params["level_success_xy_vel_diff"])
        self.levels_in_a_row[completed_ids] = torch.where(success, self.levels_in_a_row[completed_ids].clamp(min=0) + 1, self.levels_in_a_row[completed_ids].clamp(max=0) - 1)
        self.scale[completed_ids] = (self.scale[completed_ids] + self.levels_in_a_row[completed_ids] * self.cfg.params["degree"]
                                     + self.cfg.params.get("episode_ramp", 0.0)).clamp(self.cfg.params["min_scale"], self.cfg.params["max_scale"])
        self.xy_tracking_error.copy_(mean_xy_error.mean())
        self.success_rate.copy_(success.float().mean())

    def reset(self, env_ids):
        self.episode_steps[env_ids] = 0
        self.episode_xy_error[env_ids] = 0.0

    def step(self):
        self.env.log_dict["penalty_scale"] = self.scale.mean()
        self.env.log_dict["penalty_xy_tracking_error"] = self.xy_tracking_error.clone()
        self.env.log_dict["penalty_success_rate"] = self.success_rate.clone()

    def state_dict(self):
        return {"scale": self.scale.detach().cpu().clone(), "levels_in_a_row": self.levels_in_a_row.detach().cpu().clone()}

    def load_state_dict(self, state):
        self.episode_steps.zero_()
        self.episode_xy_error.zero_()
        self.levels_in_a_row.zero_()
        if state["scale"].numel() == self.env.num_envs:
            self.scale.copy_(state["scale"])
            self.levels_in_a_row.copy_(state["levels_in_a_row"])
        else:
            self.scale[:] = state["scale"].float().mean()
