import math

import torch

from holosoma.managers.observation.base import ObservationTermBase
from holosoma.utils.rotations import get_euler_xyz


def coarse_row_count(params) -> int:
    if "fine_x_min" not in params:
        return 0
    return math.floor((float(params["fine_x_min"]) - float(params["x_min"]) + 1e-6) / float(params["coarse_spacing"]))


def sample_rows(params, device=None) -> torch.Tensor:
    """Return the x rows of the grid in ascending order, coarse behind fine_x_min and fine ahead."""
    if "fine_x_min" not in params:
        return torch.arange(params["x_min"], params["x_max"] + 1e-6, params["spacing"], device=device)
    fine = torch.arange(params["fine_x_min"], params["x_max"] + 1e-6, params["spacing"], device=device)
    steps = torch.arange(coarse_row_count(params), 0, -1, device=device, dtype=fine.dtype)
    coarse = float(params["fine_x_min"]) - steps * float(params["coarse_spacing"])
    return torch.cat((coarse, fine))


class TerrainHeightSamples(ObservationTermBase):
    """Sample terrain heights relative to the root on a grid in the robot's yaw frame."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.terrain_state = env.terrain_manager.get_state("locomotion_terrain")
        x = sample_rows(cfg.params, env.device)
        y = torch.arange(-cfg.params["half_width"], cfg.params["half_width"] + 1e-6, cfg.params["spacing"], device=env.device)
        grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
        self.grid_shape = (x.numel(), y.numel())
        self.points = torch.stack((grid_x.flatten(), grid_y.flatten()), dim=-1)
        self.visible = torch.ones((self.points.shape[0],), device=env.device, dtype=torch.bool)
        if cfg.params["fov_degrees"] < 180.0:
            self.visible = self.points[:, 1].abs() <= self.points[:, 0].abs() * math.tan(math.radians(cfg.params["fov_degrees"]) / 2.0)
        self.world_points = torch.zeros((env.num_envs, self.points.shape[0], 3), device=env.device)
        self.valid = torch.zeros((env.num_envs, self.points.shape[0]), device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        pass

    def __call__(self, env, **kwargs):
        position = env.simulator.robot_root_states[:, :3]
        _, _, yaw = get_euler_xyz(env.simulator.robot_root_states[:, 3:7], w_last=True)
        self.world_points[:, :, 0] = position[:, 0, None] + torch.cos(yaw)[:, None] * self.points[:, 0] - torch.sin(yaw)[:, None] * self.points[:, 1]
        self.world_points[:, :, 1] = position[:, 1, None] + torch.sin(yaw)[:, None] * self.points[:, 0] + torch.cos(yaw)[:, None] * self.points[:, 1]
        self.world_points[:, :, 2] = self.terrain_state.query_terrain_heights(self.world_points[:, :, :2].reshape(-1, 2)).reshape(env.num_envs, -1)
        self.valid = self.visible[None, :] & torch.isfinite(self.world_points[:, :, 2])
        height = (self.world_points[:, :, 2] - position[:, 2, None]).clamp(-2.0, 2.0)
        return torch.where(self.valid, height, 0.0)
