from __future__ import annotations

import numpy as np
import torch

from holosoma.managers.termination.base import TerminationTermBase
from holosoma.utils.rotations import quaternion_to_matrix, wrap_to_pi


def _motion(env):
    return env.command_manager.get_state("motion_command")


def lane_departure(env, max_distance: float = 0.6, **_) -> torch.Tensor:
    motion = _motion(env)
    return torch.norm(motion.ref_pos_w[:, :2] - motion.robot_ref_pos_w[:, :2], dim=-1) > max_distance


def path_departure(env, max_distance: float = 0.6, window_s: float = 1.5, **_) -> torch.Tensor:
    """Test only the current frame. The JAX environment tests every frame within window_s."""
    return lane_departure(env, max_distance)


def lateral_heading(quat: torch.Tensor) -> torch.Tensor:
    """Return the heading from the lateral axis, which stays defined when the body bends forward."""
    mat = quaternion_to_matrix(quat, w_last=True)
    return torch.atan2(mat[..., 1, 1], mat[..., 0, 1]) - 0.5 * torch.pi


def torso_yaw_departure(env, max_angle: float = 0.785, **_) -> torch.Tensor:
    motion = _motion(env)
    return wrap_to_pi(lateral_heading(motion.robot_ref_quat_w) - lateral_heading(motion.ref_quat_w)).abs() > max_angle


class ObstacleContact(TerminationTermBase):
    """Terminate when a robot collision sphere is inside an active obstacle box."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from forget_me_not.environments.jax.tracking import obstacles

        simulator = env.simulator
        model = simulator.root_model
        body_ids = np.asarray(simulator.body_ids)
        try:
            spheres = obstacles.robot_spheres(model, body_ids)
        except NotImplementedError:
            # The box model adds geoms, skip them
            skip = obstacles.grasp_geom_ids(model, getattr(getattr(simulator, "simulator_config", None), "grasp_contacts", None))
            if not skip:
                raise
            spheres = obstacles.robot_spheres(model, body_ids, skip_geoms=skip)
        self.geom_ids = torch.as_tensor(spheres.geom_ids, dtype=torch.long, device=env.device)
        self.local = torch.as_tensor(spheres.local, device=env.device)
        self.radius = torch.as_tensor(spheres.radius, device=env.device)

    def _geom_poses(self):
        backend = self.env.simulator.backend
        data = getattr(backend, "mjw_data", None)
        if data is not None:
            import warp as wp

            return wp.to_torch(data.geom_xpos), wp.to_torch(data.geom_xmat).reshape(data.geom_xmat.shape[0], -1, 3, 3)
        root = self.env.simulator.root_data
        return torch.as_tensor(root.geom_xpos, device=self.env.device)[None], torch.as_tensor(root.geom_xmat, device=self.env.device).reshape(1, -1, 3, 3)

    def __call__(self, env, **kwargs) -> torch.Tensor:
        terrain = env.terrain_manager.get_state("locomotion_terrain")
        centres, halves = terrain.box_positions[:, 1:], terrain.box_half_sizes[:, 1:]
        if centres.shape[1] == 0:
            return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        geom_pos, geom_mat = self._geom_poses()
        pos, mat = geom_pos[:, self.geom_ids].float(), geom_mat[:, self.geom_ids].float()
        points = pos + torch.einsum("nsij,sj->nsi", mat, self.local)
        gap = (points[:, :, None, :] - centres[:, None, :, :]).abs() - halves[:, None, :, :]
        distance = gap.clamp(min=0.0).norm(dim=-1)
        active = centres[:, :, 2] > -1.0
        return ((distance < self.radius[None, :, None]) & active[:, None, :]).any(dim=(1, 2))

    def reset(self, env_ids=None) -> None:
        pass
