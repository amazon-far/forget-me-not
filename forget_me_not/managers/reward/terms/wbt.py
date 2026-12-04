"""Reward terms for Whole Body Tracking tasks."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, List

import torch
from loguru import logger

from holosoma.config_types.reward import RewardTermCfg
from holosoma.managers.command.terms.wbt import MotionCommand
from holosoma.managers.reward.base import RewardTermBase
from holosoma.utils.rotations import quat_error_magnitude

if TYPE_CHECKING:
    from holosoma.envs.wbt.wbt_manager import WholeBodyTrackingManager


def _get_motion_command_and_assert_type(env: WholeBodyTrackingManager) -> MotionCommand:
    motion_command = env.command_manager.get_state("motion_command")
    assert motion_command is not None, "motion_command not found in command manager"
    assert isinstance(motion_command, MotionCommand), f"Expected MotionCommand, got {type(motion_command)}"
    return motion_command


#########################################################################################################
## terms same to managers/reward/terms/locomotion.py
#########################################################################################################


def penalty_action_rate(env: WholeBodyTrackingManager, ref_relative: bool = False) -> torch.Tensor:
    """Penalize changes in actions between steps.

    Note: ref_relative is used by the JAX tracking environment only.

    Args:
        env: The environment instance

    Returns:
        Reward tensor [num_envs]
    """
    actions = env.action_manager.action
    prev_actions = env.action_manager.prev_action
    return torch.sum(torch.square(prev_actions - actions), dim=1)


def limits_dof_pos(env: WholeBodyTrackingManager, soft_dof_pos_limit: float = 0.95, ref_relax: bool = False) -> torch.Tensor:
    """Penalize joint positions too close to limits.

    Note: ref_relax is used by the JAX tracking environment only.

    Args:
        env: The environment instance
        soft_dof_pos_limit: Soft limit as fraction of hard limit

    Returns:
        Reward tensor [num_envs]
    """
    # Use soft limits as fraction of hard limits
    m = (env.simulator.hard_dof_pos_limits[:, 0] + env.simulator.hard_dof_pos_limits[:, 1]) / 2  # type: ignore[attr-defined]
    r = env.simulator.hard_dof_pos_limits[:, 1] - env.simulator.hard_dof_pos_limits[:, 0]  # type: ignore[attr-defined]
    lower_soft_limit = m - 0.5 * r * soft_dof_pos_limit
    upper_soft_limit = m + 0.5 * r * soft_dof_pos_limit

    out_of_limits = -(env.simulator.dof_pos - lower_soft_limit).clip(max=0.0)  # lower limit
    out_of_limits += (env.simulator.dof_pos - upper_soft_limit).clip(min=0.0)
    return torch.sum(out_of_limits, dim=1)


#########################################################################################################
## terms specific to Whole Body Tracking
#########################################################################################################

# ================================================================================================
# Robot Tracking Rewards
# ================================================================================================


def motion_global_ref_position_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.ref_pos_w - motion_command.robot_ref_pos_w), dim=-1)
    return torch.exp(-error / sigma**2)


def motion_global_ref_orientation_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = quat_error_magnitude(motion_command.ref_quat_w, motion_command.robot_ref_quat_w) ** 2
    return torch.exp(-error / sigma**2)


def motion_no_drift_exp(env: WholeBodyTrackingManager, sigma_xy: float, sigma_yaw: float) -> torch.Tensor:
    """Reward a small planar position and heading error to the reference."""
    from forget_me_not.managers.termination.terms.tracker import lateral_heading
    from holosoma.utils.rotations import wrap_to_pi

    motion_command = _get_motion_command_and_assert_type(env)
    d_xy = torch.sum(torch.square(motion_command.ref_pos_w[..., :2] - motion_command.robot_ref_pos_w[..., :2]), dim=-1)
    d_yaw = wrap_to_pi(lateral_heading(motion_command.robot_ref_quat_w) - lateral_heading(motion_command.ref_quat_w))
    return torch.exp(-d_xy / sigma_xy**2) * torch.exp(-torch.square(d_yaw) / sigma_yaw**2)


def motion_relative_body_position_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.body_pos_relative_w - motion_command.robot_body_pos_w), dim=-1)
    return torch.exp(-error.mean(-1) / sigma**2)


# The terms below that return zeros are computed by the JAX tracking environment only
def motion_relative_body_subset_position_error_exp(env: WholeBodyTrackingManager, sigma: float, body_names=(), far_gate=None) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_path_distance_exp(env: WholeBodyTrackingManager, free_m: float = 1.0, sigma: float = 0.5, window_s: float = 2.0) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_global_ref_proximity_linear(env: WholeBodyTrackingManager, cap_m: float) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_relative_feet_position_error_linear(env: WholeBodyTrackingManager, cap_m: float = 0.5, body_names=(), **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_contact_schedule_mismatch(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_extra_contact_switch(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_global_ref_closing_rate(env: WholeBodyTrackingManager, max_rate_mps: float = 2.0, eps_m: float = 0.1) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_global_ref_approach_far(env: WholeBodyTrackingManager, start_m: float, max_rate_mps: float = 2.0, eps_m: float = 0.1) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_global_ref_progress_far(env: WholeBodyTrackingManager, start_m: float, max_rate_mps: float = 2.0, eps_m: float = 0.1) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_joint_pos_error_exp(env: WholeBodyTrackingManager, sigma: float, far_gate=None) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_obstacle_touch(env: WholeBodyTrackingManager) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_obstacle_rejoin(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_obstacle_far_after(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_obstacle_near_miss(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_obstacle_limb_near(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_obstacle_barrier(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_global_ref_heading_error_l1(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_reference_stall(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_obstacle_field(env: WholeBodyTrackingManager, **_) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


def motion_relative_body_orientation_error_exp(env: WholeBodyTrackingManager, sigma: float, far_gate=None) -> torch.Tensor:
    # far_gate is used by the JAX tracking environment only
    motion_command = _get_motion_command_and_assert_type(env)
    error = quat_error_magnitude(motion_command.body_quat_relative_w, motion_command.robot_body_quat_w) ** 2
    return torch.exp(-error.mean(-1) / sigma**2)


def motion_global_body_lin_vel(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.body_lin_vel_w - motion_command.robot_body_lin_vel_w), dim=-1)
    return torch.exp(-error.mean(-1) / sigma**2)


def motion_global_body_ang_vel(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.body_ang_vel_w - motion_command.robot_body_ang_vel_w), dim=-1)
    return torch.exp(-error.mean(-1) / sigma**2)


# ================================================================================================
# Object Tracking Rewards
# ================================================================================================


def object_global_ref_position_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = torch.sum(torch.square(motion_command.object_pos_w - motion_command.simulator_object_pos_w), dim=-1)
    return torch.exp(-error / sigma**2)


def object_global_ref_orientation_error_exp(env: WholeBodyTrackingManager, sigma: float) -> torch.Tensor:
    motion_command = _get_motion_command_and_assert_type(env)
    error = quat_error_magnitude(motion_command.object_quat_w, motion_command.simulator_object_quat_w) ** 2
    return torch.exp(-error / sigma**2)


# ================================================================================================
# Undesired Contacts Rewards
# ================================================================================================


class UndesiredContacts(RewardTermBase):
    def __init__(self, cfg: RewardTermCfg, env: WholeBodyTrackingManager):
        super().__init__(cfg, env)
        self.env = env
        pattern = cfg.params.get("undesired_contacts_body_names", "")
        body_names = self.env.simulator.body_names
        undesired_contacts_body_names = [body_name for body_name in body_names if re.match(pattern, body_name)]
        # The default empty pattern "" matches every body, so an empty result can only come from an
        # explicit, non-empty pattern that matched nothing: warn
        if pattern and not undesired_contacts_body_names:
            logger.warning(
                f"UndesiredContacts: pattern '{pattern}' matched no body names in "
                f"{body_names}; contact penalty will be a permanent no-op (always zero)."
            )
        self.undesired_contacts_body_indexes = self._get_index_of_a_in_b(
            undesired_contacts_body_names,
            body_names,
            self.env.device,
        )
        self.threshold = cfg.params.get("threshold", 1.0)

    def __call__(self, env: WholeBodyTrackingManager, **kwargs) -> torch.Tensor:
        # (num_envs, history_length, num_bodies, 3)
        net_contact_forces = self.env.simulator.contact_forces_history
        is_contact = (
            torch.max(torch.norm(net_contact_forces[:, :, self.undesired_contacts_body_indexes], dim=-1), dim=1)[0]
            > self.threshold
        )
        return torch.sum(is_contact, dim=1)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    #########################################################################################################
    ## Internal Helper functions
    #########################################################################################################
    def _get_index_of_a_in_b(self, a_names: List[str], b_names: List[str], device: str = "cpu") -> torch.Tensor:
        indexes = []
        for name in a_names:
            assert name in b_names, f"The specified name ({name}) doesn't exist: {b_names}"
            indexes.append(b_names.index(name))
        return torch.tensor(indexes, dtype=torch.long, device=device)
