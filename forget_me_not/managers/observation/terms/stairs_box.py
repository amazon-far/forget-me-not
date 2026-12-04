from __future__ import annotations

from forget_me_not.managers.command.terms.stairs_box import BoxView, box_view, grasp_targets
from holosoma.utils.safe_torch_import import torch


def visible(view: BoxView, max_range: float, min_forward: float, half_fov: float) -> torch.Tensor:
    forward, lateral = view.rel[:, 0], view.rel[:, 1]
    distance = torch.sqrt(forward * forward + lateral * lateral)
    bearing = torch.atan2(lateral, forward)
    return ((forward >= min_forward) & (distance <= max_range) & (bearing.abs() <= half_fov)).to(view.rel.dtype)


def pose_value(view: BoxView, max_range: float, min_forward: float, half_fov: float) -> torch.Tensor:
    flag = visible(view, max_range, min_forward, half_fov)
    return torch.cat([view.rel * flag[:, None], view.axes_rel * flag[:, None], flag[:, None]], dim=-1)


def box_pose_b(env, max_range: float = 4.0, min_forward: float = 0.15, half_fov: float = 0.76) -> torch.Tensor:
    """Return the box pose in the pelvis yaw frame, zeroed when out of view, and a flag. [N, 10]."""
    return pose_value(box_view(env), max_range, min_forward, half_fov)


def box_state_b(env) -> torch.Tensor:
    view = box_view(env)
    return torch.cat([view.rel, view.axes_rel, view.vel_rel], dim=-1)


def box_palms(env, grasp_x: float = 0.10, palm_thickness: float = 0.01) -> torch.Tensor:
    view = box_view(env)
    return (view.palm_local - grasp_targets(view.half, grasp_x, palm_thickness)[None]).reshape(-1, 6)


PAD_DEPTH_RANGE = (-0.05, 0.01)  # m


def pad_depth_value(pad_depth: torch.Tensor) -> torch.Tensor:
    return pad_depth.clamp(PAD_DEPTH_RANGE[0], PAD_DEPTH_RANGE[1]) * 20.0


def box_pad_depth(env) -> torch.Tensor:
    view = box_view(env)
    if view.pad_depth is None:
        raise ValueError("box_pad_depth needs simulator.config.grasp_contacts.pad_depth")
    return pad_depth_value(view.pad_depth)


def box_clearance(env) -> torch.Tensor:
    view = box_view(env)
    return (view.bottom - view.support)[:, None]


def box_task(env) -> torch.Tensor:
    command = env.command_manager.get_state("locomotion_command")
    view = box_view(env)
    phase = torch.nn.functional.one_hot(command.phase.clamp(0, 3), 4).to(view.rel.dtype)
    stage = torch.nn.functional.one_hot(command.stage.clamp(0, 3), 4).to(view.rel.dtype)
    from forget_me_not.managers.command.terms.stairs_box import yaw_frame

    goal = yaw_frame(command.goal_positions - env.simulator.robot_root_states[:, :3], view.yaw)
    return torch.cat([phase, stage, goal], dim=-1)
