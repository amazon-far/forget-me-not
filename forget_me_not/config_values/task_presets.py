from __future__ import annotations

import copy
from typing import Any

SettingPath = tuple[str, ...]

_ACTOR: SettingPath = ("algo", "config", "module_dict", "actor")
_ODOMETER: SettingPath = (*_ACTOR, "odometer")
_ANKLE: SettingPath = ("action", "terms", "joint_control", "params", "ankle_linkage")
_REWARDS: SettingPath = ("reward", "terms")

_PRICE_TAGS = ["penalty_curriculum", "clamp_exempt"]

# Settings of both stepping stones tasks, with and without box
STEPPING_STONES: dict[SettingPath, Any] = {
    (*_ODOMETER, "reference_step"): "none",
    (*_ODOMETER, "yaw_from_gyro"): False,
    (*_ODOMETER, "gyro_term"): "base_ang_vel",
    (*_ODOMETER, "gyro_bias_bound_deg_s"): 0.0,
    (*_ODOMETER, "step_base"): "learned",
    (*_ODOMETER, "input_terms"): [],
    (*_ODOMETER, "camera_input"): False,
    (*_ODOMETER, "head_mask"): True,
    (*_ACTOR, "txl_attention_score_half_life_entries"): None,
    (*_ACTOR, "aux_touch_decoder"): False,
    ("algo", "config", "aux_touch_coef"): 0.0,
    ("command", "setup_terms", "locomotion_command", "params", "gyro_bias_deg_s"): "@robot:imu.gyro_bias_deg_s",
    ("command", "setup_terms", "locomotion_command", "params", "gyro_bias_range_deg_s"): "@robot:imu.gyro_bias_range_deg_s",
    (*_REWARDS, "penalty_end_stop_load"): {
        "func": "forget_me_not.managers.reward.terms.sim_to_real:penalty_end_stop_load",
        "weight": -71.3,
        "params": {"margin": 0.03, "ref_torque": 100.0},
        "tags": _PRICE_TAGS,
        "gate_by": None,
    },
    (*_REWARDS, "penalty_winding_heat"): {
        "func": "forget_me_not.managers.reward.terms.sim_to_real:penalty_winding_heat",
        "weight": -0.25,
        "params": {},
        "tags": _PRICE_TAGS,
        "gate_by": None,
    },
    (*_ANKLE, "guard"): True,
    (*_ACTOR, "aux_critic_terms"): [],
    ("algo", "config", "aux_critic_coef"): 0.0,
}

TRACKING: dict[SettingPath, Any] = {
    (*_ODOMETER, "reference_step"): "reference",
    (*_ODOMETER, "yaw_from_gyro"): True,
    (*_ODOMETER, "gyro_term"): "base_ang_vel_step_mean",
    (*_ODOMETER, "gyro_bias_bound_deg_s"): 0.15,
    (*_ODOMETER, "step_base"): "leg_kin",
    (*_ODOMETER, "input_terms"): ["actions", "base_ang_vel", "projected_gravity", "dof_pos", "dof_vel"],
    (*_ODOMETER, "camera_input"): True,
    (*_ODOMETER, "head_mask"): False,
    (*_ACTOR, "txl_attention_score_half_life_entries"): 250,
    (*_ACTOR, "aux_touch_decoder"): True,
    ("algo", "config", "aux_touch_coef"): 0.5,
    ("command", "setup_terms", "motion_command", "params", "tracker", "gyro_bias_deg_s"): [0.0, 0.0, 0.0],
    ("command", "setup_terms", "motion_command", "params", "tracker", "gyro_bias_range_deg_s"): [0.1, 0.1, 0.1],
    (*_ANKLE, "guard"): False,
    (*_ACTOR, "aux_critic_terms"): [],
    ("algo", "config", "aux_critic_coef"): 0.0,
}


def task_preset(settings: dict[str, Any]) -> dict[SettingPath, Any]:
    command_terms = (settings.get("command") or {}).get("setup_terms") or {}
    return TRACKING if "motion_command" in command_terms else STEPPING_STONES


def with_task_preset(settings: dict[str, Any]) -> dict[str, Any]:
    """Fill in each preset value that the settings miss, only where its group exists."""
    filled = copy.deepcopy(settings)
    for path, value in task_preset(settings).items():
        group: Any = filled
        for key in path[:-1]:
            group = group.get(key) if isinstance(group, dict) else None
        if isinstance(group, dict) and path[-1] not in group:
            group[path[-1]] = copy.deepcopy(value)
    return filled
