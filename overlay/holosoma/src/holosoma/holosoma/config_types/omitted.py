from __future__ import annotations

import dataclasses
from typing import Any

OMITTED_WHEN_DEFAULT: dict[str, tuple[str, ...]] = {
    "PPOConfig": (
                  "kl_rollback_max_streak",
                  "aux_moving_clip_log",
                  "aux_terrain_hide_from_critic",
                  "symmetry_replace",
                  "aux_critic_coef",
                  "noise_std_bound",
                  "critic_memory",
                  "critic_memory_tag"),
    "RobotControlConfig": ("action_scale_floor", "residual_to_reference", "residual_to_reference_joints"),
    "SimulatorInitConfig": ("self_collision", "solver_iterations", "solver_ls_iterations"),
    "SelfCollisionConfig": ("slim_hands",),
    "ObsTermCfg": ("noise_std",
                   "noise_std_range",
                   "noise_motion", "noise_motion_scale_range", "bias_pitch_deg_range", "bias_range",
                   "mean_steps"),
    "ModuleConfig": (
                     "gru_down_projection_dim",
                     "deltanet_beta_scale",
                     "mamba_head_dim",
                     "backbone_frame_stride",
                     "odometer",
                     "aux_critic_terms", "aux_critic_mask_term",
                     "txl_long_term_stride", "txl_recent_entries", "txl_long_term_pool", "txl_gru_gate",
                     "ref_skip_terms",
                     "backbone_input_exclude_terms",
                     "txl_long_term_scales",
                     "txl_entry_selection",
                     "txl_replay_masks",
                     "txl_pose_code",
                     "txl_age_head",
                     "txl_age_head_code",
                     "txl_age_code",
                     "txl_pose_tag",
                     "txl_pose_step_term",
                     "txl_attention_score_half_life_entries"),
    "ExperimentConfig": ("robot_profile",),
    "SceneConfig": ("wide", "realism"),
    "OdometerConfig": ("target", "position_scale_m", "goal_start_m",
                       "integrate", "pose_step_max_m", "pose_step_max_rad", "start",
                       "core",
                       "policy_input",
                       "reference_step",
                       "mirror_equivariant",
                       "camera_input",
                       "input_terms",
                       "step_base",
                       "head_mask"),
}


def omit_defaults(obj: Any, data: Any) -> None:
    """Remove every listed field that holds its default from the serialized data, in place."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type) and isinstance(data, dict):
        cls = type(obj).__name__
        names = OMITTED_WHEN_DEFAULT.get(cls, ())
        for field in dataclasses.fields(obj):
            if field.name not in data:
                continue
            value = getattr(obj, field.name)
            omitted = field.name in names
            if omitted and field.default is not dataclasses.MISSING and value == field.default:
                del data[field.name]
            else:
                omit_defaults(value, data[field.name])
    elif isinstance(obj, (list, tuple)) and isinstance(data, list):
        for item, item_data in zip(obj, data):
            omit_defaults(item, item_data)
    elif isinstance(obj, dict) and isinstance(data, dict):
        for key, item in obj.items():
            # The JSON round trip turns every key into a string
            if str(key) in data:
                omit_defaults(item, data[str(key)])
