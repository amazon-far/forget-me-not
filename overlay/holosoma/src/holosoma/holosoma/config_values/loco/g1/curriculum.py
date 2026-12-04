"""Locomotion curriculum presets for the G1 robot."""

from dataclasses import replace

from holosoma.config_types.curriculum import CurriculumManagerCfg, CurriculumTermCfg

g1_29dof_curriculum = CurriculumManagerCfg(
    params={
        "num_compute_average_epl": 1000,
    },
    setup_terms={
        "average_episode_tracker": CurriculumTermCfg(
            func="holosoma.managers.curriculum.terms.locomotion:AverageEpisodeLengthTracker",
            params={},
        ),
        "penalty_curriculum": CurriculumTermCfg(
            func="holosoma.managers.curriculum.terms.locomotion:PenaltyCurriculum",
            params={
                "enabled": True,
                "tag": "penalty_curriculum",
                "initial_scale": 0.1,
                "min_scale": 0.0,
                "max_scale": 1.0,
                "level_down_threshold": 150.0,
                "level_up_threshold": 750.0,
                "degree": 0.00025,
            },
        ),
    },
    reset_terms={},
    step_terms={},
)

g1_corridor_curriculum = replace(
    g1_29dof_curriculum,
    setup_terms={
        "average_episode_tracker": g1_29dof_curriculum.setup_terms["average_episode_tracker"],
        "tracking_penalty": CurriculumTermCfg(
            func="forget_me_not.managers.curriculum.terms.tracking_penalty:TrackingPenaltyCurriculum",
            params={
                "tag": "penalty_curriculum",
                "initial_scale": 0.0,
                "min_scale": 0.0,
                "max_scale": 1.0,
                "degree": 0.001,
                "level_success_episode_length": 750,
                "level_success_xy_vel_diff": 0.5,
            },
        ),
        "corridor": CurriculumTermCfg(
            func="forget_me_not.managers.curriculum.terms.corridor:CorridorCurriculum",
            params={"degree": 0.001, "averaging_episodes": 1000, "push_grace_seconds": 2.0},
        ),
    },
)

g1_29dof_curriculum_fast_sac = CurriculumManagerCfg(
    params={
        "num_compute_average_epl": 1000,
    },
    setup_terms={
        "average_episode_tracker": CurriculumTermCfg(
            func="holosoma.managers.curriculum.terms.locomotion:AverageEpisodeLengthTracker",
            params={},
        ),
        "penalty_curriculum": CurriculumTermCfg(
            func="holosoma.managers.curriculum.terms.locomotion:PenaltyCurriculum",
            params={
                "enabled": True,
                "tag": "penalty_curriculum",
                "initial_scale": 0.5,
                "min_scale": 0.5,
                "max_scale": 1.0,
                "level_down_threshold": 150.0,
                "level_up_threshold": 750.0,
                "degree": 0.001,
            },
        ),
    },
    reset_terms={},
    step_terms={},
)

__all__ = ["g1_29dof_curriculum", "g1_29dof_curriculum_fast_sac"]
