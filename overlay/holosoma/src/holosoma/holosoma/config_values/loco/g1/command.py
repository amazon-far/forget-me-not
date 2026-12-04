"""Locomotion command presets for the G1 robot."""

from holosoma.config_types.command import CommandManagerCfg, CommandTermCfg

g1_29dof_command = CommandManagerCfg(
    params={
        "locomotion_command_resampling_time": 10.0,
    },
    setup_terms={
        "locomotion_gait": CommandTermCfg(
            func="holosoma.managers.command.terms.locomotion:LocomotionGait",
            params={
                "gait_period": 1.0,
                "gait_period_randomization_width": 0.2,
            },
        ),
        "locomotion_command": CommandTermCfg(
            func="holosoma.managers.command.terms.locomotion:LocomotionCommand",
            params={
                "command_ranges": {
                    "lin_vel_x": [-1.0, 1.0],
                    "lin_vel_y": [-1.0, 1.0],
                    "ang_vel_yaw": [-1.0, 1.0],
                    "heading": [-3.14, 3.14],
                },
                "stand_prob": 0.2,
            },
        ),
    },
    reset_terms={
        "locomotion_gait": CommandTermCfg(func="holosoma.managers.command.terms.locomotion:LocomotionGait"),
        "locomotion_command": CommandTermCfg(func="holosoma.managers.command.terms.locomotion:LocomotionCommand"),
    },
    step_terms={
        "locomotion_gait": CommandTermCfg(func="holosoma.managers.command.terms.locomotion:LocomotionGait"),
        "locomotion_command": CommandTermCfg(func="holosoma.managers.command.terms.locomotion:LocomotionCommand"),
    },
)

g1_29dof_forward_command = CommandManagerCfg(
    params={
        "locomotion_command_resampling_time": 10.0,
    },
    setup_terms={
        "locomotion_gait": CommandTermCfg(
            func="holosoma.managers.command.terms.locomotion:LocomotionGait",
            params={
                "gait_period": 1.0,
                "gait_period_randomization_width": 0.2,
            },
        ),
        "locomotion_command": CommandTermCfg(
            func="holosoma.managers.command.terms.locomotion:LocomotionCommand",
            params={
                "command_ranges": {
                    "lin_vel_x": [0.4, 0.4],
                    "lin_vel_y": [0.0, 0.0],
                    "ang_vel_yaw": [0.0, 0.0],
                },
                "stand_prob": 0.0,
            },
        ),
    },
    reset_terms={
        "locomotion_gait": CommandTermCfg(func="holosoma.managers.command.terms.locomotion:LocomotionGait"),
        "locomotion_command": CommandTermCfg(func="holosoma.managers.command.terms.locomotion:LocomotionCommand"),
    },
    step_terms={
        "locomotion_gait": CommandTermCfg(func="holosoma.managers.command.terms.locomotion:LocomotionGait"),
        "locomotion_command": CommandTermCfg(func="holosoma.managers.command.terms.locomotion:LocomotionCommand"),
    },
)

g1_29dof_goal_command = CommandManagerCfg(
    setup_terms={
        "locomotion_command": CommandTermCfg(
            func="forget_me_not.managers.command.terms.goal_locomotion:GoalLocomotionCommand",
            params={
                "max_linear_velocity": 0.7,
                "max_yaw_velocity": 1.0,
                "heading_gain": 2.0,
                "goal_tolerance": 0.2,
                "wait_seconds": 0.0,
                "backward_start_probability": 0.5,
            },
        ),
        "locomotion_gait": CommandTermCfg(
            func="holosoma.managers.command.terms.locomotion:LocomotionGait",
            params={
                "gait_period": 1.0,
                "gait_period_randomization_width": 0.2,
            },
        ),
    },
    reset_terms={
        "locomotion_command": CommandTermCfg(
            func="forget_me_not.managers.command.terms.goal_locomotion:GoalLocomotionCommand",
        ),
        "locomotion_gait": CommandTermCfg(
            func="holosoma.managers.command.terms.locomotion:LocomotionGait",
        ),
    },
    step_terms={
        "locomotion_command": CommandTermCfg(
            func="forget_me_not.managers.command.terms.goal_locomotion:GoalLocomotionCommand",
        ),
        "locomotion_gait": CommandTermCfg(
            func="holosoma.managers.command.terms.locomotion:LocomotionGait",
        ),
    },
)

__all__ = ["g1_29dof_command", "g1_29dof_forward_command", "g1_29dof_goal_command"]
