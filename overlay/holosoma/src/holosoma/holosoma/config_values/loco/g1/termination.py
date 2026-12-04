"""Locomotion termination presets for the G1 robot."""

from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg

g1_29dof_termination = TerminationManagerCfg(
    terms={
        "velocity": TerminationTermCfg(
            func="forget_me_not.managers.termination.terms.locomotion:velocity_exceeded",
            params={"threshold": 100.0},
        ),
        "contact": TerminationTermCfg(
            func="holosoma.managers.termination.terms.locomotion:contact_forces_exceeded",
            params={
                "force_threshold": 1.0,
                "contact_indices_attr": "termination_contact_indices",
            },
        ),
        "timeout": TerminationTermCfg(
            func="holosoma.managers.termination.terms.common:timeout_exceeded",
            is_timeout=True,
        ),
    }
)

g1_corridor_feet_termination = TerminationManagerCfg(
    terms={
        "velocity": g1_29dof_termination.terms["velocity"],
        "timeout": g1_29dof_termination.terms["timeout"],
        "torso_tilt": TerminationTermCfg(func="forget_me_not.managers.termination.terms.corridor:torso_tilt", params={"max_roll": 1.0, "max_pitch": 1.0}),
        "torso_height": TerminationTermCfg(func="forget_me_not.managers.termination.terms.corridor:torso_height", params={"min_height": 0.5}),
    },
)

__all__ = ["g1_29dof_termination", "g1_corridor_feet_termination"]
