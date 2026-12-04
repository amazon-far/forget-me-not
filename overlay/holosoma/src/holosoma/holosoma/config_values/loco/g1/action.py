"""Locomotion action presets for the G1 robot."""

from holosoma.config_types.action import ActionManagerCfg, ActionTermCfg

g1_29dof_joint_pos = ActionManagerCfg(
    terms={
        "joint_control": ActionTermCfg(
            func="holosoma.managers.action.terms.joint_control:JointPositionActionTerm",
            params={},
            scale=1.0,
            clip=None,
        ),
    }
)

g1_29dof_joint_pos_memory_actions = ActionManagerCfg(
    terms={
        **g1_29dof_joint_pos.terms,
        "memory_actions": ActionTermCfg(
            func="forget_me_not.managers.action.terms.memory:MemoryActionTerm",
            params={"dim": 16, "scale": 10.0},
        ),
    }
)

g1_29dof_joint_pos_grasp_synergy = ActionManagerCfg(
    terms={
        **g1_29dof_joint_pos.terms,
        "grasp_synergy": ActionTermCfg(
            func="forget_me_not.managers.action.terms.grasp_synergy:GraspSynergyActionTerm",
            params={"order": ["squeeze", "raise"]},
        ),
    }
)

__all__ = ["g1_29dof_joint_pos", "g1_29dof_joint_pos_memory_actions", "g1_29dof_joint_pos_grasp_synergy"]
