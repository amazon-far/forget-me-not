"""PD target rule of residual_to_reference: reference joint positions plus the scaled action."""
from __future__ import annotations

from typing import Any

import numpy as np

# ONNX metadata of a policy with the residual target
METADATA_KEY = "action_target"
METADATA_VALUE = "reference_joint_pos_plus_scaled_action"
METADATA_JOINTS_KEY = "action_target_reference_joints"


def residual_of(control_cfg: Any) -> bool:
    return bool(getattr(control_cfg, "residual_to_reference", False) or False)


def joints_of(control_cfg: Any) -> tuple:
    return tuple(getattr(control_cfg, "residual_to_reference_joints", ()) or ())


def mask_of(control_cfg: Any, dof_names: Any) -> np.ndarray | None:
    patterns = joints_of(control_cfg)
    if not patterns:
        return None
    if not residual_of(control_cfg):
        raise ValueError("robot.control.residual_to_reference_joints needs robot.control.residual_to_reference true")
    names = [str(n) for n in dof_names]
    for pattern in patterns:
        if not any(pattern in name for name in names):
            raise ValueError(f"robot.control.residual_to_reference_joints: {pattern!r} matches no joint of {names}")
    return np.asarray([any(pattern in name for pattern in patterns) for name in names], dtype=bool)


def pd_target(scaled: Any, default: Any, reference: Any, on: bool, mask: Any = None, where: Any = None) -> Any:
    """Return scaled plus reference when on, else scaled plus default. mask ([J] bool) limits the
    reference to its joints. where is the where function of the array library."""
    if on and mask is not None:
        return scaled + where(mask, reference, default)
    return scaled + (reference if on else default)


def metadata(control_cfg: Any, dof_names: Any = None) -> dict:
    if not residual_of(control_cfg):
        return {}
    out = {METADATA_KEY: METADATA_VALUE}
    if joints_of(control_cfg) and dof_names is not None:
        mask = mask_of(control_cfg, dof_names)
        out[METADATA_JOINTS_KEY] = [str(n) for n, m in zip(dof_names, mask) if m]
    return out


class ResidualDeployRefused(RuntimeError):
    pass


REFUSE_MESSAGE = ("this policy was trained with robot.control.residual_to_reference (PD target = the reference's joints + scale x action), "
                  "but today's robot code (lttrack.py / VeltrackPolicy) aims at the default pose + scale x action: its robot file would "
                  "command the wrong joint targets. No robot file is built until the deploy side supports residual targets "
                  "(lttrack: q_target = the chain row's motion_command joints + joint_action_scale x action).")


def refuse_robot_file(control: Any = None, metadata: Any = None) -> None:
    on = residual_of(control) if not isinstance(control, dict) else bool(control.get("residual_to_reference", False))
    if isinstance(metadata, dict) and METADATA_KEY in metadata:
        on = True
    if on:
        raise ResidualDeployRefused(REFUSE_MESSAGE)
