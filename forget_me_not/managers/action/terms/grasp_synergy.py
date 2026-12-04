from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from holosoma.managers.action.base import ActionTermBase

if TYPE_CHECKING:
    from holosoma.config_types.action import ActionTermCfg

# Left arm offsets per unit of synergy in rad. The joints in MIRRORED flip sign on the right arm.
DEFAULT_SYNERGIES = {
    "squeeze": {"shoulder_roll": -0.34, "shoulder_yaw": -0.30, "elbow": -0.26, "wrist_yaw": -0.13},
    "raise": {"shoulder_pitch": -0.30, "elbow": -0.20},
}
MIRRORED = ("shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_yaw")


def synergy_rows(params: dict, dof_names: list[str]) -> list[list[float]]:
    synergies = params.get("synergies") or DEFAULT_SYNERGIES
    rows = []
    for name in params.get("order", list(synergies)):
        row = [0.0] * len(dof_names)
        for joint, value in synergies[name].items():
            for side, sign in (("left", 1.0), ("right", -1.0 if joint in MIRRORED else 1.0)):
                full = f"{side}_{joint}_joint"
                if full not in dof_names:
                    raise ValueError(f"grasp synergy '{name}': no DOF {full}")
                row[dof_names.index(full)] = float(value) * (sign if side == "right" else 1.0)
        rows.append(row)
    return rows


class GraspSynergyActionTerm(ActionTermBase):
    """Action term that moves both arms along fixed mirrored joint directions."""

    def __init__(self, cfg: ActionTermCfg, env: Any):
        super().__init__(cfg, env)
        synergies = cfg.params.get("synergies") or DEFAULT_SYNERGIES
        self._action_dim = len(cfg.params.get("order", list(synergies)))
        self._raw_actions = torch.zeros(env.num_envs, self._action_dim, device=env.device)
        self._processed_actions = torch.zeros(env.num_envs, self._action_dim, device=env.device)

    @property
    def action_dim(self) -> int:
        return self._action_dim

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self._processed_actions[:] = actions

    def apply_actions(self) -> None:
        # The JAX environment adds the synergies to the joint targets
        return
