from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from holosoma.managers.action.base import ActionTermBase

if TYPE_CHECKING:
    from holosoma.config_types.action import ActionTermCfg


class MemoryActionTerm(ActionTermBase):
    """Action term that stores the actions divided by scale as a vector that the policy observes."""

    def __init__(self, cfg: ActionTermCfg, env: Any):
        super().__init__(cfg, env)
        self._action_dim = int(cfg.params.get("dim", 16))
        self._scale = float(cfg.params.get("scale", 10.0))
        if self._action_dim <= 0:
            raise ValueError(f"Memory action term needs a positive dim, got {self._action_dim}")
        if self._scale <= 0.0:
            raise ValueError(f"Memory action term needs a positive scale, got {self._scale}")
        self._raw_actions = torch.zeros(env.num_envs, self._action_dim, device=env.device)
        self._processed_actions = torch.zeros(env.num_envs, self._action_dim, device=env.device)

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def memory(self) -> torch.Tensor:
        assert self._processed_actions is not None
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        assert self._raw_actions is not None and self._processed_actions is not None
        self._raw_actions[:] = actions
        self._processed_actions[:] = actions / self._scale

    def apply_actions(self) -> None:
        return
