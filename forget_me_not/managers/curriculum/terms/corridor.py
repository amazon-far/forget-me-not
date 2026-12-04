import torch

from holosoma.managers.curriculum.base import CurriculumTermBase


class CorridorCurriculum(CurriculumTermBase):
    """Raise or lower the curriculum difficulty of each environment after its episodes."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.difficulty = torch.zeros((env.num_envs,), device=env.device)
        self.levels_in_a_row = torch.zeros((env.num_envs,), dtype=torch.long, device=env.device)
        if env.terrain_manager.cfg.terrain_term.fixed_difficulty is not None:
            self.difficulty[:] = env.terrain_manager.cfg.terrain_term.fixed_difficulty
        self.success_rate = torch.zeros((), device=env.device)
        self.forward_success_rate = torch.zeros((), device=env.device)
        self.manual_difficulty = None
        # The length level of an environment caps its number of stone columns
        self.length_level = None
        if cfg.params.get("length_start") is not None:
            terrain_cfg = env.terrain_manager.cfg.terrain_term
            if terrain_cfg.corridor_stone_columns_min is None:
                raise ValueError("the length curriculum (length_start) needs corridor_stone_columns_min, the range it moves in")
            self.length_min, self.length_max = int(terrain_cfg.corridor_stone_columns_min), int(terrain_cfg.corridor_stone_columns)
            start = int(cfg.params["length_start"])
            if not self.length_min <= start <= self.length_max:
                raise ValueError(f"length_start {start} is outside the column range [{self.length_min}, {self.length_max}]")
            self.length_frontier = int(cfg.params.get("length_frontier", 2))
            self.length_demote_probability = float(cfg.params.get("length_demote_probability", 0.5))
            self.length_level = torch.full((env.num_envs,), start, dtype=torch.long, device=env.device)

    def setup(self):
        pass

    def pre_reset(self, env_ids):
        if env_ids.numel() == 0:
            return
        completed_ids = env_ids[(self.env.episode_length_buf[env_ids] > 0) & ~self.env.manual_reset_buf[env_ids]]
        command = self.env.command_manager.get_state("locomotion_command")
        excluded = command.curriculum_excluded() if hasattr(command, "curriculum_excluded") else command.started_backward
        completed_ids = completed_ids[~excluded[completed_ids]]
        if completed_ids.numel() > 0 and not self.env.is_evaluating and self.manual_difficulty is None and self.env.terrain_manager.cfg.terrain_term.fixed_difficulty is None:
            # Phase 3 is a finished round trip, phase 1 or more a reached second platform
            phase = command.curriculum_phase(self.env.time_out_buf) if hasattr(command, "curriculum_phase") else command.phase
            success = phase[completed_ids] == 3
            weight = min(completed_ids.numel() / self.cfg.params["averaging_episodes"], 1.0)
            self.success_rate.lerp_(success.float().mean(), weight)
            forward_success = phase[completed_ids] >= 1
            self.forward_success_rate.lerp_(forward_success.float().mean(), weight)
            failure = ~self.env.time_out_buf[completed_ids]
            if self.env.randomization_manager is not None and self.cfg.params["push_grace_seconds"] > 0.0:
                push_state = self.env.randomization_manager.get_state("push_randomizer_state")
                if push_state is not None:
                    recently_pushed = (push_state.last_push_step[completed_ids] >= 0) & ((self.env.episode_length_buf[completed_ids] - push_state.last_push_step[completed_ids]) * self.env.dt <= self.cfg.params["push_grace_seconds"])
                    failure &= ~recently_pushed
            # With forward_leaky a failed return lowers the difficulty only with a probability
            gate = self.cfg.params.get("gate", "round_trip")
            if gate not in ("round_trip", "forward", "forward_leaky"):
                raise ValueError(f"corridor curriculum: params.gate must be 'round_trip', 'forward' or 'forward_leaky', got {gate!r}")
            if bool(self.cfg.params.get("return_timeout_is_failure", False)) and gate != "forward_leaky":
                raise ValueError("corridor curriculum: return_timeout_is_failure is a rule of the 'forward_leaky' gate")
            if gate == "round_trip":
                promote, demote = success, failure
            elif gate == "forward":
                promote, demote = forward_success, failure & ~forward_success
            else:
                p = float(self.cfg.params.get("return_failure_demote_probability", 0.5))
                return_failure = failure & forward_success & ~success
                if bool(self.cfg.params.get("return_timeout_is_failure", False)):
                    return_failure = return_failure | (self.env.time_out_buf[completed_ids] & forward_success & ~success)
                leak = torch.rand(return_failure.shape, device=return_failure.device) < p
                promote, demote = forward_success & success, (failure & ~forward_success) | (return_failure & leak)
            self.levels_in_a_row[completed_ids] = torch.where(
                promote,
                self.levels_in_a_row[completed_ids].clamp(min=0) + 1,
                torch.where(demote, self.levels_in_a_row[completed_ids].clamp(max=0) - 1, self.levels_in_a_row[completed_ids]),
            )
            updated_difficulty = (self.difficulty[completed_ids] + self.levels_in_a_row[completed_ids] * self.cfg.params["degree"]).clamp(0.0, 1.0)
            self.difficulty[completed_ids] = torch.where(promote | demote, updated_difficulty, self.difficulty[completed_ids])
            if self.length_level is not None:
                count = self.env.terrain_manager.get_state("locomotion_terrain").column_count[completed_ids]
                level = self.length_level[completed_ids]
                at_frontier = count > level - self.length_frontier
                length_coin = torch.rand(level.shape, device=level.device) < self.length_demote_probability
                length_up = at_frontier & success
                length_down = at_frontier & failure & forward_success & ~success & length_coin
                self.length_level[completed_ids] = (level + length_up.long() - length_down.long()).clamp(self.length_min, self.length_max)
        if self.manual_difficulty is not None:
            # A float sets all environments, a tensor sets each one
            manual = self.manual_difficulty
            self.difficulty[env_ids] = manual[env_ids] if torch.is_tensor(manual) and manual.numel() == self.env.num_envs else manual
        elif self.env.terrain_manager.cfg.terrain_term.fixed_difficulty is not None:
            self.difficulty[env_ids] = self.env.terrain_manager.cfg.terrain_term.fixed_difficulty

    def reset(self, env_ids):
        pass

    def step(self):
        self.env.log_dict["corridor_difficulty"] = self.difficulty.mean()
        self.env.log_dict["corridor_sampled_difficulty"] = self.env.terrain_manager.get_state("locomotion_terrain").difficulty.mean()
        self.env.log_dict["corridor_success_rate"] = self.success_rate.clone()
        self.env.log_dict["corridor_forward_success_rate"] = self.forward_success_rate.clone()
        if self.length_level is not None:
            self.env.log_dict["corridor_length_level"] = self.length_level.float().mean()

    def state_dict(self):
        state = {"difficulty": self.difficulty.detach().cpu().clone(), "levels_in_a_row": self.levels_in_a_row.detach().cpu().clone(), "success_rate": self.success_rate.detach().cpu().clone(), "forward_success_rate": self.forward_success_rate.detach().cpu().clone()}
        if self.length_level is not None:
            state["length_level"] = self.length_level.detach().cpu().clone()
        return state

    def load_state_dict(self, state):
        self.levels_in_a_row.zero_()
        if state["difficulty"].numel() == self.env.num_envs:
            self.difficulty.copy_(state["difficulty"])
            if "levels_in_a_row" in state:
                self.levels_in_a_row.copy_(state["levels_in_a_row"])
        else:
            self.difficulty[:] = state["difficulty"].float().mean()
        self.success_rate.copy_(state["success_rate"])
        self.forward_success_rate.zero_()
        if "forward_success_rate" in state:
            self.forward_success_rate.copy_(state["forward_success_rate"])
        if self.length_level is not None and "length_level" in state:
            saved = state["length_level"]
            if saved.numel() == self.env.num_envs:
                self.length_level.copy_(saved)
            else:
                self.length_level[:] = int(round(float(saved.float().mean())))
