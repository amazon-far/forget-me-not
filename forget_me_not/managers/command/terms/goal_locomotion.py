import math
from typing import Any

from holosoma.config_types.command import CommandTermCfg
from holosoma.managers.command.base import CommandTermBase
from holosoma.utils.rotations import get_euler_xyz, wrap_to_pi
from holosoma.utils.safe_torch_import import torch


class GoalLocomotionCommand(CommandTermBase):
    """Command to walk to the second platform, wait there and walk back to the start."""

    def __init__(self, cfg: CommandTermCfg, env: Any):
        super().__init__(cfg, env)
        self.terrain_state = self.env.terrain_manager.get_state("locomotion_terrain")
        self.terrain_goals = torch.as_tensor(
            self.terrain_state.terrain._env_goal_positions,
            dtype=torch.float32,
            device=self.env.device,
        )
        self.all_env_ids = torch.arange(self.env.num_envs, device=self.env.device)
        self.commands = torch.zeros(
            (self.env.num_envs, 3), dtype=torch.float32, device=self.env.device
        )
        self.goal_positions = torch.zeros(
            (self.env.num_envs, 3), dtype=torch.float32, device=self.env.device
        )
        self.distance_to_goal = torch.zeros(
            (self.env.num_envs,), dtype=torch.float32, device=self.env.device
        )
        self.start_positions = torch.zeros((self.env.num_envs, 3), dtype=torch.float32, device=self.env.device)
        self.corridor_heading = torch.zeros((self.env.num_envs,), dtype=torch.float32, device=self.env.device)
        self.phase = torch.zeros((self.env.num_envs,), dtype=torch.long, device=self.env.device)  # 0 forward, 1 wait, 2 return, 3 done
        self.wait_steps = torch.zeros((self.env.num_envs,), dtype=torch.long, device=self.env.device)
        self.started_backward = torch.zeros((self.env.num_envs,), dtype=torch.bool, device=self.env.device)
        self.wait_steps_min = math.ceil(self.cfg.params.get("wait_seconds", 0.0) / self.env.dt)
        self.wait_target = None
        if self.cfg.params.get("wait_seconds_max") is not None:
            self.wait_steps_max = math.ceil(self.cfg.params["wait_seconds_max"] / self.env.dt)
            if self.wait_steps_max < self.wait_steps_min:
                raise ValueError(f"wait_seconds_max ({self.cfg.params['wait_seconds_max']}) is below wait_seconds ({self.cfg.params.get('wait_seconds', 0.0)})")
            self.wait_target = torch.full((self.env.num_envs,), self.wait_steps_min, dtype=torch.long, device=self.env.device)
        self.waypoint_lookahead = self.cfg.params.get("waypoint_lookahead")
        self.waypoint_commands = (
            torch.zeros((self.env.num_envs, 3), dtype=torch.float32, device=self.env.device) if self.waypoint_lookahead else None
        )
        self.waypoint_positions = (
            torch.zeros((self.env.num_envs, 2), dtype=torch.float32, device=self.env.device) if self.waypoint_lookahead else None
        )
        self.return_turn = bool(self.cfg.params.get("return_turn", False))
        self.turn_tolerance = float(self.cfg.params.get("turn_tolerance", 0.2))
        self.turned = torch.zeros((self.env.num_envs,), dtype=torch.bool, device=self.env.device) if self.return_turn else None
        self.turn_sign = torch.zeros((self.env.num_envs,), dtype=torch.float32, device=self.env.device) if self.return_turn else None  # +1, -1, 0 before the return

    def setup(self) -> None:
        self.env.simulator.commands = self.commands

    def reset(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            env_ids = self.all_env_ids
        if env_ids.numel() == 0:
            return

        tile_rows = torch.div(
            self.terrain_state.env_origins[env_ids, 0],
            self.terrain_state.terrain._env_length,
            rounding_mode="floor",
        ).long()
        tile_cols = torch.div(
            self.terrain_state.env_origins[env_ids, 1],
            self.terrain_state.terrain._env_width,
            rounding_mode="floor",
        ).long()
        self.goal_positions[env_ids] = self.terrain_goals[tile_rows, tile_cols]
        self.start_positions[env_ids] = self.terrain_state.env_origins[env_ids]
        # Take the heading before the offsets below move the goal
        self.corridor_heading[env_ids] = torch.atan2(
            self.goal_positions[env_ids, 1] - self.start_positions[env_ids, 1],
            self.goal_positions[env_ids, 0] - self.start_positions[env_ids, 0],
        )
        path_end_offset = getattr(self.terrain_state, "path_end_offset", None)
        if path_end_offset is not None:
            self.goal_positions[env_ids, 1] += path_end_offset[env_ids]
        goal_x_offset = getattr(self.terrain_state, "goal_x_offset", None)
        if goal_x_offset is not None:
            self.goal_positions[env_ids, 0] += goal_x_offset[env_ids]
        self.phase[env_ids] = 0
        self.wait_steps[env_ids] = 0
        self.started_backward[env_ids] = False
        if self.return_turn:
            self.turned[env_ids] = False
            self.turn_sign[env_ids] = 0.0
        if self.wait_target is not None:
            self.wait_target[env_ids] = torch.randint(self.wait_steps_min, self.wait_steps_max + 1, (env_ids.numel(),), device=self.env.device)
        if not self.env.is_evaluating and "backward_start_probability" in self.cfg.params:
            curriculum = self.env.curriculum_manager.get_term("corridor")
            if curriculum is not None:
                backward_env_ids = env_ids[curriculum.difficulty[env_ids] == 0.0]
                backward_env_ids = backward_env_ids[torch.rand((backward_env_ids.numel(),), device=self.env.device) < self.cfg.params["backward_start_probability"]]
                self.started_backward[backward_env_ids] = True
                # Move the robot to the second platform, so that it starts with the return
                self.env.simulator.robot_root_states[backward_env_ids, :3] += self.goal_positions[backward_env_ids] - self.start_positions[backward_env_ids]
                self.goal_positions[backward_env_ids] = self.start_positions[backward_env_ids]
                self.phase[backward_env_ids] = 2
        self._update_commands(env_ids)

    def step(self) -> None:
        # Masked writes over all environments avoid one host synchronization per boolean index
        arrived = torch.linalg.vector_norm(self.goal_positions[:, :2] - self.env.simulator.robot_root_states[:, :2], dim=1) <= self.cfg.params["goal_tolerance"]
        self.wait_steps += (self.phase == 1).long()

        # Check the arrival of the return first, because the goal changes below
        self.phase.masked_fill_((self.phase == 2) & arrived, 3)
        self.phase.masked_fill_((self.phase == 0) & arrived, 1)
        threshold = math.ceil(self.cfg.params["wait_seconds"] / self.env.dt) if self.wait_target is None else self.wait_target
        start_backward = (self.phase == 1) & (self.wait_steps >= threshold)
        self.goal_positions.copy_(torch.where(start_backward.unsqueeze(1), self.start_positions, self.goal_positions))
        self.phase.masked_fill_(start_backward, 2)
        if self.return_turn:
            self._advance_turn()
        self._update_commands(None)

    def _heading_target(self, corridor_heading: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        if not self.return_turn:
            return corridor_heading
        return torch.where(phase >= 2, corridor_heading + torch.pi, corridor_heading)

    def _advance_turn(self) -> None:
        """Fix the turn direction when the return starts and end the turn within the tolerance."""
        _, _, yaw = get_euler_xyz(self.env.simulator.robot_root_states[:, 3:7], w_last=True)
        returning = self.phase == 2
        error = wrap_to_pi(self.corridor_heading + torch.pi - yaw)
        unlatched = returning & ~self.turned & (self.turn_sign == 0.0)
        sign = torch.where(error < 0.0, -torch.ones_like(error), torch.ones_like(error))
        self.turn_sign.copy_(torch.where(unlatched, sign, self.turn_sign))
        self.turned.logical_or_(returning & (error.abs() < self.turn_tolerance))

    def _turn_yaw_command(self, heading_error: torch.Tensor, turn_sign: torch.Tensor) -> torch.Tensor:
        """Return the yaw command of the turn, which keeps the direction of its first step."""
        other_way = (heading_error * turn_sign < 0.0) & (heading_error.abs() > 0.5 * torch.pi)
        error = torch.where(other_way, heading_error + 2.0 * torch.pi * turn_sign, heading_error)
        return torch.clamp(self.cfg.params["heading_gain"] * error, min=-self.cfg.params["max_yaw_velocity"], max=self.cfg.params["max_yaw_velocity"])

    def _update_commands(self, env_ids: torch.Tensor | None) -> None:
        all_envs = env_ids is None
        root_states = self.env.simulator.robot_root_states
        if all_envs:
            position_error = self.goal_positions[:, :2] - root_states[:, :2]
        else:
            position_error = self.goal_positions[env_ids, :2] - root_states[env_ids, :2]
        distance = torch.linalg.vector_norm(position_error, dim=1)

        _, _, yaw = get_euler_xyz(root_states[:, 3:7] if all_envs else root_states[env_ids, 3:7], w_last=True)
        movement_heading = torch.atan2(position_error[:, 1], position_error[:, 0])
        movement_heading_error = wrap_to_pi(movement_heading - yaw)
        path_heading = getattr(self.terrain_state, "path_heading", None)
        if path_heading is not None:
            heading = path_heading(root_states[:, :2] if all_envs else root_states[env_ids, :2], None if all_envs else env_ids)
            if all_envs:
                self.corridor_heading.copy_(heading)
            else:
                self.corridor_heading[env_ids] = heading
        corridor_heading = self.corridor_heading if all_envs else self.corridor_heading[env_ids]
        phase = self.phase if all_envs else self.phase[env_ids]
        heading_error = wrap_to_pi(self._heading_target(corridor_heading, phase) - yaw)

        # Walk towards the goal at constant speed, in the body frame that follows only the yaw
        command_x = self.cfg.params["max_linear_velocity"] * torch.cos(movement_heading_error)
        command_y = self.cfg.params["max_linear_velocity"] * torch.sin(movement_heading_error)
        command_yaw = torch.clamp(
            self.cfg.params["heading_gain"] * heading_error,
            min=-self.cfg.params["max_yaw_velocity"],
            max=self.cfg.params["max_yaw_velocity"],
        )
        turning = None
        if self.return_turn:
            turned = self.turned if all_envs else self.turned[env_ids]
            turn_sign = self.turn_sign if all_envs else self.turn_sign[env_ids]
            turning = (phase == 2) & ~turned
            command_x = torch.where(turning, 0.0, command_x)
            command_y = torch.where(turning, 0.0, command_y)
            command_yaw = torch.where(turning, self._turn_yaw_command(heading_error, turn_sign), command_yaw)
        standing = (distance <= self.cfg.params["goal_tolerance"]) | (phase == 1) | (phase == 3)
        if all_envs:
            self.distance_to_goal.copy_(distance)
            self.commands[:, 0] = command_x
            self.commands[:, 1] = command_y
            self.commands[:, 2] = command_yaw
            self.commands.masked_fill_(standing.unsqueeze(1), 0.0)
        else:
            self.distance_to_goal[env_ids] = distance
            self.commands[env_ids, 0] = command_x
            self.commands[env_ids, 1] = command_y
            self.commands[env_ids, 2] = command_yaw
            self.commands[env_ids[standing], :] = 0.0
        if self.waypoint_commands is not None:
            self._update_waypoint_commands(env_ids, root_states, yaw, command_yaw, standing, phase, turning)

    def _update_waypoint_commands(self, env_ids, root_states, yaw, command_yaw, standing, phase, turning=None) -> None:
        """Update the privileged command for the rewards, which aims at the next stone column."""
        all_envs = env_ids is None
        ids = self.all_env_ids if all_envs else env_ids
        positions = root_states[ids, :2] if not all_envs else root_states[:, :2]
        columns = self._stone_columns()
        columns = columns if all_envs else columns[ids]
        forward = (phase < 2).unsqueeze(1)
        path_coordinate = getattr(self.terrain_state, "path_coordinate", None)
        if path_coordinate is None:
            along = (columns[:, :, 0] - positions[:, :1]) * torch.where(forward, 1.0, -1.0)
        else:
            path_ids = None if all_envs else ids
            along = (path_coordinate(columns, path_ids) - path_coordinate(positions[:, None, :], path_ids)) * torch.where(forward, 1.0, -1.0)
        distance = torch.linalg.vector_norm(columns - positions.unsqueeze(1), dim=-1)
        candidate = (along > 0.0) & (distance >= self.waypoint_lookahead)
        index = along.masked_fill(~candidate, float("inf")).argmin(dim=1)
        target = columns[torch.arange(columns.shape[0], device=columns.device), index]
        none_ahead = ~candidate.any(dim=1)
        goal = self.goal_positions[ids, :2]
        target = torch.where(none_ahead.unsqueeze(1), goal, target)
        self.waypoint_positions[ids] = target

        error = target - positions
        heading_error = wrap_to_pi(torch.atan2(error[:, 1], error[:, 0]) - yaw)
        speed = self.cfg.params["max_linear_velocity"]
        waypoint_x = speed * torch.cos(heading_error)
        waypoint_y = speed * torch.sin(heading_error)
        if turning is not None:
            waypoint_x = torch.where(turning, 0.0, waypoint_x)
            waypoint_y = torch.where(turning, 0.0, waypoint_y)
        if all_envs:
            self.waypoint_commands[:, 0] = waypoint_x
            self.waypoint_commands[:, 1] = waypoint_y
            self.waypoint_commands[:, 2] = command_yaw
            self.waypoint_commands.masked_fill_(standing.unsqueeze(1), 0.0)
        else:
            self.waypoint_commands[ids, 0] = waypoint_x
            self.waypoint_commands[ids, 1] = waypoint_y
            self.waypoint_commands[ids, 2] = command_yaw
            self.waypoint_commands[ids[standing], :] = 0.0

    def _stone_columns(self) -> torch.Tensor:
        """Return the centre of each stone column in world xy. Shape [envs, columns, 2]."""
        terrain = self.terrain_state
        waypoint_columns = getattr(terrain, "waypoint_columns", None)
        if waypoint_columns is not None:
            return waypoint_columns()
        # The stones are stored column by column
        stones = terrain.box_positions[:, 3:, :2]
        rows = terrain._cfg.corridor_stone_rows
        return stones.reshape(stones.shape[0], -1, rows, 2).mean(dim=2)
