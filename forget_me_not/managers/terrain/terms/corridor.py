import json
import os
import time

import torch
import warp as wp

from forget_me_not.managers.terrain.terms.locomotion import TerrainLocomotion, interquartile_mean
from holosoma.utils.rotations import quat_apply_yaw


ROW_PITCH = 0.46  # m, lateral stone spacing in a column
PIT_DEPTH = 0.6  # m, from the stone tops to the floor
FLOOR_HALF_THICKNESS = 0.05
FLOOR_MARGIN = 15.0
FIRST_STONE = 3  # boxes 0 to 2: floor, two platforms
# Unused stone columns are parked inside the second platform
HIDDEN_STONE_HALF = 0.05
HIDDEN_STONE_TOP = -0.05


@wp.kernel
def query_corridor_boxes(
    positions: wp.array3d[float],
    env_ids: wp.array[wp.int64],
    box_positions: wp.array3d[float],
    box_half_sizes: wp.array3d[float],
    heights: wp.array2d[float],
):
    batch, point = wp.tid()
    world = env_ids[batch]
    x = positions[batch, point, 0]
    y = positions[batch, point, 1]
    height = float(-wp.inf)
    for box in range(box_positions.shape[1]):
        if wp.abs(x - box_positions[world, box, 0]) <= box_half_sizes[world, box, 0] and wp.abs(y - box_positions[world, box, 1]) <= box_half_sizes[world, box, 1]:
            height = wp.max(height, box_positions[world, box, 2] + box_half_sizes[world, box, 2])
    heights[batch, point] = height if wp.isfinite(height) else wp.nan


class TerrainCorridor(TerrainLocomotion):
    """Stepping stones over a pit, built per environment from axis-aligned collision boxes."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.num_stones = self._cfg.corridor_stone_rows * self._cfg.corridor_stone_columns
        self.box_positions = torch.zeros((env.num_envs, FIRST_STONE + self.num_stones, 3), device=env.device)
        self.box_half_sizes = torch.zeros((env.num_envs, FIRST_STONE + self.num_stones, 3), device=env.device)
        self.box_versions = torch.zeros((env.num_envs,), dtype=torch.long)
        self.physics_ready = False
        self.difficulty = torch.zeros((env.num_envs,), device=env.device)
        self.all_env_ids = torch.arange(env.num_envs, device=env.device)

        # The floor reaches beyond the tile for the depth camera
        self.box_positions[:, 0] = torch.tensor([0.5 * self._terrain._env_length, 0.5 * self._terrain._env_width, -PIT_DEPTH - FLOOR_HALF_THICKNESS], device=env.device)
        self.box_half_sizes[:, 0] = torch.tensor(
            [0.5 * self._terrain._env_length + FLOOR_MARGIN, 0.5 * self._terrain._env_width + FLOOR_MARGIN, FLOOR_HALF_THICKNESS], device=env.device
        )
        self.box_positions[:, 1] = torch.tensor([0.5 + 0.5 * self._cfg.platform_size, 0.5 * self._terrain._env_width, -0.5 * PIT_DEPTH], device=env.device)
        self.box_half_sizes[:, 1] = torch.tensor([0.5 * self._cfg.platform_size, 0.5 * self._cfg.platform_size, 0.5 * PIT_DEPTH], device=env.device)
        pitch, n_columns = self._cfg.corridor_stone_pitch, self._cfg.corridor_stone_columns
        self.box_positions[:, 2] = torch.tensor([0.5 + self._cfg.platform_size + n_columns * pitch + 0.9, 0.5 * self._terrain._env_width, -0.5 * PIT_DEPTH], device=env.device)
        self.far_platform_base_y = 0.5 * self._terrain._env_width
        self.path_end_offset = torch.zeros((env.num_envs,), dtype=torch.float32, device=env.device)  # [N] m, shift of the second platform in y
        self.box_half_sizes[:, 2] = torch.tensor([0.9, 1.0, 0.5 * PIT_DEPTH], device=env.device)
        far_edge = 0.5 + self._cfg.platform_size + n_columns * pitch + 1.8
        assert far_edge <= self._terrain._env_length + 1e-6, (
            f"the corridor needs terrain_length >= {far_edge:.2f} m for {n_columns} columns at a {pitch:.2f} m pitch, "
            f"but the tile is {self._terrain._env_length:.2f} m; the far platform would hang over its edge"
        )

        # With columns_min the number of stone columns is drawn for each episode
        self.columns_min = self._cfg.corridor_stone_columns_min
        self.far_platform_x = 0.5 + self._cfg.platform_size + n_columns * pitch + 0.9
        if self.columns_min is not None:
            if not 1 <= self.columns_min <= n_columns:
                raise ValueError(f"corridor_stone_columns_min must be in [1, corridor_stone_columns={n_columns}], got {self.columns_min}")
            self.goal_x_offset = torch.zeros((env.num_envs,), dtype=torch.float32, device=env.device)
            self.column_count = torch.full((env.num_envs,), n_columns, dtype=torch.long, device=env.device)

        n_rows = self._cfg.corridor_stone_rows
        columns, rows = torch.meshgrid(torch.arange(n_columns, device=env.device), torch.arange(n_rows, device=env.device), indexing="ij")
        self.stone_centers = torch.stack(
            (
                0.5 + self._cfg.platform_size + (columns.flatten() + 0.5) * pitch,
                0.5 * self._terrain._env_width + (rows.flatten() - 0.5 * (n_rows - 1)) * ROW_PITCH,
            ),
            dim=-1,
        )
        if self._cfg.fixed_difficulty is not None:
            self.difficulty[:] = self._cfg.fixed_difficulty
        self.generate(self.all_env_ids, self.difficulty.clone())

    def pre_reset(self, env_ids):
        if env_ids.numel() == 0:
            return
        curriculum = self.env.curriculum_manager.get_term("corridor")
        difficulty = curriculum.difficulty[env_ids] if curriculum is not None else self.difficulty[env_ids]
        if curriculum is not None and not self.env.is_evaluating and curriculum.manual_difficulty is None and self._cfg.fixed_difficulty is None:
            low = self._cfg.difficulty_sampling_min
            difficulty = (low + (1.0 - low) * torch.rand((env_ids.numel(),), device=self.device)) * difficulty
        if self._cfg.corridor_target_difficulty == 0.0:
            self.difficulty[env_ids] = difficulty
            return
        # Difficulty zero gives the same stones each time, so generate only when they can differ
        if (self._cfg.corridor_path_span is not None and self._cfg.corridor_path_mode == "random_walk") or self.columns_min is not None:
            regenerate = torch.ones_like(difficulty, dtype=torch.bool)
        else:
            regenerate = (difficulty > 0.0) | (self.difficulty[env_ids] > 0.0)
        env_ids = env_ids[regenerate]
        if env_ids.numel() > 0:
            self.generate(env_ids, difficulty[regenerate])

    def _length_limit(self, env_ids):
        manager = getattr(getattr(self, "env", None), "curriculum_manager", None)
        term = manager.get_term("corridor") if manager is not None else None
        level = getattr(term, "length_level", None)
        return None if level is None else level[env_ids]

    def generate(self, env_ids, difficulty):
        fixed_seed = os.environ.get("HOLOSOMA_CORRIDOR_SEED")
        if fixed_seed is not None:
            torch.manual_seed(int(fixed_seed))
        geometry_difficulty = difficulty * self._cfg.corridor_target_difficulty
        stone_difficulty = (
            geometry_difficulty if self._cfg.corridor_stone_difficulty is None
            else torch.full_like(geometry_difficulty, float(self._cfg.corridor_stone_difficulty))
        )
        step_span = (
            self._cfg.corridor_path_amplitude * geometry_difficulty if self._cfg.corridor_path_span is None
            else torch.full_like(geometry_difficulty, float(self._cfg.corridor_path_span))
        )
        random = 2.0 * torch.rand((env_ids.numel(), self.num_stones, 3), device=self.device) - 1.0
        centers = self.stone_centers[None, :, :] + random[:, :, :2] * (self._cfg.corridor_stone_jitter_scale * stone_difficulty[:, None, None])
        if self._cfg.corridor_path_amplitude > 0.0 and self._cfg.corridor_path_mode == "sine":
            low, high = self._cfg.corridor_path_wavelength_range
            phase = 2.0 * torch.pi * torch.rand((env_ids.numel(), 1), device=self.device)
            wavenumber = 2.0 * torch.pi / (low + (high - low) * torch.rand((env_ids.numel(), 1), device=self.device))
            amplitude = self._cfg.corridor_path_amplitude * geometry_difficulty[:, None]
            start_x = self.stone_centers[0, 0]
            offset = torch.sin(wavenumber * (centers[:, :, 0] - start_x) + phase) - torch.sin(phase)
            centers[:, :, 1] = centers[:, :, 1] + amplitude * offset
        elif self._cfg.corridor_path_amplitude > 0.0 and self._cfg.corridor_path_mode == "random_walk":
            n_rows, n_columns = self._cfg.corridor_stone_rows, self._cfg.corridor_stone_columns
            span = step_span[:, None]
            u = 2.0 * torch.rand((env_ids.numel(), n_columns), device=self.device) - 1.0
            steps = torch.sign(u) * (self._cfg.corridor_path_step_min + (1.0 - self._cfg.corridor_path_step_min) * u.abs()) * span
            steps[:, 0] = 0.0
            walk = torch.zeros_like(steps)
            rho, limit = self._cfg.corridor_path_reversion, self._cfg.corridor_path_walk_limit
            for column in range(1, n_columns):
                # Mean reversion toward the centre, then the clipped step
                change = torch.clamp((rho - 1.0) * walk[:, column - 1] + steps[:, column], -span[:, 0], span[:, 0])
                walk[:, column] = (walk[:, column - 1] + change).clamp(-limit, limit)
            if self._cfg.corridor_path_bridge:
                # Brownian bridge: the walk also ends at the centre
                ramp = torch.arange(n_columns, device=self.device, dtype=walk.dtype) / max(n_columns - 1, 1)
                walk = (walk - ramp[None, :] * walk[:, -1:]).clamp(-limit, limit)
            centers[:, :, 1] = centers[:, :, 1] + walk.repeat_interleave(n_rows, dim=1)
        elif self._cfg.corridor_path_amplitude > 0.0:
            raise ValueError(f"corridor_path_mode must be 'sine' or 'random_walk', got {self._cfg.corridor_path_mode!r}")
        count = None
        if self.columns_min is not None:
            n_columns = self._cfg.corridor_stone_columns
            choices = n_columns - self.columns_min + 1
            limit = self._length_limit(env_ids)
            if limit is None:
                count = self.columns_min + torch.clamp((torch.rand((env_ids.numel(),), device=self.device) * choices).floor().long(), max=choices - 1)
            else:
                choices = limit - self.columns_min + 1
                count = self.columns_min + torch.minimum((torch.rand((env_ids.numel(),), device=self.device) * choices).floor().long(), choices - 1)
            shift = (count - n_columns).float() * self._cfg.corridor_stone_pitch
            self.column_count[env_ids] = count
            self.goal_x_offset[env_ids] = shift
            self.box_positions[env_ids, 2, 0] = self.far_platform_x + shift
        if self._cfg.corridor_platform_follows_path and self._cfg.corridor_path_amplitude > 0.0:
            if count is None:
                last_y = centers[:, -self._cfg.corridor_stone_rows:, 1].mean(dim=1)
            else:
                rows = self._cfg.corridor_stone_rows
                column_y = centers[:, :, 1].reshape(env_ids.numel(), -1, rows).mean(dim=2)
                last_y = column_y.gather(1, (count - 1).unsqueeze(1)).squeeze(1)
            offset = last_y - self.far_platform_base_y
            if self._cfg.corridor_platform_jitter_scale > 0.0:
                draw = 2.0 * torch.rand((env_ids.numel(),), device=self.device) - 1.0
                offset = offset + draw * self._cfg.corridor_platform_jitter_scale * step_span
            offset = offset.clamp(-self._cfg.corridor_path_walk_limit, self._cfg.corridor_path_walk_limit)
            self.path_end_offset[env_ids] = offset
            self.box_positions[env_ids, 2, 1] = self.far_platform_base_y + offset
        self.box_positions[env_ids, FIRST_STONE:, :2] = centers
        half_length = (self._cfg.corridor_stone_size - self._cfg.corridor_stone_shrink_scale * stone_difficulty[:, None]) / 2.0
        self.box_half_sizes[env_ids, FIRST_STONE:, 0] = half_length
        self.box_half_sizes[env_ids, FIRST_STONE:, 1] = 0.5 * self._cfg.corridor_stone_width if self._cfg.corridor_stone_width is not None else half_length
        stone_heights = torch.round(random[:, :, 2] * (self._cfg.corridor_stone_height_scale * stone_difficulty[:, None]) / self._terrain._vertical_scale) * self._terrain._vertical_scale
        # Every stone reaches down to the floor
        self.box_positions[env_ids, FIRST_STONE:, 2] = (stone_heights - PIT_DEPTH) / 2.0
        self.box_half_sizes[env_ids, FIRST_STONE:, 2] = (stone_heights + PIT_DEPTH) / 2.0
        if count is not None:
            hidden = (torch.arange(self.num_stones, device=self.device) // self._cfg.corridor_stone_rows).unsqueeze(0) >= count.unsqueeze(1)
            parked = torch.stack(
                (self.box_positions[env_ids, 2, 0], self.box_positions[env_ids, 2, 1], torch.full((env_ids.numel(),), HIDDEN_STONE_TOP - HIDDEN_STONE_HALF, device=self.device)),
                dim=-1,
            )
            stones = self.box_positions[env_ids, FIRST_STONE:]
            self.box_positions[env_ids, FIRST_STONE:] = torch.where(hidden.unsqueeze(-1), parked.unsqueeze(1), stones)
            halves = self.box_half_sizes[env_ids, FIRST_STONE:]
            self.box_half_sizes[env_ids, FIRST_STONE:] = torch.where(hidden.unsqueeze(-1), torch.full_like(halves, HIDDEN_STONE_HALF), halves)
        fixed_file = os.environ.get("HOLOSOMA_CORRIDOR_FILE")
        if fixed_file:
            saved = json.loads(open(fixed_file).read().splitlines()[int(os.environ.get("HOLOSOMA_CORRIDOR_LINE", "0"))])
            self.box_positions[env_ids, FIRST_STONE:] = torch.tensor(saved["positions"], device=self.device)
            self.box_half_sizes[env_ids, FIRST_STONE:] = torch.tensor(saved["half_sizes"], device=self.device)
        dump_file = os.environ.get("HOLOSOMA_CORRIDOR_DUMP")
        if dump_file and (env_ids == 0).any():
            with open(dump_file, "a") as handle:
                handle.write(json.dumps({"time": time.time(), "difficulty": float(difficulty[(env_ids == 0).nonzero()[0, 0]]),
                                         "positions": self.box_positions[0, FIRST_STONE:].tolist(),
                                         "half_sizes": self.box_half_sizes[0, FIRST_STONE:].tolist()}) + "\n")
        self.difficulty[env_ids] = difficulty
        self.box_versions[env_ids.cpu()] += 1
        if self.physics_ready:
            self.env.simulator.update_terrain_boxes(env_ids)

    def query_terrain_heights(self, xy_positions, use_grid_sampling=False, grid_size=3, grid_spacing=0.3, env_ids=None):
        if env_ids is None:
            env_ids = self.all_env_ids
        if xy_positions.numel() == 0:
            return torch.empty(xy_positions.shape[:-1], device=self.device)
        positions = xy_positions.reshape(env_ids.numel(), -1, 2)
        if use_grid_sampling:
            offsets = (torch.arange(grid_size, device=self.device) - (grid_size - 1) / 2) * grid_spacing
            grid_x, grid_y = torch.meshgrid(offsets, offsets, indexing="ij")
            positions = (positions[:, :, None, :] + torch.stack((grid_x.flatten(), grid_y.flatten()), dim=-1)).flatten(1, 2)
        heights = torch.empty(positions.shape[:2], device=self.device)
        with wp.ScopedStream(wp.stream_from_torch(self.device) if self.device.startswith("cuda") else None, sync_exit=True):
            wp.launch(query_corridor_boxes, dim=heights.shape, inputs=[wp.from_torch(positions), wp.from_torch(env_ids), wp.from_torch(self.box_positions), wp.from_torch(self.box_half_sizes), wp.from_torch(heights)], device=self.device)
        if use_grid_sampling:
            heights = heights.reshape(env_ids.numel(), -1, grid_size * grid_size).max(dim=-1).values
        return heights.reshape(xy_positions.shape[:-1])

    def update_heights(self, env_ids=None):
        if env_ids is None:
            env_ids = self.all_env_ids
        base_positions = quat_apply_yaw(self.env.base_quat[env_ids].repeat(1, self._num_base_height_points), self._base_height_points[env_ids], True) + self.env.simulator.robot_root_states[env_ids, :3].unsqueeze(1)
        positions = torch.cat((base_positions, self.env.simulator._rigid_body_pos[env_ids][:, self.env.feet_height_indices, :]), dim=1)
        heights = self.query_terrain_heights(positions[:, :, :2], env_ids=env_ids)
        self._base_heights[env_ids] = interquartile_mean(positions[:, :self._num_base_height_points, 2] - heights[:, :self._num_base_height_points], dim=-1)
        self._feet_heights[env_ids] = positions[:, self._num_base_height_points:, 2] - heights[:, self._num_base_height_points:]
        positions[:, :, 2] = heights
        self._ray_hits_world_base[env_ids] = positions[:, :self._num_base_height_points]
        self._ray_hits_world_feet[env_ids] = positions[:, self._num_base_height_points:]
