import torch

from forget_me_not.managers.terrain.terms.corridor import FIRST_STONE, TerrainCorridor

SLOTS = 7  # 4 walls and 3 blocks
PARK_Z = -5.0
PARK_HALF = 0.05

CLUTTER_RGBA = [0.66, 0.64, 0.60, 1.0]


class TerrainCorridorClutter(TerrainCorridor):
    """Stepping stones terrain with extra wall and block boxes that stay parked under the floor."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        parked = torch.zeros((env.num_envs, SLOTS, 3), device=env.device)
        parked[..., 2] = PARK_Z
        halves = torch.full((env.num_envs, SLOTS, 3), PARK_HALF, device=env.device)
        self.box_positions = torch.cat((self.box_positions, parked), dim=1)
        self.box_half_sizes = torch.cat((self.box_half_sizes, halves), dim=1)
        self.box_rgba = [None] * self.num_corridor_boxes + [CLUTTER_RGBA] * SLOTS

    @property
    def num_corridor_boxes(self) -> int:
        return FIRST_STONE + self.num_stones

    @property
    def wall_geom_names(self) -> list[str]:
        first = self.num_corridor_boxes
        return [f"{self.name}_box_{index}" for index in range(first, first + SLOTS)]

    def generate(self, env_ids, difficulty):
        """Generate the stepping stones on their own boxes and leave the clutter boxes parked."""
        if self.box_positions.shape[1] == self.num_corridor_boxes:
            super().generate(env_ids, difficulty)
            return
        full_positions, full_halves = self.box_positions, self.box_half_sizes
        ready = self.physics_ready
        self.box_positions = full_positions[:, : self.num_corridor_boxes]
        self.box_half_sizes = full_halves[:, : self.num_corridor_boxes]
        self.physics_ready = False
        try:
            super().generate(env_ids, difficulty)
        finally:
            self.box_positions, self.box_half_sizes = full_positions, full_halves
            self.physics_ready = ready
        if ready:
            self.env.simulator.update_terrain_boxes(env_ids)
