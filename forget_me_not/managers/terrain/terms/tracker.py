import torch

from forget_me_not.managers.terrain.terms.corridor import FLOOR_HALF_THICKNESS, TerrainCorridor
from forget_me_not.managers.terrain.terms.locomotion import TerrainLocomotion

PARK_Z = -5.0
PARK_HALF = 0.05
# Keys of terrain_config: the obstacles collide with nothing, or are solid for the whole body
ROOM_CONTACT_FREE_KEY = "tracker_room_contact_free"
ROOM_SOLID_KEY = "tracker_room_solid"


class TerrainTrackerRoom(TerrainCorridor):
    """Room of motion tracking: a floor and obstacle boxes that start parked under the floor."""

    def __init__(self, cfg, env):
        TerrainLocomotion.__init__(self, cfg, env)
        self.num_obstacles = int(self._cfg.tracker_obstacle_slots)
        # The parent class reads the number of boxes from num_stones
        self.num_stones = self.num_obstacles
        num_boxes = 1 + self.num_obstacles
        self.box_positions = torch.zeros((env.num_envs, num_boxes, 3), device=env.device)
        self.box_half_sizes = torch.zeros((env.num_envs, num_boxes, 3), device=env.device)
        self.box_versions = torch.zeros((env.num_envs,), dtype=torch.long)
        self.physics_ready = False
        self.difficulty = torch.zeros((env.num_envs,), device=env.device)
        self.all_env_ids = torch.arange(env.num_envs, device=env.device)
        half = float(self._cfg.tracker_floor_half_extent)
        self.box_positions[:, 0] = torch.tensor([0.0, 0.0, -FLOOR_HALF_THICKNESS], device=env.device)
        self.box_half_sizes[:, 0] = torch.tensor([half, half, FLOOR_HALF_THICKNESS], device=env.device)
        self.path_end_offset = torch.zeros((env.num_envs,), dtype=torch.float32, device=env.device)
        self.box_rgba = [None] + [[0.85, 0.45, 0.2, 1.0]] * self.num_obstacles
        self.park(self.all_env_ids)

    @property
    def contact_free_geom_names(self) -> list[str]:
        given = dict(getattr(self._cfg, "terrain_config", None) or {})
        if float(given.get(ROOM_CONTACT_FREE_KEY, 0.0)) > 0.5:
            return [f"{self._cfg.name}_box_{index}" for index in range(1, self.num_obstacles + 1)]
        return []

    @property
    def wall_geom_names(self) -> list[str]:
        given = dict(getattr(self._cfg, "terrain_config", None) or {})
        if float(given.get(ROOM_SOLID_KEY, 0.0)) > 0.5 and not float(given.get(ROOM_CONTACT_FREE_KEY, 0.0)) > 0.5:
            return [f"{self._cfg.name}_box_{index}" for index in range(1, self.num_obstacles + 1)]
        return []

    def park(self, env_ids):
        if self.num_obstacles == 0:
            return
        self.box_positions[env_ids, 1:] = torch.tensor([0.0, 0.0, PARK_Z], device=self.device)
        self.box_half_sizes[env_ids, 1:] = PARK_HALF
        self.box_versions[env_ids.cpu()] += 1
        if self.physics_ready:
            self.env.simulator.update_terrain_boxes(env_ids)

    def pre_reset(self, env_ids):
        """Keep the room as it is. The JAX environment places the obstacles."""

    def generate(self, env_ids, difficulty):
        self.difficulty[env_ids] = difficulty
