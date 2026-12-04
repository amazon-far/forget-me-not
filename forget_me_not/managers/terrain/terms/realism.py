import torch

from forget_me_not.managers.terrain.terms.clutter import SLOTS as CLUTTER_SLOTS
from forget_me_not.managers.terrain.terms.clutter import TerrainCorridorClutter

GRID_SLOTS = 12
ROOM_SLOTS = 8  # 3 walls and 5 steps
WALL_RGBA = [0.55, 0.55, 0.53, 1.0]
STAIR_RGBA = [0.35, 0.35, 0.37, 1.0]
PILLAR_SLOTS = 2
PILLAR_RGBA = [0.08, 0.12, 0.35, 1.0]
# Box counts with realism_room_objects: two staircases of 8 steps, and the free pillars
ROOM_OBJECTS_STAIR_SLOTS = 16
ROOM_OBJECTS_PILLAR_SLOTS = 4
PARK_Z = -5.0
PARK_HALF = 0.05
ROOM_CONTACT_FREE_KEY = "realism_room_contact_free"
GRID_RGBA = [0.72, 0.54, 0.35, 1.0]
HANDLE_RGBA = [0.55, 0.56, 0.58, 1.0]


class TerrainCorridorRealism(TerrainCorridorClutter):
    """Stepping stones terrain with extra boxes for the grid, the handles and the room."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        given = dict(getattr(getattr(self, "_cfg", cfg), "terrain_config", None) or {})
        self.room_slots = ROOM_SLOTS if float(given.get("realism_room", 0.0)) > 0.0 else 0
        room_objects = self.room_slots > 0 and float(given.get("realism_room_objects", 0.0)) > 0.0
        if room_objects:
            self.room_slots = 3 + ROOM_OBJECTS_STAIR_SLOTS
        # Two legs for each of the two U handles of a stone
        self.leg_slots = 4 * self.num_stones if float(given.get("realism_handle_u", 0.0)) > 0.0 else 0
        self.pillar_slots = PILLAR_SLOTS if self.room_slots and float(given.get("realism_room_pillars", 0.0)) > 0.0 else 0
        if room_objects:
            self.pillar_slots = ROOM_OBJECTS_PILLAR_SLOTS
        slots = GRID_SLOTS + 2 * self.num_stones + self.room_slots + self.leg_slots + self.pillar_slots
        parked = torch.zeros((env.num_envs, slots, 3), device=env.device)
        parked[..., 2] = PARK_Z
        halves = torch.full((env.num_envs, slots, 3), PARK_HALF, device=env.device)
        self.box_positions = torch.cat((self.box_positions, parked), dim=1)
        self.box_half_sizes = torch.cat((self.box_half_sizes, halves), dim=1)
        self.box_rgba = (self.box_rgba + [GRID_RGBA] * GRID_SLOTS + [HANDLE_RGBA] * (2 * self.num_stones)
                         + ([WALL_RGBA] * 3 + [STAIR_RGBA] * (self.room_slots - 3) if self.room_slots else [])
                         + [HANDLE_RGBA] * self.leg_slots + [PILLAR_RGBA] * self.pillar_slots)
        if float(given.get("realism_palette", 0.0)) > 0.0:
            self._apply_palette(given)

    def _apply_palette(self, given) -> None:
        from forget_me_not.config_values import realism as knobs

        mid = {g: [0.5 * (a + b) for a, b in zip(lo, hi)] + [1.0] for g, (lo, hi) in knobs.palette_ranges(given).items()}
        rgba = [None if c is None else list(c) for c in self.box_rgba]
        n, first = self.num_corridor_boxes, self.first_realism_box
        rgba[1], rgba[2] = list(mid["mat"]), list(mid["mat"])
        rgba[3:n] = [list(mid["post"])] * (n - 3)
        groups = (["grid"] * GRID_SLOTS + ["handle"] * (2 * self.num_stones)
                  + (["wall"] * 3 + ["stair"] * (self.room_slots - 3) if self.room_slots else [])
                  + ["handle"] * self.leg_slots + ["pillar"] * self.pillar_slots)
        for k, g in enumerate(groups):
            rgba[first + k] = list(mid[g])
        self.box_rgba = rgba

    @property
    def num_realism_slots(self) -> int:
        return GRID_SLOTS + 2 * self.num_stones + self.room_slots + self.leg_slots + self.pillar_slots

    @property
    def first_realism_box(self) -> int:
        return self.num_corridor_boxes + CLUTTER_SLOTS

    @property
    def room_contact_free(self) -> bool:
        given = dict(getattr(getattr(self, "_cfg", None), "terrain_config", None) or {})
        return float(given.get(ROOM_CONTACT_FREE_KEY, 0.0)) > 0.0

    @property
    def room_geom_names(self) -> list[str]:
        room = self.first_realism_box + GRID_SLOTS + 2 * self.num_stones
        pillars = room + self.room_slots + self.leg_slots
        index = list(range(room, room + self.room_slots)) + list(range(pillars, pillars + self.pillar_slots))
        return [f"{self.name}_box_{k}" for k in index]

    @property
    def contact_free_geom_names(self) -> list[str]:
        return self.room_geom_names if self.room_contact_free else []
