"""Configuration types for the terrain manager."""

from __future__ import annotations

from dataclasses import field
from enum import Enum

from pydantic.dataclasses import dataclass


class MeshType(str, Enum):
    """Terrain mesh type enumeration.

    Defines the different types of terrain representations available in the simulator.
    Each type has different computational costs and fidelity levels.
    """

    NONE = "none"
    """No terrain mesh.

    Used when terrain height measurement is not needed. Raises errors if height measurement is attempted.
    """

    PLANE = "plane"
    """Simple flat plane terrain.

    Minimal computational cost with uniform height. Good for basic locomotion tasks without terrain variation.
    """

    TRIMESH = "trimesh"
    """Triangle mesh terrain representation.

    Highest fidelity and computational cost. Supports complex terrain geometry and detailed collision detection.
    """

    LOAD_OBJ = "load_obj"
    """Load an OBJ file as a terrain. This is temporary."""

    BOXES = "boxes"
    """Axis-aligned boxes whose geometry can change in each parallel environment."""

    FAKE = "fake"
    """Mock terrain for testing purposes.

    Behaves like plane but with different internal handling for development/testing scenarios.
    """

    def __str__(self) -> str:
        """Return the string value for backward compatibility with existing configs."""
        return self.value

    def __hash__(self) -> int:
        """Return hash of the enum value for use in sets and as dict keys."""
        return hash(self.value)

    def __eq__(self, other) -> bool:
        """Enable comparison with strings for backward compatibility."""
        if isinstance(other, str):
            return self.value == other
        return super().__eq__(other)


@dataclass(frozen=True)
class SpawnCfg:
    """Configuration for robot spawning behavior."""

    randomize_tiles: bool = True
    """Randomize terrain tile selection for curriculum learning.
    When True, robots spawn at random tiles across the terrain grid.
    When False, all robots spawn at tile (0,0) for deterministic evaluation."""

    xy_offset_range: float = 1.0
    """Random XY offset range within terrain tile (±meters from tile center).
    Adds positional variety within the selected tile.
    Set to 0.0 for deterministic spawning at exact tile center."""

    query_terrain_height: bool = False
    """Query terrain height after applying XY offset to set correct spawn Z position.

    When False (default - faster):
      - Uses original simple spawning: applies XY offset but keeps original Z from env_origins
      - Fastest option, works well for plane/flat terrain
      - May cause robots to spawn slightly below/above terrain on rough terrain

    When True (More accurate for rough terrain):
      - Queries actual terrain height at new XY position via ray casting
      - Updates Z position to place robot correctly on terrain surface
      - Slower due to ray casting, but necessary for uneven terrain
      - Use with use_grid_sampling for maximum safety on rough terrain"""

    use_grid_sampling: bool = False
    """Use grid sampling when querying terrain height (requires query_terrain_height=True).

    Only applies if query_terrain_height=True:
      - False: Single ray cast at new XY position (1 ray per robot)
                Good for smooth terrain with gentle slopes
      - True:  Sample grid of points around position, take max height (9 rays per robot)
               Ensures robot clears all terrain within footprint
               Essential for rough terrain with obstacles/steep features

    If query_terrain_height=False, this parameter is ignored."""

    grid_size: int = 3
    """Grid sampling: number of sample points per dimension (e.g., 3 = 3x3 = 9 points).
    Only used if query_terrain_height=True and use_grid_sampling=True."""

    grid_spacing: float = 0.2
    """Grid sampling: spacing between sample points in meters.
    Should roughly match robot footprint size.
    Only used if query_terrain_height=True and use_grid_sampling=True."""


@dataclass(frozen=True)
class TerrainTermCfg:
    """Configuration for the terrain manager.

    This class defines all parameters needed to configure the terrain manager.
    """

    func: str
    """Import path for the terrain hook (function or callable class)."""

    static_friction: float
    """Static friction coefficient between robot and terrain."""

    dynamic_friction: float
    """Dynamic friction coefficient between robot and terrain."""

    restitution: float
    """Bounce/elasticity coefficient (0=no bounce, 1=perfect bounce)."""

    mesh_type: MeshType = MeshType.PLANE
    """Type of terrain mesh representation.

    See MeshType enum for options:
    - "trimesh": Triangle mesh (default, highest fidelity)
    - "plane": Simple flat plane
    - "none": No terrain mesh
    - "fake": Mock terrain for testing
    """

    hide_visual: bool = False
    """Render the terrain invisible while keeping its collider (default ``False``). Set ``True`` when
    a scene supplies its own visible floor; the robot still collides with the terrain."""

    horizontal_scale: float = 0.1
    """Horizontal resolution of terrain grid in meters."""

    vertical_scale: float = 0.005
    """Vertical scaling factor for height variations."""

    border_size: int = 40
    """Size of border around terrain in meters."""

    terrain_move_down_ratio: float = 0.0
    """Ratio for moving to easier terrain levels."""

    terrain_move_up_ratio: float = 0.0
    """Ratio for moving to harder terrain levels."""

    terrain_length: float = 8.0
    """Length of each terrain tile in meters."""

    terrain_width: float = 8.0
    """Width of each terrain tile in meters."""

    num_rows: int = 10
    """Number of terrain rows (difficulty levels)."""

    num_cols: int = 20
    """Number of terrain columns (terrain types)."""

    spawn: SpawnCfg = field(default_factory=SpawnCfg)
    """Spawn behavior configuration."""

    # Dictionary keys must match terrain generation function names (without '_terrain_func' suffix)
    # See terrain.py for available terrain types and their corresponding functions
    terrain_config: dict[str, float] = field(default_factory=dict)
    """Dictionary mapping terrain types to their proportions.

    This implements a dynamic function dispatch pattern where each key
    corresponds to a terrain generation function with the naming pattern
    '{terrain_type}_terrain_func()'. For example:
    - "flat" → flat_terrain_func()
    - "rough" → rough_terrain_func()
    - "low_obst" → low_obstacles_terrain_func()
    Values represent the proportion of terrain tiles that should use
    that terrain type (must sum to ≤ 1.0).
    """

    max_slope: float = 0.3
    """Maximum slope angle allowed before correction to vertical."""

    platform_size: float = 2.0
    """Size of flat platforms in complex terrain."""

    fixed_difficulty: float | None = None
    """Use this terrain difficulty in [0, 1] instead of the selected one."""

    corridor_target_difficulty: float = 1.0
    """Geometric difficulty of the stepping stones at curriculum difficulty 1."""

    difficulty_sampling_min: float = 0.0
    """Each episode draws its difficulty from [difficulty_sampling_min * level, level]."""

    corridor_stone_height_scale: float = 0.10
    """Stone tops are drawn from [-scale * d, +scale * d) meters at geometric difficulty d."""

    corridor_stone_columns: int = 12
    """terrain_length must cover 0.5 + platform_size + columns * corridor_stone_pitch + 1.8."""

    corridor_stone_columns_min: int | None = None

    corridor_stone_rows: int = 3

    corridor_stone_width: float | None = None
    """Width of a stone across the corridor in meters. None keeps the stones square."""

    corridor_path_amplitude: float = 0.0
    """Largest sideways deviation of the path in meters at geometric difficulty 1."""

    corridor_path_mode: str = "sine"
    """Shape of the path center line: "sine" or "random_walk"."""

    corridor_path_walk_limit: float = 0.9
    """Largest distance of the random walk from the corridor center in meters."""

    corridor_path_step_min: float = 0.0
    """Smallest step of the random walk as a fraction of its step range."""

    corridor_path_reversion: float = 1.0
    """Share of the previous column's offset that the random walk keeps. 1.0 is the plain walk."""

    corridor_path_span: float | None = None
    """Step range of the random walk. None uses corridor_path_amplitude times the difficulty."""

    corridor_flat_floor: bool = False
    """Raise the floor to the height of the platforms and stones, so the pits are filled."""

    corridor_platform_follows_path: bool = False

    corridor_platform_jitter_scale: float = 0.0
    """Largest sideways offset of the second platform as a fraction of the step range."""

    corridor_path_bridge: bool = False
    """Subtract a linear ramp so that the random walk also ends on the center line."""

    corridor_stone_difficulty: float | None = None
    """Fixed geometric difficulty of the stones. The curriculum then changes only the path."""

    corridor_path_wavelength_range: list[float] = field(default_factory=lambda: [4.0, 9.0])

    corridor_stone_pitch: float = 0.46

    corridor_stone_size: float = 0.46
    """Side length of a stone in meters at geometric difficulty 0."""

    corridor_stone_shrink_scale: float = 0.26
    """Side length in meters that a stone loses per unit of geometric difficulty."""

    corridor_stone_jitter_scale: float = 0.118
    """Offset of a stone center in meters per unit of geometric difficulty, drawn in x and y."""

    corridor_moving_stones: bool = False
    """Let the stones slide across the corridor. Needs corridor_stone_rows = 1."""

    corridor_moving_amplitude: float = 0.25
    """Half the sideways travel of a moving stone in meters."""

    corridor_moving_amplitude_top: float | None = None
    """Amplitude at difficulty 1. The amplitude is linear in the difficulty."""

    corridor_moving_count_range: list[int] = field(default_factory=lambda: [1, 5])
    """Number of moving stones at difficulty 0 and 1, as low + floor((high - low) * d)."""

    corridor_moving_count: int | None = None

    corridor_moving_speed_range: list[float] = field(default_factory=lambda: [0.05, 0.10])
    """Range of the peak speed of a moving stone in m/s at difficulty 0."""

    corridor_moving_speed_range_top: list[float] = field(default_factory=lambda: [0.15, 0.30])

    corridor_moving_redraw_at_turn: bool = False
    """Give every moving stone a new phase when the task command turns back. Evaluation only."""

    # Staircase, read by TerrainStairs

    stairs_treads: int = 8

    stairs_treads_min: int = 0
    """Lower end of the tread count per episode. 0 keeps stairs_treads."""

    stairs_tread_depth_range: list[float] = field(default_factory=lambda: [0.25, 0.55])

    stairs_tread_depth_range_top: list[float] | None = None
    """Range of the tread depth at geometric difficulty 1. None keeps stairs_tread_depth_range."""

    stairs_riser_height_range: list[float] = field(default_factory=lambda: [0.06, 0.18])
    """Range of the riser height in meters at geometric difficulty 1, scaled by the difficulty."""

    stairs_width: float = 1.0

    stairs_landing_length: float = 1.8

    stairs_landing_width: float = 2.0

    stairs_turn_landing_size: float = 1.2
    """Side length of the square landing of the quarter-turn stairs in meters."""

    stairs_turn_lower_treads: list[int] = field(default_factory=lambda: [4, 10])
    """Range of the tread count of the lower flight of the quarter-turn stairs, ends included."""

    # Tracking room, read by TerrainTrackerRoom

    tracker_obstacle_slots: int = 0
    """Number of obstacle boxes. They stay under the floor until an episode places them."""

    tracker_floor_half_extent: float = 20.0

    # Walled arena, read by TerrainArena

    arena_room_length_range: list[float] = field(default_factory=lambda: [4.0, 6.0])
    """Range of the room depth away from its doorway side in meters."""

    arena_room_width_range: list[float] = field(default_factory=lambda: [4.0, 6.0])

    arena_room_offset: float = 1.0
    """Largest sideways offset of the room center from its doorway in meters."""

    arena_corner_cut_range: list[float] = field(default_factory=lambda: [0.3, 1.2])
    """Range of the leg lengths of the cut at each of the two back corners of a room."""

    arena_door_corner_cut_range: list[float] = field(default_factory=lambda: [0.2, 0.6])
    """Range of the leg lengths of the cut at each of the two doorway-side corners of a room."""

    arena_side_tilt_deg: float = 10.0
    """Largest tilt of the two side walls and the back wall of a room."""

    arena_wall_height: float = 1.3

    arena_wall_thickness: float = 0.15
    """Wall thickness in meters. The walls stand outside the room polygon."""

    arena_doorway_width: float = 2.0

    arena_wall_contacts: bool = True
    """Let the walls collide with the whole robot instead of the feet alone."""

    arena_door_on_stones: bool = False
    """Center each doorway on the stone next to it instead of on the corridor center line."""

    arena_walls_contact_free: bool = False
    """Walls without contacts, for the wall_touch termination. Overrides arena_wall_contacts."""

    arena_two_floors: bool = False
    """Build a second floor and stairs in each room, so a room can have a raised back part."""

    arena_two_floor_probability: float = 0.5

    arena_floor_risers_range: list[int] = field(default_factory=lambda: [2, 4])
    """Range of the riser count between the doorway floor and the raised floor, ends included."""

    arena_riser_height_range: list[float] = field(default_factory=lambda: [0.13, 0.17])

    arena_tread_depth_range: list[float] = field(default_factory=lambda: [0.28, 0.34])

    arena_stair_width_range: list[float] = field(default_factory=lambda: [1.0, 1.6])

    arena_floor_split_margin: float = 2.4
    """Smallest distance of the raised floor edge from the doorway line plus the stair run."""

    arena_upper_floor_depth: float = 2.0
    """Smallest depth of the raised floor behind its edge in meters."""

    arena_riser_scale_with_level: bool = False

    arena_floor_min_height: float = 0.01
    """Smallest height of a raised floor with arena_riser_scale_with_level, in meters."""

    arena_pillar_slots: int = 0
    """Number of pillar geoms in the scene. Pillars are vertical cylinders without contact."""

    arena_pillars_per_room: int = 3
    """Largest number of pillars in one room."""

    arena_pillar_count_range: list[int] = field(default_factory=lambda: [0, 6])
    """Number of pillars per episode at the lowest and the highest curriculum difficulty."""

    arena_pillar_count: int | None = None

    arena_pillar_radius_range: list[float] = field(default_factory=lambda: [0.15, 0.30])

    arena_pillar_height_range: list[float] = field(default_factory=lambda: [0.13, 2.6])

    arena_pillar_speed_range: list[float] = field(default_factory=lambda: [0.1, 0.5])

    # Staircase with a box to carry, read by TerrainStairsBox

    box_pedestal_height: float = 0.77

    box_pedestal_size: list[float] = field(default_factory=lambda: [0.16, 0.20])
    """Pedestal footprint in meters: x along the stairs, y across."""

    box_lift_offset: float = 1.40
    """Distance of the box on the lift pedestal from the top nosing along x, in meters."""

    box_pedestal_setback: float = 0.04
    """Offset of each pedestal center from its box center, away from the robot, in meters."""

    box_place_x: float = 1.00
    """Position of the box on the place pedestal along the x axis of the tile, in meters."""

    box_carry_offset: list[float] = field(default_factory=lambda: [0.235, 0.0, 0.11])
    """Box center in the yaw frame of the pelvis in the carry pose: x ahead, y left, z up."""

    box_turn: str = "bottom"
    """Place of the 180-degree turn: "bottom" on the start platform or "top" on the landing."""

    box_turn_top_offset: float = 0.6
    """Distance of the top turn point from the top nosing along x, in meters."""

    box_lift_start_probability: float = 0.3
    """Share of training episodes that start at the lift point facing the box."""

    step_width_range: list[float] = field(default_factory=lambda: [0.30, 0.40])
    """Range of step widths for stair-like terrain."""

    amplitude_range: list[float] = field(default_factory=lambda: [0.01, 0.05])
    """Range of height variations for rough terrain."""

    slope_treshold: float = 0.75
    """Slope threshold for trimesh correction to vertical surfaces."""

    obj_file_path: str = ""
    """Path to OBJ file for custom terrain mesh."""

    scale_factor: float = 1.0
    """Use for performance to scale border_size, terrain_length, terrain_width, num_ros and num_cols."""

    name: str = "floor"
    """Mujoco-only: object (geom) name to assign to terrain. Use to match MJCF files <contacts> e.g, 'floor'."""


@dataclass(frozen=True)
class TerrainManagerCfg:
    terrain_term: TerrainTermCfg
    """Configuration for the terrain term. Only one terrain term is supported."""
