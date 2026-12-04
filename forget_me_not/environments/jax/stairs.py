from __future__ import annotations

import dataclasses
from typing import Any, ClassVar, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax.terrain import FIRST_STONE, FLOOR_HALF_THICKNESS, FLOOR_MARGIN, PIT_DEPTH, _per_world, query_height, read_box_model, write_box_geom_xpos, write_box_model

OVERLAP = 0.01
START, LANDING = 1, 2
TERM_FUNC = "TerrainStairs"


def is_stairs(config: Any) -> bool:
    return str(config.terrain.terrain_term.func).split(":")[-1] == TERM_FUNC


class StairsHeightQuery:
    def __init__(self, box_positions: jax.Array, box_half_sizes: jax.Array, num_stair_boxes: int | None = None):
        self.box_positions = box_positions
        self.box_half_sizes = box_half_sizes
        # Count of the staircase's boxes, later boxes are no stair surface
        self.num_stair_boxes = num_stair_boxes

    def __call__(self, xy: jax.Array) -> jax.Array:
        return query_height(self.box_positions, self.box_half_sizes, xy)

    def surface(self, x: jax.Array) -> jax.Array:
        """Return the top of the last tread that starts at or before x. Shape [num_envs, points]."""
        stairs = slice(START, self.num_stair_boxes)
        start = (self.box_positions[:, stairs, 0] - self.box_half_sizes[:, stairs, 0])[:, None, :]
        top = (self.box_positions[:, stairs, 2] + self.box_half_sizes[:, stairs, 2])[:, None, :]
        owned = start <= x[:, :, None]
        return jnp.maximum(jnp.max(jnp.where(owned, top, -jnp.inf), axis=-1), 0.0)


def nosings_behind(box_positions: jax.Array, box_half_sizes: jax.Array, num_treads: int, base_x: jax.Array, count: int = 3, max_distance: float = 3.0) -> jax.Array:
    """Return distance and height of the count step edges behind the base, [num_envs, 2 * count]."""
    treads = slice(FIRST_STONE, FIRST_STONE + num_treads)
    tread_nosing = box_positions[:, treads, 0] - box_half_sizes[:, treads, 0]
    tread_top = box_positions[:, treads, 2] + box_half_sizes[:, treads, 2]
    landing_nosing = box_positions[:, LANDING, 0] - box_half_sizes[:, LANDING, 0]
    landing_top = box_positions[:, LANDING, 2] + box_half_sizes[:, LANDING, 2]
    # A tread with no depth is no edge
    real = 2.0 * box_half_sizes[:, treads, 0] > OVERLAP + 1e-4
    tread_nosing = jnp.where(real, tread_nosing, jnp.full_like(tread_nosing, jnp.inf))
    edges = jnp.concatenate([tread_nosing, landing_nosing[:, None]], axis=1)
    above = jnp.concatenate([tread_top, landing_top[:, None]], axis=1)
    below = jnp.concatenate([jnp.zeros_like(tread_top[:, :1]), tread_top], axis=1)
    order = jnp.argsort(edges, axis=1)
    edges, above, below = (jnp.take_along_axis(values, order, axis=1) for values in (edges, above, below))
    passed = jnp.sum(edges <= base_x[:, None], axis=1)
    surface = jnp.where(passed > 0, jnp.take_along_axis(above, jnp.maximum(passed - 1, 0)[:, None], axis=1)[:, 0], jnp.zeros_like(base_x))
    values = []
    for j in range(1, int(count) + 1):
        index = passed - j
        valid = index >= 0
        safe = jnp.maximum(index, 0)[:, None]
        distance = jnp.where(valid, base_x - jnp.take_along_axis(edges, safe, axis=1)[:, 0], jnp.full_like(base_x, max_distance))
        height = jnp.where(valid, jnp.take_along_axis(below, safe, axis=1)[:, 0], jnp.zeros_like(base_x)) - surface
        values += [jnp.clip(distance, 0.0, max_distance), height]
    return jnp.stack(values, axis=-1)


@dataclasses.dataclass(frozen=True)
class StairsTerrain:
    static_positions: np.ndarray  # [2, 3] floor and start platform
    static_half_sizes: np.ndarray
    box_geom_ids: np.ndarray
    vertical_scale: float
    target_difficulty: float
    initial_difficulty: float
    num_treads: int
    tread_depth_range: Tuple[float, float]
    tread_depth_range_top: Tuple[float, float] | None  # m, the range at full difficulty
    treads_min: int  # least treads per staircase, 0 = all
    riser_height_range: Tuple[float, float]
    width: float
    landing_length: float
    landing_width: float
    start_x: float
    centre_y: float
    env_origin: np.ndarray
    goal_position: np.ndarray

    # Boxes after the treads that are no stair surface
    NUM_EXTRA_BOXES: ClassVar[int] = 0

    @property
    def num_stones(self) -> int:
        return self.num_treads

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel) -> StairsTerrain:
        return cls(**cls._fields_from_config(config, mj_model))

    @classmethod
    def _fields_from_config(cls, config: Any, mj_model: mujoco.MjModel) -> dict:
        cfg = config.terrain.terrain_term
        mesh_type = getattr(cfg.mesh_type, "value", cfg.mesh_type)
        if mesh_type != "boxes":
            raise NotImplementedError(f"terrain mesh_type {mesh_type!r}; the staircase is built from boxes")
        env_length = float(max(1, int(cfg.terrain_length * cfg.scale_factor)))
        env_width = float(max(1, int(cfg.terrain_width * cfg.scale_factor)))
        platform = float(cfg.platform_size)
        num_treads = int(cfg.stairs_treads)
        centre_y = 0.5 * env_width
        static_positions = np.array(
            [[0.5 * env_length, centre_y, -PIT_DEPTH - FLOOR_HALF_THICKNESS], [0.5 + 0.5 * (platform + OVERLAP), centre_y, -0.5 * PIT_DEPTH]],
            dtype=np.float32,
        )
        static_half_sizes = np.array(
            [[0.5 * env_length + FLOOR_MARGIN, 0.5 * env_width + FLOOR_MARGIN, FLOOR_HALF_THICKNESS], [0.5 * (platform + OVERLAP), 0.5 * platform, 0.5 * PIT_DEPTH]],
            dtype=np.float32,
        )
        num_rows = int(max(1, int(cfg.num_rows * cfg.scale_factor)))
        num_cols = int(max(1, int(cfg.num_cols * cfg.scale_factor)))
        if getattr(cfg.spawn, "randomize_tiles", False) and num_rows * num_cols > 1:
            raise NotImplementedError("spawn.randomize_tiles with more than one terrain tile is not ported")
        names = [cfg.name] + [f"{cfg.name}_box_{index}" for index in range(1, FIRST_STONE + num_treads + cls.NUM_EXTRA_BOXES)]
        geom_ids = []
        for name in names:
            geom_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id == -1:
                raise ValueError(f"terrain box geom '{name}' not found in the model")
            geom_ids.append(geom_id)
        return dict(
            static_positions=static_positions,
            static_half_sizes=static_half_sizes,
            box_geom_ids=np.asarray(geom_ids),
            vertical_scale=float(cfg.vertical_scale * cfg.scale_factor),
            target_difficulty=float(cfg.corridor_target_difficulty),
            initial_difficulty=0.0 if cfg.fixed_difficulty is None else float(cfg.fixed_difficulty),
            num_treads=num_treads,
            tread_depth_range=tuple(float(v) for v in cfg.stairs_tread_depth_range),
            tread_depth_range_top=None if getattr(cfg, "stairs_tread_depth_range_top", None) is None else tuple(float(v) for v in cfg.stairs_tread_depth_range_top),
            treads_min=int(getattr(cfg, "stairs_treads_min", 0)),
            riser_height_range=tuple(float(v) for v in cfg.stairs_riser_height_range),
            width=float(cfg.stairs_width),
            landing_length=float(cfg.stairs_landing_length),
            landing_width=float(cfg.stairs_landing_width),
            start_x=0.5 + platform,
            centre_y=centre_y,
            env_origin=np.array([0.5 + 0.5 * platform, centre_y, 0.0], dtype=np.float32),
            # The goal uses the terrain's order of operations so that the float32 value is the same
            goal_position=np.array([0 * int(env_length) + 0.5 + platform + 12 * 0.46 + 0.9, centre_y, 0.0], dtype=np.float32),
        )

    def sample_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        """Return uniform draws: tread depths, risers and, with treads_min, a tread count."""
        return jax.random.uniform(key, (num_envs, 2 * self.num_treads + 1 + (1 if self.treads_min else 0)))

    def sample_path_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        return jnp.zeros((num_envs, 0))

    def generate(self, difficulty: jax.Array, noise: jax.Array, path_noise: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        """Return the box positions and half sizes, [num_envs, 3 + treads, 3] each."""
        del path_noise
        num_envs = difficulty.shape[0]
        geometry = difficulty * self.target_difficulty
        low, high = self.tread_depth_range
        if self.tread_depth_range_top is not None:
            low = low + (self.tread_depth_range_top[0] - low) * geometry[:, None]
            high = high + (self.tread_depth_range_top[1] - high) * geometry[:, None]
        depth = low + (high - low) * noise[:, : self.num_treads]
        riser_low, riser_high = self.riser_height_range
        risers = jnp.round(geometry[:, None] * (riser_low + (riser_high - riser_low) * noise[:, self.num_treads : 2 * self.num_treads + 1]) / self.vertical_scale) * self.vertical_scale
        if self.treads_min:
            # Treads above the drawn count get no depth and no riser
            count = jnp.minimum(self.treads_min + jnp.floor(noise[:, 2 * self.num_treads + 1] * (self.num_treads - self.treads_min + 1)), self.num_treads)
            active = jnp.arange(self.num_treads)[None, :] < count[:, None]
            depth = jnp.where(active, depth, jnp.zeros_like(depth))
            risers = jnp.concatenate([jnp.where(active, risers[:, : self.num_treads], jnp.zeros_like(risers[:, : self.num_treads])), risers[:, self.num_treads :]], axis=1)
        nosings, tops = [], []
        x = jnp.full((num_envs,), self.start_x, dtype=jnp.float32)
        z = jnp.zeros((num_envs,), dtype=jnp.float32)
        for k in range(self.num_treads):
            z = z + risers[:, k]
            nosings.append(x)
            tops.append(z)
            x = x + depth[:, k]
        nosing, top = jnp.stack(nosings, axis=1), jnp.stack(tops, axis=1)
        landing_top = z + risers[:, -1]

        length = depth + OVERLAP
        half_width = 0.5 * self.width
        tread_positions = jnp.stack([nosing + 0.5 * length, jnp.full_like(nosing, self.centre_y), (top - PIT_DEPTH) / 2.0], axis=-1)
        tread_half_sizes = jnp.stack([0.5 * length, jnp.full_like(nosing, half_width), (top + PIT_DEPTH) / 2.0], axis=-1)
        landing_position = jnp.stack(
            [x + 0.5 * self.landing_length, jnp.full_like(x, self.centre_y), (landing_top - PIT_DEPTH) / 2.0], axis=-1
        )
        landing_half_size = jnp.stack(
            [jnp.full_like(x, 0.5 * self.landing_length), jnp.full_like(x, 0.5 * self.landing_width), (landing_top + PIT_DEPTH) / 2.0], axis=-1
        )
        static_positions = jnp.broadcast_to(jnp.asarray(self.static_positions), (num_envs, 2, 3))
        static_half_sizes = jnp.broadcast_to(jnp.asarray(self.static_half_sizes), (num_envs, 2, 3))
        positions = jnp.concatenate([static_positions, landing_position[:, None], tread_positions], axis=1)
        half_sizes = jnp.concatenate([static_half_sizes, landing_half_size[:, None], tread_half_sizes], axis=1)
        return positions, half_sizes

    def write_model(self, mjx_model: Any, box_positions: jax.Array, box_half_sizes: jax.Array) -> Any:
        return write_box_model(mjx_model, self.box_geom_ids, box_positions, box_half_sizes)

    def write_geom_xpos(self, data: Any, box_positions: jax.Array) -> Any:
        return write_box_geom_xpos(data, self.box_geom_ids, box_positions)

    def read_boxes(self, mjx_model: Any, num_envs: int) -> Tuple[jax.Array, jax.Array]:
        return read_box_model(mjx_model, self.box_geom_ids, num_envs)

    def height_query(self, mjx_model: Any, num_envs: int) -> StairsHeightQuery:
        return StairsHeightQuery(*self.read_boxes(mjx_model, num_envs))

    def stone_columns(self, mjx_model: Any, num_envs: int) -> jax.Array:
        return _per_world(mjx_model.geom_pos, num_envs)[:, self.box_geom_ids[FIRST_STONE:], :2]

    def path_end_offset(self, mjx_model: Any, num_envs: int) -> jax.Array:
        return jnp.zeros((num_envs,))

    def goal_x_offset(self, mjx_model: Any, num_envs: int) -> jax.Array:
        """Return the landing's centre minus the tile's goal along x. Shape [num_envs]."""
        return _per_world(mjx_model.geom_pos, num_envs)[:, self.box_geom_ids[LANDING], 0] - float(self.goal_position[0])


TURN_TERM_FUNC = "TerrainStairsTurn"


def is_stairs_turn(config: Any) -> bool:
    return str(config.terrain.terrain_term.func).split(":")[-1] == TURN_TERM_FUNC


def turn_path_coordinate(x: jax.Array, y: jax.Array, x_corner: jax.Array, side: jax.Array, start_x: float, centre_y: float) -> jax.Array:
    """Return the distance of the points along the path. Shape [num_envs, points]."""
    corner = x_corner - start_x
    across = side[:, None] * (y - centre_y)
    lateral = y - centre_y
    past = jnp.maximum(x - x_corner[:, None], 0.0)
    to_lower = past * past + lateral * lateral
    behind = jnp.maximum(-across, 0.0)
    along_upper = x - x_corner[:, None]
    to_upper = along_upper * along_upper + behind * behind
    on_lower = jnp.minimum(x - start_x, jnp.broadcast_to(corner[:, None], x.shape))
    on_upper = corner[:, None] + jnp.maximum(across, 0.0)
    return jnp.where(to_lower <= to_upper, on_lower, on_upper)


def turn_box_nosings(box_positions: jax.Array, box_half_sizes: jax.Array, x_corner: jax.Array, side: jax.Array, start_x: float, centre_y: float) -> jax.Array:
    """Return each box's near edge along the path."""
    corner = x_corner - start_x
    across = side[:, None] * (box_positions[..., 1] - centre_y)
    upper = across > 1e-4
    return jnp.where(upper, corner[:, None] + (across - box_half_sizes[..., 1]), (box_positions[..., 0] - box_half_sizes[..., 0]) - start_x)


def turn_heading(s: jax.Array, x_corner: jax.Array, side: jax.Array, start_x: float, landing_size: float) -> jax.Array:
    """Return the yaw to face at the distance s along the path."""
    entry = (x_corner - start_x) - 0.5 * landing_size
    fraction = jnp.clip((s - entry) / landing_size, 0.0, 1.0)
    return side * (0.5 * jnp.pi) * fraction


def edges_behind(edges: jax.Array, above: jax.Array, below: jax.Array, base: jax.Array, count: int = 3, max_distance: float = 3.0) -> jax.Array:
    passed = jnp.sum(edges <= base[:, None], axis=1)
    surface = jnp.where(passed > 0, jnp.take_along_axis(above, jnp.maximum(passed - 1, 0)[:, None], axis=1)[:, 0], jnp.zeros_like(base))
    values = []
    for j in range(1, int(count) + 1):
        index = passed - j
        valid = index >= 0
        safe = jnp.maximum(index, 0)[:, None]
        distance = jnp.where(valid, base - jnp.take_along_axis(edges, safe, axis=1)[:, 0], jnp.full_like(base, max_distance))
        height = jnp.where(valid, jnp.take_along_axis(below, safe, axis=1)[:, 0], jnp.zeros_like(base)) - surface
        values += [jnp.clip(distance, 0.0, max_distance), height]
    return jnp.stack(values, axis=-1)


class StairsTurnHeightQuery(StairsHeightQuery):
    def __init__(self, box_positions: jax.Array, box_half_sizes: jax.Array, num_path_boxes: int, start_x: float, centre_y: float, landing_size: float):
        super().__init__(box_positions, box_half_sizes, FIRST_STONE + num_path_boxes)
        self.num_path_boxes = num_path_boxes
        self.start_x, self.centre_y, self.landing_size = start_x, centre_y, landing_size
        landing = box_positions[:, LANDING]
        self.x_corner = landing[:, 0]
        self.side = jnp.where(landing[:, 1] > centre_y, jnp.ones_like(landing[:, 1]), -jnp.ones_like(landing[:, 1]))

    def coordinate(self, xy: jax.Array) -> jax.Array:
        return turn_path_coordinate(xy[..., 0], xy[..., 1], self.x_corner, self.side, self.start_x, self.centre_y)

    def heading(self, xy: jax.Array) -> jax.Array:
        s = turn_path_coordinate(xy[:, None, 0], xy[:, None, 1], self.x_corner, self.side, self.start_x, self.centre_y)[:, 0]
        return turn_heading(s, self.x_corner, self.side, self.start_x, self.landing_size)

    def nosings(self) -> Tuple[jax.Array, jax.Array]:
        """Return the near edge and the top of the start platform, the steps and the landing."""
        order = np.array([START] + list(range(FIRST_STONE, FIRST_STONE + self.num_path_boxes)) + [LANDING])
        positions, half_sizes = self.box_positions[:, order], self.box_half_sizes[:, order]
        return (turn_box_nosings(positions, half_sizes, self.x_corner, self.side, self.start_x, self.centre_y),
                positions[..., 2] + half_sizes[..., 2])

    def surface(self, x: jax.Array) -> jax.Array:
        raise NotImplementedError("the stairwell turns: its surface needs both coordinates (path_surface)")

    def top_landing_height(self) -> jax.Array:
        return self.box_positions[:, LANDING, 2] + self.box_half_sizes[:, LANDING, 2]

    def path_surface(self, xy: jax.Array) -> jax.Array:
        nosings, tops = self.nosings()
        s = self.coordinate(xy)
        owned = nosings[:, None, :] <= s[:, :, None]
        return jnp.maximum(jnp.max(jnp.where(owned, tops[:, None, :], -jnp.inf), axis=-1), 0.0)

    def edges_behind(self, base_xy: jax.Array, count: int = 3, max_distance: float = 3.0) -> jax.Array:
        nosings, tops = self.nosings()
        base = self.coordinate(base_xy[:, None, :])[:, 0]
        return edges_behind(nosings[:, 1:], tops[:, 1:], tops[:, :-1], base, count, max_distance)


@dataclasses.dataclass(frozen=True)
class StairsTurnTerrain(StairsTerrain):
    """Quarter-turn stairwell terrain with a mid landing between the lower and the upper flight."""

    landing_size: float = 1.2
    lower_treads: Tuple[int, int] = (4, 10)

    NUM_EXTRA_BOXES: ClassVar[int] = 1

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel) -> StairsTurnTerrain:
        cfg = config.terrain.terrain_term
        fields = cls._fields_from_config(config, mj_model)
        fields.update(landing_size=float(cfg.stairs_turn_landing_size), lower_treads=tuple(int(v) for v in cfg.stairs_turn_lower_treads))
        return cls(**fields)

    @property
    def num_path_boxes(self) -> int:
        return self.num_treads + 1

    @property
    def num_stones(self) -> int:
        return self.num_path_boxes

    def sample_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        """Return draws for the tread depths, risers, the lower flight's count and the turn side."""
        return jax.random.uniform(key, (num_envs, 2 * self.num_treads + 4))

    def generate(self, difficulty: jax.Array, noise: jax.Array, path_noise: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        del path_noise
        num_envs = difficulty.shape[0]
        treads = self.num_treads
        geometry = difficulty * self.target_difficulty
        low, high = self.tread_depth_range
        if self.tread_depth_range_top is not None:
            low = low + (self.tread_depth_range_top[0] - low) * geometry[:, None]
            high = high + (self.tread_depth_range_top[1] - high) * geometry[:, None]
        tread_depth = low + (high - low) * noise[:, :treads]
        riser_low, riser_high = self.riser_height_range
        risers = jnp.round(geometry[:, None] * (riser_low + (riser_high - riser_low) * noise[:, treads : 2 * treads + 2]) / self.vertical_scale) * self.vertical_scale
        lower_min, lower_max = self.lower_treads
        lower = jnp.minimum(lower_min + jnp.floor(noise[:, 2 * treads + 2] * (lower_max - lower_min + 1)), lower_max)
        u_side = noise[:, 2 * treads + 3]
        side = jnp.where(u_side < 0.5, jnp.ones_like(u_side), -jnp.ones_like(u_side))
        steps = treads + 1
        index = jnp.arange(steps, dtype=tread_depth.dtype)[None, :]
        zero = jnp.zeros_like(tread_depth[:, :1])
        before, after = jnp.concatenate([tread_depth, zero], axis=1), jnp.concatenate([zero, tread_depth], axis=1)
        landing_size = jnp.full_like(before, self.landing_size)
        depth = jnp.where(index < lower[:, None], before, jnp.where(index == lower[:, None], landing_size, after))
        nosings, tops = [], []
        s = jnp.zeros((num_envs,), dtype=jnp.float32)
        z = jnp.zeros((num_envs,), dtype=jnp.float32)
        for k in range(steps):
            z = z + risers[:, k]
            nosings.append(s)
            tops.append(z)
            s = s + depth[:, k]
        nosing, top = jnp.stack(nosings, axis=1), jnp.stack(tops, axis=1)
        landing_nosing, landing_top = s, z + risers[:, steps]

        size = self.landing_size
        half_width = 0.5 * self.width
        is_lower, is_landing = index < lower[:, None], index == lower[:, None]
        landing_start = jnp.sum(jnp.where(is_landing, nosing, jnp.zeros_like(nosing)), axis=1)
        x_corner = (self.start_x + landing_start) + 0.5 * size
        corner = landing_start + 0.5 * size
        length = depth + OVERLAP
        lower_x = (self.start_x + nosing) + 0.5 * length
        upper_y = self.centre_y + side[:, None] * ((nosing - corner[:, None]) + 0.5 * length)
        x = jnp.where(is_lower, lower_x, jnp.broadcast_to(x_corner[:, None], lower_x.shape))
        y = jnp.where(is_lower, jnp.full_like(lower_x, self.centre_y), jnp.where(is_landing, self.centre_y + side[:, None] * (0.5 * OVERLAP), upper_y))
        half_x = jnp.where(is_lower, 0.5 * length, jnp.where(is_landing, jnp.full_like(length, 0.5 * size), jnp.full_like(length, half_width)))
        half_y = jnp.where(is_lower, jnp.full_like(length, half_width), jnp.where(is_landing, jnp.full_like(length, 0.5 * (size + OVERLAP)), 0.5 * length))
        path_positions = jnp.stack([x, y, (top - PIT_DEPTH) / 2.0], axis=-1)
        path_half_sizes = jnp.stack([half_x, half_y, (top + PIT_DEPTH) / 2.0], axis=-1)
        landing_position = jnp.stack(
            [x_corner, self.centre_y + side * ((landing_nosing - corner) + 0.5 * self.landing_length), (landing_top - PIT_DEPTH) / 2.0], axis=-1
        )
        landing_half_size = jnp.stack(
            [jnp.full_like(x_corner, 0.5 * self.landing_width), jnp.full_like(x_corner, 0.5 * self.landing_length), (landing_top + PIT_DEPTH) / 2.0], axis=-1
        )
        static_positions = jnp.broadcast_to(jnp.asarray(self.static_positions), (num_envs, 2, 3))
        static_half_sizes = jnp.broadcast_to(jnp.asarray(self.static_half_sizes), (num_envs, 2, 3))
        positions = jnp.concatenate([static_positions, landing_position[:, None], path_positions], axis=1)
        half_sizes = jnp.concatenate([static_half_sizes, landing_half_size[:, None], path_half_sizes], axis=1)
        return positions, half_sizes

    def height_query(self, mjx_model: Any, num_envs: int) -> StairsTurnHeightQuery:
        return StairsTurnHeightQuery(*self.read_boxes(mjx_model, num_envs), self.num_path_boxes, self.start_x, self.centre_y, self.landing_size)

    def path_end_offset(self, mjx_model: Any, num_envs: int) -> jax.Array:
        """Return the top landing's y minus the tile's centre line. Shape [num_envs]."""
        return _per_world(mjx_model.geom_pos, num_envs)[:, self.box_geom_ids[LANDING], 1] - self.centre_y

    def command_path(self, mjx_model: Any, num_envs: int) -> StairsTurnHeightQuery:
        return self.height_query(mjx_model, num_envs)
