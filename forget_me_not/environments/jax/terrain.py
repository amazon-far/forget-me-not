from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Mapping, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax import wide_course as wide_module

# Maps xy points [num_envs, ..., 2] to terrain heights [num_envs, ...], NaN where no box is
TerrainHeightFn = Callable[[jax.Array], jax.Array]

PIT_DEPTH = 0.6
FLOOR_HALF_THICKNESS = 0.05
FLOOR_MARGIN = 15.0
FIRST_STONE = 3  # boxes 0 to 2 are the floor, the start platform and the second platform
STONE_COLUMNS = 12
STONE_ROWS = 3
NUM_STONES = STONE_COLUMNS * STONE_ROWS
NUM_BOXES = FIRST_STONE + NUM_STONES
STONE_PITCH = 0.46
ROW_PITCH = 0.46
STONE_SIZE = 0.46
STONE_JITTER = 0.118
STONE_SHRINK = 0.26
FAR_PLATFORM_HALF_LENGTH = 0.9
FAR_PLATFORM_HALF_WIDTH = 1.0
# Unused stones are hidden inside the second platform as small cubes below its top
HIDDEN_STONE_HALF = 0.05
HIDDEN_STONE_TOP = -0.05


def yaw_from_quat(quat: jax.Array) -> jax.Array:
    """Return the yaw of an xyzw quaternion in [0, 2 pi)."""
    q_x, q_y, q_z, q_w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    siny_cosp = 2.0 * (q_w * q_z + q_x * q_y)
    cosy_cosp = q_w * q_w + q_x * q_x - q_y * q_y - q_z * q_z
    return jnp.mod(jnp.arctan2(siny_cosp, cosy_cosp), 2.0 * jnp.pi)


def query_height(box_positions: jax.Array, box_half_sizes: jax.Array, xy: jax.Array) -> jax.Array:
    """Return the top of the highest box under each point of xy, NaN where no box covers it."""
    point_axes = xy.ndim - 2
    box_shape = (box_positions.shape[0], *(1,) * point_axes, box_positions.shape[1])
    centre_x = box_positions[..., 0].reshape(box_shape)
    centre_y = box_positions[..., 1].reshape(box_shape)
    half_x = box_half_sizes[..., 0].reshape(box_shape)
    half_y = box_half_sizes[..., 1].reshape(box_shape)
    top = (box_positions[..., 2] + box_half_sizes[..., 2]).reshape(box_shape)

    inside = (jnp.abs(xy[..., 0:1] - centre_x) <= half_x) & (jnp.abs(xy[..., 1:2] - centre_y) <= half_y)
    height = jnp.max(jnp.where(inside, top, -jnp.inf), axis=-1)
    return jnp.where(jnp.isfinite(height), height, jnp.nan)


def height_query(box_positions: jax.Array, box_half_sizes: jax.Array) -> TerrainHeightFn:
    def query(xy: jax.Array) -> jax.Array:
        return query_height(box_positions, box_half_sizes, xy)

    return query


@dataclasses.dataclass(frozen=True)
class CorridorTerrain:
    """Terrain of the stepping stones tasks: a floor, two platforms and the stones between them."""

    static_positions: np.ndarray
    static_half_sizes: np.ndarray
    stone_centres: np.ndarray  # [stones, 2] index = rows * column + row
    vertical_scale: float
    target_difficulty: float
    initial_difficulty: float
    stone_height_scale: float
    box_geom_ids: np.ndarray
    env_origin: np.ndarray
    goal_position: np.ndarray
    stone_size: float = STONE_SIZE
    stone_shrink: float = STONE_SHRINK
    stone_jitter: float = STONE_JITTER
    stone_width: float | None = None  # None = square stones
    path_amplitude: float = 0.0
    path_span: float | None = None
    path_bridge: bool = False
    platform_follows_path: bool = False
    platform_jitter_scale: float = 0.0
    stone_difficulty: float | None = None
    path_wavelength_range: tuple[float, float] = (4.0, 9.0)
    path_mode: str = "sine"
    path_walk_limit: float = 0.9
    path_step_min: float = 0.0
    path_reversion: float = 1.0
    stone_rows: int = STONE_ROWS
    stone_pitch: float = STONE_PITCH
    wide: Any = None  # WideSpec, None = off
    columns_min: int | None = None

    @property
    def num_stones(self) -> int:
        return int(self.stone_centres.shape[0])

    @property
    def num_columns(self) -> int:
        return self.num_stones // self.stone_rows

    @property
    def goal_x_offset(self) -> Callable[[Any, int], jax.Array] | None:
        return None if self.columns_min is None and self.wide is None else self.far_platform_shift

    def far_platform_shift(self, mjx_model: Any, num_envs: int) -> jax.Array:
        """Return the x shift of the second platform from its place at the full column count."""
        x = _per_world(mjx_model.geom_pos, num_envs)[:, self.box_geom_ids[2], 0]
        return x - float(self.static_positions[2, 0])

    def column_count(self, mjx_model: Any, num_envs: int) -> jax.Array:
        # Count the stones that are not hidden
        if self.wide is not None:
            half = _per_world(mjx_model.geom_size, num_envs)[:, self.box_geom_ids[FIRST_STONE:], 0]
            return jnp.sum(half > 1.5 * HIDDEN_STONE_HALF, axis=1).astype(jnp.int32)
        shift = self.far_platform_shift(mjx_model, num_envs)
        return self.num_columns + jnp.round(shift / self.stone_pitch).astype(jnp.int32)

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel) -> CorridorTerrain:
        cfg = config.terrain.terrain_term
        mesh_type = getattr(cfg.mesh_type, "value", cfg.mesh_type)
        if mesh_type != "boxes":
            raise NotImplementedError(f"terrain mesh_type {mesh_type!r}; only the box corridor is ported")

        env_length = float(max(1, int(cfg.terrain_length * cfg.scale_factor)))
        env_width = float(max(1, int(cfg.terrain_width * cfg.scale_factor)))
        platform = float(cfg.platform_size)
        n_columns = int(getattr(cfg, "corridor_stone_columns", STONE_COLUMNS))
        n_rows = int(getattr(cfg, "corridor_stone_rows", STONE_ROWS))
        pitch = float(getattr(cfg, "corridor_stone_pitch", STONE_PITCH))
        columns_min = getattr(cfg, "corridor_stone_columns_min", None)
        if columns_min is not None and not 1 <= int(columns_min) <= n_columns:
            raise ValueError(f"corridor_stone_columns_min must be in [1, corridor_stone_columns={n_columns}], got {columns_min}")

        floor_top = 0.0 if bool(getattr(cfg, "corridor_flat_floor", False)) else -PIT_DEPTH
        static_positions = np.array(
            [
                [0.5 * env_length, 0.5 * env_width, floor_top - FLOOR_HALF_THICKNESS],
                [0.5 + 0.5 * platform, 0.5 * env_width, -0.5 * PIT_DEPTH],
                [
                    0.5 + platform + n_columns * pitch + FAR_PLATFORM_HALF_LENGTH,
                    0.5 * env_width,
                    -0.5 * PIT_DEPTH,
                ],
            ],
            dtype=np.float32,
        )
        static_half_sizes = np.array(
            [
                [0.5 * env_length + FLOOR_MARGIN, 0.5 * env_width + FLOOR_MARGIN, FLOOR_HALF_THICKNESS],
                [0.5 * platform, 0.5 * platform, 0.5 * PIT_DEPTH],
                [FAR_PLATFORM_HALF_LENGTH, FAR_PLATFORM_HALF_WIDTH, 0.5 * PIT_DEPTH],
            ],
            dtype=np.float32,
        )

        columns, rows = np.meshgrid(np.arange(n_columns), np.arange(n_rows), indexing="ij")
        stone_x = np.float32(0.5 + platform) + (columns.reshape(-1).astype(np.float32) + np.float32(0.5)) * np.float32(
            pitch
        )
        stone_y = np.float32(0.5 * env_width) + (
            rows.reshape(-1).astype(np.float32) - np.float32(0.5 * (n_rows - 1))
        ) * np.float32(ROW_PITCH)
        stone_centres = np.stack((stone_x, stone_y), axis=-1).astype(np.float32)

        num_rows = int(max(1, int(cfg.num_rows * cfg.scale_factor)))
        num_cols = int(max(1, int(cfg.num_cols * cfg.scale_factor)))
        if getattr(cfg.spawn, "randomize_tiles", False) and num_rows * num_cols > 1:
            raise NotImplementedError(
                "spawn.randomize_tiles with more than one terrain tile is not ported "
                f"({num_rows}x{num_cols} tiles); Terrain.sample_env_origins draws from the global numpy RNG"
            )
        env_origin = np.array(
            [0.5 + 0.5 * platform, 0.5 * env_width, 0.0],
            dtype=np.float32,
        )
        goal_position = np.array(
            [0.5 + platform + n_columns * pitch + FAR_PLATFORM_HALF_LENGTH, 0.5 * env_width, 0.0],
            dtype=np.float32,
        )

        wide = wide_module.WideSpec.from_given(
            dict(getattr(cfg, "terrain_config", None) or {}), n_columns, None if columns_min is None else int(columns_min),
            jitter=float(getattr(cfg, "corridor_stone_jitter_scale", STONE_JITTER)), height_scale=float(cfg.corridor_stone_height_scale),
            vertical_scale=float(cfg.vertical_scale * cfg.scale_factor), walk_amplitude=float(getattr(cfg, "corridor_path_amplitude", 0.0)),
            walk_step_min=float(getattr(cfg, "corridor_path_step_min", 0.0)), walk_limit=float(getattr(cfg, "corridor_path_walk_limit", 0.9)))
        if wide is not None and (n_rows != 1 or str(getattr(cfg, "corridor_path_mode", "sine")) != "random_walk"):
            raise ValueError("wide course: one stone row on the random-walk path (corridor_stone_rows 1, corridor_path_mode random_walk)")
        if wide is not None and wide.narrow_share > 0.0 and float((getattr(cfg, "terrain_config", None) or {}).get("realism_wide", 0.0)) <= 0.0:
            raise ValueError("wide course: the narrow share (wide_narrow_*) needs the realism scene on W (realism_wide)")

        num_boxes = FIRST_STONE + n_rows * n_columns
        names = [cfg.name] + [f"{cfg.name}_box_{index}" for index in range(1, num_boxes)]
        geom_ids = []
        for name in names:
            geom_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id == -1:
                raise ValueError(f"terrain box geom '{name}' not found in the model")
            geom_ids.append(geom_id)

        return cls(
            static_positions=static_positions,
            static_half_sizes=static_half_sizes,
            stone_centres=stone_centres,
            vertical_scale=float(cfg.vertical_scale * cfg.scale_factor),
            target_difficulty=float(cfg.corridor_target_difficulty),
            initial_difficulty=0.0 if cfg.fixed_difficulty is None else float(cfg.fixed_difficulty),
            stone_height_scale=float(cfg.corridor_stone_height_scale),
            stone_size=float(getattr(cfg, "corridor_stone_size", STONE_SIZE)),
            stone_shrink=float(getattr(cfg, "corridor_stone_shrink_scale", STONE_SHRINK)),
            stone_jitter=float(getattr(cfg, "corridor_stone_jitter_scale", STONE_JITTER)),
            stone_width=None if getattr(cfg, "corridor_stone_width", None) is None else float(cfg.corridor_stone_width),
            path_amplitude=float(getattr(cfg, "corridor_path_amplitude", 0.0)),
            path_span=None if getattr(cfg, "corridor_path_span", None) is None else float(cfg.corridor_path_span),
            path_bridge=bool(getattr(cfg, "corridor_path_bridge", False)),
            platform_follows_path=bool(getattr(cfg, "corridor_platform_follows_path", False)),
            platform_jitter_scale=float(getattr(cfg, "corridor_platform_jitter_scale", 0.0)),
            stone_difficulty=None if getattr(cfg, "corridor_stone_difficulty", None) is None else float(cfg.corridor_stone_difficulty),
            stone_rows=n_rows,
            stone_pitch=pitch,
            columns_min=None if columns_min is None else int(columns_min),
            wide=wide,
            path_wavelength_range=tuple(float(v) for v in getattr(cfg, "corridor_path_wavelength_range", (4.0, 9.0))),
            path_mode=str(getattr(cfg, "corridor_path_mode", "sine")),
            path_walk_limit=float(getattr(cfg, "corridor_path_walk_limit", 0.9)),
            path_step_min=float(getattr(cfg, "corridor_path_step_min", 0.0)),
            path_reversion=float(getattr(cfg, "corridor_path_reversion", 1.0)),
            box_geom_ids=np.asarray(geom_ids),
            env_origin=env_origin,
            goal_position=goal_position,
        )

    def sample_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        return 2.0 * jax.random.uniform(key, (num_envs, self.num_stones, 3)) - 1.0

    def sample_path_noise(self, key: jax.Array, num_envs: int) -> jax.Array:
        extra = 0 if self.wide is None else wide_module.EPISODE_UNIFORMS
        return jax.random.uniform(key, (num_envs, 3 + self.num_columns + (0 if self.columns_min is None else 1) + extra))

    def draw_column_count(self, path_noise: jax.Array, column_limit: jax.Array | None = None) -> jax.Array:
        choices = self.num_columns - self.columns_min + 1 if column_limit is None else column_limit - self.columns_min + 1
        index = jnp.minimum(jnp.floor(path_noise[:, 3 + self.num_columns] * choices).astype(jnp.int32), choices - 1)
        return self.columns_min + index

    def generate(self, difficulty: jax.Array, noise: jax.Array, path_noise: jax.Array | None = None,
                 column_limit: jax.Array | None = None, column_count: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        """Return the positions and half sizes of all boxes, both [num_envs, boxes, 3]."""
        num_envs = difficulty.shape[0]
        if self.wide is not None:
            return self._generate_wide(difficulty, noise, path_noise, column_count)
        if column_limit is not None and self.columns_min is None:
            raise ValueError("column_limit needs a per-episode column count (corridor_stone_columns_min)")
        if column_count is not None and self.columns_min is None:
            raise ValueError("column_count needs a per-episode column count (corridor_stone_columns_min)")
        geometry = (difficulty * self.target_difficulty)[:, None, None]
        # A fixed stone difficulty leaves the path on the curriculum difficulty
        stone_geometry = geometry if self.stone_difficulty is None else jnp.full_like(geometry, self.stone_difficulty)

        step_span = (jnp.full((num_envs,), self.path_span) if self.path_span is not None
                     else self.path_amplitude * geometry[:, 0, 0])

        centres = jnp.asarray(self.stone_centres)[None] + noise[:, :, :2] * (self.stone_jitter * stone_geometry)
        if self.path_amplitude > 0.0:
            if path_noise is None:
                raise ValueError("corridor_path_amplitude > 0 needs path_noise: [num_envs, 3 + columns] in [0, 1)")
            if self.path_mode == "sine":
                phase = 2.0 * jnp.pi * path_noise[:, :1]
                low, high = self.path_wavelength_range
                wavenumber = 2.0 * jnp.pi / (low + (high - low) * path_noise[:, 1:2])
                start_x = jnp.asarray(self.stone_centres)[0, 0]
                offset = jnp.sin(wavenumber * (centres[:, :, 0] - start_x) + phase) - jnp.sin(phase)
                centres = centres.at[:, :, 1].add(self.path_amplitude * geometry[:, :, 0] * offset)
            elif self.path_mode == "random_walk":
                span = step_span
                u = 2.0 * path_noise[:, 2 : 2 + self.num_columns] - 1.0
                steps = jnp.sign(u) * (self.path_step_min + (1.0 - self.path_step_min) * jnp.abs(u)) * span[:, None]
                steps = steps.at[:, 0].set(0.0)

                def advance(carry, step):
                    change = jnp.clip((self.path_reversion - 1.0) * carry + step, -span, span)
                    nxt = jnp.clip(carry + change, -self.path_walk_limit, self.path_walk_limit)
                    return nxt, nxt

                _, walk = jax.lax.scan(advance, jnp.zeros((steps.shape[0],)), steps.T)
                walk = walk.T
                if self.path_bridge:
                    # Make the walk end on the centre line too, as a Brownian bridge
                    ramp = jnp.arange(self.num_columns, dtype=walk.dtype) / max(self.num_columns - 1, 1)
                    walk = jnp.clip(walk - ramp[None, :] * walk[:, -1:], -self.path_walk_limit, self.path_walk_limit)
                walk = jnp.repeat(walk, self.stone_rows, axis=1)
                centres = centres.at[:, :, 1].add(walk)
            else:
                raise ValueError(f"corridor_path_mode must be 'sine' or 'random_walk', got {self.path_mode!r}")
        half_length = (self.stone_size - self.stone_shrink * stone_geometry) / 2.0
        half_width = jnp.full_like(half_length, 0.5 * self.stone_width) if self.stone_width is not None else half_length
        half_xy = jnp.concatenate(
            (jnp.broadcast_to(half_length, centres[:, :, :1].shape), jnp.broadcast_to(half_width, centres[:, :, :1].shape)), axis=-1
        )
        tops = jnp.round(noise[:, :, 2] * (self.stone_height_scale * stone_geometry[:, :, 0]) / self.vertical_scale)
        tops = tops * self.vertical_scale
        # Every stone reaches down to the floor, so only its top changes
        stone_positions = jnp.concatenate([centres, ((tops - PIT_DEPTH) / 2.0)[:, :, None]], axis=-1)
        stone_half_sizes = jnp.concatenate([half_xy, ((tops + PIT_DEPTH) / 2.0)[:, :, None]], axis=-1)

        static_positions = jnp.broadcast_to(jnp.asarray(self.static_positions), (num_envs, FIRST_STONE, 3))
        if self.columns_min is not None:
            if path_noise is None:
                raise ValueError("corridor_stone_columns_min needs path_noise: [num_envs, 4 + columns] in [0, 1)")
            count = self.draw_column_count(path_noise, column_limit) if column_count is None else column_count
            static_positions = static_positions.at[:, 2, 0].add((count - self.num_columns).astype(jnp.float32) * self.stone_pitch)
        if self.platform_follows_path and self.path_amplitude > 0.0:
            if self.columns_min is None:
                last_y = centres[:, -self.stone_rows:, 1].mean(axis=1)
            else:
                column_y = centres[:, :, 1].reshape(num_envs, self.num_columns, self.stone_rows).mean(axis=2)
                last_y = jnp.take_along_axis(column_y, (count - 1)[:, None], axis=1)[:, 0]
            offset = last_y - float(self.static_positions[2, 1])
            if self.platform_jitter_scale > 0.0 and path_noise is not None:
                draw = 2.0 * path_noise[:, 2 + self.num_columns] - 1.0
                offset = offset + draw * self.platform_jitter_scale * step_span
            offset = jnp.clip(offset, -self.path_walk_limit, self.path_walk_limit)
            static_positions = static_positions.at[:, 2, 1].add(offset)
        static_half_sizes = jnp.broadcast_to(jnp.asarray(self.static_half_sizes), (num_envs, FIRST_STONE, 3))
        if self.columns_min is not None:
            hidden = (jnp.arange(self.num_stones) // self.stone_rows)[None, :] >= count[:, None]
            parked = jnp.stack(
                (static_positions[:, 2, 0], static_positions[:, 2, 1], jnp.full((num_envs,), HIDDEN_STONE_TOP - HIDDEN_STONE_HALF)),
                axis=-1,
            )
            stone_positions = jnp.where(hidden[:, :, None], parked[:, None, :], stone_positions)
            stone_half_sizes = jnp.where(hidden[:, :, None], HIDDEN_STONE_HALF, stone_half_sizes)
        positions = jnp.concatenate([static_positions, stone_positions], axis=1)
        half_sizes = jnp.concatenate([static_half_sizes, stone_half_sizes], axis=1)
        return positions, half_sizes

    def _generate_wide(self, difficulty: jax.Array, noise: jax.Array, path_noise: jax.Array | None,
                       column_count: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        if path_noise is None:
            raise ValueError("wide course: generate needs path_noise (sample_path_noise)")
        num_envs = difficulty.shape[0]
        geometry = difficulty * self.target_difficulty
        if self.stone_difficulty is not None:
            geometry = jnp.full_like(geometry, self.stone_difficulty)
        extra = wide_module.EPISODE_UNIFORMS
        line = wide_module.stone_line(self.wide, geometry, noise, path_noise[:, 2:2 + self.num_columns], path_noise[:, -extra:])
        if column_count is not None:
            count = column_count.astype(jnp.int32)
            used = jnp.arange(self.num_stones)[None, :] < count[:, None]
            last = jnp.maximum(count - 1, 0)[:, None]
            line = {**line, "count": count, "used": used,
                    "far_edge": jnp.take_along_axis(line["x"], last, axis=1)[:, 0] + 0.5 * line["size"] + line["last_gap"],
                    "last_y": jnp.take_along_axis(line["y"], last, axis=1)[:, 0]}
        static = jnp.asarray(self.static_positions)
        static_half = jnp.asarray(self.static_half_sizes)
        x_front = static[1, 0] + static_half[1, 0]
        y0 = static[1, 1]
        size = line["size"][:, None] * jnp.ones_like(line["x"])
        top = line["top"]
        stone_positions = jnp.stack((x_front + line["x"], y0 + line["y"], (top - PIT_DEPTH) / 2.0), axis=-1)
        stone_half_sizes = jnp.stack((0.5 * size, 0.5 * size, (top + PIT_DEPTH) / 2.0), axis=-1)

        offset = line["last_y"]
        if self.platform_follows_path and self.platform_jitter_scale > 0.0:
            offset = offset + (2.0 * path_noise[:, 2 + self.num_columns] - 1.0) * self.platform_jitter_scale * line["span"]
        offset = jnp.clip(offset, -self.path_walk_limit, self.path_walk_limit) if self.platform_follows_path else jnp.zeros_like(offset)
        far_x = x_front + line["far_edge"] + static_half[2, 0]
        static_positions = jnp.broadcast_to(static, (num_envs, FIRST_STONE, 3))
        static_positions = static_positions.at[:, 2, 0].set(far_x).at[:, 2, 1].add(offset)
        parked = jnp.stack((far_x, static_positions[:, 2, 1], jnp.full((num_envs,), HIDDEN_STONE_TOP - HIDDEN_STONE_HALF)), axis=-1)
        hidden = ~line["used"]
        stone_positions = jnp.where(hidden[:, :, None], parked[:, None, :], stone_positions)
        stone_half_sizes = jnp.where(hidden[:, :, None], HIDDEN_STONE_HALF, stone_half_sizes)
        static_half_sizes = jnp.broadcast_to(static_half, (num_envs, FIRST_STONE, 3))
        return (jnp.concatenate([static_positions, stone_positions], axis=1),
                jnp.concatenate([static_half_sizes, stone_half_sizes], axis=1))

    def stone_columns(self, mjx_model: Any, num_envs: int) -> jax.Array:
        """Return the xy centre of each stone column. Shape [num_envs, columns, 2]."""
        stones = _per_world(mjx_model.geom_pos, num_envs)[:, self.box_geom_ids[FIRST_STONE:], :2]
        return stones.reshape(num_envs, -1, self.stone_rows, 2).mean(axis=2)

    def path_end_offset(self, mjx_model: Any, num_envs: int) -> jax.Array:
        """Return the y offset of the second platform from the centre line. Shape [num_envs]."""
        y = _per_world(mjx_model.geom_pos, num_envs)[:, self.box_geom_ids[2], 1]
        return y - float(self.static_positions[2, 1])

    def write_model(self, mjx_model: Any, box_positions: jax.Array, box_half_sizes: jax.Array) -> Any:
        return write_box_model(mjx_model, self.box_geom_ids, box_positions, box_half_sizes)

    def write_geom_xpos(self, data: Any, box_positions: jax.Array) -> Any:
        return write_box_geom_xpos(data, self.box_geom_ids, box_positions)

    def read_boxes(self, mjx_model: Any, num_envs: int) -> Tuple[jax.Array, jax.Array]:
        return read_box_model(mjx_model, self.box_geom_ids, num_envs)

    def height_query(self, mjx_model: Any, num_envs: int) -> TerrainHeightFn:
        return height_query(*self.read_boxes(mjx_model, num_envs))


def _per_world(leaf: jax.Array, num_envs: int) -> jax.Array:
    array = jnp.asarray(leaf)
    if array.shape[:1] == (num_envs,) and array.ndim > 1:
        return array
    return jnp.broadcast_to(array, (num_envs, *array.shape))


def write_box_model(mjx_model: Any, ids: np.ndarray, box_positions: jax.Array, box_half_sizes: jax.Array) -> Any:
    num_envs = box_positions.shape[0]
    geom_pos = _per_world(mjx_model.geom_pos, num_envs).at[:, ids].set(box_positions)
    geom_size = _per_world(mjx_model.geom_size, num_envs).at[:, ids].set(box_half_sizes)
    # geom_aabb has the shape (ngeom, 6) with impl="jax" and (ngeom, 2, 3) with impl="warp"
    geom_aabb = _per_world(mjx_model.geom_aabb, num_envs)
    if geom_aabb.shape[-1] == 6:
        geom_aabb = geom_aabb.at[:, ids, :3].set(0.0).at[:, ids, 3:].set(box_half_sizes)
    elif geom_aabb.shape[-2:] == (2, 3):
        geom_aabb = geom_aabb.at[:, ids, 0, :].set(0.0).at[:, ids, 1, :].set(box_half_sizes)
    else:
        raise NotImplementedError(
            f"unrecognised geom_aabb layout {geom_aabb.shape[1:]}; expected (ngeom, 6) or (ngeom, 2, 3)"
        )
    # The norm is written out so that no reduced-precision dot product runs
    rbound = jnp.sqrt(jnp.sum(box_half_sizes * box_half_sizes, axis=-1))
    geom_rbound = _per_world(mjx_model.geom_rbound, num_envs).at[:, ids].set(rbound)
    return mjx_model.tree_replace(
        {
            "geom_pos": geom_pos,
            "geom_size": geom_size,
            "geom_aabb": geom_aabb,
            "geom_rbound": geom_rbound,
        }
    )


def write_box_geom_xpos(data: Any, ids: np.ndarray, box_positions: jax.Array) -> Any:
    """Place the boxes in data.geom_xpos, which impl="warp" computes only in make_data."""
    return data.replace(geom_xpos=data.geom_xpos.at[:, ids].set(box_positions))


def read_box_model(mjx_model: Any, ids: np.ndarray, num_envs: int) -> Tuple[jax.Array, jax.Array]:
    geom_pos = _per_world(mjx_model.geom_pos, num_envs)
    geom_size = _per_world(mjx_model.geom_size, num_envs)
    return geom_pos[:, ids], geom_size[:, ids]


@dataclasses.dataclass(frozen=True)
class HeightSampleGrid:
    points: jax.Array  # [num_points, 2] in the yaw frame of the base, x-major order
    visible: jax.Array
    grid_shape: Tuple[int, int]

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> HeightSampleGrid:
        spacing = float(params["spacing"])
        x_min, x_max = float(params["x_min"]), float(params["x_max"])
        half_width = float(params["half_width"])
        # The epsilon makes the stop inclusive
        num_y = math.floor((half_width + 1e-6 + half_width) / spacing) + 1
        if "fine_x_min" in params:
            # Rows behind fine_x_min use coarse_spacing, rows ahead of it use spacing
            fine_x_min, coarse_spacing = float(params["fine_x_min"]), float(params["coarse_spacing"])
            num_fine = math.floor((x_max + 1e-6 - fine_x_min) / spacing) + 1
            num_coarse = math.floor((fine_x_min - x_min + 1e-6) / coarse_spacing)
            fine = np.float32(fine_x_min) + np.arange(num_fine, dtype=np.float32) * np.float32(spacing)
            coarse = np.float32(fine_x_min) - np.arange(num_coarse, 0, -1, dtype=np.float32) * np.float32(coarse_spacing)
            x = np.concatenate((coarse, fine)).astype(np.float32)
            num_x = num_coarse + num_fine
        else:
            num_x = math.floor((x_max + 1e-6 - x_min) / spacing) + 1
            x = np.float32(x_min) + np.arange(num_x, dtype=np.float32) * np.float32(spacing)
        y = np.float32(-half_width) + np.arange(num_y, dtype=np.float32) * np.float32(spacing)
        grid_x, grid_y = np.meshgrid(x, y, indexing="ij")
        points = np.stack((grid_x.reshape(-1), grid_y.reshape(-1)), axis=-1).astype(np.float32)

        fov = float(params["fov_degrees"])
        if fov < 180.0:
            visible = np.abs(points[:, 1]) <= np.abs(points[:, 0]) * np.float32(math.tan(math.radians(fov) / 2.0))
        else:
            visible = np.ones((points.shape[0],), dtype=bool)
        return cls(points=jnp.asarray(points), visible=jnp.asarray(visible), grid_shape=(num_x, num_y))


INVALID_SAMPLE = 0.0  # value of samples off the terrain or outside the field of view
SAMPLE_CLAMP = 2.0


def height_samples(
    grid: HeightSampleGrid,
    terrain_height: TerrainHeightFn,
    root_pos: jax.Array,
    base_quat: jax.Array,
) -> jax.Array:
    """Return the terrain heights relative to the base. Shape [num_envs, num_points]."""
    # The rotation is written out so that no reduced-precision matrix product runs
    yaw = yaw_from_quat(base_quat)
    cos_yaw = jnp.cos(yaw)[:, None]
    sin_yaw = jnp.sin(yaw)[:, None]
    local_x = grid.points[:, 0]
    local_y = grid.points[:, 1]
    world_x = root_pos[:, 0:1] + cos_yaw * local_x - sin_yaw * local_y
    world_y = root_pos[:, 1:2] + sin_yaw * local_x + cos_yaw * local_y

    world_z = terrain_height(jnp.stack((world_x, world_y), axis=-1))
    valid = grid.visible[None, :] & jnp.isfinite(world_z)
    relative = jnp.clip(world_z - root_pos[:, 2:3], -SAMPLE_CLAMP, SAMPLE_CLAMP)
    return jnp.where(valid, relative, INVALID_SAMPLE)
