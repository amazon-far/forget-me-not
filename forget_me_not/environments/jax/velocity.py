"""Task of following a velocity command: the command, the curriculum and the terrain."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax import terrain as terrain_module

TERRAIN_FUNC = "holosoma.managers.terrain.terms.velocity:TerrainVelocityField"
COMMAND_FUNC = "LocomotionCommand"

TYPES: Tuple[str, ...] = ("flat", "blocks", "valley", "pit", "gaps")
FLAT, BLOCKS, VALLEY, PIT, GAPS = range(len(TYPES))

PARK_Z = -5.0  # z of an unused box, below the floor
PARK_HALF = 0.05
MIN_HALF_Z = 0.0025
SPAWN_CLEARANCE = 0.6

# Defaults of the terrain_config keys, which carry the prefix velocity_
FIELD_DEFAULTS: Dict[str, float] = {
    "slots": 40.0,
    "floor_half": 30.0,
    "p_flat": 0.10,
    "p_blocks": 0.30,
    "p_valley": 0.25,
    "p_pit": 0.15,
    "p_gaps": 0.20,
    "block_radius_min": 1.2,
    "block_radius_max": 6.0,
    "block_half_min": 0.15,
    "block_half_max": 0.6,
    "block_height_min": 0.03,
    "block_height_max": 0.20,
    "steps": 6.0,
    "riser_min": 0.02,
    "riser_max": 0.18,
    "tread_min": 0.25,
    "tread_max": 0.40,
    "plateau_min": 0.8,
    "plateau_max": 1.2,
    "landing_min": 0.8,
    "landing_max": 1.5,
    "gap_rings": 7.0,
    "gap_min": 0.05,
    "gap_max": 0.45,
    "gap_ring_min": 0.6,
    "gap_ring_max": 1.2,
    "gap_depth": 0.3,
}
FIELD_PREFIX = "velocity_"

TERRAIN_TYPE_KEY = "velocity_terrain_type"
XY_ERROR_KEY = "velocity_episode_xy_error"
STEPS_KEY = "velocity_episode_steps"
YAW_ERROR_KEY = "velocity_episode_yaw_error"
STATE_KEYS: Tuple[str, ...] = (TERRAIN_TYPE_KEY, XY_ERROR_KEY, STEPS_KEY, YAW_ERROR_KEY)
TYPE_LEVELS_KEY = "velocity_type_levels"
TYPE_STREAK_KEY = "velocity_type_streak"  # [N, 5] successes in a row, negative for failures
TYPE_SUCCESS_KEY = "velocity_type_success"
EVAL_TYPE_KEY = "velocity_eval_type"  # [N] fixed terrain type in evaluation, -1 = drawn
EVAL_COMMAND_KEY = "velocity_eval_command"


def is_velocity(config: Any) -> bool:
    terrain = getattr(getattr(config, "terrain", None), "terrain_term", None)
    return str(getattr(terrain, "func", "")) == TERRAIN_FUNC


@dataclasses.dataclass(frozen=True)
class CommandSpec:
    lin_vel_x: Tuple[float, float]
    lin_vel_y: Tuple[float, float]
    ang_vel_yaw: Tuple[float, float]
    stand_probability: float
    resample_probability: float


def command_spec(config: Any) -> CommandSpec:
    term = config.command.setup_terms.get("locomotion_command")
    if term is None or str(term.func).split(":")[-1] != COMMAND_FUNC:
        raise ValueError(f"the velocity task reads holosoma's {COMMAND_FUNC} (config.command.setup_terms.locomotion_command)")
    params = term.params or {}
    ranges = params["command_ranges"]
    probability = float(params.get("resample_probability", 0.0))
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"resample_probability must be in [0, 1], got {probability}")
    if (getattr(config.command, "params", None) or {}).get("locomotion_command_resampling_time"):
        raise ValueError("the velocity task redraws its command by resample_probability, not on a fixed interval: "
                         "drop command.params.locomotion_command_resampling_time")

    def pair(name: str) -> Tuple[float, float]:
        low, high = (float(v) for v in ranges[name])
        if high < low:
            raise ValueError(f"command_ranges.{name}: {low} > {high}")
        return low, high

    return CommandSpec(lin_vel_x=pair("lin_vel_x"), lin_vel_y=pair("lin_vel_y"), ang_vel_yaw=pair("ang_vel_yaw"),
                       stand_probability=float(params.get("stand_prob", 0.0)), resample_probability=probability)


def draw_commands(spec: CommandSpec, key: jax.Array, num_envs: int) -> jax.Array:
    kx, ky, kz, ks = jax.random.split(key, 4)
    vx = jax.random.uniform(kx, (num_envs,), minval=spec.lin_vel_x[0], maxval=spec.lin_vel_x[1])
    vy = jax.random.uniform(ky, (num_envs,), minval=spec.lin_vel_y[0], maxval=spec.lin_vel_y[1])
    wz = jax.random.uniform(kz, (num_envs,), minval=spec.ang_vel_yaw[0], maxval=spec.ang_vel_yaw[1])
    stand = jax.random.uniform(ks, (num_envs,)) < spec.stand_probability
    return jnp.where(stand[:, None], 0.0, jnp.stack([vx, vy, wz], axis=1))


def resample_commands(spec: CommandSpec, key: jax.Array, commands: jax.Array) -> jax.Array:
    redraw_key, draw_key = jax.random.split(key)
    num_envs = commands.shape[0]
    redraw = jax.random.uniform(redraw_key, (num_envs,)) < spec.resample_probability
    return jnp.where(redraw[:, None], draw_commands(spec, draw_key, num_envs), commands)


@dataclasses.dataclass(frozen=True)
class CurriculumSpec:
    success_xy_error: float  # largest mean xy velocity error of a success, as a share of v_max
    success_steps: int
    levels: int  # the difficulty changes by streak / levels
    max_command_velocity: float
    success_yaw_error: float | None = None
    max_yaw_velocity: float = 1.0
    averaging_episodes: int = 1000
    per_type: bool = False


def curriculum_spec(config: Any, command: CommandSpec) -> CurriculumSpec:
    term = config.curriculum.setup_terms.get("corridor")
    params = {} if term is None else (term.params or {})
    v_max = max(abs(value) for value in (*command.lin_vel_x, *command.lin_vel_y))
    w_max = max(abs(value) for value in command.ang_vel_yaw)
    yaw = params.get("velocity_success_yaw_error")
    return CurriculumSpec(success_xy_error=float(params.get("velocity_success_xy_error", 0.4)),
                          success_steps=int(params.get("velocity_success_steps", 500)), levels=int(params.get("velocity_levels", 100)),
                          max_command_velocity=float(v_max), success_yaw_error=None if yaw is None else float(yaw),
                          max_yaw_velocity=float(max(w_max, 1e-6)), averaging_episodes=int(params.get("averaging_episodes", 1000)),
                          per_type=bool(params.get("velocity_per_type_levels", False)))


def step_xy_error(commands: jax.Array, base_lin_vel_xy: jax.Array, max_command_velocity: float) -> jax.Array:
    """Return the mean over x and y of min(|command - velocity|, 2 v_max), with NaN as the cap."""
    cap = 2.0 * max_command_velocity
    error = jnp.minimum(jnp.abs(commands[:, :2] - base_lin_vel_xy), cap)
    return jnp.mean(jnp.nan_to_num(error, nan=cap, posinf=cap, neginf=cap), axis=1)


def step_yaw_error(commands: jax.Array, yaw_rate: jax.Array, max_yaw_velocity: float) -> jax.Array:
    cap = 2.0 * max_yaw_velocity
    error = jnp.minimum(jnp.abs(commands[:, 2] - yaw_rate), cap)
    return jnp.nan_to_num(error, nan=cap, posinf=cap, neginf=cap)


def accumulate(internal_state: Mapping[str, Any], commands: jax.Array, base_lin_vel_xy: jax.Array, max_command_velocity: float,
               yaw_rate: jax.Array | None = None, max_yaw_velocity: float = 1.0) -> Dict[str, jax.Array]:
    out = {XY_ERROR_KEY: internal_state[XY_ERROR_KEY] + step_xy_error(commands, base_lin_vel_xy, max_command_velocity),
           STEPS_KEY: internal_state[STEPS_KEY] + 1}
    if yaw_rate is not None:
        out[YAW_ERROR_KEY] = internal_state[YAW_ERROR_KEY] + step_yaw_error(commands, yaw_rate, max_yaw_velocity)
    return out


def episode_success(spec: CurriculumSpec, internal_state: Mapping[str, Any]) -> jax.Array:
    steps = internal_state[STEPS_KEY]
    count = jnp.maximum(steps, 1).astype(jnp.float32)
    success = (internal_state[XY_ERROR_KEY] / count / max(spec.max_command_velocity, 1e-6) <= spec.success_xy_error) & (steps >= spec.success_steps)
    if spec.success_yaw_error is not None:
        success = success & (internal_state[YAW_ERROR_KEY] / count / spec.max_yaw_velocity <= spec.success_yaw_error)
    return success


def curriculum_pre_reset(spec: CurriculumSpec, state: Any, done: jax.Array, internal_state: Mapping[str, Any]) -> Any:
    from forget_me_not.environments.jax import curriculum as curriculum_module  # noqa: PLC0415

    completed = done & (internal_state[STEPS_KEY] > 0)
    count = jnp.sum(completed)
    success = episode_success(spec, internal_state)
    levels = curriculum_module._streak(state.levels_in_a_row, success, ~success)
    levels = jnp.where(completed, levels, state.levels_in_a_row)
    difficulty = jnp.where(completed, jnp.clip(state.difficulty + levels / float(spec.levels), 0.0, 1.0), state.difficulty)
    weight = jnp.where(count > 0, jnp.minimum(count / spec.averaging_episodes, 1.0), 0.0)
    rate = curriculum_module._lerp(state.success_rate, curriculum_module._masked_mean(success.astype(jnp.float32), completed, count), weight)
    return state.replace(difficulty=difficulty, levels_in_a_row=levels, success_rate=rate, forward_success_rate=rate)


def type_levels_pre_reset(spec: CurriculumSpec, done: jax.Array, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    from forget_me_not.environments.jax import curriculum as curriculum_module  # noqa: PLC0415

    completed = done & (internal_state[STEPS_KEY] > 0)
    success = episode_success(spec, internal_state)
    played = internal_state[TERRAIN_TYPE_KEY].astype(jnp.int32)
    rows = jnp.arange(played.shape[0])
    levels, streaks = internal_state[TYPE_LEVELS_KEY], internal_state[TYPE_STREAK_KEY]
    streak = curriculum_module._streak(streaks[rows, played], success, ~success)
    level = jnp.clip(levels[rows, played] + streak / float(spec.levels), 0.0, 1.0)
    hit = completed[:, None] & (jnp.arange(len(TYPES))[None, :] == played[:, None])
    new_levels = jnp.where(hit, level[:, None], levels)
    new_streaks = jnp.where(hit, streak[:, None].astype(streaks.dtype), streaks)
    rates = []
    for index in range(len(TYPES)):
        mine = completed & (played == index)
        count = jnp.sum(mine)
        weight = jnp.where(count > 0, jnp.minimum(count / spec.averaging_episodes, 1.0), 0.0)
        rates.append(curriculum_module._lerp(internal_state[TYPE_SUCCESS_KEY][index],
                                             curriculum_module._masked_mean(success.astype(jnp.float32), mine, count), weight))
    return {TYPE_LEVELS_KEY: new_levels, TYPE_STREAK_KEY: new_streaks, TYPE_SUCCESS_KEY: jnp.stack(rates).astype(jnp.float32)}


def initial_type_state(num_envs: int) -> Dict[str, jax.Array]:
    return {TYPE_LEVELS_KEY: jnp.zeros((num_envs, len(TYPES)), dtype=jnp.float32),
            TYPE_STREAK_KEY: jnp.zeros((num_envs, len(TYPES)), dtype=jnp.int32),
            TYPE_SUCCESS_KEY: jnp.zeros((len(TYPES),), dtype=jnp.float32)}


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {TERRAIN_TYPE_KEY: jnp.zeros((num_envs,), dtype=jnp.int32), XY_ERROR_KEY: jnp.zeros((num_envs,)),
            STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32), YAW_ERROR_KEY: jnp.zeros((num_envs,))}


def field_params(cfg: Any) -> Dict[str, float]:
    config = dict(getattr(cfg, "terrain_config", None) or {})
    unknown = sorted(key for key in config if key.startswith(FIELD_PREFIX) and key[len(FIELD_PREFIX):] not in FIELD_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown velocity field parameters {unknown}; known: {sorted(FIELD_DEFAULTS)}")
    params = {key: float(config.get(FIELD_PREFIX + key, value)) for key, value in FIELD_DEFAULTS.items()}
    slots, steps, rings = int(params["slots"]), int(params["steps"]), int(params["gap_rings"])
    if min(slots, steps, rings) < 1 or params["slots"] != slots or params["steps"] != steps or params["gap_rings"] != rings:
        raise ValueError(f"velocity_slots, velocity_steps and velocity_gap_rings must be positive whole numbers: {params}")
    if 5 * steps > slots or 1 + 4 * rings > slots:
        raise ValueError(f"{slots} slots hold neither the valley's 5 x {steps} boxes or the gaps' 1 + 4 x {rings}")
    proportions = np.asarray([params[f"p_{name}"] for name in TYPES])
    if np.any(proportions < 0.0) or proportions.sum() <= 0.0:
        raise ValueError(f"velocity terrain proportions must be >= 0 with a positive sum: {dict(zip(TYPES, proportions))}")
    return params


@dataclasses.dataclass(frozen=True)
class VelocityTerrain:
    """Terrain of the velocity task: a floor and boxes that each episode arranges anew."""

    box_geom_ids: np.ndarray  # the floor first, then the boxes
    env_origin: np.ndarray
    params: Dict[str, float]
    proportions: np.ndarray

    @property
    def num_slots(self) -> int:
        return int(self.box_geom_ids.shape[0]) - 1

    @property
    def goal_position(self) -> np.ndarray:
        """Return the spawn, since the task has no goal."""
        return self.env_origin

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel) -> VelocityTerrain:
        cfg = config.terrain.terrain_term
        mesh_type = getattr(cfg.mesh_type, "value", cfg.mesh_type)
        if mesh_type != "boxes":
            raise NotImplementedError(f"terrain mesh_type {mesh_type!r}; the velocity field is boxes")
        params = field_params(cfg)
        env_width = float(max(1, int(cfg.terrain_width * cfg.scale_factor)))
        env_origin = np.array([0.5 + 0.5 * float(cfg.platform_size), 0.5 * env_width, 0.0], dtype=np.float32)
        names = [cfg.name] + [f"{cfg.name}_box_{index}" for index in range(1, 1 + int(params["slots"]))]
        geom_ids = []
        for name in names:
            geom_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id == -1:
                raise ValueError(f"velocity field geom '{name}' not found in the model")
            geom_ids.append(geom_id)
        proportions = np.asarray([params[f"p_{name}"] for name in TYPES], dtype=np.float64)
        return cls(box_geom_ids=np.asarray(geom_ids), env_origin=env_origin, params=params,
                   proportions=(proportions / proportions.sum()).astype(np.float32))

    def generate(self, difficulty: jax.Array, key: jax.Array, forced_type: jax.Array | None = None,
                 type_levels: jax.Array | None = None) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Return (positions, half_sizes, terrain_type), the first two as [N, 1 + slots, 3]."""
        p = self.params
        num_envs = difficulty.shape[0]
        slots = self.num_slots
        keys = jax.random.split(key, 6)
        terrain_type = jax.random.choice(keys[0], len(TYPES), (num_envs,), p=jnp.asarray(self.proportions)).astype(jnp.int32)
        if forced_type is not None:
            terrain_type = jnp.where(forced_type >= 0, forced_type, terrain_type).astype(jnp.int32)
        level = jnp.clip(difficulty if type_levels is None else type_level(type_levels, terrain_type), 0.0, 1.0)

        parked_pos = jnp.broadcast_to(jnp.asarray([0.0, 0.0, PARK_Z]), (num_envs, slots, 3))
        parked_half = jnp.full((num_envs, slots, 3), PARK_HALF)
        layouts = [
            (parked_pos, parked_half),
            self._blocks(level, keys[1], parked_pos, parked_half),
            self._valley(level, keys[2], parked_pos, parked_half),
            self._pit(level, keys[3], parked_pos, parked_half),
            self._gaps(level, keys[4], parked_pos, parked_half),
        ]
        positions, half_sizes = parked_pos, parked_half
        for index, (pos, half) in enumerate(layouts):
            chosen = (terrain_type == index)[:, None, None]
            positions = jnp.where(chosen, pos, positions)
            half_sizes = jnp.where(chosen, half, half_sizes)

        origin = jnp.asarray(self.env_origin)
        floor_pos = jnp.broadcast_to(origin + jnp.asarray([0.0, 0.0, -terrain_module.FLOOR_HALF_THICKNESS]), (num_envs, 1, 3))
        floor_half = jnp.broadcast_to(jnp.asarray([p["floor_half"], p["floor_half"], terrain_module.FLOOR_HALF_THICKNESS]), (num_envs, 1, 3))
        positions = jnp.concatenate([floor_pos, positions + origin.at[2].set(0.0)], axis=1)
        half_sizes = jnp.concatenate([floor_half, half_sizes], axis=1)
        return positions.astype(jnp.float32), half_sizes.astype(jnp.float32), terrain_type

    def _blocks(self, level, key, parked_pos, parked_half):
        p = self.params
        num_envs, slots = parked_pos.shape[:2]
        k_radius, k_angle, k_half, k_height = jax.random.split(key, 4)
        radius = jax.random.uniform(k_radius, (num_envs, slots), minval=p["block_radius_min"], maxval=p["block_radius_max"])
        angle = jax.random.uniform(k_angle, (num_envs, slots), minval=-math.pi, maxval=math.pi)
        half_xy = jax.random.uniform(k_half, (num_envs, slots, 2), minval=p["block_half_min"], maxval=p["block_half_max"])
        # Move each block outward until its near face is SPAWN_CLEARANCE away from the spawn
        cos, sin = jnp.abs(jnp.cos(angle)), jnp.abs(jnp.sin(angle))
        dominant, dominant_half = jnp.maximum(cos, sin), jnp.where(cos >= sin, half_xy[..., 0], half_xy[..., 1])
        radius = jnp.maximum(radius, (SPAWN_CLEARANCE + dominant_half) / dominant)
        top_max = p["block_height_min"] + (p["block_height_max"] - p["block_height_min"]) * level[:, None]
        top = p["block_height_min"] + (top_max - p["block_height_min"]) * jax.random.uniform(k_height, (num_envs, slots))
        half_z = jnp.maximum(0.5 * top, MIN_HALF_Z)
        pos = jnp.stack([radius * jnp.cos(angle), radius * jnp.sin(angle), top - half_z], axis=-1)
        half = jnp.concatenate([half_xy, half_z[..., None]], axis=-1)
        return pos, half

    def _flight(self, level, key):
        """Return the riser, tread, plateau and landing of the stairs. Shape [N] each."""
        p = self.params
        num_envs = level.shape[0]
        k_riser, k_tread, k_plateau, k_landing = jax.random.split(key, 4)
        riser = p["riser_min"] + (p["riser_max"] - p["riser_min"]) * level * jax.random.uniform(k_riser, (num_envs,), minval=0.5, maxval=1.0)
        tread = jax.random.uniform(k_tread, (num_envs,), minval=p["tread_min"], maxval=p["tread_max"])
        plateau = jax.random.uniform(k_plateau, (num_envs,), minval=p["plateau_min"], maxval=p["plateau_max"])
        landing = jax.random.uniform(k_landing, (num_envs,), minval=p["landing_min"], maxval=p["landing_max"])
        return riser, tread, plateau, landing

    def _valley(self, level, key, parked_pos, parked_half):
        steps = int(self.params["steps"])
        riser, tread, plateau, landing = self._flight(level, key)
        top = steps * riser
        index = jnp.arange(steps, dtype=jnp.float32)
        # Stairs down: stacked squares with the spawn plateau on top
        stack_half = plateau[:, None] + index[None, :] * tread[:, None]
        stack_top = top[:, None] - index[None, :] * riser[:, None]
        stack_pos, stack_half3 = _squares(stack_half, stack_top)
        # Stairs up from the landing: rings, and the last ring reaches the edge of the floor
        start = plateau + (steps - 1) * tread + landing
        inner = start[:, None] + index[None, :] * tread[:, None]
        outer = jnp.where(index[None, :] == steps - 1, self.params["floor_half"], inner + tread[:, None])
        ring_pos, ring_half = _rings(inner, outer, (index[None, :] + 1.0) * riser[:, None])
        return _fill(parked_pos, parked_half, [(stack_pos, stack_half3), (ring_pos, ring_half)])

    def _pit(self, level, key, parked_pos, parked_half):
        steps = int(self.params["steps"])
        riser, tread, plateau, landing = self._flight(level, key)
        index = jnp.arange(steps, dtype=jnp.float32)
        inner = (plateau + landing)[:, None] + index[None, :] * tread[:, None]
        outer = jnp.where(index[None, :] == steps - 1, self.params["floor_half"], inner + tread[:, None])
        ring_pos, ring_half = _rings(inner, outer, (index[None, :] + 1.0) * riser[:, None])
        return _fill(parked_pos, parked_half, [(ring_pos, ring_half)])

    def _gaps(self, level, key, parked_pos, parked_half):
        p = self.params
        rings = int(p["gap_rings"])
        num_envs = level.shape[0]
        k_gap, k_width, k_plateau = jax.random.split(key, 3)
        gap = p["gap_min"] + (p["gap_max"] - p["gap_min"]) * level * jax.random.uniform(k_gap, (num_envs,), minval=0.5, maxval=1.0)
        width = jax.random.uniform(k_width, (num_envs, rings), minval=p["gap_ring_min"], maxval=p["gap_ring_max"])
        plateau = jax.random.uniform(k_plateau, (num_envs,), minval=p["plateau_min"], maxval=p["plateau_max"])
        depth = jnp.full((num_envs,), p["gap_depth"])
        centre_pos, centre_half = _squares(plateau[:, None], depth[:, None])
        # Ring j starts one gap past the outer edge of ring j - 1
        before = jnp.cumsum(width, axis=1) - width
        inner = plateau[:, None] + (jnp.arange(rings, dtype=jnp.float32)[None, :] + 1.0) * gap[:, None] + before
        outer = jnp.where(jnp.arange(rings)[None, :] == rings - 1, p["floor_half"], inner + width)
        ring_pos, ring_half = _rings(inner, outer, jnp.broadcast_to(depth[:, None], (num_envs, rings)))
        return _fill(parked_pos, parked_half, [(centre_pos, centre_half), (ring_pos, ring_half)])

    def write_model(self, mjx_model: Any, box_positions: jax.Array, box_half_sizes: jax.Array) -> Any:
        return terrain_module.write_box_model(mjx_model, self.box_geom_ids, box_positions, box_half_sizes)

    def write_geom_xpos(self, data: Any, box_positions: jax.Array) -> Any:
        return terrain_module.write_box_geom_xpos(data, self.box_geom_ids, box_positions)

    def read_boxes(self, mjx_model: Any, num_envs: int) -> Tuple[jax.Array, jax.Array]:
        return terrain_module.read_box_model(mjx_model, self.box_geom_ids, num_envs)

    def height_query(self, mjx_model: Any, num_envs: int) -> terrain_module.TerrainHeightFn:
        return terrain_module.height_query(*self.read_boxes(mjx_model, num_envs))


def _squares(half: jax.Array, top: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return positions and half sizes [N, K, 3] of centred squares from half and top [N, K]."""
    half_z = jnp.maximum(0.5 * top, MIN_HALF_Z)
    zeros = jnp.zeros_like(half)
    return jnp.stack([zeros, zeros, top - half_z], axis=-1), jnp.stack([half, half, half_z], axis=-1)


def _rings(inner: jax.Array, outer: jax.Array, top: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return square rings between inner and outer [N, K], four boxes per ring. Shape [N, 4K, 3]."""
    mid = 0.5 * (inner + outer)
    band = 0.5 * (outer - inner)
    half_z = jnp.maximum(0.5 * top, MIN_HALF_Z)
    z = top - half_z
    zeros = jnp.zeros_like(mid)
    pos = jnp.stack([
        jnp.stack([zeros, mid, z], axis=-1), jnp.stack([zeros, -mid, z], axis=-1),
        jnp.stack([mid, zeros, z], axis=-1), jnp.stack([-mid, zeros, z], axis=-1)], axis=2)
    half = jnp.stack([
        jnp.stack([outer, band, half_z], axis=-1), jnp.stack([outer, band, half_z], axis=-1),
        jnp.stack([band, inner, half_z], axis=-1), jnp.stack([band, inner, half_z], axis=-1)], axis=2)
    num_envs, rings = inner.shape
    return pos.reshape(num_envs, 4 * rings, 3), half.reshape(num_envs, 4 * rings, 3)


def _fill(parked_pos, parked_half, parts):
    """Write parts, (pos, half) pairs of [N, k, 3], into the first unused boxes in order."""
    pos = jnp.concatenate([part[0] for part in parts], axis=1)
    half = jnp.concatenate([part[1] for part in parts], axis=1)
    used = pos.shape[1]
    return parked_pos.at[:, :used].set(pos), parked_half.at[:, :used].set(half)


@dataclasses.dataclass(frozen=True)
class VelocitySpec:
    command: CommandSpec
    curriculum: CurriculumSpec


def velocity_spec(config: Any) -> VelocitySpec:
    command = command_spec(config)
    return VelocitySpec(command=command, curriculum=curriculum_spec(config, command))


def spawn_quaternion_wxyz(yaw: jax.Array, init_quat_wxyz: jax.Array) -> jax.Array:
    half = 0.5 * yaw
    turn = jnp.stack([jnp.cos(half), jnp.zeros_like(half), jnp.zeros_like(half), jnp.sin(half)], axis=-1)
    b = jnp.broadcast_to(init_quat_wxyz, turn.shape)
    aw, ax, ay, az = turn[:, 0], turn[:, 1], turn[:, 2], turn[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def type_level(type_levels: jax.Array, terrain_type: jax.Array) -> jax.Array:
    return jnp.take_along_axis(type_levels, terrain_type.astype(jnp.int32)[:, None], axis=1)[:, 0]


def log_terms(internal_state: Mapping[str, Any], difficulty: jax.Array, commands: jax.Array, base_lin_vel_xy: jax.Array | None = None,
              yaw_rate: jax.Array | None = None) -> Dict[str, jax.Array]:
    terrain_type = internal_state[TERRAIN_TYPE_KEY]
    terms: Dict[str, jax.Array] = {}
    for index, name in enumerate(TYPES):
        on = (terrain_type == index).astype(jnp.float32)
        count = jnp.sum(on)
        terms[f"velocity_share_{name}"] = jnp.mean(on)
        terms[f"velocity_level_{name}"] = jnp.sum(on * difficulty) / jnp.maximum(count, 1.0)
    speed = jnp.sqrt(jnp.sum(commands[:, :2] * commands[:, :2], axis=1))
    terms["velocity_command_speed"] = jnp.mean(speed)
    terms["velocity_command_stand"] = jnp.mean(((speed < 1e-6) & (jnp.abs(commands[:, 2]) < 1e-6)).astype(jnp.float32))
    if base_lin_vel_xy is not None:
        error = commands[:, :2] - base_lin_vel_xy
        terms["velocity_xy_error"] = jnp.mean(jnp.sqrt(jnp.sum(error * error, axis=1)))
    if yaw_rate is not None:
        terms["velocity_yaw_error"] = jnp.mean(jnp.abs(commands[:, 2] - yaw_rate))
    if TYPE_LEVELS_KEY in internal_state:
        for index, name in enumerate(TYPES):
            terms[f"velocity_type_level_{name}"] = jnp.mean(internal_state[TYPE_LEVELS_KEY][:, index])
            terms[f"velocity_type_success_{name}"] = internal_state[TYPE_SUCCESS_KEY][index]
    return terms
