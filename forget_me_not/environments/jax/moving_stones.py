from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax.terrain import FIRST_STONE, _per_world

# State keys, each of shape [num_envs, num_stones] except the clock
CENTRE_KEY = "moving_stone_centre"
AMPLITUDE_KEY = "moving_stone_amplitude"
OMEGA_KEY = "moving_stone_omega"
PHASE_KEY = "moving_stone_phase"
CLOCK_KEY = "moving_stone_clock"  # [num_envs], time steps since the reset
STATE_KEYS = (CENTRE_KEY, AMPLITUDE_KEY, OMEGA_KEY, PHASE_KEY, CLOCK_KEY)

# Stone columns that the observation moving_stone_near reports, relative to the nearest column
NEAR_WINDOW = (-2, -1, 0, 1, 2)
NEAR_AHEAD_SECONDS = 1.0
# Per column: offset now, velocity, offset ahead, moving flag
NEAR_PER_COLUMN = 4
NEAR_WIDTH = len(NEAR_WINDOW) * NEAR_PER_COLUMN


def is_moving(config: Any) -> bool:
    return bool(getattr(config.terrain.terrain_term, "corridor_moving_stones", False))


@dataclasses.dataclass(frozen=True)
class MovingStones:
    """Stepping stones that swing sideways with a sine motion."""

    stone_geom_ids: np.ndarray
    qpos_addrs: np.ndarray
    dof_addrs: np.ndarray
    stone_rows: int
    amplitude: float  # m, at curriculum difficulty 0
    count_range: Tuple[int, int]
    count_fixed: int | None
    speed_range: Tuple[float, float]
    speed_range_top: Tuple[float, float]
    target_difficulty: float
    redraw_at_turn: bool
    dt: float
    sim_dt: float
    decimation: int
    amplitude_top: float | None = None  # m, at curriculum difficulty 1, None = constant

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel, terrain: Any, dt: float, sim_dt: float,
                    decimation: int) -> MovingStones | None:
        from holosoma.simulator.mujoco.scene_manager import moving_stone_joint_name

        if not is_moving(config):
            return None
        cfg = config.terrain.terrain_term
        corridor = terrain.corridor if type(terrain).__name__ == "ArenaTerrain" else terrain
        if type(corridor).__name__ != "CorridorTerrain":
            raise NotImplementedError(f"moving stones are the corridor's and the arena's feature, not {type(terrain).__name__}'s")
        if int(corridor.stone_rows) != 1:
            raise NotImplementedError("moving stones need a single-row corridor (corridor_stone_rows: 1)")
        geom_ids = np.asarray(corridor.box_geom_ids[FIRST_STONE:], dtype=np.int64)
        if not np.array_equal(geom_ids, np.asarray(terrain.box_geom_ids[FIRST_STONE : FIRST_STONE + corridor.num_stones])):
            raise ValueError("moving stones: the terrain's first boxes are not its corridor's (the stones must follow the floor "
                             "and the two platforms)")
        qpos, dofs = [], []
        for geom in geom_ids:
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, int(geom))
            joint = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, moving_stone_joint_name(name))
            if joint == -1:
                raise ValueError(f"moving stones: stone '{name}' has no slide joint - the scene was built without corridor_moving_stones")
            if int(mj_model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_SLIDE) or not np.allclose(mj_model.jnt_axis[joint], (0.0, 1.0, 0.0)):
                raise ValueError(f"moving stones: joint of '{name}' is not a slide along world y")
            body = int(mj_model.geom_bodyid[geom])
            if int(mj_model.jnt_bodyid[joint]) != body or int(mj_model.body_parentid[body]) != 0:
                raise ValueError(f"moving stones: '{name}' must hang from its own body, a child of the world")
            if not (np.allclose(mj_model.body_pos[body], 0.0) and np.allclose(mj_model.body_quat[body], (1.0, 0.0, 0.0, 0.0))):
                raise ValueError(f"moving stones: the body of '{name}' must sit at the origin unrotated, so geom_pos is the world place")
            qpos.append(int(mj_model.jnt_qposadr[joint]))
            dofs.append(int(mj_model.jnt_dofadr[joint]))
        count_range = tuple(int(v) for v in cfg.corridor_moving_count_range)
        if len(count_range) != 2 or not 0 <= count_range[0] <= count_range[1]:
            raise ValueError(f"corridor_moving_count_range must be [low, high] with 0 <= low <= high, got {count_range}")
        speeds = tuple(float(v) for v in cfg.corridor_moving_speed_range)
        speeds_top = tuple(float(v) for v in cfg.corridor_moving_speed_range_top)
        for name, pair in (("corridor_moving_speed_range", speeds), ("corridor_moving_speed_range_top", speeds_top)):
            if len(pair) != 2 or not 0.0 <= pair[0] <= pair[1]:
                raise ValueError(f"{name} must be [low, high] with 0 <= low <= high, got {pair}")
        amplitude = float(cfg.corridor_moving_amplitude)
        amplitude_top = getattr(cfg, "corridor_moving_amplitude_top", None)
        amplitude_top = None if amplitude_top is None else float(amplitude_top)
        if amplitude_top is None and amplitude <= 0.0:
            raise ValueError(f"corridor_moving_amplitude must be positive, got {amplitude} (0 needs corridor_moving_amplitude_top)")
        if amplitude_top is not None and not (amplitude >= 0.0 and amplitude_top >= 0.0):
            raise ValueError(f"corridor_moving_amplitude and corridor_moving_amplitude_top must be >= 0, got {amplitude} and {amplitude_top}")
        return cls(
            stone_geom_ids=geom_ids,
            qpos_addrs=np.asarray(qpos, dtype=np.int64),
            dof_addrs=np.asarray(dofs, dtype=np.int64),
            stone_rows=1,
            amplitude=amplitude,
            count_range=count_range,
            count_fixed=None if cfg.corridor_moving_count is None else int(cfg.corridor_moving_count),
            speed_range=speeds,
            speed_range_top=speeds_top,
            target_difficulty=float(cfg.corridor_target_difficulty),
            redraw_at_turn=bool(getattr(cfg, "corridor_moving_redraw_at_turn", False)),
            dt=float(dt),
            sim_dt=float(sim_dt),
            decimation=int(decimation),
            amplitude_top=amplitude_top,
        )

    @property
    def num_stones(self) -> int:
        return int(self.stone_geom_ids.shape[0])

    def count(self, geometry: jax.Array, column_count: jax.Array) -> jax.Array:
        """Return the number of moving stones. geometry is the scaled curriculum difficulty."""
        if self.count_fixed is not None:
            wanted = jnp.full(geometry.shape, self.count_fixed, dtype=jnp.int32)
        else:
            low, high = self.count_range
            wanted = low + jnp.floor((high - low) * jnp.clip(geometry, 0.0, 1.0)).astype(jnp.int32)
        return jnp.clip(wanted, 0, column_count)

    def speed_bounds(self, geometry: jax.Array) -> Tuple[jax.Array, jax.Array]:
        d = jnp.clip(geometry, 0.0, 1.0)
        low = self.speed_range[0] + (self.speed_range_top[0] - self.speed_range[0]) * d
        high = self.speed_range[1] + (self.speed_range_top[1] - self.speed_range[1]) * d
        return low, high

    def amplitude_at(self, geometry: jax.Array) -> jax.Array:
        if self.amplitude_top is None:
            return jnp.full(geometry.shape, self.amplitude, dtype=jnp.float32)
        d = jnp.clip(geometry, 0.0, 1.0)
        return self.amplitude + (self.amplitude_top - self.amplitude) * d

    def draw(self, key: jax.Array, difficulty: jax.Array, column_count: jax.Array, centre: jax.Array,
             episode_moves: jax.Array | None = None) -> Dict[str, jax.Array]:
        """Draw the motion of the stones. Where episode_moves is False, all stones stay still."""
        num_envs = centre.shape[0]
        pick_key, speed_key, phase_key = jax.random.split(key, 3)
        geometry = difficulty * self.target_difficulty
        count = self.count(geometry, column_count)
        used = jnp.arange(self.num_stones)[None, :] < column_count[:, None]
        # Pick count of the used columns at random, by the rank of a random score
        score = jnp.where(used, jax.random.uniform(pick_key, (num_envs, self.num_stones)), 2.0)
        rank = jnp.argsort(jnp.argsort(score, axis=1), axis=1)
        moving = used & (rank < count[:, None])
        low, high = self.speed_bounds(geometry)
        speed = low[:, None] + (high - low)[:, None] * jax.random.uniform(speed_key, (num_envs, self.num_stones))
        if self.amplitude_top is None:
            amplitude = jnp.where(moving, self.amplitude, 0.0)
            omega = jnp.where(moving, speed / self.amplitude, 0.0)
        else:
            # A stone with amplitude 0 stays still. The inner where avoids a division by zero.
            level_amplitude = self.amplitude_at(geometry)[:, None]
            swings = moving & (level_amplitude > 0.0)
            amplitude = jnp.where(swings, level_amplitude, 0.0)
            omega = jnp.where(swings, speed / jnp.where(swings, level_amplitude, 1.0), 0.0)
        if episode_moves is not None:
            amplitude = jnp.where(episode_moves[:, None], amplitude, 0.0)
            omega = jnp.where(episode_moves[:, None], omega, 0.0)
        phase = 2.0 * jnp.pi * jax.random.uniform(phase_key, (num_envs, self.num_stones))
        return {
            CENTRE_KEY: centre.astype(jnp.float32),
            AMPLITUDE_KEY: amplitude.astype(jnp.float32),
            OMEGA_KEY: omega.astype(jnp.float32),
            PHASE_KEY: phase.astype(jnp.float32),
            CLOCK_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        }

    def initial_state(self, num_envs: int) -> Dict[str, jax.Array]:
        zeros = jnp.zeros((num_envs, self.num_stones), dtype=jnp.float32)
        return {CENTRE_KEY: zeros, AMPLITUDE_KEY: zeros, OMEGA_KEY: zeros, PHASE_KEY: zeros,
                CLOCK_KEY: jnp.zeros((num_envs,), dtype=jnp.int32)}

    @staticmethod
    def offset(state: Dict[str, jax.Array], t: jax.Array) -> jax.Array:
        return state[AMPLITUDE_KEY] * jnp.sin(state[OMEGA_KEY] * t[:, None] + state[PHASE_KEY])

    @staticmethod
    def velocity(state: Dict[str, jax.Array], t: jax.Array) -> jax.Array:
        return state[AMPLITUDE_KEY] * state[OMEGA_KEY] * jnp.cos(state[OMEGA_KEY] * t[:, None] + state[PHASE_KEY])

    def time(self, state: Dict[str, jax.Array]) -> jax.Array:
        return state[CLOCK_KEY].astype(jnp.float32) * self.dt

    def places(self, state: Dict[str, jax.Array]) -> jax.Array:
        return state[CENTRE_KEY] + self.offset(state, self.time(state))

    def swing(self, state: Dict[str, jax.Array]) -> jax.Array:
        t = self.time(state)
        return jnp.stack((self.offset(state, t), self.velocity(state, t)), axis=-1)

    def drive(self, data: Any, state: Dict[str, jax.Array], substep: int) -> Any:
        """Set each stone's joint velocity to its value at the middle of the physics substep."""
        t = (state[CLOCK_KEY].astype(jnp.float32) * self.decimation + (substep + 0.5)) * self.sim_dt
        return data.replace(qvel=data.qvel.at[:, self.dof_addrs].set(self.velocity(state, t)))

    def place(self, mjx_model: Any, data: Any, state: Dict[str, jax.Array]) -> Tuple[Any, Any]:
        """Move each stone's geom to its current position and set its joint position back to 0."""
        num_envs = state[CLOCK_KEY].shape[0]
        t = self.time(state)
        y = state[CENTRE_KEY] + self.offset(state, t)
        geom_pos = _per_world(mjx_model.geom_pos, num_envs).at[:, self.stone_geom_ids, 1].set(y)
        mjx_model = mjx_model.tree_replace({"geom_pos": geom_pos})
        data = data.replace(
            geom_xpos=data.geom_xpos.at[:, self.stone_geom_ids, 1].set(y),
            qpos=data.qpos.at[:, self.qpos_addrs].set(0.0),
            qvel=data.qvel.at[:, self.dof_addrs].set(self.velocity(state, t)),
        )
        return mjx_model, data

    def redraw_phases(self, state: Dict[str, jax.Array], key: jax.Array, turned: jax.Array) -> Dict[str, jax.Array]:
        fresh = 2.0 * jnp.pi * jax.random.uniform(key, state[PHASE_KEY].shape)
        return {**state, PHASE_KEY: jnp.where(turned[:, None], fresh, state[PHASE_KEY])}

    def near(self, state: Dict[str, jax.Array], stone_x: jax.Array, column_count: jax.Array, root_x: jax.Array) -> jax.Array:
        t = self.time(state)
        stones = stone_x.shape[1]
        used = jnp.arange(stones)[None, :] < column_count[:, None]
        nearest = jnp.argmin(jnp.where(used, jnp.abs(stone_x - root_x[:, None]), jnp.inf), axis=1)
        index = nearest[:, None] + jnp.asarray(NEAR_WINDOW, dtype=nearest.dtype)[None, :]
        valid = (index >= 0) & (index < column_count[:, None])
        speed_scale = max(float(self.speed_range_top[1]), float(self.speed_range[1]), 1e-6)
        amplitude = max(float(self.amplitude), float(getattr(self, "amplitude_top", None) or 0.0)) or 1.0
        columns = jnp.stack((self.offset(state, t) / amplitude, self.velocity(state, t) / speed_scale,
                             self.offset(state, t + NEAR_AHEAD_SECONDS) / amplitude,
                             (state[AMPLITUDE_KEY] > 0.0).astype(jnp.float32)), axis=-1)
        gathered = jnp.take_along_axis(columns, jnp.clip(index, 0, stones - 1)[:, :, None], axis=1)
        return jnp.where(valid[:, :, None], gathered, 0.0).astype(jnp.float32)

    def stone_x(self, mjx_model: Any, num_envs: int) -> jax.Array:
        return _per_world(mjx_model.geom_pos, num_envs)[:, self.stone_geom_ids, 0]

    def path_columns(self, mjx_model: Any, state: Dict[str, jax.Array], num_envs: int) -> jax.Array:
        """Return (x, y) of the stone columns at their swing centres."""
        x = _per_world(mjx_model.geom_pos, num_envs)[:, self.stone_geom_ids, 0]
        return jnp.stack((x, state[CENTRE_KEY]), axis=-1)

    @staticmethod
    def from_internal_state(internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        return {key: internal_state[key] for key in STATE_KEYS}


def blind_centre_rate(amplitude: float, half_width: float, foot_half_width: float = 0.04) -> float:
    """Return the probability that a moving stone is under a foot placed on its centre line."""
    usable = half_width - foot_half_width
    if usable >= amplitude:
        return 1.0
    if usable <= 0.0:
        return 0.0
    return 2.0 / math.pi * math.asin(usable / amplitude)
