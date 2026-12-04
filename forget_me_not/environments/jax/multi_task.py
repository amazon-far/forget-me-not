"""Stepping stones with box and without box in one environment, drawn anew at every episode."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

# Params of the command term locomotion_command
PROBABILITY_PARAM = "mt_box_probability"
BACKWARD_PARAM = "mt_backward_start_probability"
NOBOX_EPISODE_PARAM = "mt_nobox_episode_s"
SPLIT_PARAM = "mt_split_curricula"
PARAMS = (PROBABILITY_PARAM, BACKWARD_PARAM, NOBOX_EPISODE_PARAM, SPLIT_PARAM)

BOX_KEY = "mt_box"  # [num_envs], True in an episode with the box
SCALE_KEY = "mt_box_scale"
# Reward terms with this tag count only in an episode with the box
TAG = "mt_box_only"
# These observation terms are zero in an episode without the box
BOX_OBS_TERMS = ("pk_box_b", "pk_target_b", "pk_task", "pk_pads_b", "pk_told_once")
FLAG_TERM = "mt_task_flag"
FLAG_WIDTH = 1
SHARE_KEY = "task_box_share"
BOX_HOME_KEY = "task_box_home_rate"
NOBOX_HOME_KEY = "task_nobox_home_rate"
RATE_KEYS = (SHARE_KEY, BOX_HOME_KEY, NOBOX_HOME_KEY)

FOLD = 43
# In an episode without the box, the box is parked far behind home and under the floor (m)
PARK_BACK = 50.0
PARK_DEPTH = 100.0


@dataclasses.dataclass(frozen=True)
class MultiTaskSpec:
    box_probability: float
    backward_probability: float
    nobox_max_steps: int | None
    split_curricula: bool = False


def spec_from_params(params: Mapping[str, Any], dt: float) -> MultiTaskSpec | None:
    if params.get(PROBABILITY_PARAM) is None:
        extra = [key for key in PARAMS if params.get(key) is not None]
        if extra:
            raise ValueError(f"{extra} need {PROBABILITY_PARAM}")
        return None
    probability = float(params[PROBABILITY_PARAM])
    backward = float(params.get(BACKWARD_PARAM, 0.0) or 0.0)
    for name, value in ((PROBABILITY_PARAM, probability), (BACKWARD_PARAM, backward)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} is a probability in [0, 1], got {value}")
    seconds = params.get(NOBOX_EPISODE_PARAM)
    steps = None if seconds is None else int(math.ceil(float(seconds) / float(dt)))
    if steps is not None and steps <= 0:
        raise ValueError(f"{NOBOX_EPISODE_PARAM} must be > 0, got {seconds}")
    return MultiTaskSpec(box_probability=probability, backward_probability=backward, nobox_max_steps=steps,
                         split_curricula=bool(params.get(SPLIT_PARAM, False)))


def multi_task_spec(config: Any, dt: float) -> MultiTaskSpec | None:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    return spec_from_params(dict((term.params or {}) if term is not None else {}), dt)


def draw(spec: MultiTaskSpec, key: jax.Array, num_envs: int) -> jax.Array:
    return jax.random.uniform(key, (num_envs,)) < spec.box_probability


def initial_state(spec: MultiTaskSpec, num_envs: int) -> Dict[str, jax.Array]:
    return {BOX_KEY: jnp.ones((num_envs,), dtype=bool), SCALE_KEY: jnp.ones((num_envs,), dtype=jnp.float32),
            SHARE_KEY: jnp.asarray(spec.box_probability, dtype=jnp.float32), BOX_HOME_KEY: jnp.zeros((), dtype=jnp.float32),
            NOBOX_HOME_KEY: jnp.zeros((), dtype=jnp.float32)}


def flag_entries(box: jax.Array) -> Dict[str, jax.Array]:
    return {BOX_KEY: box, SCALE_KEY: box.astype(jnp.float32)}


def flag_observation(internal_state: Mapping[str, Any]) -> jax.Array:
    """Return 1 in an episode with the box and 0 without it. Shape [num_envs, 1]."""
    if BOX_KEY not in internal_state:
        raise ValueError(f"{FLAG_TERM} needs the multi-task draw ({PROBABILITY_PARAM} in the goal command's params)")
    return internal_state[BOX_KEY].astype(jnp.float32)[:, None]


def park_position(home: jax.Array, heading: jax.Array) -> jax.Array:
    back = jnp.stack([jnp.cos(heading), jnp.sin(heading)], axis=-1) * PARK_BACK
    return jnp.concatenate([home[:, :2] - back, (home[:, 2] - PARK_DEPTH)[:, None]], axis=-1)


def pin_parked(data: Any, internal_state: Mapping[str, Any], box_qpos: int, box_qvel: int) -> Any:
    box = internal_state[BOX_KEY]
    park = internal_state[PARK_KEY]
    qpos = data.qpos
    pose = jnp.concatenate([park, jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=qpos.dtype), (qpos.shape[0], 4))], axis=-1)
    qpos = qpos.at[:, box_qpos : box_qpos + 7].set(jnp.where(box[:, None], qpos[:, box_qpos : box_qpos + 7], pose))
    qvel = data.qvel.at[:, box_qvel : box_qvel + 6].set(jnp.where(box[:, None], data.qvel[:, box_qvel : box_qvel + 6], 0.0))
    return data.replace(qpos=qpos, qvel=qvel)


PARK_KEY = "mt_park"


def _ema(current: jax.Array, values: jax.Array, mask: jax.Array, averaging_episodes: int) -> jax.Array:
    count = jnp.sum(mask)
    mean = jnp.sum(jnp.where(mask, values.astype(jnp.float32), 0.0)) / jnp.maximum(count, 1).astype(jnp.float32)
    weight = jnp.where(count > 0, jnp.minimum(count / averaging_episodes, 1.0), 0.0)
    return current + weight * (mean - current)


def update_rates(internal_state: Mapping[str, Any], done: jax.Array, episode_length: jax.Array, command_phase: jax.Array,
                 home_spawn: jax.Array, averaging_episodes: int) -> Dict[str, jax.Array]:
    """Update the running means of the box share and of each task's success rate."""
    box = internal_state[BOX_KEY]
    ended = done & (episode_length > 0)
    success = command_phase == 3
    return {SHARE_KEY: _ema(internal_state[SHARE_KEY], box, ended, averaging_episodes),
            BOX_HOME_KEY: _ema(internal_state[BOX_HOME_KEY], success, ended & box & home_spawn, averaging_episodes),
            NOBOX_HOME_KEY: _ema(internal_state[NOBOX_HOME_KEY], success, ended & ~box & home_spawn, averaging_episodes)}


def with_task(config: Any, task: str) -> Any:
    """Return the config with every episode in one task, "box" or "nobox"."""
    if task not in ("box", "nobox"):
        raise ValueError(f"with_task: task {task!r} is 'box' or 'nobox'")
    term = config.command.setup_terms["locomotion_command"]
    params = dict(term.params or {})
    if params.get(PROBABILITY_PARAM) is None:
        raise ValueError(f"with_task: the config has no {PROBABILITY_PARAM} (not a two-task config)")
    params[PROBABILITY_PARAM] = 1.0 if task == "box" else 0.0
    setup_terms = {**config.command.setup_terms, "locomotion_command": dataclasses.replace(term, params=params)}
    return dataclasses.replace(config, command=dataclasses.replace(config.command, setup_terms=setup_terms))


def log_terms(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    terms = {key: internal_state[key] for key in RATE_KEYS}
    terms["task_box_worlds"] = jnp.mean(internal_state[BOX_KEY].astype(jnp.float32))
    return terms


# With split curricula each environment stores one set of curriculum values per task.
# An episode reads and updates the set of its own task.
SPLIT_KEYS = ("difficulty", "levels_in_a_row", "penalty_scale", "penalty_levels_in_a_row", "penalty_scale_walk",
              "penalty_walk_levels_in_a_row")
SPLIT_LOG_KEYS = ("difficulty", "penalty_scale", "penalty_scale_walk")


def bank_key(task: str, key: str) -> str:
    return f"mt2_{task}_{key}"


def split_keys(internal_state: Mapping[str, Any]) -> tuple:
    return tuple(key for key in SPLIT_KEYS if key in internal_state)


def initial_banks(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {bank_key(task, key): internal_state[key] for task in ("box", "nobox") for key in split_keys(internal_state)}


def bank_update(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    box = internal_state[BOX_KEY]
    out = {}
    for key in split_keys(internal_state):
        value = internal_state[key]
        out[bank_key("box", key)] = jnp.where(box, value, internal_state[bank_key("box", key)])
        out[bank_key("nobox", key)] = jnp.where(box, internal_state[bank_key("nobox", key)], value)
    return out


def activate(internal_state: Mapping[str, Any], box: jax.Array) -> Dict[str, jax.Array]:
    return {key: jnp.where(box, internal_state[bank_key("box", key)], internal_state[bank_key("nobox", key)])
            for key in split_keys(internal_state)}


def split_log_terms(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {bank_key(task, key): jnp.mean(internal_state[bank_key(task, key)].astype(jnp.float32))
            for task in ("box", "nobox") for key in SPLIT_LOG_KEYS if bank_key(task, key) in internal_state}
