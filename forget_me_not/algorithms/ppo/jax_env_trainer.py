from __future__ import annotations

import dataclasses
import gc
import math
import os
import threading
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import torch
from loguru import logger

from forget_me_not.algorithms.ppo.jax_agent import JaxPPOAgent
from forget_me_not.algorithms.ppo import jax_ppo as jax_ppo_module
from holosoma.config_types.experiment import ExperimentConfig
from forget_me_not.environments.jax import curriculum as curriculum_module
from forget_me_not.environments.jax import pair_task as pair_task_module
from forget_me_not.environments.jax.env import CorridorEnvJax
from forget_me_not.environments.jax.rollout import LOGGING_STATE_LEAF_PREFIXES, JaxRollout, TrainState, check_leaf_names, normalizer_from_state_dict, host_train_state_arrays, normalizer_state_dict, write_train_state_arrays
from forget_me_not.environments.jax.state import State
from forget_me_not.environments.jax.commands import stay_shares
from forget_me_not.environments.jax.gait_log import ACC_PREFIX as LOG_ACC_PREFIX
from forget_me_not.environments.jax.try_logs import shares as try_log_shares
from forget_me_not.environments.jax.gait_log import clamp_amount_shares
from forget_me_not.environments.jax.box_view import shares as box_view_shares
from forget_me_not.environments.jax.rewards import moving_pay_factor_log
from forget_me_not.environments.jax.sole_overhang import edge_shares, overhang_shares
from forget_me_not.environments.jax.torso_height import torso_drop_shares
from forget_me_not.environments.jax.funnel import shares as funnel_shares
from forget_me_not.environments.jax.terminations import END_CAUSE_PREFIX
from holosoma.utils.config_utils import CONFIG_NAME
from forget_me_not.utils.eval_utils import load_checkpoint
from holosoma.utils.experiment_paths import get_experiment_dir, get_timestamp
from forget_me_not.utils.sim_utils import close_simulation_app, setup_simulation_environment

CHECKPOINT_NAME = "model_{iteration:05d}.pt"
ONNX_NAME = "model_{iteration:05d}.onnx"
TRAIN_STATE_NAME = "train_state_latest.npz"
DEVICE_AXIS = "devices"
WALL_CLOCK_KEY = "wall_clock_s"
END_CAUSE_SECTION = END_CAUSE_PREFIX.rstrip("/")
END_START_PREFIX = "EndStart/"
END_START_SECTION = END_START_PREFIX.rstrip("/")
CLIP_SUMS_METRIC = "Env/clip_metrics_sums"
CLIP_SECTION = "Clips"


class JaxEnvAgent(JaxPPOAgent):
    """PPO agent on a torch environment that only gives the shapes and is never stepped."""

    keeps_mirror_memory = True

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.jax_env_state: Dict[str, Any] = {}
        self.loaded_env_state: Dict[str, Any] | None = None
        self.extra_perf: Dict[str, float] = {}
        self.extra_sections: Dict[str, Dict[str, float]] = {}

    def _symmetry_tables(self) -> Dict[str, Any]:
        from forget_me_not.environments.jax import mirror as mirror_module

        groups = {"actor_obs": list(self.actor_obs_keys), "critic_obs": list(self.critic_obs_keys)}
        tables = mirror_module.scaffold_tables(self.env, groups, int(self.num_act))
        for name, keys in groups.items():
            if tables[name][0].shape[0] != self._get_obs_dim(keys):
                raise ValueError(f"mirror: the {name} table is {tables[name][0].shape[0]} wide, the observation {self._get_obs_dim(keys)}")
        logger.info("PPOConfig.use_symmetry: the explicit mirror tables of envs/jax/mirror.py (actor {}, critic {}, actions {} columns)",
                    *(tables[name][0].shape[0] for name in ("actor_obs", "critic_obs", "actions")))
        return {name: (jax.device_put(jnp.asarray(index), self.jax_device), jax.device_put(jnp.asarray(sign), self.jax_device))
                for name, (index, sign) in tables.items()}

    def _collect_env_state(self) -> Dict[str, Any]:
        return dict(self.jax_env_state)

    def _restore_env_state(self, env_state: Dict[str, Any] | None) -> None:
        self.loaded_env_state = env_state or None

    def _post_epoch_logging(self, it: int, loss_dict: Dict[str, float]) -> None:
        if not self.extra_perf and not self.extra_sections:
            super()._post_epoch_logging(it, loss_dict)
            return
        helper = self.logging_helper
        post_epoch_logging = helper.post_epoch_logging
        extra = {**({"Perf": dict(self.extra_perf)} if self.extra_perf else {}), **{name: dict(section) for name, section in self.extra_sections.items()}}

        def with_perf(it: int, loss_dict: Dict[str, float], extra_log_dicts: Dict[str, Dict[str, float]], **kwargs: Any) -> None:
            post_epoch_logging(it=it, loss_dict=loss_dict, extra_log_dicts={**extra_log_dicts, **extra}, **kwargs)

        helper.post_epoch_logging = with_perf
        try:
            super()._post_epoch_logging(it, loss_dict)
        finally:
            helper.post_epoch_logging = post_epoch_logging


def end_cause_section(values: Mapping[str, float], prefix: str = END_CAUSE_PREFIX) -> Dict[str, float] | None:
    if values.get("finished_episodes", 0.0) <= 0:
        return None
    causes = {name[len(prefix):]: float(value) for name, value in values.items() if name.startswith(prefix)}
    return causes or None


def jax_env_class(config: ExperimentConfig) -> type:
    from forget_me_not.environments.jax.tracking.config import is_box_tracking_config, is_scene_tracking_config, is_tracking_config, is_xy_tracking_config

    if pair_task_module.is_pair_config(config):
        return pair_task_module.PairEnv
    if is_xy_tracking_config(config):
        from forget_me_not.environments.jax.tracking import motion_prior_task

        return motion_prior_task.XYBoxTrackingEnvJax if is_box_tracking_config(config) else motion_prior_task.XYTrackingEnvJax
    if is_scene_tracking_config(config):
        from forget_me_not.environments.jax.tracking import scene

        return scene.SceneBoxTrackingEnvJax if is_box_tracking_config(config) else scene.SceneTrackingEnvJax
    if is_box_tracking_config(config):
        from forget_me_not.environments.jax.tracking.box import BoxTrackingEnvJax

        return BoxTrackingEnvJax
    if is_tracking_config(config):
        from forget_me_not.environments.jax.tracking.env import TrackingEnvJax

        return TrackingEnvJax
    return CorridorEnvJax


def _cpu_tensor(value: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.array(value, copy=True)).to(dtype)


TORCH_ENV_STATE_KEYS = (
    "average_episode_length",
    curriculum_module.DIFFICULTY_KEY,
    curriculum_module.LEVELS_IN_A_ROW_KEY,
    curriculum_module.SUCCESS_RATE_KEY,
    curriculum_module.FORWARD_SUCCESS_RATE_KEY,
    curriculum_module.PENALTY_SCALE_KEY,
    curriculum_module.PENALTY_LEVELS_IN_A_ROW_KEY,
)

# Checkpoint section with the environment's other curricula, for a resume without the train state
JAX_CURRICULA_SECTION = "jax_curricula"
RESUME_WORLD_KEYS = (
    "pickup_level", "pickup_mass_bound",
    "penalty_walk_levels_in_a_row",
    "box_mass_level", "box_mass_streak", "box_helper_level", "box_helper_streak",
    "velocity_type_levels", "velocity_type_streak",
    "box_contact_level", "box_contact_streak", "box_contact_coef", "box_contact_stage",
)
RESUME_LOG_PREFIXES = (*(prefix.split("['", 1)[1] for prefix in LOGGING_STATE_LEAF_PREFIXES), "camera_step_")


def jax_curricula_keys(internal: Mapping[str, Any], world_axis: int = 0) -> tuple:
    """Return the state names of the curricula section. world_axis is 1 on a data-parallel state."""
    worlds = np.shape(internal[curriculum_module.DIFFICULTY_KEY])[world_axis]
    keys = []
    for name, value in internal.items():
        shape = np.shape(value)
        if len(shape) > world_axis and shape[world_axis] == worlds:
            if name in RESUME_WORLD_KEYS:
                keys.append(name)
        elif not name.startswith(RESUME_LOG_PREFIXES):
            keys.append(name)
    return tuple(sorted(keys))


def checkpoint_state_keys(internal: Mapping[str, Any]) -> tuple:
    optional = (curriculum_module.LENGTH_LEVEL_KEY, curriculum_module.PENALTY_WALK_SCALE_KEY, curriculum_module.PENALTY_RAMP_STEP_KEY)
    names = [*TORCH_ENV_STATE_KEYS, *(name for name in optional if name in internal),
             *(name for name in internal if name.startswith("mt2_")), *jax_curricula_keys(internal, world_axis=1)]
    return tuple(dict.fromkeys(names))


def _section_tensor(value: Any) -> torch.Tensor:
    array = np.array(value, copy=True)
    if array.dtype == np.bool_:
        return torch.as_tensor(array)
    if np.issubdtype(array.dtype, np.integer):
        return torch.as_tensor(array.astype(np.int64))
    return torch.as_tensor(array.astype(np.float32))


def restored_jax_curricula(internal: Mapping[str, Any], section: Mapping[str, Any], num_envs: int) -> Dict[str, jax.Array]:
    out: Dict[str, jax.Array] = {}
    for name, saved in section.items():
        if name not in internal:
            continue
        shape, dtype = tuple(internal[name].shape), np.dtype(internal[name].dtype)
        array = np.asarray(torch.as_tensor(saved).detach().cpu().numpy())
        if tuple(array.shape) == shape:
            out[name] = jnp.asarray(array.astype(dtype))
        elif (len(shape) >= 1 and shape[0] == num_envs and array.ndim == len(shape) and tuple(array.shape[1:]) == shape[1:]
              and np.issubdtype(dtype, np.floating) and array.shape[0] > 0):
            out[name] = jnp.asarray(np.broadcast_to(array.astype(np.float64).mean(axis=0), shape).astype(dtype))
    return out


def torch_env_state(state: State) -> Dict[str, Any]:
    """Return the JAX environment's curricula in the checkpoint format of the torch environment."""
    if pair_task_module.is_pair(state) or hasattr(state, "pair"):
        return pair_task_module.env_state(state, torch_env_state)
    internal = state.internal_state
    length = {}
    if curriculum_module.LENGTH_LEVEL_KEY in internal:
        length["length_level"] = _cpu_tensor(internal[curriculum_module.LENGTH_LEVEL_KEY], torch.long)
    return {
        "average_episode_tracker": {
            "average_episode_length": _cpu_tensor(internal["average_episode_length"]),
            "suppress_next_update": False,
        },
        "corridor": {
            "difficulty": _cpu_tensor(internal[curriculum_module.DIFFICULTY_KEY]),
            "levels_in_a_row": _cpu_tensor(internal[curriculum_module.LEVELS_IN_A_ROW_KEY], torch.long),
            "success_rate": _cpu_tensor(internal[curriculum_module.SUCCESS_RATE_KEY]),
            "forward_success_rate": _cpu_tensor(internal[curriculum_module.FORWARD_SUCCESS_RATE_KEY]),
            **length,
        },
        "tracking_penalty": {
            "scale": _cpu_tensor(internal[curriculum_module.PENALTY_SCALE_KEY]),
            "levels_in_a_row": _cpu_tensor(internal[curriculum_module.PENALTY_LEVELS_IN_A_ROW_KEY], torch.long),
            **({"walk_scale": _cpu_tensor(internal[curriculum_module.PENALTY_WALK_SCALE_KEY])}
               if curriculum_module.PENALTY_WALK_SCALE_KEY in internal else {}),
            **({"ramp_step": _cpu_tensor(internal[curriculum_module.PENALTY_RAMP_STEP_KEY], torch.long)}
               if curriculum_module.PENALTY_RAMP_STEP_KEY in internal else {}),
        },
        **({"multi_task": {name: _cpu_tensor(value, torch.long if np.issubdtype(np.asarray(value).dtype, np.integer) else torch.float32)
                           for name, value in internal.items() if name.startswith("mt2_")}}
           if any(name.startswith("mt2_") for name in internal) else {}),
        JAX_CURRICULA_SECTION: {name: _section_tensor(internal[name]) for name in jax_curricula_keys(internal)},
    }


def _per_world_or_mean(value: Any, num_envs: int, dtype: Any) -> jax.Array:
    array = np.asarray(torch.as_tensor(value).detach().cpu().numpy())
    if array.size == num_envs:
        return jnp.asarray(array.reshape(num_envs), dtype=dtype)
    return jnp.full((num_envs,), array.astype(np.float64).mean(), dtype=dtype)


def saved_world_count(env_state: Mapping[str, Any] | None) -> int | None:
    if env_state and pair_task_module.PAIR_SECTION in env_state:
        return pair_task_module.saved_world_count(env_state, saved_world_count)
    corridor = (env_state or {}).get("corridor")
    if corridor is None or "difficulty" not in corridor:
        return None
    return int(torch.as_tensor(corridor["difficulty"]).numel())


def tile_worlds(env_state: Any, saved: int, num_envs: int) -> Any:
    if isinstance(env_state, Mapping):
        return {name: tile_worlds(value, saved, num_envs) for name, value in env_state.items()}
    if isinstance(env_state, torch.Tensor) and env_state.ndim >= 1 and env_state.shape[0] == saved:
        return env_state.repeat(num_envs // saved, *([1] * (env_state.ndim - 1)))
    if isinstance(env_state, np.ndarray) and env_state.ndim >= 1 and env_state.shape[0] == saved:
        return np.tile(env_state, (num_envs // saved,) + (1,) * (env_state.ndim - 1))
    return env_state


def restored_difficulty(env_state: Mapping[str, Any] | None, num_envs: int) -> jax.Array | None:
    if env_state and pair_task_module.PAIR_SECTION in env_state:
        return pair_task_module.restored_difficulty(env_state, num_envs // 2, restored_difficulty)
    corridor = (env_state or {}).get("corridor")
    if corridor is None or "difficulty" not in corridor:
        return None
    return _per_world_or_mean(corridor["difficulty"], num_envs, jnp.float32)


def restore_curricula(state: State, env_state: Mapping[str, Any] | None, num_envs: int) -> State:
    """Write the curricula of env_state, except the difficulty, into a freshly reset state."""
    if pair_task_module.is_pair(state):
        return pair_task_module.restore(state, env_state, restore_curricula)
    if not env_state:
        return state
    internal = dict(state.internal_state)
    corridor = env_state.get("corridor")
    if corridor is not None:
        if torch.as_tensor(corridor["difficulty"]).numel() == num_envs and "levels_in_a_row" in corridor:
            internal[curriculum_module.LEVELS_IN_A_ROW_KEY] = _per_world_or_mean(
                corridor["levels_in_a_row"], num_envs, internal[curriculum_module.LEVELS_IN_A_ROW_KEY].dtype
            )
        internal[curriculum_module.SUCCESS_RATE_KEY] = jnp.asarray(float(corridor["success_rate"]), dtype=jnp.float32)
        if "forward_success_rate" in corridor:
            internal[curriculum_module.FORWARD_SUCCESS_RATE_KEY] = jnp.asarray(
                float(corridor["forward_success_rate"]), dtype=jnp.float32
            )
        if "length_level" in corridor and curriculum_module.LENGTH_LEVEL_KEY in internal:
            level = _per_world_or_mean(corridor["length_level"], num_envs, jnp.float32)
            internal[curriculum_module.LENGTH_LEVEL_KEY] = jnp.round(level).astype(internal[curriculum_module.LENGTH_LEVEL_KEY].dtype)
    penalty = env_state.get("tracking_penalty")
    if penalty is not None:
        internal[curriculum_module.PENALTY_SCALE_KEY] = _per_world_or_mean(penalty["scale"], num_envs, jnp.float32)
        if torch.as_tensor(penalty["scale"]).numel() == num_envs and "levels_in_a_row" in penalty:
            internal[curriculum_module.PENALTY_LEVELS_IN_A_ROW_KEY] = _per_world_or_mean(
                penalty["levels_in_a_row"], num_envs, internal[curriculum_module.PENALTY_LEVELS_IN_A_ROW_KEY].dtype
            )
        if "walk_scale" in penalty and curriculum_module.PENALTY_WALK_SCALE_KEY in internal:
            internal[curriculum_module.PENALTY_WALK_SCALE_KEY] = _per_world_or_mean(penalty["walk_scale"], num_envs, jnp.float32)
        if "ramp_step" in penalty and curriculum_module.PENALTY_RAMP_STEP_KEY in internal:
            internal[curriculum_module.PENALTY_RAMP_STEP_KEY] = jnp.asarray(int(torch.as_tensor(penalty["ramp_step"]).reshape(-1)[0]),
                                                                            dtype=jnp.int32)
    tracker = env_state.get("average_episode_tracker")
    if tracker is not None and tracker.get("average_episode_length") is not None:
        internal["average_episode_length"] = jnp.asarray(float(tracker["average_episode_length"]), dtype=jnp.float32)
    section = env_state.get(JAX_CURRICULA_SECTION)
    if section:
        internal.update(restored_jax_curricula(internal, section, num_envs))
    banks = env_state.get("multi_task")
    if banks and any(name in internal for name in banks):
        from forget_me_not.environments.jax import multi_task as multi_task_module

        for name, value in banks.items():
            if name in internal:
                internal[name] = _per_world_or_mean(value, num_envs, internal[name].dtype)
        if not isinstance(internal.get(multi_task_module.BOX_KEY), jax.ShapeDtypeStruct):
            # Skip an abstract state. mt2_activate runs later on the restored state of each device
            internal.update(multi_task_module.activate(internal, internal[multi_task_module.BOX_KEY]))
    return state.replace(internal_state=internal)


def mt2_activate(state: State) -> State:
    """Set the curriculum values of the current episodes from the restored set of their own task."""
    from forget_me_not.environments.jax import multi_task as multi_task_module

    internal = state.internal_state
    if not any(name.startswith("mt2_") for name in internal):
        return state
    return state.replace(internal_state={**internal, **multi_task_module.activate(internal, internal[multi_task_module.BOX_KEY])})


def fetch_metrics(metrics: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    names = list(metrics)
    leaves = [metrics[name] for name in names]
    groups: Dict[tuple, list] = {}
    for index, leaf in enumerate(leaves):
        if isinstance(leaf, jax.Array):
            groups.setdefault((str(leaf.dtype), tuple(leaf.shape)), []).append(index)
    out: Dict[str, Any] = {name: (leaf if not isinstance(leaf, jax.Array) else None) for name, leaf in zip(names, leaves)}
    keys = list(groups)
    stacked = [jnp.stack([leaves[index] for index in groups[key]]) if len(groups[key]) > 1 else leaves[groups[key][0]][None] for key in keys]
    for key, host in zip(keys, jax.device_get(stacked)):
        for row, index in enumerate(groups[key]):
            out[names[index]] = np.asarray(host[row])
    return out


def replica(tree: Any) -> Any:
    """Return device 0's copy of a data-parallel pytree."""
    return jax.tree.map(lambda leaf: leaf[0], tree)


def abstract_signature(tree: Any) -> Dict[str, tuple]:
    return {
        jax.tree_util.keystr(path): (tuple(leaf.shape), str(leaf.dtype), bool(getattr(leaf.aval, "weak_type", False)))
        for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]
        if isinstance(leaf, jax.Array)
    }


def signature_changes(before: Mapping[str, tuple], after: Mapping[str, tuple]) -> list[str]:
    return [f"{name}: {before.get(name)} -> {after.get(name)}" for name in sorted(set(before) | set(after)) if before.get(name) != after.get(name)]


def worlds_in_order(state: State, envs_per_device: int) -> SimpleNamespace:
    """Return a data-parallel internal state with one environment axis, in device order."""
    if pair_task_module.is_pair(state):
        return pair_task_module.worlds_in_order(state, envs_per_device, worlds_in_order)
    merged = {}
    for name, value in state.internal_state.items():
        array = np.asarray(value)
        if array.ndim >= 2 and array.shape[1] == envs_per_device:
            # An explicit shape, because a leaf may be empty
            merged[name] = array.reshape(array.shape[0] * array.shape[1], *array.shape[2:])
        elif array.ndim == 1:
            merged[name] = array.astype(np.float64).mean().astype(array.dtype)
        else:
            merged[name] = array[0]
    return SimpleNamespace(internal_state=merged)


def device_share(env_state: Any, device: int, envs_per_device: int, num_envs: int) -> Any:
    if isinstance(env_state, Mapping) and pair_task_module.PAIR_SECTION in env_state:
        return pair_task_module.device_share(env_state, device, envs_per_device, num_envs, device_share)
    if isinstance(env_state, Mapping):
        return {name: device_share(value, device, envs_per_device, num_envs) for name, value in env_state.items()}
    if isinstance(env_state, (torch.Tensor, np.ndarray)) and env_state.ndim >= 1 and env_state.shape[0] == num_envs:
        return env_state[device * envs_per_device : (device + 1) * envs_per_device]
    return env_state


def train_state_layout(path: str | os.PathLike) -> tuple[int, int]:
    """Return (iteration, devices) of a saved train state file."""
    with np.load(path, allow_pickle=False) as archive:
        iteration = np.asarray(archive[".iteration"])
    return int(iteration.reshape(-1)[0]), 1 if iteration.ndim == 0 else int(iteration.shape[0])


DEVICE_HOUR_FACTORS: dict[str, dict[int, float]] = {}  # {device kind: {rollout: factor}}


def device_hour_factor(device_kind: str, rollout: int) -> float | None:
    kind = str(device_kind).upper()
    for card, table in DEVICE_HOUR_FACTORS.items():
        if card not in kind:
            continue
        if not table:
            return 1.0
        points = sorted(table.items())
        if rollout <= points[0][0]:
            return points[0][1]
        if rollout >= points[-1][0]:
            return points[-1][1]
        (x0, y0), (x1, y1) = next(pair for pair in zip(points, points[1:]) if pair[0][0] <= rollout <= pair[1][0])
        return y0 + (y1 - y0) * math.log(rollout / x0) / math.log(x1 / x0)
    return None


class BatchTrigger:
    """Decide when a run moves to the next number of parallel environments of its schedule."""

    RULES = ("plateau", "above", "pace")
    SMOOTH = 25

    def __init__(self, rule: str, window: int, fraction: float, threshold: float, pace: float = 0.025, pace_window: int = 500,
                 pace_level: float = 0.2):
        if rule not in self.RULES:
            raise ValueError(f"training.num_envs_trigger_rule {rule!r}: one of {self.RULES}")
        if window < 1 or not 0.0 < fraction < 1.0:
            raise ValueError(f"training.num_envs_trigger_window {window} / _fraction {fraction}: a window of at least 1 and a fraction in (0, 1)")
        if rule == "pace" and (int(pace_window) < 2 or not math.isfinite(pace)):
            raise ValueError(f"training.num_envs_trigger_pace_window {pace_window} / _pace {pace}: a window of at least 2 and a finite pace")
        self.rule, self.window, self.fraction, self.threshold = rule, int(window), float(fraction), float(threshold)
        self.pace, self.pace_window, self.pace_level = float(pace), int(pace_window), float(pace_level)
        # The pace rule fires below pace x pace_scale and waits while scale_pending is set
        self.pace_scale, self.scale_pending = 1.0, False
        self.values: list[float] = []
        self.hours: list[float] = []
        self.clock = 0.0  # reference hours
        self.peak = 0.0
        self.since = 0  # iterations since the last switch
        self.last_pace = float("nan")

    def restart(self) -> None:
        self.values, self.hours, self.since = [], [], 0
        self.last_pace = float("nan")

    def mean(self, end: int) -> float:
        chunk = self.values[max(0, end - self.SMOOTH) : end]
        return sum(chunk) / len(chunk)

    def slope(self) -> float:
        """Return the least-squares slope of the last pace_window values against their clock."""
        xs, ys = self.hours[-self.pace_window :], self.values[-self.pace_window :]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0.0 else float("inf")

    def observe(self, value: float, hours: float = 0.0) -> bool:
        """Record one iteration's metric and reference hours. Return True when the rule fires."""
        self.since += 1
        self.clock += float(hours)
        if not math.isfinite(value):
            return False
        self.values.append(float(value))
        self.hours.append(self.clock)
        keep = max(self.window + self.SMOOTH, self.pace_window if self.rule == "pace" else 0)
        self.values, self.hours = self.values[-keep:], self.hours[-keep:]
        if self.rule == "above":
            return self.since >= self.window and len(self.values) >= self.SMOOTH and self.mean(len(self.values)) >= self.threshold
        if self.rule == "pace":
            if len(self.values) < self.pace_window:
                return False
            self.last_pace = self.slope()
            return (not self.scale_pending and self.since >= self.pace_window and self.mean(len(self.values)) >= self.pace_level
                    and self.last_pace < self.pace * self.pace_scale)
        if len(self.values) < self.window + self.SMOOTH:
            return False
        rise = self.mean(len(self.values)) - self.mean(len(self.values) - self.window)
        self.peak = max(self.peak, rise)
        return self.since >= self.window and self.peak >= self.threshold and rise < self.fraction * self.peak

    def state_dict(self) -> Dict[str, Any]:
        return {"rule": self.rule, "window": self.window, "fraction": self.fraction, "threshold": self.threshold,
                "pace": self.pace, "pace_window": self.pace_window, "pace_level": self.pace_level,
                "pace_scale": self.pace_scale, "scale_pending": self.scale_pending,
                "values": list(self.values), "hours": list(self.hours), "clock": self.clock, "peak": self.peak, "since": self.since}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.values, self.peak, self.since = [float(v) for v in state["values"]], float(state["peak"]), int(state["since"])
        self.hours = [float(h) for h in state.get("hours", [0.0] * len(self.values))]
        self.clock = float(state.get("clock", 0.0))
        self.pace_scale = float(state.get("pace_scale", self.pace_scale))
        self.scale_pending = bool(state.get("scale_pending", self.scale_pending))


def _cpu_state_dict(module: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def _torch_state_dict(arrays: Mapping[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    return {name: torch.as_tensor(np.array(value, copy=True)) for name, value in arrays.items()}


class JaxEnvTrainer:
    """Build, run, log, checkpoint and resume one training run in the JAX environment."""

    num_devices = 1
    processes = 1
    pmap_devices: list | None = None
    teacher_arguments: tuple = ()

    @property
    def data_parallel(self) -> bool:
        return self.num_devices > 1

    @property
    def is_primary(self) -> bool:
        """Return whether this process logs and writes checkpoints."""
        return self.processes == 1 or jax.process_index() == 0

    def __init__(
        self,
        config: ExperimentConfig,
        log_dir: str | os.PathLike,
        wandb_run_path: str | None = None,
        impl: str = "warp",  # warp, jax
        scaffold_envs: int = 2,
        num_devices: int = 1,
    ):
        self.config = config
        self.algo_config = config.algo.config
        self.log_dir = Path(log_dir)
        self.wandb_run_path = wandb_run_path
        self.impl = impl
        self.scaffold_envs = int(scaffold_envs)
        self.num_envs = int(config.training.num_envs)
        self.num_devices = int(num_devices)
        if self.num_devices < 1 or self.num_envs % self.num_devices != 0:
            raise ValueError(f"training.num_envs {self.num_envs} does not split evenly over {self.num_devices} devices")
        self.envs_per_device = self.num_envs // self.num_devices
        # Schedule of the parallel environments as ((iteration, count), ...)
        self.base_num_envs = self.num_envs
        self.schedule = tuple((int(start), int(count)) for start, count in (config.training.num_envs_schedule or ()))
        self.lr_rule = str(getattr(config.training, "num_envs_schedule_lr", "constant"))
        if [start for start, _ in self.schedule] != sorted({start for start, _ in self.schedule}):
            raise ValueError(f"training.num_envs_schedule {self.schedule}: iterations must increase")
        if self.lr_rule not in ("constant", "sqrt", "linear"):
            raise ValueError(f"training.num_envs_schedule_lr {self.lr_rule!r}: constant, sqrt or linear")
        for _, count in self.schedule:
            if count % self.num_devices != 0:
                raise ValueError(f"training.num_envs_schedule: {count} worlds do not split evenly over {self.num_devices} devices")
        training = config.training
        self.ladder = (self.base_num_envs, *(int(count) for count in (getattr(training, "num_envs_trigger", None) or ())))
        self.trigger: BatchTrigger | None = None
        self.pace_reference = None
        self.speedup_samples: list[float] = []
        self.observed_here = 0
        self.rung, self.trigger_pending, self.trigger_switches = 0, False, []
        self.lr_ladder = (1.0, *(float(factor) for factor in (getattr(training, "lr_drop_trigger", None) or ())))
        self.lr_rung, self.lr_switches = 0, []
        if len(self.lr_ladder) > 1:
            if len(self.ladder) > 1 or self.schedule:
                raise ValueError("training.lr_drop_trigger excludes num_envs_trigger and num_envs_schedule: one thing changes when the rule fires")
            if any(not 0.0 < later < earlier for earlier, later in zip(self.lr_ladder, self.lr_ladder[1:])):
                raise ValueError(f"training.lr_drop_trigger {self.lr_ladder[1:]}: multipliers in (0, 1), decreasing")
        if len(self.ladder) > 1 or len(self.lr_ladder) > 1:
            if self.schedule:
                raise ValueError("training.num_envs_trigger and training.num_envs_schedule both grow the batch: set one")
            if list(self.ladder) != sorted(set(self.ladder)):
                raise ValueError(f"training.num_envs_trigger {self.ladder[1:]}: world counts increasing from num_envs {self.base_num_envs}")
            for count in self.ladder[1:]:
                if count % self.num_devices != 0:
                    raise ValueError(f"training.num_envs_trigger: {count} worlds do not split evenly over {self.num_devices} devices")
            self.trigger = BatchTrigger(training.num_envs_trigger_rule, training.num_envs_trigger_window, training.num_envs_trigger_fraction,
                                        training.num_envs_trigger_threshold, pace=getattr(training, "num_envs_trigger_pace", 0.025),
                                        pace_window=getattr(training, "num_envs_trigger_pace_window", 500),
                                        pace_level=getattr(training, "num_envs_trigger_pace_level", 0.2))
            self.trigger_metric = str(training.num_envs_trigger_metric)
            reference = getattr(training, "num_envs_trigger_pace_reference_seconds", None)
            if reference is not None:
                if self.trigger.rule != "pace" or not reference > 0:
                    raise ValueError(f"training.num_envs_trigger_pace_reference_seconds {reference}: a positive time, for the pace rule "
                                     f"(not {self.trigger.rule!r})")
                self.pace_reference = float(reference)
                self.trigger.scale_pending = True
        self.hour_factor = 1.0  # reference hours per wall-clock hour
        self.devices: list | None = None
        self.collect_phase: Any = None
        self.update_phase: Any = None
        self.torch_env: Any = None
        self.app: Any = None
        self.device: str = "cpu"
        self.algo: JaxEnvAgent | None = None
        self.env: CorridorEnvJax | None = None
        self.rollout: JaxRollout | None = None
        self.train_state: TrainState | None = None

    def build(self) -> None:
        from forget_me_not.algorithms.ppo.backend import get_algorithm_class

        # This sets the XLA allocator options, so it comes before the first device use
        algo_class = get_algorithm_class(self.config.algo)
        if algo_class is not JaxPPOAgent:
            raise NotImplementedError(
                f"algo.config.backend is {getattr(self.algo_config, 'backend', None)!r}; the JAX environment trains a "
                "JAX-backed PPO only (algo.config.backend: jax)"
            )
        if getattr(self.algo_config, "eval_callbacks", None):
            logger.warning(
                "algo.config.eval_callbacks are not run in the JAX environment; score the checkpoints with "
                "experiments/eval.py --env jax instead"
            )
        scaffold = dataclasses.replace(
            self.config,
            training=dataclasses.replace(self.config.training, num_envs=self.scaffold_envs, headless=True),
        )
        if self.schedule:
            self.set_world_count(self.scheduled_envs(self.first_iteration()))
            for _, count in self.schedule:
                if (count // self.num_devices) % int(self.algo_config.num_mini_batches) != 0:
                    raise ValueError(f"training.num_envs_schedule: {count // self.num_devices} worlds per device do not split into "
                                     f"{self.algo_config.num_mini_batches} minibatches")
        if self.trigger is not None:
            for count in self.ladder[1:]:
                if (count // self.num_devices) % int(self.algo_config.num_mini_batches) != 0:
                    raise ValueError(f"training.num_envs_trigger: {count // self.num_devices} worlds per device do not split into "
                                     f"{self.algo_config.num_mini_batches} minibatches")
            self.restore_trigger()
            self.hour_factor = self.trigger_hour_factor()
        if self.data_parallel:
            local = jax.local_devices()
            self.processes = jax.process_count()
            if self.envs_per_device % int(self.algo_config.num_mini_batches) != 0:
                raise ValueError(
                    f"{self.envs_per_device} worlds per device do not split into {self.algo_config.num_mini_batches} "
                    "minibatches: every device holds an equal share of every minibatch"
                )
            if self.processes > 1:
                if jax.device_count() != self.num_devices:
                    raise RuntimeError(f"{self.num_devices} devices requested, {jax.device_count()} across {self.processes} processes")
                self.devices, self.pmap_devices = local, None
            else:
                if len(local) < self.num_devices:
                    raise RuntimeError(f"{self.num_devices} devices requested, {len(local)} visible: {local}")
                self.devices = local[: self.num_devices]
                self.pmap_devices = self.devices
        self.torch_env, self.device, self.app = setup_simulation_environment(scaffold)
        self.algo = JaxEnvAgent(
            device=self.device,
            env=self.torch_env,
            config=self.algo_config,
            log_dir=str(self.log_dir),
            multi_gpu_cfg=None,
        )
        if self.data_parallel:
            self.algo.axis_name = DEVICE_AXIS
            self.algo.extra_perf = {"num_devices": float(self.num_devices)}
        self.algo.setup()
        self.algo.attach_checkpoint_metadata(self.config, self.wandb_run_path)
        teacher = self.algo.learner.teacher_parameters
        if teacher is not None:
            self.teacher_arguments = (jax.device_put_replicated(teacher, self.devices) if self.data_parallel else teacher,)
        self.base_algo_config = self.algo.learner.config
        self.apply_lr_rule()
        if len(self.lr_ladder) > 1:
            self.apply_lr_multiplier()
        self.build_worlds()

    def build_worlds(self) -> None:
        """Build the environment, the rollout and the compiled phases for the current num_envs."""
        # The logging helper got its size from the torch environment
        self.algo.logging_helper.num_envs = self.num_envs
        if self.trigger is not None:
            self.algo.extra_perf = {**self.algo.extra_perf, "num_envs": float(self.num_envs)}

        self.env = jax_env_class(self.config)(
            self.config,
            self.torch_env.simulator.root_model,
            num_envs=self.envs_per_device,
            impl=self.impl,
            # On several processes MJX gets the device, its default is the first device of process 0
            device=self.devices[0] if self.processes > 1 else None,
            is_evaluating=False,
        )
        self.rollout = JaxRollout(
            self.env,
            self.algo.learner,
            self.algo_config,
            self.algo.actor_obs_keys,
            self.algo.critic_obs_keys,
            empirical_normalization=bool(self.algo.empirical_normalization),
            axis_name=DEVICE_AXIS if self.data_parallel else None,
        )
        self.lifter = self.make_lifter(self.env)
        if self.lifter is not None and self.data_parallel:
            self.collect_phase = self.lifter.pmap(self.rollout._collect_phase, "collect", DEVICE_AXIS)
            self.update_phase = self.lifter.pmap(self.rollout._update_phase, "update", DEVICE_AXIS)
        elif self.lifter is not None:
            self.collect_phase = self.lifter.jit(self.rollout._collect_phase, "collect")
            self.update_phase = self.lifter.jit(self.rollout._update_phase, "update")
        elif self.data_parallel:
            self.collect_phase = jax.pmap(self.rollout._collect_phase, axis_name=DEVICE_AXIS, devices=self.pmap_devices)
            self.update_phase = jax.pmap(self.rollout._update_phase, axis_name=DEVICE_AXIS, devices=self.pmap_devices)
        else:
            self.collect_phase, self.update_phase = self.rollout.collect_phase, self.rollout.update_phase
        logger.info(
            f"JAX environment: {self.num_envs} worlds, impl={self.impl}, cameras {list(self.env.cameras)}, "
            f"naconmax {self.env.naconmax}, njmax {self.env.njmax}; {self.algo_config.num_steps_per_env} steps per "
            f"iteration; scaffold torch environment at {self.scaffold_envs} worlds on {self.device}; "
            f"JAX device {jax.local_devices()[0]}"
        )
        if self.data_parallel:
            logger.info(
                f"Data parallel over {self.num_devices} devices ({sorted({d.device_kind for d in self.devices})}, "
                f"{self.processes} process{'es' if self.processes > 1 else ''}): "
                f"{self.envs_per_device} worlds each, {self.envs_per_device // int(self.algo_config.num_mini_batches)} "
                f"per device per minibatch of {self.num_envs // int(self.algo_config.num_mini_batches)}; "
                f"{int(self.algo_config.num_mini_batches) * int(self.algo_config.num_learning_epochs)} all-reduced "
                "optimizer steps per iteration"
            )

    def make_lifter(self, env: Any) -> Any:
        tracker = getattr(env, "tracker", None)
        if getattr(tracker, "frame_table", "constant") != "buffer":
            return None
        from forget_me_not.environments.jax.constant_buffers import ConstantLifter

        if self.processes > 1:
            raise NotImplementedError("tracker.frame_table buffer: one process only (the buffers are replicated over local devices)")
        if self.data_parallel:
            return ConstantLifter(devices=self.pmap_devices)
        return ConstantLifter(device=self.devices[0] if self.devices else None)

    def scheduled_envs(self, iteration: int) -> int:
        count = self.base_num_envs
        for start, scheduled in self.schedule:
            if iteration >= start:
                count = scheduled
        return count

    def first_iteration(self) -> int:
        checkpoint = self.config.training.checkpoint
        if checkpoint is None:
            return 0
        path = Path(load_checkpoint(checkpoint, str(self.log_dir)))
        return int(torch.load(path, map_location="cpu", weights_only=False)["iter"]) + 1

    def restore_trigger(self) -> None:
        checkpoint = self.config.training.checkpoint
        if checkpoint is None:
            return
        payload = torch.load(Path(load_checkpoint(checkpoint, str(self.log_dir))), map_location="cpu", weights_only=False)
        saved = saved_world_count(payload.get("env_state"))
        state = (payload.get("infos") or {}).get("num_envs_trigger") if isinstance(payload.get("infos"), Mapping) else None
        if saved in self.ladder:
            self.rung = self.ladder.index(saved)
            self.set_world_count(saved)
        assert self.trigger is not None
        same_rule = state is not None and all(state.get(name, value) == value for name, value in self.trigger.state_dict().items()
                                              if name in ("rule", "window", "fraction", "threshold", "pace", "pace_window", "pace_level"))
        if same_rule and state.get("rung") == self.rung and state.get("metric") == self.trigger_metric:
            self.trigger.load_state_dict(state)
            if len(self.lr_ladder) > 1 and [float(f) for f in state.get("lr_ladder", [1.0])] == list(self.lr_ladder):
                self.lr_rung = int(state.get("lr_rung", 0))
                self.lr_switches = [tuple(switch) for switch in state.get("lr_switches", [])]
            self.trigger_pending = bool(state.get("pending")) and self.steps_left()
            self.trigger_switches = [tuple(switch) for switch in state.get("switches", [])]
            if state.get("pace_reference") != self.pace_reference:
                self.trigger.pace_scale, self.trigger.scale_pending = 1.0, bool(self.pace_reference)
        logger.info(f"Batch trigger: resuming on rung {self.rung} of {self.ladder} ({self.num_envs} worlds)"
                    + (f", learning rates x{self.lr_ladder[self.lr_rung]:g}" if len(self.lr_ladder) > 1 else "")
                    + (", the rule's history restored" if same_rule else ""))

    def trigger_envs(self) -> int:
        """Return the number of parallel environments of the next iteration."""
        return self.ladder[self.rung + 1] if self.trigger_pending and self.rung + 1 < len(self.ladder) else self.ladder[self.rung]

    def steps_left(self) -> bool:
        return self.rung + 1 < len(self.ladder) or self.lr_rung + 1 < len(self.lr_ladder)

    def trigger_hour_factor(self) -> float:
        configured = getattr(self.config.training, "num_envs_trigger_hour_factor", None)
        if configured:
            return float(configured)
        kind = jax.local_devices()[0].device_kind
        factor = device_hour_factor(kind, int(self.algo_config.num_steps_per_env))
        if factor is None:
            if self.trigger is not None and self.trigger.rule == "pace":
                logger.warning(f"Batch trigger: no reference factor for {kind!r}; the pace rule reads this card's own hours")
            return 1.0
        logger.info(f"Batch trigger: {kind} at {self.algo_config.num_steps_per_env}-step rollouts, {factor:.3f} of its hours per reference hour")
        return float(factor)

    def observe_trigger(self, iteration: int, metrics: Mapping[str, Any], seconds: float = 0.0) -> None:
        assert self.trigger is not None
        if self.trigger_pending:
            return
        if self.trigger_metric not in metrics:
            raise KeyError(f"training.num_envs_trigger_metric {self.trigger_metric!r} is not a logged metric; one of {sorted(metrics)}")
        value = float(np.asarray(self.host_value(np.asarray(metrics[self.trigger_metric]))).reshape(-1)[0])
        self.observed_here += 1
        if self.pace_reference and self.trigger.scale_pending:
            self.measure_speedup(float(seconds))
        fired = self.trigger.observe(value, float(seconds) / 3600.0 / self.hour_factor) and self.steps_left()
        # Wall clocks differ between processes, so every process takes the decision of process 0
        if self.processes > 1 and self.trigger.rule == "pace":
            from jax.experimental import multihost_utils

            fired = bool(np.asarray(multihost_utils.broadcast_one_to_all(np.asarray(fired, dtype=np.int32))))
        if self.trigger.rule == "pace" and self.algo is not None:
            logged = {"num_envs_trigger_pace": float(self.trigger.last_pace)}
            if self.pace_reference:
                measured = not self.trigger.scale_pending
                logged["num_envs_trigger_speedup"] = float(self.trigger.pace_scale) if measured else float("nan")
                logged["num_envs_trigger_pace_threshold"] = float(self.trigger.pace * self.trigger.pace_scale) if measured else float("nan")
            self.algo.extra_perf = {**self.algo.extra_perf, **logged}
        if fired:
            self.trigger_pending = True
            change = (f"learning rates x{self.lr_ladder[self.lr_rung + 1]:g}" if len(self.lr_ladder) > 1 else
                      f"{self.num_envs} -> {self.ladder[self.rung + 1]} worlds")
            logger.info(f"Batch trigger ({self.trigger.rule} on {self.trigger_metric}): fired at iteration {iteration}; {change} from the next iteration")

    SPEEDUP_SKIP, SPEEDUP_SAMPLES = 100, 300  # iterations skipped, then sampled

    def measure_speedup(self, seconds: float) -> None:
        assert self.trigger is not None and self.pace_reference
        if self.observed_here <= self.SPEEDUP_SKIP:
            return
        self.speedup_samples.append(seconds)
        if len(self.speedup_samples) < self.SPEEDUP_SAMPLES:
            return
        median = float(np.median(self.speedup_samples))
        speedup = self.pace_reference / median
        self.trigger.pace_scale, self.trigger.scale_pending, self.speedup_samples = speedup, False, []
        logger.info(f"Batch trigger: an iteration of this run takes {median:.2f} s against {self.pace_reference:.2f} s on one GPU - a "
                    f"speed-up of {speedup:.2f}, so the pace rule's {self.trigger.pace:.4f} per reference hour of a one-GPU run is "
                    f"{self.trigger.pace * speedup:.4f} per reference hour of this run's clock")
        if self.is_primary:
            import wandb

            if wandb.run is not None:
                wandb.config.update({"num_envs_trigger_iteration_seconds": median, "num_envs_trigger_speedup": speedup,
                                     "num_envs_trigger_pace_threshold": self.trigger.pace * speedup}, allow_val_change=True)

    def record_hardware(self) -> None:
        if not self.is_primary:
            return
        import wandb

        if wandb.run is None:
            return
        devices = getattr(self, "devices", None) or jax.local_devices()
        wandb.config.update({"gpu_type": str(devices[0].device_kind), "gpu_count": int(self.num_devices),
                             "gpu_processes": int(getattr(self, "processes", 1))}, allow_val_change=True)

    def trigger_infos(self) -> Dict[str, Any] | None:
        if self.trigger is None:
            return None
        return {"num_envs_trigger": {**self.trigger.state_dict(), "metric": self.trigger_metric, "rung": self.rung,
                                     "pending": self.trigger_pending, "ladder": list(self.ladder),
                                     "switches": [list(switch) for switch in self.trigger_switches],
                                     "pace_reference": self.pace_reference, "lr_ladder": list(self.lr_ladder), "lr_rung": self.lr_rung,
                                     "lr_switches": [list(switch) for switch in self.lr_switches]}}

    def climbed(self, iteration: int, num_envs: int) -> None:
        """Record a switch to num_envs parallel environments and restart the history of the rule."""
        assert self.trigger is not None
        self.rung, self.trigger_pending = self.ladder.index(num_envs), False
        self.trigger.restart()
        self.trigger_switches.append((iteration, num_envs))
        if self.is_primary:
            import wandb

            if wandb.run is not None:
                wandb.config.update({"num_envs_trigger_switches": [list(switch) for switch in self.trigger_switches]}, allow_val_change=True)

    def apply_lr_multiplier(self) -> None:
        factor = self.lr_ladder[self.lr_rung]
        base = self.base_algo_config
        self.algo.learner.config = dataclasses.replace(
            base,
            actor_learning_rate=base.actor_learning_rate * factor,
            actor_learning_rate_end=base.actor_learning_rate_end * factor,
            critic_learning_rate=base.critic_learning_rate * factor,
            critic_learning_rate_end=base.critic_learning_rate_end * factor,
        )
        self.algo.extra_perf = {**self.algo.extra_perf, "lr_multiplier": float(factor)}
        if factor != 1.0:
            logger.info(f"Learning-rate drop: rates x{factor:g} (step {self.lr_rung} of {self.lr_ladder})")

    def drop_learning_rate(self, iteration: int, train_state: TrainState) -> TrainState:
        assert self.trigger is not None and self.algo is not None
        previous = self.lr_ladder[self.lr_rung]
        self.lr_rung, self.trigger_pending = self.lr_rung + 1, False
        self.trigger.restart()
        self.lr_switches.append((iteration, self.lr_ladder[self.lr_rung]))
        self.apply_lr_multiplier()
        # The rates are constants of the traced update, so the compiled programs are rebuilt
        jax.clear_caches()
        if self.data_parallel:
            self.update_phase = jax.pmap(self.rollout._update_phase, axis_name=DEVICE_AXIS, devices=self.pmap_devices)
        else:
            self.rollout.update_phase = jax.jit(self.rollout._update_phase)
            self.update_phase = self.rollout.update_phase
        train_state = dataclasses.replace(train_state, learning_rates=train_state.learning_rates * (self.lr_ladder[self.lr_rung] / previous))
        logger.info(f"Learning-rate drop: fired, rates x{self.lr_ladder[self.lr_rung]:g} from iteration {iteration} (one recompile of the update)")
        if self.is_primary:
            import wandb

            if wandb.run is not None:
                wandb.config.update({"lr_drop_switches": [list(switch) for switch in self.lr_switches]}, allow_val_change=True)
        return train_state

    def set_world_count(self, num_envs: int) -> None:
        if num_envs % self.num_devices != 0:
            raise ValueError(f"{num_envs} worlds do not split evenly over {self.num_devices} devices")
        self.num_envs = int(num_envs)
        self.envs_per_device = self.num_envs // self.num_devices

    def apply_lr_rule(self) -> None:
        if self.lr_rule == "constant" or not (self.schedule or self.trigger is not None):
            return
        ratio = self.num_envs / self.base_num_envs
        factor = math.sqrt(ratio) if self.lr_rule == "sqrt" else ratio
        base = self.base_algo_config
        self.algo.learner.config = dataclasses.replace(
            base,
            actor_learning_rate=base.actor_learning_rate * factor,
            actor_learning_rate_end=base.actor_learning_rate_end * factor,
            critic_learning_rate=base.critic_learning_rate * factor,
            critic_learning_rate_end=base.critic_learning_rate_end * factor,
        )
        logger.info(f"Batch schedule: {self.num_envs} worlds, learning rates x{factor:.3f} ({self.lr_rule} rule)")

    def snapshot(self, train_state: TrainState) -> SimpleNamespace:
        """Return the learner, the scalars and the curricula that a switch keeps on the host."""
        assert self.algo is not None
        worlds = train_state.env_state
        if self.processes > 1:
            from jax.experimental import multihost_utils

            internal = worlds.internal_state
            worlds = SimpleNamespace(
                internal_state={name: multihost_utils.process_allgather(np.asarray(internal[name]), tiled=True) for name in checkpoint_state_keys(internal)}
            )
        self.sync_learner(train_state)
        learner = self.algo.learner
        replicated = {
            "key": train_state.key,
            "learning_rates": train_state.learning_rates,
            "rollback_count": train_state.rollback_count,
            "actor_normalizer": train_state.actor_normalizer,
            "critic_normalizer": train_state.critic_normalizer,
        }
        if self.data_parallel:
            replicated = replica(replicated)
        return SimpleNamespace(
            states=jax.device_get((learner.actor_state, learner.critic_state, learner.previous_actor_state)),
            env_state=torch_env_state(worlds_in_order(worlds, self.envs_per_device) if self.data_parallel else worlds),
            **jax.device_get(replicated),
        )

    def regrow(self, snapshot: SimpleNamespace, iteration: int, num_envs: int) -> TrainState:
        """Switch to num_envs parallel environments with the learner of snapshot."""
        assert self.algo is not None
        old = self.num_envs
        self.env = self.rollout = self.collect_phase = self.update_phase = None
        gc.collect()
        self.set_world_count(num_envs)
        algo, learner = self.algo, self.algo.learner
        learner.actor_state, learner.critic_state, learner.previous_actor_state = jax.device_put(snapshot.states, learner.device)
        algo.key = jnp.asarray(snapshot.key)
        algo.learning_rates = jnp.asarray(snapshot.learning_rates)
        algo.policy_rollback_count = int(snapshot.rollback_count)
        if algo.empirical_normalization:
            algo.actor_obs_normalizer.load_state_dict(_torch_state_dict(normalizer_state_dict(snapshot.actor_normalizer)))
            algo.critic_obs_normalizer.load_state_dict(_torch_state_dict(normalizer_state_dict(snapshot.critic_normalizer)))
        algo.loaded_env_state = snapshot.env_state
        if self.lr_rule != "constant":
            self.apply_lr_rule()
            # The rates are constants of the traced update, so the cached programs are dropped
            jax.clear_caches()
        self.build_worlds()
        logger.info(f"Batch schedule: iteration {iteration}, {old} -> {num_envs} worlds; the learner carries on, the worlds restart")
        return self.approximate_resume(iteration)

    def start(self) -> TrainState:
        train_state = self.committed(self.start_student())
        return train_state

    def committed(self, tree: Any) -> Any:
        """Put every array leaf of tree on the environment's device, so each phase compiles once."""
        if self.data_parallel:
            return tree
        placed = next((leaf for leaf in jax.tree_util.tree_leaves(tree) if isinstance(leaf, jax.Array) and leaf.committed), None)
        device = next(iter(placed.devices())) if placed is not None else jax.local_devices()[0]
        return jax.device_put(tree, device)

    def start_student(self) -> TrainState:
        assert self.algo is not None and self.rollout is not None and self.env is not None
        checkpoint = self.config.training.checkpoint
        if checkpoint is None:
            train_state = self.initial_train_state(self.algo.key)
            logger.info(f"Fresh run: {self.num_envs} worlds reset, seed {self.config.training.seed}")
            return train_state

        path = Path(load_checkpoint(checkpoint, str(self.log_dir)))
        infos = self.algo.load(str(path))
        self.wall_clock_base_s = float(infos.get(WALL_CLOCK_KEY, 0.0)) if isinstance(infos, Mapping) else 0.0
        iteration = int(self.algo.current_learning_iteration)
        sibling = path.with_name(TRAIN_STATE_NAME)
        if self.processes > 1:
            logger.warning(f"{self.processes}-process run: the learner resumes exactly, the environment approximately")
            return self.approximate_resume(iteration)
        if not sibling.exists():
            logger.warning(
                f"No {sibling.name} next to {path.name}: the learner resumes exactly, the environment approximately - "
                "fresh episodes at the checkpoint's curriculum levels"
            )
            return self.approximate_resume(iteration)
        saved_iteration, saved_devices = train_state_layout(sibling)
        if saved_iteration != iteration:
            logger.warning(
                f"{sibling.name} is at iteration {saved_iteration} but {path.name} continues at {iteration}: the "
                "learner resumes exactly, the environment approximately"
            )
            return self.approximate_resume(iteration)
        saved_worlds = saved_world_count(self.algo.loaded_env_state)
        if saved_worlds is not None and saved_worlds != self.num_envs:
            logger.warning(f"{sibling.name} holds {saved_worlds} worlds and this iteration has {self.num_envs}: the learner "
                           "resumes exactly, the environment approximately")
            return self.approximate_resume(iteration)
        if saved_devices != self.num_devices:
            logger.warning(
                f"{sibling.name} holds {saved_devices} device shards and this run has {self.num_devices}: the learner "
                "resumes exactly, the environment approximately"
            )
            return self.approximate_resume(iteration)
        train_state = self.rollout.resume(sibling, self.algo.key) if not self.data_parallel else self.load_shards(sibling)
        logger.info(
            f"Resumed exactly from {path.name} + {sibling.name}: iteration {iteration}, every world's physics, "
            "corridor, curricula, memory and normalizer restored"
        )
        return train_state

    def approximate_resume(self, iteration: int) -> TrainState:
        """Return a TrainState with the loaded learner and a fresh reset at the saved curricula."""
        assert self.algo is not None and self.rollout is not None and self.env is not None
        algo = self.algo
        env_state = algo.loaded_env_state
        saved = saved_world_count(env_state)
        if saved and saved != self.num_envs and self.num_envs % saved == 0:
            env_state = tile_worlds(env_state, saved, self.num_envs)
            logger.info(f"The checkpoint has curricula for {saved} worlds; each restarts {self.num_envs // saved} of this run's {self.num_envs}")
        key, reset_key = jax.random.split(algo.key)
        if self.data_parallel:
            train_state = self.approximate_shards(key, reset_key, env_state)
        else:
            difficulty = restored_difficulty(env_state, self.num_envs)
            lifter = getattr(self, "lifter", None)
            if lifter is not None:
                # Reset in one lifted program, so the frame tables stay device buffers
                if difficulty is None:
                    state = lifter.jit(lambda k: self.env.reset(k), "approximate reset")(reset_key)
                else:
                    state = lifter.jit(lambda k, d: self.env.reset(k, difficulty=d), "approximate reset")(reset_key, difficulty)
            else:
                state = self.env.reset(reset_key, difficulty=difficulty)
            state = restore_curricula(state, env_state, self.num_envs)
            train_state = self.rollout.initial_train_state(key, env_state=state)
        replacements: Dict[str, Any] = {
            "learning_rates": jnp.asarray(np.asarray(algo.learning_rates), dtype=jnp.float32),
            "iteration": jnp.asarray(iteration),
            "rollback_count": jnp.asarray(int(algo.policy_rollback_count), dtype=jnp.int32),
        }
        if algo.empirical_normalization:
            replacements["actor_normalizer"] = normalizer_from_state_dict(_cpu_state_dict(algo.actor_obs_normalizer))
            replacements["critic_normalizer"] = normalizer_from_state_dict(_cpu_state_dict(algo.critic_obs_normalizer))
        if self.data_parallel:
            replacements = jax.tree.map(lambda leaf: jax.device_put_replicated(leaf, self.devices), replacements)
        return dataclasses.replace(train_state, **replacements)

    def device_keys(self, key: jax.Array) -> jax.Array:
        first = jax.process_index() * len(self.devices) if self.processes > 1 else 0
        return jnp.stack([jax.random.fold_in(key, first + index) for index in range(len(self.devices))])

    def initial_train_state(self, key: jax.Array) -> TrainState:
        """Return a fresh TrainState, with a leading device axis on a data-parallel run."""
        assert self.rollout is not None
        lifter = getattr(self, "lifter", None)
        if lifter is not None:
            wrapped = getattr(self, "_lifted_initial", None)
            if wrapped is None or wrapped.lifter is not lifter:
                wrapped = self._lifted_initial = (lifter.pmap(self.rollout.initial_train_state, "reset") if self.data_parallel
                                                   else lifter.jit(self.rollout.initial_train_state, "reset"))
            return wrapped(self.device_keys(key)) if self.data_parallel else wrapped(key)
        if not self.data_parallel:
            return self.rollout.initial_train_state(key)
        return jax.pmap(self.rollout.initial_train_state, devices=self.pmap_devices)(self.device_keys(key))

    def load_shards(self, path: Path) -> TrainState:
        template = self.initial_train_state(self.algo.key)
        paths, structure = jax.tree_util.tree_flatten_with_path(template)
        expected = [jax.tree_util.keystr(leaf_path) for leaf_path, _ in paths]
        with np.load(path, allow_pickle=False) as archive:
            # A missing per-step info leaf keeps the value of the fresh template
            missing, _ = check_leaf_names(expected, list(archive.files))
            leaves = [
                leaf if name in missing else jax.device_put_sharded(list(np.asarray(archive[name], dtype=leaf.dtype).reshape(leaf.shape)), self.devices)
                for name, (_, leaf) in zip(expected, paths)
            ]
        del template
        return jax.tree_util.tree_unflatten(structure, leaves)

    def approximate_shards(self, key: jax.Array, reset_key: jax.Array, env_state: Mapping[str, Any] | None) -> TrainState:
        """Do the approximate resume on a data-parallel run, each device at its own curricula."""
        env, rollout, envs_per_device, num_envs = self.env, self.rollout, self.envs_per_device, self.num_envs
        assert env is not None and rollout is not None and self.devices is not None
        local = len(self.devices)
        keys, reset_keys = self.device_keys(key), self.device_keys(reset_key)
        # Restore on the abstract state of a reset and pass the restored leaves to one pmap program
        template = jax.eval_shape(env.reset, reset_keys[0])
        first = jax.process_index() * local if self.processes > 1 else 0
        shares = [device_share(env_state, first + index, envs_per_device, num_envs) if env_state else env_state for index in range(local)]
        if pair_task_module.is_pair(template):
            overrides = [pair_task_module.overrides(template, share, restore_curricula) for share in shares]
        else:
            overrides = [
                {name: value for name, value in restore_curricula(template, share, envs_per_device).internal_state.items()
                 if not isinstance(value, jax.ShapeDtypeStruct)}
                for share in shares
            ]
        overrides = jax.tree.map(lambda *values: np.stack([np.asarray(value) for value in values]), *overrides)
        difficulties = [restored_difficulty(share, envs_per_device) for share in shares]
        difficulty = None if difficulties[0] is None else np.stack([np.asarray(value) for value in difficulties])

        def start(device_key: jax.Array, device_reset_key: jax.Array, device_difficulty: Any, override: Dict[str, Any]) -> TrainState:
            state = env.reset(device_reset_key, difficulty=device_difficulty)
            if pair_task_module.is_pair(state):
                return rollout.initial_train_state(device_key, env_state=pair_task_module.apply_overrides(state, override))
            state = state.replace(internal_state={**state.internal_state, **override})
            if any(name.startswith("mt2_") for name in override):
                state = mt2_activate(state)
            return rollout.initial_train_state(device_key, env_state=state)

        lifter = getattr(self, "lifter", None) if env is self.env else None
        if difficulty is None:
            fn = lambda k, r, o: start(k, r, None, o)  # noqa: E731
            program = lifter.pmap(fn, "approximate reset") if lifter is not None else jax.pmap(fn, devices=self.pmap_devices)
            return program(keys, reset_keys, overrides)
        program = lifter.pmap(start, "approximate reset") if lifter is not None else jax.pmap(start, devices=self.pmap_devices)
        return program(keys, reset_keys, difficulty, overrides)

    def host_value(self, value: Any) -> Any:
        return value[0] if self.data_parallel else value

    def learn(self) -> TrainState:
        assert self.rollout is not None
        train_state = self.start()
        first = int(self.host_value(train_state.iteration))
        total = int(self.algo_config.num_learning_iterations)
        save_interval = int(self.algo_config.save_interval)
        if first >= total:
            logger.warning(f"Nothing to train: the checkpoint is at iteration {first} of {total}")
            self.train_state = train_state
            return train_state
        logger.info(f"Learning iterations {first} to {total - 1}; a checkpoint every {save_interval}")
        self.record_hardware()
        loop_start, clock_base = time.perf_counter(), float(getattr(self, "wall_clock_base_s", 0.0))
        self.wall_clock_s = clock_base
        iteration = first
        pipeline = self.pipeline_collect_allowed()
        fast_metrics = os.environ.get("HOLOSOMA_FAST_METRICS", "0") == "1"
        pending, dispatched_at = None, 0.0
        for iteration in range(first, total):
            if self.trigger is not None and self.trigger_pending and len(self.lr_ladder) > 1:
                train_state = self.train_state = self.drop_learning_rate(iteration, train_state)
            wanted = self.trigger_envs() if self.trigger is not None else self.scheduled_envs(iteration)
            if wanted != self.num_envs:
                snapshot = self.snapshot(train_state)
                train_state = self.train_state = None
                train_state = self.committed(self.regrow(snapshot, iteration, wanted))
                del snapshot
                if self.trigger is not None:
                    self.climbed(iteration, wanted)
            arguments = self.teacher_arguments
            signature = abstract_signature(train_state) if iteration == first else None
            if pending is None:
                started = time.perf_counter()
                collected = jax.block_until_ready(self.collect_phase(train_state))
            else:
                # The clock of a queued collection starts when it was queued
                started, collected, pending = dispatched_at, jax.block_until_ready(pending), None
            collected_at = time.perf_counter()
            train_state, metrics = jax.block_until_ready(self.update_phase(train_state, collected, *arguments))
            finished = time.perf_counter()
            del collected, arguments
            if fast_metrics or pipeline:
                metrics = fetch_metrics(metrics)
            # Queue the next collection now, so the device collects while the host logs and saves
            if pipeline and iteration + 1 < total:
                pending, dispatched_at = self.collect_phase(train_state), time.perf_counter()
            if signature is not None:
                changes = signature_changes(signature, abstract_signature(train_state))
                if changes:
                    logger.warning(f"{len(changes)} train-state leaves changed shape, dtype or weak type in the first iteration, so the "
                                   f"next one compiles both phases again: {'; '.join(changes[:8])}")
                del signature
            self.train_state = train_state
            if self.trigger is not None:
                self.observe_trigger(iteration, metrics, finished - started)
            self.wall_clock_s = clock_base + (time.perf_counter() - loop_start)
            self.log(iteration, train_state, metrics, collected_at - started, finished - collected_at)
            self.poll_train_state_writer()
            if iteration % save_interval == 0:
                self.save(iteration, train_state)
            if iteration in (first, first + 1) or iteration % save_interval == 0:
                from forget_me_not.utils import xla_cache

                xla_cache.publish(reason=f"iteration {iteration}")
        self.save(iteration, train_state)
        self.finish_train_state_writer()
        return train_state

    def pipeline_collect_allowed(self) -> bool:
        """Return whether learn may queue the next collection before the host logs and saves."""
        if os.environ.get("HOLOSOMA_PIPELINE_COLLECT", "0") != "1":
            return False
        blockers = {"num_envs_schedule": bool(self.schedule), "num_envs_trigger": self.trigger is not None, "lr_drop_trigger": len(self.lr_ladder) > 1}
        named = [name for name, on in blockers.items() if on]
        if named:
            logger.info(f"HOLOSOMA_PIPELINE_COLLECT=1 is off for this run ({', '.join(named)} decide between iterations)")
            return False
        logger.info("HOLOSOMA_PIPELINE_COLLECT=1: each next collection is dispatched before the host logs and saves")
        return True

    def sync_learner(self, train_state: TrainState) -> None:
        assert self.algo is not None
        learner = self.algo.learner
        if self.data_parallel:
            train_state = dataclasses.replace(
                train_state, **replica({"actor": train_state.actor, "critic": train_state.critic, "previous_actor": train_state.previous_actor})
            )
        learner.actor_state = train_state.actor
        learner.critic_state = train_state.critic
        learner.previous_actor_state = train_state.previous_actor

    def log(
        self,
        iteration: int,
        train_state: TrainState,
        metrics: Mapping[str, jax.Array],
        collection_time: float,
        learn_time: float,
    ) -> None:
        assert self.algo is not None
        if not self.is_primary:
            return
        clip_sums = metrics.get(CLIP_SUMS_METRIC)
        host_metrics = jax.device_get({name: value for name, value in metrics.items() if name != CLIP_SUMS_METRIC})
        values = {name: float(self.host_value(np.asarray(value))) for name, value in host_metrics.items()}
        algo = self.algo
        self.sync_learner(train_state)
        algo.current_learning_iteration = iteration
        algo.actor_learning_rate = values["actor_learning_rate"]
        algo.critic_learning_rate = values["critic_learning_rate"]

        clip_prefix = getattr(jax_ppo_module, "CLIP_LOG_PREFIX", None)
        loss_dict = {name: values[name] for name in algo.learner.metric_names if not (clip_prefix and name.startswith(clip_prefix))}
        for name in ("policy_rollback", "policy_rollback_count", "policy_rollback_streak"):
            if name in values:
                loss_dict[name] = values[name]

        helper = algo.logging_helper
        helper.collection_time = float(collection_time)
        helper.learn_time = float(learn_time)
        if values.get("finished_episodes", 0.0) > 0:
            helper.rewbuffer.clear()
            helper.rewbuffer.append(values["episode_return"])
            helper.lenbuffer.clear()
            helper.lenbuffer.append(values["episode_length"])
            episode = {name: torch.tensor(value) for name, value in values.items() if name.startswith("rew_")}
            raw_episode = {name: torch.tensor(value) for name, value in values.items() if name.startswith("raw_rew_")}
            if episode:
                helper.ep_infos.append(episode)
            if raw_episode:
                helper.raw_ep_infos.append(raw_episode)
        env_log = {name[len("Env/") :]: torch.tensor(value) for name, value in values.items() if name.startswith("Env/")}
        funnel_log = funnel_shares(values)
        if funnel_log:
            env_log.update({name: torch.tensor(value) for name, value in funnel_log.items()})
        stay_log = stay_shares(values)
        if stay_log:
            env_log.update({name: torch.tensor(value) for name, value in stay_log.items()})
        # Drop the accumulators that the shares are computed from
        env_log = {name: value for name, value in env_log.items() if not name.startswith(LOG_ACC_PREFIX)}
        for extra_log in (overhang_shares(values), torso_drop_shares(values), clamp_amount_shares(values),
                          edge_shares(values), moving_pay_factor_log(values), try_log_shares(values), box_view_shares(values)):
            if extra_log:
                env_log.update({name: torch.tensor(value) for name, value in extra_log.items()})
        own_values = {}
        if pair_task_module.is_pair(getattr(self, "env", None)):
            for prefix in pair_task_module.PREFIXES:
                own = own_values[prefix] = pair_task_module.task_values(values, prefix)
                env_log = {name: value for name, value in env_log.items() if not name.startswith(f"{prefix}_{LOG_ACC_PREFIX}")}
                for extra_log in (funnel_shares(own), stay_shares(own), overhang_shares(own), torso_drop_shares(own),
                                  clamp_amount_shares(own), edge_shares(own), moving_pay_factor_log(own), try_log_shares(own)):
                    if extra_log:
                        env_log.update({f"{prefix}_{name}": torch.tensor(value) for name, value in extra_log.items()})
                env_log[f"{prefix}_finished_episodes"] = torch.tensor(own["finished_episodes"])
        if env_log:
            helper.episode_env_tensors.add(env_log)
        # Quiet sections go to W&B and the writer, and stay out of the console panel
        sections: Dict[str, Dict[str, float]] = {}
        end_causes = end_cause_section(values)
        if end_causes is not None:
            sections[END_CAUSE_SECTION] = end_causes
            helper.quiet_sections = {*getattr(helper, "quiet_sections", set()), END_CAUSE_SECTION}
        end_starts = end_cause_section(values, END_START_PREFIX)
        if end_starts is not None:
            sections[END_START_SECTION] = end_starts
            helper.quiet_sections = {*getattr(helper, "quiet_sections", set()), END_START_SECTION}
        hook = self.env.clip_metrics_hook() if clip_sums is not None and hasattr(self.env, "clip_metrics_hook") else None
        if hook is not None:
            clip_log = hook.host_log(np.asarray(self.host_value(np.asarray(clip_sums))))
            if getattr(algo.learner, "aux_moving_clip", None) is not None:
                clip_log = {**clip_log, **hook.odometry_log(values, jax_ppo_module.CLIP_LOG_PREFIX)}
            if clip_log:
                sections[CLIP_SECTION] = clip_log
                helper.quiet_sections = {*getattr(helper, "quiet_sections", set()), CLIP_SECTION}
        for prefix, own in own_values.items():
            for prefix_in, section in ((END_CAUSE_PREFIX, END_CAUSE_SECTION), (END_START_PREFIX, END_START_SECTION)):
                own_causes = end_cause_section(own, prefix_in)
                if own_causes is not None:
                    sections[f"{section}_{prefix}"] = own_causes
                    helper.quiet_sections = {*getattr(helper, "quiet_sections", set()), f"{section}_{prefix}"}
        algo.extra_sections = sections
        algo.extra_perf = {**getattr(algo, "extra_perf", {}), "samples_per_iteration": float(helper.num_steps_per_env * helper.num_envs * helper.num_gpus),
                           "wall_clock_h": float(getattr(self, "wall_clock_s", 0.0)) / 3600.0}
        algo._post_epoch_logging(iteration, loss_dict)

    def save(self, iteration: int, train_state: TrainState) -> Path | None:
        """Write the checkpoint, the ONNX export and the train state. Return the checkpoint path."""
        assert self.algo is not None and self.env is not None
        algo = self.algo
        worlds = train_state.env_state
        if self.processes > 1:
            from jax.experimental import multihost_utils

            internal = worlds.internal_state
            worlds = SimpleNamespace(
                internal_state={name: multihost_utils.process_allgather(np.asarray(internal[name]), tiled=True) for name in checkpoint_state_keys(internal)}
            )
        if not self.is_primary:
            return None
        self.sync_learner(train_state)
        # Replicated leaves come from device 0, the environments from every device in their order
        replicated = SimpleNamespace(
            key=train_state.key,
            learning_rates=train_state.learning_rates,
            rollback_count=train_state.rollback_count,
            actor_normalizer=train_state.actor_normalizer,
            critic_normalizer=train_state.critic_normalizer,
        )
        if self.data_parallel:
            replicated = SimpleNamespace(**replica(vars(replicated)))
        algo.key = replicated.key
        algo.learning_rates = replicated.learning_rates
        algo.actor_learning_rate, algo.critic_learning_rate = (float(x) for x in np.asarray(replicated.learning_rates))
        algo.current_learning_iteration = iteration
        algo.policy_rollback_count = int(replicated.rollback_count)
        if algo.empirical_normalization:
            algo.actor_obs_normalizer.load_state_dict(_torch_state_dict(normalizer_state_dict(replicated.actor_normalizer)))
            algo.critic_obs_normalizer.load_state_dict(
                _torch_state_dict(normalizer_state_dict(replicated.critic_normalizer))
            )
        # At an iteration boundary the rollback snapshot equals the live actor normalizer
        algo.previous_normalizer_state = deepcopy(algo.actor_obs_normalizer.state_dict())
        algo.jax_env_state = torch_env_state(worlds_in_order(worlds, self.envs_per_device) if self.data_parallel else worlds)

        checkpoint_path = self.log_dir / CHECKPOINT_NAME.format(iteration=iteration)
        infos = {**(self.trigger_infos() or {}), WALL_CLOCK_KEY: float(getattr(self, "wall_clock_s", 0.0))}
        if infos is None:
            algo.save(str(checkpoint_path))
        else:
            algo.save(str(checkpoint_path), infos=infos)
        if self.processes > 1:
            if self.config.training.export_onnx:
                algo.export(str(self.log_dir / ONNX_NAME.format(iteration=iteration)))
            return checkpoint_path
        # Write under a temporary name and move into place, so a reader sees a whole file
        train_state_path = self.log_dir / TRAIN_STATE_NAME
        temporary = train_state_path.with_name(TRAIN_STATE_NAME + ".tmp")
        self.finish_train_state_writer()
        arrays = host_train_state_arrays(train_state)
        self.start_train_state_writer(arrays, temporary, train_state_path, iteration)
        del arrays
        if self.config.training.export_onnx:
            algo.export(str(self.log_dir / ONNX_NAME.format(iteration=iteration)))
        return checkpoint_path

    _train_state_writer: threading.Thread | None = None
    _train_state_written: tuple | None = None
    _train_state_error: BaseException | None = None

    def start_train_state_writer(self, arrays: Mapping[str, np.ndarray], temporary: Path, final: Path, iteration: int) -> None:

        def write() -> None:
            try:
                write_train_state_arrays(temporary, arrays)
                os.replace(temporary, final)
                self._train_state_written = (final, iteration)
            except BaseException as error:  # noqa: BLE001 - re-raised on the training thread
                self._train_state_error = error

        self._train_state_written = self._train_state_error = None
        if os.environ.get("HOLOSOMA_SYNC_TRAIN_STATE") == "1":
            write()
            self._after_train_state_write()
            return
        self._train_state_writer = threading.Thread(target=write, name="train-state-writer", daemon=False)
        self._train_state_writer.start()

    def _after_train_state_write(self) -> None:
        error, written = self._train_state_error, self._train_state_written
        self._train_state_error = self._train_state_written = None
        if error is not None:
            raise RuntimeError("Writing the train state failed") from error
        if written is not None:
            path, iteration = written
            logger.info(f"Saving train state of iteration {iteration} to {path}")
            self.upload_train_state(path)

    def poll_train_state_writer(self) -> None:
        writer = self._train_state_writer
        if writer is not None and not writer.is_alive():
            writer.join()
            self._train_state_writer = None
            self._after_train_state_write()

    def finish_train_state_writer(self) -> None:
        writer = self._train_state_writer
        if writer is not None:
            started = time.perf_counter()
            writer.join()
            waited = time.perf_counter() - started
            if waited > 1.0:
                logger.info(f"Waited {waited:.1f} s for the previous train state write")
        self.poll_train_state_writer()

    def upload_train_state(self, path: Path) -> None:
        import wandb

        if wandb.run is None:
            return
        # policy "now", because "live" would upload again on every change of the file
        wandb.save(str(path), base_path=str(self.log_dir), policy="now")

    def close(self) -> None:
        self.finish_train_state_writer()
        if self.torch_env is not None and hasattr(self.torch_env, "close"):
            try:
                self.torch_env.close()
            except Exception as error:  # noqa: BLE001 - closing the torch environment is best effort
                logger.warning(f"Scaffold environment close failed: {error}")
        close_simulation_app(self.app)


def train_jax_env(config: ExperimentConfig, impl: str = "warp", scaffold_envs: int = 2, num_devices: int = 1) -> Path:
    """Train in the JAX environment from an experiment config. Return the experiment directory."""
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        raise NotImplementedError("multi-GPU training in the JAX environment (pmap) is not implemented")
    from forget_me_not.train_agent import configure_logging, setup_wandb
    from holosoma.utils.common import seeding
    from forget_me_not.utils.logging import save_git_state

    logger_cfg = config.logger
    # Read the process index from the environment, so no device is used before the allocator is set
    primary = int(os.environ.get("HOLOSOMA_PROCESS_ID", "0")) == 0
    wandb_enabled = logger_cfg.type == "wandb" and primary
    timestamp = get_timestamp()
    experiment_dir = get_experiment_dir(logger_cfg, config.training, timestamp, task_name="locomotion")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(log_dir=experiment_dir)
    git_commit_hash = save_git_state(experiment_dir)
    seeding(config.training.seed, torch_deterministic=config.training.torch_deterministic)

    wandb_run_path = setup_wandb(config, experiment_dir, git_commit_hash, timestamp) if wandb_enabled else None
    if wandb_enabled and num_devices > 1:
        import wandb

        wandb.config.update(
            {
                "data_parallel": {
                    "num_devices": num_devices,
                    "envs_per_device": int(config.training.num_envs) // num_devices,
                    "processes": int(os.environ.get("HOLOSOMA_PROCESS_COUNT", "1")),
                }
            },
            allow_val_change=True,
        )
    logger.info(f"Saving config file to {experiment_dir}")
    config_path = experiment_dir / CONFIG_NAME
    config.save_config(str(config_path))
    if wandb_enabled:
        import wandb

        wandb.save(str(config_path), base_path=str(experiment_dir))

    from forget_me_not.utils import xla_cache

    xla_cache.start()
    trainer = JaxEnvTrainer(config, experiment_dir, wandb_run_path, impl=impl, scaffold_envs=scaffold_envs, num_devices=num_devices)
    try:
        trainer.build()
        trainer.learn()
        if wandb_enabled:
            import wandb

            logger.info("Shutting down wandb...")
            wandb.teardown()
    finally:
        trainer.close()
        xla_cache.finish()
    logger.info("Training shutdown complete.")
    return experiment_dir
