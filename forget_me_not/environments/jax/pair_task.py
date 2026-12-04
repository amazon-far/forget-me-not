"""Train one policy on stepping stones without box and with box, half of the environments each."""

from __future__ import annotations

import dataclasses
import functools
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.state import State

PAIR_PARAM = "pair_config"  # path of the yaml of the task without box
FLAG_TERM = "pair_box_task"  # 1 with box, 0 without box
FLAG_VALUE_PARAM = "value"
ZERO_WIDTH_PARAM = "pair_zero_width"
NOBOX_PREFIX, BOX_PREFIX = "pair_nobox", "pair_box"
PREFIXES = (NOBOX_PREFIX, BOX_PREFIX)
PAIR_SECTION = "pair_nobox"  # checkpoint section of the half without box
TASK_INFO_SEP = "|"
ENDED_INFO = "ended"


def pair_config_path(config: Any) -> str | None:
    command = getattr(config, "command", None)
    terms = getattr(command, "setup_terms", None) or {}
    term = terms.get("locomotion_command")
    params = dict((getattr(term, "params", None) or {})) if term is not None else {}
    value = params.get(PAIR_PARAM)
    return None if value is None else str(value)


def is_pair_config(config: Any) -> bool:
    return pair_config_path(config) is not None


def without_pair(config: Any) -> Any:
    """Return the config of stepping stones with box, which is the config without PAIR_PARAM."""
    term = config.command.setup_terms["locomotion_command"]
    params = {name: value for name, value in dict(term.params or {}).items() if name != PAIR_PARAM}
    setup_terms = {**config.command.setup_terms, "locomotion_command": dataclasses.replace(term, params=params)}
    return dataclasses.replace(config, command=dataclasses.replace(config.command, setup_terms=setup_terms))


def resolve_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    for parent in Path(__file__).resolve().parents:
        if (parent / path).is_file():
            return parent / path
    raise FileNotFoundError(f"{PAIR_PARAM}: the no-box task's yaml {path!r} is neither under {os.getcwd()} nor under a parent folder of {__file__}")


def nobox_config(config: Any) -> Any:
    import yaml

    from holosoma.config_types.experiment import ExperimentConfig

    raw = yaml.safe_load(resolve_path(pair_config_path(config)).read_text())
    nobox = ExperimentConfig(**raw)
    if is_pair_config(nobox):
        raise ValueError(f"{PAIR_PARAM}: the no-box task's yaml must not name a pair itself")
    return dataclasses.replace(nobox, training=config.training)


def scaffold_model(config: Any) -> Tuple[Any, Any]:
    """Build a small simulation of the config to get its MuJoCo model. Return (model, env)."""
    from forget_me_not.utils.sim_utils import setup_simulation_environment

    scaffold = dataclasses.replace(config, training=dataclasses.replace(config.training, num_envs=2, headless=True))
    torch_env, _, _ = setup_simulation_environment(scaffold)
    return torch_env.simulator.root_model, torch_env


def flag_term(params: Mapping[str, Any]) -> Callable[..., jax.Array]:
    if FLAG_VALUE_PARAM not in (params or {}):
        raise ValueError(f"{FLAG_TERM} needs its param {FLAG_VALUE_PARAM!r} (1 in the box task's config, 0 in the no-box task's)")
    value = float(params[FLAG_VALUE_PARAM])
    if value not in (0.0, 1.0):
        raise ValueError(f"{FLAG_TERM}: {FLAG_VALUE_PARAM} is 0 or 1, got {value}")

    def term(view: Any, internal_state: Dict[str, Any]) -> jax.Array:
        worlds = internal_state["episode_length"].shape[0]
        return jnp.full((worlds, 1), value, dtype=jnp.float32)

    return term


def zero_term(width: int) -> Callable[..., jax.Array]:
    """Return an observation term of zeros that stands in for a box observation."""
    width = int(width)
    if width <= 0:
        raise ValueError(f"{ZERO_WIDTH_PARAM} must be > 0, got {width}")

    def term(view: Any, internal_state: Dict[str, Any]) -> jax.Array:
        worlds = internal_state["episode_length"].shape[0]
        return jnp.zeros((worlds, width), dtype=jnp.float32)

    return term


def _cat(first: Any, second: Any) -> jax.Array:
    return jnp.concatenate([jnp.asarray(first), jnp.asarray(second)], axis=0)


def _is_world_leaf(value: Any, worlds: int) -> bool:
    shape = getattr(value, "shape", ())
    return len(shape) >= 1 and shape[0] == worlds


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PairState:
    nobox: State
    box: State

    def replace(self, **changes: Any) -> "PairState":
        return dataclasses.replace(self, **changes)

    @property
    def halves(self) -> Tuple[State, State]:
        return self.nobox, self.box

    # Both halves joined along the environment axis, the half without box first
    @functools.cached_property
    def observation(self) -> Dict[str, jax.Array]:
        return {name: _cat(self.nobox.observation[name], self.box.observation[name]) for name in self.box.observation}

    @functools.cached_property
    def actual_next_observation(self) -> Dict[str, jax.Array]:
        return {name: _cat(self.nobox.actual_next_observation[name], self.box.actual_next_observation[name])
                for name in self.box.actual_next_observation}

    @functools.cached_property
    def reward(self) -> jax.Array:
        return _cat(self.nobox.reward, self.box.reward)

    @functools.cached_property
    def terminated(self) -> jax.Array:
        return _cat(self.nobox.terminated, self.box.terminated)

    @functools.cached_property
    def truncated(self) -> jax.Array:
        return _cat(self.nobox.truncated, self.box.truncated)

    @functools.cached_property
    def info(self) -> Dict[str, Any]:
        """Join the infos of both halves and add a zero-padded copy per task as <prefix>|<name>."""
        first, second = self.nobox.info, self.box.info
        n_first, n_second = self.nobox.reward.shape[0], self.box.reward.shape[0]

        def zeros(value: Any, worlds: int) -> jax.Array:
            return jnp.zeros((worlds, *jnp.shape(value)[1:]), dtype=jnp.asarray(value).dtype)

        out: Dict[str, Any] = {}
        for name in dict.fromkeys([*first, *second]):
            a, b = first.get(name), second.get(name)
            if (a is not None and not _is_world_leaf(a, n_first)) or (b is not None and not _is_world_leaf(b, n_second)):
                continue
            out[name] = _cat(a if a is not None else zeros(b, n_first), b if b is not None else zeros(a, n_second))
        for prefix, own, worlds_own, worlds_other, own_first in ((NOBOX_PREFIX, first, n_first, n_second, True),
                                                                   (BOX_PREFIX, second, n_second, n_first, False)):
            for name, value in own.items():
                if not _is_world_leaf(value, worlds_own):
                    continue
                pad = zeros(value, worlds_other)
                out[f"{prefix}{TASK_INFO_SEP}{name}"] = _cat(value, pad) if own_first else _cat(pad, value)
            ones, none = jnp.ones((worlds_own,), dtype=jnp.float32), jnp.zeros((worlds_other,), dtype=jnp.float32)
            out[f"{prefix}{TASK_INFO_SEP}{ENDED_INFO}"] = _cat(ones, none) if own_first else _cat(none, ones)
        return out

    @functools.cached_property
    def internal_state(self) -> Dict[str, Any]:
        first, second = self.nobox.internal_state, self.box.internal_state
        n_first, n_second = self.nobox.reward.shape[0], self.box.reward.shape[0]
        out: Dict[str, Any] = dict(first)
        out.update(second)
        for name in set(first) & set(second):
            a, b = first[name], second[name]
            if (_is_world_leaf(a, n_first) and _is_world_leaf(b, n_second) and jnp.shape(a)[1:] == jnp.shape(b)[1:]
                    and jnp.asarray(a).dtype == jnp.asarray(b).dtype):
                out[name] = _cat(a, b)
        return out


class PairEnv:
    """The first half of the environments runs stepping stones without box, the rest with box."""

    def __init__(self, config: Any, mj_model: Any, num_envs: int, impl: str = "jax", device: Any = None, naconmax: int | None = None,
                 njmax: int | None = None, is_evaluating: bool = False, nobox_model: Any = None):
        from forget_me_not.environments.jax.env import CorridorEnvJax

        if int(num_envs) % 2 != 0 or int(num_envs) < 2:
            raise ValueError(f"{PAIR_PARAM}: the pair splits each device's worlds in two equal halves; {num_envs} is odd")
        self.config = config
        self.num_envs = int(num_envs)
        self.half = self.num_envs // 2
        self.impl = impl
        self.is_evaluating = bool(is_evaluating)
        self.box_config = without_pair(config)
        self.nobox_config = nobox_config(config)
        self._nobox_scaffold = None
        if nobox_model is None:
            nobox_model, self._nobox_scaffold = scaffold_model(self.nobox_config)
        self.nobox_model = nobox_model
        self.mj_model = mj_model
        self.nobox_env = CorridorEnvJax(self.nobox_config, nobox_model, self.half, impl=impl, device=device, is_evaluating=is_evaluating)
        self.box_env = CorridorEnvJax(self.box_config, mj_model, self.half, impl=impl, device=device, naconmax=naconmax, njmax=njmax,
                                      is_evaluating=is_evaluating)
        self.check_flags()

    @property
    def envs(self) -> Tuple[Any, Any]:
        return self.nobox_env, self.box_env

    @property
    def cameras(self) -> Dict[str, Any]:
        return self.box_env.cameras

    @property
    def naconmax(self) -> int:
        return self.box_env.naconmax

    @property
    def njmax(self) -> int:
        return self.box_env.njmax

    @property
    def num_dof(self) -> int:
        return self.box_env.num_dof

    @property
    def dt(self) -> float:
        return self.box_env.dt

    def check_flags(self) -> None:
        for env, value in ((self.nobox_env, 0.0), (self.box_env, 1.0)):
            groups = env.config.observation.groups
            with_flag = [name for name, group in groups.items() if FLAG_TERM in group.terms]
            if not with_flag:
                raise ValueError(f"{PAIR_PARAM}: the {'box' if value else 'no-box'} task's config has no {FLAG_TERM} term")
            for name in with_flag:
                got = float((groups[name].terms[FLAG_TERM].params or {}).get(FLAG_VALUE_PARAM, -1.0))
                if got != value:
                    raise ValueError(f"{PAIR_PARAM}: {FLAG_TERM} in the {'box' if value else 'no-box'} task's {name} is {got}, must be {value}")
        nobox_groups = {name: sorted(group.terms) for name, group in self.nobox_env.config.observation.groups.items()}
        box_groups = {name: sorted(group.terms) for name, group in self.box_env.config.observation.groups.items()}
        if nobox_groups != box_groups:
            raise ValueError(f"{PAIR_PARAM}: the two tasks' observation terms differ: no-box {nobox_groups}, box {box_groups}")

    @staticmethod
    def check_layout(nobox: State, box: State) -> None:
        for field in ("observation", "actual_next_observation"):
            a, b = getattr(nobox, field), getattr(box, field)
            if set(a) != set(b):
                raise ValueError(f"{PAIR_PARAM}: the two tasks' {field} groups differ: {sorted(a)} / {sorted(b)}")
            for name in b:
                if jnp.shape(a[name])[1:] != jnp.shape(b[name])[1:]:
                    raise ValueError(f"{PAIR_PARAM}: {field}[{name!r}] is {jnp.shape(a[name])} in the no-box task, {jnp.shape(b[name])} in the box task")

    def split_difficulty(self, difficulty: Any) -> Tuple[Any, Any]:
        if difficulty is None:
            return None, None
        difficulty = jnp.asarray(difficulty)
        return difficulty[: self.half], difficulty[self.half :]

    def reset(self, key: jax.Array, difficulty: jax.Array | None = None) -> PairState:
        nobox_key, box_key = jax.random.split(key)
        nobox_level, box_level = self.split_difficulty(difficulty)
        nobox = self.nobox_env.reset(nobox_key, difficulty=nobox_level)
        box = self.box_env.reset(box_key, difficulty=box_level)
        self.check_layout(nobox, box)
        return PairState(nobox=nobox, box=box)

    @property
    def wants_policy_mean(self) -> bool:
        return bool(self.nobox_env.wants_policy_mean or self.box_env.wants_policy_mean)

    def step(self, state: PairState, action: jax.Array, policy_mean: jax.Array | None = None) -> PairState:
        if policy_mean is None:
            nobox = self.nobox_env.step(state.nobox, action[: self.half])
            box = self.box_env.step(state.box, action[self.half :])
        else:
            nobox = self.nobox_env.step(state.nobox, action[: self.half], policy_mean=policy_mean[: self.half])
            box = self.box_env.step(state.box, action[self.half :], policy_mean=policy_mean[self.half :])
        return PairState(nobox=nobox, box=box)

    def log_terms(self, state: PairState) -> Dict[str, jax.Array]:
        terms: Dict[str, jax.Array] = {}
        for prefix, env, half in zip(PREFIXES, self.envs, state.halves):
            log_terms = getattr(env, "log_terms", None)
            if log_terms is not None:
                terms.update({f"{prefix}_{name}": value for name, value in log_terms(half).items()})
        from forget_me_not.environments.jax import curriculum as curriculum_module

        levels = [jnp.asarray(half.internal_state[curriculum_module.DIFFICULTY_KEY], dtype=jnp.float32) for half in state.halves]
        terms["corridor_difficulty"] = jnp.mean(jnp.concatenate(levels))
        terms["task_box_worlds"] = jnp.asarray(self.half / self.num_envs, dtype=jnp.float32)
        return terms


def is_pair(env_or_state: Any) -> bool:
    return isinstance(env_or_state, (PairEnv, PairState))


# In the functions below, one is the trainer's function for a single task


def worlds_in_order(state: PairState, envs_per_device: int, one: Callable[..., Any]) -> SimpleNamespace:
    return SimpleNamespace(pair=tuple(one(half, envs_per_device // 2) for half in state.halves))


def halves_of(worlds: Any) -> Tuple[Any, Any]:
    return worlds.pair if isinstance(worlds, SimpleNamespace) and hasattr(worlds, "pair") else worlds.halves


def env_state(worlds: Any, one: Callable[[Any], Dict[str, Any]]) -> Dict[str, Any]:
    nobox, box = halves_of(worlds)
    return {**one(box), PAIR_SECTION: one(nobox)}


def split_env_state(saved: Mapping[str, Any] | None) -> Tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    if not saved:
        return None, None
    box = {name: value for name, value in saved.items() if name != PAIR_SECTION}
    return saved.get(PAIR_SECTION), box


def saved_world_count(saved: Mapping[str, Any] | None, one: Callable[[Any], int | None]) -> int | None:
    nobox, box = split_env_state(saved)
    counts = [one(part) for part in (nobox, box)]
    return None if any(count is None for count in counts) else sum(counts)


def restored_difficulty(saved: Mapping[str, Any] | None, half: int, one: Callable[..., Any]) -> jax.Array | None:
    nobox, box = split_env_state(saved)
    levels = [one(part, half) for part in (nobox, box)]
    if all(level is None for level in levels):
        return None
    return jnp.concatenate([level if level is not None else jnp.zeros((half,), dtype=jnp.float32) for level in levels])


def restore(state: PairState, saved: Mapping[str, Any] | None, one: Callable[..., State]) -> PairState:
    nobox_part, box_part = split_env_state(saved)
    nobox, box = state.halves
    return PairState(nobox=one(nobox, nobox_part, int(nobox.reward.shape[0])), box=one(box, box_part, int(box.reward.shape[0])))


def device_share(saved: Mapping[str, Any] | None, device: int, envs_per_device: int, num_envs: int, one: Callable[..., Any]) -> Any:
    if not saved:
        return saved
    nobox, box = split_env_state(saved)
    out = dict(one(box, device, envs_per_device // 2, num_envs // 2))
    if nobox is not None:
        out[PAIR_SECTION] = one(nobox, device, envs_per_device // 2, num_envs // 2)
    return out


def overrides(template: PairState, share: Mapping[str, Any] | None, one: Callable[..., State]) -> Dict[str, Dict[str, Any]]:
    """Return the internal-state values that restore sets, per half."""
    restored = restore(template, share, one)
    return {half: {name: value for name, value in getattr(restored, half).internal_state.items() if not isinstance(value, jax.ShapeDtypeStruct)}
            for half in ("nobox", "box")}


def apply_overrides(state: PairState, override: Mapping[str, Mapping[str, Any]]) -> PairState:
    return PairState(nobox=state.nobox.replace(internal_state={**state.nobox.internal_state, **override.get("nobox", {})}),
                     box=state.box.replace(internal_state={**state.box.internal_state, **override.get("box", {})}))


def task_values(values: Mapping[str, float], prefix: str, info_names: Any = None) -> Dict[str, float]:
    """Return the metrics of one task, scaled as in a run of that task alone."""
    out: Dict[str, float] = {}
    env_prefix = f"Env/{prefix}_"
    for name, value in values.items():
        if name.startswith(env_prefix):
            out["Env/" + name[len(env_prefix):]] = value
    share = float(values.get(f"{prefix}{TASK_INFO_SEP}{ENDED_INFO}", 0.0))
    info_prefix = f"{prefix}{TASK_INFO_SEP}"
    for name, value in values.items():
        if name.startswith(info_prefix) and name != f"{prefix}{TASK_INFO_SEP}{ENDED_INFO}":
            out[name[len(info_prefix):]] = float(value) / share if share > 0.0 else 0.0
    out["finished_episodes"] = float(values.get("finished_episodes", 0.0)) * share
    return out
