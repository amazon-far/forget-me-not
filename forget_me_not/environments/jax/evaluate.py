from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger

from forget_me_not.environments.jax import commands as commands_module
from forget_me_not.environments.jax.rollout import Normalizer, normalize, normalizer_from_state_dict
from forget_me_not.environments.jax.state import State

# (observation, hidden, previous_done, key) -> (actions, hidden)
Policy = Callable[[Dict[str, jax.Array], jax.Array, jax.Array, jax.Array], Tuple[jax.Array, jax.Array]]

DEFAULT_LEVELS: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SweepCounts:
    """Evaluation counters. Every array has one row per curriculum difficulty."""

    episodes: jax.Array
    successes: jax.Array
    forward_successes: jax.Array
    timeouts: jax.Array
    episode_steps: jax.Array
    returns: jax.Array | None = None  # episodes that started the way back
    turned: jax.Array | None = None
    carried: jax.Array | None = None
    end_causes: jax.Array | None = None
    event_steps: jax.Array | None = None
    event_counts: jax.Array | None = None
    strict_successes: jax.Array | None = None
    release_sum: jax.Array | None = None
    release_count: jax.Array | None = None
    release_max: jax.Array | None = None
    size_episodes: jax.Array | None = None
    size_successes: jax.Array | None = None
    size_strict: jax.Array | None = None
    size_range: jax.Array | None = None
    departed: jax.Array | None = None  # episodes that left the second platform
    departed_home: jax.Array | None = None


DEPARTED_STATE_KEY = "command_departed"


def init_counts(num_levels: int, extended: bool = False, end_causes: int | None = None, paired: bool = False,
                size_bins: Tuple[float, float, int] | None = None, departure: bool = False) -> SweepCounts:
    zeros = jnp.zeros((num_levels,), dtype=jnp.int32)
    extra = (zeros, zeros, zeros) if extended else (None, None, None)
    ends = (None, None, None)
    if end_causes is not None:
        ends = (jnp.zeros((num_levels, int(end_causes) + EXTRA_CAUSES, len(LEGS)), dtype=jnp.int32),
                jnp.zeros((num_levels, len(EVENTS)), dtype=jnp.int32), jnp.zeros((num_levels, len(EVENTS)), dtype=jnp.int32))
    counts = SweepCounts(zeros, zeros, zeros, zeros, jnp.zeros((num_levels,), dtype=jnp.float32), *extra, *ends)
    if paired:
        counts = dataclasses.replace(counts, strict_successes=zeros, release_sum=jnp.zeros((num_levels,), dtype=jnp.float32),
                                     release_count=zeros, release_max=jnp.full((num_levels,), -jnp.inf, dtype=jnp.float32))
    if size_bins is not None:
        low, high, bins = size_bins
        sized = jnp.zeros((num_levels, len(SIZE_SIDES), int(bins)), dtype=jnp.int32)
        counts = dataclasses.replace(counts, size_episodes=sized, size_successes=sized, size_strict=sized if paired else None,
                                     size_range=jnp.asarray([low, high], dtype=jnp.float32))
    if departure:
        counts = dataclasses.replace(counts, departed=zeros, departed_home=zeros)
    return counts


# Box sides in the box frame: x points forward, y runs between the hands, z points up
SIZE_SIDES: Tuple[str, ...] = ("depth", "width", "height")
SIZE_BINS = 4


def size_bin_setup(env: Any) -> Tuple[np.ndarray, float, float] | None:
    """Return (base half sizes, lowest scale, highest scale), or None when the box size is fixed."""
    pickup = getattr(env, "pickup", None)
    scale_range = None if pickup is None else pickup.params.size_scale_range
    if scale_range is None or not float(scale_range[1]) > float(scale_range[0]):
        return None
    from forget_me_not.environments.jax.pickup import base_half_of  # noqa: PLC0415

    return np.asarray(base_half_of(pickup), dtype=np.float32), float(scale_range[0]), float(scale_range[1])


def size_bin_index(half: jax.Array, base: jax.Array, size_range: jax.Array, bins: int) -> jax.Array:
    low, high = size_range[0], size_range[1]
    return jnp.clip(jnp.floor((half / base - low) / (high - low) * bins + 1e-4), 0, bins - 1).astype(jnp.int32)


# Parts of the round trip, indexed by the command phase
LEGS: Tuple[str, ...] = ("out", "wait", "back", "home")
EVENTS: Tuple[str, ...] = ("far_platform", "return_start", "home")


EXTRA_CAUSES = 3  # timeout, home, unplaced
PLACED_KEY = "pickup_placed"  # the box is placed and released


def end_cause_labels(term_names: Sequence[str]) -> Tuple[str, ...]:
    return ("nonfinite", *(str(name) for name in term_names), "timeout", "home", "unplaced")


def end_cause_code(terminated: jax.Array, truncated: jax.Array, phase: jax.Array, cause: jax.Array, num_terms: int,
                   placed: jax.Array | None = None) -> jax.Array:
    home = truncated & (phase == 3)
    code = jnp.where(home, num_terms + 2, num_terms + 1)
    if placed is not None:
        code = jnp.where(home & ~placed, num_terms + 3, code)
    return jnp.where(terminated, jnp.clip(cause, 0, num_terms), code).astype(jnp.int32)


def advance_events(events: jax.Array, internal_state: Mapping[str, jax.Array], done: jax.Array) -> jax.Array:
    """Store the first time step of each event of the running episode, with -1 before the event."""
    phase = internal_state[commands_module.PHASE_KEY]
    length = internal_state["episode_length"].astype(jnp.int32)
    reached = phase[:, None] >= jnp.arange(1, len(EVENTS) + 1, dtype=phase.dtype)[None, :]
    events = jnp.where((events < 0) & reached, length[:, None], events)
    return jnp.where(done[:, None], -1, events)


def end_cause_counts(table: Any, term_names: Sequence[str]) -> Dict[str, int]:
    table = np.asarray(table)
    labels = end_cause_labels(term_names) if len(term_names) + EXTRA_CAUSES == table.shape[0] else tuple(f"cause{code}" for code in range(table.shape[0]))
    return {f"{labels[code]}@{LEGS[leg]}": int(table[code, leg]) for code in range(table.shape[0]) for leg in range(table.shape[1])
            if int(table[code, leg])}


def event_times(steps: Any, counts: Any, dt: float) -> Tuple[Dict[str, float | None], Dict[str, int]]:
    steps, counts = np.asarray(steps), np.asarray(counts)
    times = {f"{name}_s": (float(steps[k]) / int(counts[k]) * float(dt) if int(counts[k]) else None) for k, name in enumerate(EVENTS)}
    return times, {name: int(counts[k]) for k, name in enumerate(EVENTS)}


# reversal clears the actor's memory when the way back starts, newcorridor draws new stones then
ABLATIONS = ("reversal", "newcorridor")


NEW_CORRIDOR_CANDIDATES = 32


def level_indices(num_envs: int, num_levels: int) -> jax.Array:
    return jnp.arange(num_envs, dtype=jnp.int32) % num_levels


def record(
    counts: SweepCounts,
    level_index: jax.Array,
    before: Mapping[str, jax.Array],
    terminated: jax.Array,
    truncated: jax.Array,
    eligible: jax.Array | None = None,
    cause: jax.Array | None = None,
    events: jax.Array | None = None,
    paired: Mapping[str, jax.Array] | None = None,
    size_bin: jax.Array | None = None,
) -> SweepCounts:
    """Add the episodes that end at this time step. before is the internal state before the step."""
    done = terminated | truncated
    episode_length = before["episode_length"] + 1
    completed = done & (episode_length > 0) & ~before[commands_module.STARTED_BACKWARD_KEY]
    if eligible is not None:
        completed = completed & eligible
    phase = before[commands_module.PHASE_KEY]

    def add(total: jax.Array, value: jax.Array) -> jax.Array:
        return total.at[level_index].add(jnp.where(completed, value, 0).astype(total.dtype))

    turned = before.get(commands_module.TURNED_KEY)
    carried = before.get("carry_box_attached")
    placed = before.get(PLACED_KEY)
    success = (phase == 3) if placed is None else ((phase == 3) & placed)
    # An episode that ends with success is truncated too, and it is no timeout
    timed_out = (truncated & (phase != 3)) if commands_module.HOME_STEPS_KEY in before else truncated
    end_causes, event_steps, event_counts = counts.end_causes, counts.event_steps, counts.event_counts
    if end_causes is not None:
        if cause is None or events is None:
            raise ValueError("record: counts with end causes need the step's end cause and the episodes' event steps")
        code = end_cause_code(terminated, truncated, phase, cause, end_causes.shape[1] - EXTRA_CAUSES, placed)
        leg = jnp.clip(phase, 0, len(LEGS) - 1).astype(jnp.int32)
        end_causes = end_causes.at[level_index, code, leg].add(completed.astype(end_causes.dtype))
        reached = completed[:, None] & (events >= 0)
        event_steps = event_steps.at[level_index].add(jnp.where(reached, events, 0).astype(event_steps.dtype))
        event_counts = event_counts.at[level_index].add(reached.astype(event_counts.dtype))
    strict_successes, release_sum, release_count, release_max = counts.strict_successes, counts.release_sum, counts.release_count, counts.release_max
    if strict_successes is not None:
        if paired is None:
            raise ValueError("record: counts with the paired reading need the step's paired accumulators")
        strict_successes = add(strict_successes, success & ~paired["strict_dropped"])
        height = paired["release_dz"]
        measured = completed & success & jnp.isfinite(height)
        release_sum = release_sum.at[level_index].add(jnp.where(measured, height, 0.0))
        release_count = release_count.at[level_index].add(measured.astype(release_count.dtype))
        release_max = release_max.at[level_index].max(jnp.where(measured, height, -jnp.inf))
    size_episodes, size_successes, size_strict = counts.size_episodes, counts.size_successes, counts.size_strict
    if size_episodes is not None:
        if size_bin is None:
            raise ValueError("record: counts with the box size bins need the step's size bins")
        onehot = jax.nn.one_hot(size_bin, size_episodes.shape[-1], dtype=jnp.int32)

        def add_sized(total: jax.Array, value: jax.Array) -> jax.Array:
            return total.at[level_index].add(onehot * (completed & value)[:, None, None].astype(jnp.int32))

        size_episodes = add_sized(size_episodes, jnp.ones_like(completed))
        size_successes = add_sized(size_successes, success)
        if size_strict is not None:
            if paired is None:
                raise ValueError("record: the strict size bins need the step's paired accumulators")
            size_strict = add_sized(size_strict, success & ~paired["strict_dropped"])
    departed, departed_home = counts.departed, counts.departed_home
    if departed is not None:
        left = before[DEPARTED_STATE_KEY]
        departed, departed_home = add(departed, left), add(departed_home, left & success)
    return SweepCounts(
        episodes=add(counts.episodes, jnp.ones_like(phase)),
        successes=add(counts.successes, success),
        forward_successes=add(counts.forward_successes, phase >= 1),
        timeouts=add(counts.timeouts, timed_out),
        episode_steps=add(counts.episode_steps, episode_length),
        returns=None if counts.returns is None else add(counts.returns, phase >= 2),
        turned=None if counts.turned is None else add(counts.turned, (phase == 3) if turned is None else ((phase >= 2) & turned) | (phase == 3)),
        carried=None if counts.carried is None else add(counts.carried, jnp.zeros_like(phase, dtype=bool) if carried is None else carried),
        end_causes=end_causes,
        event_steps=event_steps,
        event_counts=event_counts,
        strict_successes=strict_successes,
        release_sum=release_sum,
        release_count=release_count,
        release_max=release_max,
        size_episodes=size_episodes,
        size_successes=size_successes,
        size_strict=size_strict,
        size_range=counts.size_range,
        departed=departed,
        departed_home=departed_home,
    )


def size_bin_rows(counts: SweepCounts, index: int) -> Dict[str, Any]:
    low, high = (float(v) for v in np.asarray(counts.size_range))
    bins = int(np.asarray(counts.size_episodes).shape[-1])
    out: Dict[str, Any] = {"edges": [round(low + (high - low) * k / bins, 6) for k in range(bins + 1)]}
    for side, name in enumerate(SIZE_SIDES):
        entry = {"episodes": [int(v) for v in np.asarray(counts.size_episodes)[index, side]],
                 "successes": [int(v) for v in np.asarray(counts.size_successes)[index, side]]}
        if counts.size_strict is not None:
            entry["strict_successes"] = [int(v) for v in np.asarray(counts.size_strict)[index, side]]
        out[name] = entry
    return out


def sweep_rows(counts: SweepCounts, levels: Sequence[float], dt: float, term_names: Sequence[str] = ()) -> List[Dict[str, float]]:
    rows = []
    for index, level in enumerate(levels):
        episodes = int(np.asarray(counts.episodes)[index])
        n = max(episodes, 1)
        row = {
            "difficulty": float(level),
            "episodes": episodes,
            "round_trip_success_rate": float(np.asarray(counts.successes)[index]) / n,
            "forward_success_rate": float(np.asarray(counts.forward_successes)[index]) / n,
            "timeout_rate": float(np.asarray(counts.timeouts)[index]) / n,
            "mean_episode_length_s": float(np.asarray(counts.episode_steps)[index]) / n * dt,
        }
        if counts.returns is not None:
            returns = float(np.asarray(counts.returns)[index])
            row["return_start_rate"] = returns / n
            row["turn_done_rate"] = float(np.asarray(counts.turned)[index]) / n
            row["box_carried_rate"] = float(np.asarray(counts.carried)[index]) / n
            row["conditional_return_success"] = float(np.asarray(counts.successes)[index]) / max(returns, 1.0)
        if counts.end_causes is not None:
            row["successes"] = int(np.asarray(counts.successes)[index])
            row["forward_successes"] = int(np.asarray(counts.forward_successes)[index])
            row["end_causes"] = end_cause_counts(np.asarray(counts.end_causes)[index], term_names)
            row["event_times"], row["event_counts"] = event_times(np.asarray(counts.event_steps)[index], np.asarray(counts.event_counts)[index], dt)
        if counts.strict_successes is not None:
            row["strict_successes"] = int(np.asarray(counts.strict_successes)[index])
            measured = int(np.asarray(counts.release_count)[index])
            row["release_height_m"] = ({"mean": float(np.asarray(counts.release_sum)[index]) / measured,
                                        "max": float(np.asarray(counts.release_max)[index]), "n": measured} if measured else None)
        if counts.size_episodes is not None:
            row["size_bins"] = size_bin_rows(counts, index)
        if counts.departed is not None:
            row["departures"] = {"departed": int(np.asarray(counts.departed)[index]), "home": int(np.asarray(counts.departed_home)[index])}
        rows.append(row)
    return rows


def log_rows(rows: Sequence[Mapping[str, float]]) -> None:
    for row in rows:
        logger.info(
            f"difficulty {row['difficulty']:.2f}: {row['episodes']} episodes, round trip {row['round_trip_success_rate']:.3f}, "
            f"forward {row['forward_success_rate']:.3f}, timeout {row['timeout_rate']:.3f}, "
            f"mean length {row['mean_episode_length_s']:.1f} s"
        )


def inference_policy(
    learner: Any, actor_parameters: Any, actor_normalizer: Normalizer | None, actor_obs_keys: Sequence[str], stochastic: bool = False
) -> Policy:
    keys = tuple(actor_obs_keys)

    def bind(params: Tuple[Any, Normalizer | None]) -> Policy:
        actor_parameters, actor_normalizer = params

        def policy(observation: Dict[str, jax.Array], hidden: jax.Array, previous_done: jax.Array, key: jax.Array):
            raw = observation[keys[0]] if len(keys) == 1 else jnp.concatenate([observation[name] for name in keys], axis=-1)
            actor_obs = raw if actor_normalizer is None else normalize(actor_normalizer, raw)
            hidden = hidden * (~previous_done[:, None])
            mean, log_std, hidden = learner.distribution(actor_parameters, actor_obs, hidden, key=key)
            if stochastic:
                mean = mean + jnp.exp(log_std) * jax.random.normal(jax.random.fold_in(key, 7), mean.shape, dtype=mean.dtype)
            return mean, hidden

        policy.params = params
        policy.rebind = bind
        return policy

    return bind((actor_parameters, actor_normalizer))


def jit_with_params(fn: Callable[..., Any], policy: Any) -> Callable[..., Any]:
    """Jit fn(carry, policy) and pass the weights of the policy as an argument, not as constants."""
    params = getattr(policy, "params", None)
    rebind = getattr(policy, "rebind", None)
    if params is None or rebind is None:
        jitted = jax.jit(lambda carry: fn(carry, policy))
        return jitted
    jitted = jax.jit(lambda carry, p: fn(carry, rebind(p)))
    return lambda carry: jitted(carry, params)


def zero_policy(num_actions: int) -> Policy:
    def policy(observation: Dict[str, jax.Array], hidden: jax.Array, previous_done: jax.Array, key: jax.Array):
        num_envs = next(iter(observation.values())).shape[0]
        return jnp.zeros((num_envs, num_actions)), hidden

    return policy


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SweepCarry:
    state: State
    hidden: jax.Array
    previous_done: jax.Array
    key: jax.Array
    counts: SweepCounts
    finished: jax.Array | None = None
    ablated: jax.Array | None = None
    events: jax.Array | None = None
    frozen: jax.Array | None = None  # held depth image, NaN before the way back
    paired: Dict[str, jax.Array] | None = None


BLIND_PAST_BOX_VALUE = 0.1  # depth at or above this value is past the box
# Value of a hidden pixel: far is the maximum depth, near is the largest depth on the box
BLIND_FILLS = ("far", "near")


@dataclasses.dataclass(frozen=True)
class SweepOptions:
    first_episode_only: bool = False
    ablate: str | None = None
    blind_past_box: bool = False
    blind_return: bool = False  # blind_past_box only on the way back
    blind_fill: str = "far"
    freeze_return: bool = False
    end_causes: bool = False
    depth_slice: Tuple[str, int, int] | None = None
    depth_planes: Tuple[int, bool] | None = None
    penalty_scale: float | None = None

    def __post_init__(self) -> None:
        if self.penalty_scale is not None and not 0.0 <= float(self.penalty_scale) <= 1.0:
            raise ValueError(f"penalty_scale is the curriculum's scale in [0, 1], got {self.penalty_scale}")
        if self.ablate is not None and self.ablate not in ABLATIONS:
            raise ValueError(f"the JAX sweep ablates {ABLATIONS}, not {self.ablate!r}")
        if self.blind_fill not in BLIND_FILLS:
            raise ValueError(f"blind_fill is one of {BLIND_FILLS}, not {self.blind_fill!r}")
        if self.freeze_return and (self.blind_past_box or self.blind_return):
            raise ValueError("freeze_return and the blind options are two different reads of the camera: one at a time")


def resolve_depth_slice(env: Any, state: State, options: SweepOptions) -> SweepOptions:
    if not (options.blind_past_box or options.blind_return or options.freeze_return) or options.depth_slice is not None:
        return options
    if getattr(env, "carry_box", None) is None and getattr(env, "pickup", None) is None and not (options.blind_return or options.freeze_return):
        raise ValueError("blind_past_box needs a carried box")
    group = "actor_obs" if "actor_obs" in env.observation_groups else next(iter(env.observation_groups))
    raw = env.raw_observation_terms(state.mjx_model, state.data, state.internal_state)[group]
    offset = 0
    for term in env.observation_groups[group].terms:
        if not term.implemented:
            continue
        size = int(raw[term.name].shape[-1])
        if term.name == "camera_depth":
            params = dict(getattr(env.config.observation.groups[group].terms["camera_depth"], "params", None) or {})
            valid, rgb = bool(params.get("valid_channel", False)), bool(params.get("rgb", False))
            planes = 1 + int(valid) + 3 * int(rgb)
            return dataclasses.replace(options, depth_slice=(group, offset, size), depth_planes=(size // planes, valid))
        offset += size
    raise ValueError("blind_past_box needs a camera_depth term in the actor's observation (the oracle has none)")


def blind_past_box(observation: Dict[str, jax.Array], internal_state: Dict[str, Any], depth_slice: Tuple[str, int, int],
                   fill: str = "far", only: jax.Array | None = None, planes: Tuple[int, bool] | None = None) -> Dict[str, jax.Array]:
    """Hide every depth pixel that sees past the carried box in the actor's observation."""
    group, start, size = depth_slice
    plane = size if planes is None else int(planes[0])
    obs = observation[group]
    depth = obs[:, start : start + plane]
    if "carry_box_attached" in internal_state:
        attached = internal_state["carry_box_attached"][:, None]
        past = depth >= BLIND_PAST_BOX_VALUE
    elif "pickup_picked" in internal_state:
        attached = (internal_state["pickup_picked"] & ~internal_state["pickup_placed"])[:, None]
        past = depth >= BLIND_PAST_BOX_VALUE
    else:
        attached = jnp.ones((depth.shape[0], 1), dtype=bool)
        past = jnp.ones_like(depth, dtype=bool)
        fill = "far"
    if only is not None:
        attached = attached & only[:, None]
    if fill == "far":
        value = jnp.ones_like(depth)
    elif fill == "near":
        value = jnp.broadcast_to(jnp.max(jnp.where(past, 0.0, depth), axis=-1, keepdims=True), depth.shape)
    else:
        raise ValueError(f"blind_past_box: fill is one of {BLIND_FILLS}, not {fill!r}")
    hidden = attached & past
    out = obs.at[:, start : start + plane].set(jnp.where(hidden, value, depth))
    if planes is not None and planes[1]:
        valid = obs[:, start + plane : start + 2 * plane]
        out = out.at[:, start + plane : start + 2 * plane].set(jnp.where(hidden, 0.0, valid))
    return {**observation, group: out}


def freeze_camera(observation: Dict[str, jax.Array], returning: jax.Array, frozen: jax.Array,
                  depth_slice: Tuple[str, int, int]) -> Tuple[Dict[str, jax.Array], jax.Array]:
    """Hold the depth image of the first time step of the way back until the episode ends."""
    group, start, size = depth_slice
    obs = observation[group]
    depth = obs[:, start : start + size]
    unset = jnp.isnan(frozen[:, 0])
    frozen = jnp.where((returning & unset)[:, None], depth, frozen)
    depth = jnp.where(returning[:, None], frozen, depth)
    return {**observation, group: obs.at[:, start : start + size].set(depth)}, frozen


def new_stones(env: Any, state: State, mask: jax.Array, key: jax.Array) -> State:
    """Draw new stones for the environments in mask at the same curriculum difficulty."""
    from forget_me_not.environments.jax import curriculum as curriculum_module
    from forget_me_not.environments.jax.terrain import FIRST_STONE, HIDDEN_STONE_HALF, HIDDEN_STONE_TOP

    terrain, n = env.terrain, env.num_envs
    difficulty = state.internal_state[curriculum_module.DIFFICULTY_KEY]
    old_pos, old_half = terrain.read_boxes(state.mjx_model, n)
    count = terrain.column_count(state.mjx_model, n) if getattr(terrain, "columns_min", None) is not None else None
    best_pos, best_half, best_gap = old_pos, old_half, jnp.full((n,), jnp.inf)
    for index in range(NEW_CORRIDOR_CANDIDATES):
        stone_key, path_key = jax.random.split(jax.random.fold_in(key, index))
        path_noise = terrain.sample_path_noise(path_key, n)
        if count is not None:
            # Keep the number of stone columns so that the second platform keeps its x position
            choices = terrain.num_columns - terrain.columns_min + 1
            path_noise = path_noise.at[:, 3 + terrain.num_columns].set((count - terrain.columns_min + 0.5) / choices)
        pos, half = terrain.generate(difficulty, terrain.sample_noise(stone_key, n), path_noise)
        # Keep the draw whose second platform is nearest to the old one
        gap = jnp.abs(pos[:, 2, 1] - old_pos[:, 2, 1])
        better = gap < best_gap
        best_pos = jnp.where(better[:, None, None], pos, best_pos)
        best_half = jnp.where(better[:, None, None], half, best_half)
        best_gap = jnp.where(better, gap, best_gap)
    stones_pos, stones_half = best_pos[:, FIRST_STONE:], best_half[:, FIRST_STONE:]
    if count is not None:
        hidden = (jnp.arange(terrain.num_stones) // terrain.stone_rows)[None, :] >= count[:, None]
        parked = jnp.stack((old_pos[:, 2, 0], old_pos[:, 2, 1], jnp.full((n,), HIDDEN_STONE_TOP - HIDDEN_STONE_HALF)), axis=-1)
        stones_pos = jnp.where(hidden[:, :, None], parked[:, None, :], stones_pos)
        stones_half = jnp.where(hidden[:, :, None], HIDDEN_STONE_HALF, stones_half)
    positions = jnp.where(mask[:, None, None], jnp.concatenate([old_pos[:, :FIRST_STONE], stones_pos], axis=1), old_pos)
    half_sizes = jnp.where(mask[:, None, None], jnp.concatenate([old_half[:, :FIRST_STONE], stones_half], axis=1), old_half)
    state = state.replace(mjx_model=terrain.write_model(state.mjx_model, positions, half_sizes),
                          data=terrain.write_geom_xpos(state.data, positions))
    moving = getattr(env, "moving_stones", None)
    if moving is not None:
        from forget_me_not.environments.jax import moving_stones as moving_stones_module

        internal_state = dict(state.internal_state)
        motion = moving_stones_module.MovingStones.from_internal_state(internal_state)
        centre = jnp.where(mask[:, None], positions[:, FIRST_STONE : FIRST_STONE + moving.num_stones, 1], motion[moving_stones_module.CENTRE_KEY])
        motion = {**motion, moving_stones_module.CENTRE_KEY: centre.astype(motion[moving_stones_module.CENTRE_KEY].dtype)}
        internal_state.update(motion)
        mjx_model, data = moving.place(state.mjx_model, state.data, motion)
        state = state.replace(mjx_model=mjx_model, data=data, internal_state=internal_state)
    return state


def sweep_step(env: Any, policy: Policy, level_index: jax.Array, carry: SweepCarry, options: SweepOptions = SweepOptions()) -> SweepCarry:
    key, policy_key, corridor_key = jax.random.split(carry.key, 3)
    observation = carry.state.observation
    if options.blind_past_box or options.blind_return:
        if options.depth_slice is None:
            raise ValueError("blind_past_box: resolve_depth_slice(env, state, options) first")
        internal = carry.state.internal_state
        only = None if options.blind_past_box else internal[commands_module.PHASE_KEY] >= 2
        observation = blind_past_box(observation, internal, options.depth_slice, options.blind_fill, only=only, planes=options.depth_planes)
    frozen = carry.frozen
    if options.freeze_return:
        if options.depth_slice is None or frozen is None:
            raise ValueError("freeze_return: resolve_depth_slice(env, state, options) and the carry's frozen image first")
        observation, frozen = freeze_camera(observation, carry.state.internal_state[commands_module.PHASE_KEY] >= 2, frozen,
                                            options.depth_slice)
    actions, hidden = policy(observation, carry.hidden, carry.previous_done, policy_key)
    before = carry.state.internal_state
    after = env.step(carry.state, actions)
    done = after.terminated | after.truncated
    eligible = None if carry.finished is None else ~carry.finished
    cause = None
    if carry.counts.end_causes is not None:
        from forget_me_not.environments.jax.terminations import END_CAUSE_KEY

        cause = after.internal_state[END_CAUSE_KEY]
    paired = None
    if carry.paired is not None:
        from forget_me_not.environments.jax import pickup as pickup_module

        paired = pickup_module.paired_step(carry.paired, before[PLACED_KEY], after.internal_state)
    size_bin = None
    if carry.counts.size_episodes is not None:
        from forget_me_not.environments.jax.pickup import HALF_KEY

        setup = size_bin_setup(env)
        size_bin = size_bin_index(before[HALF_KEY], jnp.asarray(setup[0]), carry.counts.size_range, carry.counts.size_episodes.shape[-1])
    counts = record(carry.counts, level_index, before, after.terminated, after.truncated, eligible, cause=cause, events=carry.events,
                    paired=paired, size_bin=size_bin)
    events = None if carry.events is None else advance_events(carry.events, after.internal_state, done)
    finished = None if carry.finished is None else carry.finished | done
    ablated = carry.ablated
    if options.ablate is not None:
        fired = (after.internal_state[commands_module.PHASE_KEY] == 2) & (before[commands_module.PHASE_KEY] < 2) & ~done
        if options.ablate == "newcorridor":
            after = new_stones(env, after, fired, corridor_key)
        else:
            hidden = jnp.where(fired[:, None], 0.0, hidden)
        ablated = ablated + jnp.sum(fired).astype(jnp.int32)
    if frozen is not None:
        frozen = jnp.where(done[:, None], jnp.nan, frozen)
    if paired is not None:
        from forget_me_not.environments.jax import pickup as pickup_module

        paired = pickup_module.paired_reset(paired, done)
    return SweepCarry(state=after, hidden=hidden, previous_done=done, key=key, counts=counts, finished=finished, ablated=ablated,
                      events=events, frozen=frozen, paired=paired)


def _paired(env: Any, state: State) -> bool:
    """Return whether the environment writes the drop tests and the release height of the box."""
    from forget_me_not.environments.jax import pickup as pickup_module

    return getattr(env, "pickup", None) is not None and pickup_module.RELEASE_READ_KEY in state.internal_state


def _size_bins(env: Any, options: "SweepOptions") -> Tuple[float, float, int] | None:
    setup = size_bin_setup(env) if options.end_causes else None
    return None if setup is None else (setup[1], setup[2], SIZE_BINS)


def _paired_init(env: Any, state: State) -> Dict[str, jax.Array] | None:
    from forget_me_not.environments.jax import pickup as pickup_module

    return pickup_module.paired_init(env.num_envs) if _paired(env, state) else None


def start_sweep(env: Any, levels: Sequence[float], key: jax.Array, hidden_dim: int, options: SweepOptions = SweepOptions()) -> Tuple[SweepCarry, jax.Array]:
    if not getattr(env, "is_evaluating", False):
        raise ValueError("the evaluation sweep needs an environment built with is_evaluating=True")
    level_index = level_indices(env.num_envs, len(levels))
    difficulty = jnp.asarray(np.asarray(levels, dtype=np.float32))[level_index]
    key, reset_key = jax.random.split(key)
    state = env.reset(reset_key, difficulty=difficulty)
    if options.penalty_scale is not None:
        from forget_me_not.environments.jax.curriculum import PENALTY_SCALE_KEY

        internal_state = dict(state.internal_state)
        internal_state[PENALTY_SCALE_KEY] = jnp.full_like(internal_state[PENALTY_SCALE_KEY], float(options.penalty_scale))
        state = state.replace(internal_state=internal_state)
    num_terms = None
    if options.end_causes:
        from forget_me_not.environments.jax.terminations import END_CAUSE_KEY

        if END_CAUSE_KEY not in state.internal_state:
            raise ValueError(f"end_causes: the environment writes no {END_CAUSE_KEY!r} (an evaluating CorridorEnvJax does)")
        num_terms = len(env.termination_spec.terms)
    carry = SweepCarry(
        state=state,
        hidden=jnp.zeros((env.num_envs, hidden_dim), dtype=jnp.float32),
        previous_done=jnp.zeros((env.num_envs,), dtype=bool),
        key=key,
        counts=init_counts(len(levels), extended=bool(getattr(getattr(env, "command_spec", None), "return_turn", False))
                           or getattr(env, "carry_box", None) is not None, end_causes=num_terms, paired=_paired(env, state),
                           size_bins=_size_bins(env, options), departure=DEPARTED_STATE_KEY in state.internal_state),
        finished=jnp.zeros((env.num_envs,), dtype=bool) if options.first_episode_only else None,
        ablated=jnp.zeros((), dtype=jnp.int32),
        events=jnp.full((env.num_envs, len(EVENTS)), -1, dtype=jnp.int32) if options.end_causes else None,
        paired=_paired_init(env, state),
    )
    return carry, level_index


def run_sweep(
    env: Any,
    policy: Policy,
    levels: Sequence[float],
    max_eval_steps: int,
    key: jax.Array,
    hidden_dim: int = 0,
    chunk_steps: int = 100,
    progress: bool = True,
    options: SweepOptions = SweepOptions(),
) -> Tuple[List[Dict[str, float]], SweepCounts, SweepCarry]:
    """Evaluate the policy at fixed curriculum difficulties and return (rows, counts, carry)."""
    if max_eval_steps <= 0:
        raise ValueError("max_eval_steps must be positive")
    carry, level_index = start_sweep(env, levels, key, hidden_dim, options)
    options = resolve_depth_slice(env, carry.state, options)
    if options.freeze_return:
        carry = dataclasses.replace(carry, frozen=jnp.full((env.num_envs, options.depth_slice[2]), jnp.nan, dtype=jnp.float32))

    def chunk(carry: SweepCarry, length: int) -> SweepCarry:
        def body(inner: SweepCarry, _: Any) -> Tuple[SweepCarry, None]:
            return sweep_step(env, policy, level_index, inner, options), None

        return jax.lax.scan(body, carry, None, length=length)[0]

    compiled: Dict[int, Any] = {}
    remaining, done_steps, started = int(max_eval_steps), 0, time.perf_counter()
    while remaining > 0:
        length = min(chunk_steps, remaining)
        if length not in compiled:
            compiled[length] = jax.jit(lambda c, n=length: chunk(c, n))
        carry = jax.block_until_ready(compiled[length](carry))
        remaining -= length
        done_steps += length
        if progress:
            episodes = int(np.asarray(carry.counts.episodes).sum())
            successes = int(np.asarray(carry.counts.successes).sum())
            logger.info(
                f"eval step {done_steps}/{max_eval_steps}: {episodes} episodes finished, "
                f"{successes} round trips; {time.perf_counter() - started:.0f} s"
            )
        if options.first_episode_only and bool(np.asarray(carry.finished).all()):
            logger.info(f"every world has finished its first episode at step {done_steps}; the sweep stops here")
            break
    rows = sweep_rows(carry.counts, levels, float(env.dt), env.termination_spec.names if options.end_causes else ())
    if options.ablate is not None:
        logger.info(f"Memory ablation ({options.ablate}, JAX sweep): fired {int(np.asarray(carry.ablated))} times")
        for row in rows:
            row["ablation"] = options.ablate
            row["ablation_fired"] = int(np.asarray(carry.ablated))
    return rows, carry.counts, carry


def write_rows(rows: Sequence[Mapping[str, float]], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"levels": list(rows)}, indent=2))
    logger.info(f"Difficulty sweep results written to {output}")


def with_analytic_depth(config: Any) -> Any:
    from holosoma.config_types.sensor import MujocoCameraConfig

    cameras = dict(getattr(config, "sensor", None) or {})
    for name, camera in cameras.items():
        if "depth" not in camera.data_types:
            continue
        mujoco_cfg = MujocoCameraConfig(renderer="analytic") if camera.mujoco is None else dataclasses.replace(camera.mujoco, renderer="analytic")
        cameras[name] = dataclasses.replace(camera, mujoco=mujoco_cfg)
    return dataclasses.replace(config, sensor=cameras)


def scaffold(eval_config: Any, scaffold_envs: int = 2) -> Tuple[Any, Any, Any]:
    """Build a torch environment that only provides the model. Return (torch_env, device, app)."""
    from forget_me_not.utils.sim_utils import setup_simulation_environment

    scaffold_config = dataclasses.replace(
        eval_config, training=dataclasses.replace(eval_config.training, num_envs=int(scaffold_envs), headless=True)
    )
    return setup_simulation_environment(scaffold_config)


@dataclasses.dataclass(frozen=True)
class LoadedPolicy:
    policy: Policy
    hidden_dim: int
    normalized: bool


def check_jax_backend(eval_config: Any) -> None:
    if getattr(eval_config.algo.config, "backend", None) != "jax":
        raise NotImplementedError(
            f"the checkpoint's algorithm has backend {getattr(eval_config.algo.config, 'backend', None)!r}; the JAX "
            "environment can only evaluate a JAX-backed PPO checkpoint (algo.config.backend: jax), whose parameters "
            "JaxPPOAgent.load puts into a JaxPPO"
        )


def eval_config_without_mirror(algo_config: Any) -> Any:
    if not dataclasses.is_dataclass(algo_config):
        return algo_config
    names = {f.name for f in dataclasses.fields(algo_config)}
    off = {"use_symmetry": False, "symmetry_replace": None}
    off = {k: v for k, v in off.items() if k in names and getattr(algo_config, k) != v}
    return dataclasses.replace(algo_config, **off) if off else algo_config


def load_policy(eval_config: Any, checkpoint_path: str, torch_env: Any, device: Any, log_dir: str | None = None) -> LoadedPolicy:
    from forget_me_not.algorithms.ppo.backend import get_algorithm_class

    check_jax_backend(eval_config)
    algo_class = get_algorithm_class(eval_config.algo)
    algo = algo_class(device=device, env=torch_env, config=eval_config_without_mirror(eval_config.algo.config), log_dir=log_dir, multi_gpu_cfg=None)
    algo.setup()
    algo.load(checkpoint_path)
    learner = algo.learner
    actor_parameters = learner.actor_state.parameters
    actor_normalizer = normalizer_from_state_dict(algo.actor_obs_normalizer.state_dict()) if algo.empirical_normalization else None
    policy = inference_policy(learner, actor_parameters, actor_normalizer, algo.actor_obs_keys)
    return LoadedPolicy(policy=policy, hidden_dim=int(learner.actor.state_dim), normalized=actor_normalizer is not None)


def evaluate_checkpoint(
    eval_config: Any,
    checkpoint_path: str,
    levels: Sequence[float],
    num_envs: int,
    max_eval_steps: int,
    output_path: str | Path,
    impl: str = "warp",
    scaffold_envs: int = 2,
    seed: int = 0,
    log_dir: str | None = None,
    chunk_steps: int = 100,
    options: SweepOptions = SweepOptions(),
) -> List[Dict[str, float]]:
    from forget_me_not.environments.jax.env import CorridorEnvJax
    from forget_me_not.utils.sim_utils import close_simulation_app

    check_jax_backend(eval_config)
    torch_env, device, app = scaffold(eval_config, scaffold_envs)
    try:
        loaded = load_policy(eval_config, checkpoint_path, torch_env, device, log_dir)
        policy, hidden_dim = loaded.policy, loaded.hidden_dim

        env = CorridorEnvJax(
            eval_config, torch_env.simulator.root_model, num_envs=int(num_envs), impl=impl, is_evaluating=True
        )
        logger.info(
            f"JAX evaluation: {num_envs} worlds over levels {list(levels)}, {max_eval_steps} control steps, "
            f"impl={impl}, cameras {list(env.cameras)}, actor hidden {hidden_dim}, "
            f"normalizer {'on' if loaded.normalized else 'off'}"
        )
        rows, _, _ = run_sweep(
            env, policy, levels, int(max_eval_steps), jax.random.key(int(seed)), hidden_dim=hidden_dim, chunk_steps=chunk_steps,
            options=options,
        )
    finally:
        close_simulation_app(app)
    log_rows(rows)
    write_rows(rows, output_path)
    return rows
