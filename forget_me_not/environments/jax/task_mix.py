"""Each environment draws its sub-task at every episode start from up to four coin flips."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

# Parameters of the task command: the probability that each coin says yes
FORWARD_BOX_PARAM = "mix_forward_box_probability"  # on no: walk back backwards without the box
RANDOM_WAIT_PARAM = "mix_random_wait_probability"
RANDOM_LENGTH_PARAM = "mix_random_length_probability"
MOVING_STONES_PARAM = "mix_moving_stones_probability"
FIXED_COLUMNS_PARAM = "mix_fixed_columns"  # stone columns of a fixed-length episode
PARAMS = (FORWARD_BOX_PARAM, RANDOM_WAIT_PARAM, RANDOM_LENGTH_PARAM, MOVING_STONES_PARAM, FIXED_COLUMNS_PARAM)
FIXED_COLUMNS = 8

FORWARD_BOX_KEY = "mix_forward_box"
RANDOM_WAIT_KEY = "mix_random_wait"
RANDOM_LENGTH_KEY = "mix_random_length"
MOVING_STONES_KEY = "mix_moving_stones"
# Coin name, param, flag key and log name, in the order of the draw's columns
COINS: Tuple[Tuple[str, str, str, str], ...] = (
    ("forward_box", FORWARD_BOX_PARAM, FORWARD_BOX_KEY, "box"),
    ("random_wait", RANDOM_WAIT_PARAM, RANDOM_WAIT_KEY, "random_wait"),
    ("random_length", RANDOM_LENGTH_PARAM, RANDOM_LENGTH_KEY, "random_length"),
    ("moving_stones", MOVING_STONES_PARAM, MOVING_STONES_KEY, "moving"),
)
FLAG_KEYS = tuple(key for _, _, key, _ in COINS)
SHARE_KEYS = {name: f"mix_{slug}_share" for name, _, _, slug in COINS}
BOX_SUCCESS_KEY = "mix_box_success_rate"
BACKWARD_SUCCESS_KEY = "mix_backward_success_rate"

FOLD = 29  # fold-in value of the reset key for the draw


@dataclasses.dataclass(frozen=True)
class MixSpec:
    """Probability of each coin's yes, None leaves that part on in every episode."""

    forward_box: float | None = None
    random_wait: float | None = None
    random_length: float | None = None
    moving_stones: float | None = None
    fixed_columns: int = FIXED_COLUMNS

    def coins(self) -> Tuple[Tuple[int, str, float], ...]:
        return tuple((index, name, getattr(self, name)) for index, (name, _, _, _) in enumerate(COINS) if getattr(self, name) is not None)


def mix_spec(config: Any) -> MixSpec | None:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    params = dict((term.params or {}) if term is not None else {})
    return spec_from_params(params)


def spec_from_params(params: Mapping[str, Any]) -> MixSpec | None:
    probabilities = {}
    for name, param, _, _ in COINS:
        value = params.get(param)
        if value is None:
            continue
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{param} is a probability in [0, 1], got {value}")
        probabilities[name] = value
    fixed = params.get(FIXED_COLUMNS_PARAM)
    if fixed is not None and "random_length" not in probabilities:
        raise ValueError(f"{FIXED_COLUMNS_PARAM} without {RANDOM_LENGTH_PARAM}: no length coin to use it")
    if not probabilities:
        return None
    fixed = FIXED_COLUMNS if fixed is None else int(fixed)
    if fixed < 1:
        raise ValueError(f"{FIXED_COLUMNS_PARAM} must be at least 1, got {fixed}")
    return MixSpec(**probabilities, fixed_columns=fixed)


def draw(spec: MixSpec, key: jax.Array, num_envs: int) -> Dict[str, jax.Array]:
    """Return the flag of each configured coin for every environment. Shape [N] bool each."""
    uniform = jax.random.uniform(key, (num_envs, len(COINS)))
    return {COINS[index][2]: uniform[:, index] < probability for index, _, probability in spec.coins()}


def initial_state(spec: MixSpec, num_envs: int) -> Dict[str, jax.Array]:
    state = {COINS[index][2]: jnp.ones((num_envs,), dtype=bool) for index, _, _ in spec.coins()}
    for _, name, probability in spec.coins():
        state[SHARE_KEYS[name]] = jnp.asarray(probability, dtype=jnp.float32)
    if spec.forward_box is not None:
        state[BOX_SUCCESS_KEY] = jnp.zeros((), dtype=jnp.float32)
        state[BACKWARD_SUCCESS_KEY] = jnp.zeros((), dtype=jnp.float32)
    return state


def _ema(current: jax.Array, values: jax.Array, mask: jax.Array, averaging_episodes: int) -> jax.Array:
    """Move current towards the mean of values over mask with a weight that grows with the count."""
    count = jnp.sum(mask)
    total = jnp.sum(jnp.where(mask, values.astype(jnp.float32), 0.0))
    mean = total / jnp.maximum(count, 1).astype(jnp.float32)
    weight = jnp.where(count > 0, jnp.minimum(count / averaging_episodes, 1.0), 0.0)
    return current + weight * (mean - current)


def update_rates(spec: MixSpec, internal_state: Mapping[str, Any], done: jax.Array, episode_length: jax.Array,
                 command_phase: jax.Array, started_backward: jax.Array, averaging_episodes: int) -> Dict[str, jax.Array]:
    completed = done & (episode_length > 0) & ~started_backward
    rates = {}
    for index, name, _ in spec.coins():
        key = COINS[index][2]
        rates[SHARE_KEYS[name]] = _ema(internal_state[SHARE_KEYS[name]], internal_state[key], completed, averaging_episodes)
    if spec.forward_box is not None:
        forward = internal_state[FORWARD_BOX_KEY]
        success = command_phase == 3
        rates[BOX_SUCCESS_KEY] = _ema(internal_state[BOX_SUCCESS_KEY], success, completed & forward, averaging_episodes)
        rates[BACKWARD_SUCCESS_KEY] = _ema(internal_state[BACKWARD_SUCCESS_KEY], success, completed & ~forward, averaging_episodes)
    return rates


def log_terms(spec: MixSpec, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    terms = {SHARE_KEYS[name]: internal_state[SHARE_KEYS[name]] for _, name, _ in spec.coins()}
    if spec.forward_box is not None:
        terms[BOX_SUCCESS_KEY] = internal_state[BOX_SUCCESS_KEY]
        terms[BACKWARD_SUCCESS_KEY] = internal_state[BACKWARD_SUCCESS_KEY]
    return terms


FLAGS_WIDTH = len(COINS)


def flags_observation(internal_state: Mapping[str, Any]) -> jax.Array:
    """Return the episode's four flags in coin order, 1 for yes. Shape [N, 4]."""
    missing = [key for key in FLAG_KEYS if key not in internal_state]
    if missing:
        raise ValueError(f"task_mix_flags reads all four S2-mix coins; {missing} are not configured")
    return jnp.stack([internal_state[key].astype(jnp.float32) for key in FLAG_KEYS], axis=-1)


# Each sub-task as forced coins: probability 1 forces yes and 0 forces no
CELLS: Dict[str, Dict[str, float]] = {
    "base": {FORWARD_BOX_PARAM: 0.0, RANDOM_WAIT_PARAM: 1.0, RANDOM_LENGTH_PARAM: 1.0, MOVING_STONES_PARAM: 0.0},
    "boxk": {FORWARD_BOX_PARAM: 1.0, RANDOM_WAIT_PARAM: 1.0, RANDOM_LENGTH_PARAM: 1.0, MOVING_STONES_PARAM: 0.0},
    "nowait": {FORWARD_BOX_PARAM: 0.0, RANDOM_WAIT_PARAM: 0.0, RANDOM_LENGTH_PARAM: 1.0, MOVING_STONES_PARAM: 0.0},
    "fixlen": {FORWARD_BOX_PARAM: 0.0, RANDOM_WAIT_PARAM: 1.0, RANDOM_LENGTH_PARAM: 0.0, MOVING_STONES_PARAM: 0.0},
    "mv": {FORWARD_BOX_PARAM: 0.0, RANDOM_WAIT_PARAM: 1.0, RANDOM_LENGTH_PARAM: 1.0, MOVING_STONES_PARAM: 1.0},
    "boxk-nowait": {FORWARD_BOX_PARAM: 1.0, RANDOM_WAIT_PARAM: 0.0, RANDOM_LENGTH_PARAM: 1.0, MOVING_STONES_PARAM: 0.0},
    "boxk-mv": {FORWARD_BOX_PARAM: 1.0, RANDOM_WAIT_PARAM: 1.0, RANDOM_LENGTH_PARAM: 1.0, MOVING_STONES_PARAM: 1.0},
}


def with_mix_probabilities(config: Any, probabilities: Mapping[str, float]) -> Any:
    unknown = set(probabilities) - set(PARAMS)
    if unknown:
        raise ValueError(f"{sorted(unknown)} are not task-mix params; they are {PARAMS}")
    term = config.command.setup_terms["locomotion_command"]
    values = {key: (int(value) if key == FIXED_COLUMNS_PARAM else float(value)) for key, value in probabilities.items()}
    params = {**dict(term.params or {}), **values}
    setup_terms = {**config.command.setup_terms, "locomotion_command": dataclasses.replace(term, params=params)}
    return dataclasses.replace(config, command=dataclasses.replace(config.command, setup_terms=setup_terms))


def with_mix_cell(config: Any, cell: str) -> Any:
    if cell not in CELLS:
        raise ValueError(f"no S2-mix cell {cell!r}; the cells are {sorted(CELLS)}")
    spec = mix_spec(config)
    if spec is None or len(spec.coins()) != len(COINS):
        raise ValueError(f"with_mix_cell forces all four task-mix coins; the config has {[] if spec is None else [n for _, n, _ in spec.coins()]}")
    return with_mix_probabilities(config, CELLS[cell])
