from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

TERM_NAME = "penalty_torque_near_limit"
VALUE_KEY = "tnl_value"
SHARE_KEY = "tnl_any"  # 1 where a joint torque is past the soft share
SOFT_DEFAULT = 0.85
# stop: the applied torque clipped at the effort limit, demand: the PD torque before the clip
SOURCE_STOP = "stop"
SOURCE_DEMAND = "demand"
SOURCES = (SOURCE_STOP, SOURCE_DEMAND)
SOURCE_DEFAULT = SOURCE_STOP
WINDOW_PARAM = "demand_window_steps"
WINDOW_DEFAULT = 0
WINDOW_KEY = "tnl_window"  # [N, K, num_dof] newest step first
FILL_KEY = "tnl_fill"
STEP_VALUE_KEY = "tnl_step_value"


@dataclasses.dataclass(frozen=True)
class TorqueNearLimitParams:
    soft: float  # share of the effort limit where the penalty starts
    effort: np.ndarray
    source: str = SOURCE_DEFAULT
    window_steps: int = WINDOW_DEFAULT  # time steps of the mean of the PD torque, 0 = off

    @property
    def reads_demand(self) -> bool:
        return self.source == SOURCE_DEMAND

    @property
    def windowed(self) -> bool:
        return self.window_steps > 0


def params_from_spec(reward_spec: Any, effort: Sequence[float]) -> TorqueNearLimitParams | None:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return None
    raw = dict(term.params or {})
    known = ("soft", "source", WINDOW_PARAM)
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"{TERM_NAME}: unknown params {sorted(unknown)} (known: {sorted(known)})")
    soft = float(raw.get("soft", SOFT_DEFAULT))
    source = str(raw.get("source", SOURCE_DEFAULT))
    if source not in SOURCES:
        raise ValueError(f"{TERM_NAME}: source must be one of {list(SOURCES)}, not {source!r}")
    window = raw.get(WINDOW_PARAM, WINDOW_DEFAULT)
    if isinstance(window, bool) or int(window) != window or int(window) < 0:
        raise ValueError(f"{TERM_NAME}: {WINDOW_PARAM} must be an integer >= 0, not {window!r}")
    window = int(window)
    if window > 0 and source != SOURCE_DEMAND:
        raise ValueError(f"{TERM_NAME}: {WINDOW_PARAM} averages the PD demand, so it needs source {SOURCE_DEMAND!r} (got {source!r})")
    if not 0.0 <= soft < 1.0:
        raise ValueError(f"{TERM_NAME}: soft must be in [0, 1), not {soft}")
    if float(term.weight) >= 0.0:
        raise ValueError(f"{TERM_NAME}: a penalty, its weight must be < 0 (got {term.weight})")
    if getattr(term, "gate_by", None) is not None:
        raise ValueError(f"{TERM_NAME}: the robot's limit holds on every step, no gate (got gate_by {term.gate_by!r})")
    effort = np.asarray(effort, dtype=np.float32).reshape(-1)
    if effort.size == 0 or not np.all(effort > 0.0):
        raise ValueError(f"{TERM_NAME}: the effort limits must be > 0 (got {effort.tolist()})")
    return TorqueNearLimitParams(soft=soft, effort=effort, source=source, window_steps=window)


def value(torques: jax.Array, effort: jax.Array | np.ndarray, soft: float, clip: bool = True) -> jax.Array:
    """Return the sum over the joints of relu(|tau| / effort - soft) / (1 - soft). Shape [N]."""
    effort = jnp.asarray(effort, dtype=jnp.float32)[None, :]
    tau = torques.astype(jnp.float32)
    if clip:
        tau = jnp.clip(tau, -effort, effort)
    over = jnp.maximum(jnp.abs(tau) / effort - float(soft), 0.0)
    return (jnp.sum(over, axis=-1) / (1.0 - float(soft))).astype(jnp.float32)


def window_value(state: Mapping[str, jax.Array], torques: jax.Array, effort: jax.Array | np.ndarray,
                 soft: float) -> Tuple[Dict[str, jax.Array], jax.Array]:
    """Add this step's torque share to the window and return (window state, value of the mean)."""
    effort = jnp.asarray(effort, dtype=jnp.float32)[None, :]
    share = jnp.abs(torques.astype(jnp.float32)) / effort
    ring = jnp.concatenate([share[:, None], state[WINDOW_KEY][:, :-1]], axis=1)
    fill = jnp.minimum(state[FILL_KEY] + 1, ring.shape[1]).astype(jnp.int32)
    mean = jnp.sum(ring, axis=1) / fill[:, None].astype(jnp.float32)
    over = jnp.maximum(mean - float(soft), 0.0)
    return {WINDOW_KEY: ring, FILL_KEY: fill}, (jnp.sum(over, axis=-1) / (1.0 - float(soft))).astype(jnp.float32)


def update(params: TorqueNearLimitParams, torques: jax.Array, state: Mapping[str, jax.Array] | None = None) -> Dict[str, jax.Array]:
    out = value(torques, params.effort, params.soft, clip=not params.reads_demand)
    if not params.windowed:
        return {VALUE_KEY: out, SHARE_KEY: (out > 0.0).astype(jnp.float32)}
    if state is None or WINDOW_KEY not in state:
        raise ValueError(f"{TERM_NAME}: {WINDOW_PARAM} needs the window's state (initial_state / reset_state with the params)")
    ring, windowed = window_value(state, torques, params.effort, params.soft)
    return {VALUE_KEY: windowed, SHARE_KEY: (windowed > 0.0).astype(jnp.float32), STEP_VALUE_KEY: out, **ring}


def reset_state(params: TorqueNearLimitParams, num_envs: int) -> Dict[str, jax.Array]:
    if not params.windowed:
        return {}
    n = int(np.asarray(params.effort).size)
    return {WINDOW_KEY: jnp.zeros((num_envs, int(params.window_steps), n), dtype=jnp.float32),
            FILL_KEY: jnp.zeros((num_envs,), dtype=jnp.int32)}


def initial_state(num_envs: int, params: TorqueNearLimitParams | None = None) -> Dict[str, jax.Array]:
    out = {VALUE_KEY: jnp.zeros((num_envs,), dtype=jnp.float32), SHARE_KEY: jnp.zeros((num_envs,), dtype=jnp.float32)}
    if params is not None and params.windowed:
        out[STEP_VALUE_KEY] = jnp.zeros((num_envs,), dtype=jnp.float32)
        out.update(reset_state(params, num_envs))
    return out


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    out = {"tnl_value": jnp.mean(state[VALUE_KEY]), "tnl_share": jnp.mean(state[SHARE_KEY])}
    if STEP_VALUE_KEY in state:
        out["tnl_step_value"] = jnp.mean(state[STEP_VALUE_KEY])
    return out


def penalty_torque_near_limit(task: Any, internal_state: Mapping[str, Any], soft: float = SOFT_DEFAULT,
                              source: str = SOURCE_DEFAULT, demand_window_steps: int = WINDOW_DEFAULT) -> jax.Array:
    """Return the value that the environment computed for this time step. Shape [N]."""
    if VALUE_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the env's value (the env writes it with the term)")
    return internal_state[VALUE_KEY]


REWARD_TERMS = {TERM_NAME: penalty_torque_near_limit}
