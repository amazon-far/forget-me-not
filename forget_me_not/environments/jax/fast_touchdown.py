from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp

TERM_NAME = "penalty_fast_touchdown"

CONTACT_KEY = "ftd_contact"
AIR_KEY = "ftd_air"  # highest foot height since lift-off (m)
SINCE_KEY = "ftd_since"  # time since the last counted touchdown (s)
PAY_KEY = "ftd_pay"
COUNT_KEY = "ftd_count"
CHARGED_KEY = "ftd_charged"
KEYS = (CONTACT_KEY, AIR_KEY, SINCE_KEY, PAY_KEY, COUNT_KEY, CHARGED_KEY)

PERIOD_SHARE_DEFAULT = 0.5
LIFT_M_DEFAULT = 0.02
SINCE_START = 10.0  # s, above any gait period
STAND_EPS = 0.01


@dataclasses.dataclass(frozen=True)
class FastTouchdownParams:
    period_share: float = PERIOD_SHARE_DEFAULT
    lift_m: float = LIFT_M_DEFAULT  # foot lift that counts as a step (m)


def params_from_spec(reward_spec: Any) -> FastTouchdownParams | None:
    term = next((t for t in reward_spec.terms if t.name == TERM_NAME), None)
    if term is None:
        return None
    raw = dict(term.params or {})
    unknown = set(raw) - {"period_share", "lift_m"}
    if unknown:
        raise ValueError(f"{TERM_NAME}: unknown params {sorted(unknown)} (period_share, lift_m)")
    p = FastTouchdownParams(period_share=float(raw.get("period_share", PERIOD_SHARE_DEFAULT)),
                            lift_m=float(raw.get("lift_m", LIFT_M_DEFAULT)))
    if not 0.0 < p.period_share <= 1.0 or p.lift_m < 0.0:
        raise ValueError(f"{TERM_NAME}: needs 0 < period_share <= 1 and lift_m >= 0, got {p}")
    if float(term.weight) >= 0.0:
        raise ValueError(f"{TERM_NAME}: a price, its weight must be < 0 (got {term.weight})")
    if term.gate_by is not None:
        raise ValueError(f"{TERM_NAME}: an event price outside the walk gate, gate_by must be null (got {term.gate_by})")
    return p


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {CONTACT_KEY: jnp.ones((n, 2), dtype=bool), AIR_KEY: jnp.zeros((n, 2)), SINCE_KEY: jnp.full((n, 2), SINCE_START, dtype=jnp.float32),
            PAY_KEY: jnp.zeros((n,)), COUNT_KEY: jnp.zeros((n,)), CHARGED_KEY: jnp.zeros((n,))}


def clock_runs(commands: jax.Array, force_run: jax.Array | None = None) -> jax.Array:
    """Return where the command is above STAND_EPS or force_run is set."""
    xy = jnp.sqrt(jnp.sum(commands[:, :2] * commands[:, :2], axis=-1))
    standing = (xy < STAND_EPS) & (jnp.abs(commands[:, 2]) < STAND_EPS)
    if force_run is not None:
        standing = standing & ~force_run
    return ~standing


def update(p: FastTouchdownParams, state: Mapping[str, jax.Array], contact: jax.Array, heights: jax.Array, period: jax.Array,
           running: jax.Array, dt: float) -> Dict[str, jax.Array]:
    """Advance the state by one time step. heights [N, 2]: foot heights over the support (m)."""
    before = state[CONTACT_KEY]
    air = state[AIR_KEY]
    since = state[SINCE_KEY] + float(dt)
    counted = contact & ~before & (air >= float(p.lift_m))
    limit = float(p.period_share) * jnp.maximum(period, 1e-3)[:, None]
    price = jnp.clip(1.0 - since / limit, 0.0, 1.0)
    charged = counted & running[:, None] & (price > 0.0)
    paid = jnp.where(charged, price, 0.0)
    return {CONTACT_KEY: contact, AIR_KEY: jnp.where(contact, 0.0, jnp.maximum(air, heights)).astype(jnp.float32),
            SINCE_KEY: jnp.where(counted, 0.0, since).astype(jnp.float32), PAY_KEY: jnp.sum(paid, axis=-1).astype(jnp.float32),
            COUNT_KEY: jnp.sum(counted.astype(jnp.float32), axis=-1), CHARGED_KEY: jnp.sum(charged.astype(jnp.float32), axis=-1)}


def penalty_fast_touchdown(task: Any, internal_state: Mapping[str, Any], period_share: float = PERIOD_SHARE_DEFAULT,
                           lift_m: float = LIFT_M_DEFAULT) -> jax.Array:
    """Penalize a touchdown sooner than period_share of the gait period after the previous one."""
    if PAY_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the fast touch-down state (the env writes it with the term and the side measure)")
    return internal_state[PAY_KEY]


REWARD_TERMS = {TERM_NAME: penalty_fast_touchdown}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {"ftd_touchdowns": jnp.mean(state[COUNT_KEY]), "ftd_charged": jnp.mean(state[CHARGED_KEY]), "ftd_price_sum": jnp.mean(state[PAY_KEY])}
