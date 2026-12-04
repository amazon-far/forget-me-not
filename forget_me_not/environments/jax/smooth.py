"""Smoothness penalties on PD target steps, joint acceleration, torque steps and joint speed."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.finite_mean import finite_mean

TARGET_STEP = "penalty_target_step"
TARGET_JOLT = "penalty_target_jolt"
JOINT_ACC = "penalty_joint_acc"
TORQUE_STEP = "penalty_torque_step"
JOINT_VEL = "penalty_joint_vel"
TERM_NAMES = (TARGET_STEP, TARGET_JOLT, JOINT_ACC, TORQUE_STEP, JOINT_VEL)
# State key of the raw value of each term, [N] float32
KEYS = {TARGET_STEP: "sm_target_step", TARGET_JOLT: "sm_target_jolt", JOINT_ACC: "sm_joint_acc", TORQUE_STEP: "sm_torque_step",
        JOINT_VEL: "sm_joint_vel"}
SHARE_DEFAULT = 1.0
ACC_REF_DEFAULT = 100.0  # rad/s^2
KNOWN_PARAMS = {TARGET_STEP: (), TARGET_JOLT: ("share",), JOINT_ACC: ("acc_ref",), TORQUE_STEP: (), JOINT_VEL: ()}


@dataclasses.dataclass(frozen=True)
class SmoothParams:
    terms: tuple
    kp: np.ndarray
    effort: np.ndarray
    vel_limit: np.ndarray
    action_scale: np.ndarray
    dt: float
    share: float = SHARE_DEFAULT
    acc_ref: float = ACC_REF_DEFAULT


def params_from_spec(reward_spec: Any, kp: Sequence[float], effort: Sequence[float], vel_limit: Sequence[float],
                     action_scale: Sequence[float], dt: float) -> SmoothParams | None:
    terms = [t for t in reward_spec.terms if t.name in TERM_NAMES]
    if not terms:
        return None
    share, acc_ref = SHARE_DEFAULT, ACC_REF_DEFAULT
    for term in terms:
        raw = dict(term.params or {})
        unknown = set(raw) - set(KNOWN_PARAMS[term.name])
        if unknown:
            raise ValueError(f"{term.name}: unknown params {sorted(unknown)} (known: {list(KNOWN_PARAMS[term.name])})")
        if float(term.weight) >= 0.0:
            raise ValueError(f"{term.name}: a penalty, its weight must be < 0 (got {term.weight})")
        if getattr(term, "gate_by", None) is not None:
            raise ValueError(f"{term.name}: priced on every step, no gate (got gate_by {term.gate_by!r})")
        if term.name == TARGET_JOLT:
            share = float(raw.get("share", SHARE_DEFAULT))
            if not share > 0.0:
                raise ValueError(f"{TARGET_JOLT}: share must be > 0, not {share}")
        if term.name == JOINT_ACC:
            acc_ref = float(raw.get("acc_ref", ACC_REF_DEFAULT))
            if not acc_ref > 0.0:
                raise ValueError(f"{JOINT_ACC}: acc_ref must be > 0, not {acc_ref}")
    arrays = {}
    for name, values in (("kp", kp), ("effort", effort), ("vel_limit", vel_limit), ("action_scale", action_scale)):
        array = np.asarray(values, dtype=np.float32).reshape(-1)
        if array.size == 0 or not np.all(np.isfinite(array)):
            raise ValueError(f"smooth: {name} must be finite and non-empty (got {array.tolist()})")
        arrays[name] = array
    sizes = {name: a.size for name, a in arrays.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"smooth: one entry per joint in every scale (got {sizes})")
    for name in ("effort", "vel_limit"):
        if not np.all(arrays[name] > 0.0):
            raise ValueError(f"smooth: {name} must be > 0 (got {arrays[name].tolist()})")
    if not dt > 0.0:
        raise ValueError(f"smooth: dt must be > 0, not {dt}")
    return SmoothParams(terms=tuple(t.name for t in terms), kp=arrays["kp"], effort=arrays["effort"], vel_limit=arrays["vel_limit"],
                        action_scale=arrays["action_scale"], dt=float(dt), share=share, acc_ref=acc_ref)


def values(params: SmoothParams, target_now: jax.Array, target_prev: jax.Array, dq_before: jax.Array, dq_after: jax.Array,
           tau_prev: jax.Array, tau_now: jax.Array, first: jax.Array, first_priced: jax.Array) -> Dict[str, jax.Array]:
    """Return the raw value of each term for this time step, [N] float32, keyed by KEYS.
    The targets, joint speeds and torques are [N, num_dofs]. first and first_priced are [N] bool."""
    f32 = jnp.float32
    kp = jnp.asarray(params.kp, dtype=f32)[None, :]
    effort = jnp.asarray(params.effort, dtype=f32)[None, :]
    scale = jnp.asarray(params.action_scale, dtype=f32)[None, :]
    vel_limit = jnp.asarray(params.vel_limit, dtype=f32)[None, :]
    # Torque step that the target change asks for, as a share of the effort
    share_step = kp * scale * (target_now.astype(f32) - target_prev.astype(f32)) / effort
    target_step = jnp.sum(jnp.square(share_step), axis=-1)
    target_jolt = jnp.sum(jnp.square(jnp.maximum(jnp.abs(share_step) - float(params.share), 0.0)), axis=-1)
    acc = (dq_after.astype(f32) - dq_before.astype(f32)) / float(params.dt) / float(params.acc_ref)
    joint_acc = jnp.sum(jnp.square(acc), axis=-1)
    torque_step = jnp.sum(jnp.square((tau_now.astype(f32) - tau_prev.astype(f32)) / effort), axis=-1)
    joint_vel = jnp.sum(jnp.square(dq_after.astype(f32) / vel_limit), axis=-1)
    # The first time step of an episode counts only for a start from rest in the default pose
    skip = first & ~first_priced
    zero = jnp.zeros_like(target_step)
    return {
        KEYS[TARGET_STEP]: jnp.where(skip, zero, target_step).astype(f32),
        KEYS[TARGET_JOLT]: jnp.where(skip, zero, target_jolt).astype(f32),
        KEYS[JOINT_ACC]: jnp.where(skip, zero, joint_acc).astype(f32),
        KEYS[TORQUE_STEP]: jnp.where(first, zero, torque_step).astype(f32),
        KEYS[JOINT_VEL]: joint_vel.astype(f32),
    }


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {key: jnp.zeros((num_envs,), dtype=jnp.float32) for key in KEYS.values()}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {key: finite_mean(state[key]) for key in KEYS.values() if key in state}


def _term(name: str):
    key = KEYS[name]

    def term(task: Any, internal_state: Mapping[str, Any], **_: Any) -> jax.Array:
        if key not in internal_state:
            raise ValueError(f"{name} needs the env's value {key!r} (the env writes it with the term)")
        return internal_state[key]

    term.__name__ = name
    term.__doc__ = f"the step's raw value {key!r} the env wrote (the module's header)."
    return term


REWARD_TERMS = {name: _term(name) for name in TERM_NAMES}
