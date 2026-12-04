"""Privileged information target that holds the randomized physics of the episode."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import randomization as randomization_module

TERM = "physics_params"


def width(num_dof: int) -> int:
    return 3 * int(num_dof) + 6


def _unit(x: jax.Array, lo: Any, hi: Any) -> jax.Array:
    lo, hi = jnp.asarray(lo, jnp.float32), jnp.asarray(hi, jnp.float32)
    span = hi - lo
    return jnp.where(span > 0.0, 2.0 * (x.astype(jnp.float32) - lo) / jnp.where(span > 0.0, span, 1.0) - 1.0, 0.0)


def friction_columns(spec: randomization_module.RandomizationSpec, dof_qvel_addrs: np.ndarray) -> np.ndarray:
    addrs = [int(a) for a in np.asarray(dof_qvel_addrs).tolist()]
    out = []
    for dof in np.asarray(spec.joint_friction_dof_ids).tolist():
        if int(dof) not in addrs:
            raise ValueError(f"{TERM}: the joint friction's model DOF {dof} is none of the env's DOFs")
        out.append(addrs.index(int(dof)))
    return np.asarray(out, np.int32)


def value(spec: randomization_module.RandomizationSpec, internal_state: Mapping[str, Any], columns: np.ndarray) -> jax.Array:
    """Return the randomized physics, each scaled to [-1, 1]. Shape [N, 3 * num_dof + 6]."""
    nd = int(spec.num_dof)
    dr_key = internal_state[randomization_module.DR_KEY]
    episode = internal_state[randomization_module.EPISODE_INDEX_KEY]
    n = dr_key.shape[0]
    zeros = jnp.zeros((n, nd), jnp.float32)
    if spec.randomize_gains:
        kp = _unit(internal_state["kp_scale"], *spec.kp_range)
        if spec.kd_joint_ranges is not None:
            kd = _unit(internal_state["kd_scale"], spec.kd_joint_ranges[:, 0], spec.kd_joint_ranges[:, 1])
        else:
            kd = _unit(internal_state["kd_scale"], *spec.kd_range)
    else:
        kp = kd = zeros
    friction_joints = zeros
    if spec.randomize_joint_friction and np.asarray(columns).size:
        draw = randomization_module.joint_friction_draw(spec, dr_key, episode)
        if spec.joint_friction_ranges is not None:
            ranges = np.asarray(spec.joint_friction_ranges, np.float32)
            lo, hi = ranges[:, 0], ranges[:, 1]
        else:
            lo, hi = (np.full(draw.shape[1], v, np.float32) for v in spec.joint_friction_range)
        friction_joints = zeros.at[:, jnp.asarray(columns)].set(_unit(draw, lo, hi))
    startup = randomization_module.startup_draws(spec, dr_key)
    if spec.randomize_base_mass and startup.added_mass.shape[1]:
        mass = _unit(startup.added_mass, *spec.added_mass_range).mean(axis=1, keepdims=True)
    else:
        mass = jnp.zeros((n, 1), jnp.float32)
    if spec.randomize_base_com and startup.com_offset.shape[1]:
        com = jnp.stack([_unit(startup.com_offset[:, :, k], *spec.base_com_ranges[k]).mean(axis=1) for k in range(3)], axis=-1)
    else:
        com = jnp.zeros((n, 3), jnp.float32)
    if spec.randomize_action_delay and spec.substep_delay_max > 0:
        delay = _unit(internal_state[randomization_module.ACTION_DELAY_SUBSTEPS_KEY], 0, spec.substep_delay_max)[:, None]
    elif spec.randomize_action_delay:
        delay = _unit(internal_state["action_delay_idx"], *spec.action_delay_range)[:, None]
    else:
        delay = jnp.zeros((n, 1), jnp.float32)
    if spec.randomize_friction:
        foot = _unit(randomization_module.friction_draw(spec, dr_key, episode), *spec.friction_range)[:, None]
    else:
        foot = jnp.zeros((n, 1), jnp.float32)
    return jnp.concatenate([kp, kd, friction_joints, mass, com, delay, foot], axis=-1)


def bind(groups: Dict[str, Any], spec: randomization_module.RandomizationSpec, dof_qvel_addrs: np.ndarray) -> Dict[str, Any]:
    if not any(term.name == TERM for group in groups.values() for term in group.terms):
        return groups
    actor = groups.get("actor_obs")
    if actor is not None and any(term.name == TERM for term in actor.terms):
        raise ValueError(f"{TERM}: the randomized physics are a privileged training target, never an actor input")
    columns = friction_columns(spec, dof_qvel_addrs)

    def term_fn(view: Any, internal_state: Dict[str, Any]) -> jax.Array:
        return value(spec, internal_state, columns)

    out = {}
    for name, group in groups.items():
        terms = tuple(dataclasses.replace(term, fn=term_fn) if term.name == TERM else term for term in group.terms)
        out[name] = dataclasses.replace(group, terms=terms)
    return out
