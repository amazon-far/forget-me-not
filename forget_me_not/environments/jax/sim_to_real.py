"""Sim-to-real reward terms, the factor on the walk reward and the per-episode randomization."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import foothold as foothold_module

SIM_TO_REAL_PARAM = "sim_to_real"
SIM_TO_REAL_TAG = "sim_to_real_walk"  # tag of the reward terms that the factor scales

# State keys. The values per foot are [N, 2], the other values are [N].
TILT_KEY = "sim_to_real_torso_tilt"  # from the vertical (rad)
PITCH_KEY = "sim_to_real_torso_pitch"  # + forward (rad)
PELVIS_TILT_KEY = "sim_to_real_pelvis_tilt"
CONTACT_KEY = "sim_to_real_contact"
PREV_CONTACT_KEY = "sim_to_real_contact_prev"
MARGIN_KEY = "sim_to_real_margin"  # distance to the edge (m)
SWING_KEY = "sim_to_real_swing_h"  # m
SINGLE_KEY = "sim_to_real_single"
AIRBORNE_KEY = "sim_to_real_airborne"
LIFT_KEY = "sim_to_real_lift"  # early lift-offs of this time step
DEBT_KEY = "sim_to_real_debt"  # decaying count of the early lift-offs
FACTOR_KEY = "sim_to_real_factor"
DOF_BIAS_KEY = "sim_to_real_dof_bias"  # [N, num_dof] encoder bias (rad)
PF_LOG_KEYS = ("sim_to_real_pf_factor_out", "sim_to_real_pf_factor_home", "sim_to_real_pf_rate_out", "sim_to_real_pf_rate_home")
SIM_TO_REAL_KEYS = (TILT_KEY, PITCH_KEY, PELVIS_TILT_KEY, CONTACT_KEY, PREV_CONTACT_KEY, MARGIN_KEY, SWING_KEY, SINGLE_KEY, AIRBORNE_KEY,
            LIFT_KEY, DEBT_KEY, FACTOR_KEY)
TERM_NAMES = ("sim_to_real_back_lean", "sim_to_real_attitude", "sim_to_real_edge", "sim_to_real_flight", "sim_to_real_swing", "sim_to_real_liftoff")


@dataclasses.dataclass(frozen=True)
class SimToRealParams:
    """Parameters under the sim_to_real key of the locomotion command."""
    tilt_sigma2: float = 0.0
    tilt_band: float = 0.0  # rad
    roll_sigma2: float = 0.0
    roll_band: float = 0.0  # rad
    back_sigma2: float = 0.0
    back_legs: str = "home"
    edge_c: float = 0.0
    edge_margin: float = 0.05  # m
    flight_c: float = 0.0
    lift_c: float = 0.0
    lift_tau: float = 0.5  # s
    ramp: str = "general"
    dof_bias: float = 0.0  # rad, 0 = off
    sole_scale: float = 0.0
    sole_shift: float = 0.0  # m, 0 = off
    pf_p0: float = 0.0
    pf_legs: str = "home"
    foot_force: float = 0.0  # 1 = log the foot contact forces

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "SimToRealParams":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"sim_to_real: unknown params {sorted(unknown)}")
        out = cls(**{k: (str(v) if isinstance(getattr(cls, k), str) else float(v)) for k, v in params.items()})
        if out.pf_legs not in ("home", "both"):
            raise ValueError(f"sim_to_real: pf_legs must be home or both: {out}")
        if out.back_legs not in ("home", "all") or out.ramp not in ("general", "step", "none"):
            raise ValueError(f"sim_to_real: back_legs must be home or all, ramp general, step or none: {out}")
        for name in ("tilt_sigma2", "tilt_band", "roll_sigma2", "roll_band", "back_sigma2", "edge_c", "flight_c", "lift_c", "dof_bias", "sole_scale", "sole_shift", "pf_p0", "foot_force"):
            if getattr(out, name) < 0.0:
                raise ValueError(f"sim_to_real: {name} must be >= 0")
        if out.edge_margin <= 0.0 or out.lift_tau <= 0.0:
            raise ValueError("sim_to_real: edge_margin and lift_tau must be > 0")
        return out

    @property
    def sole_on(self) -> bool:
        return self.sole_scale > 0.0 or self.sole_shift > 0.0

    @property
    def factor_on(self) -> bool:
        return self.tilt_sigma2 > 0.0 or self.roll_sigma2 > 0.0 or self.back_sigma2 > 0.0 or self.edge_c > 0.0 or self.flight_c > 0.0 or self.lift_c > 0.0


def spec_from_config(config: Any) -> SimToRealParams | None:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    params = (term.params or {}) if term is not None else {}
    if SIM_TO_REAL_PARAM not in params:
        return None
    return SimToRealParams.from_params(dict(params[SIM_TO_REAL_PARAM] or {}))


def initial_state(num_envs: int, p: SimToRealParams | None = None, num_dof: int = 0) -> Dict[str, jax.Array]:
    n = num_envs
    bias = {DOF_BIAS_KEY: jnp.zeros((n, num_dof))} if p is not None and p.dof_bias > 0.0 else {}
    if p is not None and p.pf_p0 > 0.0:
        bias.update({key: jnp.ones(()) if "factor" in key else jnp.zeros(()) for key in PF_LOG_KEYS})
    return {**bias, TILT_KEY: jnp.zeros((n,)), PITCH_KEY: jnp.zeros((n,)), PELVIS_TILT_KEY: jnp.zeros((n,)),
            CONTACT_KEY: jnp.ones((n, 2), dtype=bool), PREV_CONTACT_KEY: jnp.ones((n, 2), dtype=bool),
            MARGIN_KEY: jnp.full((n, 2), foothold_module.MARGIN_CAP_M, dtype=jnp.float32), SWING_KEY: jnp.zeros((n, 2)),
            SINGLE_KEY: jnp.zeros((n, 2), dtype=bool), AIRBORNE_KEY: jnp.zeros((n,), dtype=bool), LIFT_KEY: jnp.zeros((n,)),
            DEBT_KEY: jnp.zeros((n,)), FACTOR_KEY: jnp.ones((n,))}


def reset_state(num_envs: int, p: SimToRealParams | None = None, key: jax.Array | None = None, num_dof: int = 0) -> Dict[str, jax.Array]:
    out = {PREV_CONTACT_KEY: jnp.ones((num_envs, 2), dtype=bool), DEBT_KEY: jnp.zeros((num_envs,))}
    if p is not None and p.dof_bias > 0.0:
        out[DOF_BIAS_KEY] = jax.random.uniform(key, (num_envs, num_dof), minval=-p.dof_bias, maxval=p.dof_bias)
    return out


@dataclasses.dataclass(frozen=True)
class SoleGeoms:
    ids: np.ndarray
    foot: np.ndarray  # 0 left, 1 right
    radius: np.ndarray
    pos: np.ndarray  # in the ankle-roll link frame
    rbound: np.ndarray
    aabb_half: np.ndarray


def sole_geoms(mj_model: Any, prefix: str = "") -> SoleGeoms:
    import mujoco

    ids, foot = [], []
    for side, k_foot in (("left", 0), ("right", 1)):
        for k in range(1, 8):
            gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}{side}_foot{k}_collision")
            if gid < 0:
                gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot{k}_collision")
            if gid < 0:
                raise ValueError(f"sim_to_real: no sole capsule {side}_foot{k}_collision in the model")
            ids.append(gid)
            foot.append(k_foot)
    ids = np.asarray(ids)
    aabb = np.asarray(mj_model.geom_aabb)[ids]
    return SoleGeoms(ids=ids, foot=np.asarray(foot), radius=np.asarray(mj_model.geom_size)[ids, 0].copy(),
                     pos=np.asarray(mj_model.geom_pos)[ids].copy(), rbound=np.asarray(mj_model.geom_rbound)[ids].copy(),
                     aabb_half=aabb[:, 3:].copy())


def write_sole(p: SimToRealParams, geoms: SoleGeoms, mjx_model: Any, key: jax.Array, num_envs: int) -> Any:
    """Return mjx_model with a random sole size and position in every parallel environment."""
    from forget_me_not.environments.jax import terrain as terrain_module

    n = num_envs
    k_scale, k_shift = jax.random.split(key)
    scale = jax.random.uniform(k_scale, (n, 2), minval=1.0 - p.sole_scale, maxval=1.0 + p.sole_scale)
    shift = jax.random.uniform(k_shift, (n, 2, 2), minval=-1.0, maxval=1.0) * jnp.asarray([p.sole_shift, 0.5 * p.sole_shift])
    foot = jnp.asarray(geoms.foot)
    ids = geoms.ids
    radius = jnp.asarray(geoms.radius)[None] * scale[:, foot]
    grow = radius - jnp.asarray(geoms.radius)[None]
    pos = jnp.asarray(geoms.pos)[None] + jnp.concatenate([shift[:, foot], jnp.zeros((n, len(ids), 1))], axis=-1)
    geom_size = terrain_module._per_world(mjx_model.geom_size, n).at[:, ids, 0].set(radius)
    geom_pos = terrain_module._per_world(mjx_model.geom_pos, n).at[:, ids].set(pos)
    geom_rbound = terrain_module._per_world(mjx_model.geom_rbound, n).at[:, ids].set(jnp.asarray(geoms.rbound)[None] + grow)
    geom_aabb = terrain_module._per_world(mjx_model.geom_aabb, n)
    half = jnp.asarray(geoms.aabb_half)[None] + grow[..., None]
    if geom_aabb.shape[-1] == 6:
        geom_aabb = geom_aabb.at[:, ids, 3:].set(half)
    elif geom_aabb.shape[-2:] == (2, 3):
        geom_aabb = geom_aabb.at[:, ids, 1, :].set(half)
    else:
        raise NotImplementedError(f"sim_to_real: unrecognised geom_aabb layout {geom_aabb.shape[1:]}")
    return mjx_model.tree_replace({"geom_size": geom_size, "geom_pos": geom_pos, "geom_rbound": geom_rbound, "geom_aabb": geom_aabb})


def update(p: SimToRealParams, internal_state: Mapping[str, Any], foot: Mapping[str, jax.Array], torso_quat_wxyz: jax.Array,
           base_quat_wxyz: jax.Array, dt: float) -> Dict[str, jax.Array]:
    contact = foot["contact"]
    prev = internal_state[PREV_CONTACT_KEY]
    lift = foothold_module.early_liftoffs(prev, contact)
    swing, single = foothold_module.swing_height(foot["sole"], contact)
    debt = internal_state[DEBT_KEY] * math.exp(-float(dt) / p.lift_tau) + lift
    return {TILT_KEY: foothold_module.tilt(torso_quat_wxyz), PITCH_KEY: foothold_module.signed_pitch(torso_quat_wxyz),
            PELVIS_TILT_KEY: foothold_module.tilt(base_quat_wxyz), CONTACT_KEY: contact, PREV_CONTACT_KEY: contact,
            MARGIN_KEY: foot["margin"], SWING_KEY: swing, SINGLE_KEY: single, AIRBORNE_KEY: ~jnp.any(contact, axis=-1),
            LIFT_KEY: lift, DEBT_KEY: debt.astype(jnp.float32)}


def factor(p: SimToRealParams, state: Mapping[str, Any], phase: jax.Array, step_scale: jax.Array, general_scale: jax.Array) -> jax.Array:
    """Return the factor on the positive reward terms that carry SIM_TO_REAL_TAG, [N]."""
    f = jnp.ones_like(state[TILT_KEY])
    if p.tilt_sigma2 > 0.0:
        f = f * jnp.exp(-jnp.square(jnp.maximum(state[TILT_KEY] - p.tilt_band, 0.0)) / p.tilt_sigma2)
    if p.roll_sigma2 > 0.0:
        roll = jnp.sqrt(jnp.maximum(jnp.square(state[TILT_KEY]) - jnp.square(state[PITCH_KEY]), 0.0))
        f = f * jnp.exp(-jnp.square(jnp.maximum(roll - p.roll_band, 0.0)) / p.roll_sigma2)
    if p.back_sigma2 > 0.0:
        back = jnp.exp(-jnp.square(jnp.minimum(state[PITCH_KEY], 0.0)) / p.back_sigma2)
        f = f * (back if p.back_legs == "all" else jnp.where(phase == 2, back, 1.0))
    if p.edge_c > 0.0:
        f = f * jnp.exp(-p.edge_c * foothold_module.edge_deficit(state[MARGIN_KEY], state[CONTACT_KEY], p.edge_margin))
    if p.flight_c > 0.0:
        f = f * jnp.where(state[AIRBORNE_KEY], math.exp(-p.flight_c), 1.0)
    if p.lift_c > 0.0:
        f = f * jnp.exp(-p.lift_c * state[DEBT_KEY])
    s = general_scale if p.ramp == "general" else step_scale if p.ramp == "step" else jnp.ones_like(f)
    return (1.0 - s * (1.0 - f)).astype(jnp.float32)


def _need(internal_state: Mapping[str, Any], term: str) -> None:
    if TILT_KEY not in internal_state:
        raise ValueError(f"{term} needs the sim_to_real state (the locomotion command's params '{SIM_TO_REAL_PARAM}')")


def _phase(internal_state: Mapping[str, Any]) -> jax.Array:
    from forget_me_not.environments.jax import commands as commands_module

    return internal_state[commands_module.PHASE_KEY]


def sim_to_real_back_lean(task: Any, internal_state: Mapping[str, Any], legs: str = "home", side: str = "back") -> jax.Array:
    """Return the squared torso pitch (rad^2), backward only or both ways, [N]."""
    _need(internal_state, "sim_to_real_back_lean")
    pitch = internal_state[PITCH_KEY]
    value = jnp.square(jnp.minimum(pitch, 0.0) if side == "back" else pitch)
    return value if legs == "all" else jnp.where(_phase(internal_state) == 2, value, 0.0)


def sim_to_real_attitude(task: Any, internal_state: Mapping[str, Any], sigma: float = 0.4, sigma2: float = 0.0, body: str = "torso") -> jax.Array:
    _need(internal_state, "sim_to_real_attitude")
    a = internal_state[TILT_KEY] if body == "torso" else internal_state[PELVIS_TILT_KEY]
    value = jnp.exp(-jnp.square(a) / (sigma * sigma))
    if sigma2 > 0.0:
        value = value + jnp.exp(-jnp.square(a) / (sigma2 * sigma2))
    return value


def sim_to_real_edge(task: Any, internal_state: Mapping[str, Any], margin: float = 0.05, post_room: bool = False) -> jax.Array:
    """Return the edge deficit of the feet on the ground at margin (m), [N]."""
    _need(internal_state, "sim_to_real_edge")
    measured = internal_state[MARGIN_KEY]
    if post_room:
        from forget_me_not.environments.jax import post_room as post_room_module  # noqa: PLC0415

        measured = post_room_module.edge_margin(internal_state, measured, margin)
    return foothold_module.edge_deficit(measured, internal_state[CONTACT_KEY], margin)


def sim_to_real_flight(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    _need(internal_state, "sim_to_real_flight")
    return internal_state[AIRBORNE_KEY].astype(jnp.float32)


def sim_to_real_swing(task: Any, internal_state: Mapping[str, Any], height: float = 0.10, sigma: float = 0.035) -> jax.Array:
    """Return the swing clearance kernel summed over the feet in single support, [N]."""
    _need(internal_state, "sim_to_real_swing")
    kernel = jnp.exp(-jnp.square(internal_state[SWING_KEY] - height) / (sigma * sigma))
    return jnp.sum(jnp.where(internal_state[SINGLE_KEY], kernel, 0.0), axis=-1)


def sim_to_real_liftoff(task: Any, internal_state: Mapping[str, Any]) -> jax.Array:
    _need(internal_state, "sim_to_real_liftoff")
    return internal_state[LIFT_KEY]


REWARD_TERMS = {"sim_to_real_back_lean": sim_to_real_back_lean, "sim_to_real_attitude": sim_to_real_attitude, "sim_to_real_edge": sim_to_real_edge, "sim_to_real_flight": sim_to_real_flight,
                "sim_to_real_swing": sim_to_real_swing, "sim_to_real_liftoff": sim_to_real_liftoff}


def log_terms(internal_state: Mapping[str, Any], dt: float) -> Dict[str, jax.Array]:
    f = internal_state[FACTOR_KEY]
    pf = {key: internal_state[key] for key in PF_LOG_KEYS if key in internal_state}
    return {**pf, "sim_to_real_factor": jnp.mean(f), "sim_to_real_factor_low": jnp.mean((f < 0.9).astype(jnp.float32)),
            "sim_to_real_liftoffs_per_s": jnp.mean(internal_state[LIFT_KEY]) / float(dt),
            "sim_to_real_airborne": jnp.mean(internal_state[AIRBORNE_KEY].astype(jnp.float32))}
