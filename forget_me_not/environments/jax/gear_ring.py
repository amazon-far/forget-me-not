"""Oscillation of the joint encoders after each touchdown, added to the actor's observations."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from holosoma import robot_profile

RING_PARAM = "gear_ring"
RESET_STREAM = 5050
STEP_SALT = 5051
GROUP = "actor_obs"
TERMS = ("dof_pos", "dof_vel")
LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
KNEE = 3

X_KEY = "gear_ring_x"  # [N, legs, modes] rad, the modes are sagittal and lateral
V_KEY = "gear_ring_v"
PHI_KEY = "gear_ring_phi"
GAIN_KEY = "gear_ring_gain"
AMP_KEY = "gear_ring_amp"
PPOS_KEY = "gear_ring_ppos"
BETA_KEY = "gear_ring_beta"
GAMMA_KEY = "gear_ring_gamma"
AIR_KEY = "gear_ring_air"
SINCE_KEY = "gear_ring_since"
TAU_SIGN_KEY = "gear_ring_tau_sign"
LAST_KEY = "gear_ring_last"
PLAY_KEY = "gear_ring_play"
FOOT_Z_KEY = "gear_ring_foot_z"
FOOT_VZ_KEY = "gear_ring_foot_vz"
TD_KEY = "gear_ring_td"
KEYS = (X_KEY, V_KEY, PHI_KEY, GAIN_KEY, AMP_KEY, PPOS_KEY, BETA_KEY, GAMMA_KEY, AIR_KEY, SINCE_KEY, TAU_SIGN_KEY, LAST_KEY,
        PLAY_KEY, FOOT_Z_KEY, FOOT_VZ_KEY, TD_KEY)
# The state is stored as three packed arrays. The keys above name the unpacked views.
EPI_KEY = "gear_ring_epi"
DYN_KEY = "gear_ring_dyn"
CNT_KEY = "gear_ring_cnt"
PACKED_KEYS = (EPI_KEY, DYN_KEY, CNT_KEY)
_RESET_WIDTH = 34
_CAP = 1 << 20


def _profile(name: str) -> Any:
    return robot_profile.value(f"gear_ring.{name}")


def _pair(name: str) -> Tuple[float, float]:
    lo, hi = _profile(name)
    return (float(lo), float(hi))


def _float(name: str) -> float:
    return float(_profile(name))


def _int(name: str) -> int:
    value = _profile(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"robot profile gear_ring.{name} must be an integer, got {value!r}")
    return value


@dataclasses.dataclass(frozen=True)
class RingParams:
    f_sag_hz: Tuple[float, float] = _pair("f_sag_hz")
    f_lat_hz: Tuple[float, float] = _pair("f_lat_hz")
    zeta_sag: Tuple[float, float] = _pair("zeta_sag")
    zeta_lat: Tuple[float, float] = _pair("zeta_lat")
    amp_sag: float = _float("amp_sag")  # rad/s on the knee
    amp_lat: float = _float("amp_lat")  # rad/s on the ankle roll
    k_ep: Tuple[float, float] = _pair("k_ep")  # factor on both amplitudes, drawn per episode
    free_share: float = _float("free_share")
    sigma: float = _float("sigma")  # log-normal spread of the kick size
    p_pos: Tuple[float, float] = _pair("p_pos")  # probability of a positive kick
    beta: Tuple[float, float] = _pair("beta")  # a gear-play kick is this share of the last kick
    gamma: Tuple[float, float] = _pair("gamma")  # exponent of the impact speed
    v_ref: float = _float("v_ref")  # m/s, reference downward foot speed
    gain_hip_pitch: float = _float("gain_hip_pitch")
    gain_ankle_pitch: float = _float("gain_ankle_pitch")
    gain_hip_yaw: float = _float("gain_hip_yaw")
    gain_hip_roll: float = _float("gain_hip_roll")
    gain_jitter: Tuple[float, float] = _pair("gain_jitter")
    on_n: float = _float("on_n")  # N, a foot is loaded above this force
    min_air_substeps: int = _int("min_air_substeps")
    play_substeps: int = _int("play_substeps")
    pd_reads_ring: bool = False

    @staticmethod
    def from_params(params: Mapping[str, Any]) -> "RingParams":
        fields = {f.name: f for f in dataclasses.fields(RingParams)}
        unknown = set(params) - set(fields)
        if unknown:
            raise ValueError(f"gear_ring: unknown params {sorted(unknown)} (known: {sorted(fields)})")
        kw: Dict[str, Any] = {}
        for name, value in params.items():
            default = fields[name].default
            if isinstance(default, tuple):
                pair = tuple(float(v) for v in value)
                if len(pair) != 2 or pair[0] > pair[1]:
                    raise ValueError(f"gear_ring: {name} must be [low, high] with low <= high, got {value!r}")
                kw[name] = pair
            elif isinstance(default, bool):
                kw[name] = bool(value)
            elif isinstance(default, int):
                kw[name] = int(value)
            else:
                kw[name] = float(value)
        p = RingParams(**kw)
        if not (0.0 < p.f_sag_hz[0] and 0.0 < p.f_lat_hz[0] and 0.0 < min(p.zeta_sag[0], p.zeta_lat[0]) and max(p.zeta_sag[1], p.zeta_lat[1]) < 1.0):
            raise ValueError("gear_ring: frequencies > 0 and the damping ratio in (0, 1)")
        if min(p.amp_sag, p.amp_lat, p.k_ep[0], p.sigma, p.beta[0], p.gamma[0], p.on_n) < 0.0 or p.v_ref <= 0.0:
            raise ValueError("gear_ring: amplitudes, k_ep, sigma, beta, gamma, on_n >= 0 and v_ref > 0")
        if not (0.0 <= p.free_share <= 1.0 and 0.0 <= p.p_pos[0] and p.p_pos[1] <= 1.0):
            raise ValueError("gear_ring: free_share and p_pos are shares in [0, 1]")
        if p.min_air_substeps < 1 or p.play_substeps < 0 or p.gain_jitter[0] < 0.0:
            raise ValueError("gear_ring: min_air_substeps >= 1, play_substeps >= 0, gain_jitter >= 0")
        return p


def spec_from_config(config: Any) -> RingParams | None:
    term = config.command.setup_terms.get("locomotion_command") if getattr(config, "command", None) is not None else None
    params = (term.params or {}) if term is not None else {}
    if RING_PARAM not in params:
        return None
    return RingParams.from_params(dict(params[RING_PARAM] or {}))


def leg_indices(dof_names: Sequence[str]) -> np.ndarray:
    names = [str(n) for n in dof_names]
    out = np.zeros((2, len(LEG_JOINTS)), dtype=np.int32)
    for leg, side in enumerate(("left", "right")):
        for j, stem in enumerate(LEG_JOINTS):
            hits = [i for i, n in enumerate(names) if n.endswith(f"{side}_{stem}_joint") or n == f"{side}_{stem}"]
            if len(hits) != 1:
                raise ValueError(f"gear_ring: no single dof named {side}_{stem}_joint in {names}")
            out[leg, j] = hits[0]
    return out


def step_matrix(f_hz: jax.Array, zeta: jax.Array, h: float) -> jax.Array:
    """Return the exact step of x'' + 2 zeta w x' + w^2 x = 0 over h seconds. Shape [..., 4]."""
    w = 2.0 * math.pi * f_hz
    s = zeta * w
    wd = w * jnp.sqrt(1.0 - zeta * zeta)
    e = jnp.exp(-s * h)
    c, sn = jnp.cos(wd * h), jnp.sin(wd * h)
    return jnp.stack([e * (c + s * sn / wd), e * sn / wd, -e * w * w * sn / wd, e * (c - s * sn / wd)], axis=-1)


def reset_state(p: RingParams, n: int, key: jax.Array, sim_dt: float) -> Dict[str, jax.Array]:
    u = jax.random.uniform(key, (n, _RESET_WIDTH), jnp.float32)
    lin = lambda c, r: r[0] + (r[1] - r[0]) * u[:, c]
    f = jnp.stack([lin(0, p.f_sag_hz), lin(1, p.f_lat_hz)], axis=-1)
    lo = jnp.asarray([math.log(p.zeta_sag[0]), math.log(p.zeta_lat[0])], jnp.float32)
    hi = jnp.asarray([math.log(p.zeta_sag[1]), math.log(p.zeta_lat[1])], jnp.float32)
    lz = lo + (hi - lo) * u[:, 2:4]
    phi = step_matrix(f, jnp.exp(lz), float(sim_dt))
    free = u[:, 4] < p.free_share
    amp = jnp.asarray([p.amp_sag, p.amp_lat], jnp.float32)[None, :] * (p.k_ep[0] + (p.k_ep[1] - p.k_ep[0]) * u[:, 5:7])
    amp = jnp.where(free[:, None], 0.0, amp)
    jit = p.gain_jitter[0] + (p.gain_jitter[1] - p.gain_jitter[0]) * u[:, 7:19].reshape(n, 2, 6)
    sign = jnp.where(u[:, 19:31].reshape(n, 2, 6) < 0.5, -1.0, 1.0)
    base = jnp.asarray([p.gain_hip_pitch, p.gain_hip_roll, p.gain_hip_yaw, 1.0, p.gain_ankle_pitch, 1.0], jnp.float32)
    lateral_sign = jnp.asarray([0.0, 1.0, 1.0, 0.0, 0.0, 0.0], jnp.float32)
    reference = jnp.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 1.0], jnp.float32)
    gain_sign = lateral_sign * sign + (1.0 - lateral_sign)
    gain = base * gain_sign * (reference + (1.0 - reference) * jit)
    z2 = jnp.zeros((n, 2), jnp.float32)
    return pack({X_KEY: jnp.zeros((n, 2, 2), jnp.float32), V_KEY: jnp.zeros((n, 2, 2), jnp.float32), PHI_KEY: phi.astype(jnp.float32),
                 GAIN_KEY: gain.astype(jnp.float32), AMP_KEY: amp.astype(jnp.float32),
                 PPOS_KEY: lin(31, p.p_pos), BETA_KEY: lin(32, p.beta), GAMMA_KEY: lin(33, p.gamma),
                 AIR_KEY: jnp.zeros((n, 2), jnp.int32), SINCE_KEY: jnp.full((n, 2), _CAP, jnp.int32), TAU_SIGN_KEY: z2,
                 LAST_KEY: z2, PLAY_KEY: jnp.zeros((n, 2), bool), FOOT_Z_KEY: z2, FOOT_VZ_KEY: z2, TD_KEY: jnp.zeros((n, 2), jnp.int32)})


def pack(state: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    n = state[X_KEY].shape[0]
    f = lambda k: state[k].astype(jnp.float32).reshape(n, -1)
    epi = jnp.concatenate([f(PHI_KEY), f(GAIN_KEY), f(AMP_KEY), f(PPOS_KEY), f(BETA_KEY), f(GAMMA_KEY)], axis=-1)
    dyn = jnp.concatenate([f(X_KEY), f(V_KEY), f(TAU_SIGN_KEY), f(LAST_KEY), f(FOOT_Z_KEY), f(FOOT_VZ_KEY)], axis=-1)
    cnt = jnp.concatenate([state[k].astype(jnp.int32).reshape(n, -1) for k in (AIR_KEY, SINCE_KEY, TD_KEY, PLAY_KEY)], axis=-1)
    return {EPI_KEY: epi, DYN_KEY: dyn, CNT_KEY: cnt}


def unpack(state: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    e, d, c = state[EPI_KEY], state[DYN_KEY], state[CNT_KEY]
    n = e.shape[0]
    return {PHI_KEY: e[:, 0:8].reshape(n, 2, 4), GAIN_KEY: e[:, 8:20].reshape(n, 2, 6), AMP_KEY: e[:, 20:22], PPOS_KEY: e[:, 22],
            BETA_KEY: e[:, 23], GAMMA_KEY: e[:, 24],
            X_KEY: d[:, 0:4].reshape(n, 2, 2), V_KEY: d[:, 4:8].reshape(n, 2, 2), TAU_SIGN_KEY: d[:, 8:10], LAST_KEY: d[:, 10:12],
            FOOT_Z_KEY: d[:, 12:14], FOOT_VZ_KEY: d[:, 14:16],
            AIR_KEY: c[:, 0:2], SINCE_KEY: c[:, 2:4], TD_KEY: c[:, 4:6], PLAY_KEY: c[:, 6:8] > 0}


def _views(state: Mapping[str, jax.Array]) -> Mapping[str, jax.Array]:
    return unpack(state) if EPI_KEY in state else state


def initial_state(p: RingParams, n: int, sim_dt: float) -> Dict[str, jax.Array]:
    return reset_state(p, n, jax.random.PRNGKey(0), sim_dt)


def begin_step(state: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    v = _views(state)
    return {key: v[key] for key in KEYS} | {TD_KEY: jnp.zeros_like(v[TD_KEY])}


def step_draws(key: jax.Array, n: int) -> Tuple[jax.Array, jax.Array]:
    """Return the normal and the uniform draws for the kicks of one time step, [N, 2, 2] each."""
    # Two Box-Muller normals and two sign uniforms per leg from one uniform draw
    u = jax.random.uniform(key, (n, 2, 4), jnp.float32)
    r = jnp.sqrt(-2.0 * jnp.log(1.0 - u[..., 0]))  # 1 - u in (0, 1]
    a = 2.0 * math.pi * u[..., 1]
    return jnp.stack([r * jnp.cos(a), r * jnp.sin(a)], axis=-1), u[..., 2:4]


def propagate(state: Mapping[str, jax.Array]) -> Tuple[jax.Array, jax.Array]:
    phi = state[PHI_KEY][:, None, :, :]
    x, v = state[X_KEY], state[V_KEY]
    return phi[..., 0] * x + phi[..., 1] * v, phi[..., 2] * x + phi[..., 3] * v


def substep(p: RingParams, state: Mapping[str, jax.Array], normal: jax.Array, foot_z: jax.Array, knee_tau: jax.Array,
            draw_normal: jax.Array, draw_uniform: jax.Array, sim_dt: float) -> Dict[str, jax.Array]:
    """Advance the oscillation by one physics substep and add the touchdown and gear-play kicks."""
    x, v = propagate(state)
    loaded = normal > p.on_n
    td = loaded & (state[AIR_KEY] >= p.min_air_substeps)
    v_imp = jnp.maximum(-state[FOOT_VZ_KEY], 0.0)
    speed = jnp.clip(v_imp / p.v_ref, 0.5, 2.0) ** state[GAMMA_KEY][:, None]
    size = state[AMP_KEY][:, None, :] * jnp.exp(p.sigma * draw_normal) * speed[..., None]
    sign_s = jnp.where(draw_uniform[..., 0] < state[PPOS_KEY][:, None], 1.0, -1.0)
    sign_t = jnp.where(draw_uniform[..., 1] < 0.5, 1.0, -1.0)
    kick = size * jnp.stack([sign_s, sign_t], axis=-1)
    tdf = td.astype(jnp.float32)
    v = v + tdf[..., None] * kick
    # Gear play: one more kick when the knee torque flips sign within play_substeps
    tau_sign = jnp.sign(knee_tau).astype(jnp.float32)
    since = jnp.where(td, 0, jnp.minimum(state[SINCE_KEY] + 1, _CAP))
    play_open = state[PLAY_KEY] & (since <= p.play_substeps) & ~td
    flip = play_open & (tau_sign != 0.0) & (state[TAU_SIGN_KEY] != 0.0) & (tau_sign != state[TAU_SIGN_KEY])
    play_kick = jnp.where(flip, state[BETA_KEY][:, None] * state[LAST_KEY], 0.0)
    v = v.at[..., 0].add(play_kick)
    vz = (foot_z - state[FOOT_Z_KEY]) / float(sim_dt)
    return {X_KEY: x.astype(jnp.float32), V_KEY: v.astype(jnp.float32),
            AIR_KEY: jnp.where(loaded, 0, jnp.minimum(state[AIR_KEY] + 1, _CAP)).astype(jnp.int32),
            SINCE_KEY: since.astype(jnp.int32), TAU_SIGN_KEY: jnp.where(td, tau_sign, state[TAU_SIGN_KEY]),
            LAST_KEY: jnp.where(td, kick[..., 0], state[LAST_KEY]), PLAY_KEY: jnp.where(td, p.play_substeps > 0, play_open & ~flip),
            FOOT_Z_KEY: foot_z.astype(jnp.float32), FOOT_VZ_KEY: vz.astype(jnp.float32),
            TD_KEY: (state[TD_KEY] + td.astype(jnp.int32)).astype(jnp.int32)}


def readout(state: Mapping[str, jax.Array], legs: np.ndarray, num_dof: int) -> Tuple[jax.Array, jax.Array]:
    """Return the position and velocity offsets [N, num_dof], which are 0 off the leg joints."""
    mode = np.asarray([0, 1, 1, 0, 0, 1])
    state = _views(state)
    gain = state[GAIN_KEY]
    x, v = state[X_KEY], state[V_KEY]
    q_leg = gain * x[:, :, mode]
    dq_leg = gain * v[:, :, mode]
    n = x.shape[0]
    flat = np.asarray(legs).reshape(-1)
    if np.array_equal(flat, np.arange(flat.size)):
        pad = jnp.zeros((n, int(num_dof) - flat.size), jnp.float32)
        return (jnp.concatenate([q_leg.reshape(n, -1), pad], axis=-1), jnp.concatenate([dq_leg.reshape(n, -1), pad], axis=-1))
    idx = jnp.asarray(flat)
    q = jnp.zeros((n, int(num_dof)), jnp.float32).at[:, idx].set(q_leg.reshape(n, -1))
    dq = jnp.zeros((n, int(num_dof)), jnp.float32).at[:, idx].set(dq_leg.reshape(n, -1))
    return q, dq


def additive(state: Mapping[str, jax.Array], legs: np.ndarray, num_dof: int) -> Dict[str, jax.Array]:
    q, dq = readout(state, legs, num_dof)
    return {TERMS[0]: q, TERMS[1]: dq}


def log_terms(state: Mapping[str, jax.Array], dt: float) -> Dict[str, jax.Array]:
    state = _views(state)
    v = state[V_KEY]
    return {"gear_ring_td_hz": jnp.mean(state[TD_KEY].astype(jnp.float32)) / float(dt),
            "gear_ring_v_sag_rms": jnp.sqrt(jnp.mean(jnp.square(v[..., 0]))),
            "gear_ring_v_lat_rms": jnp.sqrt(jnp.mean(jnp.square(v[..., 1])))}
