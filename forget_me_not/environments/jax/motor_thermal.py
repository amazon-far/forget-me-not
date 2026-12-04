"""Winding temperature model of the motors, its cut-out termination and the joint torque caps."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from holosoma import robot_profile

# TERM names both the reset term and the termination term
TERM = "motor_thermal"
OBS_TERM = "motor_temperature"
PARAMS = ("enabled", "a_scale_range", "tc_scale_range", "start_c_range", "housing_c_range", "cut_c", "warn_c", "carry_p", "carry_rest_s_range",
          "fit")
ROBOT_PARAMS = ("fit", "a_scale_range", "tc_scale_range", "start_c_range", "housing_c_range", "cut_c", "warn_c")


def _robot_default(name: str) -> Any:
    v = robot_profile.value(f"motor_thermal.{name}")
    return tuple(float(x) for x in v) if isinstance(v, list) else (str(v) if name == "fit" else float(v))


DEFAULTS: Dict[str, Any] = {"enabled": True, **{k: _robot_default(k) for k in ROBOT_PARAMS if k != "fit"}, "carry_p": 0.0,
                            "carry_rest_s_range": (0.0, 120.0), "fit": _robot_default("fit")}
CARRY_SALT = 4344
ALPHA = 0.0039  # rise of the copper resistance per degree Celsius
REF_C = 40.0  # reference temperature of the resistance (C)
# A thermal fit holds per joint the heating gain a (C/s/Nm^2) and the cooling time constant tc (s)
FIT_KIND = "thermal_fit"


def fit_table(name: str) -> Dict[str, Tuple[float, float]]:
    return {k: (float(v[0]), float(v[1])) for k, v in robot_profile.dataset(name, FIT_KIND)["file"]["fit"].items()}


_FIT = robot_profile.dataset(DEFAULTS["fit"], FIT_KIND)["file"]
MODEL_DEFAULT: Dict[str, Tuple[float, float]] = fit_table(DEFAULTS["fit"])
FIT_KEYS: Dict[str, str] = {"hip_pitch": "hip_p", "hip_roll": "hip_r", "knee": "knee", "ankle_pitch": "ank_p", "ankle_roll": "ank_r",
                            "shoulder_pitch": "sh_p", "shoulder_roll": "sh_r", "elbow": "elb", "wrist_roll": "wr_r", "wrist_pitch": "wr_p",
                            "wrist_yaw": "wr_y"}
BORROWED: Dict[str, str] = dict(_FIT["borrowed"])
KNEE_HOLD: Dict[str, Tuple[float, float]] = {k: tuple(v) for k, v in _FIT["replaced"]["knee_hold"].items()}  # type: ignore[misc]
KNEE_JOINT_FIT: Tuple[float, float] = tuple(_FIT["replaced"]["knee_joint_fit"])  # type: ignore[assignment]
WRIST_PITCH_HOLD: Dict[str, Tuple[float, float]] = {k: tuple(v) for k, v in _FIT["replaced"]["wrist_pitch_hold"].items()}  # type: ignore[misc]
# State keys, each of shape [num_envs, num_dof]
TEMP_KEY = "motor_temp_c"
PEAK_KEY = "motor_temp_peak_c"
HOUSING_KEY = "motor_housing_c"
A_KEY = "motor_thermal_a"
TC_KEY = "motor_thermal_tc"
STATE_KEYS = (TEMP_KEY, PEAK_KEY, HOUSING_KEY, A_KEY, TC_KEY)
WARN_KEY = "motor_temp_warn_s"  # [num_envs], time in the warning zone
SALT = 4343
INFO_PREFIX = "Env/thermal_"


def joint_type(name: str) -> str:
    out = str(name)
    for prefix in ("left_", "right_"):
        if out.startswith(prefix):
            out = out[len(prefix):]
    return out[: -len("_joint")] if out.endswith("_joint") else out


@dataclasses.dataclass(frozen=True)
class ThermalSpec:
    a: np.ndarray
    tc: np.ndarray
    a_scale_range: Tuple[float, float]
    tc_scale_range: Tuple[float, float]
    start_c_range: Tuple[float, float]
    housing_c_range: Tuple[float, float]
    cut_c: float
    warn_c: float  # lower end of the warning zone (C)
    types: Tuple[str, ...]
    type_names: Tuple[str, ...]
    carry_p: float = 0.0  # probability to start with the last episode's heat
    carry_rest_s_range: Tuple[float, float] = (0.0, 120.0)

    @property
    def num_dof(self) -> int:
        return int(self.a.shape[0])


def _pair(name: str, value: Any) -> Tuple[float, float]:
    lo, hi = (float(v) for v in value)
    if not lo <= hi:
        raise ValueError(f"{TERM}.{name}: a range lo <= hi, not {value!r}")
    return lo, hi


def spec_from(reset_term: Any, termination_names: Sequence[str], dof_names: Sequence[str]) -> ThermalSpec | None:
    has_end = TERM in tuple(termination_names)
    params = None if reset_term is None else dict(getattr(reset_term, "params", None) or {})
    if params is not None and not bool(params.get("enabled", True)):
        params = None
    if params is None:
        if has_end:
            raise ValueError(f"termination term {TERM} needs the model: randomization.reset_terms.{TERM}")
        return None
    unknown = set(params) - set(PARAMS)
    if unknown:
        raise ValueError(f"{TERM}: unknown params {sorted(unknown)} (known: {list(PARAMS)})")
    if not has_end:
        raise ValueError(f"randomization.reset_terms.{TERM} needs its ending: termination.terms.{TERM} (is_timeout false)")
    p = {**DEFAULTS, **params}
    ranges = {k: _pair(k, p[k]) for k in ("a_scale_range", "tc_scale_range", "start_c_range", "housing_c_range")}
    for k in ("a_scale_range", "tc_scale_range"):
        if ranges[k][0] <= 0.0:
            raise ValueError(f"{TERM}.{k}: factors > 0, not {ranges[k]}")
    cut = float(p["cut_c"])
    if cut <= 100.0 or ranges["start_c_range"][1] >= cut or ranges["housing_c_range"][1] >= cut:
        raise ValueError(f"{TERM}: cut_c {cut} must be over 100 C and over the start and housing ranges")
    warn = float(p["warn_c"])
    if not 0.0 < warn < cut:
        raise ValueError(f"{TERM}: warn_c {warn} must be under cut_c {cut}")
    carry_p = float(p["carry_p"])
    if not 0.0 <= carry_p <= 1.0:
        raise ValueError(f"{TERM}: carry_p is a probability in [0, 1], not {carry_p}")
    rest = _pair("carry_rest_s_range", p["carry_rest_s_range"])
    if rest[0] < 0.0:
        raise ValueError(f"{TERM}: carry_rest_s_range starts at >= 0 s, not {rest}")
    model = MODEL_DEFAULT if p["fit"] == DEFAULTS["fit"] else fit_table(str(p["fit"]))
    missing = [n for n in dof_names if n not in model]
    if missing:
        raise ValueError(f"{TERM}: no fitted model for {missing} (fit {p['fit']!r})")
    a = np.asarray([model[n][0] for n in dof_names], np.float32)
    tc = np.asarray([model[n][1] for n in dof_names], np.float32)
    types = tuple(joint_type(n) for n in dof_names)
    type_names = tuple(dict.fromkeys(types))
    return ThermalSpec(a=a, tc=tc, cut_c=cut, warn_c=warn, types=types, type_names=type_names, carry_p=carry_p, carry_rest_s_range=rest, **ranges)


def check_termination(term: Any) -> None:
    if term.is_timeout:
        raise ValueError(f"{TERM} is the motors' own cut: a termination (is_timeout false), not a time-out")
    if term.params:
        raise ValueError(f"termination {TERM} takes no params (the model and the cut are randomization.reset_terms.{TERM}'s)")


def initial_state(spec: ThermalSpec, num_envs: int) -> Dict[str, jax.Array]:
    return {**{key: jnp.zeros((int(num_envs), spec.num_dof), jnp.float32) for key in STATE_KEYS},
            WARN_KEY: jnp.zeros((int(num_envs),), jnp.float32)}


def reset_state(spec: ThermalSpec, num_envs: int, key: jax.Array) -> Dict[str, jax.Array]:
    shape = (int(num_envs), spec.num_dof)
    ka, kt, ks, kh = jax.random.split(jax.random.fold_in(key, SALT), 4)

    def u(k, lohi):
        return jax.random.uniform(k, shape, jnp.float32, lohi[0], lohi[1])

    housing = u(kh, spec.housing_c_range)
    start = jnp.maximum(u(ks, spec.start_c_range), housing)
    return {TEMP_KEY: start, PEAK_KEY: start, HOUSING_KEY: housing, WARN_KEY: jnp.zeros((int(num_envs),), jnp.float32),
            A_KEY: jnp.asarray(spec.a)[None, :] * u(ka, spec.a_scale_range),
            TC_KEY: jnp.asarray(spec.tc)[None, :] * u(kt, spec.tc_scale_range)}


def carry(spec: ThermalSpec, fresh: Mapping[str, jax.Array], prev: Mapping[str, jax.Array], key: jax.Array) -> Dict[str, jax.Array]:
    """With probability carry_p, keep the last episode's motors and heat, cooled over a rest."""
    n = fresh[TEMP_KEY].shape[0]
    k_keep, k_rest = jax.random.split(jax.random.fold_in(key, CARRY_SALT))
    # A housing temperature of zero marks an environment without an earlier episode
    valid = prev[HOUSING_KEY][:, 0] > 0.0
    keep = valid & (jax.random.uniform(k_keep, (n,), jnp.float32) < float(spec.carry_p))
    lo, hi = spec.carry_rest_s_range
    rest = jax.random.uniform(k_rest, (n,), jnp.float32, lo, hi)
    housing, tc = prev[HOUSING_KEY], jnp.maximum(prev[TC_KEY], 1e-3)
    cooled = housing + (prev[TEMP_KEY] - housing) * jnp.exp(-rest[:, None] / tc)
    cooled = jnp.minimum(cooled, float(spec.warn_c))
    k = keep[:, None]
    out = dict(fresh)
    out[TEMP_KEY] = jnp.where(k, cooled, fresh[TEMP_KEY])
    out[PEAK_KEY] = out[TEMP_KEY]
    for key_ in (HOUSING_KEY, A_KEY, TC_KEY):
        out[key_] = jnp.where(k, prev[key_], fresh[key_])
    return out


def reset_draws(spec: ThermalSpec, num_envs: int, key: jax.Array, prev: Mapping[str, Any]) -> Dict[str, jax.Array]:
    fresh = reset_state(spec, num_envs, key)
    if float(spec.carry_p) <= 0.0:
        return fresh
    return carry(spec, fresh, prev, key)


def advance(temp: jax.Array, housing: jax.Array, a: jax.Array, tc: jax.Array, tau_sq: jax.Array, dt: float) -> jax.Array:
    """Advance the winding temperature by dt seconds. tau_sq is the mean squared torque (Nm^2)."""
    heat = a * tau_sq * (1.0 + ALPHA * (temp - REF_C))
    cool = (temp - housing) / tc
    return temp + float(dt) * (heat - cool)


def update(spec: ThermalSpec, state: Mapping[str, jax.Array], tau_sq: jax.Array, dt: float) -> Dict[str, jax.Array]:
    temp = advance(state[TEMP_KEY], state[HOUSING_KEY], state[A_KEY], state[TC_KEY], tau_sq.astype(jnp.float32), dt)
    warn = jnp.any((temp >= spec.warn_c) & (temp < spec.cut_c), axis=-1)
    return {TEMP_KEY: temp, PEAK_KEY: jnp.maximum(state[PEAK_KEY], temp), WARN_KEY: state[WARN_KEY] + float(dt) * warn.astype(jnp.float32)}


def cut(spec: ThermalSpec, state: Mapping[str, jax.Array]) -> jax.Array:
    return jnp.any(state[TEMP_KEY] >= spec.cut_c, axis=-1)


def observation(spec: ThermalSpec, state: Mapping[str, Any]) -> jax.Array:
    """Return the winding temperatures. REF_C maps to -1 and the cut-out temperature to 1."""
    return jnp.clip(2.0 * (state[TEMP_KEY] - REF_C) / (spec.cut_c - REF_C) - 1.0, -2.0, 2.0)


def info_keys(spec: ThermalSpec) -> Tuple[str, ...]:
    return (f"{INFO_PREFIX}peak_c", f"{INFO_PREFIX}warn_s", *(f"{INFO_PREFIX}end_{t}" for t in spec.type_names),
            *(f"{INFO_PREFIX}hot_{t}" for t in spec.type_names))


def info(spec: ThermalSpec, state: Mapping[str, jax.Array], fired: jax.Array, done: jax.Array) -> Dict[str, jax.Array]:
    peak = state[PEAK_KEY]
    at = state[TEMP_KEY] >= spec.cut_c
    hottest = jnp.argmax(peak, axis=-1)
    types = np.asarray(spec.types)
    out = {f"{INFO_PREFIX}peak_c": jnp.max(peak, axis=-1).astype(jnp.float32), f"{INFO_PREFIX}warn_s": state[WARN_KEY].astype(jnp.float32)}
    for t in spec.type_names:
        cols = np.flatnonzero(types == t)
        in_type = jnp.any(at[:, cols], axis=-1)
        out[f"{INFO_PREFIX}end_{t}"] = (fired & in_type).astype(jnp.float32)
        out[f"{INFO_PREFIX}hot_{t}"] = (done & jnp.isin(hottest, jnp.asarray(cols))).astype(jnp.float32)
    return out


def blank(spec: ThermalSpec, num_envs: int) -> Dict[str, jax.Array]:
    return {key: jnp.zeros((int(num_envs),), jnp.float32) for key in info_keys(spec)}


def log_terms(state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    return {"thermal_max_c": jnp.mean(jnp.max(state[TEMP_KEY], axis=-1))}


CAP_PARAM = "torque_limits"
CAPS_KIND = "torque_caps"
# Peak motor torque per joint type (Nm)
CAPS_DATA_SHEET: Dict[str, float] = {k: float(v) for k, v in robot_profile.dataset("data_sheet", CAPS_KIND)["file"]["caps"].items()}
PRESETS = ("data_sheet", "effort_list")


def torque_caps(params: Mapping[str, Any] | None, dof_names: Sequence[str], effort: Sequence[float]) -> np.ndarray | None:
    """Return the torque cap of each joint in Nm, or None when the param torque_limits is absent.
    The param is a mapping from a part of a joint name to Nm, or "data_sheet", or "effort_list"."""
    raw = (params or {}).get(CAP_PARAM)
    if raw is None:
        return None
    if isinstance(raw, str):
        if raw == "effort_list":
            return np.asarray(effort, np.float32).copy()
        if raw == "data_sheet" or raw in robot_profile.dataset_names(CAPS_KIND):
            table = CAPS_DATA_SHEET if raw == "data_sheet" else {k: float(v) for k, v in robot_profile.dataset(raw, CAPS_KIND)["file"]["caps"].items()}
            missing = [n for n in dof_names if joint_type(n) not in table]
            if missing:
                raise ValueError(f"{CAP_PARAM} {raw}: no cap for {missing}")
            return np.asarray([table[joint_type(n)] for n in dof_names], np.float32)
        raise ValueError(f"{CAP_PARAM}: a mapping {{DOF-name pattern: Nm}} or one of {PRESETS} (or a torque-cap data set), not {raw!r}")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"{CAP_PARAM}: a mapping {{DOF-name pattern: Nm}}, not {raw!r}")
    caps = np.asarray(effort, np.float32).copy()
    owner: Dict[int, str] = {}
    for pattern, value in raw.items():
        cap = float(value)
        if not cap > 0.0:
            raise ValueError(f"{CAP_PARAM}.{pattern}: a cap > 0 Nm, not {value!r}")
        hits = [i for i, n in enumerate(dof_names) if str(pattern) in n]
        if not hits:
            raise ValueError(f"{CAP_PARAM}: the pattern {pattern!r} names no DOF")
        for i in hits:
            if i in owner:
                raise ValueError(f"{CAP_PARAM}: DOF {dof_names[i]!r} is named by both {owner[i]!r} and {pattern!r}")
            owner[i] = str(pattern)
            caps[i] = cap
    return caps


def apply_caps(mj_model: Any, dof_names: Sequence[str], caps: np.ndarray, prefix: str = "") -> None:
    import mujoco

    for name, cap in zip(dof_names, np.asarray(caps, np.float64).tolist()):
        j = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
        if j < 0:
            raise ValueError(f"{CAP_PARAM}: no joint {prefix + name!r} in the model")
        acts = [k for k in range(mj_model.nu) if int(mj_model.actuator_trnid[k, 0]) == j]
        if len(acts) != 1:
            raise ValueError(f"{CAP_PARAM}: DOF {name!r} needs exactly one actuator, has {len(acts)}")
        if mj_model.actuator_ctrllimited[acts[0]]:
            mj_model.actuator_ctrlrange[acts[0]] = (-cap, cap)
        if mj_model.jnt_actfrclimited[j]:
            mj_model.jnt_actfrcrange[j] = (-cap, cap)


def bind(groups: Dict[str, Any], spec: ThermalSpec | None) -> Dict[str, Any]:
    """Connect the critic's temperature observation to the thermal model."""
    if not any(term.name == OBS_TERM for group in groups.values() for term in group.terms):
        return groups
    actor = groups.get("actor_obs")
    if actor is not None and any(term.name == OBS_TERM for term in actor.terms):
        raise ValueError(f"{OBS_TERM}: the motors' winding temperatures are a privileged critic input, never an actor input")
    if spec is None:
        raise ValueError(f"{OBS_TERM} needs the model: randomization.reset_terms.{TERM}")

    def term_fn(view: Any, internal_state: Dict[str, Any]) -> jax.Array:
        return observation(spec, internal_state)

    out = {}
    for name, group in groups.items():
        terms = tuple(dataclasses.replace(term, fn=term_fn) if term.name == OBS_TERM else term for term in group.terms)
        out[name] = dataclasses.replace(group, terms=terms)
    return out
