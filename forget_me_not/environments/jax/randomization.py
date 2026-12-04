from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from holosoma.config_types.distribution import DistributionSpec
from forget_me_not.environments.jax.curriculum import LAST_PUSH_STEP_KEY

DR_KEY = "dr_key"
EPISODE_INDEX_KEY = "episode_index"
PUSH_STEP_KEY = LAST_PUSH_STEP_KEY

STATE_KEYS: Tuple[str, ...] = (DR_KEY, EPISODE_INDEX_KEY, PUSH_STEP_KEY)
ACTION_DELAY_SUBSTEPS_KEY = "action_delay_substeps"  # [N], physics substeps

# Random stream id of each term. The ids must be unique

TERM_KP = 0
TERM_KD = 1
TERM_ACTION_DELAY_SETUP = 2
TERM_ACTION_DELAY_RESET = 3
TERM_DOF_POS_SCALE = 4
TERM_DOF_VEL = 5
TERM_FRICTION = 6
TERM_LINK_MASS = 7
TERM_ADDED_MASS = 8
TERM_BASE_COM_X = 9
TERM_BASE_COM_Y = 10
TERM_BASE_COM_Z = 11
TERM_PUSH_TRIGGER = 12
TERM_PUSH_VELOCITY = 13
TERM_ROOT_VELOCITY = 14
TERM_JOINT_FRICTION = 15
TERM_TORQUE_LIMIT_FACTOR = 2401
TERM_ARMATURE_FACTOR = 2402
TERM_FRICTIONLOSS_FACTOR = 2403
TERM_MASS_FACTOR = 2404
TERM_TIMECONST_FACTOR = 2405
TERM_DAMPRATIO_FACTOR = 2406
TERM_ACTION_DELAY_SUBSTEP = 2501
TERM_JOINT_LAG = 2407
TERM_INIT_HOLD = 2408
TERM_INIT_HOLD_SHARE = 2409

ROOT_VELOCITY_RANGE: Tuple[float, float] = (-0.5, 0.5)  # linear m/s, angular rad/s

DOF_POS_SCALE_FALLBACK_RANGE: Tuple[float, float] = (0.5, 1.5)  # factor on the default joint position


def _raw_key(key: jax.Array) -> jax.Array:
    if jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(key)
    return key


def env_keys(key: jax.Array, num_envs: int) -> jax.Array:
    base = _raw_key(key)
    return jax.vmap(lambda index: jax.random.fold_in(base, index))(jnp.arange(num_envs, dtype=jnp.uint32))


def term_keys(dr_key: jax.Array, term: int, *coords: jax.Array) -> jax.Array:
    """Return the keys of one random stream: dr_key folded with the term id and each coord."""
    keys = jax.vmap(lambda key: jax.random.fold_in(key, term))(dr_key)
    if not coords:
        coords = (jnp.zeros((dr_key.shape[0],), dtype=jnp.int32),)
    for coord in coords:
        keys = jax.vmap(jax.random.fold_in)(keys, coord)
    return keys


def uniform(keys: jax.Array, shape: Sequence[int], value_range: Tuple[float, float]) -> jax.Array:
    """Return uniform draws with one key per environment. Shape [num_envs, *shape]."""
    low, high = float(value_range[0]), float(value_range[1])
    return jax.vmap(lambda key: jax.random.uniform(key, tuple(shape), minval=low, maxval=high))(keys)


def randint(keys: jax.Array, shape: Sequence[int], low: int, high: int) -> jax.Array:
    """Return integers in [low, high], both ends included. Shape [num_envs, *shape]."""
    return jax.vmap(lambda key: jax.random.randint(key, tuple(shape), int(low), int(high) + 1))(keys)


# The function name that the config must give for each term
TERM_FUNCS: Dict[str, str] = {
    "actuator_randomizer_state": "ActuatorRandomizerState",
    "setup_action_delay_buffers": "setup_action_delay_buffers",
    "randomize_action_delay": "randomize_action_delay",
    "randomize_dof_state": "randomize_dof_state",
    "randomize_friction": "randomize_friction_startup",
    "mass_randomizer": "randomize_mass_startup",
    "randomize_base_com_startup": "randomize_base_com_startup",
    "push_randomizer_state": "PushRandomizer",
    "configure_torque_rfi": "configure_torque_rfi",
    "setup_torque_rfi": "setup_torque_rfi",
    "setup_dof_pos_bias": "setup_dof_pos_bias",
    "randomize_joint_friction": "randomize_joint_friction",
    "randomize_factors": "randomize_factors",
    "motor_thermal": "motor_thermal",
    "randomize_joint_lag": "randomize_joint_lag",
    "init_hold": "init_hold",
}

FACTOR_PARAMS = ("enabled", "torque_limit_range", "armature_range", "frictionloss_joint_names", "frictionloss_range", "mass_body_names",
                 "mass_range", "contact_timeconst_range", "contact_dampratio_range")
ACTUATOR_PARAMS = ("enable_pd_gain", "enable_rfi_lim", "kp_range", "kd_range", "rfi_lim_range", "rfi_lim", "kd_joint_ranges")
TORQUE_LIMIT_SCALE_KEY = "torque_limit_scale"  # [num_envs, num_dof]

JOINT_LAG_PARAMS = ("enabled", "lag_range", "joint_ranges")
JOINT_LAG_KEY = "joint_lag_s"  # [num_envs, num_dof], delay of the PD target per DOF (s)
JOINT_LAG_QUEUE_KEY = "joint_lag_queue"  # [num_envs, L, num_dof], targets of the last L control steps
JOINT_LAG_MAX_S = 0.2

# The term init_hold lets the robot hold the default pose before the policy acts in each episode
INIT_HOLD_PARAMS = ("enabled", "hold_s_range", "gain_scale", "start", "kd_gain_scale", "share", "progress_after_hold", "box_home_only",
                    "keep_memory")
INIT_HOLD_LEFT_KEY = "init_hold_left"  # [N], control steps left
INIT_HOLD_END_KEY = "init_hold_end"  # [N] bool, True on the step where the hold ends


@dataclasses.dataclass(frozen=True)
class RandomizationSpec:
    num_dof: int

    randomize_gains: bool
    kp_range: Tuple[float, float]
    kd_range: Tuple[float, float]

    randomize_action_delay: bool
    action_delay_range: Tuple[int, int]

    randomize_dof_state: bool
    dof_pos_scale_range: Tuple[float, float]
    dof_vel_range: Tuple[float, float]

    randomize_friction: bool
    friction_range: Tuple[float, float]
    ground_pair_ids: np.ndarray

    randomize_link_mass: bool
    link_mass_range: Tuple[float, float]
    link_body_ids: np.ndarray
    randomize_base_mass: bool
    added_mass_range: Tuple[float, float]
    torso_body_ids: np.ndarray
    recompute_inertia: bool

    randomize_base_com: bool
    base_com_ranges: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]

    push_enabled: bool
    push_probability: float
    max_push_vel: Tuple[float, float]
    push_gated_probability: float | None = None

    randomize_joint_friction: bool = False
    joint_friction_range: Tuple[float, float] = (0.0, 0.0)
    joint_friction_dof_ids: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, np.int64))
    joint_friction_ranges: np.ndarray | None = None  # [len(joint_names), 2] or None

    kd_joint_ranges: np.ndarray | None = None  # [num_dof, 2] or None

    torque_limit_factor_range: Tuple[float, float] | None = None
    armature_factor_range: Tuple[float, float] | None = None
    frictionloss_factor_range: Tuple[float, float] | None = None
    mass_factor_range: Tuple[float, float] | None = None
    timeconst_factor_range: Tuple[float, float] | None = None
    dampratio_factor_range: Tuple[float, float] | None = None
    joint_lag_ranges: np.ndarray | None = None  # [num_dof, 2] s, or None
    init_hold_range: Tuple[float, float] | None = None  # s, None = term off
    init_hold_gain_scale: float = 1.0
    init_hold_from_default: bool = False
    init_hold_kd_gain_scale: float = 1.0
    init_hold_share: float = 1.0
    init_hold_progress_after_hold: bool = False
    init_hold_box_home_only: bool = False
    init_hold_keep_memory: bool = False
    actuated_joint_ids: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, np.int64))
    actuated_dof_ids: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, np.int64))
    frictionloss_factor_dof_ids: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, np.int64))
    mass_factor_body_ids: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, np.int64))

    # Action delay in physics substeps, drawn per episode
    substep_delay_max: int = 0  # 0 = off
    substep_delay_level: bool = True
    substep_delay_min_bound: int = 0

    @property
    def randomizes_factors(self) -> bool:
        return any(r is not None for r in (self.torque_limit_factor_range, self.armature_factor_range, self.frictionloss_factor_range,
                                           self.mass_factor_range, self.timeconst_factor_range, self.dampratio_factor_range))

    @property
    def randomizes_startup_model(self) -> bool:
        return self.randomize_link_mass or self.randomize_base_mass or self.randomize_base_com

    @property
    def per_world_model_leaves(self) -> Tuple[str, ...]:
        leaves = []
        if self.randomize_friction:
            leaves += ["geom_friction", "pair_friction"]
        if self.randomize_link_mass or self.randomize_base_mass:
            leaves += ["body_mass"]
            if self.recompute_inertia:
                leaves += ["body_inertia"]
        if self.randomize_base_com:
            leaves += ["body_ipos"]
        if self.randomize_joint_friction:
            leaves += ["dof_frictionloss"]
        if self.torque_limit_factor_range is not None:
            leaves += ["actuator_ctrlrange", "jnt_actfrcrange"]
        if self.armature_factor_range is not None:
            leaves += ["dof_armature"]
        if self.frictionloss_factor_range is not None and "dof_frictionloss" not in leaves:
            leaves += ["dof_frictionloss"]
        if self.mass_factor_range is not None:
            leaves += [k for k in ("body_mass", "body_inertia") if k not in leaves]
        if self.timeconst_factor_range is not None or self.dampratio_factor_range is not None:
            leaves += ["geom_solref", "pair_solref"]
        return tuple(leaves)


def _body_id(mj_model: mujoco.MjModel, name: str) -> int:
    for candidate in (name, f"robot_{name}"):
        body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, candidate)
        if body_id != -1:
            return int(body_id)
    raise ValueError(f"body '{name}' not found in the model (tried the bare name and the 'robot_' prefix)")


def _body_ids(mj_model: mujoco.MjModel, names: Sequence[str]) -> np.ndarray:
    ids = [_body_id(mj_model, name) for name in names]
    if len(set(ids)) != len(ids):
        # A body that is named twice would be scaled only once
        raise NotImplementedError(f"duplicate body ids in {list(names)}")
    return np.asarray(ids, dtype=np.int64)


def _joint_dof_ids(mj_model: mujoco.MjModel, names: Sequence[str]) -> np.ndarray:
    ids = []
    for name in names:
        joint = next((j for j in (mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, c) for c in (name, f"robot_{name}")) if j != -1), -1)
        if joint == -1:
            raise ValueError(f"joint '{name}' not found in the model (tried the bare name and the 'robot_' prefix)")
        if int(mj_model.jnt_type[joint]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise NotImplementedError(f"randomize_joint_friction: joint '{name}' is not a hinge or slide joint")
        ids.append(int(mj_model.jnt_dofadr[joint]))
    if len(set(ids)) != len(ids):
        raise NotImplementedError(f"duplicate joints in {list(names)}")
    return np.asarray(ids, dtype=np.int64)


def ground_contact_pair_ids(mj_model: mujoco.MjModel, ground_geom_ids: Sequence[int]) -> np.ndarray:
    ground = np.asarray(ground_geom_ids)
    touching = np.isin(mj_model.pair_geom1, ground) | np.isin(mj_model.pair_geom2, ground)
    return np.flatnonzero(touching).astype(np.int64)


def _range(params: Mapping[str, Any], name: str, default: Tuple[float, float]) -> Tuple[float, float]:
    value = params.get(name, default)
    spec = DistributionSpec.parse(value)
    if spec.kind != "uniform":
        raise NotImplementedError(f"'{name}' is a '{spec.kind}' distribution; only uniform is ported")
    if spec.low is None or spec.high is None:
        raise NotImplementedError(f"'{name}' is a one-sided uniform ({spec}); both bounds are required")
    return float(spec.low), float(spec.high)


def _axis_ranges(base_com_range: Any) -> Tuple[Tuple[float, float], ...]:
    if base_com_range is None:
        base_com_range = {}
    if not isinstance(base_com_range, Mapping):
        base_com_range = {axis: getattr(base_com_range, axis, (0.0, 0.0)) for axis in ("x", "y", "z")}
    return tuple(_range(base_com_range, axis, (0.0, 0.0)) for axis in ("x", "y", "z"))


def _check_func(name: str, term_cfg: Any) -> None:
    expected = TERM_FUNCS.get(name)
    if expected is None:
        return
    func_name = str(term_cfg.func).split(":")[-1]
    if func_name != expected:
        raise NotImplementedError(f"randomization term '{name}' resolves to '{func_name}', expected '{expected}'")


def _kd_joint_ranges(actuator: Mapping[str, Any], randomize_gains: bool, config: Any, num_dof: int) -> np.ndarray | None:
    """Return kd_joint_ranges as [num_dof, 2], or None. A key matches the DOF names that hold it."""
    unknown = set(actuator) - set(ACTUATOR_PARAMS)
    if unknown:
        raise ValueError(f"actuator_randomizer_state: unknown params {sorted(unknown)} (known: {ACTUATOR_PARAMS})")
    patterns = actuator.get("kd_joint_ranges")
    if not patterns:
        return None
    if not randomize_gains:
        raise ValueError("actuator_randomizer_state.kd_joint_ranges needs enable_pd_gain (and the reset term): it would draw nothing")
    dof_names = [str(n) for n in config.robot.dof_names]
    if len(dof_names) != int(num_dof):
        raise ValueError(f"kd_joint_ranges: robot.dof_names has {len(dof_names)} DOFs, the env {num_dof}")
    ranges = np.tile(np.asarray(_range(actuator, "kd_range", (1.0, 1.0)), np.float64), (int(num_dof), 1))
    owner: Dict[int, str] = {}
    for pattern, value in dict(patterns).items():
        lo, hi = _range({"r": value}, "r", (1.0, 1.0))
        if not 0.0 < lo <= hi:
            raise ValueError(f"kd_joint_ranges.{pattern} must be a factor range 0 < lo <= hi, not {value!r}")
        hits = [i for i, name in enumerate(dof_names) if str(pattern) in name]
        if not hits:
            raise ValueError(f"kd_joint_ranges: the pattern {pattern!r} names no DOF of {dof_names}")
        for i in hits:
            if i in owner:
                raise ValueError(f"kd_joint_ranges: DOF {dof_names[i]!r} is named by both {owner[i]!r} and {pattern!r}")
            owner[i] = str(pattern)
            ranges[i] = (lo, hi)
    return ranges


def _joint_lag_ranges(params: Mapping[str, Any] | None, config: Any, num_dof: int) -> np.ndarray | None:
    """Return the lag range of each DOF in seconds as [num_dof, 2], or None when the term is off."""
    if params is None:
        return None
    unknown = set(params) - set(JOINT_LAG_PARAMS)
    if unknown:
        raise ValueError(f"randomize_joint_lag: unknown params {sorted(unknown)} (known: {JOINT_LAG_PARAMS})")
    if not bool(params.get("enabled", True)):
        return None
    dof_names = [str(n) for n in config.robot.dof_names]
    if len(dof_names) != int(num_dof):
        raise ValueError(f"randomize_joint_lag: robot.dof_names has {len(dof_names)} DOFs, the env {num_dof}")

    def checked(value: Any, what: str) -> Tuple[float, float]:
        lo, hi = _range({"r": value}, "r", (0.0, 0.0))
        if not 0.0 <= lo <= hi <= JOINT_LAG_MAX_S:
            raise ValueError(f"randomize_joint_lag.{what} must be seconds 0 <= lo <= hi <= {JOINT_LAG_MAX_S}, not {value!r}")
        return lo, hi

    ranges = np.tile(np.asarray(checked(params.get("lag_range", (0.0, 0.0)), "lag_range"), np.float64), (int(num_dof), 1))
    owner: Dict[int, str] = {}
    for pattern, value in dict(params.get("joint_ranges") or {}).items():
        lo, hi = checked(value, f"joint_ranges.{pattern}")
        hits = [i for i, name in enumerate(dof_names) if str(pattern) in name]
        if not hits:
            raise ValueError(f"randomize_joint_lag: the pattern {pattern!r} names no DOF of {dof_names}")
        for i in hits:
            if i in owner:
                raise ValueError(f"randomize_joint_lag: DOF {dof_names[i]!r} is named by both {owner[i]!r} and {pattern!r}")
            owner[i] = str(pattern)
            ranges[i] = (lo, hi)
    if not np.any(ranges[:, 1] > 0.0):
        raise ValueError("randomize_joint_lag: every range is 0 (no lag); leave the term out instead")
    return ranges


def _init_hold_start(params: Mapping[str, Any] | None) -> bool:
    """Return True when the hold starts from the default pose at rest, not from the reset state."""
    start = str((params or {}).get("start", "reset"))
    if start not in ("reset", "default"):
        raise ValueError(f"init_hold.start must be 'reset' or 'default', not {start!r}")
    return start == "default" and _init_hold(params)[0] is not None


def _init_hold(params: Mapping[str, Any] | None) -> Tuple[Tuple[float, float] | None, float]:
    """Return the range of the hold length (s) and the gain factor, or (None, 1.0) when off."""
    if params is None:
        return None, 1.0
    unknown = set(params) - set(INIT_HOLD_PARAMS)
    if unknown:
        raise ValueError(f"init_hold: unknown params {sorted(unknown)} (known: {INIT_HOLD_PARAMS})")
    if not bool(params.get("enabled", True)):
        return None, 1.0
    if "hold_s_range" not in params or "gain_scale" not in params:
        raise ValueError("init_hold needs hold_s_range (s) and gain_scale (the robot's interp_gain_scale)")
    lo, hi = _range(params, "hold_s_range", (0.0, 0.0))
    if not 0.0 < lo <= hi <= 5.0:
        raise ValueError(f"init_hold.hold_s_range must be seconds 0 < lo <= hi <= 5, not {params['hold_s_range']!r}")
    gain = float(params["gain_scale"])
    if not 0.0 < gain <= 10.0:
        raise ValueError(f"init_hold.gain_scale must be in (0, 10], not {gain!r}")
    _init_hold_share(params)
    _init_hold_keep_memory(params)
    return (lo, hi), gain


def _init_hold_share(params: Mapping[str, Any] | None) -> float:
    share = (params or {}).get("share", 1.0)
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.0 < float(share) <= 1.0:
        raise ValueError(f"init_hold.share must be a probability 0 < share <= 1, not {share!r}")
    return float(share)


def _init_hold_box_home_only(params: Mapping[str, Any] | None) -> bool:
    """Return box_home_only: with box, only episodes that start on the start platform hold."""
    value = (params or {}).get("box_home_only", False)
    if not isinstance(value, bool):
        raise ValueError(f"init_hold.box_home_only must be true or false, not {value!r}")
    return value


def _init_hold_keep_memory(params: Mapping[str, Any] | None) -> bool:
    """Return keep_memory: the memory of the policy is kept when the hold ends."""
    value = (params or {}).get("keep_memory", False)
    if not isinstance(value, bool):
        raise ValueError(f"init_hold.keep_memory must be true or false, not {value!r}")
    return value


def init_hold_episode_length(episode_length: jax.Array, hold: jax.Array) -> jax.Array:
    """Advance the episode step counter, except in environments that are in their hold."""
    return episode_length + jnp.where(hold, 0, 1).astype(episode_length.dtype)


def _init_hold_progress_after_hold(params: Mapping[str, Any] | None) -> bool:
    """Return progress_after_hold: the check for lack of progress starts when the hold ends."""
    value = (params or {}).get("progress_after_hold", False)
    if not isinstance(value, bool):
        raise ValueError(f"init_hold.progress_after_hold must be true or false, not {value!r}")
    return value


def randomization_spec(
    config: Any, mj_model: mujoco.MjModel, ground_geom_ids: Sequence[int], num_dof: int
) -> RandomizationSpec:
    randomization_cfg = config.randomization
    setup = dict(randomization_cfg.setup_terms or {})
    reset = dict(randomization_cfg.reset_terms or {})
    step = dict(randomization_cfg.step_terms or {})
    ignore_unsupported = bool(getattr(randomization_cfg, "ignore_unsupported", False))

    for stage, terms in (("setup", setup), ("reset", reset), ("step", step)):
        for name, term_cfg in terms.items():
            if name not in TERM_FUNCS:
                if ignore_unsupported:
                    continue
                raise NotImplementedError(f"{stage} randomization term '{name}' is not ported")
            _check_func(name, term_cfg)

    def params_of(terms: Mapping[str, Any], name: str) -> Dict[str, Any] | None:
        term_cfg = terms.get(name)
        return None if term_cfg is None else dict(term_cfg.params or {})

    # Actuator gains
    actuator = params_of(setup, "actuator_randomizer_state") or {}
    if "actuator_randomizer_state" not in reset:
        # Without the reset term no gains are drawn, so the setup term has no effect
        actuator = {}
    randomize_gains = bool(actuator.get("enable_pd_gain", False)) and bool(actuator)
    if actuator.get("enable_rfi_lim", False):
        raise NotImplementedError("actuator_randomizer_state.enable_rfi_lim is on; torque RFI is not ported")
    kd_joint_ranges = _kd_joint_ranges(actuator, randomize_gains, config, num_dof)

    rfi_setup = params_of(setup, "setup_torque_rfi") or {}
    if rfi_setup.get("enabled", False):
        raise NotImplementedError("setup_torque_rfi.enabled is on; torque RFI is not ported")
    rfi_reset = params_of(reset, "configure_torque_rfi") or {}
    if rfi_reset.get("enabled", False):
        raise NotImplementedError("configure_torque_rfi.enabled is on; torque RFI is not ported")

    dof_bias = params_of(setup, "setup_dof_pos_bias") or {}
    if dof_bias.get("enabled", False):
        raise NotImplementedError("setup_dof_pos_bias.enabled is on; the startup DOF position bias is not ported")

    # Action delay
    delay = params_of(setup, "setup_action_delay_buffers") or {}
    delay_enabled = bool(delay.get("enabled", False))
    low, high = delay.get("ctrl_delay_step_range", (0, 0))
    action_delay_range = (int(low), int(high))
    if delay_enabled and "randomize_action_delay" not in reset:
        raise NotImplementedError("setup_action_delay_buffers without randomize_action_delay is not ported")
    substep_delay_max = delay.get("substep_delay_max", 0)
    if isinstance(substep_delay_max, bool) or int(substep_delay_max) != substep_delay_max or int(substep_delay_max) < 0:
        raise ValueError(f"setup_action_delay_buffers: substep_delay_max must be an integer >= 0 (0 = off), got {substep_delay_max!r}")
    substep_delay_max = int(substep_delay_max)
    substep_delay_level = delay.get("substep_delay_level", True)
    if not isinstance(substep_delay_level, bool):
        raise ValueError(f"setup_action_delay_buffers: substep_delay_level must be true or false, got {substep_delay_level!r}")
    if substep_delay_max == 0 and "substep_delay_level" in delay:
        raise ValueError("setup_action_delay_buffers: substep_delay_level needs substep_delay_max > 0")
    substep_delay_min_bound = delay.get("substep_delay_min_bound", 0)
    if isinstance(substep_delay_min_bound, bool) or int(substep_delay_min_bound) != substep_delay_min_bound or not 0 <= int(substep_delay_min_bound) <= substep_delay_max:
        raise ValueError(f"setup_action_delay_buffers: substep_delay_min_bound must be an integer in [0, substep_delay_max], got {substep_delay_min_bound!r}")
    substep_delay_min_bound = int(substep_delay_min_bound)
    if substep_delay_min_bound and not substep_delay_level:
        raise ValueError("setup_action_delay_buffers: substep_delay_min_bound acts under substep_delay_level only (without it the bound is the max)")
    if substep_delay_max > 0:
        if not delay_enabled:
            raise ValueError("setup_action_delay_buffers: substep_delay_max > 0 needs enabled: true")
        if action_delay_range != (0, 0):
            raise ValueError("setup_action_delay_buffers: substep_delay_max replaces the whole-step delay; ctrl_delay_step_range must be "
                             f"absent or [0, 0], got {list(action_delay_range)}")

    # DOF state
    dof_state_params = params_of(reset, "randomize_dof_state")
    randomize_dof_state_flag = dof_state_params is not None
    dof_state_params = dof_state_params or {}
    if dof_state_params.get("randomize_dof_pos_bias", False):
        raise NotImplementedError("randomize_dof_state.randomize_dof_pos_bias is on; the bias is not ported")
    dof_pos_scale_range = _range(dof_state_params, "joint_pos_scale_range", DOF_POS_SCALE_FALLBACK_RANGE)
    dof_vel_range = _range(dof_state_params, "joint_vel_range", (0.0, 0.0))

    # Friction
    friction_params = params_of(reset, "randomize_friction")
    if friction_params is None:
        friction_params = params_of(setup, "randomize_friction")
        if friction_params is not None:
            raise NotImplementedError("randomize_friction as a setup term is not ported; configure it as a reset term")
        friction_params = {}
    randomize_friction_flag = bool(friction_params.get("enabled", False))
    if friction_params.get("num_buckets") is not None:
        raise NotImplementedError("randomize_friction.num_buckets is set; only the continuous draw is ported")
    friction_range = _range(friction_params, "friction_range", (1.0, 1.0))

    # Mass
    mass = params_of(setup, "mass_randomizer") or {}
    mass_on = bool(mass.get("enabled", True)) and bool(mass)
    randomize_link_mass = mass_on and bool(mass.get("enable_link_mass", True))
    randomize_base_mass = mass_on and bool(mass.get("enable_base_mass", True))
    link_names = list(config.robot.randomize_link_body_names or [])
    torso_name = str(config.robot.torso_name)
    link_body_ids = _body_ids(mj_model, link_names) if randomize_link_mass and link_names else np.zeros(0, np.int64)
    if randomize_link_mass and not link_names:
        raise NotImplementedError("mass_randomizer.enable_link_mass is on but robot.randomize_link_body_names is empty")

    # Base centre of mass
    com = params_of(setup, "randomize_base_com_startup") or {}
    randomize_base_com = bool(com.get("enabled", False))
    base_com_ranges = _axis_ranges(com.get("base_com_range"))

    # Push
    push = params_of(step, "push_randomizer_state")
    if push is None:
        push = params_of(setup, "push_randomizer_state") or {}
        push_enabled = False
    else:
        push = {**(params_of(setup, "push_randomizer_state") or {}), **push}
        push_enabled = bool(push.get("enabled", False))
    max_push_vel = push.get("max_push_vel", (0.0, 0.0))
    if len(max_push_vel) != 2:
        raise ValueError("push_randomizer_state.max_push_vel must have exactly 2 components")

    torso_body_ids = _body_ids(mj_model, [torso_name]) if (randomize_base_mass or randomize_base_com) else np.zeros(
        0, np.int64
    )

    # Joint friction loss
    joint_friction = params_of(reset, "randomize_joint_friction")
    if joint_friction is None and params_of(setup, "randomize_joint_friction") is not None:
        raise NotImplementedError("randomize_joint_friction as a setup term is not ported; it is a reset term")
    joint_friction = joint_friction or {}
    randomize_joint_friction_flag = bool(joint_friction.get("enabled", True)) and bool(joint_friction.get("joint_names"))
    joint_friction_dof_ids = (_joint_dof_ids(mj_model, joint_friction["joint_names"]) if randomize_joint_friction_flag
                              else np.zeros(0, np.int64))
    joint_friction_ranges = None
    if joint_friction.get("joint_ranges"):
        overrides = {str(k): _range({"r": v}, "r", (0.0, 0.0)) for k, v in dict(joint_friction["joint_ranges"]).items()}
        names = [str(n) for n in joint_friction.get("joint_names") or ()]
        unknown = set(overrides) - set(names)
        if unknown:
            raise ValueError(f"randomize_joint_friction: joint_ranges names joints not in joint_names: {sorted(unknown)}")
        base_range = _range(joint_friction, "frictionloss_range", (0.0, 0.0))
        joint_friction_ranges = np.asarray([overrides.get(n, base_range) for n in names], dtype=np.float64)
        if np.any(joint_friction_ranges[:, 0] < 0.0) or np.any(joint_friction_ranges[:, 1] < joint_friction_ranges[:, 0]):
            raise ValueError(f"randomize_joint_friction: joint_ranges must be 0 <= lo <= hi: {joint_friction['joint_ranges']}")

    # Joint lag and initial hold
    for name in ("randomize_joint_lag", "init_hold"):
        if params_of(setup, name) is not None or params_of(step, name) is not None:
            raise NotImplementedError(f"{name} is a reset term (per world and episode); it is not ported as a setup or step term")
    joint_lag_ranges = _joint_lag_ranges(params_of(reset, "randomize_joint_lag"), config, num_dof)
    init_hold_range, init_hold_gain = _init_hold(params_of(reset, "init_hold"))
    init_hold_from_default = _init_hold_start(params_of(reset, "init_hold"))
    hold_params = params_of(reset, "init_hold") or {}
    init_hold_kd_gain = float(hold_params.get("kd_gain_scale", init_hold_gain))
    if init_hold_range is not None and not 0.0 < init_hold_kd_gain <= 10.0:
        raise ValueError(f"init_hold.kd_gain_scale must be in (0, 10], not {init_hold_kd_gain!r}")
    init_hold_share = _init_hold_share(hold_params) if init_hold_range is not None else 1.0
    init_hold_progress_after_hold = _init_hold_progress_after_hold(hold_params) if init_hold_range is not None else False
    init_hold_box_home_only = _init_hold_box_home_only(hold_params) if init_hold_range is not None else False
    init_hold_keep_memory = _init_hold_keep_memory(hold_params) if init_hold_range is not None else False

    # Factor randomizations
    factors = params_of(reset, "randomize_factors")
    if factors is None and params_of(setup, "randomize_factors") is not None:
        raise NotImplementedError("randomize_factors as a setup term is not ported; it is a reset term (per world and episode)")
    factors = factors or {}
    unknown = set(factors) - set(FACTOR_PARAMS)
    if unknown:
        raise ValueError(f"randomize_factors: unknown params {sorted(unknown)} (known: {FACTOR_PARAMS})")
    factors_on = bool(factors.get("enabled", True)) and bool(factors)

    def factor_range(name: str) -> Tuple[float, float] | None:
        if not factors_on or factors.get(name) is None:
            return None
        lo, hi = _range(factors, name, (1.0, 1.0))
        if not 0.0 < lo <= hi:
            raise ValueError(f"randomize_factors.{name} must be a factor range 0 < lo <= hi, not {factors[name]!r}")
        return lo, hi

    factor_ranges = {name: factor_range(name) for name in ("torque_limit_range", "armature_range", "frictionloss_range", "mass_range",
                                                            "contact_timeconst_range", "contact_dampratio_range")}
    actuated_joint_ids = np.asarray(mj_model.actuator_trnid[:, 0], dtype=np.int64)
    if factor_ranges["torque_limit_range"] is not None or factor_ranges["armature_range"] is not None:
        if mj_model.nu != int(num_dof) or np.any(mj_model.actuator_trntype != int(mujoco.mjtTrn.mjTRN_JOINT)):
            raise NotImplementedError("randomize_factors: the torque limits and the armature need one joint actuator per DOF")
    fl_names = [str(n) for n in factors.get("frictionloss_joint_names") or ()]
    if (factor_ranges["frictionloss_range"] is not None) != bool(fl_names):
        raise ValueError("randomize_factors: frictionloss_range and frictionloss_joint_names come together")
    fl_dof_ids = _joint_dof_ids(mj_model, fl_names) if fl_names and factors_on else np.zeros(0, np.int64)
    if set(fl_dof_ids.tolist()) & set(joint_friction_dof_ids.tolist()):
        raise ValueError("randomize_factors: frictionloss_joint_names overlap randomize_joint_friction's joints")
    mass_names = [str(n) for n in factors.get("mass_body_names") or ()]
    if (factor_ranges["mass_range"] is not None) != bool(mass_names):
        raise ValueError("randomize_factors: mass_range and mass_body_names come together")
    mass_ids = _body_ids(mj_model, mass_names) if mass_names and factors_on else np.zeros(0, np.int64)
    if set(mass_ids.tolist()) & (set(link_body_ids.tolist()) | set(torso_body_ids.tolist())):
        raise ValueError("randomize_factors: mass_body_names overlap the mass randomizer's links or the torso")

    return RandomizationSpec(
        joint_lag_ranges=joint_lag_ranges,
        init_hold_range=init_hold_range,
        init_hold_gain_scale=init_hold_gain,
        init_hold_from_default=init_hold_from_default,
        init_hold_kd_gain_scale=init_hold_kd_gain if init_hold_range is not None else 1.0,
        init_hold_share=init_hold_share,
        init_hold_progress_after_hold=init_hold_progress_after_hold,
        init_hold_box_home_only=init_hold_box_home_only,
        init_hold_keep_memory=init_hold_keep_memory,
        torque_limit_factor_range=factor_ranges["torque_limit_range"],
        armature_factor_range=factor_ranges["armature_range"],
        frictionloss_factor_range=factor_ranges["frictionloss_range"],
        mass_factor_range=factor_ranges["mass_range"],
        timeconst_factor_range=factor_ranges["contact_timeconst_range"],
        dampratio_factor_range=factor_ranges["contact_dampratio_range"],
        actuated_joint_ids=actuated_joint_ids,
        actuated_dof_ids=np.asarray(mj_model.jnt_dofadr[actuated_joint_ids], dtype=np.int64),
        frictionloss_factor_dof_ids=fl_dof_ids,
        mass_factor_body_ids=mass_ids,
        num_dof=int(num_dof),
        randomize_gains=randomize_gains,
        kp_range=_range(actuator, "kp_range", (1.0, 1.0)),
        kd_range=_range(actuator, "kd_range", (1.0, 1.0)),
        kd_joint_ranges=kd_joint_ranges,
        randomize_action_delay=delay_enabled,
        action_delay_range=action_delay_range,
        substep_delay_max=substep_delay_max,
        substep_delay_level=substep_delay_level,
        substep_delay_min_bound=substep_delay_min_bound,
        randomize_dof_state=randomize_dof_state_flag,
        dof_pos_scale_range=dof_pos_scale_range,
        dof_vel_range=dof_vel_range,
        randomize_friction=randomize_friction_flag,
        friction_range=friction_range,
        ground_pair_ids=ground_contact_pair_ids(mj_model, ground_geom_ids),
        randomize_link_mass=randomize_link_mass,
        link_mass_range=_range(mass, "link_mass_range", (1.0, 1.0)),
        link_body_ids=link_body_ids,
        randomize_base_mass=randomize_base_mass,
        added_mass_range=_range(mass, "added_mass_range", (0.0, 0.0)),
        torso_body_ids=torso_body_ids,
        recompute_inertia=bool(mass.get("recompute_inertia", True)),
        randomize_base_com=randomize_base_com,
        base_com_ranges=base_com_ranges,
        push_enabled=push_enabled,
        push_probability=float(push.get("probability", 0.0)),
        max_push_vel=(float(max_push_vel[0]), float(max_push_vel[1])),
        push_gated_probability=(float(push["gated_probability"]) if push.get("gated_probability") is not None else None),
        randomize_joint_friction=randomize_joint_friction_flag,
        joint_friction_range=_range(joint_friction, "frictionloss_range", (0.0, 0.0)),
        joint_friction_dof_ids=joint_friction_dof_ids,
        joint_friction_ranges=joint_friction_ranges,
    )


def init_state(key: jax.Array, num_envs: int) -> Dict[str, jax.Array]:
    return {
        DR_KEY: env_keys(key, num_envs),
        EPISODE_INDEX_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
        PUSH_STEP_KEY: jnp.full((num_envs,), -1, dtype=jnp.int32),
    }


def reset_state(internal_state: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    return {
        DR_KEY: internal_state[DR_KEY],
        EPISODE_INDEX_KEY: internal_state[EPISODE_INDEX_KEY] + 1,
        PUSH_STEP_KEY: jnp.full_like(internal_state[PUSH_STEP_KEY], -1),
    }


def actuator_scales(
    spec: RandomizationSpec, dr_key: jax.Array, episode: jax.Array
) -> Tuple[jax.Array, jax.Array]:
    num_envs = dr_key.shape[0]
    if not spec.randomize_gains:
        ones = jnp.ones((num_envs, spec.num_dof))
        return ones, ones
    kp_scale = uniform(term_keys(dr_key, TERM_KP, episode), (spec.num_dof,), spec.kp_range)
    kd_keys = term_keys(dr_key, TERM_KD, episode)
    if spec.kd_joint_ranges is None:
        kd_scale = uniform(kd_keys, (spec.num_dof,), spec.kd_range)
    else:
        lo, hi = (jnp.asarray(spec.kd_joint_ranges[:, i], jnp.float32) for i in (0, 1))
        kd_scale = jax.vmap(lambda key: jax.random.uniform(key, (spec.num_dof,), minval=lo, maxval=hi))(kd_keys)
    return kp_scale, kd_scale


def action_delay_steps(spec: RandomizationSpec, dr_key: jax.Array, episode: jax.Array, setup: bool = False) -> jax.Array:
    """Return the action delay in control steps. Shape [num_envs]."""
    num_envs = dr_key.shape[0]
    if not spec.randomize_action_delay:
        return jnp.zeros((num_envs,), dtype=jnp.int32)
    term = TERM_ACTION_DELAY_SETUP if setup else TERM_ACTION_DELAY_RESET
    low, high = spec.action_delay_range
    drawn = randint(term_keys(dr_key, term, episode), (), low, high)
    return drawn.astype(jnp.int32)


def substep_queue_length(substep_delay_max: int, decimation: int) -> int:
    return -(-int(substep_delay_max) // int(decimation)) + 1


def substep_delay_bound(spec: RandomizationSpec, level: jax.Array) -> jax.Array:
    """Return the largest action delay in substeps. It grows with the curriculum difficulty."""
    level = jnp.asarray(level, jnp.float32)
    if not spec.substep_delay_level:
        return jnp.full(level.shape, int(spec.substep_delay_max), dtype=jnp.int32)
    low = int(getattr(spec, "substep_delay_min_bound", 0))
    if low:
        scaled = jnp.clip(level, 0.0, 1.0) * float(int(spec.substep_delay_max) - low)
        return (low + jnp.clip(jnp.floor(scaled), 0, int(spec.substep_delay_max) - low)).astype(jnp.int32)
    scaled = jnp.clip(level, 0.0, 1.0) * float(spec.substep_delay_max)
    return jnp.clip(jnp.floor(scaled), 0, int(spec.substep_delay_max)).astype(jnp.int32)


def action_delay_substeps(spec: RandomizationSpec, dr_key: jax.Array, episode: jax.Array, level: jax.Array | None) -> jax.Array:
    num_envs = dr_key.shape[0]
    if spec.substep_delay_max <= 0:
        return jnp.zeros((num_envs,), dtype=jnp.int32)
    if level is None:
        if spec.substep_delay_level:
            raise ValueError("setup_action_delay_buffers substep_delay_level: the env must pass each world's course level")
        level = jnp.ones((num_envs,), jnp.float32)
    bound = substep_delay_bound(spec, jnp.broadcast_to(jnp.asarray(level, jnp.float32), (num_envs,)))
    keys = term_keys(dr_key, TERM_ACTION_DELAY_SUBSTEP, episode)
    drawn = jax.vmap(lambda key, high: jax.random.randint(key, (), 0, high + 1))(keys, bound)
    return drawn.astype(jnp.int32)


def substep_delayed(queue: jax.Array, delay: jax.Array, substep: int, decimation: int) -> jax.Array:
    """Return one substep's action. Row k of queue [N, L, D] is the action k control steps ago."""
    lag = jnp.asarray(delay, jnp.int32) - int(substep)
    rows = jnp.clip((lag + int(decimation) - 1) // int(decimation), 0, queue.shape[1] - 1)
    return jnp.take_along_axis(queue, rows[:, None, None], axis=1)[:, 0]


def joint_lag_draw(spec: RandomizationSpec, dr_key: jax.Array, episode: jax.Array) -> jax.Array:
    num_envs = dr_key.shape[0]
    if spec.joint_lag_ranges is None:
        return jnp.zeros((num_envs, spec.num_dof))
    lo, hi = (jnp.asarray(spec.joint_lag_ranges[:, i], jnp.float32) for i in (0, 1))
    return lo + uniform(term_keys(dr_key, TERM_JOINT_LAG, episode), (spec.num_dof,), (0.0, 1.0)) * (hi - lo)


def joint_lag_length(spec: RandomizationSpec, dt: float) -> int:
    """Return the queue length in control steps that the longest lag needs."""
    if spec.joint_lag_ranges is None:
        return 1
    return int(np.ceil(float(np.max(spec.joint_lag_ranges[:, 1])) / float(dt) - 1e-9)) + 1


def joint_lag_index(lag_s: jax.Array, substep: int, sim_dt: float, dt: float, length: int) -> jax.Array:
    """Return how many control steps back the target of each DOF lies. Shape [num_envs, num_dof]."""
    back = jnp.ceil((lag_s - float(substep) * float(sim_dt)) / float(dt) - 1e-6)
    return jnp.clip(back, 0, length - 1).astype(jnp.int32)


def joint_lag_targets(queue: jax.Array, index: jax.Array) -> jax.Array:
    return jnp.take_along_axis(queue, index[:, None, :], axis=1)[:, 0, :]


def init_hold_steps(spec: RandomizationSpec, dr_key: jax.Array, episode: jax.Array, dt: float) -> jax.Array:
    num_envs = dr_key.shape[0]
    if spec.init_hold_range is None:
        return jnp.zeros((num_envs,), dtype=jnp.int32)
    seconds = uniform(term_keys(dr_key, TERM_INIT_HOLD, episode), (), spec.init_hold_range)
    steps = jnp.maximum(jnp.round(seconds / float(dt)), 1.0).astype(jnp.int32)
    share = float(getattr(spec, "init_hold_share", 1.0))
    if share < 1.0:
        holds = uniform(term_keys(dr_key, TERM_INIT_HOLD_SHARE, episode), (), (0.0, 1.0)) < share
        steps = jnp.where(holds, steps, 0)
    return steps


def dof_state(
    spec: RandomizationSpec, dr_key: jax.Array, episode: jax.Array, default_dof_pos: jax.Array
) -> Tuple[jax.Array, jax.Array]:
    """Return the reset joint positions and velocities, [num_envs, num_dof] each."""
    num_envs = dr_key.shape[0]
    if not spec.randomize_dof_state:
        scale = uniform(
            term_keys(dr_key, TERM_DOF_POS_SCALE, episode), (spec.num_dof,), DOF_POS_SCALE_FALLBACK_RANGE
        )
        return default_dof_pos * scale, jnp.zeros((num_envs, spec.num_dof))
    scale = uniform(term_keys(dr_key, TERM_DOF_POS_SCALE, episode), (spec.num_dof,), spec.dof_pos_scale_range)
    velocity = uniform(term_keys(dr_key, TERM_DOF_VEL, episode), (spec.num_dof,), spec.dof_vel_range)
    return default_dof_pos * scale, velocity


def root_velocity(dr_key: jax.Array, episode: jax.Array) -> jax.Array:
    """Return the reset root velocity in the world frame, linear then angular. Shape [N, 6]."""
    return uniform(term_keys(dr_key, TERM_ROOT_VELOCITY, episode), (6,), ROOT_VELOCITY_RANGE)


def friction_draw(spec: RandomizationSpec, dr_key: jax.Array, episode: jax.Array) -> jax.Array:
    if not spec.randomize_friction:
        # NaN makes a write with the term off visible
        return jnp.full((dr_key.shape[0],), jnp.nan)
    return uniform(term_keys(dr_key, TERM_FRICTION, episode), (), spec.friction_range)


def write_friction(spec: RandomizationSpec, mjx_model: mjx.Model, friction: jax.Array) -> mjx.Model:
    if not spec.randomize_friction:
        return mjx_model
    num_envs = friction.shape[0]
    value = friction.astype(mjx_model.geom_friction.dtype)

    geom_friction = _per_world(mjx_model.geom_friction, num_envs, 2)
    geom_friction = geom_friction.at[:, :, 0].set(value[:, None])

    pair_friction = _per_world(mjx_model.pair_friction, num_envs, 2)
    if spec.ground_pair_ids.size:
        pairs = jnp.asarray(spec.ground_pair_ids)
        pair_friction = pair_friction.at[:, pairs, 0:2].set(value[:, None, None])

    return mjx_model.tree_replace({"geom_friction": geom_friction, "pair_friction": pair_friction})


def apply_friction(
    spec: RandomizationSpec, mjx_model: mjx.Model, dr_key: jax.Array, episode: jax.Array
) -> Tuple[mjx.Model, jax.Array]:
    friction = friction_draw(spec, dr_key, episode)
    return write_friction(spec, mjx_model, friction), friction


# mjx locks a joint whose friction loss is 0, so every written value has this floor
JOINT_FRICTION_FLOOR = 1e-4  # Nm


def joint_friction_draw(spec: RandomizationSpec, dr_key: jax.Array, episode: jax.Array) -> jax.Array:
    if not spec.randomize_joint_friction:
        return jnp.full((dr_key.shape[0], 0), jnp.nan)
    keys = term_keys(dr_key, TERM_JOINT_FRICTION, episode)
    if spec.joint_friction_ranges is not None:
        lo, hi = (jnp.asarray(spec.joint_friction_ranges[:, i], jnp.float32) for i in (0, 1))
        return lo + uniform(keys, (int(spec.joint_friction_dof_ids.size),), (0.0, 1.0)) * (hi - lo)
    return uniform(keys, (int(spec.joint_friction_dof_ids.size),), spec.joint_friction_range)


def write_joint_friction(spec: RandomizationSpec, mjx_model: mjx.Model, frictionloss: jax.Array) -> mjx.Model:
    if not spec.randomize_joint_friction:
        return mjx_model
    leaf = _per_world(mjx_model.dof_frictionloss, frictionloss.shape[0], 1)
    value = jnp.maximum(frictionloss, JOINT_FRICTION_FLOOR).astype(leaf.dtype)
    leaf = leaf.at[:, jnp.asarray(spec.joint_friction_dof_ids)].set(value)
    return mjx_model.tree_replace({"dof_frictionloss": leaf})


def apply_joint_friction(
    spec: RandomizationSpec, mjx_model: mjx.Model, dr_key: jax.Array, episode: jax.Array
) -> Tuple[mjx.Model, jax.Array]:
    frictionloss = joint_friction_draw(spec, dr_key, episode)
    return write_joint_friction(spec, mjx_model, frictionloss), frictionloss


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FactorDraws:
    """Factors on the nominal model values for one episode. A factor that is off is 1."""

    torque_limit: jax.Array
    armature: jax.Array
    frictionloss: jax.Array
    mass: jax.Array
    timeconst: jax.Array  # [num_envs], solref[0]
    dampratio: jax.Array  # [num_envs], solref[1]


def factor_draws(spec: RandomizationSpec, dr_key: jax.Array, episode: jax.Array) -> FactorDraws:
    n = dr_key.shape[0]

    def draw(term: int, shape: Tuple[int, ...], value_range: Tuple[float, float] | None) -> jax.Array:
        if value_range is None:
            return jnp.ones((n, *shape))
        return uniform(term_keys(dr_key, term, episode), shape, value_range)

    return FactorDraws(torque_limit=draw(TERM_TORQUE_LIMIT_FACTOR, (spec.num_dof,), spec.torque_limit_factor_range),
                       armature=draw(TERM_ARMATURE_FACTOR, (spec.num_dof,), spec.armature_factor_range),
                       frictionloss=draw(TERM_FRICTIONLOSS_FACTOR, (int(spec.frictionloss_factor_dof_ids.size),), spec.frictionloss_factor_range),
                       mass=draw(TERM_MASS_FACTOR, (int(spec.mass_factor_body_ids.size),), spec.mass_factor_range),
                       timeconst=draw(TERM_TIMECONST_FACTOR, (), spec.timeconst_factor_range),
                       dampratio=draw(TERM_DAMPRATIO_FACTOR, (), spec.dampratio_factor_range))


def write_factors(spec: RandomizationSpec, mjx_model: mjx.Model, nominal: mjx.Model, draws: FactorDraws) -> mjx.Model:
    """Write the nominal model value times its factor for every part that is on."""
    if not spec.randomizes_factors:
        return mjx_model
    n = draws.timeconst.shape[0]
    replace = {}
    if spec.torque_limit_factor_range is not None:
        f = draws.torque_limit[:, :, None]
        ctrl = _per_world(mjx_model.actuator_ctrlrange, n, 2)
        replace["actuator_ctrlrange"] = ctrl.at[:, : spec.num_dof].set((jnp.asarray(nominal.actuator_ctrlrange)[: spec.num_dof] * f).astype(ctrl.dtype))
        ids = jnp.asarray(spec.actuated_joint_ids)
        frc = _per_world(mjx_model.jnt_actfrcrange, n, 2)
        replace["jnt_actfrcrange"] = frc.at[:, ids].set((jnp.asarray(nominal.jnt_actfrcrange)[ids] * f).astype(frc.dtype))
    if spec.armature_factor_range is not None:
        ids = jnp.asarray(spec.actuated_dof_ids)
        leaf = _per_world(mjx_model.dof_armature, n, 1)
        replace["dof_armature"] = leaf.at[:, ids].set((jnp.asarray(nominal.dof_armature)[ids] * draws.armature).astype(leaf.dtype))
    if spec.frictionloss_factor_range is not None:
        ids = jnp.asarray(spec.frictionloss_factor_dof_ids)
        leaf = _per_world(mjx_model.dof_frictionloss, n, 1)
        value = jnp.maximum(jnp.asarray(nominal.dof_frictionloss)[ids] * draws.frictionloss, JOINT_FRICTION_FLOOR)
        replace["dof_frictionloss"] = leaf.at[:, ids].set(value.astype(leaf.dtype))
    if spec.mass_factor_range is not None:
        ids = jnp.asarray(spec.mass_factor_body_ids)
        mass = _per_world(mjx_model.body_mass, n, 1)
        replace["body_mass"] = mass.at[:, ids].set((jnp.asarray(nominal.body_mass)[ids] * draws.mass).astype(mass.dtype))
        inertia = _per_world(mjx_model.body_inertia, n, 2)
        replace["body_inertia"] = inertia.at[:, ids, :].set((jnp.asarray(nominal.body_inertia)[ids] * draws.mass[..., None]).astype(inertia.dtype))
    if spec.timeconst_factor_range is not None or spec.dampratio_factor_range is not None:
        f = jnp.stack([draws.timeconst, draws.dampratio], axis=-1)
        geom = _per_world(mjx_model.geom_solref, n, 2)
        replace["geom_solref"] = (jnp.asarray(nominal.geom_solref)[None] * f[:, None, :]).astype(geom.dtype)
        pair = _per_world(mjx_model.pair_solref, n, 2)
        if spec.ground_pair_ids.size:
            pairs = jnp.asarray(spec.ground_pair_ids)
            pair = pair.at[:, pairs, :].set((jnp.asarray(nominal.pair_solref)[pairs][None] * f[:, None, :]).astype(pair.dtype))
        replace["pair_solref"] = pair
    return mjx_model.tree_replace(replace)


def apply_factors(spec: RandomizationSpec, mjx_model: mjx.Model, nominal: mjx.Model, dr_key: jax.Array,
                  episode: jax.Array) -> Tuple[mjx.Model, FactorDraws]:
    draws = factor_draws(spec, dr_key, episode)
    return write_factors(spec, mjx_model, nominal, draws), draws


# Each name is logged as dr_<name>_min and dr_<name>_max over the environments
DRAW_LOG_NAMES = ("friction", "kp", "kd", "delay_steps", "torso_added_mass_kg", "link_mass_factor", "torso_com_m", "joint_friction_nm",
                  "torque_limit_factor", "armature_factor", "frictionloss_factor", "mass_factor", "timeconst_factor", "dampratio_factor")


def draw_range_logs(spec: RandomizationSpec, mjx_model: mjx.Model, nominal: mjx.Model, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    out: Dict[str, jax.Array] = {}

    def put(name: str, value: jax.Array) -> None:
        out[f"dr_{name}_min"] = jnp.min(value)
        out[f"dr_{name}_max"] = jnp.max(value)

    def batched(name: str) -> jax.Array | None:
        leaf = getattr(mjx_model, name)
        return leaf if leaf.ndim == jnp.ndim(getattr(nominal, name)) + 1 else None

    def ratio(value: jax.Array, base: jax.Array) -> jax.Array:
        return value / jnp.where(jnp.abs(base) > 1e-9, base, 1.0)

    friction = batched("geom_friction")
    if spec.randomize_friction and friction is not None:
        put("friction", friction[:, 0, 0])
    if spec.randomize_gains:
        put("kp", internal_state["kp_scale"])
        put("kd", internal_state["kd_scale"])
    if spec.randomize_action_delay and spec.substep_delay_max > 0 and ACTION_DELAY_SUBSTEPS_KEY in internal_state:
        put("delay_substeps", internal_state[ACTION_DELAY_SUBSTEPS_KEY].astype(jnp.float32))
    elif spec.randomize_action_delay:
        put("delay_steps", internal_state["action_delay_idx"].astype(jnp.float32))
    mass = batched("body_mass")
    if mass is not None and spec.randomize_base_mass and spec.torso_body_ids.size:
        ids = jnp.asarray(spec.torso_body_ids)
        put("torso_added_mass_kg", mass[:, ids] - jnp.asarray(nominal.body_mass)[ids])
    if mass is not None and spec.randomize_link_mass and spec.link_body_ids.size:
        ids = jnp.asarray(spec.link_body_ids)
        put("link_mass_factor", ratio(mass[:, ids], jnp.asarray(nominal.body_mass)[ids]))
    ipos = batched("body_ipos")
    if ipos is not None and spec.randomize_base_com and spec.torso_body_ids.size:
        ids = jnp.asarray(spec.torso_body_ids)
        put("torso_com_m", ipos[:, ids] - jnp.asarray(nominal.body_ipos)[ids])
    frictionloss = batched("dof_frictionloss")
    if frictionloss is not None and spec.randomize_joint_friction and spec.joint_friction_dof_ids.size:
        put("joint_friction_nm", frictionloss[:, jnp.asarray(spec.joint_friction_dof_ids)])
    if TORQUE_LIMIT_SCALE_KEY in internal_state:
        put("torque_limit_factor", internal_state[TORQUE_LIMIT_SCALE_KEY])
    armature = batched("dof_armature")
    if armature is not None and spec.armature_factor_range is not None:
        ids = jnp.asarray(spec.actuated_dof_ids)
        put("armature_factor", ratio(armature[:, ids], jnp.asarray(nominal.dof_armature)[ids]))
    if frictionloss is not None and spec.frictionloss_factor_range is not None:
        ids = jnp.asarray(spec.frictionloss_factor_dof_ids)
        put("frictionloss_factor", ratio(frictionloss[:, ids], jnp.asarray(nominal.dof_frictionloss)[ids]))
    if mass is not None and spec.mass_factor_range is not None:
        ids = jnp.asarray(spec.mass_factor_body_ids)
        put("mass_factor", ratio(mass[:, ids], jnp.asarray(nominal.body_mass)[ids]))
    solref = batched("geom_solref")
    if solref is not None and (spec.timeconst_factor_range is not None or spec.dampratio_factor_range is not None):
        base = jnp.asarray(nominal.geom_solref)[0]
        put("timeconst_factor", ratio(solref[:, 0, 0], base[0]))
        put("dampratio_factor", ratio(solref[:, 0, 1], base[1]))
    return out


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class StartupDraws:
    link_mass_scale: jax.Array
    added_mass: jax.Array
    com_offset: jax.Array


def startup_draws(spec: RandomizationSpec, dr_key: jax.Array) -> StartupDraws:
    num_envs = dr_key.shape[0]
    num_links = int(spec.link_body_ids.size)
    num_torso = int(spec.torso_body_ids.size)

    if spec.randomize_link_mass and num_links:
        link_mass_scale = uniform(term_keys(dr_key, TERM_LINK_MASS), (num_links,), spec.link_mass_range)
    else:
        link_mass_scale = jnp.ones((num_envs, num_links))

    if spec.randomize_base_mass and num_torso:
        added_mass = uniform(term_keys(dr_key, TERM_ADDED_MASS), (num_torso,), spec.added_mass_range)
    else:
        added_mass = jnp.zeros((num_envs, num_torso))

    if spec.randomize_base_com and num_torso:
        axes = (TERM_BASE_COM_X, TERM_BASE_COM_Y, TERM_BASE_COM_Z)
        com_offset = jnp.stack(
            [
                uniform(term_keys(dr_key, term), (num_torso,), value_range)
                for term, value_range in zip(axes, spec.base_com_ranges)
            ],
            axis=-1,
        )
    else:
        com_offset = jnp.zeros((num_envs, num_torso, 3))

    return StartupDraws(link_mass_scale=link_mass_scale, added_mass=added_mass, com_offset=com_offset)


def write_startup(spec: RandomizationSpec, mjx_model: mjx.Model, draws: StartupDraws) -> mjx.Model:
    if not spec.randomizes_startup_model:
        # Without a startup term the model values stay shared by all environments
        return mjx_model
    num_envs = draws.link_mass_scale.shape[0]
    body_mass = _per_world(mjx_model.body_mass, num_envs, 1)
    body_inertia = _per_world(mjx_model.body_inertia, num_envs, 2)
    body_ipos = _per_world(mjx_model.body_ipos, num_envs, 2)

    if spec.randomize_link_mass and spec.link_body_ids.size:
        ids = jnp.asarray(spec.link_body_ids)
        before = body_mass[:, ids]
        body_mass = body_mass.at[:, ids].multiply(draws.link_mass_scale.astype(body_mass.dtype))
        if spec.recompute_inertia:
            body_inertia = _scale_inertia(body_inertia, ids, before, body_mass[:, ids])

    if spec.randomize_base_mass and spec.torso_body_ids.size:
        ids = jnp.asarray(spec.torso_body_ids)
        before = body_mass[:, ids]
        body_mass = body_mass.at[:, ids].add(draws.added_mass.astype(body_mass.dtype))
        if spec.recompute_inertia:
            body_inertia = _scale_inertia(body_inertia, ids, before, body_mass[:, ids])

    if spec.randomize_base_com and spec.torso_body_ids.size:
        ids = jnp.asarray(spec.torso_body_ids)
        body_ipos = body_ipos.at[:, ids, :].add(draws.com_offset.astype(body_ipos.dtype))

    return mjx_model.tree_replace(
        {"body_mass": body_mass, "body_inertia": body_inertia, "body_ipos": body_ipos}
    )


def apply_startup(
    spec: RandomizationSpec, mjx_model: mjx.Model, dr_key: jax.Array
) -> Tuple[mjx.Model, StartupDraws]:
    draws = startup_draws(spec, dr_key)
    return write_startup(spec, mjx_model, draws), draws


def _scale_inertia(inertia: jax.Array, ids: jax.Array, before: jax.Array, after: jax.Array) -> jax.Array:
    ratio = after / jnp.maximum(before, 1e-6)
    return inertia.at[:, ids, :].multiply(ratio[..., None].astype(inertia.dtype))


def push(
    spec: RandomizationSpec,
    dr_key: jax.Array,
    episode: jax.Array,
    episode_length: jax.Array,
    qvel: jax.Array,
    lin_vel_index: int,
    last_push_step: jax.Array,
    is_evaluating: bool = False,
    gate: jax.Array | None = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Set the planar root velocity of the environments that are pushed in this step."""
    num_envs = dr_key.shape[0]
    if is_evaluating or not spec.push_enabled:
        return qvel, last_push_step, jnp.zeros((num_envs,), dtype=bool)

    trigger = uniform(term_keys(dr_key, TERM_PUSH_TRIGGER, episode, episode_length), (), (0.0, 1.0))
    probability = spec.push_probability
    if gate is not None and spec.push_gated_probability is not None:
        probability = jnp.where(gate, spec.push_gated_probability, spec.push_probability)
    pushed = trigger < probability

    drawn = uniform(term_keys(dr_key, TERM_PUSH_VELOCITY, episode, episode_length), (2,), (-1.0, 1.0))
    velocity = drawn * jnp.asarray(spec.max_push_vel)

    planar = jax.lax.dynamic_slice_in_dim(qvel, lin_vel_index, 2, axis=1)
    planar = jnp.where(pushed[:, None], velocity.astype(planar.dtype), planar)
    qvel = jax.lax.dynamic_update_slice_in_dim(qvel, planar, lin_vel_index, axis=1)

    last_push_step = jnp.where(pushed, episode_length.astype(last_push_step.dtype), last_push_step)
    return qvel, last_push_step, pushed


def _per_world(leaf: jax.Array, num_envs: int, ndim: int) -> jax.Array:
    """Give a shared model value a leading environment axis. ndim is the shared value's rank."""
    if leaf.ndim == ndim + 1:
        return leaf
    if leaf.ndim != ndim:
        raise ValueError(f"expected a rank-{ndim} or rank-{ndim + 1} leaf, got shape {leaf.shape}")
    return jnp.broadcast_to(leaf, (num_envs, *leaf.shape))
