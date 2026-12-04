from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import foothold as foothold_module

# Toe and heel points of the sole in the ankle-roll link frame (m)
TOE = np.asarray(foothold_module.SOLE_OUTLINE[0], dtype=np.float32)
HEEL = np.asarray(foothold_module.SOLE_OUTLINE[1], dtype=np.float32)
CONTACT_M = 0.02
STRETCHED_RAD = 0.15
KNEE_FLOOR_RAD = 0.05
MID, FLAT, TOE_ONLY, HEEL_ONLY = 0, 1, 2, 3  # contact classes, MID has no point in contact
FEET_TAG = "feet_walk"
FEET_PARAM = "feet"
KNEE_NAMES = ("left_knee_joint", "right_knee_joint")


def wrap(angle: jax.Array) -> jax.Array:
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def yaw_of(quat_wxyz: jax.Array) -> jax.Array:
    w, x, y, z = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def foot_yaw_error(feet_quat_wxyz: jax.Array, root_quat_wxyz: jax.Array) -> jax.Array:
    return wrap(yaw_of(feet_quat_wxyz) - yaw_of(root_quat_wxyz)[:, None])


def toe_out(yaw_error: jax.Array) -> jax.Array:
    """Return the toe-out angle in rad, positive where the toes point outward."""
    return yaw_error * jnp.asarray([1.0, -1.0], dtype=yaw_error.dtype)


def sole_roll_pitch(feet_quat_wxyz: jax.Array) -> Tuple[jax.Array, jax.Array]:
    w, x, y, z = (feet_quat_wxyz[..., i] for i in range(4))
    # Gravity in the foot frame is minus the third row of R
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return jnp.arctan2(gy, -gz), jnp.arctan2(-gx, -gz)


def toe_heel_points(feet_pos: jax.Array, feet_quat_wxyz: jax.Array) -> jax.Array:
    local = jnp.asarray(np.stack([TOE, HEEL], axis=0))
    q = feet_quat_wxyz[:, :, None, :]
    v = jnp.broadcast_to(local[None, None], feet_pos.shape[:2] + local.shape)
    return feet_pos[:, :, None, :] + foothold_module.rotate_wxyz(q, v)


def contact_class(toe_clear: jax.Array, heel_clear: jax.Array) -> jax.Array:
    toe, heel = toe_clear <= CONTACT_M, heel_clear <= CONTACT_M
    return jnp.where(toe & heel, FLAT, jnp.where(toe, TOE_ONLY, jnp.where(heel, HEEL_ONLY, MID))).astype(jnp.int8)


def flicker(prev_class: jax.Array, cls: jax.Array, prev_stance: jax.Array, stance: jax.Array) -> jax.Array:
    """Return where the contact class of a stance foot changes from one time step to the next."""
    both = prev_stance & stance & (prev_class != MID) & (cls != MID)
    return both & (prev_class != cls)


def asymmetry(left: jax.Array, right: jax.Array) -> jax.Array:
    mean = 0.5 * (left + right)
    return jnp.where(jnp.abs(mean) > 1e-9, (left - right) / jnp.where(jnp.abs(mean) > 1e-9, mean, 1.0), 0.0)


YAW_SIGMA2 = 0.05
FLAT_SIGMA2 = 0.03
SYM_SIGMA2 = 0.1
STEP_FLOOR_M = 0.05
LAST_M = 2.0  # m, the last part of the way to the goal
KNEE_C = 1.0
KNEE_TAU = 0.5  # s, decay time of the knee debt

PREV_STANCE_KEY = "feet_prev_stance"
STANCE_STEPS_KEY = "feet_stance_steps"
PREV_CLASS_KEY = "feet_prev_class"
TD_XY_KEY = "feet_td_xy"
LAST_STANCE_KEY = "feet_last_stance_s"
LAST_STEP_KEY = "feet_last_step_m"
LAST_KNEE_KEY = "feet_last_knee"
KNEE_DEBT_KEY = "feet_knee_debt"
SLIP_KEY = "feet_last_xy"  # foot positions (x, y) at the previous time step
SLIP_FREE_M_S = 0.05
TD_RATE_KEY = "feet_td_rate"
RATE_TAU = 1.0
THROUGH_DEBT_KEY = "feet_through_debt"
THROUGH_MIN_M = 0.05
LOG_KEY = "feet_log"
WIN_LOG_KEY = "feet_win_log"
STATE_KEYS = (PREV_STANCE_KEY, STANCE_STEPS_KEY, PREV_CLASS_KEY, TD_XY_KEY, LAST_STANCE_KEY, LAST_STEP_KEY, LAST_KNEE_KEY,
              KNEE_DEBT_KEY, TD_RATE_KEY, SLIP_KEY, THROUGH_DEBT_KEY, LOG_KEY, WIN_LOG_KEY)
FACTOR_KEY = "feet_factor"
FACTOR_PART_KEYS = {"yaw": "feet_factor_yaw", "flat": "feet_factor_flat", "sym": "feet_factor_sym", "knee": "feet_factor_knee",
                    "over": "feet_factor_over", "rate": "feet_factor_rate", "slip": "feet_factor_slip",
                    "through": "feet_factor_through"}
OVER_TOLD_M_S = 0.1
FACTOR_KEYS = (*FACTOR_PART_KEYS.values(), FACTOR_KEY)

LOG_METRICS = ("foot_yaw", "toe_out", "sole_roll", "sole_pitch", "toe_only", "heel_only", "flat", "flicker", "step_len_l",
               "step_len_r", "stance_time_l", "stance_time_r", "knee_lo_l", "knee_lo_r", "stretched")
BOX_LOG_METRICS = ("last2m_rate", "last2m_len", "before2m_rate", "before2m_len")
# Parts of an episode that log their own touchdown rate and mean step length
WINDOWS = ("first_platform", "last2m_box", "turn", "last2m_home", "to_contact")
WIN_LOG_METRICS = tuple(f"win_{name}_{metric}" for name in WINDOWS for metric in ("rate", "len"))


@dataclasses.dataclass(frozen=True)
class FeetParams:
    """Parameters of the feet factor. A sigma2, knee_c or rate_max of 0 turns its part off."""

    yaw_sigma2: float = 0.0  # rad^2
    flat_sigma2: float = 0.0  # rad^2
    sym_sigma2: float = 0.0
    knee_c: float = 0.0
    knee_tau: float = KNEE_TAU
    ramp: bool = True  # scale the parts with the penalty curriculum
    over_sigma2: float = 0.0  # (m/s)^2
    rate_max: float = 0.0  # touchdowns per s
    rate_sigma2: float = 0.25
    slip_sigma2: float = 0.0  # (m/s)^2
    slip_ramp: bool = False
    through_sigma2: float = 0.0  # m^2
    through_ramp: bool = True
    floor: float = 0.0

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "FeetParams":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"feet: unknown params {sorted(unknown)}")
        values = {k: (bool(v) if k in ("ramp", "slip_ramp", "through_ramp") else float(v)) for k, v in params.items()}
        out = cls(**values)
        for name in ("yaw_sigma2", "flat_sigma2", "sym_sigma2", "knee_c", "over_sigma2", "rate_max", "slip_sigma2", "through_sigma2"):
            if getattr(out, name) < 0.0:
                raise ValueError(f"feet: {name} must be >= 0")
        if out.knee_tau <= 0.0:
            raise ValueError("feet: knee_tau must be > 0")
        if out.rate_sigma2 <= 0.0:
            raise ValueError("feet: rate_sigma2 must be > 0")
        if not 0.0 <= out.floor < 1.0:
            raise ValueError("feet: floor must be in [0, 1)")
        return out

    @property
    def factor_on(self) -> bool:
        return (self.yaw_sigma2 > 0.0 or self.flat_sigma2 > 0.0 or self.sym_sigma2 > 0.0 or self.knee_c > 0.0
                or self.over_sigma2 > 0.0 or self.rate_max > 0.0 or self.slip_sigma2 > 0.0 or self.through_sigma2 > 0.0)


def over_speed(v_xy: jax.Array, told_xy: jax.Array) -> jax.Array:
    """Return the speed along the command direction above the command speed, in m/s."""
    told = jnp.sqrt(jnp.sum(told_xy * told_xy, axis=-1))
    safe = jnp.maximum(told, 1e-6)
    along = (v_xy[:, 0] * told_xy[:, 0] + v_xy[:, 1] * told_xy[:, 1]) / safe
    return jnp.where(told > OVER_TOLD_M_S, jnp.maximum(along - told, 0.0), 0.0)


def spec_from_config(config: Any) -> FeetParams | None:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    params = (term.params or {}) if term is not None else {}
    if FEET_PARAM not in params:
        return None
    return FeetParams.from_params(dict(params[FEET_PARAM] or {}))


def log_names(box: bool) -> Tuple[str, ...]:
    names = (*LOG_METRICS, *(BOX_LOG_METRICS if box else ()))
    return tuple(n for name in names for n in (name, f"w_{name}"))


def win_log_names(windows: Sequence[str] = WINDOWS) -> Tuple[str, ...]:
    return tuple(n for w in WINDOWS if w in windows for name in (f"win_{w}_rate", f"win_{w}_len") for n in (name, f"w_{name}"))


def initial_state(num_envs: int, num_log: int, factor: bool = False, num_win: int = 0) -> Dict[str, jax.Array]:
    n = num_envs
    out = {PREV_STANCE_KEY: jnp.ones((n, 2), dtype=bool), STANCE_STEPS_KEY: jnp.full((n, 2), -1, dtype=jnp.int32),
           PREV_CLASS_KEY: jnp.full((n, 2), FLAT, dtype=jnp.int8), TD_XY_KEY: jnp.zeros((n, 2, 2)),
           LAST_STANCE_KEY: jnp.zeros((n, 2)), LAST_STEP_KEY: jnp.zeros((n, 2)), LAST_KNEE_KEY: jnp.zeros((n, 2)),
           KNEE_DEBT_KEY: jnp.zeros((n,)), TD_RATE_KEY: jnp.zeros((n,)), SLIP_KEY: jnp.zeros((n, 2, 2)),
           THROUGH_DEBT_KEY: jnp.zeros((n,)), LOG_KEY: jnp.zeros((n, num_log))}
    if num_win:
        out[WIN_LOG_KEY] = jnp.zeros((n, num_win))
    if factor:
        out.update({key: jnp.ones((n,)) for key in FACTOR_KEYS})
    return out


def reset_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {PREV_STANCE_KEY: jnp.ones((n, 2), dtype=bool), STANCE_STEPS_KEY: jnp.full((n, 2), -1, dtype=jnp.int32),
            PREV_CLASS_KEY: jnp.full((n, 2), FLAT, dtype=jnp.int8), LAST_STANCE_KEY: jnp.zeros((n, 2)),
            LAST_STEP_KEY: jnp.zeros((n, 2)), LAST_KNEE_KEY: jnp.zeros((n, 2)), KNEE_DEBT_KEY: jnp.zeros((n,)),
            TD_RATE_KEY: jnp.zeros((n,)), SLIP_KEY: jnp.zeros((n, 2, 2)), THROUGH_DEBT_KEY: jnp.zeros((n,))}


def measure(feet_pos: jax.Array, feet_quat_wxyz: jax.Array, root_quat_wxyz: jax.Array, height_fn: Callable[[jax.Array], jax.Array],
            body_over: jax.Array) -> Dict[str, jax.Array]:
    """Return the per-foot measures [N, 2] of this time step. Clearances (m) are NaN over a gap."""
    n = feet_pos.shape[0]
    points = toe_heel_points(feet_pos, feet_quat_wxyz)
    ground = height_fn(points[..., :2].reshape(n, 4, 2)).reshape(n, 2, 2)
    clear = points[..., 2] - ground
    toe_clear, heel_clear = clear[:, :, 0], clear[:, :, 1]
    roll, pitch = sole_roll_pitch(feet_quat_wxyz)
    stance = (toe_clear <= CONTACT_M) | (heel_clear <= CONTACT_M) | (body_over <= CONTACT_M)
    return {"yaw_err": foot_yaw_error(feet_quat_wxyz, root_quat_wxyz), "roll": roll, "pitch": pitch, "toe_clear": toe_clear,
            "heel_clear": heel_clear, "cls": contact_class(toe_clear, heel_clear), "stance": stance, "xy": feet_pos[..., :2],
            "heading": yaw_of(root_quat_wxyz)}


def _fill(last: jax.Array) -> jax.Array:
    """Give a foot without a value (0) the value of the other foot."""
    return jnp.where(last == 0.0, last[:, ::-1], last)


def update(state: Mapping[str, Any], m: Mapping[str, jax.Array], knee: jax.Array, dt: float, knee_tau: float = KNEE_TAU,
           travel: jax.Array | None = None) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array]]:
    """Return (new state, events) from this time step's measures m and the knee angles (rad)."""
    stance, cls = m["stance"], m["cls"]
    prev = state[PREV_STANCE_KEY]
    steps_prev = state[STANCE_STEPS_KEY]
    td = stance & ~prev
    lo = prev & ~stance
    steps = jnp.where(td, 1, jnp.where(stance, jnp.where(steps_prev >= 1, steps_prev + 1, steps_prev), 0)).astype(jnp.int32)
    timed = lo & (steps_prev >= 1)
    stance_time = jnp.where(timed, steps_prev.astype(jnp.float32) * float(dt), 0.0)
    d = m["xy"][:, 0] - m["xy"][:, 1]  # vector from the right foot to the left foot
    along = d[:, 0] * jnp.cos(m["heading"]) + d[:, 1] * jnp.sin(m["heading"])
    step_len = jnp.where(td, jnp.stack([along, -along], axis=-1), 0.0)
    knee_ev = jnp.stack([lo[:, 1] & stance[:, 0], lo[:, 0] & stance[:, 1]], axis=-1)
    knee_at = jnp.where(knee_ev, knee, 0.0)
    events = {"td": td, "lo": lo, "step_len": step_len, "timed": timed, "stance_time": stance_time, "knee_ev": knee_ev,
              "knee": knee_at, "stretched": knee_ev & (knee < STRETCHED_RAD),
              "flicker": flicker(state[PREV_CLASS_KEY], cls, prev, stance), "stance": stance, "cls": cls}
    new = {PREV_STANCE_KEY: stance, STANCE_STEPS_KEY: steps, PREV_CLASS_KEY: jnp.where(stance, cls, MID).astype(jnp.int8),
           TD_XY_KEY: jnp.where(td[..., None], m["xy"], state[TD_XY_KEY]),
           LAST_STANCE_KEY: _fill(jnp.where(timed, stance_time, state[LAST_STANCE_KEY])),
           LAST_STEP_KEY: _fill(jnp.where(td, jnp.maximum(jnp.abs(step_len), STEP_FLOOR_M), state[LAST_STEP_KEY])),
           LAST_KNEE_KEY: _fill(jnp.where(knee_ev, jnp.maximum(knee, KNEE_FLOOR_RAD), state[LAST_KNEE_KEY])),
           KNEE_DEBT_KEY: knee_debt(state[KNEE_DEBT_KEY], events["stretched"], dt, knee_tau),
           TD_RATE_KEY: td_rate(state[TD_RATE_KEY], td, dt), SLIP_KEY: m["xy"],
           THROUGH_DEBT_KEY: through_debt(state[THROUGH_DEBT_KEY], td, step_len, travel, dt, knee_tau)}
    held = stance & prev & (steps_prev >= 1)
    speed = jnp.sqrt(jnp.sum(jnp.square(m["xy"] - state[SLIP_KEY]), axis=-1)) / float(dt)
    events["slip"] = jnp.where(held, speed, 0.0)
    return new, events


def td_rate(rate: jax.Array, td: jax.Array, dt: float) -> jax.Array:
    return (rate * math.exp(-float(dt) / RATE_TAU) + jnp.sum(td.astype(jnp.float32), axis=-1) / RATE_TAU).astype(jnp.float32)


def through_debt(debt: jax.Array, td: jax.Array, step_len: jax.Array, travel: jax.Array | None, dt: float, tau: float) -> jax.Array:
    """Decay the step-through debt and add the squared shortfall of the landing foot's lead."""
    decayed = debt * math.exp(-float(dt) / float(tau))
    if travel is None:
        return decayed.astype(jnp.float32)
    lead = step_len * travel[:, None]
    short = jnp.where(td & (travel[:, None] != 0.0), jnp.square(jnp.maximum(THROUGH_MIN_M - lead, 0.0)), 0.0)
    return (decayed + jnp.sum(short, axis=-1)).astype(jnp.float32)


def knee_debt(debt: jax.Array, stretched: jax.Array, dt: float, knee_tau: float) -> jax.Array:
    return (debt * math.exp(-float(dt) / float(knee_tau)) + jnp.sum(stretched.astype(jnp.float32), axis=-1)).astype(jnp.float32)


def step_quantities(m: Mapping[str, jax.Array], events: Mapping[str, jax.Array], dt: float,
                    window: Tuple[jax.Array, jax.Array] | None = None) -> Dict[str, jax.Array]:
    """Return the log values of one time step and their weights w_<name> as a dict of [N] arrays."""
    st = events["stance"].astype(jnp.float32)
    n_st = jnp.sum(st, axis=-1)

    def over_stance(value):
        return jnp.sum(st * value, axis=-1) / jnp.maximum(n_st, 1.0)

    yaw = m["yaw_err"]
    cls = events["cls"]
    out = {"foot_yaw": over_stance(jnp.degrees(jnp.abs(yaw))), "toe_out": over_stance(jnp.degrees(toe_out(yaw))),
           "sole_roll": over_stance(jnp.degrees(jnp.abs(m["roll"]))), "sole_pitch": over_stance(jnp.degrees(jnp.abs(m["pitch"]))),
           "toe_only": over_stance((cls == TOE_ONLY).astype(jnp.float32)),
           "heel_only": over_stance((cls == HEEL_ONLY).astype(jnp.float32)),
           "flat": over_stance((cls == FLAT).astype(jnp.float32)),
           "flicker": over_stance(events["flicker"].astype(jnp.float32)) / float(dt)}
    for name in ("foot_yaw", "toe_out", "sole_roll", "sole_pitch", "toe_only", "heel_only", "flat", "flicker"):
        out[f"w_{name}"] = n_st
    for i, side in enumerate(("l", "r")):
        out[f"step_len_{side}"] = events["step_len"][:, i]
        out[f"w_step_len_{side}"] = events["td"][:, i].astype(jnp.float32)
        out[f"stance_time_{side}"] = events["stance_time"][:, i]
        out[f"w_stance_time_{side}"] = events["timed"][:, i].astype(jnp.float32)
        out[f"knee_lo_{side}"] = jnp.degrees(events["knee"][:, i])
        out[f"w_knee_lo_{side}"] = events["knee_ev"][:, i].astype(jnp.float32)
    n_ev = jnp.sum(events["knee_ev"].astype(jnp.float32), axis=-1)
    out["stretched"] = jnp.sum(events["stretched"].astype(jnp.float32), axis=-1) / jnp.maximum(n_ev, 1.0)
    out["w_stretched"] = n_ev
    if window is not None:
        td = events["td"].astype(jnp.float32)
        n_td = jnp.sum(td, axis=-1)
        mean_len = jnp.sum(td * events["step_len"], axis=-1) / jnp.maximum(n_td, 1.0)
        for prefix, mask in zip(("last2m", "before2m"), window):
            w = mask.astype(jnp.float32)
            out[f"{prefix}_rate"] = n_td / float(dt)
            out[f"w_{prefix}_rate"] = w
            out[f"{prefix}_len"] = mean_len
            out[f"w_{prefix}_len"] = w * n_td
    return out


def window_quantities(events: Mapping[str, jax.Array], dt: float, windows: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    td = events["td"].astype(jnp.float32)
    n_td = jnp.sum(td, axis=-1)
    mean_len = jnp.sum(td * events["step_len"], axis=-1) / jnp.maximum(n_td, 1.0)
    out = {}
    for name in WINDOWS:
        if name not in windows:
            continue
        w = windows[name].astype(jnp.float32)
        out[f"win_{name}_rate"] = n_td / float(dt)
        out[f"w_win_{name}_rate"] = w
        out[f"win_{name}_len"] = mean_len
        out[f"w_win_{name}_len"] = w * n_td
    return out


def pack(quantities: Mapping[str, jax.Array], names: Sequence[str]) -> jax.Array:
    return jnp.stack([quantities[name].astype(jnp.float32) for name in names], axis=-1)


def unpack(packed: jax.Array, names: Sequence[str]) -> Dict[str, jax.Array]:
    return {name: packed[:, i] for i, name in enumerate(names)}


def factor(p: FeetParams, m: Mapping[str, jax.Array], state: Mapping[str, Any], general_scale: jax.Array,
           over: jax.Array | None = None, slip: jax.Array | None = None) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Return the factor [N] on the reward terms tagged feet_walk, and a dict of its parts."""
    g = general_scale if p.ramp else jnp.ones_like(general_scale)
    st = m["stance"].astype(jnp.float32)
    n_st = jnp.maximum(jnp.sum(st, axis=-1), 1.0)
    ones = jnp.ones_like(g)
    parts = {"yaw": ones, "flat": ones, "sym": ones, "knee": ones}
    over_part = ones
    if p.yaw_sigma2 > 0.0:
        parts["yaw"] = jnp.exp(-(jnp.sum(st * jnp.square(m["yaw_err"]), axis=-1) / n_st) / p.yaw_sigma2)
    if p.flat_sigma2 > 0.0:
        tilt2 = jnp.square(m["roll"]) + jnp.square(m["pitch"])
        parts["flat"] = jnp.exp(-(jnp.sum(st * tilt2, axis=-1) / n_st) / p.flat_sigma2)
    if p.sym_sigma2 > 0.0:
        a2 = sum(jnp.square(asymmetry(state[key][:, 0], state[key][:, 1])) for key in (LAST_STANCE_KEY, LAST_STEP_KEY, LAST_KNEE_KEY))
        parts["sym"] = jnp.exp(-a2 / p.sym_sigma2)
    if p.knee_c > 0.0:
        parts["knee"] = jnp.exp(-p.knee_c * state[KNEE_DEBT_KEY])
    through_part = ones
    if p.through_sigma2 > 0.0:
        through_part = jnp.exp(-state[THROUGH_DEBT_KEY] / p.through_sigma2)
        if p.through_ramp:
            parts["through"] = through_part
            through_part = ones
    if p.over_sigma2 > 0.0:
        if over is None:
            raise ValueError("feet: over_sigma2 needs the step's over-speed (feet.over_speed)")
        over_part = jnp.exp(-jnp.square(over) / p.over_sigma2)
    parts = {k: (1.0 - g * (1.0 - v)).astype(jnp.float32) for k, v in parts.items()}
    if p.floor > 0.0:
        parts = {k: (float(p.floor) + (1.0 - float(p.floor)) * v).astype(jnp.float32) for k, v in parts.items()}
    parts["over"] = over_part.astype(jnp.float32)
    parts["through"] = (parts["through"] * through_part if "through" in parts else through_part).astype(jnp.float32)
    rate_part = ones
    if p.rate_max > 0.0:
        rate_part = jnp.exp(-jnp.square(jnp.maximum(state[TD_RATE_KEY] - p.rate_max, 0.0)) / p.rate_sigma2)
    parts["rate"] = rate_part.astype(jnp.float32)
    slip_part = ones
    if p.slip_sigma2 > 0.0:
        if slip is None:
            raise ValueError("feet: slip_sigma2 needs the step's stance foot speeds (update's events['slip'])")
        excess = jnp.maximum(slip - SLIP_FREE_M_S, 0.0)
        slip_part = jnp.exp(-jnp.sum(jnp.square(excess), axis=-1) / p.slip_sigma2)
        if p.slip_ramp:
            slip_part = 1.0 - general_scale * (1.0 - slip_part)
    parts["slip"] = slip_part.astype(jnp.float32)
    return (parts["yaw"] * parts["flat"] * parts["sym"] * parts["knee"] * parts["over"] * parts["rate"]
            * parts["slip"] * parts["through"]).astype(jnp.float32), parts
