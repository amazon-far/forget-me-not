"""Push-rod model of the ankle: two motors drive the pitch and roll joints through rods."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

PARAM = "ankle_linkage"
AXIS_CAP = 200.0  # Nm
INERTIA_MODES = ("off", "stance")
GUARD_KEY = "guard"
MOTOR_ARMATURE = 0.00360972  # kg m^2 per ankle motor

# Left ankle geometry in the shank frame, from kzakka.com/closing-the-loop (Apache 2.0)
_P_PITCH = (0.0, -9.4445e-05, -0.30001)
_D_ROLL_Z = -0.017558
_FOOT = {"A": (0.022, 0.015, 0.0079999), "B": (0.022, -0.015, 0.0079999)}
_CRANK_POS = {"A": (0.039941, -4.6937e-05, -0.14991), "B": (0.045763, -2.647e-05, -0.085014)}
_CRANK_QUAT = (0.999948, 0.0, 0.0101738, 0.0)
_CRANK_SITE = {"A": (0.0, 0.016626, -0.0035474), "B": (0.0, -0.016484, -0.0041567)}
_ROD = {"A": 0.15714, "B": 0.221671}
_BRANCH = {"A": -1.0, "B": 1.0}


def _crank_consts() -> dict:
    w, x, y, z = _CRANK_QUAT
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    out = {}
    for s in "AB":
        sy, sz = _CRANK_SITE[s][1], _CRANK_SITE[s][2]
        rho = (sy * sy + sz * sz) ** 0.5
        e1, e2 = rot @ np.array([0.0, sy, sz]) / rho, rot @ np.array([0.0, -sz, sy]) / rho
        out[s] = (tuple(float(v) for v in _CRANK_POS[s]), float(rho), tuple(float(v) for v in e1), tuple(float(v) for v in e2),
                  _FOOT[s], _ROD[s])
    return out


_CONSTS = _crank_consts()


def jacobian(pitch: Any, roll: Any, xp: Any = np) -> tuple:
    """Return d(motor angles)/d(pitch, roll) as ((gAp, gAr), (gBp, gBr)) and the angles (uA, uB)."""
    return _closure(pitch, roll, xp)[:2]


def _closure(pitch: Any, roll: Any, xp: Any = np) -> tuple:
    cp, sp, cr, sr = xp.cos(pitch), xp.sin(pitch), xp.cos(roll), xp.sin(roll)
    rows, angles, parts = [], [], []
    for s in "AB":
        c, rho, e1, e2, f, length = _CONSTS[s]
        by, bz = cr * f[1] - sr * f[2], _D_ROLL_Z + sr * f[1] + cr * f[2]
        ax, ay, az = _P_PITCH[0] + cp * f[0] + sp * bz, _P_PITCH[1] + by, _P_PITCH[2] - sp * f[0] + cp * bz
        apx, apz = -sp * f[0] + cp * bz, -cp * f[0] - sp * bz
        dby, dbz = -sr * f[1] - cr * f[2], cr * f[1] - sr * f[2]
        arx, ary, arz = sp * dbz, dby, cp * dbz
        dx, dy, dz = c[0] - ax, c[1] - ay, c[2] - az
        alpha = 2 * rho * (dx * e1[0] + dy * e1[1] + dz * e1[2])
        beta = 2 * rho * (dx * e2[0] + dy * e2[1] + dz * e2[2])
        gamma = length * length - (dx * dx + dy * dy + dz * dz) - rho * rho
        u = xp.arctan2(beta, alpha) + _BRANCH[s] * xp.arccos(xp.clip(gamma / xp.sqrt(alpha * alpha + beta * beta), -1.0, 1.0))
        cu, su = xp.cos(u), xp.sin(u)
        rx, ry, rz = dx + rho * (e1[0] * cu + e2[0] * su), dy + rho * (e1[1] * cu + e2[1] * su), dz + rho * (e1[2] * cu + e2[2] * su)
        den = rx * rho * (-e1[0] * su + e2[0] * cu) + ry * rho * (-e1[1] * su + e2[1] * cu) + rz * rho * (-e1[2] * su + e2[2] * cu)
        num_p = rx * apx + rz * apz
        row_p = num_p / den
        num_r = rx * arx + ry * ary + rz * arz
        rows.append((row_p, num_r / den))
        angles.append(xp.arctan2(xp.sin(u), xp.cos(u)))
        parts.append((num_p, num_r, den))
    return (rows[0], rows[1]), (angles[0], angles[1]), (parts[0], parts[1])


@dataclass(frozen=True)
class AnkleLinkage:
    motor_torque: float  # Nm per ankle motor
    inertia: str
    ankles: tuple  # (pitch joint index, roll joint index, side sign) per ankle
    guard: bool = False
    axis_caps: tuple = ()  # (pitch Nm, roll Nm) per ankle


def spec_from(params: Mapping[str, Any] | None, dof_names: Sequence[str]) -> AnkleLinkage | None:
    raw = (params or {}).get(PARAM)
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"{PARAM}: a mapping {{motor_torque: Nm, inertia: {' | '.join(INERTIA_MODES)}}}, not {raw!r}")
    unknown = set(raw) - {"motor_torque", "inertia", GUARD_KEY}
    if unknown:
        raise ValueError(f"{PARAM}: unknown keys {sorted(unknown)} (known: motor_torque, inertia, {GUARD_KEY})")
    guard = raw.get(GUARD_KEY, False)
    if not isinstance(guard, bool):
        raise ValueError(f"{PARAM}.{GUARD_KEY}: true or false, not {guard!r}")
    motor_torque, inertia = float(raw.get("motor_torque", 25.0)), str(raw.get("inertia", "stance"))
    if not motor_torque > 0.0:
        raise ValueError(f"{PARAM}.motor_torque must be > 0 Nm, not {motor_torque}")
    if inertia not in INERTIA_MODES:
        raise ValueError(f"{PARAM}.inertia: one of {INERTIA_MODES}, not {inertia!r}")
    names = list(dof_names)
    ankles = []
    for side, sign in (("left", 1.0), ("right", -1.0)):
        pitch, roll = f"{side}_ankle_pitch_joint", f"{side}_ankle_roll_joint"
        if pitch not in names or roll not in names:
            raise ValueError(f"{PARAM}: the robot has no {pitch} / {roll} DOF")
        ankles.append((names.index(pitch), names.index(roll), sign))
    return AnkleLinkage(motor_torque=motor_torque, inertia=inertia, ankles=tuple(ankles), guard=guard)


def with_axis_caps(spec: AnkleLinkage, caps: Any) -> AnkleLinkage:
    values = np.asarray(caps, np.float64)
    out = tuple((float(values[pitch]), float(values[roll])) for pitch, roll, _ in spec.ankles)
    if not all(np.isfinite(v) and v > 0.0 for pair in out for v in pair):
        raise ValueError(f"{PARAM}: the ankle DOFs' axis caps must be finite and > 0 Nm, not {out}")
    return replace(spec, axis_caps=out)


def lifted_caps(spec: AnkleLinkage, caps: Any) -> np.ndarray:
    out = np.asarray(caps, np.float32).copy()
    for pitch, roll, _ in spec.ankles:
        out[pitch], out[roll] = AXIS_CAP, AXIS_CAP
    return out


def armature_at(pitch: float, roll: float = 0.0) -> tuple:
    """Return the (pitch, roll) diagonal of the motors' rotor inertia seen at the ankle joints."""
    (gap, gar), (gbp, gbr) = jacobian(np.float64(pitch), np.float64(roll))[0]
    return float(MOTOR_ARMATURE * (gap * gap + gbp * gbp)), float(MOTOR_ARMATURE * (gar * gar + gbr * gbr))


def _set(xp: Any, array: Any, index: int, value: Any) -> Any:
    if xp is np:
        array = np.array(array, copy=True)
        array[..., index] = value
        return array
    return array.at[..., index].set(value)


def motor_torques(spec: AnkleLinkage, torques: Any, dof_pos: Any, xp: Any = np) -> Any:
    """Return the two motor torques behind each ankle's joint torques. Shape [..., ankles, 2]."""
    out = []
    for pitch, roll, sign in spec.ankles:
        (gap, gar), (gbp, gbr) = jacobian(dof_pos[..., pitch], sign * dof_pos[..., roll], xp)[0]
        tp, tr = torques[..., pitch], sign * torques[..., roll]
        det = gap * gbr - gar * gbp
        out.append(xp.stack([(gbr * tp - gbp * tr) / det, (gap * tr - gar * tp) / det], axis=-1))
    return xp.stack(out, axis=-2)


def motor_clip(spec: AnkleLinkage, torques: Any, dof_pos: Any, xp: Any = np, limit_scale: Any = None) -> Any:
    """Limit each ankle's pitch and roll torque so that no ankle motor exceeds its torque limit."""
    if spec.guard and xp is np:
        with np.errstate(all="ignore"):
            return _motor_clip(spec, torques, dof_pos, xp, limit_scale)
    return _motor_clip(spec, torques, dof_pos, xp, limit_scale)


def _motor_clip(spec: AnkleLinkage, torques: Any, dof_pos: Any, xp: Any, limit_scale: Any) -> Any:
    guard = bool(spec.guard)
    if guard and len(spec.axis_caps) != len(spec.ankles):
        raise ValueError(f"{PARAM}.{GUARD_KEY}: the spec carries no axis caps (with_axis_caps before the first clip)")
    for index, (pitch, roll, sign) in enumerate(spec.ankles):
        closure = _closure(dof_pos[..., pitch], sign * dof_pos[..., roll], xp)
        (gap, gar), (gbp, gbr) = closure[0]
        tp, tr = torques[..., pitch], sign * torques[..., roll]
        det = gap * gbr - gar * gbp
        if limit_scale is None:
            limit = spec.motor_torque
        elif getattr(limit_scale, "ndim", 0) >= 1 and limit_scale.shape[-1] == torques.shape[-1]:
            limit = spec.motor_torque * limit_scale[..., pitch]
        else:
            limit = spec.motor_torque * limit_scale
        ta = xp.clip((gbr * tp - gbp * tr) / det, -limit, limit)
        tb = xp.clip((gap * tr - gar * tp) / det, -limit, limit)
        if not guard:
            torques = _set(xp, torques, pitch, gap * ta + gbp * tb)
            torques = _set(xp, torques, roll, sign * (gar * ta + gbr * tb))
            continue
        out_p, out_r = gap * ta + gbp * tb, gar * ta + gbr * tb
        if limit_scale is None:
            cap_p, cap_r = spec.axis_caps[index]
        elif getattr(limit_scale, "ndim", 0) >= 1 and limit_scale.shape[-1] == torques.shape[-1]:
            cap_p, cap_r = spec.axis_caps[index][0] * limit_scale[..., pitch], spec.axis_caps[index][1] * limit_scale[..., roll]
        else:
            cap_p, cap_r = spec.axis_caps[index][0] * limit_scale, spec.axis_caps[index][1] * limit_scale
        stop_p, stop_r = _stop_form(closure[2], tp, tr, limit, cap_p, cap_r, xp)
        # Use the fallback torque where the linkage is singular or the plain clip is not finite
        bad = ~(xp.isfinite(out_p) & xp.isfinite(out_r)) | ~(xp.isfinite(gap) & xp.isfinite(gar) & xp.isfinite(gbp) & xp.isfinite(gbr))
        bad = bad | (det == 0)
        torques = _set(xp, torques, pitch, xp.where(bad, stop_p, out_p))
        torques = _set(xp, torques, roll, sign * xp.where(bad, stop_r, out_r))
    return torques


def _stop_form(parts: tuple, tp: Any, tr: Any, limit: Any, cap_p: Any, cap_r: Any, xp: Any) -> tuple:
    (nap, nar, da), (nbp, nbr, db) = parts
    if xp is np:
        with np.errstate(all="ignore"):
            return _stop_form_values(nap, nar, da, nbp, nbr, db, tp, tr, limit, cap_p, cap_r, xp)
    return _stop_form_values(nap, nar, da, nbp, nbr, db, tp, tr, limit, cap_p, cap_r, xp)


def _stop_form_values(nap, nar, da, nbp, nbr, db, tp, tr, limit, cap_p, cap_r, xp) -> tuple:
    cross = nap * nbr - nar * nbp
    # A zero denominator gives an infinite bound, which leaves that motor without a limit
    bound_a, bound_b = limit / xp.abs(da), limit / xp.abs(db)
    xa = xp.clip((nbr * tp - nbp * tr) / cross, -bound_a, bound_a)
    xb = xp.clip((nap * tr - nar * tp) / cross, -bound_b, bound_b)
    stop_p, stop_r = nap * xa + nbp * xb, nar * xa + nbr * xb
    shrink = xp.maximum(1.0, xp.maximum(xp.abs(stop_p) / cap_p, xp.abs(stop_r) / cap_r))
    stop_p, stop_r = stop_p / shrink, stop_r / shrink
    finite = xp.isfinite(stop_p) & xp.isfinite(stop_r)
    return xp.where(finite, stop_p, xp.clip(tp, -cap_p, cap_p)), xp.where(finite, stop_r, xp.clip(tr, -cap_r, cap_r))
