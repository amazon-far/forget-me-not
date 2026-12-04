from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

WINDOW_S = 2.0
KNEE_MIN_RAD = float(np.deg2rad(20.0))  # least reference knee range of a window
RATIO_CAP = 3.0
UP_DZ, UP_V, DOWN_V = 0.02, 0.30, 0.15  # m, m/s, m/s
BIG = 1.0e3

# Window ranges [N, 3, 4]: (robot, commanded, reference) x (knee L R, hip pitch L R)
N_KEY, LO_KEY, HI_KEY = "legs_win_n", "legs_win_lo", "legs_win_hi"
# Foot states [N, 2, 2]: (robot, reference) x (foot L R)
SWING_KEY, PEAK_KEY = "legs_swing", "legs_peak_z"
TD_XY_KEY, TD_Z_KEY, TD_HAS_KEY = "legs_td_xy", "legs_td_z", "legs_td_has"

TABLE: Tuple[Tuple[str, str, str], ...] = (
    ("legs_swing_knee", "x_legs_swing_knee", "n_legs_win"),
    ("legs_swing_hip_pitch", "x_legs_swing_hip_pitch", "n_legs_win"),
    ("legs_swing_cmd_knee", "x_legs_swing_cmd_knee", "n_legs_win_cmd"),
    ("legs_swing_cmd_hip_pitch", "x_legs_swing_cmd_hip_pitch", "n_legs_win_cmd"),
    ("legs_stride_robot_m", "x_legs_stride_robot", "n_legs_stride_robot"),
    ("legs_stride_ref_m", "x_legs_stride_ref", "n_legs_stride_ref"),
    ("legs_clear_robot_m", "x_legs_clear_robot", "n_legs_stride_robot"),
    ("legs_clear_ref_m", "x_legs_clear_ref", "n_legs_stride_ref"),
    ("legs_ref_step_robot_down", "x_legs_ref_step_robot_down", "n_legs_ref_swing"),
)
DERIVED: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("legs_stride_ratio", "x_legs_stride_robot", "n_legs_stride_robot", "x_legs_stride_ref", "n_legs_stride_ref"),
    ("legs_clear_ratio", "x_legs_clear_robot", "n_legs_stride_robot", "x_legs_clear_ref", "n_legs_stride_ref"),
)


def joint_index(dof_names: Sequence[str]) -> np.ndarray | None:
    """Return the indices [4] of both knee and hip pitch joints, or None if one is missing."""
    names = list(dof_names or ())
    out = []
    for kind in ("knee", "hip_pitch"):
        for side in ("left", "right"):
            hit = [i for i, n in enumerate(names) if side in n and kind in n]
            if not hit:
                return None
            out.append(hit[0])
    return np.asarray(out, dtype=np.int32)


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = int(num_envs)
    return {N_KEY: jnp.zeros((n,), jnp.float32), LO_KEY: jnp.full((n, 3, 4), BIG, jnp.float32), HI_KEY: jnp.full((n, 3, 4), -BIG, jnp.float32),
            SWING_KEY: jnp.zeros((n, 2, 2), bool), PEAK_KEY: jnp.zeros((n, 2, 2), jnp.float32),
            TD_XY_KEY: jnp.zeros((n, 2, 2, 2), jnp.float32), TD_Z_KEY: jnp.zeros((n, 2, 2), jnp.float32), TD_HAS_KEY: jnp.zeros((n, 2, 2), bool)}


def swing_flags(swing: jax.Array, z: jax.Array, v: jax.Array, contact_z: float) -> jax.Array:
    up = (z > contact_z + UP_DZ) | (v > UP_V)
    down = (z <= contact_z) & (v < DOWN_V)
    return jnp.where(~swing & up, True, jnp.where(swing & down, False, swing))


def step(state: Mapping[str, Any], robot4: jax.Array, cmd4: jax.Array | None, ref4: jax.Array, feet_z: jax.Array, feet_xy: jax.Array,
         feet_v: jax.Array, done: jax.Array, window_steps: int, contact_z: float) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array]]:
    """Return the columns {name: [N]} and the state updates. robot4, cmd4, ref4: [N, 4] rad.
    feet_z, feet_v: [N, 2, 2] (robot, reference) x (foot). feet_xy: [N, 2, 2, 2]."""
    f32 = jnp.float32
    cmd_ok = cmd4 is not None
    sig = jnp.stack([robot4, cmd4 if cmd_ok else robot4, ref4], axis=1).astype(f32)
    lo = jnp.minimum(state[LO_KEY], sig)
    hi = jnp.maximum(state[HI_KEY], sig)
    count = state[N_KEY] + 1.0
    full = count >= float(window_steps)
    rng = hi - lo
    valid = (full[:, None] & (rng[:, 2, 0:2] > KNEE_MIN_RAD)).astype(f32)

    def ratio(s: int, j0: int) -> jax.Array:
        return jnp.clip(rng[:, s, j0:j0 + 2] / jnp.maximum(rng[:, 2, j0:j0 + 2], 1e-6), 0.0, RATIO_CAP)

    cols = {"n_legs_win": jnp.sum(valid, -1),
            "x_legs_swing_knee": jnp.sum(valid * ratio(0, 0), -1), "x_legs_swing_hip_pitch": jnp.sum(valid * ratio(0, 2), -1)}
    on = 1.0 if cmd_ok else 0.0
    cols["n_legs_win_cmd"] = on * cols["n_legs_win"]
    cols["x_legs_swing_cmd_knee"] = on * jnp.sum(valid * ratio(1, 0), -1)
    cols["x_legs_swing_cmd_hip_pitch"] = on * jnp.sum(valid * ratio(1, 2), -1)
    again = full | done
    new = {N_KEY: jnp.where(again, 0.0, count),
           LO_KEY: jnp.where(again[:, None, None], BIG, lo), HI_KEY: jnp.where(again[:, None, None], -BIG, hi)}

    z, xy, v = feet_z.astype(f32), feet_xy.astype(f32), feet_v.astype(f32)
    swing = state[SWING_KEY]
    up = (z > contact_z + UP_DZ) | (v > UP_V)
    down = (z <= contact_z) & (v < DOWN_V)
    start = ~swing & up
    touch = swing & down
    peak = jnp.where(start, z, jnp.where(swing, jnp.maximum(state[PEAK_KEY], z), state[PEAK_KEY]))
    swing_now = jnp.where(start, True, jnp.where(touch, False, swing))
    ok = (touch & state[TD_HAS_KEY]).astype(f32)
    stride = jnp.linalg.norm(xy - state[TD_XY_KEY], axis=-1)
    clear = jnp.maximum(peak - state[TD_Z_KEY], 0.0)
    cols["x_legs_stride_robot"], cols["n_legs_stride_robot"] = jnp.sum(ok[:, 0] * stride[:, 0], -1), jnp.sum(ok[:, 0], -1)
    cols["x_legs_stride_ref"], cols["n_legs_stride_ref"] = jnp.sum(ok[:, 1] * stride[:, 1], -1), jnp.sum(ok[:, 1], -1)
    cols["x_legs_clear_robot"] = jnp.sum(ok[:, 0] * clear[:, 0], -1)
    cols["x_legs_clear_ref"] = jnp.sum(ok[:, 1] * clear[:, 1], -1)
    ref_swing = swing_now[:, 1].astype(f32)
    cols["n_legs_ref_swing"] = jnp.sum(ref_swing, -1)
    cols["x_legs_ref_step_robot_down"] = jnp.sum(ref_swing * (~swing_now[:, 0]).astype(f32), -1)
    d2, d3 = done[:, None, None], done[:, None, None, None]
    new[SWING_KEY] = jnp.where(d2, False, swing_now)
    new[PEAK_KEY] = jnp.where(d2, 0.0, peak)
    new[TD_XY_KEY] = jnp.where(d3, 0.0, jnp.where(touch[..., None], xy, state[TD_XY_KEY]))
    new[TD_Z_KEY] = jnp.where(d2, 0.0, jnp.where(touch, z, state[TD_Z_KEY]))
    new[TD_HAS_KEY] = jnp.where(d2, False, state[TD_HAS_KEY] | touch)
    return cols, new


def derived(sums: Any, index: Mapping[str, int]) -> Dict[str, float]:
    """Return the stride and clearance ratios of one row of sums, robot mean over reference mean."""
    out = {}
    for name, xr, nr, xg, ng in DERIVED:
        if not all(k in index for k in (xr, nr, xg, ng)):
            continue
        cg, cr = float(sums[index[ng]]), float(sums[index[nr]])
        if cg <= 0.0:
            continue
        ref_mean = float(sums[index[xg]]) / cg
        if ref_mean <= 0.0:
            continue
        out[name] = (float(sums[index[xr]]) / cr if cr > 0.0 else 0.0) / ref_mean
    return out
