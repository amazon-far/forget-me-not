"""Reward terms for the box in the task episodes of motion_prior_task.py, used when s_box_pay is set."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

# Term name: (weight, parameters)
S8_BOX_PAY: Dict[str, Tuple[float, Dict[str, float]]] = {
    "sb_task": (1.0, {"bonus": 3.0, "success": 5.0}),
    "reach": (4.0, {"sigma": 0.5, "sigma_near": 0.1, "near_share": 0.5}),
    "contact": (6.0, {"sigma": 0.02}),
    "press": (4.0, {"lo": 0.001, "hi": 0.004, "fall": 0.004}),
    "lift": (8.0, {}),
    "grip": (1.0, {"sigma": 0.12}),
    "turn": (4.0, {"max_rate": 1.0}),
    "place": (8.0, {"sigma": 0.4, "sigma_near": 0.1, "near_share": 0.5}),
    "release": (4.0, {}),
    "done": (6.0, {}),
    "stand": (4.0, {"sigma": 0.5}),
}
# The velocity reward plus the clamped terms is clamped at zero, then the exempt terms are added
CLAMPED_TERMS = ("sb_task", "reach", "contact", "press", "lift", "grip", "turn")
EXEMPT_TERMS = ("place", "release", "done", "stand")
TERMS = (*CLAMPED_TERMS, *EXEMPT_TERMS)
ONCE_TERMS = ("reach", "contact", "press")
# Parameters of the terms in m, s and rad
ONCE_PAY_S = 2.0
REACH_RADIUS = 1.0
PAD_X_FROM_BACK = 0.075
LIFT_HEIGHT = 0.05
AFTER_PICK_S = 1.0
CARRY_RISE, CARRY_SHIFT = 0.3, 0.5
STEADY_SIGMA_XY, STEADY_SIGMA_TILT, STEADY_LIFT_OPENS = 0.02, 0.004, 0.01
PLACE_TILT = 0.26
PLACE_XY = 0.15
PLACE_HEIGHT_TOL = 0.02
PLACE_SPEED = 0.05
RELEASE_DISTANCE = 0.03
RELEASE_FULL_HEIGHT, RELEASE_HEIGHT_MAX, RELEASE_LOW_PAY = 0.04, 0.08, 0.5
SB_LOWER_H = 0.5
KNOCK_SHIFT_M, KNOCK_TURN_DEG, KNOCK_SPEED, KNOCK_REST_S, KNOCK_FLOOR_M, KNOCK_REARM_MAX = 0.05, 10.0, 0.05, 0.5, 0.03, 2
CLIP_REWARDS = 10.0
# Must match the values of box.py
PALM_NEAR_M = 0.01
FLOOR_Z = 0.0
TURN_PHASE, PLACE_PHASE = 3, 5  # indices in BOX_PHASES of motion_prior_task.py
EVENTS = ("touched", "lifted", "lowered", "released", "placed")

FRESH_KEY = "xy_spay_fresh"
BEST_KEY = "xy_spay_best"
PAID_KEY = "xy_spay_paid"
REST_KEY = "xy_spay_rest"  # x, y and grasp yaw of the box at rest
HELD_KEY = "xy_spay_held"  # m, held box height over the target
PLACE_PAY_KEY = "xy_spay_place_pay"
KNOCK_KEY = "xy_spay_knock"
REARMS_KEY = "xy_spay_rearms"
STATE_KEYS = (FRESH_KEY, BEST_KEY, PAID_KEY, REST_KEY, HELD_KEY, PLACE_PAY_KEY, KNOCK_KEY, REARMS_KEY)
LOG_NAMES = tuple(f"xy/spay_{term}" for term in (*TERMS, "total"))


def initial_state(n: int) -> Dict[str, jax.Array]:
    """Return the state of n new episodes. The reset must then write the rest pose of the box."""
    return {FRESH_KEY: jnp.ones((n,), dtype=bool), BEST_KEY: jnp.zeros((n, len(ONCE_TERMS))),
            PAID_KEY: jnp.zeros((n, len(EVENTS)), dtype=bool), REST_KEY: jnp.zeros((n, 3)), HELD_KEY: jnp.zeros((n,)),
            PLACE_PAY_KEY: jnp.ones((n,)), KNOCK_KEY: jnp.zeros((n,), dtype=jnp.int32), REARMS_KEY: jnp.zeros((n,), dtype=jnp.int32)}


def _mat_t_vec(mat: jax.Array, vec: jax.Array) -> jax.Array:
    return jnp.sum(mat * vec[..., :, None], axis=-2)


def grasp_yaw(mat: jax.Array, axes: Tuple[int, int, int]) -> jax.Array:
    return jnp.arctan2(mat[..., 1, axes[0]], mat[..., 0, axes[0]])


def rest_pose(box_pos: jax.Array, mat: jax.Array, axes: Tuple[int, int, int]) -> jax.Array:
    return jnp.concatenate([box_pos[:, :2], grasp_yaw(mat, axes)[:, None]], axis=-1)


def _fold_half_turn(angle: jax.Array) -> jax.Array:
    """Fold an angle into half a turn, since a box turned by pi stands on the same faces."""
    return angle - jnp.pi * jnp.round(angle / jnp.pi)


def _wrap(angle: jax.Array) -> jax.Array:
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def dual_kernel(sq: jax.Array, sigma: float, sigma_near: float = 0.0, near_share: float = 0.5) -> jax.Array:
    wide = jnp.exp(-sq / (sigma * sigma))
    if sigma_near <= 0.0:
        return wide
    return (1.0 - near_share) * wide + near_share * jnp.exp(-sq / (sigma_near * sigma_near))


def release_pay(held_height: jax.Array) -> jax.Array:
    """Return the place reward factor, which is lower when the box was released from higher up."""
    frac = jnp.clip((held_height - RELEASE_FULL_HEIGHT) / (RELEASE_HEIGHT_MAX - RELEASE_FULL_HEIGHT), 0.0, 1.0)
    return 1.0 - (1.0 - RELEASE_LOW_PAY) * frac


def s_box_pay(inp: Mapping[str, Any], state: Mapping[str, jax.Array], axes: Tuple[int, int, int], dt: float
              ) -> Tuple[jax.Array, Dict[str, jax.Array], Dict[str, jax.Array]]:
    """Return the reward of one step [N], the reward of each term and the new state.

    The rewards are multiplied by dt. XYBoxMixin._task_step of motion_prior_task.py shows the arrays of inp."""
    grasp, depth, up = (int(a) for a in axes)
    task = inp["task"]
    phase, picked, placed = inp["phase"], inp["picked"], inp["placed"]
    box_pos, mat, half = inp["box_pos"], inp["box_mat"], inp["half"]
    home = phase == PLACE_PHASE
    fresh = state[FRESH_KEY]
    bottom = box_pos[:, 2] - jnp.sum(jnp.abs(mat[:, 2, :]) * half, axis=-1)
    support_gap = bottom - FLOOR_Z
    cos_tilt = mat[:, 2, up]
    face_up = jnp.max(jnp.abs(mat[:, 2, :]), axis=-1)
    speed = jnp.sqrt(jnp.sum(inp["box_lin_vel"] ** 2, axis=-1))
    rest = state[REST_KEY]
    rest_shift = jnp.sqrt(jnp.sum((box_pos[:, :2] - rest[:, :2]) ** 2, axis=-1))
    reach = jnp.sqrt(jnp.sum((inp["root_pos"][:, :2] - box_pos[:, :2]) ** 2, axis=-1))
    target = inp["place_target"]
    dxy = jnp.sqrt(jnp.sum((box_pos[:, :2] - target[:, :2]) ** 2, axis=-1))
    dz = bottom - target[:, 2]
    local = _mat_t_vec(mat[:, None], inp["palm_pos"] - box_pos[:, None, :])
    gap = inp["palm_gap"]
    pad_depth = -gap
    on = (jnp.abs(gap) <= PALM_NEAR_M) & (inp["palm_inside"] > 0.5)
    pads_on = jnp.all(on, axis=-1)
    off_face = jnp.sqrt(jnp.maximum(jnp.abs(local[..., depth]) - half[:, None, depth], 0.0) ** 2
                        + jnp.maximum(jnp.abs(local[..., up]) - half[:, None, up], 0.0) ** 2)
    root_local = _mat_t_vec(mat, inp["root_pos"] - box_pos)
    near_side = jnp.where(root_local[:, depth] >= 0.0, 1.0, -1.0)
    target_d = near_side * (half[:, depth] - PAD_X_FROM_BACK)
    lateral = jnp.maximum(-pad_depth, 0.0) + jnp.maximum(pad_depth - 0.005, 0.0)
    along = jnp.sqrt((local[..., depth] - target_d[:, None]) ** 2 + local[..., up] ** 2)
    pad_err = jnp.sqrt(lateral * lateral + along * along)
    clearance = inp["palm_clearance"]
    released = jnp.all(clearance >= RELEASE_DISTANCE, axis=-1)
    release_fraction = jnp.mean(jnp.clip(clearance / RELEASE_DISTANCE, 0.0, 1.0), axis=-1)
    at_box = ~picked & (reach <= REACH_RADIUS)
    risen = (support_gap >= CARRY_RISE) | (rest_shift >= CARRY_SHIFT)
    carried = picked & ~home & ~placed & risen
    pick_step = inp["pick_step"]
    since = (inp["episode_length"] - pick_step).astype(jnp.float32) * dt
    late = picked & ((pick_step < 0) | (since >= AFTER_PICK_S))
    hand_factor = jnp.where(carried, 0.0, jnp.where(late, 0.0, 1.0))
    lift_factor = jnp.where(carried, 1.0, jnp.where(late, 0.0, 1.0))
    w_reach, p_reach = S8_BOX_PAY["reach"]
    reach_l = jnp.mean(dual_kernel(pad_err * pad_err, p_reach["sigma"], p_reach["sigma_near"], p_reach["near_share"]), axis=-1)
    contact_l = jnp.mean(dual_kernel(pad_err * pad_err, S8_BOX_PAY["contact"][1]["sigma"]), axis=-1)
    p_press = S8_BOX_PAY["press"][1]
    squeeze = jnp.minimum(jnp.clip(pad_depth / p_press["lo"], 0.0, 1.0), jnp.clip(1.0 - (pad_depth - p_press["hi"]) / p_press["fall"], 0.0, 1.0))
    press_l = jnp.mean(squeeze * (off_face <= 0.02), axis=-1)
    lift_l = jnp.clip(support_gap / LIFT_HEIGHT, 0.0, 1.0) * pads_on

    def staged(value: jax.Array) -> jax.Array:
        return jnp.where(picked, 1.0, jnp.where(at_box, value, 0.0))

    levels = jnp.stack([staged(reach_l), staged(contact_l), staged(press_l)], axis=-1) * hand_factor[:, None]
    lift_v = staged(lift_l) * lift_factor
    steady = jnp.exp(-(rest_shift ** 2) / (STEADY_SIGMA_XY ** 2) - (1.0 - cos_tilt) / STEADY_SIGMA_TILT)
    steady = jnp.where(picked, 1.0, jnp.maximum(steady, jnp.clip(support_gap / STEADY_LIFT_OPENS, 0.0, 1.0)))
    # Reach, contact and press reward only a gain over the best level of the episode
    gain = jnp.where(fresh[:, None], 0.0, jnp.maximum(levels - state[BEST_KEY], 0.0))
    once = ONCE_PAY_S * gain / dt
    prev_placed = state[PAID_KEY][:, EVENTS.index("placed")] & ~fresh
    holding = home & picked & ~prev_placed & ~released
    held = jnp.where(holding, jnp.maximum(dz, 0.0), state[HELD_KEY])
    place_now = placed & ~prev_placed
    place_pay = jnp.where(place_now, release_pay(held), state[PLACE_PAY_KEY])
    upright = face_up >= math.cos(PLACE_TILT)
    p_place = S8_BOX_PAY["place"][1]
    place_v = dual_kernel(dxy * dxy + dz * dz, p_place["sigma"], p_place["sigma_near"], p_place["near_share"]) * upright
    place_v = jnp.where(placed, place_pay, jnp.where(picked & home, place_v, 0.0))
    resting = (jnp.abs(dz) <= PLACE_HEIGHT_TOL) & (dxy <= PLACE_XY) & (speed <= PLACE_SPEED) & upright
    release_v = jnp.where(placed, place_pay, jnp.where(picked & home & resting, release_fraction, 0.0))
    done_v = jnp.where(placed, place_pay, 0.0)
    stand_v = jnp.where(placed, jnp.exp(-inp["stand_err_sq"] / (S8_BOX_PAY["stand"][1]["sigma"] ** 2)), 0.0) * done_v
    sigma_g = S8_BOX_PAY["grip"][1]["sigma"]
    grip_v = jnp.mean(jnp.exp(-(local[..., depth] ** 2 + local[..., up] ** 2) / (sigma_g * sigma_g)), axis=-1)
    grip_v = jnp.where(picked & ~placed & pads_on & ~home, grip_v, 0.0)
    error = _wrap(jnp.pi - inp["yaw"])
    max_rate = S8_BOX_PAY["turn"][1]["max_rate"]
    turn_v = jnp.where((phase == TURN_PHASE) & picked & ~placed, jnp.clip(jnp.sign(error) * inp["yaw_rate"], -max_rate, max_rate), 0.0)
    lower = jnp.clip(1.0 - jnp.maximum(dz, 0.0) / SB_LOWER_H, 0.0, 1.0) * (dxy <= PLACE_XY)
    lowered = jnp.where(placed, 1.0, jnp.where(picked & home, lower, 0.0)) >= 0.95
    released_e = release_v >= 1.0
    touched_now = pads_on | picked | placed
    now = jnp.stack([touched_now, picked | placed, lowered, released_e, placed], axis=-1)
    new = now & ~state[PAID_KEY] & ~fresh[:, None]
    p_sb = S8_BOX_PAY["sb_task"][1]
    sb_v = (jnp.sum(new[:, :4].astype(jnp.float32), axis=-1) * p_sb["bonus"] + new[:, 4].astype(jnp.float32) * p_sb["success"]) / dt
    raw = {"sb_task": sb_v, "reach": once[:, 0] * steady, "contact": once[:, 1] * steady, "press": once[:, 2] * steady, "lift": lift_v,
           "grip": grip_v, "turn": turn_v, "place": place_v, "release": release_v, "done": done_v, "stand": stand_v}
    terms = {name: jnp.where(task, raw[name] * S8_BOX_PAY[name][0] * dt, 0.0) for name in TERMS}
    clamped = inp["velocity_pay"]
    for name in CLAMPED_TERMS:
        clamped = clamped + terms[name]
    total = jnp.maximum(clamped, 0.0)
    for name in EXEMPT_TERMS:
        total = total + terms[name]
    # A non-finite total stays non-finite so that XYMixin.rewards ends the episode
    total = jnp.where(jnp.isfinite(total), jnp.clip(total, -CLIP_REWARDS, CLIP_REWARDS), total)
    total = jnp.where(task, total, 0.0)
    best = jnp.where(fresh[:, None], levels, jnp.maximum(state[BEST_KEY], levels))
    paid = jnp.where(fresh[:, None], now, state[PAID_KEY] | now)
    # A box pushed before the pick-up that rests again restarts the once terms at its new pose
    yaw_now = grasp_yaw(mat, axes)
    turned = jnp.abs(_fold_half_turn(yaw_now - rest[:, 2]))
    knocked = (rest_shift > KNOCK_SHIFT_M) | (turned > math.radians(KNOCK_TURN_DEG))
    knock_test = ~picked & ~placed & knocked & (speed < KNOCK_SPEED) & released & (jnp.abs(support_gap) <= KNOCK_FLOOR_M)
    steps = jnp.where(knock_test, state[KNOCK_KEY] + 1, 0)
    limit = max(1, int(round(KNOCK_REST_S / dt)))
    rearm = (steps == limit) & (state[REARMS_KEY] < KNOCK_REARM_MAX) & ~fresh
    new_rest = jnp.concatenate([box_pos[:, :2], (rest[:, 2] + _fold_half_turn(yaw_now - rest[:, 2]))[:, None]], axis=-1)
    out = {FRESH_KEY: jnp.zeros_like(fresh),
           BEST_KEY: jnp.where(rearm[:, None], levels, best).astype(jnp.float32),
           PAID_KEY: paid.at[:, 0].set(paid[:, 0] & ~rearm),
           REST_KEY: jnp.where(rearm[:, None], new_rest, rest).astype(jnp.float32),
           HELD_KEY: held.astype(jnp.float32), PLACE_PAY_KEY: place_pay.astype(jnp.float32),
           KNOCK_KEY: jnp.where(rearm, 0, steps).astype(jnp.int32),
           REARMS_KEY: (state[REARMS_KEY] + rearm.astype(jnp.int32)).astype(jnp.int32)}
    return total, terms, out
