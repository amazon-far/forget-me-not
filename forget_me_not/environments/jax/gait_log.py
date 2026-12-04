from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

CONTACT_M = 0.02
FLIGHT_M = 0.03
WALKING_TOLD_M_S = 0.1  # walking above this command speed
SETTLE_S = 1.0  # s, skipped at the episode start
LEGS = ("out", "home")
METRICS = ("share", "speed", "told", "track_err", "flight", "double_support", "swing_height", "ar_legs", "ar_arms", "tilt",
           "arm_dev")
SIM_TO_REAL_METRICS = ("pitch", "torso_pitch", "airborne", "edge_margin", "edge_lt3", "edge_lt5", "edge_off", "torso_tilt", "torso_roll")
FEET_METRICS = ("foot_yaw", "toe_out", "sole_roll", "sole_pitch", "toe_only", "heel_only", "flat", "flicker", "step_len_l",
                "step_len_r", "stance_time_l", "stance_time_r", "knee_lo_l", "knee_lo_r", "stretched")
FEET_BOX_METRICS = ("last2m_rate", "last2m_len", "before2m_rate", "before2m_len")
# Parts of an episode with their own logs. to_contact ends at the first contact with the box.
WINDOWS = ("first_platform", "last2m_box", "turn", "last2m_home", "to_contact")
NOBOX_WINDOWS = WINDOWS[:4]
ARENA_WINDOWS = ("to_contact",)
FEET_WIN_METRICS = tuple(f"win_{name}_{metric}" for name in WINDOWS for metric in ("rate", "len"))
WIN_STEP_METRICS = ("ar_arms", "ar_legs")
TO_CONTACT_METRICS = ("ar_arms", "ar_legs", "arm_dev", "flight", "double_support", "torso_tilt")


def window_step_metrics(name: str) -> Tuple[str, ...]:
    return TO_CONTACT_METRICS if name == "to_contact" else WIN_STEP_METRICS


WINDOW_M = 2.0  # m, the last part of the way to the goal
EDGE_LT = {"edge_lt3": 0.03, "edge_lt5": 0.05}
LEG_JOINT_KEYS = ("hip", "knee", "ankle")
ARM_JOINT_KEYS = ("shoulder", "elbow", "wrist")


def joint_groups(dof_names: Sequence[str]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    legs = tuple(i for i, n in enumerate(dof_names) if any(k in str(n) for k in LEG_JOINT_KEYS))
    arms = tuple(i for i, n in enumerate(dof_names) if any(k in str(n) for k in ARM_JOINT_KEYS))
    return legs, arms


def leg_masks(phase: jax.Array, episode_steps: jax.Array, settle_steps: int, told_xy: jax.Array,
              picked: jax.Array | None = None, placed: jax.Array | None = None, reach: jax.Array | None = None,
              reach_radius: float = 0.0) -> Tuple[jax.Array, jax.Array]:
    """Return (out, home): the environments on the way out and on the way back."""
    told = jnp.sqrt(jnp.sum(told_xy[:, :2] * told_xy[:, :2], axis=-1))
    walking = (told > WALKING_TOLD_M_S) & (episode_steps >= settle_steps)
    out = walking & (phase == 0)
    home = walking & (phase == 2)
    if picked is not None:
        out = out & ~picked
        if reach is not None:
            out = out & (reach > reach_radius)
        home = home & picked
        if placed is not None:
            home = home & ~placed
    return out, home


def yaw_of_wxyz(quat: jax.Array) -> jax.Array:
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def tilt_deg(quat: jax.Array) -> jax.Array:
    x, y = quat[:, 1], quat[:, 2]
    return jnp.degrees(jnp.arccos(jnp.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))


def step_quantities(lin_vel_world: jax.Array, root_quat_wxyz: jax.Array, told_xy: jax.Array, feet_z: jax.Array,
                    feet_over: jax.Array, actions: jax.Array, prev_actions: jax.Array, legs: Sequence[int], arms: Sequence[int],
                    arm_pos: jax.Array | None = None, walk_arm_pose: np.ndarray | None = None,
                    torso_quat_wxyz: jax.Array | None = None, foot: Dict[str, jax.Array] | None = None) -> Dict[str, jax.Array]:
    """Return the gait values of one time step as a dict of [N] arrays, with weights w_<metric>."""
    from forget_me_not.environments.jax import foothold as foothold_module

    vx, vy = lin_vel_world[:, 0], lin_vel_world[:, 1]
    yaw = yaw_of_wxyz(root_quat_wxyz)
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    ex = c * vx + s * vy - told_xy[:, 0]
    ey = -s * vx + c * vy - told_xy[:, 1]
    contact = feet_over <= CONTACT_M
    single = contact[:, 0] != contact[:, 1]
    lift = jnp.where(contact[:, 0], feet_z[:, 1] - feet_z[:, 0], feet_z[:, 0] - feet_z[:, 1])
    change = actions - prev_actions
    li, ai = jnp.asarray(tuple(legs), dtype=jnp.int32), jnp.asarray(tuple(arms), dtype=jnp.int32)
    out = {
        "speed": jnp.sqrt(vx * vx + vy * vy),
        "told": jnp.sqrt(told_xy[:, 0] * told_xy[:, 0] + told_xy[:, 1] * told_xy[:, 1]),
        "track_err": jnp.sqrt(ex * ex + ey * ey),
        "flight": jnp.all(feet_over > FLIGHT_M, axis=-1).astype(jnp.float32),
        "double_support": jnp.all(contact, axis=-1).astype(jnp.float32),
        "swing_height": jnp.where(single, lift, 0.0),
        "single": single.astype(jnp.float32),
        "ar_legs": jnp.sum(jnp.square(change[:, li]), axis=-1),
        "ar_arms": jnp.sum(jnp.square(change[:, ai]), axis=-1),
        "tilt": tilt_deg(root_quat_wxyz),
    }
    if arm_pos is not None and walk_arm_pose is not None:
        out["arm_dev"] = jnp.sum(jnp.square(arm_pos - jnp.asarray(walk_arm_pose, dtype=arm_pos.dtype)[None]), axis=-1)
    if torso_quat_wxyz is not None:
        out["pitch"] = jnp.degrees(foothold_module.signed_pitch(root_quat_wxyz))
        out["torso_pitch"] = jnp.degrees(foothold_module.signed_pitch(torso_quat_wxyz))
        out["torso_tilt"] = jnp.degrees(foothold_module.tilt(torso_quat_wxyz))
        # The absolute roll, so that leans to the left and to the right do not cancel in the mean
        out["torso_roll"] = jnp.abs(jnp.degrees(foothold_module.signed_roll(torso_quat_wxyz)))
    if foot is not None:
        on = foot["contact"].astype(jnp.float32)
        n_on = jnp.sum(on, axis=-1)
        out["airborne"] = (n_on == 0.0).astype(jnp.float32)
        per_foot = {"edge_margin": foot["margin"], "edge_off": (foot["off"] > 0.0).astype(jnp.float32),
                    **{name: (foot["margin"] < bound).astype(jnp.float32) for name, bound in EDGE_LT.items()}}
        for name, value in per_foot.items():
            out[name] = jnp.sum(on * value, axis=-1) / jnp.maximum(n_on, 1.0)
            out[f"w_{name}"] = n_on
    return out


def leg_terms(masks: Dict[str, jax.Array], quantities: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
    """Return gait_<metric>_<part>, the mean of each metric over each part of the round trip."""
    terms = {}
    for leg, mask in masks.items():
        m = mask.astype(jnp.float32)
        count = jnp.sum(m)
        terms[f"gait_share_{leg}"] = jnp.mean(m)
        for name in (*METRICS[1:], *SIM_TO_REAL_METRICS, *FEET_METRICS, *FEET_BOX_METRICS):
            if name not in quantities:
                continue
            if name == "swing_height":
                weight = m * quantities["single"]
            elif f"w_{name}" in quantities:
                weight = m * quantities[f"w_{name}"]
            else:
                weight = m
            terms[f"gait_{name}_{leg}"] = jnp.sum(weight * quantities[name]) / jnp.maximum(jnp.sum(weight) if weight is not m
                                                                                           else count, 1.0)
    return terms


def window_masks(out: jax.Array, home: jax.Array, phase: jax.Array, episode_steps: jax.Array, settle_steps: int,
                 picked: jax.Array | None, placed: jax.Array | None, turned: jax.Array | None, dist: jax.Array, root_x: jax.Array,
                 home_edge_x: float, touched: jax.Array | None = None, final_leg: jax.Array | None = None) -> Dict[str, jax.Array]:
    """Return {window: [N] bool}: the environments in each of WINDOWS at this time step."""
    settled = episode_steps >= settle_steps
    near = dist <= WINDOW_M
    if picked is None:
        return {"first_platform": out & (root_x <= home_edge_x), "last2m_box": out & near, "turn": (phase == 1) & settled,
                "last2m_home": home & near}
    carrying = picked & ~placed
    if turned is None:
        turning = jnp.zeros_like(out)
        after_turn = jnp.ones_like(out)
    else:
        turning = (phase == 2) & ~turned & carrying & settled
        after_turn = turned
    to_contact = ((phase == 0) | (phase == 1)) & ~picked & settled & near
    if touched is not None:
        to_contact = to_contact & ~touched
    if final_leg is not None:
        to_contact = to_contact & final_leg
    return {"first_platform": out & (root_x <= home_edge_x), "last2m_box": out & near, "turn": turning,
            "last2m_home": home & after_turn & near, "to_contact": to_contact}


def window_terms(quantities: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
    terms = {}
    for name in FEET_WIN_METRICS:
        if name not in quantities:
            continue
        weight = quantities[f"w_{name}"]
        terms[f"gait_{name}"] = jnp.sum(weight * quantities[name]) / jnp.maximum(jnp.sum(weight), 1.0)
    return terms


def window_step_terms(masks: Dict[str, jax.Array], quantities: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
    terms = {}
    for name, mask in masks.items():
        m = mask.astype(jnp.float32)
        count = jnp.maximum(jnp.sum(m), 1.0)
        if name == "to_contact":
            terms[f"gait_win_{name}_share"] = jnp.mean(m)
        for metric in window_step_metrics(name):
            if metric in quantities:
                terms[f"gait_win_{name}_{metric}"] = jnp.sum(m * quantities[metric]) / count
    return terms


def settle_steps(dt: float) -> int:
    return int(math.ceil(SETTLE_S / float(dt)))


# Share of environments with a clamped reward sum in each part of the round trip
CLAMP_PREFIX = "reward_clamped_share_"
CLAMP_PARTS_ALL = ("p0", "p1", "p2")
CLAMP_PARTS_BOX = ("out", "approach", "carry", "after")
CLAMP_PARTS_NOBOX = ("out", "home")
CLAMP_LOG_KEYS_ALL = tuple(CLAMP_PREFIX + part for part in CLAMP_PARTS_ALL)
CLAMP_LOG_KEYS_BOX = tuple(CLAMP_PREFIX + part for part in CLAMP_PARTS_BOX)
CLAMP_LOG_KEYS_NOBOX = tuple(CLAMP_PREFIX + part for part in CLAMP_PARTS_NOBOX)
CLAMP_STATE_KEYS = tuple(dict.fromkeys((*CLAMP_LOG_KEYS_ALL, *CLAMP_LOG_KEYS_BOX, *CLAMP_LOG_KEYS_NOBOX)))


def clamp_log_keys(box: bool) -> Tuple[str, ...]:
    return (*CLAMP_LOG_KEYS_ALL, *(CLAMP_LOG_KEYS_BOX if box else CLAMP_LOG_KEYS_NOBOX))


def clamp_masks(phase: jax.Array, picked: jax.Array | None = None, placed: jax.Array | None = None, reach: jax.Array | None = None,
                reach_radius: float = 0.0) -> Dict[str, jax.Array]:
    masks = {"p0": phase == 0, "p1": phase == 1, "p2": phase == 2}
    if picked is not None:
        before = (phase == 0) & ~picked
        masks["out"] = before & (reach > reach_radius)
        masks["approach"] = before & (reach <= reach_radius)
        masks["carry"] = picked & ~placed
        masks["after"] = placed
    else:
        masks["out"] = phase == 0
        masks["home"] = phase == 2
    return masks


def clamp_shares(clamped: jax.Array, masks: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
    c = clamped.astype(jnp.float32)
    out = {}
    for part, mask in masks.items():
        m = mask.astype(jnp.float32)
        count = jnp.sum(m)
        out[CLAMP_PREFIX + part] = jnp.where(count > 0.0, jnp.sum(m * c) / jnp.maximum(count, 1.0), 0.0).astype(jnp.float32)
    return out


ACC_PREFIX = "acc_"
ACC_STATE_PREFIX = "curriculum_log_" + ACC_PREFIX
CLAMP_AMOUNT_KEY = ACC_STATE_PREFIX + "clamped_amount"
CLAMP_POST_KEY = ACC_STATE_PREFIX + "clamped_post"
POST_KEY = ACC_STATE_PREFIX + "post"  # share of environments with a foot on a stone


def clamp_amount_state(post: bool) -> Dict[str, jax.Array]:
    return {CLAMP_AMOUNT_KEY: jnp.zeros(()), **({CLAMP_POST_KEY: jnp.zeros(())} if post else {})}


def clamp_amount_logs(clamped: jax.Array, amount: jax.Array, post: jax.Array | None = None) -> Dict[str, jax.Array]:
    out = {CLAMP_AMOUNT_KEY: jnp.mean(amount).astype(jnp.float32)}
    if post is not None:
        out[CLAMP_POST_KEY] = jnp.mean((clamped & post).astype(jnp.float32))
    return out


def clamp_amount_shares(values: Dict[str, float]) -> Dict[str, float] | None:
    share, amount = values.get("Env/clamped_share"), values.get("Env/" + CLAMP_AMOUNT_KEY[len("curriculum_log_"):])
    if share is None or amount is None:
        return None
    share, amount = float(share), float(amount)
    out = {"reward_clamped_share": share, "reward_clamped_mean": amount}
    if share > 0.0:
        out["reward_clamped_mean_when"] = amount / share
    post = values.get("Env/" + POST_KEY[len("curriculum_log_"):])
    clamped_post = values.get("Env/" + CLAMP_POST_KEY[len("curriculum_log_"):])
    if post is not None and clamped_post is not None and float(post) > 0.0:
        out["reward_clamped_share_post"] = float(clamped_post) / float(post)
    return out
