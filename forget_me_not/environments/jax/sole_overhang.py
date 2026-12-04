from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax import foothold as foothold_module
from forget_me_not.environments.jax import gait_log as gait_log_module

OVERHANG_PARAM = "overhang"
TERM_NAME = "sim_to_real_overhang"
TERMINATION_NAME = "sole_overhang"

OVERHANG_KEY = "oh_overhang"
ON_STONE_KEY = "oh_on_stone"
STEPS_KEY = "oh_steps"
STANCE_MAX_KEY = "oh_stance_max"
STANCE_STONE_KEY = "oh_stance_stone"
CONTACT_KEY = "oh_contact"
ENDED_N_KEY = "oh_ended_n"
ENDED_SUM_KEY = "oh_ended_sum"
ENDED_BIG_KEY = "oh_ended_big"
KEYS = (OVERHANG_KEY, ON_STONE_KEY, STEPS_KEY, STANCE_MAX_KEY, STANCE_STONE_KEY, CONTACT_KEY, ENDED_N_KEY, ENDED_SUM_KEY, ENDED_BIG_KEY)

MARGIN_CAP_M = 1.0  # m, margin of a foot that is on no stone
CLOSE_M = 0.02
STANCE_MIN_KEY = "curriculum_log_oh_stance_min"
# Log suffix to the command phase at the lift-off, None takes every stance
LEGS = {"": None, "_out": 0, "_home": 2}
EDGE_STATS = ("n", "margin", "close", "over")


def edge_acc_key(stat: str, leg: str = "") -> str:
    return f"{gait_log_module.ACC_STATE_PREFIX}edge_{stat}{leg}"


EDGE_ACC_KEYS = tuple(edge_acc_key(stat, leg) for leg in LEGS for stat in EDGE_STATS)
PENALTY_LOGS = {TERM_NAME: "overhang_penalty_mean", "sim_to_real_edge": "edge_penalty_mean", "sim_to_real_side_margin": "side_margin_penalty_mean"}


def penalty_acc_key(term: str) -> str:
    return f"{gait_log_module.ACC_STATE_PREFIX}pen_{term}"


LOG_STATE_KEYS = (STANCE_MIN_KEY, *EDGE_ACC_KEYS, gait_log_module.POST_KEY, *(penalty_acc_key(t) for t in PENALTY_LOGS))


@dataclasses.dataclass(frozen=True)
class OverhangParams:
    pad: float = 0.005  # m, added at the toe and the heel
    stone_max_side: float = 0.75  # m, larger boxes are no stones
    log_threshold: float = 0.02  # m

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "OverhangParams":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"overhang: unknown params {sorted(unknown)}")
        out = cls(**{k: float(v) for k, v in params.items()})
        if out.pad < 0.0 or out.stone_max_side <= 0.0 or out.log_threshold <= 0.0:
            raise ValueError(f"overhang: pad >= 0, stone_max_side > 0 and log_threshold > 0: {out}")
        return out


def spec_from_config(config: Any) -> OverhangParams | None:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    params = (term.params or {}) if term is not None else {}
    if OVERHANG_PARAM not in params:
        return None
    return OverhangParams.from_params(dict(params[OVERHANG_PARAM] or {}))


def outline(pad: float) -> np.ndarray:
    """Return the sole outline with the toe and heel points moved out by pad. Shape [8, 3]."""
    points = np.array(foothold_module.SOLE_OUTLINE, dtype=np.float32)
    toe, heel = points[:, 0] > 0.1, points[:, 0] < 0.0
    points[toe, 0] += pad
    points[heel, 0] -= pad
    return points


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {OVERHANG_KEY: jnp.zeros((n, 2)), ON_STONE_KEY: jnp.zeros((n, 2), dtype=bool), STEPS_KEY: jnp.zeros((n,), dtype=jnp.int32),
            STANCE_MAX_KEY: jnp.zeros((n, 2)), STANCE_STONE_KEY: jnp.zeros((n, 2), dtype=bool), CONTACT_KEY: jnp.ones((n, 2), dtype=bool),
            ENDED_N_KEY: jnp.zeros((n,)), ENDED_SUM_KEY: jnp.zeros((n,)), ENDED_BIG_KEY: jnp.zeros((n,))}


def reset_state(num_envs: int) -> Dict[str, jax.Array]:
    return initial_state(num_envs)


def initial_log_state(num_envs: int, penalty_terms: Tuple[str, ...] = ()) -> Dict[str, jax.Array]:
    return {STANCE_MIN_KEY: jnp.full((num_envs, 2), MARGIN_CAP_M, dtype=jnp.float32), **{key: jnp.zeros(()) for key in EDGE_ACC_KEYS},
            gait_log_module.POST_KEY: jnp.zeros(()), **{penalty_acc_key(t): jnp.zeros(()) for t in penalty_terms}}


def reset_log_state(num_envs: int) -> Dict[str, jax.Array]:
    return {STANCE_MIN_KEY: jnp.full((num_envs, 2), MARGIN_CAP_M, dtype=jnp.float32)}


def measure(p: OverhangParams, box_pos: jax.Array, box_half: jax.Array, box_cos: jax.Array, box_sin: jax.Array, feet_pos: jax.Array,
            feet_quat_wxyz: jax.Array, with_margin: bool = False, grow: Tuple[jax.Array, jax.Array, jax.Array] | None = None
            ) -> Dict[str, jax.Array]:
    """Return the overhang (m), on_stone and contact of each foot, all [N, 2]."""
    from forget_me_not.environments.jax.arena import query_height_oriented

    sole9 = foothold_module.sole_points(feet_pos, feet_quat_wxyz)
    h9 = query_height_oriented(box_pos, box_half, box_cos, box_sin, sole9[..., :2])
    h9 = jnp.where(jnp.isfinite(h9), h9, foothold_module.NO_GROUND_M)
    contact = jnp.min(sole9[..., 2] - h9, axis=-1) <= foothold_module.CONTACT_M
    top = jnp.max(h9, axis=-1)

    local = jnp.asarray(outline(p.pad))
    q = feet_quat_wxyz[:, :, None, :]
    v = jnp.broadcast_to(local[None, None], feet_pos.shape[:2] + local.shape)
    points = feet_pos[:, :, None, :] + foothold_module.rotate_wxyz(q, v)
    btop = box_pos[..., 2] + box_half[..., 2]
    surface = btop[:, None, :] >= top[..., None] - foothold_module.SUPPORT_TOL_M  # [N, 2, B]

    def in_box_frame(xy: jax.Array) -> Tuple[jax.Array, jax.Array]:
        # xy: [N, 2, K, 2], returns |x| and |y| in each box's frame, [N, 2, K, B]
        cx, cy = box_pos[:, None, None, :, 0], box_pos[:, None, None, :, 1]
        c, s_ = box_cos[:, None, None, :], box_sin[:, None, None, :]
        dx, dy = xy[..., 0:1] - cx, xy[..., 1:2] - cy
        return jnp.abs(c * dx + s_ * dy), jnp.abs(c * dy - s_ * dx)

    hx, hy = box_half[:, None, None, :, 0], box_half[:, None, None, :, 1]
    ax, ay = in_box_frame(points[..., :2])
    gap_raw = jnp.sqrt(jnp.square(jnp.maximum(ax - hx, 0.0)) + jnp.square(jnp.maximum(ay - hy, 0.0)))
    gap = jnp.where(surface[:, :, None, :], gap_raw, jnp.inf)
    overhang = jnp.max(jnp.min(gap, axis=-1), axis=-1)
    overhang = jnp.where(jnp.isfinite(overhang), overhang, 0.0)

    # A foot is on a stone when the box under the sole's centre is small or the centre is over a gap
    cx_, cy_ = in_box_frame(sole9[:, :, 8:9, :2])
    under = (cx_ <= hx) & (cy_ <= hy) & surface[:, :, None, :]
    side = 2.0 * jnp.minimum(hx, hy)
    smallest = jnp.min(jnp.where(under, side, jnp.inf), axis=(-1, -2))
    stone = ~jnp.isfinite(smallest) | (smallest < p.stone_max_side)
    on_stone = contact & stone
    out = {"overhang": jnp.where(on_stone, overhang, 0.0).astype(jnp.float32), "on_stone": on_stone, "contact": contact}
    if grow is not None:
        # Overhang with each foot's stance box grown by grow_x and grow_y (m)
        g_box, g_x, g_y = grow
        hot = (jnp.arange(box_half.shape[1])[None, None, :] == g_box[..., None]).astype(box_half.dtype)
        hx_g = hx + (hot * g_x[..., None])[:, :, None, :]
        hy_g = hy + (hot * g_y[..., None])[:, :, None, :]
        gap_g = jnp.sqrt(jnp.square(jnp.maximum(ax - hx_g, 0.0)) + jnp.square(jnp.maximum(ay - hy_g, 0.0)))
        gap_g = jnp.where(surface[:, :, None, :], gap_g, jnp.inf)
        rel = jnp.max(jnp.min(gap_g, axis=-1), axis=-1)
        rel = jnp.where(jnp.isfinite(rel), rel, 0.0)
        out["overhang_rel"] = jnp.where(on_stone, rel, 0.0).astype(jnp.float32)
    if with_margin:
        # The margin is positive inside the stone and is minus the overhang outside
        inside = jnp.maximum(jnp.minimum(hx - ax, hy - ay), 0.0)
        signed = jnp.where(surface[:, :, None, :], jnp.where(gap_raw > 0.0, -gap_raw, inside), -jnp.inf)
        margin = jnp.min(jnp.max(signed, axis=-1), axis=-1)
        margin = jnp.where(jnp.isfinite(margin), margin, MARGIN_CAP_M)
        out["margin"] = jnp.where(on_stone, margin, MARGIN_CAP_M).astype(jnp.float32)
    return out


def update(p: OverhangParams, state: Mapping[str, jax.Array], measured: Mapping[str, jax.Array], contact: jax.Array,
           max_overhang: float | None, phase: jax.Array | None = None) -> Dict[str, jax.Array]:
    overhang, on_stone = measured["overhang"], measured["on_stone"]
    prev = state[CONTACT_KEY]
    ended = prev & ~contact & state[STANCE_STONE_KEY]
    stance_max = state[STANCE_MAX_KEY]
    ended_n = jnp.sum(ended.astype(jnp.float32), axis=-1)
    ended_sum = jnp.sum(jnp.where(ended, stance_max, 0.0), axis=-1)
    ended_big = jnp.sum((ended & (stance_max > p.log_threshold)).astype(jnp.float32), axis=-1)
    running = contact & prev
    new_max = jnp.where(running, jnp.maximum(stance_max, overhang), overhang)
    new_stone = jnp.where(running, state[STANCE_STONE_KEY] | on_stone, on_stone)
    if max_overhang is None:
        steps = jnp.zeros_like(state[STEPS_KEY])
    else:
        over = jnp.any(on_stone & (overhang > float(max_overhang)), axis=-1)
        steps = jnp.where(over, state[STEPS_KEY] + 1, 0).astype(jnp.int32)
    out = {OVERHANG_KEY: overhang, ON_STONE_KEY: on_stone, STEPS_KEY: steps, STANCE_MAX_KEY: jnp.where(contact, new_max, 0.0),
           STANCE_STONE_KEY: contact & new_stone, CONTACT_KEY: contact, ENDED_N_KEY: ended_n, ENDED_SUM_KEY: ended_sum,
           ENDED_BIG_KEY: ended_big}
    if STANCE_MIN_KEY in state and "margin" in measured:
        margin = jnp.where(on_stone, measured["margin"], MARGIN_CAP_M)
        stance_min = state[STANCE_MIN_KEY]
        out[STANCE_MIN_KEY] = jnp.where(contact, jnp.where(running, jnp.minimum(stance_min, margin), margin), MARGIN_CAP_M)

        def count(mask: jax.Array) -> jax.Array:
            return jnp.mean(jnp.sum(mask.astype(jnp.float32), axis=-1))

        for leg, leg_phase in LEGS.items():
            if leg_phase is None:
                e = ended
            elif phase is None:
                e = jnp.zeros_like(ended)
            else:
                e = ended & (phase == leg_phase)[:, None]
            out[edge_acc_key("n", leg)] = count(e)
            out[edge_acc_key("margin", leg)] = jnp.mean(jnp.sum(jnp.where(e, stance_min, 0.0), axis=-1))
            out[edge_acc_key("close", leg)] = count(e & (stance_min < CLOSE_M))
            out[edge_acc_key("over", leg)] = count(e & (stance_min < 0.0))
    return out


def penalty_logs(state: Mapping[str, jax.Array], raw: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    post = jnp.any(state[ON_STONE_KEY], axis=-1)
    out = {gait_log_module.POST_KEY: jnp.mean(post.astype(jnp.float32))}
    for term in PENALTY_LOGS:
        if penalty_acc_key(term) in state:
            out[penalty_acc_key(term)] = jnp.mean(jnp.where(post, raw[term], 0.0)).astype(jnp.float32)
    return out


def sim_to_real_overhang(task: Any, internal_state: Mapping[str, Any], margin: float = 0.02, post_room: bool = False) -> jax.Array:
    """Return the overhang of the feet on stones in units of margin, capped at 2 each. Shape [N]."""
    if OVERHANG_KEY not in internal_state:
        raise ValueError(f"{TERM_NAME} needs the overhang state (the locomotion command's params '{OVERHANG_PARAM}')")
    measured = internal_state[OVERHANG_KEY]
    if post_room:
        from forget_me_not.environments.jax import post_room as post_room_module  # noqa: PLC0415

        measured = post_room_module.overhang(internal_state)
    value = jnp.clip(measured / float(margin), 0.0, 2.0)
    return jnp.sum(jnp.where(internal_state[ON_STONE_KEY], value, 0.0), axis=-1)


REWARD_TERMS = {TERM_NAME: sim_to_real_overhang}


def log_terms(p: OverhangParams, state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    on = state[ON_STONE_KEY]
    count = jnp.maximum(jnp.sum(on.astype(jnp.float32)), 1.0)
    overhang = state[OVERHANG_KEY]
    return {"overhang_mean": jnp.sum(jnp.where(on, overhang, 0.0)) / count,
            "overhang_big": jnp.sum((on & (overhang > p.log_threshold)).astype(jnp.float32)) / count,
            "overhang_stance_n": jnp.mean(state[ENDED_N_KEY]), "overhang_stance_sum": jnp.mean(state[ENDED_SUM_KEY]),
            "overhang_stance_big": jnp.mean(state[ENDED_BIG_KEY])}


def overhang_shares(values: Mapping[str, float]) -> Dict[str, float] | None:
    n = values.get("Env/overhang_stance_n")
    if n is None or float(n) <= 0.0:
        return None
    return {"overhang_stance_m": float(values["Env/overhang_stance_sum"]) / float(n),
            "overhang_stance_share": float(values["Env/overhang_stance_big"]) / float(n)}


def edge_shares(values: Mapping[str, float]) -> Dict[str, float] | None:
    def read(key: str) -> float | None:
        value = values.get("Env/" + key[len("curriculum_log_"):])
        return None if value is None else float(value)

    out: Dict[str, float] = {}
    for leg in LEGS:
        n = read(edge_acc_key("n", leg))
        if n is None or n <= 0.0:
            continue
        out[f"edge_margin_stance_mean{leg}"] = read(edge_acc_key("margin", leg)) / n
        out[f"edge_close_share{leg}"] = read(edge_acc_key("close", leg)) / n
        out[f"edge_over_share{leg}"] = read(edge_acc_key("over", leg)) / n
    post = read(gait_log_module.POST_KEY)
    if post is not None and post > 0.0:
        for term, name in PENALTY_LOGS.items():
            value = read(penalty_acc_key(term))
            if value is not None:
                out[name] = value / post
    return out or None
