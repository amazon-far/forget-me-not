"""Box helpers for tracking: unusable start frames, set-down check and contact curriculum."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax.tracking import rotations

FULL_TABLE = "g1/g1_29dof_box_colliders.json"
P1_TABLE = "g1/g1_29dof_box_colliders_p1.json"
# Colliders of the forearms and the chest, left out of the soft and stage kinds
OLD_PARTS = ("left_elbow_box_contact", "left_wrist_roll_box_contact", "left_wrist_pitch_box_contact", "right_elbow_box_contact",
             "right_wrist_roll_box_contact", "right_wrist_pitch_box_contact", "torso_chest_box_contact")
# Switch-on order, a collider joins the first group whose key is in its name
SWITCH_GROUPS = (("arms", ("shoulder", "elbow", "wrist", "hand")), ("trunk", ("pelvis", "waist", "torso")), ("legs", ("hip", "knee", "ankle")))
# Offset of a parked collider in its link's frame (m)
PARK_OFFSET = (0.0, 0.0, -50.0)
CONTACT_KINDS = ("switch", "soft", "stage")

CONTACT_LEVEL_KEY = "box_contact_level"
CONTACT_STREAK_KEY = "box_contact_streak"
CONTACT_COEF_KEY = "box_contact_coef"  # running maximum of the level
CONTACT_STAGE_KEY = "box_contact_stage"  # [N] monotonic, stage kind only
CONTACT_KEYS = (CONTACT_LEVEL_KEY, CONTACT_STREAK_KEY, CONTACT_COEF_KEY, CONTACT_STAGE_KEY)
BOX_OK_KEY = "box_window_ok"
CONTACT_LOGS = ("box/contact_coef", "box/contact_level", "box/contact_full", "box/contact_on")
WINDOW_LOGS = ("bx/box_success_{}", "bx/box_fail_{}", "bx/try_s_{}")
OVERALL_LOGS = ("bx/put_down", "bx/pick_up", "bx/try_s")
DEPTH_METRICS = ("box/body_depth_cm", "box/body_in_box", "box/arm_depth_cm")
# A window is a put-down window when the reference's box rests this long at its end (s)
PUT_DOWN_S = 3.0
# Sphere depth in the box that counts for box/body_in_box (m)
BODY_IN_BOX_M = 0.02
# Episode count of the moving average of the window logs
WINDOW_EPISODES = 1000.0


def collider_table(name: str = FULL_TABLE) -> List[Dict[str, Any]]:
    path = resources.files("holosoma").joinpath("data", "robots", name)
    return list(json.loads(path.read_text())["colliders"])


def is_body_part(name: str) -> bool:
    return any(key in name for key in ("hip", "knee", "ankle", "pelvis", "waist", "torso"))


def is_arm_part(name: str) -> bool:
    return any(key in name for key in ("shoulder", "elbow", "wrist")) and "hand" not in name


def _quat_matrix_wxyz(quat: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.asarray([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                       [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                       [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def collider_spheres(row: Mapping[str, Any]) -> List[Tuple[np.ndarray, float]]:
    """Return spheres that fill one collider, as (centre, radius) in its link's frame."""
    pos, rot = np.asarray(row["pos"], dtype=np.float64), _quat_matrix_wxyz(row["quat"])
    size = [float(v) for v in row["size"]]
    if row["type"] == "sphere":
        return [(pos, size[0])]
    if row["type"] == "capsule":
        radius, half = size[0], size[1]
        count = max(2, int(np.ceil(2.0 * half / radius)) + 1)
        return [(pos + rot[:, 2] * t, radius) for t in np.linspace(-half, half, count)]
    halves = np.asarray(size[:3])
    radius = float(halves.min())
    axes = []
    for k in range(3):
        span = halves[k] - radius
        count = max(1, int(np.ceil(span / radius)) + 1) if span > 1e-6 else 1
        axes.append(np.linspace(-span, span, count) if count > 1 else np.zeros(1))
    return [(pos + rot @ np.asarray([a, b, c]), radius) for a in axes[0] for b in axes[1] for c in axes[2]]


def sphere_table(mj_model: mujoco.MjModel, prefix: str) -> Dict[str, np.ndarray]:
    bodies, centres, radii, body, arm = [], [], [], [], []
    for row in collider_table(FULL_TABLE):
        name = str(row["name"])
        if not (is_body_part(name) or is_arm_part(name)):
            continue
        body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, prefix + str(row["body"]))
        if body_id == -1:
            raise ValueError(f"box body spheres: body {prefix + str(row['body'])} not in the model")
        for centre, radius in collider_spheres(row):
            bodies.append(body_id)
            centres.append(centre)
            radii.append(radius)
            body.append(is_body_part(name))
            arm.append(is_arm_part(name))
    return {"body_ids": np.asarray(bodies, dtype=np.int32), "centres": np.asarray(centres, dtype=np.float32),
            "radii": np.asarray(radii, dtype=np.float32), "is_body": np.asarray(body), "is_arm": np.asarray(arm)}


def sphere_penetration(centres_w: jax.Array, radii: jax.Array, box_pos: jax.Array, box_mat: jax.Array, half: jax.Array) -> jax.Array:
    """Return how deep each sphere reaches into the box (m, 0 outside). Shape [N, S]."""
    local = jnp.sum(box_mat[:, None, :, :] * (centres_w - box_pos[:, None, :])[..., :, None], axis=-2)  # R^T (p - c)
    outside = jnp.maximum(jnp.abs(local) - half[:, None, :], 0.0)
    outside_dist = jnp.sqrt(jnp.sum(outside * outside, axis=-1))
    inside_axes = half[:, None, :] - jnp.abs(local)
    inside = jnp.all(inside_axes > 0.0, axis=-1)
    depth = jnp.where(inside, jnp.min(inside_axes, axis=-1), 0.0)
    return jnp.maximum(radii[None, :] - outside_dist, 0.0) + depth


def sphere_centres(data: Any, table: Dict[str, Any]) -> jax.Array:
    ids = jnp.asarray(table["body_ids"])
    pos = data.xpos[:, ids]
    mat = data.xmat[:, ids].reshape(pos.shape[0], ids.shape[0], 3, 3)
    local = jnp.asarray(table["centres"])
    return pos + jnp.sum(mat * local[None, :, None, :], axis=-1)


def reference_box(env: Any) -> Dict[str, np.ndarray]:
    """Return the box that a reset places at every reference frame: height, tilt, hold flags."""
    from forget_me_not.environments.jax.tracking import box as box_module
    from forget_me_not.environments.jax.tracking import fk_frames as fk_frames_module

    library = env.library
    compact = fk_frames_module.is_fk(library.frames)
    if getattr(env, "chain_cfg", None) is not None and getattr(env, "_bx_reference_box", None) is not None:
        return env._bx_reference_box
    if compact and getattr(env, "_bx_reference_box", None) is not None:
        return env._bx_reference_box
    frame_clip = np.asarray(library.frame_clip)
    half = np.asarray(env.clip_half, dtype=np.float64)[frame_clip]
    pos = np.asarray(env.box_frames.pos, dtype=np.float64)
    quat = np.asarray(env.box_frames.quat, dtype=np.float64)  # xyzw
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    mat = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                    np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                    np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
    up = int(env.box.axes[2])
    tilt = np.arccos(np.clip(mat[:, 2, up], -1.0, 1.0))
    low = pos[:, 2] - np.sum(np.abs(mat[:, 2, :]) * half, axis=-1)
    if env.box.seat_reset:
        low = np.maximum(low, box_module.FLOOR_Z)
    holding = np.max(np.asarray(env.box_frames.contact), axis=-1) > 0.5
    picked = holding & (pos[:, 2] - half[np.arange(len(half)), up] > box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M)
    names = list(env.command_spec.body_names)
    if not compact:
        body_pos = np.asarray(library.frames.body_pos_w, dtype=np.float64)
        body_quat = np.asarray(library.frames.body_quat_w, dtype=np.float64)  # xyzw
    pads = []
    for side, sign in (("left", -1.0), ("right", 1.0)):
        k = names.index(f"{side}_wrist_yaw_link")
        if compact:
            q = library.frames.body_column("body_quat_w", k).astype(np.float64)
            wrist = library.frames.body_column("body_pos_w", k).astype(np.float64)
        else:
            q, wrist = body_quat[:, k], body_pos[:, k]
        qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        rot = np.stack([np.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)], -1),
                        np.stack([2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)], -1),
                        np.stack([2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)], -1)], -2)
        offset = np.asarray([env.palm_offset[0], sign * env.palm_offset[1], env.palm_offset[2]])
        pads.append(wrist + rot @ offset)
    palm_mid = 0.5 * (pads[0] + pads[1])
    target = pos[np.asarray(env.target_frame)[frame_clip]]
    noise = env.command_spec.noise
    tilt_margin = float(np.hypot(noise.root_rot[0], noise.root_rot[1]))
    out = {"low": low, "tilt": tilt, "holding": holding, "picked": picked, "up": low > box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M,
           "palm_dist": np.linalg.norm(pos - palm_mid, axis=-1), "planar_target": np.linalg.norm((pos - target)[:, :2], axis=-1),
           "tilt_margin": np.where(holding, tilt_margin, 0.0)}
    if compact:
        env._bx_reference_box = out
    return out


def reference_drop(ref: Dict[str, np.ndarray]) -> np.ndarray:
    """Return True at the reference frames where the box that a reset places counts as dropped."""
    from forget_me_not.environments.jax.tracking import box as box_module

    on_floor_elsewhere = (ref["low"] <= box_module.FLOOR_Z + box_module.DROP_FLOOR_M) & (ref["planar_target"] > box_module.PLACE_RADIUS_M)
    far = ref["palm_dist"] > box_module.DROP_CENTRE_M
    tipped = ref["tilt"] > box_module.DROP_TILT_RAD - ref["tilt_margin"]
    return ref["picked"] & (on_floor_elsewhere | far | tipped)


def drop_dead_starts(env: Any, dead: np.ndarray, label: str) -> Dict[str, Any]:
    """Remove the frames in dead [T] from the allowed episode starts. Return a report per clip."""
    import dataclasses

    from loguru import logger

    if getattr(env.command_spec, "start_draw", "cdf") == "two_stage":
        raise ValueError("box dead_starts remove single frames from the allowed starts: not with tracker.start_draw two_stage")
    allowed = np.asarray(env.library.start_allowed, dtype=bool)
    keep = allowed & ~np.asarray(dead, dtype=bool)
    frame_clip = np.asarray(env.library.frame_clip)
    names = [str(n) for n in env.library.clip_names]
    report = {"label": label, "allowed_before": int(allowed.sum()), "dead_allowed": int((allowed & dead).sum()), "clips": {}}
    for k, name in enumerate(names):
        mine = frame_clip == k
        report["clips"][name] = {"allowed": int(allowed[mine].sum()), "dead": int((allowed & dead & mine).sum()), "kept": int(keep[mine].sum())}
        if allowed[mine].any() and not keep[mine].any():
            logger.warning(f"box dead_starts ({label}): clip {name} keeps no start (all {int(allowed[mine].sum())} allowed frames are dead)")
    env.library = dataclasses.replace(env.library, start_allowed=keep)
    env.command_spec = dataclasses.replace(env.command_spec, library=env.library)
    logger.info(f"box dead_starts ({label}): {report['dead_allowed']} of {report['allowed_before']} allowed start frames removed")
    return report


def set_down_mask(down: np.ndarray, held_up: np.ndarray, clip_start: Sequence[int], clip_end: Sequence[int], lead: int) -> np.ndarray:
    """Mark each clip from lead frames before the box's last touch-down to its end. Shape [T]."""
    down, held_up = np.asarray(down, dtype=bool), np.asarray(held_up, dtype=bool)
    out = np.zeros(len(down), dtype=bool)
    for start, end in zip(clip_start, clip_end):
        start, end = int(start), int(end)
        first = end
        while first > start and down[first - 1]:
            first -= 1
        # Skip a clip that ends with the box up or has it down all along
        if first >= end or first == start:
            continue
        if not held_up[start:first].any():
            continue
        out[max(start, first - int(lead)):end] = True
    return out


def set_down_frames(env: Any, lead_s: float) -> np.ndarray:
    from forget_me_not.environments.jax.tracking import box as box_module

    ref = reference_box(env)
    down = ref["low"] <= box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M
    lead = int(round(float(lead_s) * float(env.library.fps)))
    return set_down_mask(down, ref["up"] & ref["holding"], np.asarray(env.library.clip_start), np.asarray(env.library.clip_end), lead)


def set_down_ok(view: Any, sd_frames: jax.Array, time: jax.Array, radius: float, low: jax.Array, tilt: jax.Array) -> jax.Array:
    from forget_me_not.environments.jax.tracking import box as box_module

    near_target = rotations.norm((view.box_pos - view.target_pos)[:, :2]) <= radius
    near_reference = rotations.norm((view.box_pos - view.ref_box_pos)[:, :2]) <= radius
    return (sd_frames[time] & (low <= box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M) & (tilt <= box_module.DROP_TILT_RAD)
            & (near_target | near_reference))


def contact_setup(env: Any) -> Dict[str, Any]:
    model = env.mj_model
    prefix = env.joint_prefix
    spec = env.box
    kind = spec.contact_curriculum
    if kind not in CONTACT_KINDS:
        raise ValueError(f"box.contact_curriculum must be one of {CONTACT_KINDS}, got {kind!r}")
    tables = [str(g) for g in env.grasp.robot_geoms if str(g).endswith(".json")]
    if FULL_TABLE not in tables:
        raise ValueError(f"box.contact_curriculum needs the full-body colliders ({FULL_TABLE}) in grasp_contacts.robot_geoms")
    if kind == "switch" and P1_TABLE not in tables:
        raise ValueError(f"box.contact_curriculum 'switch' starts on the corridor pick-up's contacts: grasp_contacts.robot_geoms needs {P1_TABLE}")
    if kind != "switch" and P1_TABLE in tables:
        raise ValueError(f"box.contact_curriculum {kind!r} works on the full-body collider model: no {P1_TABLE}")

    def ids(names: Sequence[str]) -> np.ndarray:
        out = []
        for name in names:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, prefix + name)
            if gid == -1:
                raise ValueError(f"box.contact_curriculum: collider {prefix + name} not in the model")
            out.append(gid)
        return np.asarray(out, dtype=np.int32)

    full = [str(row["name"]) for row in collider_table(FULL_TABLE)]
    out: Dict[str, Any] = {"kind": kind}
    if kind == "switch":
        groups = []
        for _, keys in SWITCH_GROUPS:
            groups.append([name for name in full if any(key in name for key in keys) and not any(name in g for g in groups)])
        assert sorted(sum(groups, [])) == sorted(full), groups
        out["group_ids"] = tuple(ids(g) for g in groups)
        out["p1_ids"] = ids([str(row["name"]) for row in collider_table(P1_TABLE)])
        moved = np.concatenate([*out["group_ids"], out["p1_ids"]])
        out["moved_ids"] = moved
        out["base_pos"] = np.asarray(model.geom_pos[moved], dtype=np.float32)
    else:
        staged = [name for name in full if name not in OLD_PARTS]
        assert len(staged) == 21, staged
        gid = ids(staged)
        out["staged_ids"] = gid
        out["base_size"] = np.asarray(model.geom_size[gid], dtype=np.float32)
        out["base_rbound"] = np.asarray(model.geom_rbound[gid], dtype=np.float32)
        out["base_solimp"] = np.asarray(model.geom_solimp[gid], dtype=np.float32)
        out["base_solref"] = np.asarray(model.geom_solref[gid], dtype=np.float32)
    return out


def contact_initial(num_envs: int, evaluating: bool) -> Dict[str, jax.Array]:
    one = 1.0 if evaluating else 0.0
    return {CONTACT_LEVEL_KEY: jnp.full((num_envs,), one), CONTACT_STREAK_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
            CONTACT_COEF_KEY: jnp.full((num_envs,), one), CONTACT_STAGE_KEY: jnp.full((num_envs,), one)}


def contact_update(spec: Any, state: Dict[str, jax.Array], done: jax.Array, success: jax.Array, failure: jax.Array,
                   evaluating: bool) -> Dict[str, jax.Array]:
    """Update the contact curriculum of the environments whose episode ended this step."""
    from forget_me_not.environments.jax.curriculum import _streak

    if evaluating:
        return dict(state)
    moved = done & (success | failure)
    streak = jnp.where(moved, _streak(state[CONTACT_STREAK_KEY], success, failure), state[CONTACT_STREAK_KEY]).astype(jnp.int32)
    level = jnp.where(moved, jnp.clip(state[CONTACT_LEVEL_KEY] + streak.astype(jnp.float32) * float(spec.contact_degree), 0.0, 1.0),
                      state[CONTACT_LEVEL_KEY])
    coef = jnp.maximum(state[CONTACT_COEF_KEY], level)
    stage = jnp.clip((coef - float(spec.contact_stage_start)) / max(float(spec.contact_stage_end) - float(spec.contact_stage_start), 1e-6), 0.0, 1.0)
    stage = jnp.maximum(state[CONTACT_STAGE_KEY], stage)
    return {CONTACT_LEVEL_KEY: level, CONTACT_STREAK_KEY: streak, CONTACT_COEF_KEY: coef, CONTACT_STAGE_KEY: stage}


def switch_active(coef: jax.Array, groups: int) -> jax.Array:
    thresholds = (jnp.arange(groups, dtype=jnp.float32) + 1.0) / float(groups)
    return coef[:, None] >= thresholds[None, :] - 1e-6


def softening(spec: Any, coef: jax.Array) -> jax.Array:
    return float(spec.contact_soft_initial) * jnp.clip(1.0 - coef / max(float(spec.contact_soft_end), 1e-6), 0.0, 1.0)


def stage_scale(spec: Any, stage: jax.Array) -> jax.Array:
    lo = float(spec.contact_stage_min_scale)
    return lo + (1.0 - lo) * stage


def _per_world(leaf: jax.Array, n: int) -> jax.Array:
    from forget_me_not.environments.jax import terrain as terrain_module

    return terrain_module._per_world(leaf, n)


def contact_write(spec: Any, setup: Dict[str, Any], mjx_model: Any, state: Dict[str, jax.Array], num_envs: int) -> Any:
    """Return the model with the box contacts of every environment set for its curriculum state."""
    coef = state[CONTACT_COEF_KEY]
    kind = setup["kind"]
    if kind == "switch":
        on = switch_active(coef, len(setup["group_ids"]))
        flags = [jnp.broadcast_to(on[:, k : k + 1], (num_envs, len(g))) for k, g in enumerate(setup["group_ids"])]
        # The first-stage colliders stay on until the last group switches on
        flags.append(jnp.broadcast_to(~on[:, -1:], (num_envs, len(setup["p1_ids"]))))
        active = jnp.concatenate(flags, axis=1)  # [N, M] in moved_ids order
        base = jnp.asarray(setup["base_pos"])[None]
        pos = jnp.where(active[..., None], base, base + jnp.asarray(PARK_OFFSET, dtype=jnp.float32))
        geom_pos = _per_world(mjx_model.geom_pos, num_envs).at[:, jnp.asarray(setup["moved_ids"])].set(pos)
        return mjx_model.tree_replace({"geom_pos": geom_pos})
    ids = jnp.asarray(setup["staged_ids"])
    if kind == "soft":
        soft = softening(spec, coef)[:, None, None]
        base = jnp.asarray(setup["base_solimp"])[None]
        d0, dmax, width = (float(v) for v in spec.contact_soft_solimp)
        target = jnp.asarray([d0, dmax, width, 0.5, 2.0], dtype=jnp.float32)[None, None, :]
        solimp = base * (1.0 - soft) + target * soft
        geom_solimp = _per_world(mjx_model.geom_solimp, num_envs).at[:, ids].set(solimp)
        return mjx_model.tree_replace({"geom_solimp": geom_solimp})
    scale = stage_scale(spec, state[CONTACT_STAGE_KEY])[:, None]
    size = jnp.asarray(setup["base_size"])[None] * scale[..., None]
    rbound = jnp.asarray(setup["base_rbound"])[None] * scale
    geom_size = _per_world(mjx_model.geom_size, num_envs).at[:, ids].set(size)
    geom_rbound = _per_world(mjx_model.geom_rbound, num_envs).at[:, ids].set(rbound)
    geom_aabb = _per_world(mjx_model.geom_aabb, num_envs)
    if geom_aabb.shape[-1] == 6:
        geom_aabb = geom_aabb.at[:, ids, 3:].set(geom_aabb[:, ids, 3:] * scale[..., None])
    elif geom_aabb.shape[-2:] == (2, 3):
        geom_aabb = geom_aabb.at[:, ids, 1, :].set(geom_aabb[:, ids, 1, :] * scale[..., None])
    else:
        raise NotImplementedError(f"unrecognised geom_aabb layout {geom_aabb.shape[1:]}")
    return mjx_model.tree_replace({"geom_size": geom_size, "geom_rbound": geom_rbound, "geom_aabb": geom_aabb})


def contact_metrics(spec: Any, setup: Dict[str, Any], state: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
    coef = state[CONTACT_COEF_KEY]
    kind = setup["kind"]
    if kind == "switch":
        on = switch_active(coef, len(setup["group_ids"])).astype(jnp.float32)
        sizes = jnp.asarray([float(len(g)) for g in setup["group_ids"]])
        share = jnp.sum(on * sizes[None], axis=-1) / jnp.sum(sizes)
    elif kind == "soft":
        share = 1.0 - softening(spec, coef) / max(float(spec.contact_soft_initial), 1e-6)
    else:
        share = state[CONTACT_STAGE_KEY]
    return {"box/contact_coef": coef, "box/contact_level": state[CONTACT_LEVEL_KEY], "box/contact_full": (share >= 1.0 - 1e-6).astype(jnp.float32),
            "box/contact_on": share}


def window_names(clip_names: Sequence[str]) -> Tuple[str, ...]:
    out = []
    for name in clip_names:
        name = str(name)
        out.append(name.split("_", 1)[1] if "_" in name else name)
    return tuple(out)


def box_ok(view: Any, low: jax.Array, tilt: jax.Array, tol: Any = None) -> jax.Array:
    """Return True where the box is held up or set down as the reference's box is. Shape [N]."""
    from forget_me_not.environments.jax.tracking import box as box_module

    tol = box_module.SHARED_TOLERANCES if tol is None else tol
    ref_low = box_module._lowest_point(view.ref_box_pos, rotations.quaternion_to_matrix(view.ref_box_quat), view.box_half)
    reference_up = ref_low > box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M
    in_hands = rotations.norm(view.box_pos - jnp.mean(view.palm_pos, axis=1)) <= tol.drop_centre_m
    up = low >= box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M
    let_go = jnp.all(view.palm_clearance >= tol.place_palm_off_m, axis=-1)
    resting = (jnp.abs(low - box_module.FLOOR_Z) <= tol.place_floor_m) & (tilt < tol.place_tilt_rad) & let_go
    return jnp.where(reference_up, up & in_hands, resting)


def box_kept(view: Any, low: jax.Array, tilt: jax.Array, tol: Any = None) -> jax.Array:
    """Return box_ok, or True where the box is still up in the hands. Shape [N]."""
    from forget_me_not.environments.jax.tracking import box as box_module

    tol = box_module.SHARED_TOLERANCES if tol is None else tol
    in_hands = rotations.norm(view.box_pos - jnp.mean(view.palm_pos, axis=1)) <= tol.drop_centre_m
    up = low >= box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M
    return box_ok(view, low, tilt, tol) | (up & in_hands)


def ended_ema(old: jax.Array, value: jax.Array, ends: jax.Array) -> jax.Array:
    count = jnp.sum(ends).astype(jnp.float32)
    weight = jnp.minimum(count / WINDOW_EPISODES, 1.0)
    mean = jnp.sum(jnp.where(ends, value, 0.0)) / jnp.maximum(count, 1.0)
    return jnp.where(count > 0, old * (1.0 - weight) + weight * mean, old)
