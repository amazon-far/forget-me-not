from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

FORCE_KEY = "sim_to_real_foot_force"
NORMAL_KEY = "sim_to_real_foot_force_normal"
PEAK_KEY = "sim_to_real_foot_force_peak"
TD_KEY = "sim_to_real_foot_force_td"
TD_PEAK_KEY = "sim_to_real_foot_force_td_peak"
TD_READY_KEY = "sim_to_real_foot_force_td_ready"
KEYS = (FORCE_KEY, NORMAL_KEY, PEAK_KEY, TD_KEY, TD_PEAK_KEY, TD_READY_KEY)

ON_N = 10.0  # N, foot on the ground above this
OBS_WIDTH = 8
OBS_TERM = "sim_to_real_foot_forces"
PENALTY_TERM = "sim_to_real_foot_force_impact"


@dataclasses.dataclass(frozen=True)
class FootGeoms:
    foot_of_geom: np.ndarray  # [ngeom] 0 left, 1 right, -1 neither
    elliptic: bool

    @property
    def count(self) -> Tuple[int, int]:
        return int(np.sum(self.foot_of_geom == 0)), int(np.sum(self.foot_of_geom == 1))


def foot_geoms(mj_model: Any, foot_body_ids: Sequence[int]) -> FootGeoms:
    import mujoco

    body = np.asarray(mj_model.geom_bodyid)
    collides = (np.asarray(mj_model.geom_contype) != 0) | (np.asarray(mj_model.geom_conaffinity) != 0)
    foot = np.full(body.shape, -1, dtype=np.int32)
    for k, body_id in enumerate(foot_body_ids):
        foot[(body == int(body_id)) & collides] = k
    if not (np.any(foot == 0) and np.any(foot == 1)):
        raise ValueError(f"foot_force: a foot body without geoms ({list(foot_body_ids)})")
    return FootGeoms(foot_of_geom=foot, elliptic=int(mj_model.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC))


def _contact_list(data: Any, num_envs: int):
    """Return (geom, world, live, efc, adr, dim, frame, friction) of all contacts.

    Shapes: [C, 2], [C], [C], [N, nefc], [C, 3], [C], [C, 3, 3], [C, 5]."""
    impl = data._impl
    if hasattr(impl, "contact__geom"):
        # MuJoCo Warp has one contact list for all environments, with the first nacon contacts live
        geom = impl.contact__geom.astype(jnp.int32)
        count = geom.shape[0]
        adr = impl.contact__efc_address.astype(jnp.int32)
        adr = adr[:, :3] if adr.shape[1] >= 3 else jnp.concatenate([adr, jnp.repeat(adr[:, :1], 3 - adr.shape[1], axis=1)], axis=1)
        live = jnp.arange(count) < jnp.reshape(impl.nacon, (-1,))[0]
        return (geom, impl.contact__worldid.astype(jnp.int32), live, impl.efc__force, adr, impl.contact__dim.astype(jnp.int32),
                jnp.reshape(impl.contact__frame, (count, 3, 3)), impl.contact__friction)
    contact = impl.contact
    geom = jnp.reshape(contact.geom, (num_envs, -1, 2)).astype(jnp.int32)
    per_world = geom.shape[1]
    first = jnp.asarray(np.broadcast_to(np.asarray(contact.efc_address, dtype=np.int32), (per_world,)))
    dim = jnp.asarray(np.broadcast_to(np.asarray(contact.dim, dtype=np.int32), (per_world,)))
    adr = jnp.stack([first, first + 1, first + 2], axis=-1)
    world = jnp.repeat(jnp.arange(num_envs, dtype=jnp.int32), per_world)
    count = num_envs * per_world
    return (jnp.reshape(geom, (count, 2)), world, jnp.tile(first >= 0, num_envs), impl.efc_force, jnp.tile(adr, (num_envs, 1)),
            jnp.tile(dim, num_envs), jnp.reshape(contact.frame, (count, 3, 3)), jnp.reshape(contact.friction, (count, -1)))


def _decode(data: Any, elliptic: bool, num_envs: int) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return (geom, world, ok, normal force, force on geom 1 in the world frame) per contact."""
    geom, world, live, efc, adr, dim, frame, friction = _contact_list(data, num_envs)
    width = efc.shape[-1]
    world_c = jnp.clip(world, 0, num_envs - 1)

    def at(rows):
        ok = (rows >= 0) & (rows < width)
        return jnp.where(ok, efc[world_c, jnp.clip(rows, 0, width - 1)], 0.0)

    if elliptic:
        fn = at(adr[:, 0])
        ft1 = jnp.where(dim >= 3, at(adr[:, 1]), 0.0)
        ft2 = jnp.where(dim >= 3, at(adr[:, 2]), 0.0)
    else:
        base = adr[:, 0]
        fn = jnp.where(dim == 1, at(base), 0.0)
        ft = []
        for i in range(5):  # condim up to 6: five pyramid pairs
            on = (dim > 1) & (i < dim - 1)
            p0, p1 = at(base + 2 * i), at(base + 2 * i + 1)
            fn = fn + jnp.where(on, p0 + p1, 0.0)
            if i < 2:
                ft.append(jnp.where(on, (p0 - p1) * friction[:, i], 0.0))
        ft1, ft2 = ft
    ok = live & (adr[:, 0] >= 0) & (world >= 0) & (world < num_envs)
    fn, ft1, ft2 = (jnp.where(ok, f, 0.0) for f in (fn, ft1, ft2))
    f_world = fn[:, None] * frame[:, 0, :] + ft1[:, None] * frame[:, 1, :] + ft2[:, None] * frame[:, 2, :]
    return geom, world_c, ok, fn, f_world


def read(data: Any, geoms: FootGeoms, num_envs: int) -> Tuple[jax.Array, jax.Array]:
    """Return (force [N, 2, 3], normal [N, 2]) on each foot now, in the world frame and in N."""
    geom, world_c, ok, fn, f_world = _decode(data, geoms.elliptic, num_envs)
    foot_of = jnp.asarray(geoms.foot_of_geom)
    force = jnp.zeros((num_envs * 2, 3), dtype=f_world.dtype)
    normal = jnp.zeros((num_envs * 2,), dtype=f_world.dtype)
    for side, sign in ((0, -1.0), (1, 1.0)):
        foot = foot_of[jnp.clip(geom[:, side], 0, foot_of.shape[0] - 1)]
        on = ok & (foot >= 0)
        # Contacts that are not on a foot go to a spare segment that is dropped
        segment = jnp.where(on, world_c * 2 + jnp.maximum(foot, 0), num_envs * 2)
        force = force + jax.ops.segment_sum(jnp.where(on[:, None], sign * f_world, 0.0), segment, num_segments=num_envs * 2 + 1)[:-1]
        normal = normal + jax.ops.segment_sum(jnp.where(on, fn, 0.0), segment, num_segments=num_envs * 2 + 1)[:-1]
    return jnp.reshape(force, (num_envs, 2, 3)), jnp.reshape(normal, (num_envs, 2))


@dataclasses.dataclass(frozen=True)
class SupportGeoms:
    box_geom: int
    robot_geom: np.ndarray
    elliptic: bool


def support_geoms(mj_model: Any, box_geom: int, robot_geom: Sequence[bool]) -> SupportGeoms:
    import mujoco

    robot = np.asarray(robot_geom, dtype=bool)
    if robot.shape != (int(mj_model.ngeom),) or robot[int(box_geom)]:
        raise ValueError("foot_force.support_geoms: robot_geom must be one bool per model geom, and the box is not the robot's")
    return SupportGeoms(box_geom=int(box_geom), robot_geom=robot,
                        elliptic=int(mj_model.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC))


def support_force_z(data: Any, geoms: SupportGeoms, num_envs: int) -> jax.Array:
    """Return the upward force (N) on the box from its contacts with non-robot geoms. Shape [N]."""
    geom, world_c, ok, _, f_world = _decode(data, geoms.elliptic, num_envs)
    robot = jnp.asarray(geoms.robot_geom)
    box0, box1 = geom[:, 0] == geoms.box_geom, geom[:, 1] == geoms.box_geom
    other = jnp.clip(jnp.where(box0, geom[:, 1], geom[:, 0]), 0, robot.shape[0] - 1)
    on = ok & (box0 | box1) & ~robot[other]
    # The force f_world acts on geom 1, geom 0 takes its negative
    fz = jnp.where(box1, f_world[:, 2], -f_world[:, 2])
    segment = jnp.where(on, world_c, num_envs)
    return jax.ops.segment_sum(jnp.where(on, fz, 0.0), segment, num_segments=num_envs + 1)[:-1]


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    n = num_envs
    return {FORCE_KEY: jnp.zeros((n, 2, 3)), NORMAL_KEY: jnp.full((n, 2), 2.0 * ON_N, dtype=jnp.float32), PEAK_KEY: jnp.zeros((n, 2)),
            TD_KEY: jnp.zeros((n, 2), dtype=bool), TD_PEAK_KEY: jnp.zeros((n, 2)), TD_READY_KEY: jnp.zeros((n, 2), dtype=bool)}


def reset_state(num_envs: int) -> Dict[str, jax.Array]:
    return initial_state(num_envs)


def update(internal_state: Mapping[str, Any], force_mean: jax.Array, normal_mean: jax.Array, peak: jax.Array) -> Dict[str, jax.Array]:
    was_on = internal_state[NORMAL_KEY] > ON_N
    touchdown = (normal_mean > ON_N) & ~was_on
    ready = internal_state[TD_KEY]
    td_peak = jnp.where(ready, jnp.maximum(internal_state[PEAK_KEY], peak), 0.0)
    return {FORCE_KEY: force_mean.astype(jnp.float32), NORMAL_KEY: normal_mean.astype(jnp.float32), PEAK_KEY: peak.astype(jnp.float32),
            TD_KEY: touchdown, TD_PEAK_KEY: td_peak.astype(jnp.float32), TD_READY_KEY: ready}


def yaw_frame(force_world: jax.Array, base_quat_xyzw: jax.Array) -> jax.Array:
    """Return the feet's forces in the robot's yaw frame (forward, left, up). Shape [N, 2, 3]."""
    x, y, z, w = (base_quat_xyzw[:, i] for i in range(4))
    heading = jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = jnp.cos(heading)[:, None], jnp.sin(heading)[:, None]
    fx, fy, fz = force_world[..., 0], force_world[..., 1], force_world[..., 2]
    return jnp.stack([c * fx + s * fy, -s * fx + c * fy, fz], axis=-1)


def observation(internal_state: Mapping[str, Any], base_quat_xyzw: jax.Array, f_max: float, clip: float, form: str = "linear",
                f_ref: float = 327.1) -> jax.Array:
    """Return per foot the force in the yaw frame and the peak normal force, scaled and clipped."""
    if FORCE_KEY not in internal_state:
        raise ValueError(f"{OBS_TERM} needs the feet's forces in internal_state (the env reads them when a group has the term)")
    force = yaw_frame(internal_state[FORCE_KEY], base_quat_xyzw)
    per_foot = jnp.concatenate([force, internal_state[PEAK_KEY][..., None]], axis=-1)
    if form == "log":
        unit = math.log1p(float(f_max) / float(f_ref))
        per_foot = jnp.sign(per_foot) * jnp.log1p(jnp.abs(per_foot) / float(f_ref)) / unit
        bound = math.log1p(float(clip) * float(f_max) / float(f_ref)) / unit
    elif form == "linear":
        per_foot, bound = per_foot / float(f_max), float(clip)
    else:
        raise ValueError(f"{OBS_TERM}: form must be linear or log, not {form!r}")
    return jnp.clip(jnp.reshape(per_foot, (per_foot.shape[0], OBS_WIDTH)), -bound, bound)


def clip_bound(f_max: float, clip: float, form: str = "linear", f_ref: float = 327.1) -> float:
    if form == "log":
        return math.log1p(float(clip) * float(f_max) / float(f_ref)) / math.log1p(float(f_max) / float(f_ref))
    return float(clip)


def impact(internal_state: Mapping[str, Any], f_ref: float, threshold: float = 1.5, power: float = 1.0) -> jax.Array:
    """Return the sum over the feet of the touchdown peak above threshold, in units of f_ref."""
    if TD_PEAK_KEY not in internal_state:
        raise ValueError(f"{PENALTY_TERM} needs the feet's forces in internal_state")
    excess = jnp.maximum(internal_state[TD_PEAK_KEY] / float(f_ref) - float(threshold), 0.0)
    excess = jnp.where(internal_state[TD_READY_KEY], excess, 0.0)
    return jnp.sum(excess if float(power) == 1.0 else jnp.power(excess, float(power)), axis=-1)


def _masked_quantile(x: jax.Array, mask: jax.Array, q: float) -> jax.Array:
    return jnp.nan_to_num(jnp.nanquantile(jnp.where(mask, x, jnp.nan), q), nan=0.0)


def log_terms(internal_state: Mapping[str, Any], obs: jax.Array | None = None, clip: float = 2.0) -> Dict[str, jax.Array]:
    normal, peak = internal_state[NORMAL_KEY], internal_state[PEAK_KEY]
    on = normal > ON_N
    out = {}
    for k, name in enumerate(("l", "r")):
        out[f"sim_to_real_foot_force_mean_{name}"] = jnp.sum(jnp.where(on[:, k], normal[:, k], 0.0)) / jnp.maximum(jnp.sum(on[:, k]), 1).astype(jnp.float32)
        out[f"sim_to_real_foot_force_p95_{name}"] = jnp.quantile(peak[:, k], 0.95)
        out[f"sim_to_real_foot_force_max_{name}"] = jnp.max(peak[:, k])
    ready, td = internal_state[TD_READY_KEY], internal_state[TD_PEAK_KEY]
    count = jnp.sum(ready)
    out["sim_to_real_foot_force_td_peak"] = jnp.sum(jnp.where(ready, td, 0.0)) / jnp.maximum(count, 1).astype(jnp.float32)
    out["sim_to_real_foot_force_td_p95"] = _masked_quantile(td, ready, 0.95)
    out["sim_to_real_foot_force_td_max"] = jnp.max(jnp.where(ready, td, 0.0))
    if obs is not None:
        out["sim_to_real_foot_force_clip_share"] = jnp.mean((jnp.abs(obs) >= float(clip) - 1e-6).astype(jnp.float32))
    return out
