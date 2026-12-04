from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

OFFSET_KEY = "ft_offset"
_OFF = -1.0e6
_TOL = 1.0e-5
_WAY_TOL = 1.0e-4


@dataclasses.dataclass(frozen=True)
class FreeTargetConfig:
    """Settings of the reward target that re-bases the reference on the free space of the room."""

    clearance_m: float = 0.50  # each box grows by this in root mode
    body: bool = False  # True = constrain the body spheres
    margin_m: float = 0.05  # extra sphere distance in body mode
    exit_mps: float = 0.5  # speed out of a grown box
    room_radius_m: float | None = None
    keep_speed: bool = False
    picks: int = 6  # steps of the active-set search
    keep: int = 64  # half-planes kept for the solve
    rebase_to_robot: bool = False

    def __post_init__(self) -> None:
        if not (self.clearance_m >= 0 and self.margin_m >= 0 and self.exit_mps > 0 and int(self.picks) >= 2 and int(self.keep) >= 4):
            raise ValueError("tracker.free_target: clearance_m >= 0, margin_m >= 0, exit_mps > 0, picks >= 2, keep >= 4")
        if self.room_radius_m is not None and not float(self.room_radius_m) > 0:
            raise ValueError("tracker.free_target.room_radius_m: None (off) or > 0")
        if self.rebase_to_robot and self.body:
            raise ValueError("tracker.free_target.rebase_to_robot: root mode only (body: false)")


def free_target_config(value: Mapping[str, Any] | None) -> FreeTargetConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(FreeTargetConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.free_target settings {sorted(unknown)}")
    return FreeTargetConfig(**raw)


def initial_state(num_envs: int) -> Dict[str, jax.Array]:
    return {OFFSET_KEY: jnp.zeros((num_envs, 2), jnp.float32)}


def box_planes(points_xy: jax.Array, centres_xy: jax.Array, halves_xy: jax.Array, yaw: jax.Array | None, grow_rect: float,
               grow_round: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return the outward normal [N, K, S, 2] and signed distance [N, K, S] to each grown box."""
    rel = points_xy[:, :, None, :] - centres_xy[:, None, :, :]
    if yaw is not None:
        c, s = jnp.cos(yaw)[:, None, :], jnp.sin(yaw)[:, None, :]
        rel = jnp.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]], axis=-1)
    q = jnp.abs(rel) - (halves_xy[:, None, :, :] + grow_rect)
    out = jnp.maximum(q, 0.0)
    dist_out = jnp.sqrt(jnp.sum(out * out, axis=-1))
    distance = dist_out + jnp.minimum(jnp.max(q, axis=-1), 0.0) - grow_round[None, :, None]
    face_x = q[..., 0] >= q[..., 1]
    g_in = jnp.stack([jnp.where(face_x, 1.0, 0.0), jnp.where(face_x, 0.0, 1.0)], axis=-1)
    g = jnp.where((dist_out > 1e-9)[..., None], out / jnp.maximum(dist_out, 1e-9)[..., None], g_in) * jnp.where(rel >= 0, 1.0, -1.0)
    if yaw is not None:
        g = jnp.stack([c * g[..., 0] - s * g[..., 1], s * g[..., 0] + c * g[..., 1]], axis=-1)
    return g, distance


def _vertex(n1: jax.Array, b1: jax.Array, n2: jax.Array, b2: jax.Array) -> Tuple[jax.Array, jax.Array]:
    det = n1[..., 0] * n2[..., 1] - n1[..., 1] * n2[..., 0]
    ok = jnp.abs(det) > 1e-3
    d = jnp.where(ok, det, 1.0)
    return jnp.stack([(b1 * n2[..., 1] - b2 * n1[..., 1]) / d, (-b1 * n2[..., 0] + b2 * n1[..., 0]) / d], axis=-1), ok


def least_change(normal: jax.Array, bound: jax.Array, picks: int = 6) -> Tuple[jax.Array, jax.Array]:
    """Return the least-norm x [N, 2] with normal[m] . x >= bound[m], and the violation left [N]."""
    num = bound.shape[0]
    one = jnp.ones((num,), bool)
    cands, valid, picked_n, picked_b = [jnp.zeros((num, 2), bound.dtype)], [one], [], []
    best = cands[0]
    for _ in range(int(picks)):
        j = jnp.argmax(bound - jnp.sum(normal * best[:, None, :], axis=-1), axis=-1)
        nj = jnp.take_along_axis(normal, j[:, None, None].repeat(2, axis=-1), axis=1)[:, 0]
        bj = jnp.take_along_axis(bound, j[:, None], axis=1)[:, 0]
        cands.append(jnp.maximum(bj, 0.0)[:, None] * nj)
        valid.append(one)
        for nk, bk in zip(picked_n, picked_b):
            v, ok = _vertex(nk, bk, nj, bj)
            cands.append(v)
            valid.append(ok)
        picked_n.append(nj)
        picked_b.append(bj)
        x, ok = jnp.stack(cands, axis=1), jnp.stack(valid, axis=1)
        viol = jnp.max(jnp.stack(picked_b, axis=1)[:, None, :] - jnp.einsum("npd,ncd->ncp", jnp.stack(picked_n, axis=1), x), axis=-1)
        viol = jnp.where(ok, viol, -_OFF)
        k = jnp.argmin(jnp.where(viol <= _TOL, jnp.sqrt(jnp.sum(x * x, axis=-1)), 1.0e3 + viol), axis=-1)
        best = jnp.take_along_axis(x, k[:, None, None].repeat(2, axis=-1), axis=1)[:, 0]
    return best, jnp.max(bound - jnp.sum(normal * best[:, None, :], axis=-1), axis=-1)


def planes(cfg: FreeTargetConfig, root_from: jax.Array, points_from: jax.Array | None, height: jax.Array | None, radius: jax.Array | None,
           move_root: jax.Array, move_points: jax.Array | None, centres: jax.Array, halves: jax.Array, placed: jax.Array,
           yaw: jax.Array | None, room_centre: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
    """Return the half-planes normal [N, M, 2] and bound [N, M] with normal . change >= bound."""
    num = root_from.shape[0]
    if cfg.body:
        reach = jnp.asarray(radius, points_from.dtype) + float(cfg.margin_m)
        z = height[:, :, None]
        top, bottom = (centres[..., 2] + halves[..., 2])[:, None, :], (centres[..., 2] - halves[..., 2])[:, None, :]
        active = placed[:, None, :] & (z - reach[None, :, None] < top) & (z + reach[None, :, None] > bottom)
        normal, distance = box_planes(points_from, centres[..., :2], halves[..., :2], yaw, 0.0, reach)
        move = move_points
    else:
        active = placed[:, None, :]
        normal, distance = box_planes(root_from[:, None, :], centres[..., :2], halves[..., :2], yaw, float(cfg.clearance_m), jnp.zeros((1,), root_from.dtype))
        move = move_root[:, None, :]
    bound = jnp.where(active, -distance - jnp.sum(normal * move[:, :, None, :], axis=-1), _OFF).reshape(num, -1)
    normal = normal.reshape(num, -1, 2)
    keep = min(int(cfg.keep), int(bound.shape[1]))
    bound, index = jax.lax.top_k(bound, keep)
    normal = jnp.take_along_axis(normal, index[:, :, None].repeat(2, axis=-1), axis=1)
    if cfg.room_radius_m is not None:
        rel = root_from + move_root - (0.0 if room_centre is None else room_centre)
        away = jnp.sqrt(jnp.sum(rel * rel, axis=-1))
        normal = jnp.concatenate([normal, (-rel / jnp.maximum(away, 1e-6)[:, None])[:, None, :]], axis=1)
        bound = jnp.concatenate([bound, (away - float(cfg.room_radius_m))[:, None]], axis=1)
    return normal, bound


def step(cfg: FreeTargetConfig, offset: jax.Array, root_xy: jax.Array, points: jax.Array | None, radius: jax.Array | None,
         centres: jax.Array, halves: jax.Array, placed: jax.Array, yaw: jax.Array | None, ref_delta: jax.Array, ref_step_m: jax.Array,
         dt: float, room_centre: jax.Array | None = None, point_delta: jax.Array | None = None) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Return the new offset [N, 2] and an info dict of [N] arrays."""
    cap = ref_step_m + float(cfg.exit_mps) * float(dt)
    height = points[..., 2] if cfg.body else None

    def solve(at, move_root, move_points):
        points_from = points[..., :2] - point_delta + at[:, None, :] if cfg.body and move_points is point_delta else None
        if cfg.body and points_from is None:
            points_from = points[..., :2] + at[:, None, :]
        root_from = root_xy + at - (ref_delta if move_root is ref_delta else 0.0)
        normal, bound = planes(cfg, root_from, points_from, height, radius, move_root, move_points, centres, halves, placed, yaw, room_centre)
        change, worst = least_change(normal, bound, int(cfg.picks))
        size = jnp.sqrt(jnp.sum(change * change, axis=-1))
        return change * jnp.minimum(1.0, cap / jnp.maximum(size, 1e-9))[:, None], size, worst

    change, size, worst = solve(offset, ref_delta, point_delta)
    info = {"pushing": size > 1e-6, "squeezed": worst > 1e-4, "capped": size > cap + 1e-6, "worst": worst}
    new = offset + change
    if cfg.keep_speed:
        moved = ref_delta + change
        went, asked = jnp.sqrt(jnp.sum(moved * moved, axis=-1)), jnp.sqrt(jnp.sum(ref_delta * ref_delta, axis=-1))
        lost = jnp.maximum(asked - went, 0.0)
        slide = info["pushing"] & ~info["capped"] & ~info["squeezed"] & (went >= 0.2 * asked) & (lost > 1e-6)
        extra = jnp.where(slide[:, None], moved * (lost / jnp.maximum(went, 1e-9))[:, None], 0.0)
        change2, _, worst2 = solve(new, extra, jnp.broadcast_to(extra[:, None, :], points[..., :2].shape) if cfg.body else None)
        new = new + jnp.where(slide[:, None], extra + change2, 0.0)
        info = {**info, "squeezed": info["squeezed"] | (slide & (worst2 > 1e-4)), "worst": jnp.maximum(worst, jnp.where(slide, worst2, 0.0))}
    return new.astype(offset.dtype), info


def way_free(cfg: FreeTargetConfig, start: jax.Array, end: jax.Array, centres: jax.Array, halves: jax.Array, placed: jax.Array,
             yaw: jax.Array | None) -> jax.Array:
    rel = start[:, None, :] - centres[..., :2]
    way = jnp.broadcast_to((end - start)[:, None, :], rel.shape)
    if yaw is not None:
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        rel = jnp.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]], axis=-1)
        way = jnp.stack([c * way[..., 0] + s * way[..., 1], -s * way[..., 0] + c * way[..., 1]], axis=-1)
    ext = halves[..., :2] + float(cfg.clearance_m) - _WAY_TOL
    still = jnp.abs(way) <= 1e-9
    d = jnp.where(still, 1.0, way)
    t1, t2 = (-ext - rel) / d, (ext - rel) / d
    inside = jnp.abs(rel) < ext
    lo = jnp.where(still, jnp.where(inside, -jnp.inf, jnp.inf), jnp.minimum(t1, t2))
    hi = jnp.where(still, jnp.where(inside, jnp.inf, -jnp.inf), jnp.maximum(t1, t2))
    enters = placed & (jnp.maximum(jnp.max(lo, axis=-1), 0.0) < jnp.minimum(jnp.min(hi, axis=-1), 1.0))
    return ~jnp.any(enters, axis=-1)


def rebase(cfg: FreeTargetConfig, offset: jax.Array, root_xy: jax.Array, robot_xy: jax.Array, limit: jax.Array, ref_delta: jax.Array,
           centres: jax.Array, halves: jax.Array, placed: jax.Array, yaw: jax.Array | None,
           room_centre: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
    """Return the offset [N, 2] moved toward the robot by at most limit [N], and its length [N]."""

    def freed(at):
        normal, bound = planes(cfg, at, None, None, None, jnp.zeros_like(at), None, centres, halves, placed, yaw, room_centre)
        change, worst = least_change(normal, bound, int(cfg.picks))
        return at + change, worst

    target = root_xy + offset
    gap = robot_xy - target
    dist = jnp.sqrt(jnp.sum(gap * gap, axis=-1))
    length = jnp.minimum(limit, dist)
    place, worst = freed(target + gap * (length / jnp.maximum(dist, 1e-9))[:, None])
    stand, _ = freed(robot_xy)
    move = place - target
    size = jnp.sqrt(jnp.sum(move * move, axis=-1))
    left = robot_xy - place
    asked = jnp.sqrt(jnp.sum(ref_delta * ref_delta, axis=-1))
    way = ref_delta * (size / jnp.maximum(asked, 1e-9))[:, None]
    ok = ((length > 1e-6) & (worst <= 1e-4) & (size <= limit + 1e-4) & (jnp.sqrt(jnp.sum(left * left, axis=-1)) < dist)
          & way_free(cfg, place, place + way, centres, halves, placed, yaw)
          & way_free(cfg, stand, stand + way, centres, halves, placed, yaw))
    return (offset + jnp.where(ok[:, None], move, 0.0)).astype(offset.dtype), jnp.where(ok, size, 0.0)
