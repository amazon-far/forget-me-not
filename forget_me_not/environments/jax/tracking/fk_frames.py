from __future__ import annotations

import dataclasses
import functools
from typing import Any, Dict, Sequence, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

STORED_FIELDS = ("joint_pos",)
COMPUTED_FIELDS = ("joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
FIRST, LAST = 1, 2  # edge byte bits, clip start and end
MATERIALIZE_MAX_FRAMES = 4_000_000
CHUNK_MIN, CHUNK_MAX = 1024, 1 << 18


@dataclasses.dataclass(frozen=True, eq=False)
class FKModel:
    bodies: Tuple[int, ...]  # model body ids, the root first
    parent: Tuple[int, ...]  # index into bodies, -1 for the root
    pos: np.ndarray
    quat: np.ndarray  # wxyz, fixed offset from the parent
    hinge: Tuple[int, ...]  # DOF index of the hinge, -1 for none
    axis: np.ndarray
    anchor: np.ndarray
    qpos0: np.ndarray
    out: np.ndarray
    num_dof: int

    @staticmethod
    def from_model(mj_model: mujoco.MjModel, target_ids: Sequence[int], dof_qpos_addrs: Sequence[int]) -> "FKModel":
        model = mj_model
        targets = [int(b) for b in target_ids]
        needed = set()
        for body in targets:
            b = body
            while b > 0:
                needed.add(b)
                if model.body_jntnum[b] == 1 and model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
                    break
                b = int(model.body_parentid[b])
            else:
                raise ValueError(f"FKModel: body {body} has no free-joint ancestor (the robot's root)")
        bodies = sorted(needed)
        index = {b: k for k, b in enumerate(bodies)}
        qpos_to_dof = {int(a): k for k, a in enumerate(dof_qpos_addrs)}
        parent, hinge, pos, quat, axis, anchor, qpos0 = [], [], [], [], [], [], []
        roots = 0
        for b in bodies:
            if int(model.body_mocapid[b]) >= 0:
                raise NotImplementedError(f"FKModel: body {b} is a mocap body")
            jntnum, jntadr = int(model.body_jntnum[b]), int(model.body_jntadr[b])
            free = jntnum == 1 and int(model.jnt_type[jntadr]) == int(mujoco.mjtJoint.mjJNT_FREE)
            if free:
                roots += 1
                parent.append(-1)
                hinge.append(-1)
                axis.append(np.zeros(3)), anchor.append(np.zeros(3)), qpos0.append(0.0)
            else:
                p = int(model.body_parentid[b])
                if p not in index:
                    raise ValueError(f"FKModel: body {b}'s parent {p} is not on the way to the root")
                parent.append(index[p])
                if jntnum > 1:
                    raise NotImplementedError(f"FKModel: body {b} has {jntnum} joints (one hinge at most)")
                if jntnum == 1:
                    if int(model.jnt_type[jntadr]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                        raise NotImplementedError(f"FKModel: body {b}'s joint is not a hinge")
                    adr = int(model.jnt_qposadr[jntadr])
                    if adr not in qpos_to_dof:
                        raise ValueError(f"FKModel: body {b}'s hinge (qpos {adr}) is not a DOF of the robot")
                    hinge.append(qpos_to_dof[adr])
                    axis.append(np.asarray(model.jnt_axis[jntadr], dtype=np.float64))
                    anchor.append(np.asarray(model.jnt_pos[jntadr], dtype=np.float64))
                    qpos0.append(float(model.qpos0[adr]))
                else:
                    hinge.append(-1)
                    axis.append(np.zeros(3)), anchor.append(np.zeros(3)), qpos0.append(0.0)
            pos.append(np.asarray(model.body_pos[b], dtype=np.float64))
            quat.append(np.asarray(model.body_quat[b], dtype=np.float64))
        if roots != 1 or parent[0] != -1:
            raise ValueError(f"FKModel: expected one free-joint root first, found {roots}")
        return FKModel(bodies=tuple(bodies), parent=tuple(parent), pos=np.asarray(pos, np.float32), quat=np.asarray(quat, np.float32),
                       hinge=tuple(hinge), axis=np.asarray(axis, np.float32), anchor=np.asarray(anchor, np.float32),
                       qpos0=np.asarray(qpos0, np.float32), out=np.asarray([index[b] for b in targets], dtype=np.int32),
                       num_dof=len(dof_qpos_addrs))


def _qmul(a: jax.Array, b: jax.Array) -> jax.Array:
    """Return the Hamilton product of wxyz quaternions."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def _qrot(q: jax.Array, v: jax.Array) -> jax.Array:
    w, x, y, z = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]
    u = jnp.concatenate([x, y, z], axis=-1)
    t = 2.0 * jnp.stack([u[..., 1] * v[..., 2] - u[..., 2] * v[..., 1], u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2],
                         u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]], axis=-1)
    return v + w * t + jnp.stack([u[..., 1] * t[..., 2] - u[..., 2] * t[..., 1], u[..., 2] * t[..., 0] - u[..., 0] * t[..., 2],
                                  u[..., 0] * t[..., 1] - u[..., 1] * t[..., 0]], axis=-1)


def _qnormalize(q: jax.Array) -> jax.Array:
    return q / jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True))


def _levels(model: FKModel) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]:
    """Return per tree depth the bodies and the place of each parent in the level above."""
    cached = getattr(model, "_levels_cache", None)
    if cached is not None:
        return cached
    depth = [0] * len(model.bodies)
    for k in range(1, len(model.bodies)):
        depth[k] = depth[model.parent[k]] + 1
    levels = [tuple(k for k in range(len(depth)) if depth[k] == d) for d in range(max(depth) + 1)]
    place = {k: i for level in levels for i, k in enumerate(level)}
    out = tuple((level, tuple(place[model.parent[k]] for k in level) if d else (0,)) for d, level in enumerate(levels))
    object.__setattr__(model, "_levels_cache", out)
    return out


def forward_kinematics(model: FKModel, root_pos: jax.Array, root_quat_xyzw: jax.Array, joints: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return body_pos [..., B, 3], body_quat [..., B, 4] xyzw from joints [..., J] in DOF order."""
    root_pos = jnp.asarray(root_pos, jnp.float32)
    root_quat = jnp.asarray(root_quat_xyzw, jnp.float32)
    joints = jnp.asarray(joints, jnp.float32)
    levels = _levels(model)
    xpos: list = [root_pos[..., None, :]]
    xquat: list = [_qnormalize(root_quat[..., jnp.array([3, 0, 1, 2])])[..., None, :]]
    for d in range(1, len(levels)):
        bodies, parents = levels[d]
        index = np.asarray(bodies)
        parent_pos = jnp.take(xpos[d - 1], np.asarray(parents), axis=-2)
        parent_quat = jnp.take(xquat[d - 1], np.asarray(parents), axis=-2)
        pos = parent_pos + _qrot(parent_quat, jnp.asarray(model.pos[index]))
        quat = _qmul(parent_quat, jnp.broadcast_to(jnp.asarray(model.quat[index]), parent_quat.shape))
        dofs = np.asarray([model.hinge[k] for k in bodies])
        if np.any(dofs >= 0):
            anchor_local = jnp.asarray(model.anchor[index])
            anchor = _qrot(quat, anchor_local) + pos
            half = 0.5 * (jnp.take(joints, np.maximum(dofs, 0), axis=-1) - jnp.asarray(model.qpos0[index]))
            local = jnp.concatenate([jnp.cos(half)[..., None], jnp.sin(half)[..., None] * jnp.asarray(model.axis[index])], axis=-1)
            turned = _qmul(quat, local)
            moved = anchor - _qrot(turned, anchor_local)
            hinge = jnp.asarray(dofs >= 0)[:, None]
            quat = jnp.where(hinge, turned, quat)
            pos = jnp.where(hinge, moved, pos)
        xpos.append(pos)
        xquat.append(_qnormalize(quat))
    place = {k: (d, i) for d, (bodies, _) in enumerate(levels) for i, k in enumerate(bodies)}
    flat_pos, flat_quat = jnp.concatenate(xpos, axis=-2), jnp.concatenate(xquat, axis=-2)
    offsets = np.cumsum([0] + [len(bodies) for bodies, _ in levels])
    order = np.asarray([offsets[place[int(k)][0]] + place[int(k)][1] for k in model.out])
    pos = jnp.take(flat_pos, order, axis=-2)
    quat = jnp.take(flat_quat, order, axis=-2)
    return pos, quat[..., jnp.array([1, 2, 3, 0])]


def _rotation_vector(q: jax.Array) -> jax.Array:
    """Return the rotation vector of an xyzw quaternion, the short way round."""
    q = jnp.where(q[..., 3:4] < 0.0, -q, q)
    vec = q[..., :3]
    sin_half = jnp.sqrt(jnp.sum(vec * vec, axis=-1))
    angle = 2.0 * jnp.arctan2(sin_half, q[..., 3])
    scale = jnp.where(sin_half > 1e-12, angle / jnp.maximum(sin_half, 1e-12), 2.0)
    return vec * scale[..., None]


def _qmul_xyzw(a: jax.Array, b: jax.Array) -> jax.Array:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                      aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def _evaluate(model: FKModel, fps: float, name: str, now: Tuple, lo: Tuple, hi: Tuple, scale: jax.Array) -> jax.Array:
    """Compute one field from the frame's row and its two neighbours. scale = fps / (hi - lo)."""
    if name == "joint_pos":
        return now[2]
    if name == "joint_vel":
        return (hi[2] - lo[2]) * scale[..., None]
    if name in ("body_pos_w", "body_quat_w"):
        pos, quat = forward_kinematics(model, *now)
        return pos if name == "body_pos_w" else quat
    if name == "body_lin_vel_w":
        return (forward_kinematics(model, *hi)[0] - forward_kinematics(model, *lo)[0]) * scale[..., None, None]
    if name == "body_ang_vel_w":
        q_hi, q_lo = forward_kinematics(model, *hi)[1], forward_kinematics(model, *lo)[1]
        conj = q_lo * jnp.asarray([-1.0, -1.0, -1.0, 1.0], jnp.float32)
        return _rotation_vector(_qmul_xyzw(q_hi, conj)) * scale[..., None, None]
    raise KeyError(name)


def _root_evaluate(name: str, now: Tuple, lo: Tuple, hi: Tuple, scale: jax.Array) -> jax.Array:
    if name == "body_pos_w":
        return now[0]
    if name == "body_quat_w":
        q = _qnormalize(jnp.asarray(now[1], jnp.float32)[..., jnp.array([3, 0, 1, 2])])
        return q[..., jnp.array([1, 2, 3, 0])]
    if name == "body_lin_vel_w":
        return (hi[0] - lo[0]) * scale[..., None]
    if name == "body_ang_vel_w":
        def unit(q):
            q = _qnormalize(jnp.asarray(q, jnp.float32)[..., jnp.array([3, 0, 1, 2])])
            return q[..., jnp.array([1, 2, 3, 0])]
        conj = unit(lo[1]) * jnp.asarray([-1.0, -1.0, -1.0, 1.0], jnp.float32)
        return _rotation_vector(_qmul_xyzw(unit(hi[1]), conj)) * scale[..., None]
    raise KeyError(name)


def _is_traced(index: Any) -> bool:
    return isinstance(index, jax.core.Tracer)


def _rest_is_static(rest: Tuple) -> bool:
    return all(isinstance(r, (int, np.integer, slice)) or r is Ellipsis or r is None for r in rest)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class FKFrames:
    """Frame table that stores root and joints and gets the body fields by forward kinematics."""

    root_pos: np.ndarray
    root_quat: np.ndarray  # [T, 4] float32 xyzw
    joints: np.ndarray  # [T, J] float32, DOF order
    edge: np.ndarray  # [T] int8: FIRST | LAST
    model: FKModel = dataclasses.field(metadata=dict(static=True))
    fps: float = dataclasses.field(metadata=dict(static=True))
    root_body: int = dataclasses.field(default=0, metadata=dict(static=True))

    @property
    def num_frames(self) -> int:
        return int(self.root_pos.shape[0])

    @property
    def num_bodies(self) -> int:
        return int(len(self.model.out))

    def __getattr__(self, name: str):
        if name in STORED_FIELDS or name in COMPUTED_FIELDS:
            return Field(self, name)
        raise AttributeError(name)

    def field_shape(self, name: str) -> Tuple[int, ...]:
        t, j, b = self.num_frames, int(self.joints.shape[1]), self.num_bodies
        return {"joint_pos": (t, j), "joint_vel": (t, j), "body_pos_w": (t, b, 3), "body_quat_w": (t, b, 4),
                "body_lin_vel_w": (t, b, 3), "body_ang_vel_w": (t, b, 3)}[name]

    def _neighbours(self, edge: Any, time: Any, xp) -> Tuple[Any, Any, Any]:
        first = ((edge & FIRST) != 0).astype(np.int32)
        last = ((edge & LAST) != 0).astype(np.int32)
        lo = time - 1 + first
        hi = time + 1 - last
        scale = float(self.fps) / (hi - lo).astype(np.float32)
        return lo, hi, scale

    def traced(self, name: str, time: jax.Array, body: int | None = None) -> jax.Array:
        """Return the field at the frames time in a jitted program. body: a static index or None."""
        rows = lambda t: (jnp.asarray(self.root_pos)[t], jnp.asarray(self.root_quat)[t], jnp.asarray(self.joints)[t])  # noqa: E731
        now = rows(time)
        if name == "joint_pos":
            return now[2]
        lo, hi, scale = self._neighbours(jnp.asarray(self.edge)[time].astype(jnp.int32), time, jnp)
        lo_rows, hi_rows = (rows(lo), rows(hi)) if name != "body_pos_w" and name != "body_quat_w" else (None, None)
        if body is not None and int(body) == int(self.root_body) and name.startswith("body_"):
            return _root_evaluate(name, now, lo_rows, hi_rows, scale)
        out = _evaluate(self.model, self.fps, name, now, lo_rows, hi_rows, scale)
        return out if body is None else out[..., int(body), :]

    def traced_all(self, time: jax.Array) -> Dict[str, jax.Array]:
        lo, hi, scale = self._neighbours(jnp.asarray(self.edge)[time].astype(jnp.int32), time, jnp)
        stacked = jnp.stack([time, lo, hi])
        rows = (jnp.asarray(self.root_pos)[stacked], jnp.asarray(self.root_quat)[stacked], jnp.asarray(self.joints)[stacked])
        pos, quat = forward_kinematics(self.model, *rows)
        conj = quat[1] * jnp.asarray([-1.0, -1.0, -1.0, 1.0], jnp.float32)
        return {"joint_pos": rows[2][0], "joint_vel": (rows[2][2] - rows[2][1]) * scale[..., None], "body_pos_w": pos[0], "body_quat_w": quat[0],
                "body_lin_vel_w": (pos[2] - pos[1]) * scale[..., None, None],
                "body_ang_vel_w": _rotation_vector(_qmul_xyzw(quat[2], conj)) * scale[..., None, None]}

    def host(self, name: str, index: np.ndarray, body: int | None = None) -> np.ndarray:
        index = np.asarray(index, dtype=np.int64)
        flat = index.reshape(-1)
        if name == "joint_pos":
            return self.joints[flat].reshape(index.shape + self.joints.shape[1:])
        edge = self.edge[flat].astype(np.int32)
        lo, hi, scale = self._neighbours(edge, flat, np)
        pieces = []
        for a in range(0, len(flat), CHUNK_MAX):
            b = min(a + CHUNK_MAX, len(flat))
            n = b - a
            size = max(CHUNK_MIN, 1 << int(np.ceil(np.log2(max(n, 1)))))
            pad = lambda x: np.concatenate([x, np.repeat(x[-1:], size - n, axis=0)]) if size > n else x  # noqa: E731
            rows = lambda t: (pad(self.root_pos[t]), pad(self.root_quat[t]), pad(self.joints[t]))  # noqa: E731
            out = _host_fn(self, name, body)(rows(flat[a:b]), rows(lo[a:b]), rows(hi[a:b]), pad(scale[a:b]))
            pieces.append(np.asarray(out)[:n])
        out = np.concatenate(pieces) if pieces else np.zeros((0,) + self.field_shape(name)[1:], np.float32)
        return out.reshape(index.shape + out.shape[1:])

    def body_column(self, name: str, body: int) -> np.ndarray:
        return self.host(name, np.arange(self.num_frames), body=body)


@functools.lru_cache(maxsize=256)
def _host_jit(model: FKModel, fps: float, root_body: int, name: str, body: int | None):
    def fn(now, lo, hi, scale):
        if body is not None and int(body) == int(root_body) and name.startswith("body_"):
            return _root_evaluate(name, now, lo, hi, scale)
        out = _evaluate(model, fps, name, now, lo, hi, scale)
        return out if body is None else out[..., int(body), :]

    return jax.jit(fn)


def _host_fn(frames: FKFrames, name: str, body: int | None):
    return _host_jit(frames.model, float(frames.fps), int(frames.root_body), name, None if body is None else int(body))


class Field:
    """One MotionFrames field of an FKFrames table, read as field[time] or field[time, body]."""

    def __init__(self, frames: FKFrames, name: str):
        self.frames, self.name = frames, name

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.frames.field_shape(self.name)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self):
        return np.dtype(np.float32)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, index: Any):
        time, rest = (index[0], tuple(index[1:])) if isinstance(index, tuple) else (index, ())
        if not _rest_is_static(rest):
            raise NotImplementedError(f"FKFrames.{self.name}[time, ...]: only static body / component indices after the frame index")
        body = None
        if rest and self.name.startswith("body_") and isinstance(rest[0], (int, np.integer)):
            body, rest = int(rest[0]), rest[1:]
        if _is_traced(time):
            out = self.frames.traced(self.name, time, body)
            return out[(Ellipsis,) + rest] if rest else out
        if isinstance(time, slice):
            time = np.arange(self.frames.num_frames)[time]
        scalar = np.ndim(time) == 0
        index_array = np.asarray(time, dtype=np.int64).reshape(-1) if scalar else np.asarray(time, dtype=np.int64)
        out = self.frames.host(self.name, index_array, body)
        out = out[0] if scalar else out
        return out[(Ellipsis,) + rest] if rest else out

    def materialize(self) -> np.ndarray:
        if self.name == "joint_pos":
            return self.frames.joints
        if self.frames.num_frames > MATERIALIZE_MAX_FRAMES:
            raise RuntimeError(f"FKFrames.{self.name}: materializing {self.frames.num_frames} frames on the host "
                               f"(over {MATERIALIZE_MAX_FRAMES}); read one body (body_column) or one clip's frames instead")
        return self.frames.host(self.name, np.arange(self.frames.num_frames))

    def __array__(self, dtype=None, copy=None):
        out = self.materialize()
        return out if dtype is None else out.astype(dtype)

    def __jax_array__(self):
        return jnp.asarray(self.materialize())

    def astype(self, dtype):
        return self.materialize().astype(dtype)

    def reshape(self, *shape):
        return self.materialize().reshape(*shape)


def normalize_like_mujoco(quat_xyzw: np.ndarray) -> np.ndarray:
    """Normalize xyzw quaternions as MuJoCo's mju_normalize4 does, in float64."""
    q = np.asarray(quat_xyzw, dtype=np.float64)[..., [3, 0, 1, 2]]
    norm = np.sqrt(((q[..., 0] * q[..., 0] + q[..., 1] * q[..., 1]) + q[..., 2] * q[..., 2]) + q[..., 3] * q[..., 3])
    fix = np.abs(norm - 1.0) > 1e-15
    inv = np.where(fix, 1.0 / np.where(norm < 1e-15, 1.0, norm), 1.0)
    q = np.where(fix[..., None], q * inv[..., None], q)
    return q[..., [1, 2, 3, 0]]


def root_fk(root_pos: np.ndarray, root_quat_xyzw: np.ndarray, joint_pos: np.ndarray):
    return np.asarray(root_pos, dtype=np.float64)[:, None, :], normalize_like_mujoco(root_quat_xyzw)[:, None, :]


def frame_edges(clip_start: np.ndarray, clip_end: np.ndarray, num_frames: int) -> np.ndarray:
    edge = np.zeros(num_frames, dtype=np.int8)
    edge[np.asarray(clip_start, dtype=np.int64)] |= FIRST
    edge[np.asarray(clip_end, dtype=np.int64) - 1] |= LAST
    return edge


def frames_from_clips(clips: Sequence[Any], starts: np.ndarray, ends: np.ndarray, model: FKModel, fps: float) -> FKFrames:
    root_pos = np.concatenate([np.asarray(c.body_pos_w[:, 0], dtype=np.float32) for c in clips])
    root_quat = np.concatenate([np.asarray(c.body_quat_w[:, 0], dtype=np.float32) for c in clips])
    joints = np.concatenate([np.asarray(c.joint_pos, dtype=np.float32) for c in clips])
    if joints.shape[1] != model.num_dof:
        raise ValueError(f"FKFrames: the clips carry {joints.shape[1]} joints, the model {model.num_dof}")
    return FKFrames(root_pos=root_pos, root_quat=root_quat, joints=joints, edge=frame_edges(starts, ends, root_pos.shape[0]), model=model,
                    fps=float(fps))


def is_fk(frames: Any) -> bool:
    return isinstance(frames, FKFrames)


def table_bytes(frames: Any) -> int:
    return int(sum(int(np.asarray(leaf).nbytes) for leaf in jax.tree.leaves(frames)))


def describe(frames: Any) -> Dict[str, Any]:
    total = table_bytes(frames)
    count = int(frames.num_frames) if is_fk(frames) else int(np.shape(frames.joint_pos)[0])
    return {"frames": count, "bytes": total, "bytes_per_frame": total / max(count, 1)}


class ConstRows:
    """Table [T, ...] whose every row is the same row, stored once."""

    def __init__(self, row: np.ndarray, count: int):
        self.row = np.ascontiguousarray(row)
        self.count = int(count)

    @property
    def shape(self) -> Tuple[int, ...]:
        return (self.count,) + self.row.shape

    @property
    def dtype(self):
        return self.row.dtype

    @property
    def ndim(self) -> int:
        return 1 + self.row.ndim

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: Any):
        time, rest = (index[0], tuple(index[1:])) if isinstance(index, tuple) else (index, ())
        if _is_traced(time):
            out = jnp.broadcast_to(jnp.asarray(self.row), jnp.shape(time) + self.row.shape)
        else:
            frames = np.arange(self.count)[time] if isinstance(time, slice) else np.asarray(time)
            if frames.size and (frames.min() < -self.count or frames.max() >= self.count):
                raise IndexError(f"ConstRows: index out of range for {self.count} rows")
            out = np.broadcast_to(self.row, np.shape(frames) + self.row.shape)
        return out[(Ellipsis,) + rest] if rest else out

    def __array__(self, dtype=None, copy=None):
        out = np.broadcast_to(self.row, self.shape)
        return np.array(out, dtype=dtype) if dtype is not None else np.array(out)

    def __jax_array__(self):
        return jnp.broadcast_to(jnp.asarray(self.row), self.shape)


def rows_or_const(rows: np.ndarray) -> Any:
    rows = np.asarray(rows)
    if rows.shape[0] and np.array_equal(rows, np.broadcast_to(rows[:1], rows.shape)):
        return ConstRows(rows[0], rows.shape[0])
    return rows
