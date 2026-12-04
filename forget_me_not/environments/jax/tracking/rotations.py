"""Quaternion helpers. All quaternions are in xyzw order."""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp


def norm(vec: jax.Array, axis: int = -1, keepdims: bool = False) -> jax.Array:
    return jnp.sqrt(jnp.sum(vec * vec, axis=axis, keepdims=keepdims))


def normalize(quat: jax.Array, eps: float = 1e-9) -> jax.Array:
    return quat / jnp.maximum(norm(quat, keepdims=True), eps)


def cross(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.stack(
        [a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]],
        axis=-1,
    )


def quat_mul(a: jax.Array, b: jax.Array) -> jax.Array:
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - x1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return jnp.stack([x, y, z, w], axis=-1)


def quat_conjugate(quat: jax.Array) -> jax.Array:
    return jnp.concatenate([-quat[..., :3], quat[..., 3:]], axis=-1)


def quat_apply(quat: jax.Array, vec: jax.Array) -> jax.Array:
    xyz = quat[..., :3]
    w = quat[..., 3:]
    t = cross(xyz, vec) * 2.0
    return vec + w * t + cross(xyz, t)


def quat_rotate_inverse(quat: jax.Array, vec: jax.Array) -> jax.Array:
    q_w = quat[..., 3:4]
    q_vec = quat[..., :3]
    a = vec * (2.0 * q_w**2 - 1.0)
    b = cross(q_vec, vec) * q_w * 2.0
    c = q_vec * jnp.sum(q_vec * vec, axis=-1, keepdims=True) * 2.0
    return a - b + c


def yaw_quat(quat: jax.Array) -> jax.Array:
    qx, qy, qz, qw = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    yaw = jnp.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    zeros = jnp.zeros_like(yaw)
    return normalize(jnp.stack([zeros, zeros, jnp.sin(yaw / 2), jnp.cos(yaw / 2)], axis=-1))


def quat_to_angle(quat: jax.Array) -> jax.Array:
    quat = quat * (1.0 - 2.0 * (quat[..., 3:4] < 0.0))
    mag = norm(quat[..., :3])
    return 2.0 * jnp.arctan2(mag, quat[..., 3])


def quat_error_magnitude(q1: jax.Array, q2: jax.Array) -> jax.Array:
    return quat_to_angle(quat_mul(q1, quat_conjugate(q2)))


def quaternion_to_matrix(quat: jax.Array) -> jax.Array:
    i, j, k, r = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    two_s = 2.0 / jnp.sum(quat * quat, axis=-1)
    rows = (
        (1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r)),
        (two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r)),
        (two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)),
    )
    return jnp.stack([jnp.stack(row, axis=-1) for row in rows], axis=-2)


def rot6d(quat: jax.Array) -> jax.Array:
    """Return the first two columns of the rotation matrix, row-major. Shape [..., 6]."""
    mat = quaternion_to_matrix(quat)
    return mat[..., :2].reshape(mat.shape[:-2] + (6,))


def subtract_frame_transforms(t01: jax.Array, q01: jax.Array, t02: jax.Array, q02: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return frame 2 in frame 1 as a position and a quaternion."""
    q10 = quat_conjugate(q01)
    return quat_apply(q10, t02 - t01), quat_mul(q10, q02)


def quat_from_euler_xyz(roll: jax.Array, pitch: jax.Array, yaw: jax.Array) -> jax.Array:
    cy, sy = jnp.cos(yaw * 0.5), jnp.sin(yaw * 0.5)
    cr, sr = jnp.cos(roll * 0.5), jnp.sin(roll * 0.5)
    cp, sp = jnp.cos(pitch * 0.5), jnp.sin(pitch * 0.5)
    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    return jnp.stack([qx, qy, qz, qw], axis=-1)
