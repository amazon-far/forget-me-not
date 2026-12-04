"""Reference motions of the tracker. All quaternions are in xyzw order."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.environments.jax.tracking.config import ClipSpec, TrackerConfig
from holosoma.utils.path import resolve_data_file_path

# Robot bodies that the motion data lacks, mapped to the body whose pose they use
FAKE_BODY_NAME_ALIASES = {
    "left_foot_contact_point": "left_ankle_roll_link",
    "right_foot_contact_point": "right_ankle_roll_link",
}

REQUIRED_KEYS = ("fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w", "body_names", "joint_names")


@dataclasses.dataclass(frozen=True)
class Clip:
    """One reference motion in the robot's joint and body order.
    Joint arrays are [T, J]. Body arrays are [T, B, 3] or [T, B, 4] in the world frame."""

    name: str
    fps: float
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    body_pos_w: np.ndarray
    body_quat_w: np.ndarray
    body_lin_vel_w: np.ndarray
    body_ang_vel_w: np.ndarray
    reversal: int = -1  # first frame of the way back, -1 if none
    replays: bool = True  # the way back mirrors the way out
    # Set for a segment: the body positions of the whole clip, way out and way back
    scene: Tuple[np.ndarray, np.ndarray | None] | None = None

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])

    def replace(self, **changes) -> Clip:
        return dataclasses.replace(self, **changes)


def _index_of(names: Sequence[str], wanted: Sequence[str], what: str) -> np.ndarray:
    missing = [name for name in wanted if name not in names]
    if missing:
        raise ValueError(f"{what} {missing} are not in the motion data ({list(names)})")
    return np.asarray([list(names).index(name) for name in wanted], dtype=np.int64)


WANDB_ARTIFACT_PREFIX = "wandb-artifact://"


def resolve_clip_file(path: str) -> str:
    if not path.startswith(WANDB_ARTIFACT_PREFIX):
        return resolve_data_file_path(path)
    ref, _, file = path[len(WANDB_ARTIFACT_PREFIX) :].rpartition("/")
    if ref.count("/") != 2 or ":" not in ref.rsplit("/", 1)[-1] or not file:
        raise ValueError(f"{path}: expected {WANDB_ARTIFACT_PREFIX}ENTITY/PROJECT/NAME:VERSION/FILE")
    cache = Path(os.environ.get("HOLOSOMA_MOTION_CACHE", str(Path.home() / ".cache" / "holosoma" / "motions"))) / ref.replace("/", "__").replace(":", "_")
    target = cache / file
    if not target.exists():
        import wandb

        wandb.Api(timeout=120).artifact(ref).download(root=str(cache))
    if not target.exists():
        raise FileNotFoundError(f"{path}: no {file} in artifact {ref}")
    return str(target)


def load_clip(path: str, robot_body_names: Sequence[str], robot_joint_names: Sequence[str], name: str | None = None) -> Clip:
    resolved = resolve_clip_file(path)
    with np.load(resolved) as data:
        missing = [key for key in REQUIRED_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"motion file {resolved} is missing {missing}; convert it to holosoma's WBT npz format")
        body_names = [str(n) for n in data["body_names"]]
        joint_names = [str(n) for n in data["joint_names"]]
        body_index = _index_of(body_names, [FAKE_BODY_NAME_ALIASES.get(n, n) for n in robot_body_names], "robot bodies")
        joint_index = _index_of(joint_names, list(robot_joint_names), "robot joints")
        if data["joint_pos"].shape[1] != len(joint_names) + 7 or data["joint_vel"].shape[1] != len(joint_names) + 6:
            raise ValueError(f"{resolved}: joint_pos / joint_vel do not carry 7 / 6 root columns before {len(joint_names)} joints")
        # The file has root columns before the joints and wxyz quaternions
        joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)[:, 7:][:, joint_index]
        joint_vel = np.asarray(data["joint_vel"], dtype=np.float32)[:, 6:][:, joint_index]
        body_pos = np.asarray(data["body_pos_w"], dtype=np.float32)[:, body_index]
        body_quat = np.asarray(data["body_quat_w"], dtype=np.float32)[:, :, [1, 2, 3, 0]][:, body_index]
        body_lin_vel = np.asarray(data["body_lin_vel_w"], dtype=np.float32)[:, body_index]
        body_ang_vel = np.asarray(data["body_ang_vel_w"], dtype=np.float32)[:, body_index]
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    stem = path.rsplit("/", 1)[-1].removesuffix(".npz")
    return Clip(
        name=name or stem,
        fps=fps,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        body_pos_w=body_pos,
        body_quat_w=body_quat,
        body_lin_vel_w=body_lin_vel,
        body_ang_vel_w=body_ang_vel,
    )


def _quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def _conjugate_xyzw(q: np.ndarray) -> np.ndarray:
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def rotation_vector(q: np.ndarray) -> np.ndarray:
    q = np.where(q[..., 3:4] < 0.0, -q, q)
    vec = q[..., :3]
    sin_half = np.linalg.norm(vec, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, q[..., 3])
    scale = np.where(sin_half > 1e-12, angle / np.maximum(sin_half, 1e-12), 2.0)
    return vec * scale[..., None]


def world_angular_velocity(quat: np.ndarray, fps: float) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    if quat.shape[0] < 2:
        return np.zeros(quat.shape[:-1] + (3,))
    omega = np.empty(quat.shape[:-1] + (3,))
    if quat.shape[0] > 2:
        omega[1:-1] = rotation_vector(_quat_mul_xyzw(quat[2:], _conjugate_xyzw(quat[:-2]))) * (fps / 2.0)
    omega[0] = rotation_vector(_quat_mul_xyzw(quat[1], _conjugate_xyzw(quat[0]))) * fps
    omega[-1] = rotation_vector(_quat_mul_xyzw(quat[-1], _conjugate_xyzw(quat[-2]))) * fps
    return omega


def recompute_velocities(clip: Clip) -> Clip:
    if clip.num_frames < 2:
        zeros = np.zeros_like
        return clip.replace(joint_vel=zeros(clip.joint_vel), body_lin_vel_w=zeros(clip.body_lin_vel_w), body_ang_vel_w=zeros(clip.body_ang_vel_w))
    spacing = 1.0 / clip.fps
    return clip.replace(
        joint_vel=np.gradient(clip.joint_pos.astype(np.float64), spacing, axis=0).astype(np.float32),
        body_lin_vel_w=np.gradient(clip.body_pos_w.astype(np.float64), spacing, axis=0).astype(np.float32),
        body_ang_vel_w=world_angular_velocity(clip.body_quat_w, clip.fps).astype(np.float32),
    )


def reverse_clip(clip: Clip, name: str | None = None) -> Clip:
    return clip.replace(
        name=name or f"{clip.name}_reverse",
        joint_pos=clip.joint_pos[::-1].copy(),
        joint_vel=-clip.joint_vel[::-1],
        body_pos_w=clip.body_pos_w[::-1].copy(),
        body_quat_w=clip.body_quat_w[::-1].copy(),
        body_lin_vel_w=-clip.body_lin_vel_w[::-1],
        body_ang_vel_w=-clip.body_ang_vel_w[::-1],
        reversal=-1,
    )


def hold_last_frame(clip: Clip, frames: int) -> Clip:
    def repeat(array: np.ndarray) -> np.ndarray:
        return np.repeat(array[-1:], frames, axis=0)

    return clip.replace(
        name=f"{clip.name}_hold",
        joint_pos=repeat(clip.joint_pos),
        joint_vel=np.zeros_like(repeat(clip.joint_vel)),
        body_pos_w=repeat(clip.body_pos_w),
        body_quat_w=repeat(clip.body_quat_w),
        body_lin_vel_w=np.zeros_like(repeat(clip.body_lin_vel_w)),
        body_ang_vel_w=np.zeros_like(repeat(clip.body_ang_vel_w)),
        reversal=-1,
    )


def concatenate(clips: Sequence[Clip], name: str) -> Clip:
    fields = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
    return clips[0].replace(name=name, reversal=-1, **{field: np.concatenate([getattr(c, field) for c in clips], axis=0) for field in fields})


def round_trip(clip: Clip, stand_frames: int, name: str | None = None) -> Clip:
    parts = [clip] + ([hold_last_frame(clip, stand_frames)] if stand_frames > 0 else []) + [reverse_clip(clip)]
    trip = concatenate(parts, name or f"{clip.name}_round_trip")
    return trip.replace(reversal=clip.num_frames + stand_frames)


def cut_clip(clip: Clip, start: int, end: int) -> Clip:
    if not 0 <= start < end <= clip.num_frames:
        raise ValueError(f"cut [{start}, {end}) is outside the clip's {clip.num_frames} frames")
    fields = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
    return clip.replace(reversal=-1, **{field: getattr(clip, field)[start:end].copy() for field in fields})


def _yaw(quat_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = (quat_xyzw[..., i] for i in range(4))
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def _slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        out = a[None] + t[:, None] * (b - a)[None]
    else:
        theta = np.arccos(dot)
        out = (np.sin((1.0 - t) * theta)[:, None] * a[None] + np.sin(t * theta)[:, None] * b[None]) / np.sin(theta)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def chain_clip(clip: Clip, copies: int, blend_frames: int, fk, root_body: int = 0, in_place: bool = False) -> Clip:
    """Return the clip copies times in a row. Each copy starts at the end pose of the one before.
    blend_frames frames around each seam are blended. fk gives the body poses there:
    fk(root_pos [F, 3], root_quat [F, 4], joint_pos [F, J]) -> pos [F, B, 3], quat [F, B, 4]"""
    if copies <= 1:
        return clip
    pos0, yaw0 = clip.body_pos_w[0, root_body, :2].astype(np.float64), float(_yaw(clip.body_quat_w[0, root_body].astype(np.float64)))
    parts = [clip]
    for _ in range(copies - 1):
        last = parts[-1]
        end_pos = last.body_pos_w[-1, root_body, :2].astype(np.float64)
        dyaw = float(_yaw(last.body_quat_w[-1, root_body].astype(np.float64))) - yaw0
        c, s_ = np.cos(dyaw), np.sin(dyaw)
        rotation = np.array([[c, -s_], [s_, c]])
        body_pos = clip.body_pos_w.astype(np.float64).copy()
        body_pos[..., :2] = (body_pos[..., :2] - pos0) @ rotation.T + end_pos
        body_quat = _quat_mul(np.broadcast_to(_yaw_quat(dyaw), clip.body_quat_w.shape), clip.body_quat_w.astype(np.float64))
        parts.append(clip.replace(body_pos_w=body_pos.astype(np.float32), body_quat_w=body_quat.astype(np.float32)))
    chained = concatenate(parts, clip.name)
    if blend_frames <= 0:
        return chained
    body_pos = chained.body_pos_w.astype(np.float64).copy()
    body_quat = chained.body_quat_w.astype(np.float64).copy()
    joint_pos = chained.joint_pos.astype(np.float64).copy()
    half = blend_frames // 2
    for seam in range(clip.num_frames, chained.num_frames, clip.num_frames):
        before, after = seam - half - 1, seam + half
        if before < 0 or after >= chained.num_frames:
            raise ValueError(f"chain: a blend of {blend_frames} frames does not fit a clip of {clip.num_frames}")
        window = np.arange(before + 1, after)
        linear = (window - before) / float(after - before)
        smooth = linear * linear * (3.0 - 2.0 * linear)
        root_pos, root_quat = _seam_root(body_pos, body_quat, window, before, after, linear, smooth, root_body, in_place)
        joints = joint_pos[before][None] + smooth[:, None] * (joint_pos[after] - joint_pos[before])[None]
        new_pos, new_quat = fk(root_pos, root_quat, joints)
        # Add the offset of the data from the forward kinematics so the blend meets the data
        edge_pos, edge_quat = fk(body_pos[[before, after], root_body], body_quat[[before, after], root_body], joint_pos[[before, after]])
        residual = body_pos[[before, after]] - edge_pos
        new_pos = new_pos + residual[0][None] + linear[:, None, None] * (residual[1] - residual[0])[None]
        conj = edge_quat * np.array([-1.0, -1.0, -1.0, 1.0])
        turn = _quat_mul(body_quat[[before, after]], conj)
        for b in range(new_quat.shape[1]):
            correction = _slerp(turn[0, b], turn[1, b], linear)
            new_quat[:, b] = _quat_mul(correction, new_quat[:, b])
        body_pos[window], body_quat[window], joint_pos[window] = new_pos, new_quat, joints
    return chained.replace(body_pos_w=body_pos.astype(np.float32), body_quat_w=body_quat.astype(np.float32), joint_pos=joint_pos.astype(np.float32))


def moved_clip(clip: Clip, pos_xy: np.ndarray, yaw: float, root_body: int = 0) -> Clip:
    """Move and turn the clip so its first root pose is at pos_xy with the heading yaw."""
    pos0 = clip.body_pos_w[0, root_body, :2].astype(np.float64)
    dyaw = float(yaw) - float(_yaw(clip.body_quat_w[0, root_body].astype(np.float64)))
    c, s_ = np.cos(dyaw), np.sin(dyaw)
    rotation = np.array([[c, -s_], [s_, c]])
    body_pos = clip.body_pos_w.astype(np.float64).copy()
    body_pos[..., :2] = (body_pos[..., :2] - pos0) @ rotation.T + np.asarray(pos_xy, dtype=np.float64)
    body_quat = _quat_mul(np.broadcast_to(_yaw_quat(dyaw), clip.body_quat_w.shape), clip.body_quat_w.astype(np.float64))
    lin, ang = clip.body_lin_vel_w.astype(np.float64).copy(), clip.body_ang_vel_w.astype(np.float64).copy()
    lin[..., :2] = lin[..., :2] @ rotation.T
    ang[..., :2] = ang[..., :2] @ rotation.T
    return clip.replace(body_pos_w=body_pos.astype(np.float32), body_quat_w=body_quat.astype(np.float32),
                        body_lin_vel_w=lin.astype(np.float32), body_ang_vel_w=ang.astype(np.float32))


def _seam_root(body_pos: np.ndarray, body_quat: np.ndarray, window: np.ndarray, before: int, after: int, linear: np.ndarray,
               smooth: np.ndarray, root_body: int = 0, in_place: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    root_pos = body_pos[before, root_body][None] + linear[:, None] * (body_pos[after, root_body] - body_pos[before, root_body])[None]
    if not in_place:
        return root_pos, _slerp(body_quat[before, root_body], body_quat[after, root_body], smooth)
    own_pos, own_quat = body_pos[window, root_body], body_quat[window, root_body]
    root_pos = np.concatenate([own_pos[:, :2], root_pos[:, 2:3]], axis=-1)
    ends = [body_quat[i, root_body] for i in (before, after)]
    tilt = [_quat_mul(_yaw_quat(-float(_yaw(q))), q) for q in ends]
    own_yaw = _yaw(own_quat)
    zero = np.zeros_like(own_yaw)
    heading = np.stack([zero, zero, np.sin(own_yaw / 2.0), np.cos(own_yaw / 2.0)], axis=-1)
    return root_pos, _quat_mul(heading, _slerp(tilt[0], tilt[1], smooth))


def _blend_between(body_pos: np.ndarray, body_quat: np.ndarray, joint_pos: np.ndarray, before: int, after: int, fk, root_body: int = 0,
                   in_place: bool = False) -> None:
    """Replace the frames between before and after by the seam blend. The arrays change in place."""
    window = np.arange(before + 1, after)
    linear = (window - before) / float(after - before)
    smooth = linear * linear * (3.0 - 2.0 * linear)
    root_pos, root_quat = _seam_root(body_pos, body_quat, window, before, after, linear, smooth, root_body, in_place)
    joints = joint_pos[before][None] + smooth[:, None] * (joint_pos[after] - joint_pos[before])[None]
    new_pos, new_quat = fk(root_pos, root_quat, joints)
    edge_pos, edge_quat = fk(body_pos[[before, after], root_body], body_quat[[before, after], root_body], joint_pos[[before, after]])
    residual = body_pos[[before, after]] - edge_pos
    new_pos = new_pos + residual[0][None] + linear[:, None, None] * (residual[1] - residual[0])[None]
    conj = edge_quat * np.array([-1.0, -1.0, -1.0, 1.0])
    turn = _quat_mul(body_quat[[before, after]], conj)
    for b in range(new_quat.shape[1]):
        correction = _slerp(turn[0, b], turn[1, b], linear)
        new_quat[:, b] = _quat_mul(correction, new_quat[:, b])
    body_pos[window], body_quat[window], joint_pos[window] = new_pos, new_quat, joints


def out_back_clip(base: Clip, spec: ClipSpec, load, fk, root_body: int = 0) -> Clip:
    """Build the out_back clip: the way out, a blend, the stand, and the way back from spec.back."""
    fps = base.fps
    pieces, last = [], base
    for piece_spec in spec.back:
        source = load(piece_spec.get("file") or spec.file)
        piece = cut_clip(source, int(round(float(piece_spec["start_s"]) * fps)), int(round(float(piece_spec["end_s"]) * fps)))
        if piece_spec.get("reverse", True):
            piece = reverse_clip(piece)
        if piece_spec.get("align", "continue") == "continue":
            piece = moved_clip(piece, last.body_pos_w[-1, root_body, :2], float(_yaw(last.body_quat_w[-1, root_body].astype(np.float64))), root_body)
        pieces.append(piece.replace(reversal=-1))
        last = piece
    blend = int(round(spec.back_blend_s * fps))
    back = concatenate(pieces, f"{base.name}_back")
    if len(pieces) > 1:
        body_pos, body_quat, joint_pos = (back.body_pos_w.astype(np.float64).copy(), back.body_quat_w.astype(np.float64).copy(),
                                          back.joint_pos.astype(np.float64).copy())
        half, seam = blend // 2, 0
        for piece in pieces[:-1]:
            seam += piece.num_frames
            before, after = seam - half - 1, seam + half
            if before < 0 or after >= back.num_frames:
                raise ValueError(f"out_back: a seam blend of {blend} frames does not fit the pieces of {base.name}")
            _blend_between(body_pos, body_quat, joint_pos, before, after, fk, root_body, in_place=bool(spec.seam_in_place))
        back = back.replace(body_pos_w=body_pos.astype(np.float32), body_quat_w=body_quat.astype(np.float32), joint_pos=joint_pos.astype(np.float32))
    ends = concatenate([cut_clip(base, base.num_frames - 1, base.num_frames), *([cut_clip(back, 0, 1)] * (blend + 1))], "ends")
    body_pos, body_quat, joint_pos = ends.body_pos_w.astype(np.float64).copy(), ends.body_quat_w.astype(np.float64).copy(), ends.joint_pos.astype(np.float64).copy()
    _blend_between(body_pos, body_quat, joint_pos, 0, blend + 1, fk, root_body)
    transition = cut_clip(ends.replace(body_pos_w=body_pos.astype(np.float32), body_quat_w=body_quat.astype(np.float32), joint_pos=joint_pos.astype(np.float32)), 1, blend + 1)
    stand_frames = int(round(spec.stand_s * fps))
    parts = [base, transition] + ([hold_last_frame(reverse_clip(back), stand_frames)] if stand_frames > 0 else []) + [back]
    clip = concatenate(parts, base.name)
    return clip.replace(reversal=base.num_frames + blend + stand_frames, replays=False)


def turned_clip(clip: Clip, extra_yaw: float, root_body: int = 0) -> Clip:
    """Return the clip with extra_yaw radians more turn, which grows smoothly over the clip."""
    frames = clip.num_frames
    linear = np.arange(frames, dtype=np.float64) / max(frames - 1, 1)
    angle = float(extra_yaw) * linear * linear * (3.0 - 2.0 * linear)
    c, s_ = np.cos(angle), np.sin(angle)
    body_pos = clip.body_pos_w.astype(np.float64).copy()
    root = body_pos[:, root_body : root_body + 1, :2].copy()
    rel = body_pos[..., :2] - root
    body_pos[..., 0] = c[:, None] * rel[..., 0] - s_[:, None] * rel[..., 1] + root[..., 0]
    body_pos[..., 1] = s_[:, None] * rel[..., 0] + c[:, None] * rel[..., 1] + root[..., 1]
    turn = np.stack([np.zeros_like(angle), np.zeros_like(angle), np.sin(angle / 2.0), np.cos(angle / 2.0)], axis=-1)
    body_quat = _quat_mul(np.broadcast_to(turn[:, None], clip.body_quat_w.shape), clip.body_quat_w.astype(np.float64))
    return clip.replace(body_pos_w=body_pos.astype(np.float32), body_quat_w=body_quat.astype(np.float32))


def sequence_clip(spec: ClipSpec, load, fk, root_body: int = 0) -> Tuple[Clip, list]:
    """Build the clip of ClipSpec.pieces and the last frame of each piece before its hold."""
    if any(piece.get("carry") or piece.get("pose") is not None or piece.get("chord_deg") is not None for piece in spec.pieces):
        raise ValueError(f"{spec.label}: carry, pose and chord_deg pieces are the box chain's (tracking/box_reference_sequence.py, the box tracker)")
    segments, seams, last, reversal, piece_ends = [], [], None, -1, []
    blend = None
    for piece_spec in spec.pieces:
        source = load(piece_spec.get("file") or spec.file)
        fps = source.fps
        blend = int(round(spec.chain_blend_s * fps)) if blend is None else blend
        piece = cut_clip(source, int(round(float(piece_spec["start_s"]) * fps)), int(round(float(piece_spec["end_s"]) * fps)))
        if piece_spec.get("reverse", False):
            piece = reverse_clip(piece)
        if int(piece_spec.get("chain", 1)) > 1:
            piece = chain_clip(piece, int(piece_spec["chain"]), blend, fk, root_body, in_place=bool(spec.seam_in_place))
        if float(piece_spec.get("extra_yaw_deg", 0.0)) != 0.0:
            piece = turned_clip(piece, np.radians(float(piece_spec["extra_yaw_deg"])), root_body)
        if last is not None:
            piece = moved_clip(piece, last.body_pos_w[-1, root_body, :2], float(_yaw(last.body_quat_w[-1, root_body].astype(np.float64))), root_body)
            seams.append(sum(segment.num_frames for segment in segments))
        segments.append(piece.replace(reversal=-1))
        piece_ends.append(sum(segment.num_frames for segment in segments) - 1)
        half = blend // 2
        if piece_spec.get("wait"):
            stand = int(round(spec.stand_s * fps))
            segments.append(hold_last_frame(piece, stand + half))
            reversal = sum(segment.num_frames for segment in segments) - half
        elif float(piece_spec.get("hold_s", 0.0)) > 0.0:
            segments.append(hold_last_frame(piece, int(round(float(piece_spec["hold_s"]) * fps))))
        last = piece
    clip = concatenate(segments, spec.label)
    if seams and blend:
        body_pos, body_quat, joint_pos = clip.body_pos_w.astype(np.float64).copy(), clip.body_quat_w.astype(np.float64).copy(), clip.joint_pos.astype(np.float64).copy()
        half = blend // 2
        for seam in seams:
            before, after = seam - half - 1, seam + half
            if before < 0 or after >= clip.num_frames:
                raise ValueError(f"pieces: a seam blend of {blend} frames does not fit the pieces of {spec.label}")
            _blend_between(body_pos, body_quat, joint_pos, before, after, fk, root_body, in_place=bool(spec.seam_in_place))
        clip = clip.replace(body_pos_w=body_pos.astype(np.float32), body_quat_w=body_quat.astype(np.float32), joint_pos=joint_pos.astype(np.float32))
    return clip.replace(reversal=reversal, replays=reversal < 0), piece_ends


def axis_clip(clip: Clip, end_frame: int, root_body: int = 0) -> Clip:
    """Move the clip so it starts at the origin and the line to end_frame points along +x."""
    start = clip.body_pos_w[0, root_body, :2].astype(np.float64)
    chord = clip.body_pos_w[end_frame, root_body, :2].astype(np.float64) - start
    heading = float(np.arctan2(chord[1], chord[0]))
    yaw0 = float(_yaw(clip.body_quat_w[0, root_body].astype(np.float64)))
    return moved_clip(clip, np.zeros(2), yaw0 - heading, root_body).replace(reversal=clip.reversal, replays=clip.replays)


def build_clip(spec: ClipSpec, robot_body_names: Sequence[str], robot_joint_names: Sequence[str], recompute: bool, fk=None) -> Clip:
    loaded = {}

    def load(file: str) -> Clip:
        if file not in loaded:
            if file.startswith("bones:"):
                from forget_me_not.environments.jax.tracking import bones as bones_module

                loaded[file] = bones_module.load_bones_clip(file, robot_body_names, robot_joint_names, fk)
            else:
                loaded[file] = load_clip(file, robot_body_names, robot_joint_names)
        return loaded[file]

    piece_ends = None
    if spec.pieces:
        if fk is None:
            raise ValueError("ClipSpec.pieces needs the robot model's forward kinematics (build_library's fk)")
        base, piece_ends = sequence_clip(spec, load, fk)
    else:
        base = load(spec.file)
    if not spec.pieces and (spec.start_s > 0.0 or spec.end_s is not None):
        end = base.num_frames if spec.end_s is None else int(round(spec.end_s * base.fps))
        base = cut_clip(base, int(round(spec.start_s * base.fps)), end)
    if spec.chain > 1:
        if fk is None:
            raise ValueError("ClipSpec.chain needs the robot model's forward kinematics (build_library's fk)")
        base = chain_clip(base, spec.chain, int(round(spec.chain_blend_s * base.fps)), fk, in_place=bool(spec.seam_in_place))
    if spec.axis == "x":
        base = axis_clip(base, base.num_frames - 1 if piece_ends is None else piece_ends[spec.axis_piece])
    if spec.lead_s > 0.0:
        # Hold the first frame, which is the last frame of the reversed clip
        lead = hold_last_frame(reverse_clip(base), int(round(spec.lead_s * base.fps)))
        reversal = base.reversal
        base = concatenate([lead, base], base.name).replace(reversal=reversal + lead.num_frames if reversal >= 0 else -1, replays=base.replays)
    if spec.mode == "forward":
        clip = base
    elif spec.mode == "reverse":
        clip = reverse_clip(base)
    elif spec.mode == "out_back":
        if fk is None:
            raise ValueError("ClipSpec mode out_back needs the robot model's forward kinematics (build_library's fk)")
        clip = out_back_clip(base, spec, load, fk)
    else:
        clip = round_trip(base, int(round(spec.stand_s * base.fps)))
    clip = clip.replace(name=spec.label)
    if spec.segment is not None:
        clip = segment_clip(clip, spec.segment, spec.stand_s if (spec.mode in ("round_trip", "out_back") or any(p.get("wait") for p in spec.pieces)) else 0.0,
                            keep_stand=spec.segment_stand)
    return recompute_velocities(clip) if recompute else clip


def segment_clip(clip: Clip, segment: Tuple[float, float], stand_s: float = 0.0, keep_stand: bool = False) -> Clip:
    """Cut the clip to [start_s, end_s) without moving it. Clip.scene keeps the whole clip's path.
    stand_s: stand before the reversal. keep_stand: the cut keeps that stand and the reversal."""
    a, b = int(round(float(segment[0]) * clip.fps)), min(int(round(float(segment[1]) * clip.fps)), clip.num_frames)
    if clip.reversal >= 0:
        out_end = max(2, clip.reversal - int(round(stand_s * clip.fps)))
        out, back = clip.body_pos_w[:out_end].copy(), (None if clip.replays else clip.body_pos_w[clip.reversal:].copy())
    else:
        out, back = clip.body_pos_w.copy(), None
    if keep_stand:
        stand = int(round(stand_s * clip.fps))
        if clip.reversal < 0 or clip.reversal - stand < a or clip.reversal + 2 > b:
            raise ValueError(f"{clip.name}: segment {segment} must hold the whole stand ({stand} frames before the reversal at "
                             f"frame {clip.reversal}) and two frames after it")
        return cut_clip(clip, a, b).replace(scene=(out, back), reversal=clip.reversal - a, replays=clip.replays)
    return cut_clip(clip, a, b).replace(scene=(out, back), replays=True)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MotionFrames:
    joint_pos: jax.Array
    joint_vel: jax.Array
    body_pos_w: jax.Array
    body_quat_w: jax.Array
    body_lin_vel_w: jax.Array
    body_ang_vel_w: jax.Array


@dataclasses.dataclass(frozen=True)
class MotionLibrary:
    """The clips of one tracker end to end, with the frames on the device.
    frame_clip and start_allowed hold one value per frame, the other arrays one value per clip."""

    clips: Tuple[Clip, ...]
    frames: MotionFrames
    fps: float
    clip_start: np.ndarray
    clip_end: np.ndarray  # one past the last frame
    clip_reversal: np.ndarray  # first frame of the way back, -1 if none
    start_last: np.ndarray  # last frame that an episode may start on
    frame_clip: np.ndarray
    start_allowed: np.ndarray
    clip_stand: np.ndarray | None = None  # number of stand frames
    clip_replays: np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return int(self.frame_clip.shape[0])

    @property
    def num_clips(self) -> int:
        return len(self.clips)

    @property
    def clip_names(self) -> Tuple[str, ...]:
        return tuple(clip.name for clip in self.clips)


def build_library(
    tracker: TrackerConfig, robot_body_names: Sequence[str], robot_joint_names: Sequence[str], dt: float,
    fk=None,
) -> MotionLibrary:
    clips = tuple(build_clip(spec, robot_body_names, robot_joint_names, tracker.recompute_velocities, fk=fk) for spec in tracker.clips)
    return assemble_library(tracker, clips, tracker.clips, dt)


def assemble_library(tracker: TrackerConfig, clips: Sequence[Clip], specs: Sequence[ClipSpec], dt: float, frames_builder=None) -> MotionLibrary:
    clips = tuple(clips)
    for clip in clips:
        if abs(clip.fps * dt - 1.0) > 1e-6:
            raise ValueError(f"clip {clip.name} is at {clip.fps} fps but the control step is {dt} s ({1.0 / dt} Hz)")
        if clip.num_frames < 3:
            raise ValueError(f"clip {clip.name} has {clip.num_frames} frames; a tracker needs at least 3")
    lengths = np.asarray([clip.num_frames for clip in clips], dtype=np.int64)
    ends = np.cumsum(lengths)
    starts = ends - lengths
    reversal = np.asarray([start + clip.reversal if clip.reversal >= 0 else -1 for start, clip in zip(starts, clips)], dtype=np.int64)
    stand = np.asarray([int(round(spec.stand_s * clip.fps))
                        if ((spec.mode in ("round_trip", "out_back") or any(piece.get("wait") for piece in spec.pieces)) and clip.reversal >= 0) else 0
                        for spec, clip in zip(specs, clips)], dtype=np.int64)
    # An episode starts in the first start_fraction of the way out and never on the last two frames
    start_last = []
    for start, end, back, hold in zip(starts, ends, reversal, stand):
        span = (back - start) if back >= 0 else (end - start)
        if tracker.stand_draw_s is not None and back >= 0:
            span = back - hold - start
        last = start + int(np.floor(tracker.start_fraction * (span - 1)))
        start_last.append(min(last, end - 2))
    start_last = np.asarray(start_last, dtype=np.int64)
    frame_clip = np.repeat(np.arange(len(clips)), lengths)
    frame_index = np.arange(int(ends[-1]))
    start_allowed = frame_index <= start_last[frame_clip]
    if frames_builder is not None:
        frames = frames_builder(clips, starts, ends)
    else:
        frames = _motion_frames(clips)
    return MotionLibrary(
        clips=clips,
        frames=frames,
        fps=float(clips[0].fps),
        clip_start=starts.astype(np.int32),
        clip_end=ends.astype(np.int32),
        clip_reversal=reversal.astype(np.int32),
        start_last=start_last.astype(np.int32),
        frame_clip=frame_clip.astype(np.int32),
        start_allowed=start_allowed,
        clip_stand=stand.astype(np.int32),
        clip_replays=np.asarray([clip.replays for clip in clips], dtype=bool),
    )


def _motion_frames(clips: Sequence[Clip]) -> MotionFrames:
    return MotionFrames(
        joint_pos=jnp.asarray(np.concatenate([c.joint_pos for c in clips])),
        joint_vel=jnp.asarray(np.concatenate([c.joint_vel for c in clips])),
        body_pos_w=jnp.asarray(np.concatenate([c.body_pos_w for c in clips])),
        body_quat_w=jnp.asarray(np.concatenate([c.body_quat_w for c in clips])),
        body_lin_vel_w=jnp.asarray(np.concatenate([c.body_lin_vel_w for c in clips])),
        body_ang_vel_w=jnp.asarray(np.concatenate([c.body_ang_vel_w for c in clips])),
    )
