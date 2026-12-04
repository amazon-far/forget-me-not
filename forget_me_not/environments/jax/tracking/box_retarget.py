"""Retarget a reference motion with a box to another box size, and load the motion datasets."""

from __future__ import annotations

import dataclasses
from typing import Dict, Sequence, Tuple

import mujoco
import numpy as np

from forget_me_not.environments.jax.tracking.motion import Clip, recompute_velocities

ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )


def mat_to_quat_wxyz(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float64)
    flat = mat.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4))
    for index, m in enumerate(flat):
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, m.reshape(-1))
        out[index] = quat if quat[0] >= 0 else -quat
    return out.reshape(mat.shape[:-2] + (4,))


@dataclasses.dataclass(frozen=True)
class BoxPath:
    """Pose of the box frame in the world at every frame, and the half sizes of the box."""

    pos: np.ndarray
    quat: np.ndarray  # wxyz
    half: np.ndarray

    def matrices(self) -> np.ndarray:
        return quat_wxyz_to_mat(self.quat)


def load_box_path(path: str, offset_pos: Sequence[float], offset_quat_wxyz: Sequence[float], half: Sequence[float],
                  frames: np.ndarray | None = None) -> BoxPath:
    from forget_me_not.environments.jax.tracking.motion import resolve_clip_file

    with np.load(resolve_clip_file(path)) as data:
        if "object_pos_w" not in data.files:
            raise ValueError(f"{path} has no object_pos_w: a box clip needs the retargeter's object (the *_w_obj.npz)")
        obj_pos = np.asarray(data["object_pos_w"], dtype=np.float64)
        obj_quat = np.asarray(data["object_quat_w"], dtype=np.float64)
    if frames is not None:
        obj_pos, obj_quat = obj_pos[frames], obj_quat[frames]
    rot = quat_wxyz_to_mat(obj_quat)
    offset_rot = quat_wxyz_to_mat(np.asarray(offset_quat_wxyz))
    box_rot = np.einsum("tij,jk->tik", rot, offset_rot)
    box_pos = obj_pos + np.einsum("tij,j->ti", rot, np.asarray(offset_pos, dtype=np.float64))
    return BoxPath(pos=box_pos, quat=mat_to_quat_wxyz(box_rot), half=np.asarray(half, dtype=np.float64))


def box_path_from_pose(obj_pos: np.ndarray, obj_quat_wxyz: np.ndarray, offset_pos: Sequence[float], offset_quat_wxyz: Sequence[float],
                       half: Sequence[float]) -> BoxPath:
    rot = quat_wxyz_to_mat(np.asarray(obj_quat_wxyz, dtype=np.float64))
    offset_rot = quat_wxyz_to_mat(np.asarray(offset_quat_wxyz))
    box_rot = np.einsum("tij,jk->tik", rot, offset_rot)
    box_pos = np.asarray(obj_pos, dtype=np.float64) + np.einsum("tij,j->ti", rot, np.asarray(offset_pos, dtype=np.float64))
    return BoxPath(pos=box_pos, quat=mat_to_quat_wxyz(box_rot), half=np.asarray(half, dtype=np.float64))


def _axis_angle_mat(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    k = np.zeros(axis.shape[:-1] + (3, 3))
    k[..., 0, 1], k[..., 0, 2], k[..., 1, 2] = -axis[..., 2], axis[..., 1], -axis[..., 0]
    k = k - np.swapaxes(k, -1, -2)
    s, c = np.sin(angle)[..., None, None], np.cos(angle)[..., None, None]
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def seat_resting(path: BoxPath, floor_z: float = 0.0, band_m: float = 0.01, max_tilt_rad: float = 0.1, blend_frames: int = 10) -> BoxPath:
    """Put the resting box flat on the floor so that no episode starts with the box in the floor."""
    rot = path.matrices()
    pos = path.pos.astype(np.float64).copy()
    half = np.asarray(path.half, dtype=np.float64)
    vertical = np.abs(rot[:, 2, :])
    axis = np.argmax(vertical, axis=-1)
    frames = np.arange(len(pos))
    sign = np.where(rot[frames, 2, axis] < 0.0, -1.0, 1.0)
    up = rot[frames, :, axis] * sign[:, None]
    low = pos[:, 2] - np.sum(vertical * half, axis=-1)
    tilt = np.arccos(np.clip(up[:, 2], -1.0, 1.0))
    rest = (np.abs(low - floor_z) <= band_m) & (tilt <= max_tilt_rad)
    cross = np.cross(up, np.array([0.0, 0.0, 1.0]))
    norm = np.linalg.norm(cross, axis=-1)
    turn_axis = np.where(norm[:, None] > 1e-12, cross / np.maximum(norm, 1e-12)[:, None], np.array([1.0, 0.0, 0.0]))
    lift = floor_z + half[axis] - pos[:, 2]
    rest_index = np.flatnonzero(rest) if rest.any() else np.zeros(1, dtype=np.int64)
    after = rest_index[np.clip(np.searchsorted(rest_index, frames), 0, len(rest_index) - 1)]
    before = rest_index[np.clip(np.searchsorted(rest_index, frames, side="right") - 1, 0, len(rest_index) - 1)]
    nearest = np.where(np.abs(before - frames) <= np.abs(after - frames), before, after)
    gap = np.abs(nearest - frames).astype(np.float64)
    weight = np.clip(1.0 - gap / float(blend_frames + 1), 0.0, 1.0) if blend_frames > 0 else (gap == 0).astype(np.float64)
    weight = weight * float(rest.any())
    seated_rot = _axis_angle_mat(turn_axis[nearest], tilt[nearest] * weight) @ rot
    seated_pos = pos.copy()
    seated_pos[:, 2] = pos[:, 2] + lift[nearest] * weight
    seated_low = seated_pos[:, 2] - np.sum(np.abs(seated_rot[:, 2, :]) * half, axis=-1)
    seated_pos[:, 2] += np.maximum(floor_z - seated_low, 0.0)
    return BoxPath(pos=seated_pos, quat=mat_to_quat_wxyz(seated_rot), half=half)


# OmniRetarget dataset: qpos [T, 43] is the base pose [qw, qx, qy, qz, x, y, z], the 29 joints
# in the order below and the object pose in the same form

OMNIRETARGET_PREFIX = "omniretarget:"
OMNIRETARGET_REVISION = "135259130158f1cb1799e4ab9b6566c938285fc9"
OMNIRETARGET_URL = "https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset/resolve/{revision}/{file}"
G1_29DOF_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)


def omniretarget_file(member: str) -> str:
    """Return the local path of a dataset member, in $OMNIRETARGET_DIR or in the download cache."""
    import os
    import zipfile
    from pathlib import Path

    local = os.environ.get("OMNIRETARGET_DIR")
    if local:
        path = Path(local) / member
        if not path.exists():
            raise FileNotFoundError(f"{member} is not in OMNIRETARGET_DIR={local}")
        return str(path)
    cache = Path(os.environ.get("HOLOSOMA_MOTION_CACHE", str(Path.home() / ".cache" / "holosoma" / "motions"))) / f"omniretarget_{OMNIRETARGET_REVISION[:12]}"
    path = cache / member
    if path.exists():
        return str(path)
    subset = member.split("/", 1)[0]
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"{subset}.zip"
    if not archive.exists():
        import urllib.request

        partial = cache / f"{subset}.zip.part{os.getpid()}"
        urllib.request.urlretrieve(OMNIRETARGET_URL.format(revision=OMNIRETARGET_REVISION, file=f"{subset}.zip"), str(partial))
        os.replace(partial, archive)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(cache)
    if not path.exists():
        raise FileNotFoundError(f"{member} is not in OmniRetarget_Dataset@{OMNIRETARGET_REVISION[:12]}/{subset}.zip")
    return str(path)


def _slerp_rows(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.abs(dot)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin = np.sin(theta)
    small = sin < 1e-6
    w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, sin))
    w1 = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, sin))
    out = w0 * q0 + w1 * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def resample_qpos(qpos: np.ndarray, fps_in: float, fps_out: float) -> np.ndarray:
    count = qpos.shape[0]
    duration = (count - 1) / fps_in
    times = np.arange(int(np.floor(duration * fps_out + 1e-9)) + 1) / fps_out
    x = times * fps_in
    lo = np.clip(np.floor(x).astype(int), 0, count - 1)
    hi = np.clip(lo + 1, 0, count - 1)
    frac = (x - lo)[:, None]
    out = qpos[lo] * (1.0 - frac) + qpos[hi] * frac
    for start in (0, 36):
        out[:, start : start + 4] = _slerp_rows(qpos[lo, start : start + 4], qpos[hi, start : start + 4], frac)
    return out


def load_omniretarget_clip(member: str, dof_names: Sequence[str], fk, fps_out: float, name: str):
    """Return (Clip, object pos [T, 3], object quat [T, 4] wxyz) of a dataset clip at fps_out."""
    with np.load(omniretarget_file(member)) as data:
        qpos = np.asarray(data["qpos"], dtype=np.float64)
        fps_in = float(np.asarray(data["fps"]).reshape(-1)[0])
    if qpos.shape[1] != 43:
        raise ValueError(f"{member}: qpos has {qpos.shape[1]} columns; a robot-object clip has 43")
    qpos = resample_qpos(qpos, fps_in, fps_out)
    order = np.asarray([G1_29DOF_JOINTS.index(joint) for joint in dof_names])
    joints = qpos[:, 7:36][:, order].astype(np.float32)
    root_pos = qpos[:, 4:7].astype(np.float32)
    root_quat_xyzw = qpos[:, [1, 2, 3, 0]].astype(np.float32)
    body_pos, body_quat = fk(root_pos, root_quat_xyzw, joints)
    zeros = np.zeros_like
    body_pos = np.asarray(body_pos, dtype=np.float32)
    clip = Clip(name=name, fps=float(fps_out), joint_pos=joints, joint_vel=zeros(joints), body_pos_w=body_pos,
                body_quat_w=np.asarray(body_quat, dtype=np.float32), body_lin_vel_w=zeros(body_pos), body_ang_vel_w=zeros(body_pos))
    return recompute_velocities(clip), qpos[:, 40:43], qpos[:, 36:40]


# LAFAN1 walks retargeted to the Unitree G1, used as the walks before and inside a carry

LAFAN_PREFIX = "lafan_csv:"
LAFAN_URL = "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/{name}.csv"


def lafan_file(name: str) -> str:
    """Return the local path of a LAFAN walk, in $LAFAN_CSV_DIR or in the download cache."""
    import os
    from pathlib import Path

    local = os.environ.get("LAFAN_CSV_DIR")
    if local:
        path = Path(local) / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{name}.csv is not in LAFAN_CSV_DIR={local}")
        return str(path)
    cache = Path(os.environ.get("HOLOSOMA_MOTION_CACHE", str(Path.home() / ".cache" / "holosoma" / "motions"))) / "lafan1_g1_csv"
    path = cache / f"{name}.csv"
    if not path.exists():
        import urllib.request

        cache.mkdir(parents=True, exist_ok=True)
        partial = cache / f"{name}.csv.part{os.getpid()}"
        urllib.request.urlretrieve(LAFAN_URL.format(name=name), str(partial))
        os.replace(partial, path)
    return str(path)


def load_lafan_qpos(name: str, fps_out: float) -> np.ndarray:
    """Return a LAFAN walk as qpos [T, 36] at fps_out: root wxyz, root xyz, 29 joints."""
    rows = np.loadtxt(lafan_file(name), delimiter=",", dtype=np.float64)
    if rows.shape[1] != 36:
        raise ValueError(f"{name}.csv has {rows.shape[1]} columns; a G1 29-dof retarget has 36")
    qpos = np.concatenate([rows[:, [6, 3, 4, 5]], rows[:, 0:3], rows[:, 7:36]], axis=1)
    # Pad an identity object pose so that resample_qpos applies
    padded = np.concatenate([qpos, np.tile([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (len(qpos), 1))], axis=1)
    return resample_qpos(padded, 30.0, fps_out)[:, :36]


def walk_stretches(qpos: np.ndarray, fps: float, length_m: float, max_turn_rad: float, min_speed: float = 0.5,
                   max_speed: float = 1.4, step_s: float = 1.0) -> list:
    """Return the frame windows (start, end) of forward walks of length_m within the limits."""
    xy = qpos[:, 4:6]
    w, x, y, z = (qpos[:, i] for i in range(4))
    heading = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    out = []
    step = max(int(step_s * fps), 1)
    for start in range(0, len(qpos) - 2, step):
        end = int(np.searchsorted(path, path[start] + length_m))
        if end >= len(qpos):
            break
        seconds = (end - start) / fps
        speed = length_m / max(seconds, 1e-6)
        turn = np.abs(np.angle(np.exp(1j * (heading[end] - heading[start]))))
        travel = xy[end] - xy[start]
        direction = np.arctan2(travel[1], travel[0])
        forward = np.abs(np.angle(np.exp(1j * (heading[start:end] - direction)))) < np.deg2rad(45.0)
        if min_speed <= speed <= max_speed and turn <= max_turn_rad and forward.mean() > 0.9:
            out.append((start, end))
    return out


def _qpos_clip(qpos: np.ndarray, dof_names: Sequence[str], fk, fps: float, name: str) -> Clip:
    order = np.asarray([G1_29DOF_JOINTS.index(joint) for joint in dof_names])
    joints = qpos[:, 7:36][:, order].astype(np.float32)
    root_pos = qpos[:, 4:7].astype(np.float32)
    root_quat = qpos[:, [1, 2, 3, 0]].astype(np.float32)
    body_pos, body_quat = fk(root_pos, root_quat, joints)
    body_pos = np.asarray(body_pos, dtype=np.float32)
    zeros = np.zeros_like
    return Clip(name=name, fps=float(fps), joint_pos=joints, joint_vel=zeros(joints), body_pos_w=body_pos,
                body_quat_w=np.asarray(body_quat, dtype=np.float32), body_lin_vel_w=zeros(body_pos), body_ang_vel_w=zeros(body_pos))


def with_approach(clip: Clip, box: "BoxPath", walk: Clip, blend_frames: int, fk, name: str) -> Tuple[Clip, "BoxPath"]:
    """Prepend the walk so that it ends at the first root pose of the motion, and blend the seam."""
    from forget_me_not.environments.jax.tracking import motion as motion_module

    p0 = walk.body_pos_w[0, 0, :2].astype(np.float64)
    p1 = walk.body_pos_w[-1, 0, :2].astype(np.float64)
    y0 = float(motion_module._yaw(walk.body_quat_w[0, 0].astype(np.float64)))
    y1 = float(motion_module._yaw(walk.body_quat_w[-1, 0].astype(np.float64)))
    yc = float(motion_module._yaw(clip.body_quat_w[0, 0].astype(np.float64)))
    pc = clip.body_pos_w[0, 0, :2].astype(np.float64)
    dyaw = yc - y1
    c, s_ = np.cos(dyaw), np.sin(dyaw)
    start = pc - np.array([[c, -s_], [s_, c]]) @ (p1 - p0)
    moved = motion_module.moved_clip(walk, start, y0 + dyaw)
    joined = motion_module.concatenate([moved, clip], name)
    body_pos, body_quat, joint_pos = (joined.body_pos_w.astype(np.float64).copy(), joined.body_quat_w.astype(np.float64).copy(),
                                      joined.joint_pos.astype(np.float64).copy())
    seam, half = walk.num_frames, blend_frames // 2
    before, after = max(seam - half - 1, 0), min(seam + half, joined.num_frames - 1)
    motion_module._blend_between(body_pos, body_quat, joint_pos, before, after, fk)
    joined = joined.replace(body_pos_w=body_pos.astype(np.float32), body_quat_w=body_quat.astype(np.float32), joint_pos=joint_pos.astype(np.float32))
    lead = walk.num_frames
    path = BoxPath(pos=np.concatenate([np.repeat(box.pos[:1], lead, axis=0), box.pos]), quat=np.concatenate([np.repeat(box.quat[:1], lead, axis=0), box.quat]),
                   half=box.half.copy())
    return recompute_velocities(joined), path


UPPER_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint") + tuple(f"{side}_{joint}_joint" for side in ("left", "right") for joint in ARM_JOINTS)


def carry_split(box: BoxPath, contact: np.ndarray, min_height: float = 0.3) -> int | None:
    """Return the middle frame of the longest stretch with both hands on the raised box, or None."""
    rot = box.matrices()
    low = box.pos[:, 2] - np.sum(np.abs(rot[:, 2, :]) * box.half, axis=-1)
    held = (low >= min_height) & (contact.min(axis=1) > 0.5)
    best, start = (0, 0), None
    for frame, flag in enumerate(np.concatenate([held, [False]])):
        if flag and start is None:
            start = frame
        elif not flag and start is not None:
            if frame - start > best[1] - best[0]:
                best = (start, frame)
            start = None
    if best[1] - best[0] < 10:
        return None
    return (best[0] + best[1]) // 2


def _hands_frames(body_pos: np.ndarray, body_quat_xyzw: np.ndarray, wrist_index: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Return origin [T, 3] and rotation [T, 3, 3] of the frame in which the hands hold a box.
    The origin is between the wrists, x points from right wrist to left, z is the pelvis up axis."""
    left, right = body_pos[:, wrist_index["left"]], body_pos[:, wrist_index["right"]]
    x = left - right
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    pelvis = quat_wxyz_to_mat(body_quat_xyzw[:, 0][:, [3, 0, 1, 2]])
    up = pelvis[:, :, 2]
    z = up - np.sum(up * x, axis=-1, keepdims=True) * x
    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    y = np.cross(z, x)
    return 0.5 * (left + right), np.stack([x, y, z], axis=-1)


def with_carry(clip: Clip, box: BoxPath, split: int, walk: Clip, dof_names: Sequence[str], blend_frames: int, fk, name: str,
               wrist_index: Dict[str, int]) -> Tuple[Clip, BoxPath]:
    """Insert a walk into the carry at split and keep the waist and arm pose of the motion."""
    from forget_me_not.environments.jax.tracking import motion as motion_module

    upper = np.asarray([list(dof_names).index(joint) for joint in UPPER_JOINTS])
    joints = walk.joint_pos.copy()
    joints[:, upper] = clip.joint_pos[split, upper]
    body_pos, body_quat = fk(walk.body_pos_w[:, 0], walk.body_quat_w[:, 0], joints)
    walk = walk.replace(joint_pos=joints, body_pos_w=np.asarray(body_pos, dtype=np.float32), body_quat_w=np.asarray(body_quat, dtype=np.float32))
    head = motion_module.cut_clip(clip, 0, split)
    tail = motion_module.cut_clip(clip, split, clip.num_frames)
    last_pos = head.body_pos_w[-1, 0, :2].astype(np.float64)
    last_yaw = float(motion_module._yaw(head.body_quat_w[-1, 0].astype(np.float64)))
    carried = motion_module.moved_clip(walk, last_pos, last_yaw)
    end_pos = carried.body_pos_w[-1, 0, :2].astype(np.float64)
    end_yaw = float(motion_module._yaw(carried.body_quat_w[-1, 0].astype(np.float64)))
    moved_tail = motion_module.moved_clip(tail, end_pos, end_yaw)
    joined = motion_module.concatenate([head, carried, moved_tail], name)
    positions, quats, joint_pos = (joined.body_pos_w.astype(np.float64).copy(), joined.body_quat_w.astype(np.float64).copy(), joined.joint_pos.astype(np.float64).copy())
    half = blend_frames // 2
    for seam in (head.num_frames, head.num_frames + carried.num_frames):
        before, after = max(seam - half - 1, 0), min(seam + half, joined.num_frames - 1)
        motion_module._blend_between(positions, quats, joint_pos, before, after, fk)
    joined = joined.replace(body_pos_w=positions.astype(np.float32), body_quat_w=quats.astype(np.float32), joint_pos=joint_pos.astype(np.float32))
    box_rot = box.matrices()
    dyaw = end_yaw - float(motion_module._yaw(tail.body_quat_w[0, 0].astype(np.float64)))
    c, s_ = np.cos(dyaw), np.sin(dyaw)
    turn = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    tail_pos = box.pos[split:].copy()
    tail_pos[:, :2] = (tail_pos[:, :2] - tail.body_pos_w[0, 0, :2].astype(np.float64)) @ turn[:2, :2].T + end_pos
    tail_rot = np.einsum("ij,tjk->tik", turn, box_rot[split:])
    lead = carried.num_frames
    pos = np.concatenate([box.pos[:split], np.zeros((lead, 3)), tail_pos])
    rot = np.concatenate([box_rot[:split], np.zeros((lead, 3, 3)), tail_rot])
    # Inside the inserted walk the box moves with the frame of the hands
    a = max(head.num_frames - half - 1, 0)
    b = min(head.num_frames + lead + half, joined.num_frames - 1)
    origin, frame = _hands_frames(positions, quats, wrist_index)
    rel_pos_a = frame[a].T @ (pos[a] - origin[a])
    rel_pos_b = frame[b].T @ (pos[b] - origin[b])
    rel_rot_a = frame[a].T @ rot[a]
    rel_rot_b = frame[b].T @ rot[b]
    qa, qb = mat_to_quat_wxyz(rel_rot_a[None])[0], mat_to_quat_wxyz(rel_rot_b[None])[0]
    span = np.arange(a + 1, b)
    weight = ((span - a) / float(b - a))[:, None]
    rel_pos = rel_pos_a[None] * (1.0 - weight) + rel_pos_b[None] * weight
    rel_quat = _slerp_rows(np.repeat(qa[None], len(span), axis=0), np.repeat(qb[None], len(span), axis=0), weight)
    pos[span] = origin[span] + np.einsum("tij,tj->ti", frame[span], rel_pos)
    rot[span] = np.einsum("tij,tjk->tik", frame[span], quat_wxyz_to_mat(rel_quat))
    return recompute_velocities(joined), BoxPath(pos=pos, quat=mat_to_quat_wxyz(rot), half=box.half.copy())


def moved_box_path(box: BoxPath, half: Sequence[float], axes: Tuple[int, int, int], depth_sign: float) -> BoxPath:
    """Resize the box and keep its bottom face and its face toward the robot in place."""
    grasp, depth, up = axes
    new = np.asarray(half, dtype=np.float64)
    shift_local = np.zeros(3)
    shift_local[up] = new[up] - box.half[up]
    shift_local[depth] = depth_sign * (box.half[depth] - new[depth])
    shift = np.einsum("tij,j->ti", box.matrices(), shift_local)
    return BoxPath(pos=box.pos + shift, quat=box.quat.copy(), half=new)


@dataclasses.dataclass
class ArmChain:
    body_id: int  # wrist yaw link
    qpos_addrs: np.ndarray
    dof_addrs: np.ndarray
    dof_index: np.ndarray  # index into the joints of the motion
    lower: np.ndarray
    upper: np.ndarray


class BoxRetargeter:
    def __init__(self, model: mujoco.MjModel, dof_names: Sequence[str], root_qpos: int, dof_qpos_addrs: np.ndarray, body_prefix: str,
                 palm_offset: Sequence[float], axes: Tuple[int, int, int] = (0, 1, 2), near_m: float = 0.10, far_m: float = 0.25,
                 iterations: int = 30, damping: float = 1e-3, rot_weight: float = 0.2, palm_yaw: float = 0.0):
        self.model = model
        self.data = mujoco.MjData(model)
        self.dof_names = list(dof_names)
        self.root_qpos = int(root_qpos)
        self.dof_qpos_addrs = np.asarray(dof_qpos_addrs)
        self.axes = axes
        self.near_m, self.far_m = float(near_m), float(far_m)
        self.iterations, self.damping, self.rot_weight = int(iterations), float(damping), float(rot_weight)
        self.palm_offset = np.asarray(palm_offset, dtype=np.float64)
        self.palm_yaw = float(palm_yaw)
        self.arms: Dict[str, ArmChain] = {}
        for side in ("left", "right"):
            names = [f"{side}_{joint}_joint" for joint in ARM_JOINTS]
            index = np.asarray([self.dof_names.index(name) for name in names])
            joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, body_prefix + name) for name in names]
            if min(joint_ids) < 0:
                raise ValueError(f"arm joints {names} not all in the model (prefix {body_prefix!r})")
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{body_prefix}{side}_wrist_yaw_link")
            if body < 0:
                raise ValueError(f"{body_prefix}{side}_wrist_yaw_link not in the model")
            self.arms[side] = ArmChain(
                body_id=body,
                qpos_addrs=np.asarray([model.jnt_qposadr[j] for j in joint_ids]),
                dof_addrs=np.asarray([model.jnt_dofadr[j] for j in joint_ids]),
                dof_index=index,
                lower=np.asarray([model.jnt_range[j][0] for j in joint_ids]),
                upper=np.asarray([model.jnt_range[j][1] for j in joint_ids]),
            )

    def palm_centre(self, side: str, wrist_pos: np.ndarray, wrist_rot: np.ndarray) -> np.ndarray:
        """Return the centre of the palm pad, offset to -y on the left hand and +y on the right."""
        return pad_pose(side, wrist_pos, wrist_rot, self.palm_offset, self.palm_yaw)[0]

    def _set_pose(self, root_pos: np.ndarray, root_quat_xyzw: np.ndarray, joint_pos: np.ndarray) -> None:
        data = self.data
        data.qpos[:] = self.model.qpos0
        data.qpos[self.root_qpos : self.root_qpos + 3] = root_pos
        data.qpos[self.root_qpos + 3 : self.root_qpos + 7] = np.asarray(root_quat_xyzw)[[3, 0, 1, 2]]
        data.qpos[self.dof_qpos_addrs] = joint_pos

    def _solve_arm(self, arm: ArmChain, target_pos: np.ndarray, target_rot: np.ndarray) -> None:
        model, data = self.model, self.data
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        for _ in range(self.iterations):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            pos = data.xpos[arm.body_id]
            rot = data.xmat[arm.body_id].reshape(3, 3)
            err_pos = target_pos - pos
            rot_err_mat = target_rot @ rot.T
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, rot_err_mat.reshape(-1))
            vel = np.empty(3)
            mujoco.mju_quat2Vel(vel, quat, 1.0)
            if np.linalg.norm(err_pos) < 1e-4 and np.linalg.norm(vel) < 1e-3:
                break
            mujoco.mj_jacBody(model, data, jacp, jacr, arm.body_id)
            jac = np.concatenate([jacp[:, arm.dof_addrs], self.rot_weight * jacr[:, arm.dof_addrs]], axis=0)
            err = np.concatenate([err_pos, self.rot_weight * vel])
            step = jac.T @ np.linalg.solve(jac @ jac.T + self.damping * np.eye(6), err)
            q = data.qpos[arm.qpos_addrs] + step
            data.qpos[arm.qpos_addrs] = np.clip(q, arm.lower, arm.upper)

    def _solve_arm_seat(self, arm: ArmChain, target_pos: np.ndarray, target_rot: np.ndarray, posture: np.ndarray, posture_gain: float,
                        clear: Sequence[Tuple[int, int]], margin: float, clear_weight: float, share: float = 1.0) -> None:
        """Solve the arm with a null-space pull to posture and a push out of the geoms in clear."""
        model, data = self.model, self.data
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        fromto = np.zeros(6)
        for _ in range(self.iterations):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            pos = data.xpos[arm.body_id]
            rot = data.xmat[arm.body_id].reshape(3, 3)
            err_pos = target_pos - pos
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, (target_rot @ rot.T).reshape(-1))
            vel = np.empty(3)
            mujoco.mju_quat2Vel(vel, quat, 1.0)
            mujoco.mj_jacBody(model, data, jacp, jacr, arm.body_id)
            rows = [jacp[:, arm.dof_addrs], self.rot_weight * jacr[:, arm.dof_addrs]]
            errs = [err_pos, self.rot_weight * vel]
            for geom, other in clear:
                distance = mujoco.mj_geomDistance(model, data, geom, other, margin + 0.05, fromto)
                if distance >= margin:
                    continue
                direction = fromto[3:] - fromto[:3]
                length = float(np.linalg.norm(direction))
                if length < 1e-9:
                    continue
                direction = direction / length if distance < 0.0 else -direction / length
                mujoco.mj_jac(model, data, jacp, jacr, fromto[:3], int(model.geom_bodyid[geom]))
                rows.append(clear_weight * (direction @ jacp[:, arm.dof_addrs])[None, :])
                errs.append(np.array([clear_weight * share * (margin - distance)]))
            jac = np.concatenate(rows, axis=0)
            err = np.concatenate(errs)
            inverse = jac.T @ np.linalg.inv(jac @ jac.T + self.damping * np.eye(jac.shape[0]))
            q = data.qpos[arm.qpos_addrs]
            step = inverse @ err + (np.eye(len(q)) - inverse @ jac) @ (posture_gain * (posture - q))
            data.qpos[arm.qpos_addrs] = np.clip(q + step, arm.lower, arm.upper)

    def adapt(self, clip: Clip, box: BoxPath, half: Sequence[float], depth_sign: float, fk, name: str) -> Tuple[Clip, BoxPath, Dict[str, float]]:
        grasp = self.axes[0]
        new_box = moved_box_path(box, half, self.axes, depth_sign)
        widen = float(half[grasp]) - float(box.half[grasp])
        if abs(widen) < 1e-6:
            return clip.replace(name=name), new_box, {"widen_m": 0.0, "ik_residual_max_m": 0.0, "ik_residual_mean_m": 0.0}
        box_rot = box.matrices()
        root_pos = clip.body_pos_w[:, 0].astype(np.float64)
        root_quat = clip.body_quat_w[:, 0].astype(np.float64)
        joints = clip.joint_pos.astype(np.float64).copy()
        residual = []
        previous = np.zeros_like(joints[0])
        for frame in range(clip.num_frames):
            reference_joints = joints[frame].copy()
            self._set_pose(root_pos[frame], root_quat[frame], reference_joints)
            mujoco.mj_kinematics(self.model, self.data)
            targets = {}
            for side, arm in self.arms.items():
                pos = self.data.xpos[arm.body_id].copy()
                rot = self.data.xmat[arm.body_id].reshape(3, 3).copy()
                palm_local = box_rot[frame].T @ (self.palm_centre(side, pos, rot) - box.pos[frame])
                outward = np.sign(palm_local[grasp]) if abs(palm_local[grasp]) > 1e-6 else (1.0 if side == "left" else -1.0)
                # Shift the palm fully within near_m of the side face and not at all beyond far_m
                gap = abs(palm_local[grasp]) - box.half[grasp]
                weight = _smoothstep((self.far_m - gap) / max(self.far_m - self.near_m, 1e-6))
                shift_local = np.zeros(3)
                shift_local[grasp] = outward * widen * weight
                targets[side] = (pos + box_rot[frame] @ shift_local, rot, weight)
            for side, arm in self.arms.items():
                target_pos, target_rot, weight = targets[side]
                if weight > 0.0:
                    # Start from the reference plus the last frame's correction, for continuity
                    self.data.qpos[arm.qpos_addrs] = np.clip(reference_joints[arm.dof_index] + previous[arm.dof_index], arm.lower, arm.upper)
                    self._solve_arm(arm, target_pos, target_rot)
            mujoco.mj_kinematics(self.model, self.data)
            for side, arm in self.arms.items():
                target_pos, _, weight = targets[side]
                if weight > 0.0:
                    residual.append(float(np.linalg.norm(self.data.xpos[arm.body_id] - target_pos)))
                    joints[frame, arm.dof_index] = self.data.qpos[arm.qpos_addrs]
            previous = joints[frame] - reference_joints
        body_pos, body_quat = fk(root_pos.astype(np.float32), root_quat.astype(np.float32), joints.astype(np.float32))
        adapted = clip.replace(
            name=name,
            joint_pos=joints.astype(np.float32),
            body_pos_w=np.asarray(body_pos, dtype=np.float32),
            body_quat_w=np.asarray(body_quat, dtype=np.float32),
        )
        adapted = recompute_velocities(adapted)
        report = {"widen_m": widen, "ik_residual_max_m": max(residual) if residual else 0.0,
                  "ik_residual_mean_m": float(np.mean(residual)) if residual else 0.0}
        return adapted, new_box, report

    def squeeze_joints(self, clip: Clip, box: BoxPath, weight: np.ndarray, depth_m: float) -> np.ndarray:
        """Return joints [T, J] after one least-squares arm step that pushes each pad into the box.
        weight [T, 2] scales the push of depth_m per hand along the grasp axis."""
        grasp = self.axes[0]
        model, data = self.model, self.data
        box_rot = box.matrices()
        root_pos = clip.body_pos_w[:, 0].astype(np.float64)
        root_quat = clip.body_quat_w[:, 0].astype(np.float64)
        joints = clip.joint_pos.astype(np.float64).copy()
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        for frame in range(clip.num_frames):
            if weight[frame].max() <= 0.0:
                continue
            self._set_pose(root_pos[frame], root_quat[frame], joints[frame])
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            for column, (side, arm) in enumerate(self.arms.items()):
                w = float(weight[frame, column])
                if w <= 0.0:
                    continue
                pos = data.xpos[arm.body_id].copy()
                rot = data.xmat[arm.body_id].reshape(3, 3).copy()
                pad = self.palm_centre(side, pos, rot)
                palm_local = box_rot[frame].T @ (pad - box.pos[frame])
                outward = np.sign(palm_local[grasp]) if abs(palm_local[grasp]) > 1e-6 else (1.0 if side == "left" else -1.0)
                push_local = np.zeros(3)
                push_local[grasp] = -outward * depth_m * w
                push = box_rot[frame] @ push_local
                mujoco.mj_jac(model, data, jacp, jacr, pad, arm.body_id)
                jac = jacp[:, arm.dof_addrs]
                step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(3), push)
                joints[frame, arm.dof_index] = np.clip(joints[frame, arm.dof_index] + step, arm.lower, arm.upper)
        return joints.astype(np.float32)

    def seat_palms(self, clip: Clip, box: BoxPath, weight: np.ndarray, pad_half: Sequence[float], fk, edge_m: float = 0.02,
                   smooth_frames: int = 11, iterations: int = 60, flat: bool = True, clear: Dict[str, Sequence[Tuple[int, int]]] | None = None,
                   box_qpos: int | None = None, box_geom: int | None = None, clear_margin: float = 0.002, clear_weight: float = 4.0,
                   posture_gain: float = 0.2, tilt_rad: float = 0.0, rot_weight: float | None = None) -> Tuple[Clip, Dict[str, float]]:
        """Return (clip, report) with both palm pads on the side faces of the box where weight > 0.
        flat lays each pad flat on its face. Without it the inner corner of the pad touches."""
        grasp = self.axes[0]
        others = [axis for axis in range(3) if axis != grasp]
        weight = np.asarray(weight, dtype=np.float64)
        box_rot = box.matrices()
        half = np.asarray(box.half, dtype=np.float64)
        root_pos = clip.body_pos_w[:, 0].astype(np.float64)
        root_quat = clip.body_quat_w[:, 0].astype(np.float64)
        joints = clip.joint_pos.astype(np.float64)
        seated = joints.copy()
        offsets = CORNER_SIGNS * np.asarray(pad_half, dtype=np.float64)
        arm_index = np.concatenate([arm.dof_index for arm in self.arms.values()])
        lower = np.concatenate([arm.lower for arm in self.arms.values()])
        upper = np.concatenate([arm.upper for arm in self.arms.values()])
        frames = np.flatnonzero(weight > 0.0)
        if not len(frames):
            self.last_seat = {"residual": np.zeros((clip.num_frames, 2)), "unsmoothed": joints.copy(), "weight": weight}
            return clip, {"seat_frames": 0, "seat_residual_mean_m": 0.0, "seat_residual_max_m": 0.0, "seat_joint_change_max_rad": 0.0,
                          "seat_joint_step_max_rad": 0.0}

        def pads(frame: int, joint_pos: np.ndarray):
            self._set_pose(root_pos[frame], root_quat[frame], joint_pos)
            mujoco.mj_kinematics(self.model, self.data)
            out = {}
            for side, arm in self.arms.items():
                pos = self.data.xpos[arm.body_id].copy()
                rot = self.data.xmat[arm.body_id].reshape(3, 3).copy()
                out[side] = (pos, rot) + pad_pose(side, pos, rot, self.palm_offset, self.palm_yaw)
            return out

        across = []
        for frame in frames:
            poses = pads(frame, joints[frame])
            across.append((box_rot[frame].T @ (poses["left"][2] - poses["right"][2]))[grasp])
        left_sign = 1.0 if np.sum(np.sign(across)) >= 0.0 else -1.0
        face_sign = {"left": left_sign, "right": -left_sign}
        saved, self.iterations = self.iterations, int(iterations)
        saved_rot, self.rot_weight = self.rot_weight, (self.rot_weight if rot_weight is None else float(rot_weight))
        saved_size = self.model.geom_size[box_geom].copy() if box_geom is not None else None
        if box_geom is not None:
            self.model.geom_size[box_geom] = half
        residual = []
        residual_frames = np.zeros((clip.num_frames, 2))
        previous = np.zeros(joints.shape[1])
        try:
            for frame in range(clip.num_frames):
                w = float(weight[frame])
                if w <= 0.0:
                    previous = np.zeros(joints.shape[1])
                    continue
                poses = pads(frame, joints[frame])
                targets = {}
                for side, (pos, rot, centre, pad_rot) in poses.items():
                    sign = face_sign[side]
                    local_centre = box_rot[frame].T @ (centre - box.pos[frame])
                    if flat:
                        # Turn the palm normal onto the inward face normal by the smallest rotation
                        palm = (-1.0 if side == "left" else 1.0) * pad_rot[:, 1]
                        inward = -sign * box_rot[frame][:, grasp]
                        axis_turn = np.cross(palm, inward)
                        norm = float(np.linalg.norm(axis_turn))
                        angle = float(np.arctan2(norm, float(np.dot(palm, inward))))
                        turn = _axis_angle_mat(axis_turn[None] / max(norm, 1e-12), np.array([w * angle]))[0] if norm > 1e-9 else np.eye(3)
                        target_local = local_centre.copy()
                        target_local[grasp] = sign * (half[grasp] + float(pad_half[1]))
                    else:
                        turn = np.eye(3)
                        corners = centre[None, :] + offsets @ pad_rot.T
                        local_corners = (corners - box.pos[frame]) @ box_rot[frame]
                        gap = float(np.min(sign * local_corners[:, grasp])) - half[grasp]
                        target_local = local_centre.copy()
                        target_local[grasp] = local_centre[grasp] - sign * gap
                    for axis in others:
                        limit = max(half[axis] - edge_m, 0.0)
                        target_local[axis] = float(np.clip(local_centre[axis], -limit, limit))
                    target_centre_full = box.pos[frame] + box_rot[frame] @ target_local
                    target_rot = turn @ rot
                    if flat and tilt_rad > 0.0:
                        # Turn the hand about the pad's front edge so that the wrist leaves the face
                        flat_rot = turn @ pad_rot
                        side_sign = -1.0 if side == "left" else 1.0
                        heel = _axis_angle_mat((side_sign * flat_rot[:, 2])[None], np.array([w * tilt_rad]))[0]
                        front = target_centre_full + float(pad_half[0]) * flat_rot[:, 0]
                        target_centre_full = front + heel @ (target_centre_full - front)
                        target_rot = heel @ target_rot
                    target_centre = centre + w * (target_centre_full - centre)
                    targets[side] = (target_centre - target_rot @ (rot.T @ (centre - pos)), target_rot)
                if box_qpos is not None:
                    self.data.qpos[box_qpos : box_qpos + 3] = box.pos[frame]
                    self.data.qpos[box_qpos + 3 : box_qpos + 7] = box.quat[frame]
                for side, arm in self.arms.items():
                    self.data.qpos[arm.qpos_addrs] = np.clip(joints[frame, arm.dof_index] + previous[arm.dof_index], arm.lower, arm.upper)
                    pairs = list((clear or {}).get(side, ()))
                    if pairs:
                        mujoco.mj_kinematics(self.model, self.data)
                        fromto = np.zeros(6)
                        pairs = [pair for pair in pairs if mujoco.mj_geomDistance(self.model, self.data, pair[0], pair[1], 0.15, fromto) < 0.10]
                    self._solve_arm_seat(arm, *targets[side], joints[frame, arm.dof_index], posture_gain, pairs, clear_margin, clear_weight, w)
                mujoco.mj_kinematics(self.model, self.data)
                for column, (side, arm) in enumerate(self.arms.items()):
                    residual.append(float(np.linalg.norm(self.data.xpos[arm.body_id] - targets[side][0])))
                    residual_frames[frame, column] = residual[-1]
                    seated[frame, arm.dof_index] = self.data.qpos[arm.qpos_addrs]
                previous = seated[frame] - joints[frame]
        finally:
            self.iterations, self.rot_weight = saved, saved_rot
            if box_geom is not None:
                self.model.geom_size[box_geom] = saved_size
        raw_step = np.abs(np.diff(seated[:, arm_index], axis=0)).max() if clip.num_frames > 1 else 0.0
        self.last_seat = {"residual": residual_frames, "unsmoothed": seated.copy(), "weight": weight}
        change = smooth_rows(seated[:, arm_index] - joints[:, arm_index], smooth_frames)
        seated[:, arm_index] = np.clip(joints[:, arm_index] + change, lower, upper)
        body_pos, body_quat = fk(root_pos.astype(np.float32), root_quat.astype(np.float32), seated.astype(np.float32))
        out = recompute_velocities(clip.replace(joint_pos=seated.astype(np.float32), body_pos_w=np.asarray(body_pos, dtype=np.float32),
                                                body_quat_w=np.asarray(body_quat, dtype=np.float32)))
        report = {
            "seat_frames": int(len(frames)),
            "seat_left_face_sign": left_sign,
            "seat_residual_mean_m": float(np.mean(residual)),
            "seat_residual_max_m": float(np.max(residual)),
            "seat_joint_change_max_rad": float(np.abs(seated[:, arm_index] - joints[:, arm_index]).max()),
            "seat_joint_step_max_rad_unsmoothed": float(raw_step),
            "seat_joint_step_max_rad": float(np.abs(np.diff(seated[:, arm_index], axis=0)).max()) if clip.num_frames > 1 else 0.0,
        }
        return out, report


def box_up_weight(box: BoxPath, fps: float, lift_m: float = 0.02, ramp_s: float = 0.5, floor_z: float = 0.0) -> np.ndarray:
    """Return a weight [T]: 1 while the box is off the floor, with a ramp of ramp_s at both ends."""
    rot = box.matrices()
    low = box.pos[:, 2] - np.sum(np.abs(rot[:, 2, :]) * np.asarray(box.half), axis=-1)
    up = low > floor_z + lift_m
    count = len(up)
    if not up.any():
        return np.zeros(count)
    ramp = max(int(round(ramp_s * fps)), 0)
    if ramp == 0:
        return up.astype(np.float64)
    index = np.flatnonzero(up)
    frames = np.arange(count)
    at = np.searchsorted(index, frames)
    after = index[np.clip(at, 0, len(index) - 1)]
    before = index[np.clip(at - 1, 0, len(index) - 1)]
    distance = np.minimum(np.abs(after - frames), np.abs(frames - before)).astype(np.float64)
    x = np.clip(1.0 - distance / float(ramp + 1), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def upright_box_path(box: BoxPath, axes: Tuple[int, int, int], weight: np.ndarray) -> BoxPath:
    """Turn the box upright by weight [T]: up axis on world z, grasp axis level, centre kept."""
    grasp, depth, up = (int(a) for a in axes)
    rot = box.matrices()
    heading = np.arctan2(rot[:, 1, grasp], rot[:, 0, grasp])
    rest = np.zeros((3, 3))
    rest[:, grasp] = (1.0, 0.0, 0.0)
    rest[:, up] = (0.0, 0.0, 1.0)
    rest[:, depth] = np.cross(rest[:, (depth + 1) % 3], rest[:, (depth + 2) % 3])
    c, s = np.cos(heading), np.sin(heading)
    turn = np.zeros((len(heading), 3, 3))
    turn[:, 0, 0], turn[:, 0, 1], turn[:, 1, 0], turn[:, 1, 1], turn[:, 2, 2] = c, -s, s, c, 1.0
    upright = mat_to_quat_wxyz(turn @ rest)
    weight = np.asarray(weight, dtype=np.float64)[:, None]
    quat = _slerp_rows(np.asarray(box.quat, dtype=np.float64), upright, weight)
    quat = np.where(weight > 0.0, quat, box.quat)
    return BoxPath(pos=box.pos.copy(), quat=quat, half=np.asarray(box.half, dtype=np.float64).copy())


def smooth_rows(values: np.ndarray, frames: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if frames < 3 or values.shape[0] < 2:
        return values.copy()
    frames = frames + 1 - frames % 2
    kernel = np.sin(np.pi * (np.arange(frames) + 1) / (frames + 1)) ** 2
    kernel = kernel / kernel.sum()
    pad = frames // 2
    flat = values.reshape(values.shape[0], -1)
    padded = np.pad(flat, ((pad, pad), (0, 0)), mode="edge")
    out = np.stack([np.convolve(padded[:, column], kernel, mode="valid") for column in range(flat.shape[1])], axis=1)
    return out.reshape(values.shape)


def pad_pose(side: str, wrist_pos: np.ndarray, wrist_rot: np.ndarray, offset: Sequence[float], yaw: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    sign = -1.0 if side == "left" else 1.0
    local = np.asarray(offset, dtype=np.float64) * np.array([1.0, sign, 1.0])
    centre = wrist_pos + np.einsum("...ij,j->...i", wrist_rot, local)
    c, s = np.cos(sign * yaw), np.sin(sign * yaw)
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return centre, np.einsum("...ij,jk->...ik", wrist_rot, turn)


CORNER_SIGNS = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])


def pad_gap(centre: np.ndarray, rot: np.ndarray, pad_half: Sequence[float], box: "BoxPath", frames: np.ndarray | None = None,
            grasp: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Return (gap, local centre): the pad's gap to the side face in m, negative when pressed in."""
    box_rot = box.matrices() if frames is None else box.matrices()[frames]
    box_pos = box.pos if frames is None else box.pos[frames]
    corners = centre[:, None, :] + np.einsum("tij,kj->tki", rot, CORNER_SIGNS * np.asarray(pad_half, dtype=np.float64))
    local_corners = np.einsum("tji,tkj->tki", box_rot, corners - box_pos[:, None, :])
    local_centre = np.einsum("tji,tj->ti", box_rot, centre - box_pos)
    half = box.half[grasp]
    return np.min(np.abs(local_corners[..., grasp]), axis=-1) - half, local_centre


def contact_ramp(contact: np.ndarray, ramp_frames: int) -> np.ndarray:
    """Return the contact flags as floats [T, 2] with a ramp of ramp_frames at every change."""
    flags = contact.astype(np.float64)
    if ramp_frames <= 0:
        return flags
    kernel = np.ones(2 * ramp_frames + 1) / (2 * ramp_frames + 1)
    padded = np.pad(flags, ((ramp_frames, ramp_frames), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, side], kernel, mode="valid") for side in range(flags.shape[1])], axis=1)


def _smoothstep(x: float) -> float:
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def box_velocities(box: BoxPath, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    from forget_me_not.environments.jax.tracking.motion import world_angular_velocity

    lin = np.gradient(box.pos, 1.0 / fps, axis=0)
    quat_xyzw = box.quat[:, [1, 2, 3, 0]]
    ang = world_angular_velocity(quat_xyzw, fps)
    return lin, ang


def clip_pad_gaps(clip: Clip, box: BoxPath, wrist_index: Dict[str, int], palm_offset: Sequence[float], pad_half: Sequence[float], palm_yaw: float,
                  axes: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    gaps, centres = [], []
    for side in ("left", "right"):
        body = wrist_index[side]
        wrist_pos = clip.body_pos_w[:, body].astype(np.float64)
        wrist_rot = quat_wxyz_to_mat(clip.body_quat_w[:, body][:, [3, 0, 1, 2]].astype(np.float64))
        centre, rot = pad_pose(side, wrist_pos, wrist_rot, palm_offset, palm_yaw)
        gap, local = pad_gap(centre, rot, pad_half, box, grasp=axes[0])
        gaps.append(gap)
        centres.append(local)
    return np.stack(gaps, axis=1), np.stack(centres, axis=1)


def reference_contacts(clip: Clip, box: BoxPath, wrist_index: Dict[str, int], palm_offset: Sequence[float], axes: Tuple[int, int, int],
                       tolerance_m: float = 0.03, pad_half: Sequence[float] = (0.07, 0.01, 0.05), palm_yaw: float = 0.0) -> np.ndarray:
    """Return bool [T, 2] where the left or right reference pad holds the box within tolerance_m."""
    grasp = axes[0]
    gaps, centres = clip_pad_gaps(clip, box, wrist_index, palm_offset, pad_half, palm_yaw, axes)
    inside = np.ones(gaps.shape, dtype=bool)
    for axis in range(3):
        if axis != grasp:
            inside &= np.abs(centres[..., axis]) <= box.half[axis] + tolerance_m
    return (np.abs(gaps) <= tolerance_m) & inside
