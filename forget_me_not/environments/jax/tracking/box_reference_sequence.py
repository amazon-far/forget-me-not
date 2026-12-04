"""Build the reference motion with a box from pieces of recordings."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from forget_me_not.environments.jax.tracking import box_retarget
from forget_me_not.environments.jax.tracking import motion as motion_module
from forget_me_not.environments.jax.tracking.config import ClipSpec

# Box pose of a frame: not recorded, recorded, or carried by the hands
UNKNOWN, KNOWN, HANDS = 0, 1, 2


def _quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return q[..., [1, 2, 3, 0]]


def _quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return q[..., [3, 0, 1, 2]]


def load_source(file: str, body_names: Sequence[str], dof_names: Sequence[str], fk, fps: float):
    """Return the clip and the box pose per frame (quaternion xyzw), None without a box."""
    if file.startswith(box_retarget.OMNIRETARGET_PREFIX):
        member = file[len(box_retarget.OMNIRETARGET_PREFIX):]
        clip, pos, quat = box_retarget.load_omniretarget_clip(member, dof_names, fk, fps, member.rsplit("/", 1)[-1].removesuffix(".npz"))
        return clip, np.asarray(pos, dtype=np.float64), _quat_wxyz_to_xyzw(np.asarray(quat, dtype=np.float64))
    clip = motion_module.load_clip(file, body_names, dof_names)
    with np.load(motion_module.resolve_clip_file(file)) as data:
        if "object_pos_w" in data.files:
            return clip, np.asarray(data["object_pos_w"], dtype=np.float64), _quat_wxyz_to_xyzw(np.asarray(data["object_quat_w"], dtype=np.float64))
    return clip, None, None


def _planar(pos: np.ndarray, quat: np.ndarray, origin: np.ndarray, target: np.ndarray, dyaw: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate the box poses by dyaw about the vertical axis at origin and move origin to target."""
    c, s = np.cos(dyaw), np.sin(dyaw)
    out = pos.copy()
    out[:, :2] = (pos[:, :2] - origin) @ np.array([[c, -s], [s, c]]).T + target
    turn = np.broadcast_to(np.array([0.0, 0.0, np.sin(dyaw / 2.0), np.cos(dyaw / 2.0)]), quat.shape)
    return out, motion_module._quat_mul(turn, quat)


def _turned(pos: np.ndarray, quat: np.ndarray, root_xy: np.ndarray, extra_yaw: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate the box of each frame about the robot's root by a smooth share of extra_yaw."""
    frames = len(pos)
    linear = np.arange(frames, dtype=np.float64) / max(frames - 1, 1)
    angle = float(extra_yaw) * linear * linear * (3.0 - 2.0 * linear)
    c, s = np.cos(angle), np.sin(angle)
    rel = pos[:, :2] - root_xy
    out = pos.copy()
    out[:, 0] = c * rel[:, 0] - s * rel[:, 1] + root_xy[:, 0]
    out[:, 1] = s * rel[:, 0] + c * rel[:, 1] + root_xy[:, 1]
    turn = np.stack([np.zeros_like(angle), np.zeros_like(angle), np.sin(angle / 2.0), np.cos(angle / 2.0)], axis=-1)
    return out, motion_module._quat_mul(turn, quat)


def _rot(quat_xyzw: np.ndarray) -> np.ndarray:
    return box_retarget.quat_wxyz_to_mat(_quat_xyzw_to_wxyz(quat_xyzw))


def _default_pose_piece(last: motion_module.Clip, default_joint_pos: np.ndarray, frames: int, fk, feet: Sequence[int]) -> motion_module.Clip:
    linear = np.arange(1, frames + 1, dtype=np.float64) / frames
    smooth = (linear * linear * (3.0 - 2.0 * linear))[:, None]
    start = last.joint_pos[-1].astype(np.float64)
    joints = start[None] + smooth * (np.asarray(default_joint_pos, dtype=np.float64) - start)[None]
    root_pos = np.repeat(last.body_pos_w[-1:, 0].astype(np.float64), frames, axis=0)
    root_quat = np.repeat(last.body_quat_w[-1:, 0].astype(np.float64), frames, axis=0)
    body_pos, body_quat = fk(root_pos.astype(np.float32), root_quat.astype(np.float32), joints.astype(np.float32))
    body_pos = np.asarray(body_pos, dtype=np.float64)
    foot_z0 = float(np.min(last.body_pos_w[-1, list(feet), 2]))
    lift = foot_z0 - np.min(body_pos[:, list(feet), 2], axis=1)
    body_pos[..., 2] += lift[:, None]
    zeros = np.zeros_like
    return motion_module.Clip(name=f"{last.name}_default", fps=last.fps, joint_pos=joints.astype(np.float32), joint_vel=zeros(joints, dtype=np.float32),
                              body_pos_w=body_pos.astype(np.float32), body_quat_w=np.asarray(body_quat, dtype=np.float32),
                              body_lin_vel_w=zeros(body_pos, dtype=np.float32), body_ang_vel_w=zeros(body_pos, dtype=np.float32))


def box_sequence(spec: ClipSpec, body_names: Sequence[str], dof_names: Sequence[str], fk, fps: float, default_joint_pos: np.ndarray,
                 wrist_index: Dict[str, int], foot_bodies: Sequence[int]) -> Tuple[motion_module.Clip, np.ndarray, np.ndarray]:
    """Return the clip, the box positions [T, 3] and the box quaternions [T, 4] (wxyz)."""
    upper = np.asarray([list(dof_names).index(joint) for joint in box_retarget.UPPER_JOINTS])
    cache: Dict[str, Any] = {}

    def load(file: str):
        if file not in cache:
            cache[file] = load_source(file, body_names, dof_names, fk, fps)
        return cache[file]

    robots, poses, quats, kinds, seams, piece_ends = [], [], [], [], [], []
    last, last_box, reversal, axis_chord = None, None, -1, None
    blend = int(round(spec.chain_blend_s * fps))
    half = blend // 2
    for index, piece_spec in enumerate(spec.pieces):
        if piece_spec.get("pose") == "default":
            if last is None:
                raise ValueError("a pose piece needs a piece before it")
            robot = _default_pose_piece(last, default_joint_pos, int(round(float(piece_spec["duration_s"]) * fps)), fk, foot_bodies)
            pos, quat, kind = np.full((robot.num_frames, 3), np.nan), np.full((robot.num_frames, 4), np.nan), np.full(robot.num_frames, UNKNOWN)
        else:
            source, src_pos, src_quat = load(piece_spec.get("file") or spec.file)
            a, b = int(round(float(piece_spec["start_s"]) * fps)), int(round(float(piece_spec["end_s"]) * fps))
            robot = motion_module.cut_clip(source, a, b)
            if src_pos is not None:
                pos, quat, kind = src_pos[a:b].copy(), src_quat[a:b].copy(), np.full(b - a, KNOWN)
            else:
                pos, quat, kind = np.full((b - a, 3), np.nan), np.full((b - a, 4), np.nan), np.full(b - a, UNKNOWN)
            if piece_spec.get("reverse", False):
                robot = motion_module.reverse_clip(robot)
                pos, quat, kind = pos[::-1].copy(), quat[::-1].copy(), kind[::-1].copy()
            if int(piece_spec.get("chain", 1)) > 1:
                if (kind == KNOWN).any():
                    raise ValueError("pieces: chain is for pieces without the box (a walk)")
                robot = motion_module.chain_clip(robot, int(piece_spec["chain"]), blend, fk)
                pos, quat, kind = np.full((robot.num_frames, 3), np.nan), np.full((robot.num_frames, 4), np.nan), np.full(robot.num_frames, UNKNOWN)
            if piece_spec.get("carry"):
                if last is None or (kind == KNOWN).any():
                    raise ValueError("pieces: a carry piece is a walk after a piece that holds the box")
                joints = robot.joint_pos.copy()
                joints[:, upper] = last.joint_pos[-1, upper]
                body_pos, body_quat = fk(robot.body_pos_w[:, 0], robot.body_quat_w[:, 0], joints)
                robot = robot.replace(joint_pos=joints, body_pos_w=np.asarray(body_pos, dtype=np.float32), body_quat_w=np.asarray(body_quat, dtype=np.float32))
                kind = np.full(robot.num_frames, HANDS)
            if float(piece_spec.get("extra_yaw_deg", 0.0)) != 0.0:
                extra = np.radians(float(piece_spec["extra_yaw_deg"]))
                if (kind == KNOWN).any():
                    pos, quat = _turned(pos, quat, robot.body_pos_w[:, 0, :2].astype(np.float64), extra)
                robot = motion_module.turned_clip(robot, extra)
        # Attach the piece to the end of the previous piece
        if last is not None:
            origin = robot.body_pos_w[0, 0, :2].astype(np.float64)
            target = last.body_pos_w[-1, 0, :2].astype(np.float64)
            dyaw = float(motion_module._yaw(last.body_quat_w[-1, 0].astype(np.float64))) - float(motion_module._yaw(robot.body_quat_w[0, 0].astype(np.float64)))
            robot = motion_module.moved_clip(robot, target, float(motion_module._yaw(last.body_quat_w[-1, 0].astype(np.float64))))
            if (kind == KNOWN).any():
                pos, quat = _planar(pos, quat, origin, target, dyaw)
            if piece_spec.get("chord_deg") is not None:
                if axis_chord is None:
                    raise ValueError("pieces: chord_deg needs the axis piece (axis_piece) before it")
                chord = robot.body_pos_w[-1, 0, :2].astype(np.float64) - robot.body_pos_w[0, 0, :2].astype(np.float64)
                turn = axis_chord + np.radians(float(piece_spec["chord_deg"])) - float(np.arctan2(chord[1], chord[0]))
                start = robot.body_pos_w[0, 0, :2].astype(np.float64)
                robot = motion_module.moved_clip(robot, start, float(motion_module._yaw(robot.body_quat_w[0, 0].astype(np.float64))) + turn)
                if (kind == KNOWN).any():
                    pos, quat = _planar(pos, quat, start, start, turn)
            seams.append(sum(r.num_frames for r in robots))
        robots.append(robot.replace(reversal=-1))
        poses.append(pos)
        quats.append(quat)
        kinds.append(kind)
        piece_ends.append(sum(r.num_frames for r in robots) - 1)
        hold = 0
        if piece_spec.get("wait"):
            hold = int(round(spec.stand_s * fps)) + half
        elif float(piece_spec.get("hold_s", 0.0)) > 0.0:
            hold = int(round(float(piece_spec["hold_s"]) * fps))
        if hold:
            robots.append(motion_module.hold_last_frame(robot, hold))
            poses.append(np.repeat(pos[-1:], hold, axis=0))
            quats.append(np.repeat(quat[-1:], hold, axis=0))
            kinds.append(np.full(hold, kind[-1]))
            if piece_spec.get("wait"):
                reversal = sum(r.num_frames for r in robots) - half
        if index == spec.axis_piece or (spec.axis_piece < 0 and index == len(spec.pieces) + spec.axis_piece):
            chord = robot.body_pos_w[-1, 0, :2].astype(np.float64) - (robots[0].body_pos_w[0, 0, :2].astype(np.float64))
            axis_chord = float(np.arctan2(chord[1], chord[0]))
        last = robot
    clip = motion_module.concatenate(robots, spec.label)
    pos, quat, kind = np.concatenate(poses), np.concatenate(quats), np.concatenate(kinds)
    body_pos, body_quat, joint_pos = clip.body_pos_w.astype(np.float64).copy(), clip.body_quat_w.astype(np.float64).copy(), clip.joint_pos.astype(np.float64).copy()
    # Blend over the seams
    for seam in seams:
        before, after = seam - half - 1, seam + half
        if before < 0 or after >= clip.num_frames:
            raise ValueError(f"pieces: a seam blend of {blend} frames does not fit the pieces of {spec.label}")
        motion_module._blend_between(body_pos, body_quat, joint_pos, before, after, fk)
        window = np.arange(before + 1, after)
        if kind[before] == HANDS or kind[after] == HANDS:
            kind[window] = HANDS
        elif kind[before] == KNOWN and kind[after] == KNOWN:
            weight = ((window - before) / float(after - before))[:, None]
            pos[window] = pos[before][None] * (1.0 - weight) + pos[after][None] * weight
            quat[window] = motion_module._slerp(quat[before], quat[after], weight[:, 0])
            kind[window] = KNOWN
    clip = clip.replace(body_pos_w=body_pos.astype(np.float32), body_quat_w=body_quat.astype(np.float32), joint_pos=joint_pos.astype(np.float32))
    # Rotate the motion so that it runs along the x axis
    if spec.axis == "x":
        end_frame = piece_ends[spec.axis_piece]
        start = clip.body_pos_w[0, 0, :2].astype(np.float64)
        chord = clip.body_pos_w[end_frame, 0, :2].astype(np.float64) - start
        dyaw = -float(np.arctan2(chord[1], chord[0]))
        clip = motion_module.axis_clip(clip, end_frame)
        known = kind == KNOWN
        pos[known], quat[known] = _planar(pos[known], quat[known], start, np.zeros(2), dyaw)
    # Blend the pose of a carried box in the frame of the hands
    origin, frame = box_retarget._hands_frames(clip.body_pos_w.astype(np.float64), clip.body_quat_w.astype(np.float64), wrist_index)
    rot = np.full((clip.num_frames, 3, 3), np.nan)
    rot[kind == KNOWN] = _rot(quat[kind == KNOWN])
    run_start = None
    for t in range(clip.num_frames + 1):
        inside = t < clip.num_frames and kind[t] == HANDS
        if inside and run_start is None:
            run_start = t
        if not inside and run_start is not None:
            a, b = run_start - 1, t
            if a < 0 or kind[a] != KNOWN:
                raise ValueError("pieces: a carry needs the box held (known) on the frame before it")
            b = b if (b < clip.num_frames and kind[b] == KNOWN) else a
            rel_pos = [frame[f].T @ (pos[f] - origin[f]) for f in (a, b)]
            rel_q = [box_retarget.mat_to_quat_wxyz((frame[f].T @ rot[f])[None])[0] for f in (a, b)]
            span = np.arange(a + 1, t)
            weight = ((span - a) / float(max(t - a, 1)))[:, None] if b != a else np.zeros((len(span), 1))
            rp = rel_pos[0][None] * (1.0 - weight) + rel_pos[1][None] * weight
            rq = box_retarget._slerp_rows(np.repeat(rel_q[0][None], len(span), 0), np.repeat(rel_q[1][None], len(span), 0), weight)
            pos[span] = origin[span] + np.einsum("tij,tj->ti", frame[span], rp)
            rot[span] = np.einsum("tij,tjk->tik", frame[span], box_retarget.quat_wxyz_to_mat(rq))
            kind[span] = KNOWN
            run_start = None
    quat_wxyz = np.full((clip.num_frames, 4), np.nan)
    quat_wxyz[kind == KNOWN] = box_retarget.mat_to_quat_wxyz(rot[kind == KNOWN])
    # A frame without a box pose takes the last known pose, or the first one
    known = np.flatnonzero(kind == KNOWN)
    if not len(known):
        raise ValueError(f"pieces {spec.label}: no piece has the box")
    for t in range(clip.num_frames):
        if kind[t] != KNOWN:
            source = known[known < t][-1] if (known < t).any() else known[0]
            pos[t], quat_wxyz[t] = pos[source], quat_wxyz[source]
    if spec.lead_s > 0.0:
        lead = int(round(spec.lead_s * fps))
        head = motion_module.hold_last_frame(motion_module.reverse_clip(clip), lead)
        clip = motion_module.concatenate([head, clip], clip.name)
        pos = np.concatenate([np.repeat(pos[:1], lead, 0), pos])
        quat_wxyz = np.concatenate([np.repeat(quat_wxyz[:1], lead, 0), quat_wxyz])
        reversal = reversal + lead if reversal >= 0 else -1
    clip = clip.replace(name=spec.label, reversal=reversal, replays=False)
    return motion_module.recompute_velocities(clip), pos, quat_wxyz
