"""Self-collision parts of the G1, as MuJoCo contact pairs or as spheres for a penalty."""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Mapping, Sequence, Tuple

import mujoco
import numpy as np

TORSO, LEFT_ARM, RIGHT_ARM, LEFT_LEG, RIGHT_LEG = "torso", "left_arm", "right_arm", "left_leg", "right_leg"


@dataclasses.dataclass(frozen=True)
class Part:
    name: str
    group: str
    body: str
    geoms: Tuple[str, ...]
    hand: bool = False
    spheres: Tuple[Tuple[float, float, float, float], ...] = ()
    """Spheres as (x, y, z, radius) in the body frame. Empty means that the spheres follow geoms."""


FOOT_SPHERES = ((-0.02, 0.0, -0.025, 0.03), (0.04, 0.0, -0.025, 0.03), (0.10, 0.0, -0.025, 0.03))


def _side(side: str) -> Tuple[Part, ...]:
    arm, leg = (LEFT_ARM, LEFT_LEG) if side == "left" else (RIGHT_ARM, RIGHT_LEG)
    return (
        Part(f"{side}_upper_arm", arm, f"{side}_shoulder_yaw_link", (f"{side}_shoulder_yaw_collision",)),
        Part(f"{side}_forearm", arm, f"{side}_elbow_link", (f"{side}_elbow_yaw_collision",)),
        Part(f"{side}_hand", arm, f"{side}_wrist_yaw_link", (f"{side}_hand_collision",), hand=True),
        Part(f"{side}_thigh", leg, f"{side}_hip_roll_link", (f"{side}_thigh",)),
        Part(f"{side}_shin", leg, f"{side}_knee_link", (f"{side}_shin",)),
        Part(f"{side}_foot", leg, f"{side}_ankle_roll_link",
             (f"{side}_foot2_collision", f"{side}_foot4_collision", f"{side}_foot6_collision"), spheres=FOOT_SPHERES),
    )


PARTS: Tuple[Part, ...] = (
    Part("pelvis", TORSO, "pelvis", ("pelvis_collision",)),
    Part("chest", TORSO, "torso_link", ("torso_collision1", "torso_collision2", "torso_collision3")),
    Part("head", TORSO, "torso_link", ("head_collision",)),
    *_side("left"),
    *_side("right"),
)

# The slim hand is two thin capsules, each as (from, to) in the wrist-yaw frame, in meters
SLIM_HAND_RADIUS = 0.0213
SLIM_HAND_CAPSULES = {
    "left": (((0.0109, 0.0156, 0.0416), (0.1557, -0.0196, 0.0416)), ((0.0109, 0.0156, -0.0212), (0.1557, -0.0196, -0.0212))),
    "right": (((0.0107, -0.0157, 0.0417), (0.1557, 0.0197, 0.0417)), ((0.0107, -0.0157, -0.0211), (0.1557, 0.0197, -0.0211))),
}


def slim_hand_geom_names(side: str) -> Tuple[str, str]:
    return (f"{side}_hand_slim_top", f"{side}_hand_slim_bottom")


def _segment_spheres(start, end, radius: float) -> Tuple[Tuple[float, float, float, float], ...]:
    a, b = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    count = max(2, int(math.ceil(float(np.linalg.norm(b - a)) / radius)) + 1)
    return tuple((*(a + (b - a) * t), radius) for t in np.linspace(0.0, 1.0, count))


def add_slim_hands(spec: "mujoco.MjSpec", prefix: str = "") -> List[str]:
    names = []
    for side, capsules in SLIM_HAND_CAPSULES.items():
        body = spec.body(f"{prefix}{side}_wrist_yaw_link")
        if body is None:
            raise ValueError(f"self_collision.slim_hands: body '{prefix}{side}_wrist_yaw_link' not found")
        for name, (start, end) in zip(slim_hand_geom_names(side), capsules):
            geom = body.add_geom()
            geom.name = prefix + name
            geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
            geom.size = [SLIM_HAND_RADIUS, 0.0, 0.0]
            geom.fromto = [*(float(v) for v in start), *(float(v) for v in end)]
            # No mass and no contact bits, so the capsules collide in explicit pairs only
            geom.group, geom.density, geom.contype, geom.conaffinity = 3, 0.0, 0, 0
            names.append(geom.name)
    return names


def parts(slim_hands: bool = False) -> Tuple[Part, ...]:
    if not slim_hands:
        return PARTS
    out = []
    for part in PARTS:
        if part.hand:
            side = part.name.split("_")[0]
            spheres = tuple(sphere for start, end in SLIM_HAND_CAPSULES[side] for sphere in _segment_spheres(start, end, SLIM_HAND_RADIUS))
            part = dataclasses.replace(part, geoms=slim_hand_geom_names(side), spheres=spheres)
        out.append(part)
    return tuple(out)


def pair_counts(a: Part, b: Part) -> bool:
    """Return whether a contact between two parts counts as a self-collision.
    A pair counts for arm against torso or leg, leg against leg, and hand against the other arm.
    """
    groups = {a.group, b.group}
    arms, legs = {LEFT_ARM, RIGHT_ARM}, {LEFT_LEG, RIGHT_LEG}
    if len(groups) == 1:
        return False
    if groups & arms and (TORSO in groups or groups & legs):
        return True
    if groups == legs:
        return True
    if groups == arms:
        return a.hand or b.hand
    return False


CLASS_NAMES = ("arm_torso", "arm_leg", "leg_leg", "hand_arm")


def pair_class(a: Part, b: Part) -> int:
    groups = {a.group, b.group}
    if TORSO in groups:
        return 0
    if groups == {LEFT_LEG, RIGHT_LEG}:
        return 2
    if groups == {LEFT_ARM, RIGHT_ARM}:
        return 3
    return 1


def candidate_part_pairs(parts: Sequence[Part] = PARTS) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(len(parts)) for j in range(i + 1, len(parts)) if pair_counts(parts[i], parts[j])]


def robot_prefix(mj_model: mujoco.MjModel, reference_body: str = "pelvis") -> str:
    for candidate in ("", "robot_"):
        if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, candidate + reference_body) != -1:
            return candidate
    for body in range(mj_model.nbody):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        if name.endswith(reference_body):
            return name[: len(name) - len(reference_body)]
    raise ValueError(f"no body ends in '{reference_body}'")


def _id(mj_model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    index = mujoco.mj_name2id(mj_model, kind, name)
    if index < 0:
        raise ValueError(f"self_collision: '{name}' is not in the model")
    return int(index)


def nominal_data(mj_model: mujoco.MjModel, default_joint_angles: Mapping[str, float] | None, prefix: str) -> mujoco.MjData:
    data = mujoco.MjData(mj_model)
    for name, angle in (default_joint_angles or {}).items():
        joint = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
        if joint >= 0:
            data.qpos[mj_model.jnt_qposadr[joint]] = float(angle)
    mujoco.mj_kinematics(mj_model, data)
    return data


def geom_distance(mj_model: mujoco.MjModel, data: mujoco.MjData, geom1: int, geom2: int, distmax: float = 1.0) -> float:
    """Return the signed surface distance of two geoms. It is negative for an overlap."""
    fromto = np.zeros(6)
    return float(mujoco.mj_geomDistance(mj_model, data, geom1, geom2, distmax, fromto))


def active_geom_pairs(mj_model: mujoco.MjModel, default_joint_angles: Mapping[str, float] | None, margin: float,
                      parts: Sequence[Part] = PARTS) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str, float]]]:
    """Return the geom pairs to collide and (part, part, distance) of each part pair left out."""
    prefix = robot_prefix(mj_model)
    data = nominal_data(mj_model, default_joint_angles, prefix)
    pairs, excluded = [], []
    for i, j in candidate_part_pairs(parts):
        a, b = parts[i], parts[j]
        geom_pairs = [(prefix + g1, prefix + g2) for g1 in a.geoms for g2 in b.geoms]
        nearest = min(geom_distance(mj_model, data, _id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g1),
                                    _id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g2)) for g1, g2 in geom_pairs)
        if nearest < margin:
            excluded.append((a.name, b.name, nearest))
        else:
            pairs.extend(geom_pairs)
    return pairs, excluded


@dataclasses.dataclass(frozen=True)
class SphereTable:
    """Spheres of all parts and the pairs to test: S spheres, Q sphere pairs, P part pairs."""

    body: np.ndarray  # [S] model body of each sphere
    local: np.ndarray  # [S, 3] centre in the body frame
    radius: np.ndarray  # [S]
    part: np.ndarray  # [S] part index of each sphere
    first: np.ndarray  # [Q] first sphere of each pair
    second: np.ndarray  # [Q] second sphere of each pair
    pair: np.ndarray  # [Q] part pair of each sphere pair
    pair_names: Tuple[str, ...]
    excluded: Tuple[Tuple[str, str, float], ...]  # (part, part, gap) left out
    pair_class: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, dtype=np.int32))  # [P] CLASS_NAMES index

    @property
    def num_pairs(self) -> int:
        return len(self.pair_names)


def _capsule_spheres(mj_model: mujoco.MjModel, geom: int) -> List[Tuple[np.ndarray, float]]:
    """Return spheres that cover a sphere or capsule geom, as (centre in the body frame, radius)."""
    kind = int(mj_model.geom_type[geom])
    size = mj_model.geom_size[geom]
    pos = np.asarray(mj_model.geom_pos[geom], dtype=np.float64)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return [(pos, float(size[0]))]
    if kind != mujoco.mjtGeom.mjGEOM_CAPSULE:
        raise NotImplementedError(f"self_collision: geom {mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom)} is not a sphere or capsule")
    radius, half = float(size[0]), float(size[1])
    count = max(2, int(math.ceil(2.0 * half / radius)) + 1)
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(mj_model.geom_quat[geom], dtype=np.float64))
    # A capsule lies along the z axis of its frame
    axis = rotation.reshape(3, 3)[:, 2]
    return [(pos + axis * z, radius) for z in np.linspace(-half, half, count)]


def sphere_table(mj_model: mujoco.MjModel, default_joint_angles: Mapping[str, float] | None, margin: float,
                 parts: Sequence[Part] = PARTS) -> SphereTable:
    """Build the sphere table. Part pairs closer than margin in the nominal pose are left out."""
    prefix = robot_prefix(mj_model)
    body, local, radius, owner = [], [], [], []
    for index, part in enumerate(parts):
        body_id = _id(mj_model, mujoco.mjtObj.mjOBJ_BODY, prefix + part.body)
        if part.spheres:
            spheres = [(np.asarray(s[:3], dtype=np.float64), float(s[3])) for s in part.spheres]
        else:
            spheres = [sphere for geom in part.geoms for sphere in _capsule_spheres(mj_model, _id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, prefix + geom))]
        for centre, r in spheres:
            body.append(body_id)
            local.append(centre)
            radius.append(r)
            owner.append(index)
    body_a, local_a, radius_a, owner_a = (np.asarray(body, dtype=np.int32), np.asarray(local, dtype=np.float64),
                                          np.asarray(radius, dtype=np.float64), np.asarray(owner, dtype=np.int32))
    data = nominal_data(mj_model, default_joint_angles, prefix)
    centres = np.asarray(data.xpos)[body_a] + np.einsum("sij,sj->si", np.asarray(data.xmat).reshape(-1, 3, 3)[body_a], local_a)
    first, second, pair, names, excluded, classes = [], [], [], [], [], []
    for i, j in candidate_part_pairs(parts):
        si, sj = np.flatnonzero(owner_a == i), np.flatnonzero(owner_a == j)
        gap = np.linalg.norm(centres[si][:, None] - centres[sj][None], axis=-1) - (radius_a[si][:, None] + radius_a[sj][None])
        if float(gap.min()) < margin:
            excluded.append((parts[i].name, parts[j].name, float(gap.min())))
            continue
        a, b = np.meshgrid(si, sj, indexing="ij")
        first.extend(a.ravel().tolist())
        second.extend(b.ravel().tolist())
        pair.extend([len(names)] * a.size)
        names.append(f"{parts[i].name}|{parts[j].name}")
        classes.append(pair_class(parts[i], parts[j]))
    return SphereTable(body=body_a, local=local_a.astype(np.float32), radius=radius_a.astype(np.float32), part=owner_a,
                       first=np.asarray(first, dtype=np.int32), second=np.asarray(second, dtype=np.int32),
                       pair=np.asarray(pair, dtype=np.int32), pair_names=tuple(names), excluded=tuple(excluded),
                       pair_class=np.asarray(classes, dtype=np.int32))


def count_numpy(table: SphereTable, xpos: np.ndarray, xmat: np.ndarray) -> int:
    """Return the number of part pairs in contact for xpos [nbody, 3] and xmat [nbody, 9]."""
    centres = xpos[table.body] + np.einsum("sij,sj->si", np.asarray(xmat).reshape(-1, 3, 3)[table.body], table.local.astype(np.float64))
    distance = np.linalg.norm(centres[table.first] - centres[table.second], axis=-1)
    touching = distance < table.radius[table.first] + table.radius[table.second]
    hit = np.zeros(table.num_pairs, dtype=bool)
    np.logical_or.at(hit, table.pair, touching)
    return int(hit.sum())


def describe(table: SphereTable) -> Dict[str, object]:
    return {"spheres": int(table.radius.shape[0]), "sphere_pairs": int(table.first.shape[0]), "part_pairs": table.num_pairs,
            "excluded": [f"{a}|{b} ({gap * 100:.1f} cm)" for a, b, gap in table.excluded]}
