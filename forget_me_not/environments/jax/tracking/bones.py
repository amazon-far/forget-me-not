"""Reference motions of the Bones-SEED dataset for the Unitree G1 in motion tracking."""

from __future__ import annotations

import csv
import dataclasses
import functools
import gzip
import io
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

BONES_PREFIX = "bones:"
ROOT_SEPARATOR = "::"
# Location of the converted motions and the environment variable that overrides it
DEFAULT_ROOT = "/path/to/your-store/bones_seed_g1/v1"
ROOT_ENV = "HOLOSOMA_BONES_ROOT"
SOURCE_FPS = 120.0
STORE_FPS = 50.0
EULER = "xyz"  # scipy extrinsic, R = Rz Ry Rx
# Joint order of the CSV files and of the stored qpos
G1_29DOF_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
ROOT_COLUMNS = ("Frame", "root_translateX", "root_translateY", "root_translateZ", "root_rotateX", "root_rotateY", "root_rotateZ")
CSV_COLUMNS = ROOT_COLUMNS + tuple(f"{joint}_dof" for joint in G1_29DOF_JOINTS)

CATEGORIES = (
    "walk_forward", "walk_backward", "walk_sideways", "turn", "run_jog", "dance", "fight", "everyday", "carry", "box_step",
    "jump_sport", "floor", "sit_lie",
)
# Left out unless a selection names them
EXCLUDED_CATEGORIES = ("sit_lie", "floor")
CATEGORY_GROUPS = {"walk": ("walk_forward", "walk_backward", "walk_sideways"), "locomotion": ("walk_forward", "walk_backward", "walk_sideways", "turn", "run_jog")}
FLAGS = ("short", "glitch", "penetration", "flying", "skating", "joint_limits", "self_collision")


def _quat_from_euler_xyz_deg(euler_deg: np.ndarray) -> np.ndarray:
    """Return wxyz quaternions of R = Rz Ry Rx for Euler angles in degrees."""
    half = np.radians(np.asarray(euler_deg, dtype=np.float64)) / 2.0
    cx, cy, cz = np.cos(half[:, 0]), np.cos(half[:, 1]), np.cos(half[:, 2])
    sx, sy, sz = np.sin(half[:, 0]), np.sin(half[:, 1]), np.sin(half[:, 2])
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = cz * sy * cx + sz * cy * sx
    z = sz * cy * cx - cz * sy * sx
    quat = np.stack([w, x, y, z], axis=-1)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    return quat


def read_csv(source: str | os.PathLike | bytes) -> Tuple[Tuple[str, ...], np.ndarray]:
    raw = source if isinstance(source, bytes) else Path(source).read_bytes()
    text = raw.decode("utf-8")
    first, _, rest = text.partition("\n")
    header = tuple(column.strip() for column in first.strip().split(","))
    rows = np.loadtxt(io.StringIO(rest), delimiter=",", dtype=np.float64, ndmin=2) if rest.strip() else np.zeros((0, len(header)))
    return header, rows


def check_header(header: Sequence[str]) -> None:
    if tuple(header) != CSV_COLUMNS:
        missing = [c for c in CSV_COLUMNS if c not in header]
        raise ValueError(f"not a Bones G1 CSV: expected {len(CSV_COLUMNS)} columns {CSV_COLUMNS[:8]}..., got {len(header)}"
                         f" (missing {missing[:5]}, order {'same' if not missing else 'differs'})")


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
    if count < 2 or abs(fps_in - fps_out) < 1e-9:
        return qpos.copy()
    duration = (count - 1) / fps_in
    times = np.arange(int(np.floor(duration * fps_out + 1e-9)) + 1) / fps_out
    x = times * fps_in
    lo = np.clip(np.floor(x + 1e-9).astype(np.int64), 0, count - 1)
    hi = np.clip(lo + 1, 0, count - 1)
    frac = np.clip(x - lo, 0.0, 1.0)[:, None]
    out = qpos[lo] * (1.0 - frac) + qpos[hi] * frac
    out[:, 3:7] = _slerp_rows(qpos[lo, 3:7], qpos[hi, 3:7], frac)
    return out


def rows_to_qpos(rows: np.ndarray) -> np.ndarray:
    """Return qpos [T, 36] of CSV rows: root position in m, quaternion wxyz, joint angles in rad."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != len(CSV_COLUMNS):
        raise ValueError(f"expected rows [T, {len(CSV_COLUMNS)}], got {rows.shape}")
    quat = _quat_from_euler_xyz_deg(rows[:, 4:7])
    # Keep the quaternion sign continuous so that the slerp and the velocities see no flip
    flip = np.concatenate([[False], np.sum(quat[1:] * quat[:-1], axis=-1) < 0.0])
    sign = np.where(np.cumsum(flip) % 2 == 1, -1.0, 1.0)
    quat = quat * sign[:, None]
    return np.concatenate([rows[:, 1:4] / 100.0, quat, np.radians(rows[:, 7:36])], axis=1)


def csv_to_qpos(source: str | os.PathLike | bytes, fps_out: float = STORE_FPS) -> np.ndarray:
    header, rows = read_csv(source)
    check_header(header)
    if rows.shape[0] >= 2 and not np.all(np.diff(rows[:, 0]) > 0):
        raise ValueError("the Frame column is not increasing")
    return resample_qpos(rows_to_qpos(rows), SOURCE_FPS, fps_out)


def store_root(root: str | None = None) -> str:
    return str(root or os.environ.get(ROOT_ENV) or DEFAULT_ROOT).rstrip("/")


def _local(path: str) -> str:
    if path.startswith(("s3://", "wandb://", "http://", "https://")):
        from holosoma.utils.file_cache import get_cached_file_path

        return get_cached_file_path(path)
    return path


INDEX_FILE = "index.csv.gz"
INT_COLUMNS = ("row", "frames", "keep", "mirror", "segments")
FLOAT_COLUMNS = ("duration_s",)


def _open_text(path: str):
    # The file cache may unpack a .gz file and keep its name, so the first two bytes decide
    with open(path, "rb") as probe:
        gzipped = probe.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt", newline="") if gzipped else open(path, "rt", newline="")


@functools.lru_cache(maxsize=4)
def read_index(root: str | None = None) -> Tuple[Dict[str, Any], ...]:
    path = _local(f"{store_root(root)}/{INDEX_FILE}")
    with _open_text(path) as handle:
        rows = []
        for row in csv.DictReader(handle):
            for key in INT_COLUMNS:
                if key in row and row[key] != "":
                    row[key] = int(row[key])
            for key in FLOAT_COLUMNS:
                if key in row and row[key] != "":
                    row[key] = float(row[key])
            rows.append(row)
    return tuple(rows)


@functools.lru_cache(maxsize=4)
def _index_by_id(root: str) -> Dict[str, Dict[str, Any]]:
    return {row["id"]: row for row in read_index(root)}


SHARD_CACHE = 256  # number of shards kept in memory


@functools.lru_cache(maxsize=SHARD_CACHE)
def _shard(root: str, shard: str) -> Tuple[np.ndarray, int]:
    with np.load(_local(f"{root}/{shard}"), allow_pickle=False) as data:
        qpos = np.asarray(data["qpos"], dtype=np.float32)
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
        names = tuple(str(n) for n in data["joint_names"])
    if names != G1_29DOF_JOINTS:
        raise ValueError(f"{shard}: joint names {names[:3]}... are not G1_29DOF_JOINTS")
    return qpos, int(round(fps))


def parse_file(file: str) -> Tuple[str, str]:
    """Split bones:<id> or bones:<root>::<id> into (root, id)."""
    if not file.startswith(BONES_PREFIX):
        raise ValueError(f"{file}: not a {BONES_PREFIX} clip file")
    body = file[len(BONES_PREFIX):]
    if ROOT_SEPARATOR in body:
        root, motion = body.rsplit(ROOT_SEPARATOR, 1)
        return store_root(root), motion
    return store_root(), body


def load_qpos(file: str) -> Tuple[np.ndarray, float]:
    root, motion = parse_file(file)
    row = _index_by_id(root).get(motion)
    if row is None:
        raise KeyError(f"{motion} is not in the Bones index at {root}")
    qpos, fps = _shard(root, row["shard"])
    start, frames = int(row["row"]), int(row["frames"])
    return qpos[start:start + frames].copy(), float(fps)


def load_bones_clip(file: str, robot_body_names: Sequence[str], robot_joint_names: Sequence[str], fk, name: str | None = None):
    from forget_me_not.environments.jax.tracking.motion import Clip, recompute_velocities

    if fk is None:
        raise ValueError(f"{file}: a Bones clip needs the robot model's forward kinematics (build_library's fk)")
    qpos, fps = load_qpos(file)
    missing = [joint for joint in robot_joint_names if joint not in G1_29DOF_JOINTS]
    if missing:
        raise ValueError(f"{file}: robot joints {missing} are not in the Bones G1 data")
    order = np.asarray([G1_29DOF_JOINTS.index(joint) for joint in robot_joint_names])
    joints = qpos[:, 7:36][:, order].astype(np.float32)
    root_pos = qpos[:, 0:3].astype(np.float32)
    root_quat_xyzw = qpos[:, [4, 5, 6, 3]].astype(np.float32)
    body_pos, body_quat = fk(root_pos, root_quat_xyzw, joints)
    body_pos = np.asarray(body_pos, dtype=np.float32)
    zeros = np.zeros_like
    clip = Clip(name=name or parse_file(file)[1], fps=float(fps), joint_pos=joints, joint_vel=zeros(joints), body_pos_w=body_pos,
                body_quat_w=np.asarray(body_quat, dtype=np.float32), body_lin_vel_w=zeros(body_pos), body_ang_vel_w=zeros(body_pos))
    return recompute_velocities(clip)


@dataclasses.dataclass(frozen=True)
class BonesSelection:
    """Selection of Bones-SEED motions, set by the config key tracker.bones."""

    categories: Tuple[str, ...] = ()  # empty = all but EXCLUDED_CATEGORIES
    max_clips: int | None = None
    max_hours: float | None = None
    per_category: bool = True  # spread a cap evenly over categories
    seed: int = 0
    min_s: float = 1.0
    max_s: float | None = None
    mirrors: bool = True
    styles: Tuple[str, ...] | None = ("neutral",)
    allow_flags: Tuple[str, ...] = ()  # a motion with another quality flag is dropped
    ids: Tuple[str, ...] = ()
    clip: Mapping[str, Any] = dataclasses.field(default_factory=dict)  # extra ClipSpec fields
    name_prefix: str = "bones_"
    root: str | None = None
    exclude_moves: Tuple[str, ...] = ()  # held-out moves, with all their takes and mirrors
    name_format: str | None = None  # format with id, category, category_index

    def __post_init__(self) -> None:
        for name in self.categories:
            if name not in CATEGORIES and name not in CATEGORY_GROUPS:
                raise ValueError(f"tracker.bones.categories: unknown category {name!r} (known: {CATEGORIES} and groups {sorted(CATEGORY_GROUPS)})")
        unknown = set(self.allow_flags) - set(FLAGS)
        if unknown:
            raise ValueError(f"tracker.bones.allow_flags: unknown flags {sorted(unknown)} (known: {FLAGS})")
        if self.max_clips is not None and self.max_clips < 1:
            raise ValueError(f"tracker.bones.max_clips must be >= 1 or None, got {self.max_clips}")
        if self.max_hours is not None and not self.max_hours > 0.0:
            raise ValueError(f"tracker.bones.max_hours must be > 0 or None, got {self.max_hours}")
        if self.min_s < 0.0 or (self.max_s is not None and self.max_s < self.min_s):
            raise ValueError(f"tracker.bones: need 0 <= min_s <= max_s, got {self.min_s}, {self.max_s}")
        if {"file", "name"} & set(self.clip):
            raise ValueError("tracker.bones.clip may not set file or name (the selection sets them)")

    @property
    def wanted_categories(self) -> Tuple[str, ...]:
        if not self.categories:
            return tuple(c for c in CATEGORIES if c not in EXCLUDED_CATEGORIES)
        out = []
        for name in self.categories:
            for category in CATEGORY_GROUPS.get(name, (name,)):
                if category not in out:
                    out.append(category)
        return tuple(out)


def selection_from_params(value: Mapping[str, Any]) -> BonesSelection:
    fields = dict(value)
    for key in ("categories", "allow_flags", "ids", "exclude_moves"):
        if key in fields and fields[key] is not None:
            fields[key] = tuple(str(v) for v in fields[key])
    if fields.get("styles") is not None:
        fields["styles"] = tuple(str(v) for v in fields["styles"])
    unknown = set(fields) - {field.name for field in dataclasses.fields(BonesSelection)}
    if unknown:
        raise ValueError(f"unknown tracker.bones settings {sorted(unknown)}")
    return BonesSelection(**fields)


def move_of(row: Mapping[str, Any]) -> str:
    """Return the name of the move, which all takes and mirrors of a motion share."""
    name = str(row["content_name"])
    return name[:-2] if int(row.get("mirror", 0) or 0) and name.endswith("_M") else name


def _row_passes(row: Mapping[str, Any], selection: BonesSelection, categories: Sequence[str]) -> bool:
    if row["category"] not in categories:
        return False
    if selection.exclude_moves and move_of(row) in _excluded(selection.exclude_moves):
        return False
    duration = float(row["duration_s"])
    if duration < selection.min_s or (selection.max_s is not None and duration > selection.max_s):
        return False
    if not selection.mirrors and int(row["mirror"]):
        return False
    if selection.styles is not None and row.get("style", "") not in selection.styles:
        return False
    flags = set(str(row.get("flags", "")).split())
    if flags - set(selection.allow_flags):
        return False
    return True


@functools.lru_cache(maxsize=8)
def _excluded(moves: Tuple[str, ...]) -> frozenset:
    return frozenset(moves)


def select(selection: BonesSelection, rows: Sequence[Mapping[str, Any]] | None = None) -> Tuple[Mapping[str, Any], ...]:
    rows = read_index(selection.root) if rows is None else rows
    categories = selection.wanted_categories
    if selection.ids:
        by_id = {row["id"]: row for row in rows}
        missing = [motion for motion in selection.ids if motion not in by_id]
        if missing:
            raise KeyError(f"tracker.bones.ids not in the index: {missing[:5]}")
        pool = [by_id[motion] for motion in selection.ids]
        return tuple(row for row in pool if _row_passes(row, selection, CATEGORIES))
    pool = sorted((row for row in rows if _row_passes(row, selection, categories)), key=lambda row: row["id"])
    rng = np.random.default_rng(selection.seed)
    if selection.max_clips is None and selection.max_hours is None:
        return tuple(sorted(pool, key=lambda row: (categories.index(row["category"]), row["id"])))
    groups = [[row for row in pool if row["category"] == category] for category in categories] if selection.per_category else [pool]
    groups = [[group[i] for i in rng.permutation(len(group))] for group in groups if group]
    picked, hours = [], 0.0
    # Pick in turns from each category so that a cap spreads evenly
    cursor = [0] * len(groups)
    while groups:
        progressed = False
        for g, group in enumerate(groups):
            if cursor[g] >= len(group):
                continue
            if selection.max_clips is not None and len(picked) >= selection.max_clips:
                break
            if selection.max_hours is not None and hours >= selection.max_hours:
                break
            row = group[cursor[g]]
            cursor[g] += 1
            picked.append(row)
            hours += float(row["duration_s"]) / 3600.0
            progressed = True
        if not progressed:
            break
    return tuple(sorted(picked, key=lambda row: (categories.index(row["category"]) if row["category"] in categories else 99, row["id"])))


def clip_dicts(selection: BonesSelection, rows: Sequence[Mapping[str, Any]] | None = None) -> Tuple[Dict[str, Any], ...]:
    root = None if selection.root is None else store_root(selection.root)
    out = []
    for row in select(selection, rows):
        file = f"{BONES_PREFIX}{row['id']}" if root is None else f"{BONES_PREFIX}{root}{ROOT_SEPARATOR}{row['id']}"
        if selection.name_format is not None:
            name = selection.name_format.format(id=row["id"], category=row["category"], category_index=CATEGORIES.index(row["category"]))
        else:
            name = f"{selection.name_prefix}{row['id']}"
        out.append({"file": file, "name": name, **dict(selection.clip)})
    if not out:
        raise ValueError(f"tracker.bones selects no motion ({selection})")
    return tuple(out)


EXPAND_KEYS = ("bones", "bones_chains")


def repo_path(path: str) -> Path:
    given = Path(path)
    for candidate in (given, Path.cwd() / given, *(parent / given for parent in Path(__file__).resolve().parents)):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{path}: not found as given, under {Path.cwd()} or under a parent folder of {__file__}")


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_chains(path: str, sha256: str | None = None) -> Dict[str, Any]:
    file = repo_path(path)
    if sha256 is not None and _sha256(file) != sha256:
        raise ValueError(f"{path}: sha256 {_sha256(file)} is not the config's {sha256} (the chains changed)")
    import json

    raw = file.read_bytes()
    return json.loads(gzip.decompress(raw) if str(file).endswith(".gz") else raw)


def chain_clip_dicts(value: Mapping[str, Any]) -> Tuple[Dict[str, Any], ...]:
    """Return one clip per chain of a bones_chains entry. A chain joins several motions in a row."""
    spec = dict(value)
    unknown = set(spec) - {"file", "sha256", "name", "groups", "clip", "expect_clips"}
    if unknown:
        raise ValueError(f"tracker clips bones_chains: unknown settings {sorted(unknown)}")
    data = read_chains(str(spec["file"]), spec.get("sha256"))
    blend = float(data["chain_blend_s"])
    groups = int(spec.get("groups", 1))
    out = []
    for k, pieces in enumerate(data["chains"]):
        rows = []
        for piece in pieces:
            p = {"file": piece["file"], "start_s": float(piece["start_s"]), "end_s": float(piece["end_s"])}
            if float(piece.get("hold_s", 0.0)) > 0.0:
                p["hold_s"] = float(piece["hold_s"])
            rows.append(p)
        out.append({"file": rows[0]["file"], "mode": "forward", "pieces": rows, "chain_blend_s": blend,
                    "name": str(spec.get("name", "chain{index:05d}")).format(index=k, group=k % groups), **dict(spec.get("clip") or {})})
    if spec.get("expect_clips") is not None and len(out) != int(spec["expect_clips"]):
        raise ValueError(f"tracker clips bones_chains: {len(out)} chains, the config expects {spec['expect_clips']}")
    return tuple(out)


def expand_clip_entry(entry: Mapping[str, Any]) -> Tuple[Dict[str, Any], ...] | None:
    """Return the clips of a bones or bones_chains list entry, or None for a single clip."""
    if not isinstance(entry, Mapping) or "file" in entry:
        return None
    keys = [key for key in EXPAND_KEYS if key in entry]
    if not keys:
        return None
    if len(entry) != 1:
        raise ValueError(f"a clip list entry {sorted(entry)}: an expanding entry holds one key of {EXPAND_KEYS} and nothing else")
    if keys[0] == "bones":
        params = dict(entry["bones"])
        expect = params.pop("expect_clips", None)
        out = clip_dicts(selection_from_params(params))
        if expect is not None and len(out) != int(expect):
            raise ValueError(f"tracker clips bones: {len(out)} motions selected, the config expects {expect}")
        return out
    return chain_clip_dicts(entry["bones_chains"])
