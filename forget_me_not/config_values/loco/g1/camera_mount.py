from __future__ import annotations

import dataclasses
import math
from importlib import resources
from pathlib import Path
from typing import Mapping, Sequence

import yaml

# Default mount, position in m and roll, pitch, yaw in rad
DEFAULT_LINK = "torso_link"
DEFAULT_XYZ = (0.0576235, 0.01753, 0.42987)
DEFAULT_RPY = (0.0, 0.8307767239493009, 0.0)

CAMERA_PROFILES_DIR = Path(str(resources.files("holosoma").joinpath("data", "robots", "g1", "camera_profiles")))

# Offsets of a robot profile, added to the default mount in the axes of torso_link
OFFSET_KEYS = {"d_roll_deg": 0.0, "d_pitch_deg": 0.0, "d_yaw_deg": 0.0, "d_xyz_m": (0.0, 0.0, 0.0)}

# MuJoCo camera axes (x right, y up, z back) in the URDF link axes (x forward, y left, z up)
_CAMERA_IN_LINK = ((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
_DECIMALS = 8


@dataclasses.dataclass(frozen=True)
class CameraMount:
    """Mount of the head camera: link, position in m and MuJoCo camera quaternion (w, x, y, z)."""

    link: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]


def camera_profiles() -> list[str]:
    return ["none", *sorted(path.stem for path in CAMERA_PROFILES_DIR.glob("*.yaml"))]


def camera_profile_offsets(profile: str | None) -> dict:
    if profile is None or profile == "none":
        return dict(OFFSET_KEYS)
    path = Path(profile)
    if path.suffix not in (".yaml", ".yml"):
        path = CAMERA_PROFILES_DIR / f"{profile}.yaml"
    if not path.is_file():
        raise ValueError(f"unknown camera profile {profile!r}: no {path} (known: {camera_profiles()})")
    data = yaml.safe_load(path.read_text()) or {}
    offsets = data.get("offsets", {})
    unknown = set(offsets) - set(OFFSET_KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown offset keys {sorted(unknown)} (known: {sorted(OFFSET_KEYS)})")
    merged = {**OFFSET_KEYS, **offsets}
    if len(merged["d_xyz_m"]) != 3:
        raise ValueError(f"{path}: d_xyz_m needs 3 values, got {merged['d_xyz_m']}")
    return merged


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def _matrix_quat(m: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = (0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2])
        q = ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    elif m[1][1] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2])
        q = ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1])
        q = ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)
    return tuple(-v for v in q) if q[0] < 0.0 else q  # type: ignore[return-value]


def mount_from_offsets(offsets: Mapping) -> CameraMount:
    offsets = {**OFFSET_KEYS, **offsets}
    roll = DEFAULT_RPY[0] + math.radians(offsets["d_roll_deg"])
    pitch = DEFAULT_RPY[1] + math.radians(offsets["d_pitch_deg"])
    yaw = DEFAULT_RPY[2] + math.radians(offsets["d_yaw_deg"])
    link = _rpy_matrix(roll, pitch, yaw)
    camera = [[sum(link[i][k] * _CAMERA_IN_LINK[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    # Adding 0.0 turns -0.0 into 0.0
    quat = tuple(round(v, _DECIMALS) + 0.0 for v in _matrix_quat(camera))
    position = tuple(round(base + float(delta), _DECIMALS) + 0.0 for base, delta in zip(DEFAULT_XYZ, offsets["d_xyz_m"]))
    return CameraMount(DEFAULT_LINK, position, quat)  # type: ignore[arg-type]


def head_camera_mount(profile: str | None = None) -> CameraMount:
    return mount_from_offsets(camera_profile_offsets(profile))
