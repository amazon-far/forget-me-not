from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

PARK_CENTRE = (0.0, 0.0, -5.0)
PARK_HALF = 0.05

# Each family draws its full extents (x, y, z) uniformly in [lo, hi] and is chosen by its weight
DEFAULT_FAMILIES: Tuple[Mapping[str, Any], ...] = (
    {"name": "crate", "weight": 0.4, "lo": (0.4, 0.4, 0.4), "hi": (0.7, 0.7, 0.8), "cube": True},
    {"name": "cabinet", "weight": 0.3, "lo": (0.4, 0.8, 1.0), "hi": (0.6, 1.2, 1.6), "cube": False},
    {"name": "pillar", "weight": 0.3, "lo": (0.25, 0.25, 2.0), "hi": (0.4, 0.4, 2.0), "cube": True},
)


@dataclasses.dataclass(frozen=True)
class LandmarkConfig:
    """Settings of the static boxes of the room (tracker.long_horizon.landmarks)."""

    count: int = 8
    clearance_m: float = 1.0  # least gap to the reference's body
    band_m: float = 2.5  # most extra gap of a kept place
    grid_m: float = 0.5
    frame_stride: int = 5
    max_rows: int = 512
    min_box_gap_m: float = 0.3
    seed: int = 0
    families: Tuple[Mapping[str, Any], ...] = DEFAULT_FAMILIES

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError(f"tracker.long_horizon.landmarks.count must be >= 1, got {self.count}")
        if not (self.clearance_m >= 0.0 and self.band_m > 0.0 and self.grid_m > 0.0 and self.frame_stride >= 1 and self.max_rows >= 1):
            raise ValueError(f"tracker.long_horizon.landmarks: bad clearance / band / grid / stride / rows: {self}")
        for family in self.families:
            if set(family) - {"name", "weight", "lo", "hi", "cube"} or len(family["lo"]) != 3 or len(family["hi"]) != 3:
                raise ValueError(f"tracker.long_horizon.landmarks family needs name, weight, lo (3), hi (3) and may have cube, got {dict(family)}")


@dataclasses.dataclass(frozen=True)
class LTConfig:
    landmarks: LandmarkConfig | None = None
    near: Any = None  # near_obstacles.NearConfig, None = off


def lt_config(value: Mapping[str, Any] | None) -> LTConfig | None:
    if value is None:
        return None
    value = dict(value)
    unknown = set(value) - {"landmarks", "near"}
    if unknown:
        raise ValueError(f"unknown tracker.long_horizon settings {sorted(unknown)}")
    if value.get("near") is not None:
        if value.get("landmarks") is not None:
            raise ValueError("tracker.long_horizon: the near obstacles and the landmarks both take the room's slots, set one of them")
        from forget_me_not.environments.jax.tracking import near_obstacles

        return LTConfig(near=near_obstacles.near_config(value["near"]))
    raw = value.get("landmarks")
    if raw is None:
        return LTConfig()
    raw = dict(raw)
    if "families" in raw:
        raw["families"] = tuple({k: (tuple(float(x) for x in v) if k in ("lo", "hi") else v) for k, v in dict(f).items()} for f in raw["families"])
    return LTConfig(landmarks=LandmarkConfig(**raw))


@dataclasses.dataclass(frozen=True)
class LandmarkTable:
    centre: np.ndarray  # [C, R, 3], unused rows parked
    half: np.ndarray
    rows: np.ndarray  # [C] used rows per clip, at least 1
    gap: np.ndarray  # [C, R] least gap to the reference (m)


def _box_gaps(points: np.ndarray, radius: np.ndarray, centres: np.ndarray, halves: np.ndarray) -> np.ndarray:
    """Return the least gap [M] of the spheres (points [P, 3], radius [P]) to each box [M, 3]."""
    best = np.full(centres.shape[0], np.inf)
    for lo in range(0, centres.shape[0], 32):
        c, h = centres[lo : lo + 32], halves[lo : lo + 32]
        gap = np.maximum(np.abs(points[None, :, :] - c[:, None, :]) - h[:, None, :], 0.0)
        distance = np.sqrt(np.sum(gap * gap, axis=-1)) - radius[None, :]
        best[lo : lo + 32] = np.min(distance, axis=-1)
    return best


def _sizes(cfg: LandmarkConfig, rng: np.random.Generator, count: int) -> np.ndarray:
    weights = np.asarray([float(f["weight"]) for f in cfg.families], dtype=np.float64)
    family = rng.choice(len(cfg.families), size=count, p=weights / weights.sum())
    out = np.zeros((count, 3))
    for k in range(count):
        f = cfg.families[int(family[k])]
        lo, hi = np.asarray(f["lo"], dtype=np.float64), np.asarray(f["hi"], dtype=np.float64)
        size = lo + rng.random(3) * (hi - lo)
        if f.get("cube", False):
            size[1] = size[0]
        out[k] = size
    return out


def build_table(cfg: LandmarkConfig, library: Any, spheres: Any, root_body: int) -> LandmarkTable:
    from forget_me_not.environments.jax.tracking import obstacles as obstacles_module

    body_pos = np.asarray(library.frames.body_pos_w)
    body_quat = np.asarray(library.frames.body_quat_w)
    radius_all = np.asarray(spheres.radius, dtype=np.float64)
    tables = []
    for clip in range(int(library.num_clips)):
        start, end = int(library.clip_start[clip]), int(library.clip_end[clip])
        frames = np.arange(start, end, int(cfg.frame_stride))
        balls = obstacles_module.reference_spheres(spheres, body_pos[frames], body_quat[frames])
        points = balls.reshape(-1, 3)
        radius = np.tile(radius_all, len(frames))
        root = body_pos[start:end, root_body, :2].astype(np.float64)
        reach = cfg.clearance_m + cfg.band_m + 1.0
        lo_xy, hi_xy = root.min(axis=0) - reach, root.max(axis=0) + reach
        gx = np.arange(lo_xy[0], hi_xy[0] + 1e-9, cfg.grid_m)
        gy = np.arange(lo_xy[1], hi_xy[1] + 1e-9, cfg.grid_m)
        xy = np.stack(np.meshgrid(gx, gy, indexing="ij"), axis=-1).reshape(-1, 2)
        rng = np.random.default_rng([int(cfg.seed), clip])
        sizes = _sizes(cfg, rng, xy.shape[0])
        centres = np.concatenate([xy, sizes[:, 2:3] / 2.0], axis=-1)
        halves = sizes / 2.0
        dist = np.min(np.linalg.norm(xy[:, None, :] - root[None, :: int(cfg.frame_stride), :], axis=-1), axis=-1) - np.max(halves[:, :2], axis=-1)
        near = (dist <= cfg.clearance_m + cfg.band_m + 0.5) & (dist >= cfg.clearance_m - 1.0)
        gaps = np.full(xy.shape[0], -np.inf)
        if np.any(near):
            gaps[near] = _box_gaps(points, radius, centres[near], halves[near])
        keep = np.flatnonzero((gaps >= cfg.clearance_m) & (gaps <= cfg.clearance_m + cfg.band_m))
        if keep.size > cfg.max_rows:
            keep = np.sort(rng.choice(keep, size=cfg.max_rows, replace=False))
        tables.append((centres[keep], halves[keep], gaps[keep]))
    rows = max(1, max(t[0].shape[0] for t in tables))
    num = int(library.num_clips)
    centre = np.broadcast_to(np.asarray(PARK_CENTRE), (num, rows, 3)).copy()
    half = np.full((num, rows, 3), PARK_HALF)
    gap = np.zeros((num, rows))
    used = np.ones(num, dtype=np.int64)
    for clip, (c, h, g) in enumerate(tables):
        if c.shape[0]:
            centre[clip, : c.shape[0]], half[clip, : c.shape[0]], gap[clip, : c.shape[0]] = c, h, g
            used[clip] = c.shape[0]
    return LandmarkTable(centre=centre.astype(np.float32), half=half.astype(np.float32), rows=used, gap=gap.astype(np.float32))


def draw(cfg: LandmarkConfig, table: LandmarkTable, key: jax.Array, clip: jax.Array, slots: int) -> Tuple[jax.Array, jax.Array]:
    """Return centres and halves [N, slots, 3] of the drawn places. Places that clash are parked."""
    n = clip.shape[0]
    rows = jnp.asarray(table.rows)[clip]
    pick = jnp.floor(jax.random.uniform(key, (n, int(cfg.count))) * rows[:, None]).astype(jnp.int32)
    pick = jnp.minimum(pick, rows[:, None] - 1)
    centres = jnp.asarray(table.centre)[clip[:, None], pick]
    halves = jnp.asarray(table.half)[clip[:, None], pick]
    keep = jnp.ones((n, int(cfg.count)), dtype=bool)
    for k in range(1, int(cfg.count)):
        apart = jnp.maximum(jnp.abs(centres[:, k : k + 1, :2] - centres[:, :k, :2]) - halves[:, k : k + 1, :2] - halves[:, :k, :2], 0.0)
        gap = jnp.sqrt(jnp.sum(apart * apart, axis=-1))
        clash = jnp.any(((gap < float(cfg.min_box_gap_m)) | (pick[:, k : k + 1] == pick[:, :k])) & keep[:, :k], axis=-1)
        keep = keep.at[:, k].set(~clash)
    park_c = jnp.broadcast_to(jnp.asarray(PARK_CENTRE, dtype=centres.dtype), centres.shape)
    centres = jnp.where(keep[..., None], centres, park_c)
    halves = jnp.where(keep[..., None], halves, jnp.full_like(halves, PARK_HALF))
    extra = int(slots) - int(cfg.count)
    if extra > 0:
        centres = jnp.concatenate([centres, jnp.broadcast_to(jnp.asarray(PARK_CENTRE, dtype=centres.dtype), (n, extra, 3))], axis=1)
        halves = jnp.concatenate([halves, jnp.full((n, extra, 3), PARK_HALF, dtype=halves.dtype)], axis=1)
    return centres, halves


# Target of the auxiliary head for the robot's pose relative to its start and to the reference
POSE_TARGET_TERM = "pose_and_target"
POSE_TARGET_WIDTH = 8
ROOM_RADIUS_M = 4.0
DRIFT_LIMIT_M = 1.5
SELF_SCALE_M = 2.0 * ROOM_RADIUS_M + DRIFT_LIMIT_M
TARGET_SCALE_M = DRIFT_LIMIT_M


def pose_and_target_value(root_pos: jax.Array, root_quat_xyzw: jax.Array, start: jax.Array, reference_pos: jax.Array,
                          reference_quat_xyzw: jax.Array, robot_ref_pos: jax.Array, robot_ref_quat_xyzw: jax.Array) -> jax.Array:
    """Return the target [N, 8] of the auxiliary pose head, each part as (ahead, left, sin, cos).
    0 to 3: the root's displacement and turn since the start, the displacement over SELF_SCALE_M.
    4 to 7: the reference torso relative to the robot's torso, the offset over TARGET_SCALE_M."""
    from forget_me_not.environments.jax import observations as observations_module
    from forget_me_not.environments.jax.tracking import terms as terms_module

    delta = root_pos[:, :2] - start[:, :2]
    c, s = jnp.cos(start[:, 3]), jnp.sin(start[:, 3])
    forward = c * delta[:, 0] + s * delta[:, 1]
    left = -s * delta[:, 0] + c * delta[:, 1]
    turn = observations_module.yaw_of_xyzw(root_quat_xyzw) - start[:, 3]
    heading = terms_module.lateral_heading(robot_ref_quat_xyzw)
    drift = reference_pos[:, :2] - robot_ref_pos[:, :2]
    ch, sh = jnp.cos(heading), jnp.sin(heading)
    ahead = ch * drift[:, 0] + sh * drift[:, 1]
    side = -sh * drift[:, 0] + ch * drift[:, 1]
    dyaw = terms_module.lateral_heading(reference_quat_xyzw) - heading
    return jnp.stack([forward / SELF_SCALE_M, left / SELF_SCALE_M, jnp.sin(turn), jnp.cos(turn),
                      ahead / TARGET_SCALE_M, side / TARGET_SCALE_M, jnp.sin(dyaw), jnp.cos(dyaw)], axis=-1)


def pose_and_target_errors(prediction: jax.Array, target: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return four errors [B]: own place (m), heading (deg), target place (m), heading (deg)."""
    prediction = prediction.astype(jnp.float32)
    target = target.astype(jnp.float32)

    def angle(p, t):
        return jnp.degrees(jnp.abs(jnp.arctan2(p[:, 0] * t[:, 1] - p[:, 1] * t[:, 0], p[:, 1] * t[:, 1] + p[:, 0] * t[:, 0])))

    self_xy = SELF_SCALE_M * jnp.sqrt(jnp.sum((prediction[:, 0:2] - target[:, 0:2]) ** 2, axis=-1))
    target_xy = TARGET_SCALE_M * jnp.sqrt(jnp.sum((prediction[:, 4:6] - target[:, 4:6]) ** 2, axis=-1))
    return self_xy, angle(prediction[:, 2:4], target[:, 2:4]), target_xy, angle(prediction[:, 6:8], target[:, 6:8])
