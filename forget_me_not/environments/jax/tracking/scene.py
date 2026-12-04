from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import types

from forget_me_not.config_values import realism as realism_knobs
from forget_me_not.environments.jax import clutter as clutter_module
from forget_me_not.environments.jax import curriculum as curriculum_module
from forget_me_not.environments.jax import realism as realism_module
from forget_me_not.environments.jax import terrain as terrain_module
from forget_me_not.environments.jax import wide_course as wide_module
from forget_me_not.environments.jax.arena import yaw_matrix, yaw_quat_wxyz
from forget_me_not.environments.jax.tracking import command as command_module
from forget_me_not.environments.jax.tracking import terms as terms_module
from forget_me_not.environments.jax.tracking.box import BoxTrackingEnvJax
from forget_me_not.environments.jax.tracking.config import TRACKER_PARAMS_KEY, motion_command_params
from forget_me_not.environments.jax.tracking.env import EVAL_KEYS_PREFIX, LOG_KEYS_PREFIX, TrackingEnvJax

PARK_Z = -5.0  # height of unused boxes, below the pit (m)
PARK_HALF = 0.05
BOX_BOTTOM_MARGIN = 0.0
BODY_GROUPS = (
    ("legs", ("hip", "knee")),
    ("feet", ("ankle",)),
    ("torso", ("pelvis", "torso")),
    ("arms", ("shoulder", "elbow")),
    ("hands", ("wrist", "hand")),
)
HOME_SUCCESS = "x/home_success"
FEET_GAP = "feet_gap"
TASK_ENDINGS_EE_OFF_M = 10.0


def home_reached(view: Any) -> jax.Array:
    """Return whether the torso is above the start platform, which is terrain box 1. Shape [N]."""
    centre, half = view.terrain_box_pos[:, 1, :2], view.terrain_box_half[:, 1, :2]
    return jnp.all(jnp.abs(view.robot_ref_pos[:, :2] - centre) <= half, axis=-1)
HOME_STARTS = "x/home_start_share"
STONE_LEVEL = "x/stone_level"
ERR_NONFINITE = "x/nonfinite_err_share"
START_TIME_KEY = "x_start_time"
HOME_START_S = 0.5  # latest start time in the clip that counts for the success rate (s)
SUCCESS_EPISODES = 1000.0


@dataclasses.dataclass(frozen=True)
class SceneConfig:
    """Settings of tracker.scene, the stepping stones scene around the reference motion."""

    layout: str = "pitch"
    pitch: float = 0.69  # distance between stone centres (m)
    stone_size: float = 0.69
    home_size: Tuple[float, float] = (2.4, 2.4)  # x, y (m)
    far_size: Tuple[float, float] = (1.8, 2.0)
    pit_z: float = -0.6
    max_stones: int = 12
    # Largest changes of a stone (m), reached at level 1: side lost, centre shift, height shift
    shrink: float = 0.4
    jitter: float = 0.12
    height: float = 0.02
    level: float = 0.0  # curriculum difficulty in [0, 1]
    curriculum: bool = False
    # Corridor layout only
    path_amplitude: float = 0.6  # largest lateral step per stone at level 1 (m)
    path_step_min: float = 0.4  # smallest step as a share of path_amplitude
    path_walk_limit: float = 0.9  # largest lateral offset of the path (m)
    path_reversion: float = 1.0  # 1 = plain random walk
    platform_jitter: float = 1.0  # lateral freedom of the second platform, in path steps
    far_limit: float | None = None  # largest lateral offset of the second platform (m)
    wide: Mapping[str, float] | None = None
    realism: Mapping[str, float] | None = None
    start_margin: float = 0.1
    failures_at_start: bool = False
    back_starts: bool = False
    box_follows_platform: bool = False
    # Terminations
    task_endings: bool = False  # end an episode only on a task failure
    copy_t_endings: bool = False  # also end on the tracking error terminations
    feet_gap_m: float = 0.2  # ankle depth below the stone tops that ends an episode
    box_fallen_m: float = 0.1  # box depth below the platform tops that ends an episode
    box_tilt_rad: float = 0.785

    def __post_init__(self) -> None:
        if self.layout not in ("pitch", "footholds", "corridor"):
            raise ValueError(f"scene.layout must be 'pitch', 'footholds' or 'corridor', got {self.layout!r}")
        if self.pitch <= 0.0 or self.stone_size <= 0.0 or self.max_stones < 1 or self.pit_z >= 0.0:
            raise ValueError(f"scene: bad geometry {self}")
        if not 0.0 <= self.level <= 1.0:
            raise ValueError(f"scene.level must be in [0, 1], got {self.level}")
        if self.layout == "corridor":
            if abs(self.pit_z + terrain_module.PIT_DEPTH) > 1e-9:
                raise ValueError(f"scene.layout corridor: the stepping stones pit is {terrain_module.PIT_DEPTH} m deep, pit_z is {self.pit_z}")
            if self.far_limit is not None and not 0.0 <= self.far_limit <= self.path_walk_limit:
                raise ValueError(f"scene.far_limit must be in [0, path_walk_limit], got {self.far_limit}")
            if not 0.0 <= self.path_step_min <= 1.0 or self.path_amplitude < 0.0 or self.start_margin < 0.0:
                raise ValueError(f"scene: bad corridor path {self}")
        if self.box_follows_platform and self.layout != "corridor":
            raise ValueError("scene.box_follows_platform needs layout 'corridor' (the far platform that follows the path)")
        if self.realism is not None and (self.layout != "corridor" or self.wide is None):
            raise ValueError("scene.realism (W's realism scene) needs the corridor layout on the wide course (scene.wide)")

    @property
    def far_offset_limit(self) -> float:
        if self.layout != "corridor":
            return 0.0
        return self.path_walk_limit if self.far_limit is None else float(self.far_limit)

    @property
    def slots(self) -> int:
        return 2 + int(self.max_stones) + realism_slots(self)


REALISM_KEEP_M = 0.6  # distance of the objects around the stones from the reference's path (m)


def realism_slots(scene: "SceneConfig") -> int:
    """Return the number of boxes for the objects around the stones (room, pillars, clutter)."""
    if scene.realism is None:
        return 0
    given, posts = dict(scene.realism), int(scene.max_stones)
    if float(given.get("realism_room_objects", 0.0)) > 0.0:
        raise ValueError("scene.realism: room_objects's moving stairs and free pillars (realism_room_objects) are for the stepping stones realism course; the tracker "
                         "room keeps the clip's route clear with axis-aligned boxes and has no slots for them")
    room = float(given.get("realism_room", 0.0)) > 0.0
    legs = 2 * realism_knobs.HANDLE_U_LEGS * posts if float(given.get("realism_handle_u", 0.0)) > 0.0 else 0
    pillars = realism_knobs.PILLAR_SLOTS if room and float(given.get("realism_room_pillars", 0.0)) > 0.0 else 0
    return (clutter_module.SLOTS + realism_module.GRID_SLOTS + 2 * posts + (realism_knobs.ROOM_SLOTS if room else 0) + legs
            + pillars)


def scene_config(value: Mapping[str, Any] | None) -> SceneConfig | None:
    if not value:
        return None
    fields = dict(value)
    for key in ("home_size", "far_size"):
        if key in fields:
            fields[key] = tuple(float(v) for v in fields[key])
    return SceneConfig(**fields)


@dataclasses.dataclass(frozen=True)
class SceneTables:
    """Boxes per clip at difficulty 0. Box order: start platform, second platform, stones."""

    centres: jax.Array  # [clips, boxes, 3]
    halves: jax.Array
    is_stone: jax.Array
    floor_centre: jax.Array
    floor_half: jax.Array
    stones: np.ndarray
    home_xy: jax.Array | None = None
    corridor: Any = None
    stand_x: jax.Array | None = None
    route_lo: jax.Array | None = None
    route_hi: jax.Array | None = None


def way_out_frames(library: Any, clip: int) -> Tuple[int, int]:
    """Return the frames [start, end) of the clip's way out, up to the start of the waiting time."""
    start, end = int(library.clip_start[clip]), int(library.clip_end[clip])
    reversal = int(library.clip_reversal[clip])
    if reversal < 0:
        return start, end
    stand = 0 if library.clip_stand is None else int(library.clip_stand[clip])
    return start, max(start + 2, reversal - stand)


def clip_layout(scene: SceneConfig, root_xy: np.ndarray, back_xy: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray, int]:
    """Place stones evenly along the root path [F, 2]. Return centres, halves [S, 3] and count."""
    home_xy, far_xy = root_xy[0], root_xy[-1]
    home_half = np.asarray(scene.home_size, dtype=np.float64) / 2.0
    far_half = np.asarray(scene.far_size, dtype=np.float64) / 2.0
    gap_start, gap_end = home_xy[0] + home_half[0], far_xy[0] - far_half[0]
    gap = gap_end - gap_start
    if gap <= 0.0:
        raise ValueError(f"scene: the far platform (root x {far_xy[0]:.2f}) overlaps home (x {home_xy[0]:.2f}): the way out is too short")
    stones = max(1, int(round(gap / scene.pitch)))
    if stones > scene.max_stones:
        raise ValueError(f"scene: the way out needs {stones} stone columns, max_stones is {scene.max_stones}")
    pitch = gap / stones
    depth = -scene.pit_z / 2.0
    centres = np.zeros((scene.slots, 3))
    halves = np.full((scene.slots, 3), PARK_HALF)
    centres[:, 2] = PARK_Z
    centres[0] = (home_xy[0], home_xy[1], -depth)
    halves[0] = (home_half[0], home_half[1], depth)
    centres[1] = (far_xy[0], far_xy[1], -depth)
    halves[1] = (far_half[0], far_half[1], depth)
    paths = [root_xy] + ([back_xy] if back_xy is not None and len(back_xy) > 1 else [])
    orders = [np.argsort(path[:, 0], kind="stable") for path in paths]
    for k in range(stones):
        x = gap_start + pitch * (k + 0.5)
        y = float(np.mean([np.interp(x, path[order, 0], path[order, 1]) for path, order in zip(paths, orders)]))
        centres[2 + k] = (x, y, -depth)
        halves[2 + k] = (pitch / 2.0, scene.stone_size / 2.0, depth)
    return centres, halves, stones


def corridor_layout(scene: SceneConfig, root_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    home_xy, far_xy = root_xy[0], root_xy[-1]
    home_half = np.asarray(scene.home_size, dtype=np.float64) / 2.0
    far_half = np.asarray(scene.far_size, dtype=np.float64) / 2.0
    gap_start = home_xy[0] + home_half[0]
    gap = far_xy[0] - far_half[0] - gap_start
    if gap <= 0.0:
        raise ValueError(f"scene: the far platform (root x {far_xy[0]:.2f}) overlaps home (x {home_xy[0]:.2f}): the way out is too short")
    stones = max(1, int(round(gap / scene.pitch)))
    if stones > scene.max_stones:
        raise ValueError(f"scene: the way out needs {stones} stone columns, max_stones is {scene.max_stones}")
    depth = -scene.pit_z / 2.0
    centres = np.zeros((scene.slots, 3))
    halves = np.full((scene.slots, 3), PARK_HALF)
    centres[:, 2] = PARK_Z
    centres[0] = (home_xy[0], home_xy[1], -depth)
    halves[0] = (home_half[0], home_half[1], depth)
    centres[1] = (gap_start + stones * scene.pitch + far_half[0], home_xy[1], -depth)
    halves[1] = (far_half[0], far_half[1], depth)
    for k in range(stones):
        centres[2 + k] = (gap_start + scene.pitch * (k + 0.5), home_xy[1], -depth)
        halves[2 + k] = (scene.stone_size / 2.0, scene.stone_size / 2.0, depth)
    return centres, halves, stones


def corridor_terrain(scene: SceneConfig, stones: int) -> terrain_module.CorridorTerrain:
    """Return the stepping stones generator with the start platform's centre at the origin."""
    if scene.wide is not None:
        stones = int(scene.max_stones)
    home_half = np.asarray(scene.home_size, dtype=np.float32) / 2.0
    far_half = np.asarray(scene.far_size, dtype=np.float32) / 2.0
    depth = np.float32(terrain_module.PIT_DEPTH / 2.0)
    far_x = home_half[0] + stones * np.float32(scene.pitch) + far_half[0]
    static_positions = np.array([[0.0, 0.0, -terrain_module.PIT_DEPTH - terrain_module.FLOOR_HALF_THICKNESS],
                                 [0.0, 0.0, -depth], [far_x, 0.0, -depth]], dtype=np.float32)
    static_half_sizes = np.array([[50.0, 50.0, terrain_module.FLOOR_HALF_THICKNESS], [home_half[0], home_half[1], depth],
                                  [far_half[0], far_half[1], depth]], dtype=np.float32)
    stone_x = home_half[0] + (np.arange(stones, dtype=np.float32) + np.float32(0.5)) * np.float32(scene.pitch)
    stone_centres = np.stack([stone_x, np.zeros_like(stone_x)], axis=-1).astype(np.float32)
    return terrain_module.CorridorTerrain(
        static_positions=static_positions, static_half_sizes=static_half_sizes, stone_centres=stone_centres,
        vertical_scale=0.005, target_difficulty=1.0, initial_difficulty=0.0, stone_height_scale=float(scene.height),
        box_geom_ids=np.arange(terrain_module.FIRST_STONE + stones), env_origin=np.zeros(3, np.float32),
        goal_position=np.array([far_x, 0.0, 0.0], np.float32), stone_size=float(scene.stone_size),
        stone_shrink=float(scene.shrink), stone_jitter=float(scene.jitter), stone_width=None,
        path_amplitude=float(scene.path_amplitude), path_span=None, path_bridge=False, platform_follows_path=True,
        platform_jitter_scale=float(scene.platform_jitter), stone_difficulty=None, path_mode="random_walk",
        path_walk_limit=float(scene.path_walk_limit), path_step_min=float(scene.path_step_min),
        path_reversion=float(scene.path_reversion), stone_rows=1, stone_pitch=float(scene.pitch), columns_min=None,
        wide=None if scene.wide is None else wide_module.WideSpec.from_given(
            dict(scene.wide), stones, None, jitter=float(scene.jitter), height_scale=float(scene.height), vertical_scale=0.005,
            walk_amplitude=float(scene.path_amplitude), walk_step_min=float(scene.path_step_min), walk_limit=float(scene.path_walk_limit)))


def wide_far_slide(scene: SceneConfig, corridor: Any) -> float:
    """Return the largest shift of the second platform along x on the wide course (m)."""
    if scene.layout != "corridor" or scene.wide is None or corridor is None or corridor.wide is None:
        return 0.0
    easy, lo1, hi1, _, _ = corridor.wide.knobs["pitch"]
    return 0.5 * max(easy, lo1, hi1) + float(corridor.wide.jitter)


def wide_stand_count(terrain: terrain_module.CorridorTerrain, stand_x: jax.Array, level: jax.Array, noise: jax.Array,
                     path_noise: jax.Array) -> jax.Array:
    """Return the stone count that puts the second platform nearest to stand_x. Shape [N]."""
    geometry = level * terrain.target_difficulty
    if terrain.stone_difficulty is not None:
        geometry = jnp.full_like(geometry, terrain.stone_difficulty)
    extra = wide_module.EPISODE_UNIFORMS
    line = wide_module.stone_line(terrain.wide, geometry, noise, path_noise[:, 2:2 + terrain.num_columns], path_noise[:, -extra:])
    x_front = float(terrain.static_positions[1, 0] + terrain.static_half_sizes[1, 0])
    far_half = float(terrain.static_half_sizes[2, 0])
    far_centre = x_front + line["x"] + 0.5 * line["size"][:, None] + line["last_gap"][:, None] + far_half
    return (jnp.argmin(jnp.abs(far_centre - stand_x[:, None]), axis=1) + 1).astype(jnp.int32)


def wide_draws(key: jax.Array, num_envs: int, terrain: terrain_module.CorridorTerrain) -> Tuple[jax.Array, jax.Array]:
    line_key, jitter_key = jax.random.split(key)
    u = wide_module.sample(line_key, num_envs, terrain.num_stones)
    path_noise = jnp.concatenate([jnp.zeros((num_envs, 2)), u["walk_u"], jax.random.uniform(jitter_key, (num_envs, 1)), u["episode_u"]], axis=1)
    return u["noise"], path_noise


def back_leg_allowed(library: Any) -> np.ndarray:
    allowed = np.asarray(library.start_allowed, dtype=bool).copy()
    for reversal, end in zip(np.asarray(library.clip_reversal), np.asarray(library.clip_end)):
        if reversal >= 0:
            allowed[int(reversal) : int(end) - 2] = True
    return allowed


def platform_starts(scene: SceneConfig, tables: SceneTables, library: Any, bodies: Tuple[int, ...]) -> np.ndarray:
    """Return the frames [T] where all bodies stand on a platform, start_margin from its edge."""
    body_pos = np.asarray(library.frames.body_pos_w)[:, list(bodies), :2].astype(np.float64)
    frame_clip = np.asarray(library.frame_clip)
    centres, halves = np.asarray(tables.centres), np.asarray(tables.halves)
    margin, slide = float(scene.start_margin), scene.far_offset_limit
    slide_x = wide_far_slide(scene, tables.corridor)
    rel_home = np.abs(body_pos - centres[frame_clip, 0][:, None, :2])
    on_home = np.all(rel_home <= halves[frame_clip, 0][:, None, :2] - margin, axis=(1, 2))
    rel_far = np.abs(body_pos - centres[frame_clip, 1][:, None, :2])
    room = halves[frame_clip, 1][:, None, :2] - margin - np.array([slide_x, slide])
    on_far = np.all(rel_far <= room, axis=(1, 2))
    stand_room = halves[frame_clip, 1][:, None, :2] - (margin if slide_x == 0.0 else 0.0) - np.array([slide_x, slide])
    on_far_stand = np.all(rel_far <= stand_room, axis=(1, 2))
    for clip in range(library.num_clips):
        reversal = int(library.clip_reversal[clip])
        if reversal > 0 and not on_far_stand[reversal - 1]:
            raise ValueError(f"scene: clip {clip}'s stand is not {margin} m inside the far platform at its offset limit {slide} m")
    allowed = np.asarray(library.start_allowed, dtype=bool) & (on_home | on_far)
    for clip in range(library.num_clips):
        if not allowed[frame_clip == clip].any():
            raise ValueError(f"scene: clip {clip} keeps no start on a platform")
    return allowed


# A foot stands when it is below FOOT_Z (m) and slower than FOOT_SPEED (m/s)
FOOT_Z = 0.08
FOOT_SPEED = 0.25
MIN_STANCE_FRAMES = 5


def footholds(foot_pos: np.ndarray, fps: float) -> np.ndarray:
    """Return the mean position [K, 2] of each stance phase of a foot path [F, 3]."""
    speed = np.linalg.norm(np.gradient(foot_pos[:, :2], axis=0), axis=1) * fps
    planted = (foot_pos[:, 2] < FOOT_Z) & (speed < FOOT_SPEED)
    out, start = [], None
    for t, flag in enumerate(np.concatenate([planted, [False]])):
        if flag and start is None:
            start = t
        elif not flag and start is not None:
            if t - start >= MIN_STANCE_FRAMES:
                out.append(foot_pos[start:t, :2].mean(axis=0))
            start = None
    return np.asarray(out, dtype=np.float64).reshape(-1, 2)


def foothold_layout(scene: SceneConfig, root_xy: np.ndarray, holds: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """Place one stone under each foothold [K, 2] that is not on a platform."""
    home_xy, far_xy = root_xy[0], root_xy[-1]
    home_half = np.asarray(scene.home_size, dtype=np.float64) / 2.0
    far_half = np.asarray(scene.far_size, dtype=np.float64) / 2.0
    if far_xy[0] - far_half[0] <= home_xy[0] + home_half[0]:
        raise ValueError(f"scene: the far platform (root x {far_xy[0]:.2f}) overlaps home (x {home_xy[0]:.2f}): the way out is too short")
    on_home = np.all(np.abs(holds - home_xy) <= home_half - 0.05, axis=1)
    on_far = np.all(np.abs(holds - far_xy) <= far_half - 0.05, axis=1)
    holds = holds[~(on_home | on_far)]
    holds = holds[np.argsort(holds[:, 0], kind="stable")]
    stones = len(holds)
    if stones > scene.max_stones:
        raise ValueError(f"scene: the reference has {stones} footholds off the platforms, max_stones is {scene.max_stones}")
    depth = -scene.pit_z / 2.0
    centres = np.zeros((scene.slots, 3))
    halves = np.full((scene.slots, 3), PARK_HALF)
    centres[:, 2] = PARK_Z
    centres[0] = (home_xy[0], home_xy[1], -depth)
    halves[0] = (home_half[0], home_half[1], depth)
    centres[1] = (far_xy[0], far_xy[1], -depth)
    halves[1] = (far_half[0], far_half[1], depth)
    for k, (x, y) in enumerate(holds):
        centres[2 + k] = (x, y, -depth)
        halves[2 + k] = (scene.stone_size / 2.0, scene.stone_size / 2.0, depth)
    return centres, halves, stones


def build_tables(scene: SceneConfig, library: Any, root_body: int, foot_bodies: Tuple[int, ...] = ()) -> SceneTables:
    body_pos = np.asarray(library.frames.body_pos_w)
    centres, halves, is_stone, floors, floor_halves, counts = [], [], [], [], [], []
    for clip in range(library.num_clips):
        start, end = way_out_frames(library, clip)
        way_out = body_pos[start:end].astype(np.float64)
        if way_out[-1, root_body, 0] < way_out[0, root_body, 0]:
            # Reverse a clip that walks toward negative x so that it gets the same scene
            way_out = way_out[::-1]
        back, back_full = None, None
        replays = True if library.clip_replays is None else bool(library.clip_replays[clip])
        if int(library.clip_reversal[clip]) >= 0 and not replays:
            back_full = body_pos[int(library.clip_reversal[clip]) : int(library.clip_end[clip])].astype(np.float64)
        scene_paths = getattr(library.clips[clip], "scene", None)
        if scene_paths is not None:
            # A segment of a longer clip gets the scene of the whole clip
            way_out = np.asarray(scene_paths[0], dtype=np.float64)
            back_full = None if scene_paths[1] is None else np.asarray(scene_paths[1], dtype=np.float64)
        if back_full is not None:
            back = back_full[:, root_body, :2]
        if scene.layout == "footholds":
            if not foot_bodies:
                raise ValueError("scene.layout footholds needs the foot bodies")
            paths = [way_out] + ([back_full] if back_full is not None else [])
            holds = np.concatenate([footholds(path[:, foot], float(library.fps)) for path in paths for foot in foot_bodies])
            c, h, n = foothold_layout(scene, way_out[:, root_body, :2], holds)
        elif scene.layout == "corridor":
            c, h, n = corridor_layout(scene, way_out[:, root_body, :2])
        else:
            c, h, n = clip_layout(scene, way_out[:, root_body, :2], back)
        centres.append(c)
        halves.append(h)
        is_stone.append(np.arange(scene.slots) - 2 < n)
        is_stone[-1][:2] = False
        counts.append(n)
        lo, hi = c[:2 + n, :2] - h[:2 + n, :2], c[:2 + n, :2] + h[:2 + n, :2]
        middle, half_xy = (lo.min(0) + hi.max(0)) / 2.0, (hi.max(0) - lo.min(0)) / 2.0 + 4.0
        floors.append((middle[0], middle[1], scene.pit_z - 0.05))
        floor_halves.append((half_xy[0], half_xy[1], 0.05))
    as_jnp = lambda value, dtype=jnp.float32: jnp.asarray(np.asarray(value), dtype=dtype)  # noqa: E731
    home_xy, corridor, stand_x, route_lo, route_hi = None, None, None, None, None
    if scene.layout == "corridor":
        if len(set(counts)) != 1:
            raise ValueError(f"scene.layout corridor: every clip needs the same stone columns, got {counts}")
        corridor = corridor_terrain(scene, counts[0])
        home_xy = as_jnp([c[0, :2] for c in centres])
        if scene.wide is not None:
            stand_x = as_jnp([c[1, 0] - c[0, 0] for c in centres])
        if scene.realism is not None:
            route = [body_pos[int(library.clip_start[k]):int(library.clip_end[k]), root_body, :2] - centres[k][0, :2]
                     for k in range(library.num_clips)]
            route_lo, route_hi = as_jnp([r.min(0) for r in route]), as_jnp([r.max(0) for r in route])
        floor_halves = [(fh[0], max(fh[1], scene.home_size[1] / 2.0 + scene.path_walk_limit + 4.0), fh[2]) for fh in floor_halves]
    return SceneTables(centres=as_jnp(centres), halves=as_jnp(halves), is_stone=jnp.asarray(np.asarray(is_stone)),
                       floor_centre=as_jnp(floors), floor_half=as_jnp(floor_halves), stones=np.asarray(counts),
                       home_xy=home_xy, corridor=corridor, stand_x=stand_x, route_lo=route_lo, route_hi=route_hi)


def draw(scene: SceneConfig, tables: SceneTables, key: jax.Array, clip: jax.Array, level: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Draw the boxes of each environment at its curriculum difficulty."""
    if scene.layout == "corridor":
        return corridor_draw(scene, tables, key, clip, level)
    centres, halves, stone = tables.centres[clip], tables.halves[clip], tables.is_stone[clip]
    num_envs, slots = clip.shape[0], centres.shape[1]
    jitter_key, height_key = jax.random.split(key)
    lv = level[:, None]
    shrink = jnp.where(stone, scene.shrink * lv / 2.0, 0.0)
    halves = halves.at[..., 0].add(-shrink).at[..., 1].add(-shrink)
    jitter = jax.random.uniform(jitter_key, (num_envs, slots, 2), minval=-1.0, maxval=1.0) * (scene.jitter * lv)[..., None]
    centres = centres.at[..., :2].add(jnp.where(stone[..., None], jitter, 0.0))
    top = jnp.round(jax.random.uniform(height_key, (num_envs, slots), minval=-1.0, maxval=1.0) * scene.height * lv / 0.005) * 0.005
    top = jnp.where(stone, top, 0.0)
    # The top of a stone moves and its bottom stays on the pit floor
    centres = centres.at[..., 2].add(jnp.where(stone, top / 2.0, 0.0))
    halves = halves.at[..., 2].add(jnp.where(stone, top / 2.0, 0.0))
    return tables.floor_centre[clip], tables.floor_half[clip], centres, halves


def corridor_draw(scene: SceneConfig, tables: SceneTables, key: jax.Array, clip: jax.Array, level: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    terrain = tables.corridor
    num_envs = clip.shape[0]
    if terrain.wide is not None:
        noise, path_noise = wide_draws(key, num_envs, terrain)
        count = wide_stand_count(terrain, tables.stand_x[clip], level, noise, path_noise)
        positions, half_sizes = terrain.generate(level, noise, path_noise, column_count=count)
    else:
        noise_key, path_key = jax.random.split(key)
        noise = terrain.sample_noise(noise_key, num_envs)
        path_noise = terrain.sample_path_noise(path_key, num_envs)
        positions, half_sizes = terrain.generate(level, noise, path_noise)
    # The generator's box order is pit floor, start platform, second platform, stones
    limit = scene.far_offset_limit
    positions = positions.at[:, 2, 1].set(jnp.clip(positions[:, 2, 1], -limit, limit))
    positions = positions.at[..., :2].add(tables.home_xy[clip][:, None, :])
    stones = terrain.num_stones
    first = terrain_module.FIRST_STONE
    centres = tables.centres[clip].at[:, :2].set(positions[:, 1:first]).at[:, 2:2 + stones].set(positions[:, first:])
    halves = tables.halves[clip].at[:, :2].set(half_sizes[:, 1:first]).at[:, 2:2 + stones].set(half_sizes[:, first:])
    return tables.floor_centre[clip], tables.floor_half[clip], centres, halves


def realism_config(scene: SceneConfig, terrain_name: str) -> Any:
    term = types.SimpleNamespace(terrain_config=dict(scene.realism), name=terrain_name,
                                 func=f"forget_me_not.managers.terrain.terms.realism:{realism_module.TERM_FUNC}")
    return types.SimpleNamespace(terrain=types.SimpleNamespace(terrain_term=term))


def build_realism(scene: SceneConfig, corridor: terrain_module.CorridorTerrain, mj_model: Any, terrain_name: str,
                  box_geom_ids: np.ndarray) -> Tuple[realism_module.Realism, clutter_module.Clutter]:
    config = realism_config(scene, terrain_name)
    realism = realism_module.Realism.from_config(config, mj_model, corridor)
    realism = dataclasses.replace(realism, corridor_ids=np.asarray(box_geom_ids[:terrain_module.FIRST_STONE + corridor.num_stones], np.int32))
    clutter = clutter_module.Clutter.from_config(config, mj_model, corridor)
    if realism.wide is None or clutter is None:
        raise ValueError("scene.realism: the realism scene needs realism_wide and the clutter")
    return realism, clutter


def realism_clip_draw(scene: SceneConfig, tables: SceneTables, realism: realism_module.Realism, draw: Dict[str, jax.Array],
                      clip: jax.Array, level: jax.Array, flat_far: bool) -> Tuple[Dict[str, jax.Array], jax.Array]:
    """Fit the drawn platforms to the clip and return the draw and the stone count [N]."""
    d = jnp.clip(level, 0.0, 1.0)
    draw = dict(draw)
    draw["start_depth"] = jnp.maximum(draw["start_depth"], scene.home_size[0])
    draw["start_width"] = jnp.maximum(draw["start_width"], scene.home_size[1])
    draw["far_depth"] = jnp.maximum(draw["far_depth"], scene.far_size[0])
    draw["far_width"] = jnp.maximum(draw["far_width"], scene.far_size[1])
    if flat_far:
        draw["far_top"] = jnp.zeros_like(draw["far_top"])
    draw, count, _, _ = _realism_far(scene, tables, realism, draw, clip, d)
    return draw, count


def _realism_far(scene: SceneConfig, tables: SceneTables, realism: realism_module.Realism, draw: Dict[str, jax.Array], clip: jax.Array,
                 d: jax.Array) -> Tuple[Dict[str, jax.Array], jax.Array, jax.Array, jax.Array]:
    """Return the draw, the stone count and x, y of the second platform from the start platform."""
    rad = jnp.pi / 180.0
    line = wide_module.stone_line(realism.wide, d, draw["wide_noise"], draw["wide_walk_u"], draw["wide_episode_u"])
    far_x = (line["x"] + (0.5 * line["size"] + line["last_gap"])[:, None]
             + (0.5 * draw["far_depth"] * jnp.cos(draw["far_yaw"] * rad))[:, None])
    stand = tables.stand_x[clip] - realism.x_front
    count = (jnp.argmin(jnp.abs(far_x - stand[:, None]), axis=1) + 1).astype(jnp.int32)
    line_yaw = draw["post_line_yaw"] * d * rad
    post_y = draw["post_lateral"][:, None] * d[:, None] + line["x"] * jnp.tan(line_yaw)[:, None] + line["y"]
    last_y = jnp.take_along_axis(post_y, (count - 1)[:, None], axis=1)[:, 0]
    limit = scene.far_offset_limit
    draw["far_lateral"] = jnp.clip(last_y + draw["far_lateral"], -limit, limit) - last_y
    far_x_count = jnp.take_along_axis(far_x, (count - 1)[:, None], axis=1)[:, 0]
    return draw, count, far_x_count, last_y + draw["far_lateral"]


def _overlap(centres: jax.Array, halves: jax.Array, lo: jax.Array, hi: jax.Array) -> jax.Array:
    return jnp.all((centres[..., :2] + halves[..., :2] > lo[:, None]) & (centres[..., :2] - halves[..., :2] < hi[:, None]), axis=-1)


def _park(centres: jax.Array, halves: jax.Array, off: jax.Array) -> Tuple[jax.Array, jax.Array]:
    return (jnp.where(off[..., None], jnp.asarray([0.0, 0.0, PARK_Z]), centres), jnp.where(off[..., None], PARK_HALF, halves))


def realism_scene(scene: SceneConfig, tables: SceneTables, realism: realism_module.Realism, clutter: clutter_module.Clutter,
                  key: jax.Array, clip: jax.Array, level: jax.Array, flat_far: bool) -> Dict[str, jax.Array]:
    n = clip.shape[0]
    d = jnp.clip(level, 0.0, 1.0)
    draw = realism.draw(jax.random.fold_in(key, 23), n)
    draw, count = realism_clip_draw(scene, tables, realism, draw, clip, d, flat_far)
    positions, halves, yaws, _ = realism.layout(draw, d, count=count)
    parked = positions[..., 2] <= realism_module.PARK_Z + 1.0
    home = tables.home_xy[clip]
    offset = jnp.concatenate([home + jnp.asarray([realism.x_front, realism.y_centre]), jnp.zeros((n, 1))], axis=1)[:, None, :]
    positions = jnp.where(parked[..., None], positions, positions + offset)
    # Remove the room, pillar and clutter boxes that reach into the reference's path
    lo = home + tables.route_lo[clip] - REALISM_KEEP_M
    hi = home + tables.route_hi[clip] + REALISM_KEEP_M
    first_room = realism.corridor_ids.size + realism.grid_ids.size + realism.handle_ids.size
    room = slice(first_room, first_room + realism.room_ids.size)
    pillars = slice(positions.shape[1] - realism.pillar_ids.size, positions.shape[1])
    kept = jnp.zeros((n,), dtype=jnp.float32)
    for part in (room, pillars):
        off = _overlap(positions[:, part], halves[:, part], lo, hi) & ~parked[:, part]
        c, h = _park(positions[:, part], halves[:, part], off)
        positions, halves = positions.at[:, part].set(c), halves.at[:, part].set(h)
        yaws = yaws.at[:, part].set(jnp.where(off, 0.0, yaws[:, part]))
        kept = kept + jnp.sum(off, axis=1)
    corridor = realism.corridor_ids.size
    clutter_c, clutter_h, _ = clutter.draw(jax.random.fold_in(key, 17), positions[:, :corridor], halves[:, :corridor],
                                           pit_depth=draw["pit_depth"])
    off = _overlap(clutter_c, clutter_h, lo, hi) & (clutter_c[..., 2] > clutter_module.PARK_Z + 1.0)
    clutter_c, clutter_h = _park(clutter_c, clutter_h, off)
    return {"positions": positions, "halves": halves, "yaws": yaws, "clutter_c": clutter_c, "clutter_h": clutter_h,
            "count": count, "kept": kept + jnp.sum(off, axis=1), "draw": draw}


def write_realism(realism: realism_module.Realism, clutter: clutter_module.Clutter, mjx_model: Any, data: Any,
                  out: Mapping[str, jax.Array]) -> Tuple[Any, Any]:
    ids = realism.all_ids
    n = out["positions"].shape[0]
    mjx_model = terrain_module.write_box_model(mjx_model, ids, out["positions"], out["halves"])
    mjx_model = mjx_model.tree_replace({"geom_quat": terrain_module._per_world(mjx_model.geom_quat, n).at[:, ids].set(yaw_quat_wxyz(out["yaws"]))})
    data = terrain_module.write_box_geom_xpos(data, ids, out["positions"])
    data = data.replace(geom_xmat=data.geom_xmat.at[:, ids].set(yaw_matrix(out["yaws"])))
    return clutter.place(mjx_model, data, out["clutter_c"], out["clutter_h"])


def group_indices(tracked_names: Tuple[str, ...]) -> Tuple[Tuple[str, np.ndarray], ...]:
    out = []
    for group, keys in BODY_GROUPS:
        index = np.asarray([k for k, name in enumerate(tracked_names) if any(key in name for key in keys)], dtype=np.int32)
        if len(index):
            out.append((group, index))
    return tuple(out)


class SceneMixin:
    """Add the stepping stones scene, its logs and the success rate to a tracking environment."""

    scene_terrain = True
    realism_flat_far = False

    def __init__(self, config: Any, mj_model: Any, num_envs: int, *args: Any, **kwargs: Any):
        super().__init__(config, mj_model, num_envs, *args, **kwargs)
        self.scene = scene_config(dict(motion_command_params(config).get(TRACKER_PARAMS_KEY) or {}).get("scene"))
        if self.scene is None:
            raise ValueError("SceneTrackingEnvJax needs params['tracker']['scene']")
        if self.obstacles.count > 0 or self.obstacles.landmarks > 0:
            raise ValueError("the stepping stones scene takes the obstacle slots: tracker.obstacles.count must be 0")
        if len(self.obstacle_geom_ids) != self.scene.slots:
            raise ValueError(f"the stepping stones scene needs {self.scene.slots} room slots (2 platforms + {self.scene.max_stones} stones), the terrain has {len(self.obstacle_geom_ids)}")
        if self.scene.curriculum and self.curriculum_spec is None:
            raise ValueError("scene.curriculum needs tracker.obstacles.curriculum (the tracker's corridor curriculum)")
        names = list(self.robot_body_names)
        feet = tuple(names.index(foot) for foot in ("left_ankle_roll_link", "right_ankle_roll_link"))
        self.scene_tables = build_tables(self.scene, self.library, self.command_spec.root_body, feet)
        self.scene_realism, self.scene_clutter = None, None
        if self.scene.realism is not None:
            self.scene_realism, self.scene_clutter = build_realism(self.scene, self.scene_tables.corridor, mj_model,
                                                                   str(config.terrain.terrain_term.name), self.box_geom_ids)
        if self.scene.layout == "corridor":
            # The stones do not follow the reference, so an episode starts only on a platform
            if self.scene.back_starts:
                self.library = dataclasses.replace(self.library, start_allowed=back_leg_allowed(self.library))
            allowed = platform_starts(self.scene, self.scene_tables, self.library, (self.command_spec.root_body, *feet))
            self.library = dataclasses.replace(self.library, start_allowed=allowed)
            self.command_spec = dataclasses.replace(self.command_spec, library=self.library)
        tracked_names = tuple(self.robot_body_names[k] for k in np.asarray(self.command_spec.tracked))
        self.scene_groups = group_indices(tracked_names)
        lead = np.asarray(self.library.clip_start) + int(round(HOME_START_S * self.library.fps))
        self._home_start_last = jnp.asarray(lead.astype(np.int32))
        if self.scene.copy_t_endings and not self.scene.task_endings:
            raise ValueError("scene.copy_t_endings adds T's drift endings to scene.task_endings: set both")
        if self.scene.task_endings and not self.scene.copy_t_endings:
            spec = self.terminations
            if spec.lane_max_distance is not None or spec.yaw_max_angle is not None or spec.body_pos_threshold < TASK_ENDINGS_EE_OFF_M:
                raise ValueError("scene.task_endings: the lane, the torso yaw and the ankle / wrist heights must not end a try "
                                 f"(no lane, no yaw term, bad_motion_body_pos_threshold >= {TASK_ENDINGS_EE_OFF_M})")
            if "box_lost" in self.termination_causes:
                raise ValueError("scene.task_endings: box_lost compares the box with the human's; the box ends a try only when it is down")
        if self.scene.task_endings:
            tracked = [int(k) for k in np.asarray(self.command_spec.tracked)]
            self._feet_tracked = np.asarray([tracked.index(foot) for foot in feet], dtype=np.int32)
            self.termination_causes = (*self.termination_causes, FEET_GAP)
            self.eval_causes = (*self.eval_causes, FEET_GAP, "success")

    def check_terminations(self, view: Any, internal_state: Dict[str, Any], data: Any = None):
        reset, timeout, causes = super().check_terminations(view, internal_state, data)
        if not self.scene.task_endings:
            return reset, timeout, causes
        spec = self.terminations
        causes = {**causes, FEET_GAP: terms_module.feet_in_gap(view, self._feet_tracked, self.scene.feet_gap_m)}
        if not self.scene.copy_t_endings:
            low, tilted = terms_module.fall_below_reference(view, spec.ref_pos_threshold, spec.ref_ori_threshold)
            causes = {**causes, "bad_ref_pos": low, "bad_ref_ori": tilted}
        reset = jnp.zeros_like(reset)
        for name in self.termination_causes:
            reset = reset | causes[name]
        causes["success"] = causes["clip_end"] & home_reached(view)
        return reset, timeout, causes

    def scene_metric_names(self) -> Tuple[str, ...]:
        return (*(f"x/err_{group}" for group, _ in self.scene_groups), *(f"x/err_global_{group}" for group, _ in self.scene_groups), ERR_NONFINITE, STONE_LEVEL)

    def initial_internal_state(self, dr_key: jax.Array) -> Dict[str, Any]:
        state = super().initial_internal_state(dr_key)
        state[START_TIME_KEY] = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        if self.is_evaluating:
            # The reset state needs the metric keys that step() writes in an evaluation
            state.update({f"{EVAL_KEYS_PREFIX}{name}": jnp.zeros((self.num_envs,)) for name in self.scene_metric_names()})
        return state

    def extra_log_names(self) -> Tuple[str, ...]:
        return (*super().extra_log_names(), *(f"x/err_{group}" for group, _ in self.scene_groups),
                *(f"x/err_global_{group}" for group, _ in self.scene_groups), ERR_NONFINITE, HOME_SUCCESS, HOME_STARTS, STONE_LEVEL)

    def _extra_metrics(self, view: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        out = dict(super()._extra_metrics(view, internal_state))
        local = jnp.linalg.norm(view.body_pos_relative - view.robot_body_pos, axis=-1)
        world = jnp.linalg.norm(view.reference.body_pos - view.robot_body_pos, axis=-1)
        finite = jnp.all(jnp.isfinite(local), axis=-1) & jnp.all(jnp.isfinite(world), axis=-1)
        out[ERR_NONFINITE] = (~finite).astype(jnp.float32)
        local, world = jnp.where(finite[:, None], local, 0.0), jnp.where(finite[:, None], world, 0.0)
        for group, index in self.scene_groups:
            out[f"x/err_{group}"] = jnp.mean(local[:, index], axis=-1)
            out[f"x/err_global_{group}"] = jnp.mean(world[:, index], axis=-1)
        out[STONE_LEVEL] = self.scene_level(internal_state)
        return out

    def _episode_end(self, internal_state: Dict[str, Any], done: jax.Array, terminated: jax.Array, truncated: jax.Array,
                     causes: Dict[str, jax.Array]) -> Dict[str, Any]:
        internal_state = dict(super()._episode_end(internal_state, done, terminated, truncated, causes))
        clip = internal_state[command_module.CLIP_KEY]
        home_start = internal_state[START_TIME_KEY] <= self._home_start_last[clip]
        ended = done & home_start
        finished = jnp.sum(ended).astype(jnp.float32)
        succeeded = jnp.sum(ended & truncated & causes["success"]).astype(jnp.float32)
        weight = jnp.minimum(finished / SUCCESS_EPISODES, 1.0)
        rate = internal_state[f"{LOG_KEYS_PREFIX}{HOME_SUCCESS}"]
        internal_state[f"{LOG_KEYS_PREFIX}{HOME_SUCCESS}"] = jnp.where(finished > 0, rate * (1 - weight) + weight * succeeded / jnp.maximum(finished, 1.0), rate)
        internal_state[f"{LOG_KEYS_PREFIX}{HOME_STARTS}"] = finished / jnp.maximum(jnp.sum(done).astype(jnp.float32), 1.0)
        return internal_state

    def curriculum_update(self, internal_state, done, terminated, truncated, clip_end, obstacle=None):
        if self.scene.back_starts:
            # The curriculum counts only the episodes that started on the way out
            reversal = self.reversal_frames[internal_state[command_module.CLIP_KEY]]
            done = done & ((reversal < 0) | (internal_state[START_TIME_KEY] < reversal))
        return super().curriculum_update(internal_state, done, terminated, truncated, clip_end, obstacle)

    def _failure_frames(self, internal_state: Dict[str, Any]) -> jax.Array:
        if self.scene.failures_at_start:
            return internal_state[START_TIME_KEY]
        return super()._failure_frames(internal_state)

    def scene_level(self, internal_state: Dict[str, Any]) -> jax.Array:
        if self.scene.curriculum:
            level = self.obstacle_level(internal_state)
            if level is not None:
                return jnp.clip(level, 0.0, 1.0)
        return jnp.full((self.num_envs,), float(self.scene.level))

    def terrain_box_yaw(self, mjx_model: Any) -> jax.Array | None:
        if self.scene_realism is None:
            return super().terrain_box_yaw(mjx_model)
        quat = terrain_module._per_world(mjx_model.geom_quat, self.num_envs)[:, self.box_geom_ids]
        return 2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])

    def _reset(self, mjx_model: Any, data: Any, internal_state: Dict[str, Any], key: jax.Array):
        mjx_model, data, internal_state = super()._reset(mjx_model, data, internal_state, key)
        clip = internal_state[command_module.CLIP_KEY]
        level = self.scene_level(internal_state)
        if self.scene_realism is not None:
            out = realism_scene(self.scene, self.scene_tables, self.scene_realism, self.scene_clutter, jax.random.fold_in(key, 0x5CE),
                                clip, level, self.realism_flat_far)
            mjx_model, data = write_realism(self.scene_realism, self.scene_clutter, mjx_model, data, out)
        else:
            floor_c, floor_h, centres, halves = draw(self.scene, self.scene_tables, jax.random.fold_in(key, 0x5CE), clip, level)
            all_c = jnp.concatenate([floor_c[:, None], centres], axis=1)
            all_h = jnp.concatenate([floor_h[:, None], halves], axis=1)
            mjx_model = terrain_module.write_box_model(mjx_model, self.box_geom_ids, all_c, all_h)
            data = terrain_module.write_box_geom_xpos(data, self.box_geom_ids, all_c)
        internal_state = dict(internal_state)
        internal_state[START_TIME_KEY] = internal_state[command_module.TIME_KEY].astype(jnp.int32)
        return mjx_model, data, internal_state


class SceneTrackingEnvJax(SceneMixin, TrackingEnvJax):
    """The motion tracking environment in the stepping stones scene."""


BOX_REST_SPEED = "x/box_rest_speed"
BOX_REST_KICK = "x/box_rest_kick"
BOX_DOWN = "box_down"
BOX_KICK_SPEED = 0.3


class SceneBoxTrackingEnvJax(SceneMixin, BoxTrackingEnvJax):
    """The motion tracking environment with a box in the stepping stones scene."""

    realism_flat_far = True

    def __init__(self, config: Any, mj_model: Any, num_envs: int, *args: Any, **kwargs: Any):
        super().__init__(config, mj_model, num_envs, *args, **kwargs)
        if self.scene.task_endings:
            self.termination_causes = (*self.termination_causes, BOX_DOWN)
            self.eval_causes = (*self.eval_causes, BOX_DOWN)
        if self.box.dead_starts:
            self._apply_dead_starts(self.reference_box_down(), "box_down")

    def reference_box_down(self) -> np.ndarray:
        """Return the frames where the reference's box already counts as fallen. Shape [T] bool."""
        from forget_me_not.environments.jax.tracking import box as box_module
        from forget_me_not.environments.jax.tracking import box_contact as bx_module

        ref = bx_module.reference_box(self)
        if not self.scene.task_endings:
            return np.zeros(len(ref["low"]), dtype=bool)
        drop = bx_module.reference_drop(ref)
        if self.box.set_down_rule:
            exempt = (np.asarray(self._set_down) & (ref["low"] <= box_module.FLOOR_Z + box_module.PICK_CLEARANCE_M)
                      & (ref["tilt"] <= box_module.DROP_TILT_RAD - ref["tilt_margin"]))
            drop = drop & ~exempt
        before = ~ref["picked"] & ((ref["tilt"] > self.scene.box_tilt_rad - ref["tilt_margin"]) | (ref["low"] < box_module.FLOOR_Z - self.scene.box_fallen_m))
        return drop | before

    def _extra_terminations(self, view: Any, internal_state: Dict[str, Any], data: Any) -> Dict[str, jax.Array]:
        out = dict(super()._extra_terminations(view, internal_state, data))
        if self.scene.task_endings:
            from forget_me_not.environments.jax.tracking import box as box_module

            out[BOX_DOWN] = box_module.box_down(view, internal_state[box_module.PICKED_KEY], internal_state[box_module.DROPPED_KEY],
                                                self.box.axes[2], self.scene.box_fallen_m, self.scene.box_tilt_rad)
        return out

    def extra_log_names(self) -> Tuple[str, ...]:
        return (*super().extra_log_names(), BOX_REST_SPEED, BOX_REST_KICK)

    def initial_internal_state(self, dr_key: jax.Array) -> Dict[str, Any]:
        from forget_me_not.environments.jax.tracking.box import REST_SHIFT_KEY

        state = super().initial_internal_state(dr_key)
        if self.scene.box_follows_platform:
            state[REST_SHIFT_KEY] = jnp.zeros((self.num_envs, 2))
        return state

    def _far_platform_shift(self, time: jax.Array, clip: jax.Array, key: jax.Array, internal_state: Dict[str, Any]):
        """Return the second platform's shift [N, 2] and whether the reference is on it, or None."""
        if not self.scene.box_follows_platform:
            return None
        level = self.scene_level(internal_state)
        # Use the same key, clip and difficulty as the draw in _reset
        scene_key = jax.random.fold_in(key, 0x5CE)
        root_x = command_module.reference(self.command_spec, time).root_pos[:, 0]
        if self.scene_realism is not None:
            n = clip.shape[0]
            d = jnp.clip(level, 0.0, 1.0)
            draw = self.scene_realism.draw(jax.random.fold_in(scene_key, 23), n)
            draw = dict(draw)
            draw["far_depth"] = jnp.maximum(draw["far_depth"], self.scene.far_size[0])
            _, _, far_x, far_y = _realism_far(self.scene, self.scene_tables, self.scene_realism, draw, clip, d)
            home = self.scene_tables.home_xy[clip]
            centre_x = home[:, 0] + self.scene_realism.x_front + far_x
            shift = jnp.stack([jnp.zeros_like(far_y), far_y], axis=-1)
            on_far = jnp.abs(root_x - centre_x) <= 0.5 * draw["far_depth"]
            return shift, on_far
        _, _, centres, halves = draw(self.scene, self.scene_tables, scene_key, clip, level)
        shift = jnp.stack([jnp.zeros_like(centres[:, 1, 1]), centres[:, 1, 1] - centres[:, 0, 1]], axis=-1)
        on_far = jnp.abs(root_x - centres[:, 1, 0]) <= halves[:, 1, 0]
        return shift, on_far

    def scene_metric_names(self) -> Tuple[str, ...]:
        return (*super().scene_metric_names(), BOX_REST_SPEED, BOX_REST_KICK)

    def _extra_metrics(self, view: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        from forget_me_not.environments.jax.tracking import rotations
        from forget_me_not.environments.jax.tracking.box import PICKED_KEY

        out = dict(super()._extra_metrics(view, internal_state))
        resting = (~internal_state[PICKED_KEY]) & (jnp.sum(view.ref_contact, axis=-1) == 0) & (rotations.norm(view.ref_box_lin_vel) < 0.05)
        speed = rotations.norm(view.box_lin_vel)
        share = jnp.maximum(jnp.mean(resting.astype(jnp.float32)), 1.0 / self.num_envs)
        # Scale so that the mean over the environments is the mean speed of the resting boxes
        out[BOX_REST_SPEED] = jnp.where(resting, speed, 0.0) / share
        out[BOX_REST_KICK] = (resting & (speed > BOX_KICK_SPEED)).astype(jnp.float32)
        return out

    def curriculum_update(self, internal_state, done, terminated, truncated, clip_end, obstacle=None):
        from forget_me_not.environments.jax.tracking.box import PLACED_KEY

        return super().curriculum_update(internal_state, done, terminated, truncated, clip_end & internal_state[PLACED_KEY], obstacle)
