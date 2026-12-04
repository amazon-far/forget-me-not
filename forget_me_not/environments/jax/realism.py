"""The stepping stones scene: platforms, stones, handles, pit grid and room, drawn per episode."""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.config_values import realism as knobs_module
from forget_me_not.environments.jax import clutter as clutter_module
from forget_me_not.environments.jax import wide_course as wide_module
from forget_me_not.environments.jax.arena import query_height_oriented, query_height_oriented_culled, yaw_matrix, yaw_quat_wxyz
from forget_me_not.environments.jax.terrain import FIRST_STONE, FLOOR_HALF_THICKNESS, HIDDEN_STONE_HALF, CorridorTerrain, _per_world, write_box_geom_xpos, write_box_model

TERM_FUNC = "TerrainCorridorRealism"
GRID_SLOTS = (knobs_module.GRID_CELLS_ALONG + 1) + (knobs_module.GRID_CELLS_ACROSS + 1)
PARK_Z = -5.0
PARK_HALF = 0.05
STAIR_SPACING = 0.3  # m
EASY_POST = 0.69  # m, stone size at curriculum difficulty 0
START_KEY = "realism_start"  # [N, 3]: dx, dy, yaw of the robot start from the environment origin
START_MAT, FAR_MAT = 1, 2
PIT_KEY = "realism_pit"  # [N], pit depth (m)
HANDLE_SHAPE_KNOBS = tuple(knobs_module.HANDLE_KNOBS)
HANDLE_PRESENCE = tuple(knobs_module.HANDLE_SHARES)
ROOM_KNOB_NAMES = tuple(knobs_module.ROOM_KNOBS_BASE)
STAIR_KNOB_NAMES = tuple(k for k in knobs_module.ROOM_KNOBS if k not in knobs_module.ROOM_KNOBS_BASE)
PILLAR_KNOB_NAMES = tuple(knobs_module.PILLAR_KNOBS)
PALETTE_KEYS = frozenset(knobs_module.palette_config())
WIDE_SHARES = ("room_wall_share", "room_stair_share", "room_pillar_share", "room_mirror")
MATERIAL_OF_ROOM = ("walls",) * 3 + ("stairs",) * knobs_module.ROOM_STEPS
ROOM_OBJECTS_KNOB_NAMES = tuple(knobs_module.ROOM_OBJECTS_KNOBS)
ROOM_OBJECTS_SHARE_NAMES = tuple(knobs_module.ROOM_OBJECTS_SHARES)


def _room_materials(n_room: int) -> Tuple[str, ...]:
    return ("walls",) * min(n_room, 3) + ("stairs",) * max(n_room - 3, 0)


def _wide_of(shares: Mapping[str, float], terrain: Any) -> Any:
    if float(shares.get("wide", 0.0)) <= 0.0:
        return None
    if getattr(terrain, "wide", None) is None:
        raise ValueError("realism_wide needs the corridor's wide course (the wide_* terrain_config, config_values/wide_course.py)")
    return terrain.wide


def _wide_place(centres: jax.Array, halves: jax.Array, on: jax.Array, mirror: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Mirror the room boxes [N, K, 3] across the centre line. Absent ones go below the floor."""
    centres = centres.at[..., 1].multiply(jnp.where(mirror, -1.0, 1.0)[:, None])
    return (jnp.where(on[..., None], centres, jnp.asarray([0.0, 0.0, PARK_Z])), jnp.where(on[..., None], halves, PARK_HALF))


BACK_ROOM_KEY = "realism_robot_back_room"


def _back_room(config: Any) -> float:
    given = dict(getattr(config.terrain.terrain_term, "terrain_config", None) or {})
    if BACK_ROOM_KEY not in given:
        return float(knobs_module.ROBOT_BACK_MARGIN)
    room = float(given[BACK_ROOM_KEY])
    if not knobs_module.ROBOT_BACK_MARGIN <= room <= 1.5:
        raise ValueError(f"realism: {BACK_ROOM_KEY} {room} must lie in [ROBOT_BACK_MARGIN {knobs_module.ROBOT_BACK_MARGIN}, 1.5] m")
    return room


def start_behind(robot_behind: jax.Array, start_depth: jax.Array, back_room: float, front_room: float = 0.0) -> jax.Array:
    """Return how far behind the start platform's front edge the robot starts (m). Shape [N]."""
    if front_room > 0.0:
        return jnp.clip(robot_behind, front_room, jnp.maximum(start_depth - back_room, front_room))
    return jnp.clip(robot_behind, 0.0, jnp.maximum(start_depth - back_room, 0.0)
                    if back_room != knobs_module.ROBOT_BACK_MARGIN else start_depth - knobs_module.ROBOT_BACK_MARGIN)


FRONT_ROOM_KEY = "realism_robot_front_room"


def _front_room(config: Any) -> float:
    given = dict(getattr(config.terrain.terrain_term, "terrain_config", None) or {})
    if FRONT_ROOM_KEY not in given:
        return 0.0
    room = float(given[FRONT_ROOM_KEY])
    if not 0.0 < room <= 1.5:
        raise ValueError(f"realism: {FRONT_ROOM_KEY} {room} must lie in (0, 1.5] m")
    return room


ROOM_CONTACT_FREE_KEY = "realism_room_contact_free"


def is_realism(config: Any) -> bool:
    return str(config.terrain.terrain_term.func).split(":")[-1] == TERM_FUNC


def read_ranges(config: Any) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, float], float]:
    given = dict(getattr(config.terrain.terrain_term, "terrain_config", None) or {})
    known = {"realism_width"} | {f"realism_{k}_{e}" for k in knobs_module.KNOBS for e in ("lo", "hi")} | {
        f"realism_{k}" for k in knobs_module.SHARES}
    groups = {"handles": ({f"realism_{k}_{e}" for k in HANDLE_SHAPE_KNOBS for e in ("lo", "hi")}
                          | {f"realism_{k}" for k in HANDLE_PRESENCE}),
              "room": {"realism_room"} | {f"realism_{k}_{e}" for k in ROOM_KNOB_NAMES for e in ("lo", "hi")},
              "handle_u": {"realism_handle_u"},
              "stairs": {f"realism_{k}_{e}" for k in STAIR_KNOB_NAMES for e in ("lo", "hi")},
              "pillars": {"realism_room_pillars"} | {f"realism_{k}_{e}" for k in PILLAR_KNOB_NAMES for e in ("lo", "hi")},
              "palette": set(PALETTE_KEYS),
              "wide": {"realism_wide"} | {f"realism_{k}" for k in WIDE_SHARES},
              "back_room": {BACK_ROOM_KEY},
              "front_room": {FRONT_ROOM_KEY},
              "room_objects": ({"realism_room_objects", "realism_room_objects_clear"} | {f"realism_{k}_{e}" for k in ROOM_OBJECTS_KNOB_NAMES for e in ("lo", "hi")}
                         | {f"realism_{k}" for k in ROOM_OBJECTS_SHARE_NAMES}),
              "follow": {knobs_module.ROOM_FOLLOWS_KEY},
              "grid_v2": {knobs_module.GRID2_KEY},
              "contact_free": {ROOM_CONTACT_FREE_KEY}}
    optional = set().union(*groups.values())
    unknown = sorted(k for k in given if k.startswith("realism_") and k not in known and k not in optional)
    missing = sorted(k for k in known if k not in given)
    for keys in groups.values():
        if any(k in given for k in keys):
            missing += sorted(k for k in keys if k not in given)
    if "realism_handle_u" in given and "realism_handle_length_lo" not in given:
        missing += sorted(groups["handles"])
    if "realism_room_stair_rise_lo" in given and "realism_room" not in given:
        missing += sorted(groups["room"])
    if "realism_wide" in given and "realism_room" not in given:
        missing += sorted(groups["room"])
    if "realism_room_pillars" in given and "realism_room" not in given:
        missing += sorted(groups["room"])
    if "realism_room_objects" in given and "realism_room" not in given:
        missing += sorted(groups["room"])
    if ROOM_CONTACT_FREE_KEY in given and "realism_room" not in given:
        missing += sorted(groups["room"])
    if unknown or missing:
        raise ValueError(f"realism: terrain_config unknown {unknown}, missing {missing} (config_values/realism.py terrain_config)")
    names = list(knobs_module.KNOBS) + [k for k in HANDLE_SHAPE_KNOBS + ROOM_KNOB_NAMES + STAIR_KNOB_NAMES + PILLAR_KNOB_NAMES
                                        + ROOM_OBJECTS_KNOB_NAMES if f"realism_{k}_lo" in given]
    ranges = {k: (float(given[f"realism_{k}_lo"]), float(given[f"realism_{k}_hi"])) for k in names}
    for k, (lo, hi) in ranges.items():
        if lo > hi:
            raise ValueError(f"realism: {k} range ({lo}, {hi}) is empty")
    shares = {k: float(given[f"realism_{k}"]) for k in list(knobs_module.SHARES) + list(HANDLE_PRESENCE)
              + ["room", "handle_u", "room_pillars", "palette", "wide"] + list(WIDE_SHARES)
              + ["room_objects", "room_objects_clear"] + list(ROOM_OBJECTS_SHARE_NAMES) + ["room_follows_course", "grid_v2"] if f"realism_{k}" in given}
    if "realism_room_objects" in given:
        lo, hi = ranges["room_objects_stair_steps"]
        if not (1.0 <= lo and hi <= knobs_module.ROOM_OBJECTS_STEPS):
            raise ValueError(f"realism: room_objects_stair_steps ({lo}, {hi}) must lie in [1, ROOM_OBJECTS_STEPS {knobs_module.ROOM_OBJECTS_STEPS}]")
        for k in ("room_objects_stair_tread", "room_objects_stair_rise", "room_objects_stair_width", "room_objects_pillar_size"):
            if ranges[k][0] <= 0.0:
                raise ValueError(f"realism: {k} range {ranges[k]} must be positive")
        if not 0.1 <= shares["room_objects_clear"] <= 1.0:
            raise ValueError(f"realism: room_objects_clear {shares['room_objects_clear']} must lie in [0.1, 1.0] m")
        bad = sorted(k for k in ROOM_OBJECTS_SHARE_NAMES if not 0.0 <= shares[k] <= 1.0)
        if bad:
            raise ValueError(f"realism: room_objects shares {bad} outside [0, 1]")
    return ranges, shares, float(given["realism_width"])


@dataclasses.dataclass(frozen=True)
class RealismTerrain(CorridorTerrain):
    """Corridor terrain whose height query also covers rotated boxes, handles and the pit grid."""

    extra_geom_ids: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0,), dtype=np.int32))

    def with_extras(self, ids: np.ndarray) -> "RealismTerrain":
        return dataclasses.replace(self, extra_geom_ids=np.asarray(ids, dtype=np.int32))

    @property
    def goal_x_offset(self):  # type: ignore[override]
        """The goal moves with the second platform, which stands where the stones end."""
        return self.far_platform_shift

    def column_count(self, mjx_model: Any, num_envs: int) -> jax.Array:
        """Return the number of stones in use per environment. Shape [num_envs]."""
        half = _per_world(mjx_model.geom_size, num_envs)[:, self.box_geom_ids[FIRST_STONE:], 0]
        return jnp.sum(half > 1.5 * HIDDEN_STONE_HALF, axis=1).astype(jnp.int32)

    def height_query(self, mjx_model: Any, num_envs: int):
        ids = np.concatenate([np.asarray(self.box_geom_ids), np.asarray(self.extra_geom_ids)]).astype(np.int32)
        positions = _per_world(mjx_model.geom_pos, num_envs)[:, ids]
        halves = _per_world(mjx_model.geom_size, num_envs)[:, ids]
        quat = _per_world(mjx_model.geom_quat, num_envs)[:, ids]
        yaw = 2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])
        cosine, sine = jnp.cos(yaw), jnp.sin(yaw)
        if os.environ.get("HOLOSOMA_HQ_BARRIER", "0") == "1":
            # The barrier makes JAX compute the box values once, before the query
            positions, halves, cosine, sine = jax.lax.optimization_barrier((positions, halves, cosine, sine))

        keep = int(os.environ.get("HOLOSOMA_HQ_CULL", "0") or 0)

        def query(xy: jax.Array) -> jax.Array:
            # Large point sets are tested against the nearest boxes only
            if keep > 0 and xy.ndim >= 3 and int(np.prod(xy.shape[1:-1])) >= 256 and keep < positions.shape[1]:
                return query_height_oriented_culled(positions, halves, cosine, sine, xy, keep)
            return query_height_oriented(positions, halves, cosine, sine, xy)

        return query


@dataclasses.dataclass(frozen=True)
class Realism:
    ranges: Mapping[str, Tuple[float, float]]
    shares: Mapping[str, float]
    width: float
    num_posts: int
    x_front: float  # world x of the front edge of the start platform
    y_centre: float  # world y of the centre of the start platform
    floor_xy: Tuple[float, float]
    floor_half: Tuple[float, float]
    corridor_ids: np.ndarray  # floor, start platform, second platform, stones
    grid_ids: np.ndarray
    handle_ids: np.ndarray  # [2 * num_posts], left then right
    room_ids: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    leg_ids: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    pillar_ids: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    palette_ranges: Mapping[str, Any] = dataclasses.field(default_factory=dict)  # {group: (rgb lo, rgb hi)}
    wide: Any = None  # WideSpec or None
    robot_back_room: float = knobs_module.ROBOT_BACK_MARGIN  # m
    robot_front_room: float = 0.0  # m, 0 = off

    @property
    def wide_room(self) -> bool:
        """True when the presence of each wall, staircase and pillar and the mirroring are drawn."""
        return self.wide is not None and self.room

    @property
    def measured_handles(self) -> bool:
        """True when the handle size is drawn per environment, the presence per stone and side."""
        return "handle_length" in self.ranges

    @property
    def u_handles(self) -> bool:
        """True when a handle is a U shape: a grip bar with two legs to the face of the stone."""
        return self.shares.get("handle_u", 0.0) > 0.0

    @property
    def room(self) -> bool:
        return self.shares.get("room", 0.0) > 0.0

    @property
    def pillars(self) -> bool:
        return self.room and self.shares.get("room_pillars", 0.0) > 0.0

    @property
    def room_follows(self) -> bool:
        """True when the walls of the room follow the footprint of the course."""
        return self.room and self.shares.get("room_follows_course", 0.0) > 0.0

    @property
    def grid_v2(self) -> bool:
        """True when each bar of the pit grid has its own draws."""
        return self.shares.get("grid_v2", 0.0) > 0.0

    @property
    def room_objects(self) -> bool:
        """True when staircases and pillars at drawn places replace the fixed ones."""
        return self.room and self.shares.get("room_objects", 0.0) > 0.0

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel, terrain: CorridorTerrain) -> "Realism":
        ranges, shares, width = read_ranges(config)
        if int(terrain.stone_rows) != 1:
            raise ValueError(f"realism: one stone row only (the posts on a line), got corridor_stone_rows {terrain.stone_rows}")
        num_posts = int(terrain.num_stones)
        if ranges["post_count"][1] > num_posts:
            raise ValueError(f"realism: post_count up to {ranges['post_count'][1]} but the corridor has {num_posts} stones")
        base = str(config.terrain.terrain_term.name)
        first = FIRST_STONE + num_posts + clutter_module.SLOTS
        ids = []
        room = float(shares.get("room", 0.0)) > 0.0
        room_objects = room and float(shares.get("room_objects", 0.0)) > 0.0
        n_room = (3 + knobs_module.ROOM_OBJECTS_STAIR_SLOTS if room_objects else knobs_module.ROOM_SLOTS) if room else 0
        n_legs = 2 * knobs_module.HANDLE_U_LEGS * num_posts if float(shares.get("handle_u", 0.0)) > 0.0 else 0
        n_pillars = knobs_module.PILLAR_SLOTS if room and float(shares.get("room_pillars", 0.0)) > 0.0 else 0
        if room_objects:
            n_pillars = knobs_module.ROOM_OBJECTS_PILLAR_SLOTS
        for k in range(GRID_SLOTS + 2 * num_posts + n_room + n_legs + n_pillars):
            geom = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"{base}_box_{first + k}")
            if geom == -1:
                raise ValueError(f"realism: geom {base}_box_{first + k} is not in the model (is the scaffold {TERM_FUNC}?)")
            ids.append(geom)
        ids = np.asarray(ids, dtype=np.int32)
        front_room = _front_room(config)
        if front_room > 0.0 and ranges["start_depth"][0] < front_room + knobs_module.ROBOT_BACK_MARGIN:
            raise ValueError(f"realism: {FRONT_ROOM_KEY} {front_room} needs start_depth >= {front_room} + ROBOT_BACK_MARGIN "
                             f"{knobs_module.ROBOT_BACK_MARGIN} m, the range starts at {ranges['start_depth'][0]}")
        sp, sh = np.asarray(terrain.static_positions), np.asarray(terrain.static_half_sizes)
        return cls(ranges=ranges, shares=shares, width=width, num_posts=num_posts,
                   x_front=float(sp[1, 0] + sh[1, 0]), y_centre=float(sp[1, 1]),
                   floor_xy=(float(sp[0, 0]), float(sp[0, 1])), floor_half=(float(sh[0, 0]), float(sh[0, 1])),
                   corridor_ids=np.asarray(terrain.box_geom_ids, dtype=np.int32), grid_ids=ids[:GRID_SLOTS],
                   handle_ids=ids[GRID_SLOTS:GRID_SLOTS + 2 * num_posts],
                   room_ids=ids[GRID_SLOTS + 2 * num_posts:GRID_SLOTS + 2 * num_posts + n_room],
                   leg_ids=ids[GRID_SLOTS + 2 * num_posts + n_room:GRID_SLOTS + 2 * num_posts + n_room + n_legs],
                   pillar_ids=ids[GRID_SLOTS + 2 * num_posts + n_room + n_legs:],
                   palette_ranges=knobs_module.palette_ranges(dict(config.terrain.terrain_term.terrain_config or {})),
                   wide=_wide_of(shares, terrain), robot_back_room=_back_room(config), robot_front_room=front_room)

    @property
    def count_range(self) -> Tuple[int, int]:
        lo, hi = self.ranges["post_count"]
        return int(round(lo)), int(round(hi))

    @property
    def all_ids(self) -> np.ndarray:
        return np.concatenate([self.corridor_ids, self.grid_ids, self.handle_ids, self.room_ids, self.leg_ids,
                               self.pillar_ids]).astype(np.int32)

    def material_roles(self) -> Dict[int, str]:
        ids = np.asarray(self.corridor_ids)
        roles = {int(ids[0]): "floor", int(ids[1]): "mats", int(ids[2]): "mats"}
        roles.update({int(g): "posts" for g in ids[3:]})
        roles.update({int(g): "grid" for g in self.grid_ids})
        roles.update({int(g): "handles" for g in np.concatenate([self.handle_ids, self.leg_ids])})
        roles.update({int(g): m for g, m in zip(self.room_ids, _room_materials(self.room_ids.size))})
        roles.update({int(g): "pillars" for g in self.pillar_ids})
        return roles

    def palette_groups(self) -> Tuple[str, ...]:
        """Return each box's colour group in all_ids order. An empty name gives a fixed grey."""
        room = tuple({"walls": "wall", "stairs": "stair"}[m] for m in _room_materials(self.room_ids.size))
        return (("", "mat", "mat") + ("post",) * (self.corridor_ids.size - 3) + ("grid",) * self.grid_ids.size
                + ("handle",) * self.handle_ids.size + room + ("handle",) * self.leg_ids.size + ("pillar",) * self.pillar_ids.size)

    def palette(self, key: jax.Array, num_envs: int) -> jax.Array:
        """Return each box's colour, drawn per environment and colour group. Shape [N, boxes, 3]."""
        if not self.palette_ranges:
            raise ValueError("realism: no palette in this config (palette_config)")
        names = sorted(self.palette_ranges)
        u = jax.random.uniform(jax.random.fold_in(key, 19), (num_envs, len(names)))
        lo = jnp.asarray([self.palette_ranges[g][0] for g in names] + [(0.5, 0.5, 0.5)])
        hi = jnp.asarray([self.palette_ranges[g][1] for g in names] + [(0.5, 0.5, 0.5)])
        u = jnp.concatenate([u, jnp.zeros((num_envs, 1))], axis=1)
        colour = lo[None] + u[..., None] * (hi - lo)[None]
        index = np.asarray([names.index(g) if g else len(names) for g in self.palette_groups()], dtype=np.int32)
        return colour[:, index]

    def draw(self, key: jax.Array, num_envs: int) -> Dict[str, jax.Array]:
        """Return every scene parameter, drawn uniformly in its range, as [N] or [N, num_posts]."""
        names = sorted(knobs_module.KNOBS)
        keys = jax.random.split(key, len(names) + 4)
        out: Dict[str, jax.Array] = {}
        for k, name in zip(keys[: len(names)], names):
            lo, hi = self.ranges[name]
            shape = (num_envs, self.num_posts) if name in ("post_step", "post_yaw") else (num_envs,)
            out[name] = jax.random.uniform(k, shape, minval=lo, maxval=hi)
        lo, hi = self.count_range
        u = jax.random.uniform(keys[-4], (num_envs,))
        out["post_count"] = jnp.clip(jnp.floor(lo + u * (hi - lo + 1)), lo, hi).astype(jnp.int32)
        out["grid_on"] = jax.random.uniform(keys[-3], (num_envs,)) < self.shares["grid_share"]
        out["handle_on"] = jax.random.uniform(keys[-2], (num_envs,)) < self.shares["handle_share"]
        if self.measured_handles:
            hk = jax.random.split(jax.random.fold_in(key, 13), 4)
            for k, name in zip(hk[:2], HANDLE_SHAPE_KNOBS):
                lo, hi = self.ranges[name]
                out[name] = jax.random.uniform(k, (num_envs,), minval=lo, maxval=hi)
            out["handle_post_on"] = jax.random.uniform(hk[2], (num_envs, self.num_posts)) < self.shares["handle_post_share"]
            out["handle_side_on"] = jax.random.uniform(hk[3], (num_envs, self.num_posts, 2)) < self.shares["handle_side_share"]
        if self.room:
            rk = jax.random.split(jax.random.fold_in(key, 14), len(ROOM_KNOB_NAMES))
            for k, name in zip(rk, ROOM_KNOB_NAMES):
                lo, hi = self.ranges[name]
                out[name] = jax.random.uniform(k, (num_envs,), minval=lo, maxval=hi)
        if self.room and "room_stair_rise" in self.ranges:
            sk = jax.random.split(jax.random.fold_in(key, 18), len(STAIR_KNOB_NAMES))
            for k, name in zip(sk, STAIR_KNOB_NAMES):
                lo, hi = self.ranges[name]
                out[name] = jax.random.uniform(k, (num_envs,), minval=lo, maxval=hi)
        if self.pillars:
            pk = jax.random.split(jax.random.fold_in(key, 19), len(PILLAR_KNOB_NAMES))
            for k, name in zip(pk, PILLAR_KNOB_NAMES):
                lo, hi = self.ranges[name]
                out[name] = jax.random.uniform(k, (num_envs,), minval=lo, maxval=hi)
        if self.wide is not None:
            out.update({f"wide_{k}": v for k, v in wide_module.sample(jax.random.fold_in(key, 31), num_envs, self.num_posts).items()})
            if self.wide_room:
                wk = jax.random.split(jax.random.fold_in(key, 32), 4)
                out["wide_wall_on"] = jax.random.uniform(wk[0], (num_envs, 3)) < self.shares["room_wall_share"]
                out["wide_stair_on"] = jax.random.uniform(wk[1], (num_envs,)) < self.shares["room_stair_share"]
                out["wide_pillar_on"] = jax.random.uniform(wk[2], (num_envs, knobs_module.PILLAR_SLOTS)) < self.shares["room_pillar_share"]
                out["wide_mirror"] = jax.random.uniform(wk[3], (num_envs,)) < self.shares["room_mirror"]
            if self.wide.narrow_share > 0.0:
                out["wide_narrow_u"] = wide_module.narrow_sample(jax.random.fold_in(key, 21), num_envs)
            if self.wide.zigzag_share > 0.0:
                out["wide_zigzag_u"] = wide_module.zigzag_sample(jax.random.fold_in(key, 311), num_envs, self.num_posts)
        if self.room_objects:
            out.update(self._room_objects_draw(jax.random.fold_in(key, 141), num_envs))
        if self.grid_v2:
            out.update(self._grid2_draw(jax.random.fold_in(key, 281), num_envs))
        return out

    def _grid2_draw(self, key: jax.Array, num_envs: int) -> Dict[str, jax.Array]:
        g, n = knobs_module.GRID2, num_envs
        keys = iter(jax.random.split(key, 16))
        uni = lambda shape, lo, hi: jax.random.uniform(next(keys), shape, minval=lo, maxval=hi)
        out = {}
        for name in ("across_bars", "along_bars"):
            lo, hi = g[name]
            out[f"grid2_{name}"] = jnp.clip(jnp.floor(lo + jax.random.uniform(next(keys), (n,)) * (hi - lo + 1)), lo, hi)
        for name in ("cell_along", "cell_across", "near"):
            out[f"grid2_{name}"] = uni((n,), *g[name])
        out["grid2_bar"] = uni((n, GRID_SLOTS), *g["bar"])
        out["grid2_height"] = uni((n, GRID_SLOTS), *g["height"])
        out["grid2_jitter"] = uni((n, GRID_SLOTS), -g["jitter"], g["jitter"])
        out["grid2_yaw"] = uni((n, GRID_SLOTS), -g["yaw"], g["yaw"])
        out["grid2_on"] = jax.random.uniform(next(keys), (n, GRID_SLOTS)) < g["bar_share"]
        out["grid2_trim_on"] = jax.random.uniform(next(keys), (n, GRID_SLOTS, 2)) < g["trim_share"]
        out["grid2_trim"] = uni((n, GRID_SLOTS, 2), 0.0, g["trim"])
        return out

    def _grid2_centre(self, num_envs: int) -> Dict[str, jax.Array]:
        g, n = knobs_module.GRID2, num_envs
        out = {f"grid2_{k}": jnp.full((n,), float(round(0.5 * sum(g[k])))) for k in ("across_bars", "along_bars")}
        out.update({f"grid2_{k}": jnp.full((n,), 0.5 * sum(g[k])) for k in ("cell_along", "cell_across", "near")})
        out["grid2_bar"] = jnp.full((n, GRID_SLOTS), 0.5 * sum(g["bar"]))
        out["grid2_height"] = jnp.full((n, GRID_SLOTS), 0.5 * sum(g["height"]))
        out["grid2_jitter"] = jnp.zeros((n, GRID_SLOTS))
        out["grid2_yaw"] = jnp.zeros((n, GRID_SLOTS))
        out["grid2_on"] = jnp.ones((n, GRID_SLOTS), dtype=bool)
        out["grid2_trim_on"] = jnp.zeros((n, GRID_SLOTS, 2), dtype=bool)
        out["grid2_trim"] = jnp.zeros((n, GRID_SLOTS, 2))
        return out

    def _room_objects_draw(self, key: jax.Array, num_envs: int) -> Dict[str, jax.Array]:
        n, ns, npl = num_envs, knobs_module.ROOM_OBJECTS_STAIRS, knobs_module.ROOM_OBJECTS_PILLAR_SLOTS
        keys = iter(jax.random.split(key, 32))
        out: Dict[str, jax.Array] = {}
        for name in ROOM_OBJECTS_KNOB_NAMES:
            lo, hi = self.ranges[name]
            out[name] = jax.random.uniform(next(keys), (n, ns if name.startswith("room_objects_stair") else npl), minval=lo, maxval=hi)
        lo, hi = self.ranges["room_objects_pillar_size"]
        out["room_objects_pillar_size_y"] = jax.random.uniform(next(keys), (n, npl), minval=lo, maxval=hi)
        lo, hi = (int(round(v)) for v in self.ranges["room_objects_stair_steps"])
        u = jax.random.uniform(next(keys), (n, ns))
        out["room_objects_stair_steps"] = jnp.clip(jnp.floor(lo + u * (hi - lo + 1)), lo, hi).astype(jnp.int32)
        share = self.shares
        out["room_objects_stair_on"] = jax.random.uniform(next(keys), (n,)) < share["room_objects_stair_share"]
        out["room_objects_second_on"] = jax.random.uniform(next(keys), (n,)) < share["room_objects_second_share"]
        out["room_objects_landing_on"] = jax.random.uniform(next(keys), (n, ns)) < share["room_objects_landing_share"]
        out["room_objects_stair_turn"] = jax.random.randint(next(keys), (n, ns), 0, 3)  # 0 along, 1 against, 2 across
        out["room_objects_stair_away"] = jax.random.uniform(next(keys), (n, ns)) < 0.5
        out["room_objects_stair_left"] = jax.random.uniform(next(keys), (n,)) < 0.5
        out["room_objects_pillar_on"] = jax.random.uniform(next(keys), (n,)) < share["room_objects_pillar_share"]
        out["room_objects_pillar_slot_on"] = (jax.random.uniform(next(keys), (n, npl)) < share["room_objects_pillar_slot_share"]).at[:, 0].set(True)
        out["room_objects_pillar_full"] = jax.random.uniform(next(keys), (n, npl)) < share["room_objects_pillar_full_share"]
        out["room_objects_pillar_end"] = jax.random.uniform(next(keys), (n, npl)) < share["room_objects_pillar_end_share"]
        out["room_objects_pillar_left"] = jax.random.uniform(next(keys), (n, npl)) < 0.5
        return out

    def centre_draw(self, num_envs: int) -> Dict[str, jax.Array]:
        """Return every scene parameter at its range centre, with all optional objects present."""
        out = {}
        for name in knobs_module.KNOBS:
            lo, hi = self.ranges[name]
            shape = (num_envs, self.num_posts) if name in ("post_step", "post_yaw") else (num_envs,)
            out[name] = jnp.full(shape, 0.5 * (lo + hi))
        out["post_count"] = jnp.full((num_envs,), int(round(0.5 * sum(self.count_range))), dtype=jnp.int32)
        out["grid_on"] = jnp.ones((num_envs,), dtype=bool)
        out["handle_on"] = jnp.ones((num_envs,), dtype=bool)
        for name in ((HANDLE_SHAPE_KNOBS if self.measured_handles else ()) + (ROOM_KNOB_NAMES if self.room else ())
                     + tuple(k for k in STAIR_KNOB_NAMES + PILLAR_KNOB_NAMES if k in self.ranges)):
            lo, hi = self.ranges[name]
            out[name] = jnp.full((num_envs,), 0.5 * (lo + hi))
        if self.measured_handles:
            out["handle_post_on"] = jnp.ones((num_envs, self.num_posts), dtype=bool)
            out["handle_side_on"] = jnp.ones((num_envs, self.num_posts, 2), dtype=bool)
        if self.wide is not None:
            out.update({f"wide_{k}": v for k, v in wide_module.centre_sample(num_envs, self.num_posts).items()})
            if self.wide_room:
                out["wide_wall_on"] = jnp.ones((num_envs, 3), dtype=bool)
                out["wide_stair_on"] = jnp.ones((num_envs,), dtype=bool)
                out["wide_pillar_on"] = jnp.ones((num_envs, knobs_module.PILLAR_SLOTS), dtype=bool)
                out["wide_mirror"] = jnp.zeros((num_envs,), dtype=bool)
        if self.room_objects:
            ns, npl = knobs_module.ROOM_OBJECTS_STAIRS, knobs_module.ROOM_OBJECTS_PILLAR_SLOTS
            for name in ROOM_OBJECTS_KNOB_NAMES:
                lo, hi = self.ranges[name]
                out[name] = jnp.full((num_envs, ns if name.startswith("room_objects_stair") else npl), 0.5 * (lo + hi))
            out["room_objects_pillar_size_y"] = out["room_objects_pillar_size"]
            out["room_objects_pillar_along"] = jnp.broadcast_to(jnp.linspace(0.2, 0.8, npl), (num_envs, npl))
            out["room_objects_stair_steps"] = jnp.full((num_envs, ns), int(round(0.5 * sum(self.ranges["room_objects_stair_steps"]))), dtype=jnp.int32)
            for name, value in (("room_objects_stair_on", True), ("room_objects_second_on", True), ("room_objects_pillar_on", True)):
                out[name] = jnp.full((num_envs,), value)
            out["room_objects_stair_left"] = jnp.zeros((num_envs,), dtype=bool)
            out["room_objects_landing_on"] = jnp.ones((num_envs, ns), dtype=bool)
            out["room_objects_stair_turn"] = jnp.zeros((num_envs, ns), dtype=jnp.int32)
            out["room_objects_stair_away"] = jnp.ones((num_envs, ns), dtype=bool)
            out["room_objects_pillar_slot_on"] = jnp.ones((num_envs, npl), dtype=bool)
            out["room_objects_pillar_full"] = jnp.broadcast_to(jnp.arange(npl) % 2 == 0, (num_envs, npl))
            out["room_objects_pillar_end"] = jnp.zeros((num_envs, npl), dtype=bool)
            out["room_objects_pillar_left"] = jnp.broadcast_to(jnp.arange(npl) % 2 == 1, (num_envs, npl))
        if self.grid_v2:
            out.update(self._grid2_centre(num_envs))
        return out

    def layout(self, draw: Mapping[str, jax.Array], difficulty: jax.Array,
               count: jax.Array | None = None) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return (positions, half sizes, yaws in rad, start) of every box in the layout frame."""
        # Origin of the layout frame: middle of the front edge of the start platform, at its top
        d = jnp.clip(difficulty, 0.0, 1.0)
        n = d.shape[0]
        rad = jnp.pi / 180.0
        pit = draw["pit_depth"]
        floor_top = -pit
        p = self.num_posts

        # Stones
        line_yaw = draw["post_line_yaw"] * d * rad
        index = jnp.arange(p, dtype=jnp.float32)[None, :]
        if self.wide is not None:
            line = wide_module.stone_line(self.wide, d, draw["wide_noise"], draw["wide_walk_u"], draw["wide_episode_u"],
                                          narrow_u=draw.get("wide_narrow_u"), zigzag_u=draw.get("wide_zigzag_u"))
            size, last_gap, top2 = line["size"], line["last_gap"], line["top"]
            count = line["count"] if count is None else count
            post_x, walk = line["x"], line["y"]
        else:
            size = EASY_POST + (draw["post_size"] - EASY_POST) * d
            pitch = jnp.maximum(EASY_POST + (draw["post_pitch"] - EASY_POST) * d, size)
            first_gap = draw["post_first_gap"] * d
            last_gap = draw["post_last_gap"] * d
            top2 = (draw["post_top"] * d)[:, None] * jnp.ones((n, p))
            count = draw["post_count"]
            post_x = first_gap[:, None] + 0.5 * size[:, None] + index * pitch[:, None]
            walk = jnp.clip(jnp.cumsum(draw["post_step"] * d[:, None], axis=1) - draw["post_step"][:, :1] * d[:, None], -0.9, 0.9)
        used = index < count[:, None]
        post_y = draw["post_lateral"][:, None] * d[:, None] + post_x * jnp.tan(line_yaw)[:, None] + walk
        post_yaw = line_yaw[:, None] + draw["post_yaw"] * d[:, None] * rad
        last = jnp.maximum(count - 1, 0)
        last_x = jnp.take_along_axis(post_x, last[:, None], axis=1)[:, 0]
        last_y = jnp.take_along_axis(post_y, last[:, None], axis=1)[:, 0]

        # Second platform
        far_yaw = draw["far_yaw"] * rad
        near_x = last_x + 0.5 * size + last_gap
        far_x = near_x + 0.5 * draw["far_depth"] * jnp.cos(far_yaw)
        far_y = last_y + draw["far_lateral"]
        far_top = draw["far_top"]
        far_c = jnp.stack((far_x, far_y, 0.5 * (far_top + floor_top)), axis=-1)
        far_h = jnp.stack((0.5 * draw["far_depth"], 0.5 * draw["far_width"], 0.5 * (far_top - floor_top)), axis=-1)

        # Start platform
        start_yaw = draw["start_yaw"] * rad
        start_c = jnp.stack((-0.5 * draw["start_depth"] * jnp.cos(start_yaw), -0.5 * draw["start_depth"] * jnp.sin(start_yaw),
                             0.5 * floor_top), axis=-1)
        start_h = jnp.stack((0.5 * draw["start_depth"], 0.5 * draw["start_width"], 0.5 * pit), axis=-1)

        floor_c = jnp.stack((jnp.full((n,), self.floor_xy[0] - self.x_front), jnp.full((n,), self.floor_xy[1] - self.y_centre),
                             floor_top - FLOOR_HALF_THICKNESS), axis=-1)
        floor_h = jnp.broadcast_to(jnp.asarray([self.floor_half[0], self.floor_half[1], FLOOR_HALF_THICKNESS]), (n, 3))

        # Stone boxes, with the unused ones hidden inside the second platform
        post_c = jnp.stack((post_x, post_y, 0.5 * (top2 - pit[:, None])), axis=-1)
        post_h = jnp.stack((0.5 * size[:, None] * jnp.ones_like(post_x), 0.5 * size[:, None] * jnp.ones_like(post_x),
                            0.5 * (top2 + pit[:, None])), axis=-1)
        hidden_c = jnp.stack((far_x, far_y, far_top - 0.05 - HIDDEN_STONE_HALF), axis=-1)[:, None, :]
        post_c = jnp.where(used[..., None], post_c, hidden_c)
        post_h = jnp.where(used[..., None], post_h, HIDDEN_STONE_HALF)
        post_yaw = jnp.where(used, post_yaw, 0.0)

        # Handles
        reach = jnp.maximum(draw["handle_reach"], 0.002)
        side = jnp.asarray([1.0, -1.0])[None, None, :]
        offset = (0.5 * size + 0.5 * reach)[:, None, None] * side
        cy, sy = jnp.cos(post_yaw)[..., None], jnp.sin(post_yaw)[..., None]
        hx = post_x[..., None] - sy * offset
        hy = post_y[..., None] + cy * offset
        if self.measured_handles:
            half_length = jnp.minimum(0.5 * draw["handle_length"], 0.5 * size)
            half_height = 0.5 * draw["handle_height"]
        else:
            half_length = knobs_module.HANDLE_HALF_LENGTH * size
            half_height = jnp.full_like(size, knobs_module.HANDLE_HALF_HEIGHT)
        hz = (top2 - draw["handle_below"][:, None] - half_height[:, None])[:, :, None] * jnp.ones_like(hx)
        grip = reach
        if self.u_handles:
            bar = draw["handle_height"]
            grip = jnp.minimum(bar, reach)
            gap = jnp.maximum(reach - bar, 0.002)
            offset = (0.5 * size + reach - 0.5 * grip)[:, None, None] * side
            hx, hy = post_x[..., None] - sy * offset, post_y[..., None] + cy * offset
            along = jnp.asarray([-1.0, 1.0])[None, None, None, :] * (half_length - 0.5 * bar)[:, None, None, None]
            across = ((0.5 * size + 0.5 * gap)[:, None, None] * side)[..., None]
            cl, sl = cy[..., None], sy[..., None]
            leg_c = jnp.stack((post_x[..., None, None] + cl * along - sl * across, post_y[..., None, None] + sl * along + cl * across,
                               hz[..., None] * jnp.ones_like(along)), axis=-1).reshape(n, 4 * p, 3)
            leg_h = jnp.broadcast_to(jnp.stack((0.5 * bar, 0.5 * gap, half_height), axis=-1)[:, None, :], (n, 4 * p, 3))
        handle_c = jnp.stack((hx, hy, hz), axis=-1).reshape(n, 2 * p, 3)
        handle_h = jnp.stack((half_length[:, None, None] * jnp.ones_like(hx),
                              0.5 * grip[:, None, None] * jnp.ones_like(hx),
                              half_height[:, None, None] * jnp.ones_like(hx)), axis=-1).reshape(n, 2 * p, 3)
        handle_yaw = jnp.repeat(post_yaw, 2, axis=1)
        handle_used = jnp.repeat(used, 2, axis=1) & draw["handle_on"][:, None]
        if self.measured_handles:
            handle_used = handle_used & jnp.repeat(draw["handle_post_on"], 2, axis=1) & draw["handle_side_on"].reshape(n, 2 * p)

        # Pit grid
        bar = draw["grid_bar"]
        along = draw["grid_cell_along"] + bar
        across = draw["grid_cell_across"] + bar
        height = jnp.minimum(draw["grid_height"], pit - knobs_module.GRID_TOP_BELOW)
        gyaw = draw["grid_yaw"] * rad
        gc, gs = jnp.cos(gyaw)[:, None], jnp.sin(gyaw)[:, None]
        x0 = (draw["grid_near"] + 0.5 * bar)[:, None]
        y0 = draw["grid_lateral"][:, None]
        na, nc = knobs_module.GRID_CELLS_ALONG, knobs_module.GRID_CELLS_ACROSS
        k = jnp.arange(na + 1, dtype=jnp.float32)[None, :] * along[:, None]
        j = (jnp.arange(nc + 1, dtype=jnp.float32)[None, :] - 0.5 * nc) * across[:, None]
        mid = 0.5 * na * along[:, None]
        gz = (floor_top + 0.5 * height)[:, None]
        across_c = jnp.stack((x0 + gc * k, y0 + gs * k, gz * jnp.ones_like(k)), axis=-1)
        along_c = jnp.stack((x0 + gc * mid - gs * j, y0 + gs * mid + gc * j, gz * jnp.ones_like(j)), axis=-1)
        across_h = jnp.stack((0.5 * bar[:, None] * jnp.ones_like(k), (0.5 * (nc * across + bar))[:, None] * jnp.ones_like(k),
                              0.5 * height[:, None] * jnp.ones_like(k)), axis=-1)
        along_h = jnp.stack(((0.5 * (na * along + bar))[:, None] * jnp.ones_like(j), 0.5 * bar[:, None] * jnp.ones_like(j),
                             0.5 * height[:, None] * jnp.ones_like(j)), axis=-1)
        grid_c = jnp.concatenate((across_c, along_c), axis=1)
        grid_h = jnp.concatenate((across_h, along_h), axis=1)
        grid_yaw = jnp.broadcast_to(gyaw[:, None], (n, GRID_SLOTS))
        grid_used = jnp.broadcast_to(draw["grid_on"][:, None], (n, GRID_SLOTS))
        if self.grid_v2:
            grid_c, grid_h, grid_yaw, grid_used = self._grid2_layout(draw, floor_top, pit, gyaw, post_y, used)

        def park(c, h, yaw, on):
            return (jnp.where(on[..., None], c, jnp.asarray([0.0, 0.0, PARK_Z])), jnp.where(on[..., None], h, PARK_HALF),
                    jnp.where(on, yaw, 0.0))

        grid_c, grid_h, grid_yaw = park(grid_c, grid_h, grid_yaw, grid_used)
        handle_yaw_raw = handle_yaw
        handle_c, handle_h, handle_yaw = park(handle_c, handle_h, handle_yaw, handle_used)

        zeros = jnp.zeros((n, 1))
        positions = jnp.concatenate((floor_c[:, None], start_c[:, None], far_c[:, None], post_c, grid_c, handle_c), axis=1)
        halves = jnp.concatenate((floor_h[:, None], start_h[:, None], far_h[:, None], post_h, grid_h, handle_h), axis=1)
        yaws = jnp.concatenate((zeros, start_yaw[:, None], far_yaw[:, None], post_yaw, grid_yaw, handle_yaw), axis=1)
        extent = reach = None
        if self.room_follows:
            y_lo, y_hi, _ = self._course_span(positions[:, 1:], halves[:, 1:], yaws[:, 1:])
            extent, reach = self._side_extent(draw, y_lo, y_hi), jnp.maximum(-y_lo, y_hi)
        if self.room:
            room_c, room_h = self._room(draw, pit, far_x, far_yaw, extent, reach)
            if self.room_objects:
                room_c, room_h = room_c[:, :3], room_h[:, :3]
            if self.wide_room:
                on = (draw["wide_wall_on"] if self.room_objects else
                      jnp.concatenate((draw["wide_wall_on"], jnp.repeat(draw["wide_stair_on"][:, None], knobs_module.ROOM_STEPS, 1)), 1))
                room_c, room_h = _wide_place(room_c, room_h, on, draw["wide_mirror"])
            room_yaw = jnp.zeros(room_c.shape[:2])
            if self.room_objects:
                frame = self._room_objects_frame(draw, positions[:, 1:], halves[:, 1:], yaws[:, 1:], far_x, far_yaw)
                stair_c, stair_h, stair_yaw, stair_boxes = self._room_objects_stairs(draw, pit, frame)
                room_c = jnp.concatenate((room_c, stair_c), axis=1)
                room_h = jnp.concatenate((room_h, stair_h), axis=1)
                room_yaw = jnp.concatenate((room_yaw, stair_yaw), axis=1)
            positions = jnp.concatenate((positions, room_c), axis=1)
            halves = jnp.concatenate((halves, room_h), axis=1)
            yaws = jnp.concatenate((yaws, room_yaw), axis=1)
        if self.u_handles:
            leg_c, leg_h, leg_yaw = park(leg_c, leg_h, jnp.repeat(handle_yaw_raw, 2, axis=1), jnp.repeat(handle_used, 2, axis=1))
            positions = jnp.concatenate((positions, leg_c), axis=1)
            halves = jnp.concatenate((halves, leg_h), axis=1)
            yaws = jnp.concatenate((yaws, leg_yaw), axis=1)
        if self.room_objects:
            pillar_c, pillar_h, pillar_yaw = self._room_objects_pillars(draw, pit, frame, stair_boxes)
            positions = jnp.concatenate((positions, pillar_c), axis=1)
            halves = jnp.concatenate((halves, pillar_h), axis=1)
            yaws = jnp.concatenate((yaws, pillar_yaw), axis=1)
        elif self.pillars:
            pillar_c, pillar_h = self._pillars(draw, pit, far_x, far_yaw, extent)
            if self.wide_room:
                pillar_c, pillar_h = _wide_place(pillar_c, pillar_h, draw["wide_pillar_on"], draw["wide_mirror"])
            positions = jnp.concatenate((positions, pillar_c), axis=1)
            halves = jnp.concatenate((halves, pillar_h), axis=1)
            yaws = jnp.concatenate((yaws, jnp.zeros(pillar_c.shape[:2])), axis=1)

        # Robot start: x, y, yaw in the layout frame
        behind = start_behind(draw["robot_behind"], draw["start_depth"], self.robot_back_room, self.robot_front_room)
        lateral_room = jnp.maximum(0.5 * draw["start_width"] - knobs_module.ROBOT_BACK_MARGIN, 0.0)
        lateral = jnp.clip(draw["robot_lateral"], -lateral_room, lateral_room)
        start = jnp.stack((-behind * jnp.cos(start_yaw) - lateral * jnp.sin(start_yaw),
                           -behind * jnp.sin(start_yaw) + lateral * jnp.cos(start_yaw), draw["robot_yaw"] * rad), axis=-1)
        return positions, halves, yaws, start

    def _grid2_layout(self, draw: Mapping[str, jax.Array], floor_top: jax.Array, pit: jax.Array, gyaw: jax.Array, post_y: jax.Array,
                      used: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        na1, nc1 = knobs_module.GRID_CELLS_ALONG + 1, knobs_module.GRID_CELLS_ACROSS + 1
        n_across, n_along = draw["grid2_across_bars"], draw["grid2_along_bars"]
        cell_x, cell_y = draw["grid2_cell_along"], draw["grid2_cell_across"]
        mean_y = jnp.sum(jnp.where(used, post_y, 0.0), axis=1) / jnp.maximum(jnp.sum(used, axis=1), 1)
        x0, y0 = draw["grid2_near"], mean_y + draw["grid_lateral"]
        length_x = (n_across - 1.0) * cell_x
        length_y = (n_along - 1.0) * cell_y
        jit, bar = draw["grid2_jitter"], draw["grid2_bar"]
        k = jnp.arange(na1, dtype=jnp.float32)[None, :]
        j = jnp.arange(nc1, dtype=jnp.float32)[None, :]
        # Grid frame: x along the grid from its near bar, y across from its centre line
        ax = k * cell_x[:, None] + jit[:, :na1] * cell_x[:, None]
        ay = jnp.zeros_like(ax)
        bx = 0.5 * length_x[:, None] * jnp.ones_like(j)
        by = (j - 0.5 * (n_along[:, None] - 1.0)) * cell_y[:, None] + jit[:, na1:] * cell_y[:, None]
        long_a = (length_y[:, None] + bar[:, :na1]) * jnp.ones_like(ax)
        long_b = (length_x[:, None] + bar[:, na1:]) * jnp.ones_like(bx)
        trim = jnp.where(draw["grid2_trim_on"], draw["grid2_trim"], 0.0)
        keep = jnp.maximum(1.0 - trim[..., 0] - trim[..., 1], 0.1)
        shift = 0.5 * (trim[..., 0] - trim[..., 1])
        ay = ay + shift[:, :na1] * long_a
        bx = bx + shift[:, na1:] * long_b
        lx = jnp.concatenate((ax, bx), axis=1)
        ly = jnp.concatenate((ay, by), axis=1)
        gc, gs = jnp.cos(gyaw)[:, None], jnp.sin(gyaw)[:, None]
        cx = x0[:, None] + gc * lx - gs * ly
        cy = y0[:, None] + gs * lx + gc * ly
        height = jnp.minimum(draw["grid2_height"], (pit - knobs_module.GRID_TOP_BELOW)[:, None])
        cz = floor_top[:, None] + 0.5 * height
        half_a = jnp.stack((0.5 * bar[:, :na1], 0.5 * keep[:, :na1] * long_a, 0.5 * height[:, :na1]), axis=-1)
        half_b = jnp.stack((0.5 * keep[:, na1:] * long_b, 0.5 * bar[:, na1:], 0.5 * height[:, na1:]), axis=-1)
        grid_c = jnp.stack((cx, cy, cz), axis=-1)
        grid_h = jnp.concatenate((half_a, half_b), axis=1)
        grid_yaw = gyaw[:, None] + draw["grid2_yaw"] * (jnp.pi / 180.0)
        slot = jnp.concatenate((k < n_across[:, None], j < n_along[:, None]), axis=1)
        grid_used = draw["grid_on"][:, None] & slot & draw["grid2_on"]
        return grid_c, grid_h, grid_yaw, grid_used

    @staticmethod
    def _course_span(course_c: jax.Array, course_h: jax.Array, course_yaw: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        c, s = jnp.abs(jnp.cos(course_yaw)), jnp.abs(jnp.sin(course_yaw))
        ex, ey = course_h[..., 0] * c + course_h[..., 1] * s, course_h[..., 0] * s + course_h[..., 1] * c
        real = course_c[..., 2] > PARK_Z + 1.0
        y_lo = jnp.min(jnp.where(real, course_c[..., 1] - ey, jnp.inf), axis=1)
        y_hi = jnp.max(jnp.where(real, course_c[..., 1] + ey, -jnp.inf), axis=1)
        x_end = jnp.max(jnp.where(real, course_c[..., 0] + ex, -jnp.inf), axis=1)
        return y_lo, y_hi, x_end

    def _side_extent(self, draw: Mapping[str, jax.Array], y_lo: jax.Array, y_hi: jax.Array) -> jax.Array:
        """Return how far the course reaches toward the side wall. Shape [N]."""
        mirror = draw["wide_mirror"] if self.wide_room else jnp.zeros(y_lo.shape, dtype=bool)
        return jnp.where(mirror, -y_lo, y_hi)

    def _room_objects_frame(self, draw: Mapping[str, jax.Array], course_c: jax.Array, course_h: jax.Array, course_yaw: jax.Array,
                      far_x: jax.Array, far_yaw: jax.Array) -> Dict[str, jax.Array]:
        y_lo, y_hi, x_end = self._course_span(course_c, course_h, course_yaw)
        back, far, side = self._room_faces(draw, far_x, far_yaw, self._side_extent(draw, y_lo, y_hi) if self.room_follows else None)
        clear = self.shares["room_objects_clear"]
        ones = jnp.ones_like(back)
        mirror = draw["wide_mirror"] if self.wide_room else jnp.zeros(back.shape, dtype=bool)
        side_on = draw["wide_wall_on"][:, 1] if self.wide_room else jnp.ones(back.shape, dtype=bool)
        return {"y_lo": y_lo, "y_hi": y_hi, "x_end": x_end, "band_lo": y_lo - clear, "band_hi": y_hi + clear, "back": back,
                "far": far, "side": side, "side_sign": jnp.where(mirror, -ones, ones), "side_on": side_on}

    @staticmethod
    def _room_objects_side(frame: Mapping[str, jax.Array], sign: jax.Array, gap: jax.Array, ey: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Return (y, fits) of an object placed gap beyond the keep-out band. sign +1 is left."""
        edge = jnp.where(sign > 0, frame["band_hi"][:, None], -frame["band_lo"][:, None])
        walled = frame["side_on"][:, None] & (sign == frame["side_sign"][:, None])
        room = frame["side"][:, None] - edge
        fits = ~walled | (room >= 2.0 * ey)
        q = edge + gap + ey
        q = jnp.where(walled, jnp.maximum(jnp.minimum(q, frame["side"][:, None] - ey), edge + ey), q)
        return sign * q, fits

    def _room_objects_stairs(self, draw: Mapping[str, jax.Array], pit: jax.Array, frame: Mapping[str, jax.Array]
                       ) -> Tuple[jax.Array, jax.Array, jax.Array, Dict[str, jax.Array]]:
        """Return (centres, half sizes, yaws) of all steps and a dict of staircase footprints."""
        rad = jnp.pi / 180.0
        k_steps = knobs_module.ROOM_OBJECTS_STEPS
        steps = draw["room_objects_stair_steps"]
        tread, rise, width = draw["room_objects_stair_tread"], draw["room_objects_stair_rise"], draw["room_objects_stair_width"]
        run = steps * tread + draw["room_objects_stair_landing"] * draw["room_objects_landing_on"]
        turn = draw["room_objects_stair_turn"]
        jitter = draw["room_objects_stair_yaw"] * rad
        base = jnp.where(turn == 1, jnp.pi, jnp.where(turn == 2, 0.5 * jnp.pi, 0.0)) + jitter
        ex = 0.5 * run * jnp.abs(jnp.cos(base)) + 0.5 * width * jnp.abs(jnp.sin(base))
        ey = 0.5 * run * jnp.abs(jnp.sin(base)) + 0.5 * width * jnp.abs(jnp.cos(base))
        drawn = jnp.where(draw["room_objects_stair_left"], 1.0, -1.0)
        _, fits = self._room_objects_side(frame, drawn[:, None], jnp.zeros_like(ey[:, :1]), ey[:, :1])
        first = jnp.where(fits[:, 0], drawn, -drawn)
        back, far = frame["back"][:, None], frame["far"][:, None]
        x = jnp.clip(back + draw["room_objects_stair_along"] * (far - back), back + ex, far - ex)
        # A second staircase whose side is full stands in front of or behind the first staircase
        _, there = self._room_objects_side(frame, -first[:, None], jnp.zeros_like(ey[:, 1:]), ey[:, 1:])
        same = ~there[:, 0]
        sign = jnp.stack((first, jnp.where(same, first, -first)), axis=1)
        y, fits = self._room_objects_side(frame, sign, draw["room_objects_stair_gap"], ey)
        reach = ex[:, 0] + ex[:, 1] + STAIR_SPACING
        ahead, behind = x[:, 0] + reach, x[:, 0] - reach
        ahead_ok = ahead <= far[:, 0] - ex[:, 1]
        behind_ok = behind >= back[:, 0] + ex[:, 1]
        prefer_ahead = x[:, 1] >= x[:, 0]
        moved = jnp.where(prefer_ahead, jnp.where(ahead_ok, ahead, behind), jnp.where(behind_ok, behind, ahead))
        x = x.at[:, 1].set(jnp.where(same, moved, x[:, 1]))
        fits = fits.at[:, 1].set(jnp.where(same, ahead_ok | behind_ok, fits[:, 1]))
        on = jnp.stack((draw["room_objects_stair_on"], draw["room_objects_stair_on"] & draw["room_objects_second_on"] & fits[:, 1]), axis=1)
        yaw = jnp.where(turn == 2, sign * jnp.where(draw["room_objects_stair_away"], 0.5, -0.5) * jnp.pi, base - jitter) + jitter
        k = jnp.arange(k_steps, dtype=jnp.float32)[None, None, :]
        offset = 0.5 * k * tread[..., None]
        top = -pit[:, None, None] + (k + 1.0) * rise[..., None]
        c = jnp.stack((x[..., None] + jnp.cos(yaw)[..., None] * offset, y[..., None] + jnp.sin(yaw)[..., None] * offset,
                       0.5 * (top - pit[:, None, None])), axis=-1)
        h = jnp.stack((0.5 * (run[..., None] - k * tread[..., None]), jnp.broadcast_to(0.5 * width[..., None], offset.shape),
                       0.5 * (top + pit[:, None, None])), axis=-1)
        used = on[..., None] & (k < steps[..., None])
        n = pit.shape[0]
        c = jnp.where(used[..., None], c, jnp.asarray([0.0, 0.0, PARK_Z])).reshape(n, -1, 3)
        h = jnp.where(used[..., None], h, PARK_HALF).reshape(n, -1, 3)
        yaws = jnp.where(used, yaw[..., None], 0.0).reshape(n, -1)
        return c, h, yaws, {"x": x, "y": y, "ex": ex, "ey": ey, "on": on}

    def _room_objects_pillars(self, draw: Mapping[str, jax.Array], pit: jax.Array, frame: Mapping[str, jax.Array],
                        stairs: Mapping[str, jax.Array]) -> Tuple[jax.Array, jax.Array, jax.Array]:
        rad = jnp.pi / 180.0
        hx, hy = 0.5 * draw["room_objects_pillar_size"], 0.5 * draw["room_objects_pillar_size_y"]
        yaw = draw["room_objects_pillar_yaw"] * rad
        c, s = jnp.abs(jnp.cos(yaw)), jnp.abs(jnp.sin(yaw))
        ex, ey = hx * c + hy * s, hx * s + hy * c
        wall_top = knobs_module.ROOM_WALL_HEIGHT
        floor = knobs_module.ROOM_OBJECTS_PILLAR_FLOOR
        p = pit[:, None]
        top = jnp.where(draw["room_objects_pillar_full"], wall_top, -p + floor + draw["room_objects_pillar_height"] * (wall_top + p - floor))
        back, far = frame["back"][:, None], frame["far"][:, None]
        # Place beside the course
        drawn = jnp.where(draw["room_objects_pillar_left"], 1.0, -1.0)
        _, fits = self._room_objects_side(frame, drawn, jnp.zeros_like(ey), ey)
        side_y, _ = self._room_objects_side(frame, jnp.where(fits, drawn, -drawn), draw["room_objects_pillar_gap"], ey)
        side_x = jnp.clip(back + draw["room_objects_pillar_along"] * (far - back), back + ex, far - ex)
        # Place beyond the second platform
        end_lo, end_hi = frame["x_end"][:, None] + self.shares["room_objects_clear"] + ex, far - ex
        end_x = end_lo + draw["room_objects_pillar_along"] * (end_hi - end_lo)
        spread = knobs_module.ROOM_OBJECTS_END_SPREAD
        y_lo, y_hi = frame["y_lo"][:, None] - spread + ey, frame["y_hi"][:, None] + spread - ey
        end_y = y_lo + draw["room_objects_pillar_across"] * (y_hi - y_lo)
        limit = frame["side"][:, None] - ey
        sign = frame["side_sign"][:, None]
        end_y = jnp.where(frame["side_on"][:, None], sign * jnp.minimum(sign * end_y, limit), end_y)
        end = draw["room_objects_pillar_end"] & (end_hi >= end_lo)
        x, y = jnp.where(end, end_x, side_x), jnp.where(end, end_y, side_y)
        on = draw["room_objects_pillar_on"][:, None] & draw["room_objects_pillar_slot_on"]
        # Drop a pillar that overlaps a staircase or an earlier pillar
        for j in range(stairs["on"].shape[1]):
            hit = ((jnp.abs(x - stairs["x"][:, j:j + 1]) < ex + stairs["ex"][:, j:j + 1])
                   & (jnp.abs(y - stairs["y"][:, j:j + 1]) < ey + stairs["ey"][:, j:j + 1]) & stairs["on"][:, j:j + 1])
            on = on & ~hit
        kept = []
        for j in range(on.shape[1]):
            ok = on[:, j]
            for i in range(j):
                ok = ok & ~(kept[i] & (jnp.abs(x[:, j] - x[:, i]) < ex[:, j] + ex[:, i]) & (jnp.abs(y[:, j] - y[:, i]) < ey[:, j] + ey[:, i]))
            kept.append(ok)
        on = jnp.stack(kept, axis=1)
        centres = jnp.stack((x, y, 0.5 * (top - p)), axis=-1)
        halves = jnp.stack((hx, hy, 0.5 * (top + p)), axis=-1)
        centres = jnp.where(on[..., None], centres, jnp.asarray([0.0, 0.0, PARK_Z]))
        return centres, jnp.where(on[..., None], halves, PARK_HALF), jnp.where(on, yaw, 0.0)

    def _room_faces(self, draw: Mapping[str, jax.Array], far_x: jax.Array, far_yaw: jax.Array,
                    extent: jax.Array | None = None) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Return the faces of the back, far and left walls as (x, x, y) in the layout frame."""
        back = -draw["start_depth"] - draw["room_back_gap"]
        far_corner = 0.5 * draw["far_depth"] * jnp.cos(far_yaw) + 0.5 * draw["far_width"] * jnp.abs(jnp.sin(far_yaw))
        side = 0.5 * draw["start_width"] if extent is None else jnp.maximum(0.5 * draw["start_width"], extent)
        return back, far_x + far_corner + draw["room_far_gap"], side + draw["room_left_gap"]

    def _pillars(self, draw: Mapping[str, jax.Array], pit: jax.Array, far_x: jax.Array, far_yaw: jax.Array,
                 extent: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        back, far, left = self._room_faces(draw, far_x, far_yaw, extent)
        h = 0.5 * draw["room_pillar_size"]
        x1 = jnp.clip(back + draw["room_pillar1_back"] + h, back + h, far - h)
        y1 = jnp.minimum(0.5 * draw["start_width"] + draw["room_pillar1_left"] + h, left - h)
        x2 = jnp.clip(far - draw["room_pillar2_far"] - h, back + h, far - h)
        y2 = left - jnp.maximum(draw["room_pillar2_left"], 0.0) - h
        height = knobs_module.ROOM_WALL_HEIGHT
        z, hz = 0.5 * (height - pit), 0.5 * (height + pit)
        centres = jnp.stack((jnp.stack((x1, y1, z), axis=-1), jnp.stack((x2, y2, z), axis=-1)), axis=1)
        halves = jnp.broadcast_to(jnp.stack((h, h, hz), axis=-1)[:, None, :], centres.shape)
        return centres, halves

    def _room(self, draw: Mapping[str, jax.Array], pit: jax.Array, far_x: jax.Array, far_yaw: jax.Array,
              extent: jax.Array | None = None, reach: jax.Array | None = None) -> Tuple[jax.Array, jax.Array]:
        """Return (centres, half sizes) of the room boxes: three walls, then the stair steps."""
        t, height = knobs_module.ROOM_WALL_HALF_THICKNESS, knobs_module.ROOM_WALL_HEIGHT
        ones = jnp.ones_like(pit)
        back = -draw["start_depth"] - draw["room_back_gap"]
        far_corner = 0.5 * draw["far_depth"] * jnp.cos(far_yaw) + 0.5 * draw["far_width"] * jnp.abs(jnp.sin(far_yaw))
        far = far_x + far_corner + draw["room_far_gap"]
        left = self._room_faces(draw, far_x, far_yaw, extent)[2]
        wall_z, wall_hz = 0.5 * (height - pit), 0.5 * (height + pit)
        span = jnp.maximum(left, 0.5 * draw["start_width"] + draw["room_stair_gap"] + draw["room_stair_width"]) + 1.0
        if reach is not None:
            span = jnp.maximum(span, reach + 1.0)
        boxes_c = [jnp.stack((back - t, 0.0 * ones, wall_z), axis=-1),
                   jnp.stack((0.5 * (back + far), left + t, wall_z), axis=-1),
                   jnp.stack((far + t, 0.0 * ones, wall_z), axis=-1)]
        boxes_h = [jnp.stack((t * ones, span, wall_hz), axis=-1),
                   jnp.stack((0.5 * (far - back), t * ones, wall_hz), axis=-1),
                   jnp.stack((t * ones, span, wall_hz), axis=-1)]
        inner = -(0.5 * draw["start_width"] + draw["room_stair_gap"])
        outer = inner - draw["room_stair_width"]
        front = jnp.maximum(draw["room_stair_front"], back + 0.05 * knobs_module.ROOM_STEPS)
        tread = (front - back) / knobs_module.ROOM_STEPS
        measured = "room_stair_rise" in draw
        treads = np.asarray(knobs_module.ROOM_STAIR_TREADS)[::-1]  # bottom step first
        reach = np.cumsum(treads[::-1])[::-1] / treads.sum()
        for k in range(knobs_module.ROOM_STEPS):
            step_front = front - k * tread
            top_k = -pit + (k + 1) / knobs_module.ROOM_STEPS * (pit + draw["room_stair_top"])
            if measured:
                step_front = back + float(reach[k]) * (front - back)
                top_k = jnp.maximum(draw["room_stair_top"] - (knobs_module.ROOM_STEPS - 1 - k) * draw["room_stair_rise"], -pit + 0.02)
            boxes_c.append(jnp.stack((0.5 * (step_front + back), 0.5 * (inner + outer), 0.5 * (top_k - pit)), axis=-1))
            boxes_h.append(jnp.stack((0.5 * (step_front - back), 0.5 * (inner - outer), 0.5 * (top_k + pit)), axis=-1))
        return jnp.stack(boxes_c, axis=1), jnp.stack(boxes_h, axis=1)

    def apply(self, mjx_model: Any, data: Any, key: jax.Array, difficulty: jax.Array,
              env_origin: jax.Array) -> Tuple[Any, Any, Dict[str, jax.Array]]:
        n = difficulty.shape[0]
        draw = self.draw(key, n)
        positions, halves, yaws, start = self.layout(draw, difficulty)
        mjx_model, data = self.write(mjx_model, data, positions, halves, yaws)
        origin = jnp.asarray(env_origin)
        move = jnp.stack((self.x_front + start[:, 0] - origin[0], self.y_centre + start[:, 1] - origin[1], start[:, 2]), axis=-1)
        return mjx_model, data, {START_KEY: move, PIT_KEY: draw["pit_depth"]}

    def write(self, mjx_model: Any, data: Any, positions: jax.Array, halves: jax.Array, yaws: jax.Array) -> Tuple[Any, Any]:
        n = positions.shape[0]
        world = positions + jnp.asarray([self.x_front, self.y_centre, 0.0])
        parked = positions[..., 2] <= PARK_Z + 1.0
        world = jnp.where(parked[..., None], positions, world)
        ids = self.all_ids
        mjx_model = write_box_model(mjx_model, ids, world, halves)
        mjx_model = mjx_model.tree_replace({"geom_quat": _per_world(mjx_model.geom_quat, n).at[:, ids].set(yaw_quat_wxyz(yaws))})
        data = write_box_geom_xpos(data, ids, world)
        data = data.replace(geom_xmat=data.geom_xmat.at[:, ids].set(yaw_matrix(yaws)))
        return mjx_model, data
