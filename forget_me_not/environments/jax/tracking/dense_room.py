from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import numpy as np

PARK_CENTRE = (0.0, 0.0, -5.0)
PARK_HALF = 0.05
KINDS = ("box", "chair", "table", "pair")
KIND_PARTS = {"box": 1, "chair": 6, "table": 5, "pair": 2}
KIND_PARAMS = {"box": 3, "chair": 5, "table": 5, "pair": 4}
MAX_PARTS = 6
PARAMS = 5
SEAT_T, BACK_T, LEG_INSET = 0.04, 0.04, 0.03
STACK_U = 6  # uniform draws per box of a stack
STACK_MIN_HALF = 0.075


def _family(name, kind, lo, hi, variants, aux):
    total = sum(w for _, w, _ in variants)
    return {"name": name, "kind": kind, "lo": lo, "hi": hi, "variants": variants, "aux": aux, "parts": sum(w * b for _, w, b in variants) / total}


EXTRA_KINDS = ("stairs", "overhang", "stack", "table")  # kind indices 4, 5, 6, 7
EXTRA_FAMILIES = (
    _family("table", 7, (0.60, 0.50, 0.55, 0.04, 0.03), (1.60, 1.00, 0.95, 0.08, 0.06),
            (("legs", 0.25, 5.0), ("legs_shelf", 0.15, 6.0), ("panels", 0.20, 3.0), ("panels_shelf", 0.10, 4.0), ("pedestal", 0.20, 3.0),
             ("pedestal_shelf", 0.10, 4.0)),
            {"reach": (0.0, 0.25), "shelf_z": (0.10, 0.30), "shelf_share": (0.6, 1.0), "pedestal_top": (0.60, 1.10), "column": (0.10, 0.25),
             "foot": (0.05, 0.10)}),
    _family("stairs", 4, (2.0, 0.12, 0.25, 0.80, 0.60), (5.999, 0.20, 0.35, 1.50, 1.20),
            (("flight", 0.30, 3.5), ("landing", 0.20, 3.5), ("two_sided", 0.20, 4.0), ("platform", 0.30, 1.0)),
            {"platform_length": (0.80, 2.00), "platform_width": (0.60, 1.50), "platform_height": (0.15, 0.50)}),
    _family("overhang", 5, (0.70, 0.10, 0.40, 0.06, 0.06), (1.60, 0.60, 0.60, 0.20, 0.20),
            (("posts", 0.30, 3.0), ("posts_rail", 0.20, 4.0), ("panels", 0.30, 3.0), ("panels_rail", 0.20, 4.0)),
            {"panel": (0.30, 0.60), "reach": (0.0, 0.15), "rail_z": (0.15, 0.30), "rail": (0.04, 0.08), "rail_share": (0.4, 1.0)}),
    _family("stack", 6, (2.0, 0.30, 0.30, 0.15, 0.4), (6.999, 0.80, 0.60, 0.50, 0.8),
            (("mixed", 0.20, 4.0), ("tower", 0.20, 3.5), ("pyramid", 0.20, 3.0), ("floor", 0.20, 3.5), ("pile", 0.20, 4.0)),
            {"boxes": ((2, 6), (2, 5), (2, 4), (2, 5), (3, 5))}),
)
EXTRA_NAMES = tuple(f["name"] for f in EXTRA_FAMILIES)
_FAM = {f["name"]: f for f in EXTRA_FAMILIES}
FAMILY_EMA_KEY = "po_fam_ema"
FAMILY_EMA_NAMES = tuple(f"po_fam_met_{n}" for n in EXTRA_NAMES) + tuple(f"po_fam_touch_share_{n}" for n in EXTRA_NAMES)
NEVER = 1 << 30  # approach frame of an object never met
YAWS = ("uniform", "axis")

# Sizes lo and hi in m: length, width, height, then gap (pair) or leg and top thickness (table).
# chair: length, width, seat height, leg, back height.
DEFAULT_FAMILIES: Tuple[Mapping[str, Any], ...] = (
    {"name": "crate", "kind": "box", "weight": 0.20, "lo": (0.30, 0.30, 0.25), "hi": (0.80, 0.60, 0.90)},
    {"name": "low", "kind": "box", "weight": 0.15, "lo": (0.30, 0.25, 0.06), "hi": (0.90, 0.60, 0.30)},
    {"name": "pillar", "kind": "box", "weight": 0.08, "lo": (0.20, 0.20, 2.00), "hi": (0.50, 0.50, 2.80)},
    {"name": "cabinet", "kind": "box", "weight": 0.12, "lo": (0.60, 0.08, 0.80), "hi": (1.50, 0.60, 2.00)},
    {"name": "long_wall", "kind": "box", "weight": 0.08, "lo": (1.50, 0.10, 1.00), "hi": (3.50, 0.25, 2.20)},
    {"name": "chair", "kind": "chair", "weight": 0.15, "lo": (0.40, 0.40, 0.42, 0.025, 0.35), "hi": (0.50, 0.50, 0.50, 0.05, 0.50)},
    {"name": "table", "kind": "table", "weight": 0.12, "lo": (0.60, 0.50, 0.70, 0.04, 0.025), "hi": (1.80, 0.90, 0.78, 0.08, 0.05)},
    {"name": "gap_pair", "kind": "pair", "weight": 0.10, "lo": (0.40, 0.30, 0.80, 0.55), "hi": (1.00, 0.60, 2.00, 0.90)},
)

STAT_NAMES = ("area_m2", "density", "count", "count_on", "placed", "boxes", "short")
MASK_KEY = "po_room_mask"
OWNER_KEY = "po_room_owner"  # [N, slots] int32, -1 = none
STATS_KEY = "po_room_stats"
DRAWN_KEY = "po_room_drawn"
FAMILY_KEY = "po_room_family"
EMA_KEY = "po_room_ema"
EMA_NAMES = ("po_room_area_m2", "po_room_density_drawn", "po_room_density", "po_room_objects", "po_room_on_path", "po_room_boxes",
             "po_room_short", "po_room_overflow")
EMA_TRIES = 2000.0
HIDDEN_KEY = "po_fair_hidden"
FAIR_DROPPED_KEY = "po_fair_dropped_try"
FAIR_EMA_KEY = "po_fair_ema"
FAIR_PAST_KEY = "po_fair_past_try"
FAIR_EMA_NAMES = ("po_fair_dropped", "po_fair_hidden_on_path", "po_fair_met_hidden", "po_fair_avoided_hidden", "po_fair_past_budget")
LONG_KEY = "po_fair_long"  # [N, objects] int32, NEVER = none
LONG_EMA_NAMES = ("po_fair_long_on_path", "po_fair_met_long", "po_fair_avoided_long")
RETURN_STEP_S = 0.5
RETURN_ROWS = 256


@dataclasses.dataclass(frozen=True)
class RoomConfig:
    """Settings of the room of random objects drawn at every reset, tracker.path_obstacles.room."""

    density_per_m2: Tuple[float, float] = (0.05, 0.25)  # objects per m2, uniform in [lo, hi]
    objects: int = 32  # most objects per room
    candidates: int = 4  # places tried per object
    margin_m: float = 1.5
    min_half_m: float = 2.5
    object_gap_m: float = 0.3
    near_m: float = 1.0  # an object is met within this distance
    yaw: str = "uniform"
    contact_free: bool = True  # True = the boxes have no contact in the physics
    draw_budget: int | None = 256  # rooms drawn per time step, None = all
    render_keep: int | None = None  # nearest boxes per render, None = all
    families: Tuple[Mapping[str, Any], ...] = DEFAULT_FAMILIES
    empty_share: float = 0.0
    landmark_share: float = 0.0  # share of episodes whose objects all stand clear of the path
    landmark_count: Tuple[int, int] = (3, 8)
    landmark_clear_m: float = 0.6
    # Share of the objects of each extra family
    table_share: float = 0.0
    stairs_share: float = 0.0
    overhang_share: float = 0.0
    stack_share: float = 0.0
    overhang_underside_m: Tuple[float, float] = (0.40, 0.60)

    @property
    def kinds(self) -> bool:
        return self.empty_share > 0.0 or self.landmark_share > 0.0

    @property
    def extra_shares(self) -> Tuple[float, ...]:
        return tuple(float(getattr(self, f"{name}_share")) for name in EXTRA_NAMES)

    @property
    def extra(self) -> bool:
        return any(s > 0.0 for s in self.extra_shares)

    def __post_init__(self) -> None:
        if any(s < 0.0 for s in self.extra_shares) or sum(self.extra_shares) > 1.0:
            raise ValueError("tracker.path_obstacles.room: table_share, stairs_share, overhang_share, stack_share >= 0 and their sum <= 1")
        if len(self.overhang_underside_m) != 2 or not 0.0 < float(self.overhang_underside_m[0]) <= float(self.overhang_underside_m[1]):
            raise ValueError("tracker.path_obstacles.room.overhang_underside_m: [lo, hi] with 0 < lo <= hi")
        if self.empty_share < 0.0 or self.landmark_share < 0.0 or self.empty_share + self.landmark_share > 1.0:
            raise ValueError("tracker.path_obstacles.room: empty_share and landmark_share >= 0 and their sum <= 1")
        if not 1 <= int(self.landmark_count[0]) <= int(self.landmark_count[1]) or self.landmark_clear_m < 0.0:
            raise ValueError("tracker.path_obstacles.room: landmark_count [lo, hi] with 1 <= lo <= hi, landmark_clear_m >= 0")
        lo, hi = self.density_per_m2
        if not 0.0 <= lo <= hi:
            raise ValueError("tracker.path_obstacles.room.density_per_m2: [lo, hi] with 0 <= lo <= hi")
        if self.objects < 1 or self.candidates < 1:
            raise ValueError("tracker.path_obstacles.room: objects and candidates >= 1")
        if self.margin_m < 0 or self.min_half_m <= 0 or self.object_gap_m < 0 or self.near_m < 0:
            raise ValueError("tracker.path_obstacles.room: margin_m, object_gap_m, near_m >= 0 and min_half_m > 0")
        if self.yaw not in YAWS:
            raise ValueError(f"tracker.path_obstacles.room.yaw must be one of {YAWS}")
        if self.draw_budget is not None and int(self.draw_budget) < 1:
            raise ValueError("tracker.path_obstacles.room.draw_budget: None (all worlds) or >= 1")
        if self.render_keep is not None and int(self.render_keep) < 1:
            raise ValueError("tracker.path_obstacles.room.render_keep: None (every slot) or >= 1")
        if not self.families:
            raise ValueError("tracker.path_obstacles.room.families: at least one")
        for f in self.families:
            kind = f.get("kind", "box")
            if kind not in KINDS:
                raise ValueError(f"room family {f.get('name')!r}: kind {kind!r} not in {KINDS}")
            if len(f["lo"]) != KIND_PARAMS[kind] or len(f["hi"]) != KIND_PARAMS[kind]:
                raise ValueError(f"room family {f.get('name')!r}: a {kind} has {KIND_PARAMS[kind]} sizes in lo and hi")
            if any(float(a) > float(b) or float(a) <= 0.0 for a, b in zip(f["lo"], f["hi"])):
                raise ValueError(f"room family {f.get('name')!r}: 0 < lo <= hi")
            if float(f["weight"]) <= 0.0:
                raise ValueError(f"room family {f.get('name')!r}: weight > 0")


@dataclasses.dataclass(frozen=True)
class SeenFirstConfig:
    """Settings of the rule that an object on the path must be seen before the path enters it."""

    view_s: float = 0.5  # least time in view before the entry
    lead_s: float = 1.0  # the view window ends this long before the entry
    sample_s: float = 0.25
    point_z_m: float = 0.05
    view_budget: int | None = None
    hidden_first_share: float = 0.0  # share of environments that prefer memory cases
    hidden_s: float | None = None  # least out-of-view time of a memory case, None = lead_s
    return_s: float | None = None
    return_first_share: float = 0.0
    # ((seconds, weight), ...) instead of one return_s
    return_mix: Tuple[Tuple[float, float], ...] | None = None

    @property
    def long_label(self) -> bool:
        return self.return_s is not None or self.return_mix is not None

    def __post_init__(self) -> None:
        if self.return_mix is not None and (self.return_s is not None or len(self.return_mix) < 1
                                            or any(not (float(s) > 0.0 and float(w) > 0.0) for s, w in self.return_mix)):
            raise ValueError("tracker.path_obstacles.seen_first.return_mix: None or ((seconds > 0, weight > 0), ...) with return_s None")
        if not (self.view_s > 0.0 and self.lead_s >= 0.0 and self.sample_s > 0.0 and self.point_z_m >= 0.0):
            raise ValueError("tracker.path_obstacles.seen_first: view_s > 0, lead_s >= 0, sample_s > 0, point_z_m >= 0")
        if self.view_budget is not None and int(self.view_budget) < 1:
            raise ValueError("tracker.path_obstacles.seen_first.view_budget: None (every row) or >= 1")
        if not 0.0 <= self.hidden_first_share <= 1.0:
            raise ValueError("tracker.path_obstacles.seen_first.hidden_first_share: a share of the worlds, 0 to 1")
        if self.hidden_s is not None and not self.hidden_s > 0.0:
            raise ValueError("tracker.path_obstacles.seen_first.hidden_s: None (lead_s) or > 0")
        if self.return_s is not None and not self.return_s > 0.0:
            raise ValueError("tracker.path_obstacles.seen_first.return_s: None (no label) or > 0")
        if not 0.0 <= self.return_first_share <= 1.0 or (self.return_first_share > 0.0 and not self.long_label):
            raise ValueError("tracker.path_obstacles.seen_first.return_first_share: a share of the worlds, 0 to 1, and it needs return_s")


_SEEN_FIRST_OPTIONAL = {"view_budget": int, "hidden_s": float, "return_s": float,
                        "return_mix": lambda v: tuple((float(s), float(w)) for s, w in v)}


def seen_first_config(value: Mapping[str, Any] | None) -> SeenFirstConfig | None:
    if value is None:
        return None
    raw = {k: ((None if v is None else _SEEN_FIRST_OPTIONAL[k](v)) if k in _SEEN_FIRST_OPTIONAL else float(v)) for k, v in dict(value).items()}
    unknown = set(raw) - {f.name for f in dataclasses.fields(SeenFirstConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.path_obstacles.seen_first settings {sorted(unknown)}")
    return SeenFirstConfig(**raw)


def reference_view(camera: Any, torso_pos: jax.Array, torso_quat_xyzw: jax.Array) -> Tuple[jax.Array, Tuple]:
    """Return the camera position [..., 3] and the world-to-camera rotation (3 x 3 tuple)."""
    from forget_me_not.environments.jax.tracking import obstacles as obstacles_module

    mount_pos = jnp.broadcast_to(jnp.asarray(camera.mount_pos, dtype=torso_pos.dtype), torso_pos.shape)
    mount_quat = jnp.broadcast_to(jnp.asarray(camera.mount_quat_xyzw, dtype=torso_pos.dtype), torso_quat_xyzw.shape)
    cam_pos = torso_pos + obstacles_module._rotate_jnp(torso_quat_xyzw, mount_pos)
    q = obstacles_module._quat_mul_jnp(torso_quat_xyzw, mount_quat)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = ((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
         (2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
         (2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)))
    return cam_pos, r


PLACE_POINTS = ((0.0, 0.0), (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))


def place_in_view(camera: Any, cam: Tuple, pos: jax.Array, foot: jax.Array, cos: jax.Array, sin: jax.Array, z: float,
                  points: Tuple = PLACE_POINTS) -> jax.Array:
    """Return [N, M, T] whether the centre or a corner of each place is in the camera's view."""
    cam_pos, r = cam
    e = lambda a: a[:, None, :]  # noqa: E731
    out = None
    for sx, sy in points:
        p = pos + _rotate(cos, sin, jnp.stack([sx * foot[..., 0], sy * foot[..., 1]], -1))
        dx = p[:, :, None, 0] - e(cam_pos[..., 0])
        dy = p[:, :, None, 1] - e(cam_pos[..., 1])
        dz = float(z) - e(cam_pos[..., 2])
        lx = e(r[0][0]) * dx + e(r[0][1]) * dy + e(r[0][2]) * dz
        ly = e(r[1][0]) * dx + e(r[1][1]) * dy + e(r[1][2]) * dz
        depth = -(e(r[2][0]) * dx + e(r[2][1]) * dy + e(r[2][2]) * dz)
        ok = ((depth >= camera.near) & (depth <= camera.far) & (jnp.abs(lx) <= depth * camera.tan_half_horizontal)
              & (jnp.abs(ly) <= depth * camera.tan_half_vertical))
        out = ok if out is None else out | ok
    return out


def room_config(value: Mapping[str, Any] | None) -> RoomConfig | None:
    if value is None:
        return None
    raw = dict(value)
    unknown = set(raw) - {f.name for f in dataclasses.fields(RoomConfig)}
    if unknown:
        raise ValueError(f"unknown tracker.path_obstacles.room settings {sorted(unknown)}")
    if "density_per_m2" in raw:
        raw["density_per_m2"] = tuple(float(v) for v in raw["density_per_m2"])
    if "families" in raw:
        raw["families"] = tuple({k: (tuple(float(x) for x in v) if k in ("lo", "hi") else v) for k, v in dict(f).items()} for f in raw["families"])
    for name in ("draw_budget", "render_keep"):
        if raw.get(name) is not None:
            raw[name] = int(raw[name])
    if "landmark_count" in raw:
        raw["landmark_count"] = tuple(int(v) for v in raw["landmark_count"])
    if "overhang_underside_m" in raw:
        raw["overhang_underside_m"] = tuple(float(v) for v in raw["overhang_underside_m"])
    for name in ("empty_share", "landmark_share", "landmark_clear_m") + tuple(f"{n}_share" for n in EXTRA_NAMES):
        if name in raw:
            raw[name] = float(raw[name])
    return RoomConfig(**raw)


def family_tables(cfg: RoomConfig) -> Dict[str, np.ndarray]:
    fam = cfg.families
    lo = np.ones((len(fam), PARAMS), np.float32)
    hi = np.ones((len(fam), PARAMS), np.float32)
    for i, f in enumerate(fam):
        n = KIND_PARAMS[f.get("kind", "box")]
        lo[i, :n], hi[i, :n] = f["lo"], f["hi"]
    kind = np.asarray([KINDS.index(f.get("kind", "box")) for f in fam], np.int32)
    return {"kind": kind, "parts": np.asarray([KIND_PARTS[KINDS[k]] for k in kind], np.int32),
            "log_weight": np.log(np.asarray([float(f["weight"]) for f in fam], np.float32)), "lo": lo, "hi": hi}


def mean_boxes_per_object(cfg: RoomConfig) -> float:
    t = family_tables(cfg)
    w = np.exp(t["log_weight"])
    base = float(np.sum(w * t["parts"]) / np.sum(w))
    shares = cfg.extra_shares
    return base * (1.0 - sum(shares)) + sum(s * float(f["parts"]) for s, f in zip(shares, EXTRA_FAMILIES))


def obb_point_gap(points: jax.Array, centre: jax.Array, half: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Return the plane distance from points [..., 2] to turned rectangles, 0 inside."""
    d = points - centre
    lx = cos * d[..., 0] + sin * d[..., 1]
    ly = -sin * d[..., 0] + cos * d[..., 1]
    gx = jnp.maximum(jnp.abs(lx) - half[..., 0], 0.0)
    gy = jnp.maximum(jnp.abs(ly) - half[..., 1], 0.0)
    return jnp.sqrt(gx * gx + gy * gy)


def obb_overlap(c1, h1, cos1, sin1, c2, h2, cos2, sin2) -> jax.Array:
    d = c2 - c1
    axes = ((cos1, sin1), (-sin1, cos1), (cos2, sin2), (-sin2, cos2))
    separated = jnp.zeros(jnp.broadcast_shapes(d.shape[:-1], cos1.shape, cos2.shape), bool)
    for ax, ay in axes:
        r1 = h1[..., 0] * jnp.abs(cos1 * ax + sin1 * ay) + h1[..., 1] * jnp.abs(-sin1 * ax + cos1 * ay)
        r2 = h2[..., 0] * jnp.abs(cos2 * ax + sin2 * ay) + h2[..., 1] * jnp.abs(-sin2 * ax + cos2 * ay)
        separated = separated | (jnp.abs(d[..., 0] * ax + d[..., 1] * ay) > r1 + r2)
    return ~separated


def box_distance_yaw(points: jax.Array, centres: jax.Array, halves: jax.Array, yaw: jax.Array) -> jax.Array:
    """Return the distance [N, S, K] of points [N, S, 3] to boxes [N, K, 3] with yaw, 0 inside."""
    cos, sin = jnp.cos(yaw)[:, None, :], jnp.sin(yaw)[:, None, :]
    d = points[:, :, None, :] - centres[:, None, :, :]
    lx = cos * d[..., 0] + sin * d[..., 1]
    ly = -sin * d[..., 0] + cos * d[..., 1]
    gx = jnp.maximum(jnp.abs(lx) - halves[:, None, :, 0], 0.0)
    gy = jnp.maximum(jnp.abs(ly) - halves[:, None, :, 1], 0.0)
    gz = jnp.maximum(jnp.abs(d[..., 2]) - halves[:, None, :, 2], 0.0)
    return jnp.sqrt(gx * gx + gy * gy + gz * gz)


def extra_tables(cfg: RoomConfig) -> Tuple[np.ndarray, np.ndarray]:
    lo = np.asarray([f["lo"] for f in EXTRA_FAMILIES], np.float32)
    hi = np.asarray([f["hi"] for f in EXTRA_FAMILIES], np.float32)
    k = EXTRA_NAMES.index("overhang")
    lo[k, 2], hi[k, 2] = float(cfg.overhang_underside_m[0]), float(cfg.overhang_underside_m[1])
    return lo, hi


def _pick(xp, name, u):
    w = [float(v[1]) for v in _FAM[name]["variants"]]
    cum = xp.asarray([sum(w[: k + 1]) / sum(w) for k in range(len(w) - 1)], dtype=u.dtype)
    return xp.sum((u[..., None] >= cum).astype(xp.int32), axis=-1)


def _aux(name, key, u):
    lo, hi = _FAM[name]["aux"][key]
    return lo + u * (hi - lo)


def _rows(xp, rows, like):
    full = list(rows) + [((0.0, 0.0, 0.0), (PARK_HALF, PARK_HALF, PARK_HALF))] * (MAX_PARTS - len(rows))
    c = xp.stack([xp.stack([a + like * 0.0 for a in r[0]], -1) for r in full], -2)
    h = xp.stack([xp.stack([a + like * 0.0 for a in r[1]], -1) for r in full], -2)
    return c, h


def extra_shapes(xp, kind, p, ext):
    """Return the boxes of a stairs, overhang, stack or table object in the object's own frame."""
    z = p[..., 0] * 0.0
    i = xp.arange(MAX_PARTS, dtype=p.dtype)
    e = lambda k: ext[..., k]  # noqa: E731
    tl, tw, th, leg, tt = p[..., 0], p[..., 1], p[..., 2], p[..., 3], p[..., 4]
    tv = _pick(xp, "table", e(0))
    support, shelf = tv // 2, tv % 2
    t_lo, t_hi = _FAM["table"]["lo"], _FAM["table"]["hi"]
    tl = xp.where(support == 2, _aux("table", "pedestal_top", (tl - t_lo[0]) / (t_hi[0] - t_lo[0])), tl)
    sx = tl / 2.0 - xp.minimum(_aux("table", "reach", e(1)), 0.25 * tl)
    sy = tw / 2.0 - xp.minimum(_aux("table", "reach", e(2)), 0.25 * tw)
    hs = th - tt
    zs = _aux("table", "shelf_z", e(3)) + tt / 2.0
    share = _aux("table", "shelf_share", e(4))
    top = ((z, z, th - tt / 2.0), (tl / 2.0, tw / 2.0, tt / 2.0))
    legs = [((a * (sx - leg / 2.0), b * (sy - leg / 2.0), hs / 2.0), (leg / 2.0, leg / 2.0, hs / 2.0)) for a in (1.0, -1.0) for b in (1.0, -1.0)]
    t_legs = _rows(xp, [top] + legs + [((z, z, zs), (sx, sy, tt / 2.0))], z)
    panels = [((a * (sx - leg / 2.0), z, hs / 2.0), (leg / 2.0, sy, hs / 2.0)) for a in (1.0, -1.0)]
    t_panels = _rows(xp, [top] + panels + [((z, (2.0 * e(5) - 1.0) * (sy - share * sy), zs), (sx - leg, share * sy, tt / 2.0))], z)
    col = xp.minimum(_aux("table", "column", e(6)), xp.minimum(sx, sy)) / 2.0
    ft = _aux("table", "foot", e(7))
    t_ped = _rows(xp, [top, ((z, z, ft / 2.0), (sx, sy, ft / 2.0)), ((z, z, (hs + ft) / 2.0), (col, col, (hs - ft) / 2.0)),
                       ((z, z, zs), (share * sx, share * sy, tt / 2.0))], z)
    by_support = lambda a, b, c: xp.where((support == 0)[..., None, None], a, xp.where((support == 1)[..., None, None], b, c))  # noqa: E731
    ta_c, ta_h = by_support(t_legs[0], t_panels[0], t_ped[0]), by_support(t_legs[1], t_panels[1], t_ped[1])
    ta_n = xp.where(support == 0, 5, 3) + shelf
    ta_f = xp.stack([tl / 2.0, tw / 2.0], -1)
    s_lo, s_hi = _FAM["stairs"]["lo"], _FAM["stairs"]["hi"]
    sv = _pick(xp, "stairs", e(0))
    ns = xp.clip(xp.floor(p[..., 0]), 2.0, 5.0)
    side_steps = 1.0 + xp.floor(xp.clip((p[..., 0] - s_lo[0]) / (s_hi[0] - s_lo[0]), 0.0, 0.9999) * 2.0)
    riser, tread, width, land = p[..., 1], p[..., 2], p[..., 3], p[..., 4]
    flat = sv == 3
    sn = xp.where(sv == 2, 2.0 * side_steps + 1.0, xp.where(flat, 1.0, ns))
    deep_at = xp.where(sv == 1, ns - 1.0, xp.where(sv == 2, side_steps, -1.0))
    depth = xp.where(i == deep_at[..., None], land[..., None], tread[..., None] + i * 0.0)
    level = xp.where((sv == 2)[..., None], xp.minimum(i, 2.0 * side_steps[..., None] - i), i) + 1.0
    depth = xp.where(flat[..., None], _aux("stairs", "platform_length", e(1))[..., None], depth)
    top_z = xp.where(flat[..., None], _aux("stairs", "platform_height", e(3))[..., None], level * riser[..., None])
    width = xp.where(flat, _aux("stairs", "platform_width", e(2)), width)
    d_live = xp.where(i < sn[..., None], depth, 0.0)
    length = xp.sum(d_live, -1)
    st_x = xp.cumsum(d_live, -1) - d_live / 2.0 - length[..., None] / 2.0
    st_c = xp.stack([st_x, st_x * 0.0, top_z / 2.0], -1)
    st_h = xp.stack([depth / 2.0, width[..., None] / 2.0 + i * 0.0, top_z / 2.0], -1)
    st_f = xp.stack([length / 2.0, width / 2.0], -1)
    span, beam_d, under, beam, post = p[..., 0], p[..., 1], p[..., 2], p[..., 3], p[..., 4]
    ov = _pick(xp, "overhang", e(0))
    sup_d = xp.where(ov // 2 == 1, _aux("overhang", "panel", e(1)), beam_d)
    bd = xp.minimum(beam_d, sup_d)
    yb = (2.0 * e(2) - 1.0) * (sup_d - bd) / 2.0
    r_lo, r_hi = _aux("overhang", "reach", e(3)), _aux("overhang", "reach", e(4))
    shift, ox, oh_x = (r_hi - r_lo) / 2.0, span / 2.0 + post / 2.0, span / 2.0 + post + (r_lo + r_hi) / 2.0
    rail = _aux("overhang", "rail", e(6))
    rail_z = xp.maximum(xp.minimum(_aux("overhang", "rail_z", e(5)), under - rail / 2.0 - 0.05), rail / 2.0)
    oh_c, oh_h = _rows(xp, [((z, yb, under + beam / 2.0), (oh_x, bd / 2.0, beam / 2.0)),
                            ((ox - shift, z, under / 2.0), (post / 2.0, sup_d / 2.0, under / 2.0)),
                            ((-ox - shift, z, under / 2.0), (post / 2.0, sup_d / 2.0, under / 2.0)),
                            ((-shift, yb, rail_z), (span / 2.0, bd * _aux("overhang", "rail_share", e(7)) / 2.0, rail / 2.0))], z)
    oh_n = 3 + ov % 2
    oh_f = xp.stack([oh_x, sup_d / 2.0], -1)
    k_lo, k_hi = _FAM["stack"]["lo"], _FAM["stack"]["hi"]
    u = ext.reshape(ext.shape[:-1] + (MAX_PARTS, STACK_U))
    kv = _pick(xp, "stack", u[..., 0, 0])
    b_lo = xp.asarray([float(r[0]) for r in _FAM["stack"]["aux"]["boxes"]], dtype=p.dtype)[kv]
    b_hi = xp.asarray([float(r[1]) for r in _FAM["stack"]["aux"]["boxes"]], dtype=p.dtype)[kv]
    nb = b_lo + xp.floor(xp.clip((p[..., 0] - k_lo[0]) / (k_hi[0] - k_lo[0]), 0.0, 0.9999) * (b_hi - b_lo + 1.0))
    bx, by, bz = p[..., 1] / 2.0, p[..., 2] / 2.0, p[..., 3] / 2.0
    hx, hy, hz, cx, cy, bottom, edge_x, edge_y = bx, by, bz, z, z, z, bx, by
    cs, hs_ = [xp.stack([cx, cy, hz], -1)], [xp.stack([hx, hy, hz], -1)]
    for b in range(1, MAX_PARTS):
        u0, u1, u2, u3, u4, u5 = (u[..., b, k] for k in range(STACK_U))
        own_x, own_y, own_z = ((k_lo[k] + uu * (k_hi[k] - k_lo[k])) / 2.0 for k, uu in ((1, u1), (2, u2), (3, u3)))
        first = u0 < p[..., 4]
        pyramid = kv == 2
        on_top = (kv == 1) | pyramid | ((kv == 0) & first) | ((kv == 4) & (b >= 3))
        across = (kv == 4) & (b == 2)
        y_arm = (kv == 3) & ~first
        pile1 = (kv == 4) & (b == 1)
        t_nx = xp.maximum(hx * xp.where(pyramid, 0.55 + 0.3 * u1, 0.6 + 0.4 * u1), STACK_MIN_HALF)
        t_ny = xp.maximum(hy * xp.where(pyramid, 0.55 + 0.3 * u1, 0.6 + 0.4 * u2), STACK_MIN_HALF)
        free = xp.where(pyramid, 0.0, 1.0)
        t_cx, t_cy = cx + free * (2.0 * u4 - 1.0) * (hx - t_nx), cy + free * (2.0 * u5 - 1.0) * (hy - t_ny)
        g_nx = (0.5 + 0.5 * u1) * (bx + hx)
        g_lo, g_hi = xp.maximum(STACK_MIN_HALF - g_nx, g_nx - 2.0 * bx), xp.minimum(g_nx - STACK_MIN_HALF, 2.0 * hx - g_nx)
        g_cx = bx + g_lo + u4 * (g_hi - g_lo)
        g_ny = xp.maximum(hy * (0.6 + 0.4 * u2), STACK_MIN_HALF)
        g_cy = cy + (2.0 * u5 - 1.0) * (hy - g_ny)
        s_ny = xp.where(pile1, by * (0.6 + 0.4 * u2), own_y)
        s_cy = xp.where(pile1, (2.0 * u5 - 1.0) * (by - s_ny), xp.minimum((2.0 * u5 - 1.0) * 0.5 * by, by - own_y))
        a_cx = xp.minimum((2.0 * u4 - 1.0) * 0.35 * bx, bx - own_x)
        nx = xp.where(on_top, t_nx, xp.where(across, g_nx, own_x))
        ny = xp.where(on_top, t_ny, xp.where(across, g_ny, xp.where(y_arm, own_y, s_ny)))
        ncx = xp.where(on_top, t_cx, xp.where(across, g_cx, xp.where(y_arm, a_cx, edge_x + own_x)))
        ncy = xp.where(on_top, t_cy, xp.where(across, g_cy, xp.where(y_arm, edge_y + own_y, s_cy)))
        bottom = xp.where(on_top | across, bottom + 2.0 * hz, 0.0)
        edge_x = xp.where(on_top | across | y_arm, edge_x, ncx + nx)
        edge_y = xp.where(y_arm, ncy + ny, edge_y)
        cx, cy, hx, hy, hz = ncx, ncy, nx, ny, xp.where(pile1, bz, own_z)
        cs.append(xp.stack([cx, cy, bottom + hz], -1))
        hs_.append(xp.stack([hx, hy, hz], -1))
    sk_c, sk_h = xp.stack(cs, -2), xp.stack(hs_, -2)
    live = (i < nb[..., None])[..., None]
    lo_xy = xp.min(xp.where(live, sk_c[..., :2] - sk_h[..., :2], xp.inf), -2)
    hi_xy = xp.max(xp.where(live, sk_c[..., :2] + sk_h[..., :2], -xp.inf), -2)
    sk_c = sk_c - xp.concatenate([(lo_xy + hi_xy) / 2.0, z[..., None]], -1)[..., None, :]
    sk_f = (hi_xy - lo_xy) / 2.0
    k = kind[..., None, None]
    by_kind = lambda a, b, c, d, kk: xp.where(kk == 4, a, xp.where(kk == 5, b, xp.where(kk == 6, c, d)))  # noqa: E731
    centres, halves = by_kind(st_c, oh_c, sk_c, ta_c, k), by_kind(st_h, oh_h, sk_h, ta_h, k)
    count = by_kind(sn, oh_n, nb, ta_n, kind).astype(xp.int32)
    foot = by_kind(st_f, oh_f, sk_f, ta_f, kind[..., None])
    return centres, halves, count, foot, by_kind(sv, ov, kv, tv, kind)


def extra_parts(kind: jax.Array, p: jax.Array, ext: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return extra_shapes(jnp, kind, p, ext)[:4]


def extra_draw(cfg: RoomConfig, key: jax.Array, n: int, objects: int) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    ek = jax.random.split(key, 2)
    pick_u = jax.random.uniform(ek[0], (n, objects))
    eu = jax.random.uniform(ek[1], (n, objects, PARAMS + MAX_PARTS * STACK_U))
    j = jnp.sum(pick_u[..., None] >= jnp.asarray(np.cumsum(cfg.extra_shares), jnp.float32), axis=-1)
    swap = j < len(EXTRA_NAMES)
    jj = jnp.minimum(j, len(EXTRA_NAMES) - 1)
    t_lo, t_hi = extra_tables(cfg)
    elo, ehi = jnp.asarray(t_lo)[jj], jnp.asarray(t_hi)[jj]
    kind = jnp.asarray([int(f["kind"]) for f in EXTRA_FAMILIES], jnp.int32)[jj]
    return swap, jj, kind, elo + eu[..., :PARAMS] * (ehi - elo), eu[..., PARAMS:]


def extra_variants(cfg: RoomConfig, key: jax.Array, n: int) -> Tuple[jax.Array, jax.Array]:
    """Return each object's extra family and shape variant [n, objects], -1 for a basic family."""
    swap, jj, kind, size, ext = extra_draw(cfg, jax.random.split(key, 12)[11], n, int(cfg.objects))
    return jnp.where(swap, jj, -1), jnp.where(swap, extra_shapes(jnp, kind, size, ext)[4], -1)


def object_parts(kind: jax.Array, p: jax.Array, side: jax.Array, ext: jax.Array | None = None) -> Dict[str, jax.Array]:
    """Return a dict of each object's boxes, footprint and label rectangles in its own frame."""
    z = jnp.zeros_like(p[..., 0])
    shape = p.shape[:-1]

    def stack_parts(rows):
        c = jnp.stack([jnp.stack(r[0], -1) for r in rows], -2)
        h = jnp.stack([jnp.stack(r[1], -1) for r in rows], -2)
        pad = MAX_PARTS - len(rows)
        if pad:
            c = jnp.concatenate([c, jnp.zeros(shape + (pad, 3))], -2)
            h = jnp.concatenate([h, jnp.full(shape + (pad, 3), PARK_HALF)], -2)
        return c, h

    l, w, ht = p[..., 0], p[..., 1], p[..., 2]
    box_c, box_h = stack_parts([((z, z, ht / 2), (l / 2, w / 2, ht / 2))])
    # Chair: the back is on the -x edge
    sl, sw, sh, leg, bh = p[..., 0], p[..., 1], p[..., 2], p[..., 3], p[..., 4]
    lh = (sh - SEAT_T) / 2
    rows = [((z, z, sh - SEAT_T / 2), (sl / 2, sw / 2, z + SEAT_T / 2))]
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        rows.append(((sx * (sl / 2 - leg / 2), sy * (sw / 2 - leg / 2), lh), (leg / 2, leg / 2, lh)))
    rows.append(((-(sl / 2 - BACK_T / 2), z, sh + bh / 2), (z + BACK_T / 2, sw / 2, bh / 2)))
    chair_c, chair_h = stack_parts(rows)
    tl, tw, th, tleg, tt = p[..., 0], p[..., 1], p[..., 2], p[..., 3], p[..., 4]
    llh = (th - tt) / 2
    rows = [((z, z, th - tt / 2), (tl / 2, tw / 2, tt / 2))]
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        rows.append(((sx * (tl / 2 - LEG_INSET - tleg / 2), sy * (tw / 2 - LEG_INSET - tleg / 2), llh), (tleg / 2, tleg / 2, llh)))
    table_c, table_h = stack_parts(rows)
    # Pair: the passage between the two boxes runs along x
    pl, pw, ph, gap = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    off = gap / 2 + pl / 2
    pair_c, pair_h = stack_parts([((off, z, ph / 2), (pl / 2, pw / 2, ph / 2)), ((-off, z, ph / 2), (pl / 2, pw / 2, ph / 2))])

    k = kind[..., None, None]
    centres = jnp.where(k == 0, box_c, jnp.where(k == 1, chair_c, jnp.where(k == 2, table_c, pair_c)))
    halves = jnp.where(k == 0, box_h, jnp.where(k == 1, chair_h, jnp.where(k == 2, table_h, pair_h)))
    parts = jnp.asarray([KIND_PARTS[name] for name in KINDS], jnp.int32)[kind]
    mask = jnp.arange(MAX_PARTS) < parts[..., None]
    halves = jnp.where(mask[..., None], halves, PARK_HALF)
    foot = jnp.stack([jnp.where(kind == 3, gap / 2 + pl, p[..., 0] / 2), p[..., 1] / 2], -1)
    if ext is not None:
        e_c, e_h, e_n, e_f = extra_parts(kind, p, ext)
        new = kind >= len(KINDS)
        centres = jnp.where(new[..., None, None], e_c, centres)
        parts = jnp.where(new, e_n, parts)
        mask = jnp.arange(MAX_PARTS) < parts[..., None]
        halves = jnp.where(mask[..., None], jnp.where(new[..., None, None], e_h, halves), PARK_HALF)
        foot = jnp.where(new[..., None], e_f, foot)
    pair = kind == 3
    label_c = jnp.where(pair[..., None, None], jnp.stack([jnp.stack([off, z], -1), jnp.stack([-off, z], -1)], -2), jnp.zeros(shape + (2, 2)))
    label_h = jnp.where(pair[..., None, None], jnp.stack([jnp.stack([pl / 2, pw / 2], -1)] * 2, -2), jnp.stack([foot, foot], -2))
    label_m = jnp.stack([jnp.ones(shape, bool), pair], -1)
    anchor = jnp.where(pair[..., None], jnp.stack([side * off, z], -1), jnp.zeros(shape + (2,)))
    return {"centres": centres, "halves": halves, "mask": mask, "parts": parts, "foot": foot, "label_c": label_c, "label_h": label_h,
            "label_m": label_m, "anchor": anchor}


def _rotate(cos, sin, v):
    return jnp.stack([cos * v[..., 0] - sin * v[..., 1], sin * v[..., 0] + cos * v[..., 1]], -1)


def greedy_keep(active: jax.Array, conflict: jax.Array) -> jax.Array:
    """Greedy pass in node order: return the kept nodes [N, V]. conflict: [N, V, V], symmetric."""
    V = active.shape[-1]
    lower = conflict & (jnp.arange(V)[None, :] < jnp.arange(V)[:, None])[None]

    def cond(carry):
        keep, out, it = carry
        return jnp.any(~keep & ~out) & (it < V)

    def body(carry):
        keep, out, it = carry
        undecided = ~keep & ~out
        blocked = jnp.any(lower & keep[:, None, :], axis=-1)
        pending = jnp.any(lower & ~out[:, None, :], axis=-1)
        return keep | (undecided & ~pending), out | (undecided & blocked), it + 1

    keep, _, _ = jax.lax.while_loop(cond, body, (jnp.zeros_like(active), ~active, jnp.zeros((), jnp.int32)))
    return keep


def memory_case_order(want: jax.Array, first: jax.Array | None = None) -> jax.Array:
    """Return the candidate order [..., C]: first, want, then the rest, each in drawn order."""
    C = int(want.shape[-1])
    if first is not None:
        return jnp.argsort(jnp.where(first, 0, jnp.where(want, C, 2 * C)) + jnp.arange(C), axis=-1)
    return jnp.argsort(jnp.where(want, 0, C) + jnp.arange(C), axis=-1)


def unseen_for(vis: jax.Array, k: int) -> jax.Array:
    """Return [..., T] whether vis has no True on the last k samples up to each sample."""
    T = int(vis.shape[-1])
    k = min(int(k), T)
    cv = jnp.cumsum(vis.astype(jnp.int32), axis=-1)
    return cv == jnp.concatenate([jnp.zeros(cv.shape[:-1] + (k,), cv.dtype), cv[..., : T - k]], axis=-1)


def unseen_for_rows(vis: jax.Array, k: jax.Array) -> jax.Array:
    T = int(vis.shape[-1])
    cv = jnp.cumsum(vis.astype(jnp.int32), axis=-1)
    # cv[j + 1] counts the samples 0..j
    cv = jnp.concatenate([jnp.zeros_like(cv[..., :1]), cv], axis=-1)
    lo = jnp.maximum(jnp.arange(T)[None, :] - k[:, None] + 1, 0)
    return cv[..., 1:] == jnp.take_along_axis(cv, jnp.broadcast_to(lo[:, None, :], vis.shape), axis=-1)


def entries(inside: jax.Array) -> jax.Array:
    """Return [..., T] the samples at which the path enters, sample 0 included."""
    return inside & ~jnp.concatenate([jnp.zeros_like(inside[..., :1]), inside[..., :-1]], axis=-1)


def return_samples(po: Any, sf: Any, view: Any, xy: jax.Array, frame: jax.Array, valid: jax.Array, fps: float, rows: int,
                   ret_v_rows: jax.Array | None = None) -> Tuple[jax.Array, np.ndarray]:
    """Return [rows, P] where the path returns to a place seen long before, and the samples [P]."""
    camera, view_fn = view
    stride = int(po.path_stride)
    vs = max(int(round(float(sf.sample_s) * float(fps) / stride)), 1)
    dt_v = vs * stride / float(fps)
    need = int(np.ceil(float(sf.view_s) / dt_v - 1e-6))
    ret_v = 0 if ret_v_rows is not None else int(np.ceil(float(sf.return_s) / dt_v - 1e-6))
    p_idx = np.arange(0, int(xy.shape[1]), vs * max(int(round(RETURN_STEP_S / dt_v)), 1))
    xy_r, valid_r = xy[:rows], valid[:rows]
    valid_v = valid_r[:, ::vs]
    cam = reference_view(camera, *view_fn(frame[:rows, ::vs]))
    one = jnp.ones((rows, len(p_idx)), xy.dtype)
    vis = place_in_view(camera, cam, xy_r[:, p_idx], jnp.zeros((rows, len(p_idx), 2), xy.dtype), one, 0.0 * one, float(sf.point_z_m),
                        points=((0.0, 0.0),)) & valid_v[:, None, :]
    t_v, t_p = np.arange(int(valid_v.shape[1]))[None, :], (p_idx // vs)[:, None]
    if ret_v_rows is None:
        seen = jnp.sum(vis & jnp.asarray(t_v <= t_p - ret_v)[None], axis=-1) >= need
        unseen = ~jnp.any(vis & jnp.asarray((t_v > t_p - ret_v) & (t_v <= t_p))[None], axis=-1)
    else:
        gap = jnp.asarray(t_p - t_v)[None] - ret_v_rows[:rows, None, None]
        seen = jnp.sum(vis & (gap >= 0), axis=-1) >= need
        unseen = ~jnp.any(vis & (gap < 0) & jnp.asarray(t_v <= t_p)[None], axis=-1)
    last_valid = jnp.sum(valid_r, axis=1) - 1
    i = jnp.clip(jnp.asarray(p_idx)[None, :], 1, jnp.maximum(last_valid - 1, 1)[:, None])
    take = lambda j: jnp.take_along_axis(xy_r, j[..., None].repeat(2, axis=-1), axis=1)  # noqa: E731
    walk = take(i + 1) - take(i - 1)
    speed = jnp.sqrt(jnp.sum(walk * walk, axis=-1)) * float(fps) / (2.0 * stride)
    t_s = jnp.asarray(p_idx.astype(np.float32) * stride / float(fps))[None, :]
    timed = (t_s >= float(po.min_delay_s)) & (t_s <= last_valid.astype(jnp.float32)[:, None] * stride / float(fps) - float(po.tail_s))
    inner = (jnp.asarray(p_idx)[None, :] >= 1) & (jnp.asarray(p_idx)[None, :] <= last_valid[:, None] - 1)
    return seen & unseen & inner & timed & (speed >= float(po.walk_speed_mps)), p_idx


def draw(po: Any, cfg: RoomConfig, key: jax.Array, xy: jax.Array, frame: jax.Array, valid: jax.Array, fps: float, slots: int,
         view: Any = None, view_rows: int | None = None) -> Dict[str, jax.Array]:
    """Draw the room of each episode from its reference path and return it as a dict of arrays.
    xy: [N, S, 2] reference pelvis position every path_stride frames. frame, valid: [N, S].
    view: (camera, view_fn(frame [N, T]) -> pos [N, T, 3], quat xyzw [N, T, 4]) for seen_first."""
    n, S = xy.shape[0], xy.shape[1]
    M, C, A = int(cfg.objects), int(cfg.candidates), int(po.anchor_candidates)
    stride = int(po.path_stride)
    keys = jax.random.split(key, 12)
    last_valid = jnp.sum(valid, axis=1) - 1
    window_s = last_valid.astype(jnp.float32) * stride / float(fps)
    big = 1.0e6
    lo = jnp.min(jnp.where(valid[..., None], xy, big), axis=1)
    hi = jnp.max(jnp.where(valid[..., None], xy, -big), axis=1)
    room_c = (lo + hi) / 2.0
    room_h = jnp.maximum((hi - lo) / 2.0 + float(cfg.margin_m), float(cfg.min_half_m))
    area = 4.0 * room_h[:, 0] * room_h[:, 1]
    d_lo, d_hi = cfg.density_per_m2
    density = d_lo + jax.random.uniform(keys[0], (n,)) * (d_hi - d_lo)
    count = jnp.clip(jnp.floor(density * area + jax.random.uniform(keys[1], (n,))).astype(jnp.int32), 0, M)
    lo_s, hi_s = float(po.min_delay_s), window_s - float(po.tail_s)
    on_room = hi_s > lo_s
    count_on = jnp.clip(jnp.floor(float(po.in_path_share) * count.astype(jnp.float32) + jax.random.uniform(keys[2], (n,))).astype(jnp.int32), 0, count)
    count_on = jnp.where(on_room, count_on, 0)
    if cfg.kinds:
        kind_u = jax.random.uniform(keys[9], (n,))
        is_empty = kind_u < float(cfg.empty_share)
        is_land = ~is_empty & (kind_u < float(cfg.empty_share) + float(cfg.landmark_share))
        land_count = jnp.minimum(jax.random.randint(keys[10], (n,), int(cfg.landmark_count[0]), int(cfg.landmark_count[1]) + 1), M)
        count = jnp.where(is_empty, 0, jnp.where(is_land, land_count, count)).astype(count.dtype)
        count_on = jnp.where(is_empty | is_land, 0, count_on).astype(count_on.dtype)
    tables = family_tables(cfg)
    fam = jax.random.categorical(keys[3], jnp.asarray(tables["log_weight"]), shape=(n, M))
    kind = jnp.asarray(tables["kind"])[fam]
    flo, fhi = jnp.asarray(tables["lo"])[fam], jnp.asarray(tables["hi"])[fam]
    size = flo + jax.random.uniform(keys[4], (n, M, PARAMS)) * (fhi - flo)
    side = jnp.where(jax.random.uniform(keys[5], (n, M)) < 0.5, -1.0, 1.0)
    ext = None
    if cfg.extra:
        swap, jj, e_kind, e_size, ext = extra_draw(cfg, keys[11], n, M)
        fam = jnp.where(swap, len(cfg.families) + jj, fam)
        kind = jnp.where(swap, e_kind, kind)
        size = jnp.where(swap[..., None], e_size, size)
    parts = object_parts(kind, size, side, ext)
    if cfg.yaw == "uniform":
        yaw = jax.random.uniform(keys[6], (n, M, C), minval=-jnp.pi, maxval=jnp.pi)
    else:
        yaw = jax.random.randint(keys[6], (n, M, C), 0, 4).astype(jnp.float32) * (jnp.pi / 2.0)
    cos, sin = jnp.cos(yaw), jnp.sin(yaw)
    m = jnp.arange(M)
    seg = (hi_s - lo_s) / jnp.maximum(count_on, 1).astype(jnp.float32)
    at_s = lo_s + (m[None, :, None, None].astype(jnp.float32) + jax.random.uniform(keys[7], (n, M, C, A))) * seg[:, None, None, None]
    idx = jnp.clip(jnp.round(at_s * float(fps) / stride).astype(jnp.int32), 1, jnp.maximum(last_valid - 1, 1)[:, None, None, None])
    flat = idx.reshape(n, -1)
    take = lambda i: jnp.take_along_axis(xy, i[..., None].repeat(2, axis=-1), axis=1)  # noqa: E731
    walk = (take(flat + 1) - take(flat - 1)).reshape(n, M, C, A, 2)
    speed = jnp.sqrt(jnp.sum(walk * walk, axis=-1)) * float(fps) / (2.0 * stride)
    good = speed >= float(po.walk_speed_mps)
    pick = jnp.where(jnp.any(good, axis=-1), jnp.argmax(good, axis=-1), jnp.argmax(speed, axis=-1))
    a_idx = jnp.take_along_axis(idx, pick[..., None], axis=-1)[..., 0]
    ret_share = float(getattr(getattr(po, "seen_first", None), "return_first_share", 0.0))
    mix = getattr(getattr(po, "seen_first", None), "return_mix", None)
    ret_v_w = ret_f_w = None
    if mix is not None:
        dt_mix = max(int(round(float(po.seen_first.sample_s) * float(fps) / stride)), 1) * stride / float(fps)
        mix_s = np.asarray([float(s_) for s_, _ in mix], np.float64)
        mix_pick = jax.random.categorical(jax.random.fold_in(keys[11], 3), jnp.log(jnp.asarray([float(w_) for _, w_ in mix], jnp.float32)), shape=(n,))
        ret_v_w = jnp.asarray(np.ceil(mix_s / dt_mix - 1e-6).astype(np.int32))[mix_pick]
        ret_f_w = jnp.asarray(np.round(mix_s * float(fps)).astype(np.int32))[mix_pick]
    if ret_share > 0.0:
        # Every second candidate of an on-path object stands on a return sample
        if view is None:
            raise ValueError("tracker.path_obstacles.seen_first needs the reference's view: draw(..., view=(camera, view_fn))")
        R0 = min(n if view_rows is None else min(int(view_rows), n), RETURN_ROWS)
        ret, p_idx = return_samples(po, po.seen_first, view, xy, frame, valid, fps, R0, ret_v_w)
        cs = jnp.cumsum(ret.astype(jnp.int32), axis=-1)
        total = cs[:, -1]
        kth = jnp.floor(jax.random.uniform(jax.random.fold_in(keys[11], 2), (n, M * C))[:R0] * total[:, None].astype(jnp.float32)).astype(jnp.int32)
        p_of = jax.vmap(lambda c_, k_: jnp.searchsorted(c_, k_, side="right"))(cs, jnp.clip(kth, 0, jnp.maximum(total - 1, 0)[:, None]))
        r_idx = jnp.asarray(p_idx, a_idx.dtype)[jnp.minimum(p_of, len(p_idx) - 1)].reshape(R0, M, C)
        coin_r = jax.random.uniform(jax.random.fold_in(keys[11], 4), (n,)) < ret_share
        swap = (coin_r[:R0] & (total > 0))[:, None, None] & (m[None, :] < count_on[:R0, None])[:, :, None] & (jnp.arange(C) % 2 == 0)[None, None, :]
        a_swap = jnp.where(swap, r_idx, a_idx[:R0])
        a_idx = a_swap if R0 == n else jnp.concatenate([a_swap, a_idx[R0:]], axis=0)
    anchor_xy = take(a_idx.reshape(n, -1)).reshape(n, M, C, 2)
    on = (m[None, :] < count_on[:, None])
    on_pos = anchor_xy - _rotate(cos, sin, parts["anchor"][:, :, None, :])
    scatter_pos = room_c[:, None, None, :] + (2.0 * jax.random.uniform(keys[8], (n, M, C, 2)) - 1.0) * room_h[:, None, None, :]
    pos = jnp.where(on[..., None, None], on_pos, scatter_pos)
    start = xy[:, 0]
    foot = jnp.broadcast_to(parts["foot"][:, :, None, :], (n, M, C, 2))
    start_gap = obb_point_gap(start[:, None, None, :], pos, foot, cos, sin)
    active = (m[None, :, None] < count[:, None, None]) & (start_gap >= float(po.start_gap_m) + float(po.body_radius_m))
    if cfg.kinds and cfg.landmark_share > 0.0:
        L = min(int(cfg.landmark_count[1]), M)
        path_gap = obb_point_gap(xy[:, None, None, :, :], pos[:, :L, :, None, :], foot[:, :L, :, None, :], cos[:, :L, :, None], sin[:, :L, :, None])
        clear = jnp.min(jnp.where(valid[:, None, None, :], path_gap, jnp.inf), axis=-1) >= float(cfg.landmark_clear_m) + float(po.body_radius_m)
        clear = jnp.concatenate([clear, jnp.zeros((n, M - L, C), bool)], axis=1)
        active = active & jnp.where(is_land[:, None, None], clear, True)
    sf = getattr(po, "seen_first", None)
    if sf is not None:
        # The reference camera must see a place before the path enters it
        if view is None:
            raise ValueError("tracker.path_obstacles.seen_first needs the reference's view: draw(..., view=(camera, view_fn))")
        camera, view_fn = view
        vs = max(int(round(float(sf.sample_s) * float(fps) / stride)), 1)
        dt_v = vs * stride / float(fps)
        need = int(np.ceil(float(sf.view_s) / dt_v - 1e-6))
        lead_v = int(np.ceil(float(sf.lead_s) / dt_v - 1e-6))
        lead_f = int(round(float(sf.lead_s) * float(fps)))
        hidden_s = float(sf.lead_s) if getattr(sf, "hidden_s", None) is None else float(sf.hidden_s)
        hid_v = int(np.ceil(hidden_s / dt_v - 1e-6))
        hid_f = int(round(hidden_s * float(fps)))
        prefer_share = float(getattr(sf, "hidden_first_share", 0.0))
        return_s = getattr(sf, "return_s", None)
        ret_v = 0 if return_s is None else int(np.ceil(float(return_s) / dt_v - 1e-6))
        ret_f = 0 if return_s is None else int(round(float(return_s) * float(fps)))
        ordered = prefer_share > 0.0 or ret_share > 0.0
        xy_v, frame_v, valid_v = xy[:, ::vs], frame[:, ::vs], valid[:, ::vs]
        t_v = jnp.arange(int(xy_v.shape[1]))
        R = n if view_rows is None else min(int(view_rows), n)
        cam = reference_view(camera, *view_fn(frame_v[:R]))
        after0 = valid_v & (t_v > 0)[None, :]
        vis_c, fair_c, hid_c, long_c = [], [], [], []
        for c in range(C):
            vis = place_in_view(camera, cam, pos[:R, :, c], foot[:R, :, c], cos[:R, :, c], sin[:R, :, c], float(sf.point_z_m)) & valid_v[:R, None, :]
            gap_c = obb_point_gap(xy_v[:R, None, :, :], pos[:R, :, c, None, :], foot[:R, :, c, None, :], cos[:R, :, c, None], sin[:R, :, c, None])
            inside_c = (gap_c < float(po.body_radius_m)) & after0[:R, None, :]
            first_c = jnp.argmax(inside_c, axis=-1)
            seen_c = jnp.sum(vis & (t_v[None, None, :] <= first_c[..., None] - lead_v), axis=-1)
            fair_c.append(~jnp.any(inside_c, axis=-1) | (seen_c >= need))
            vis_c.append(vis)
            if ordered:
                late_c = (t_v[None, None, :] > first_c[..., None] - hid_v) & (t_v[None, None, :] <= first_c[..., None])
                hid_c.append(jnp.any(inside_c, axis=-1) & ~jnp.any(vis & late_c, axis=-1))
            if ret_share > 0.0:
                unseen_c = unseen_for(vis, ret_v) if ret_v_w is None else unseen_for_rows(vis, ret_v_w[:R])
                long_c.append(jnp.any(entries(inside_c) & unseen_c, axis=-1))
        fair_tested = jnp.stack(fair_c, axis=-1)
        fair_cand = fair_tested
        if R < n:
            fair_cand = jnp.concatenate([fair_cand, jnp.ones((n - R, M, C), bool)], axis=0)
        fair_lost = jnp.any(active, axis=-1) & ~jnp.any(active & fair_cand, axis=-1)
        active = active & fair_cand
        if ordered:
            # A share of the environments prefers the candidates that need memory
            coin = jax.random.uniform(keys[11], (n,)) < prefer_share
            want = jnp.stack(hid_c, axis=-1) & fair_tested & active[:R] & on[:R, :, None] & coin[:R, None, None]
            first = None
            if ret_share > 0.0:
                first = jnp.stack(long_c, axis=-1) & fair_tested & active[:R] & on[:R, :, None] & coin_r[:R, None, None]
            order = memory_case_order(want, first)
            if R < n:
                order = jnp.concatenate([order, jnp.broadcast_to(jnp.arange(C), (n - R, M, C))], axis=0)
            reorder = lambda arr: jnp.take_along_axis(arr, order.reshape(order.shape + (1,) * (arr.ndim - 3)), axis=2)  # noqa: E731
            pos, cos, sin, yaw, a_idx, active = reorder(pos), reorder(cos), reorder(sin), reorder(yaw), reorder(a_idx), reorder(active)
            vis_all = jnp.take_along_axis(jnp.stack(vis_c, axis=2), order[:R][..., None], axis=2)
            vis_c = [vis_all[:, :, c] for c in range(C)]
    V = M * C
    pv, fv, cv, sv = pos.reshape(n, V, 2), (foot + float(cfg.object_gap_m) / 2.0).reshape(n, V, 2), cos.reshape(n, V), sin.reshape(n, V)
    conflict = obb_overlap(pv[:, :, None], fv[:, :, None], cv[:, :, None], sv[:, :, None], pv[:, None], fv[:, None], cv[:, None], sv[:, None])
    same = (jnp.arange(V)[:, None] // C) == (jnp.arange(V)[None, :] // C)
    keep_v = greedy_keep(active.reshape(n, V), conflict | same[None]).reshape(n, M, C)
    kept = jnp.any(keep_v, axis=-1)
    chosen = jnp.argmax(keep_v, axis=-1)
    sel = lambda arr: jnp.take_along_axis(arr, chosen.reshape((n, M, 1) + (1,) * (arr.ndim - 3)), axis=2)[:, :, 0]  # noqa: E731
    o_pos, o_cos, o_sin, o_yaw, o_idx = sel(pos), sel(cos), sel(sin), sel(yaw), sel(a_idx)
    def label_gap():
        label_c = o_pos[:, :, None, :] + _rotate(o_cos[..., None], o_sin[..., None], parts["label_c"])
        gap = obb_point_gap(xy[:, None, None, :, :], label_c[:, :, :, None, :], parts["label_h"][:, :, :, None, :], o_cos[:, :, None, None], o_sin[:, :, None, None])
        gap = jnp.min(jnp.where(parts["label_m"][..., None], gap, jnp.inf), axis=2)
        ok_sample = valid[:, None, :] & (jnp.arange(S) > 0)[None, None, :]
        return gap, ok_sample, (gap < float(po.body_radius_m)) & ok_sample

    early = None
    if sf is not None:
        # Drop a kept object that fails the view test at its first entry
        early = label_gap()
        inside_o = early[2]
        entered_o = jnp.any(inside_o, axis=-1)
        entry_f = jnp.take_along_axis(frame, jnp.argmax(inside_o, axis=-1), axis=1)
        vis_o = jnp.zeros_like(vis_c[0])
        for c in range(C):
            vis_o = jnp.where((chosen[:R] == c)[..., None], vis_c[c], vis_o)
        f_v, entry_r = frame_v[:R, None, :], entry_f[:R]
        seen_o = jnp.sum(vis_o & (f_v <= entry_r[..., None] - lead_f), axis=-1)
        late = (f_v > entry_r[..., None] - hid_f) & (f_v <= entry_r[..., None])
        out_late = ~jnp.any(vis_o & late, axis=-1)
        if R < n:
            seen_o = jnp.concatenate([seen_o, jnp.zeros((n - R, M), seen_o.dtype)], axis=0)
            out_late = jnp.concatenate([out_late, jnp.zeros((n - R, M), bool)], axis=0)
        fair_o = ~entered_o | (seen_o >= need)
        hidden_o = entered_o & fair_o & out_late
        if sf.long_label:
        # Long return: the first entry with no view of the place in the last return_s
            s_i = np.arange(S)
            cv = jnp.cumsum(vis_o.astype(jnp.int32), axis=-1)
            cv = jnp.concatenate([jnp.zeros_like(cv[..., :1]), cv], axis=-1)
            if ret_f_w is None:
                clear = cv[..., s_i // vs + 1] == cv[..., np.maximum(np.floor_divide(s_i * stride - ret_f, vs * stride) + 1, 0)]
            else:
                lo_i = jnp.maximum(jnp.floor_divide(jnp.asarray(s_i * stride)[None, :] - ret_f_w[:R, None], vs * stride) + 1, 0)
                clear = cv[..., s_i // vs + 1] == jnp.take_along_axis(cv, jnp.broadcast_to(lo_i[:, None, :], cv.shape[:2] + (S,)), axis=-1)
            long_s = entries(inside_o)[:R] & clear
            long_e = jnp.where(jnp.any(long_s, axis=-1), jnp.take_along_axis(frame[:R], jnp.argmax(long_s, axis=-1), axis=1), NEVER)
            if R < n:
                long_e = jnp.concatenate([long_e, jnp.full((n - R, M), NEVER, long_e.dtype)], axis=0)
            long_entry = jnp.where(entered_o & fair_o, long_e, NEVER)
        fair_dropped = jnp.sum(((kept & ~fair_o) | fair_lost).astype(jnp.float32), axis=-1)
        kept = kept & fair_o
    n_parts = jnp.where(kept, parts["parts"], 0)
    used = jnp.cumsum(n_parts, axis=1)
    placed = kept & (used <= int(slots))
    offset = used - n_parts
    slot_of = jnp.where(placed[..., None] & parts["mask"], offset[..., None] + jnp.arange(MAX_PARTS), int(slots))
    world_xy = o_pos[:, :, None, :] + _rotate(o_cos[..., None], o_sin[..., None], parts["centres"][..., :2])
    world = jnp.concatenate([world_xy, parts["centres"][..., 2:]], -1)
    rows = jnp.arange(n)[:, None]
    flat_slot = slot_of.reshape(n, M * MAX_PARTS)
    centres = jnp.broadcast_to(jnp.asarray(PARK_CENTRE, jnp.float32), (n, slots, 3)).at[rows, flat_slot].set(world.reshape(n, -1, 3), mode="drop")
    halves = jnp.full((n, slots, 3), PARK_HALF, jnp.float32).at[rows, flat_slot].set(parts["halves"].reshape(n, -1, 3), mode="drop")
    yaw_s = jnp.zeros((n, slots), jnp.float32).at[rows, flat_slot].set(jnp.repeat(o_yaw, MAX_PARTS, axis=1), mode="drop")
    owner = jnp.full((n, slots), -1, jnp.int32).at[rows, flat_slot].set(jnp.repeat(jnp.broadcast_to(m, (n, M)), MAX_PARTS, axis=1).astype(jnp.int32), mode="drop")
    gap, ok_sample, inside = early if early is not None else label_gap()
    in_path = placed & jnp.any(inside, axis=-1)
    first_in = jnp.argmax(inside, axis=-1)
    near_gap = jnp.where(ok_sample, gap, jnp.inf)
    closest = jnp.argmin(near_gap, axis=-1)
    near = jnp.min(near_gap, axis=-1) < float(po.body_radius_m) + float(cfg.near_m)
    frame_of = lambda i: jnp.take_along_axis(frame, i, axis=1)  # noqa: E731
    approach = jnp.where(in_path, frame_of(first_in), jnp.where(near, frame_of(closest), NEVER))
    approach = jnp.where(placed, approach, -1).astype(jnp.int32)
    stats = jnp.stack([area, density, count.astype(jnp.float32), count_on.astype(jnp.float32), jnp.sum(placed, -1).astype(jnp.float32),
                       jnp.sum(jnp.where(placed, n_parts, 0), -1).astype(jnp.float32), jnp.sum(kept & ~placed, -1).astype(jnp.float32)], -1)
    out = {"centres": centres, "halves": halves, "yaw": yaw_s, "owner": owner, "placed": placed, "in_path": in_path, "approach": approach,
           "family": jnp.where(placed, fam, -1).astype(jnp.int32), "on_anchor": on & placed, "anchor_frame": jnp.where(placed, frame_of(o_idx), -1),
           "stats": stats}
    if sf is not None:
        out.update({"hidden": hidden_o & in_path, "fair_dropped": fair_dropped, "seen_s": jnp.where(in_path, seen_o.astype(jnp.float32) * dt_v, 0.0),
                    "fair_past": jnp.arange(n) >= R})
        if sf.long_label:
            out["long_entry"] = jnp.where(in_path, long_entry, NEVER).astype(jnp.int32)
    return out


def empty(n: int, slots: int, objects: int, fair: bool = False, long: bool = False) -> Dict[str, jax.Array]:
    out = {"centres": jnp.broadcast_to(jnp.asarray(PARK_CENTRE, jnp.float32), (n, slots, 3)), "halves": jnp.full((n, slots, 3), PARK_HALF, jnp.float32),
            "yaw": jnp.zeros((n, slots), jnp.float32), "owner": jnp.full((n, slots), -1, jnp.int32), "placed": jnp.zeros((n, objects), bool),
            "in_path": jnp.zeros((n, objects), bool), "approach": jnp.full((n, objects), -1, jnp.int32), "family": jnp.full((n, objects), -1, jnp.int32),
            "on_anchor": jnp.zeros((n, objects), bool), "anchor_frame": jnp.full((n, objects), -1, jnp.int32),
            "stats": jnp.zeros((n, len(STAT_NAMES)), jnp.float32)}
    if fair:
        out.update({"hidden": jnp.zeros((n, objects), bool), "fair_dropped": jnp.zeros((n,), jnp.float32), "seen_s": jnp.zeros((n, objects), jnp.float32),
                    "fair_past": jnp.zeros((n,), bool)})
    if long:
        out["long_entry"] = jnp.full((n, objects), NEVER, jnp.int32)
    return out


def draw_worlds(po: Any, cfg: RoomConfig, key: jax.Array, path_fn: Any, time: jax.Array, end: jax.Array, mask: jax.Array | None, fps: float,
                slots: int, budget: int | None, view: Any = None) -> Tuple[Dict[str, jax.Array], jax.Array, jax.Array]:
    """Draw the room of the marked environments. Return the room, drawn [N] and the overflow."""
    n = int(time.shape[0])
    fair = getattr(po, "seen_first", None) is not None
    long = fair and bool(getattr(po.seen_first, "long_label", False))
    if mask is None:
        mask = jnp.ones((n,), bool)
    if budget is None or int(budget) >= n:
        xy, frame, valid = path_fn(time, end)
        room = draw(po, cfg, key, xy, frame, valid, fps, slots, view)
        drawn = mask
        overflow = jnp.zeros((), jnp.float32)
        room = jax.tree.map(lambda a, b: jnp.where(drawn.reshape((n,) + (1,) * (a.ndim - 1)), a, b), room, empty(n, slots, int(cfg.objects), fair, long))
        return room, drawn, overflow
    order = jnp.argsort((~mask).astype(jnp.int32), stable=True)
    idx = order[: int(budget)]
    take = mask[idx]
    xy, frame, valid = path_fn(time[idx], end[idx])
    sub = draw(po, cfg, key, xy, frame, valid, fps, slots, view, getattr(getattr(po, "seen_first", None), "view_budget", None))
    base = empty(n, slots, int(cfg.objects), fair, long)
    room = jax.tree.map(lambda full, part: full.at[idx].set(jnp.where(take.reshape((-1,) + (1,) * (part.ndim - 1)), part, full[idx])), base, sub)
    drawn = jnp.zeros((n,), bool).at[idx].set(take)
    overflow = jnp.sum(mask).astype(jnp.float32) - jnp.sum(take).astype(jnp.float32)
    return room, drawn, overflow


def touched_objects(touched_slots: jax.Array, owner: jax.Array, objects: int) -> jax.Array:
    hit = (owner[:, :, None] == jnp.arange(objects)[None, None, :]) & touched_slots[:, :, None]
    return jnp.any(hit, axis=1)


def yaw_quat_wxyz(yaw: jax.Array) -> jax.Array:
    return jnp.stack([jnp.cos(yaw / 2.0), jnp.zeros_like(yaw), jnp.zeros_like(yaw), jnp.sin(yaw / 2.0)], axis=-1)


def yaw_matrix(yaw: jax.Array) -> jax.Array:
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    z, o = jnp.zeros_like(yaw), jnp.ones_like(yaw)
    return jnp.stack([jnp.stack([c, -s, z], -1), jnp.stack([s, c, z], -1), jnp.stack([z, z, o], -1)], -2)


def initial_state(num_envs: int, slots: int, objects: int) -> Dict[str, jax.Array]:
    return {MASK_KEY: jnp.ones((num_envs,), bool), OWNER_KEY: jnp.full((num_envs, slots), -1, jnp.int32), FAMILY_KEY: jnp.full((num_envs, objects), -1, jnp.int32),
            STATS_KEY: jnp.zeros((num_envs, len(STAT_NAMES)), jnp.float32), DRAWN_KEY: jnp.zeros((num_envs,), bool),
            EMA_KEY: jnp.zeros((len(EMA_NAMES),), jnp.float32)}


def reset_state(room: Mapping[str, jax.Array], drawn: jax.Array) -> Dict[str, jax.Array]:
    return {OWNER_KEY: room["owner"], STATS_KEY: room["stats"], DRAWN_KEY: drawn, FAMILY_KEY: room["family"]}


def episode_end(internal_state: Mapping[str, Any], done: jax.Array, episode_length: jax.Array) -> jax.Array:
    from forget_me_not.environments.jax.tracking import path_obstacles as po_module

    finished = done & (episode_length > 0)
    drawn = finished & internal_state[DRAWN_KEY]
    tries = jnp.sum(drawn).astype(jnp.float32)
    every = jnp.sum(finished).astype(jnp.float32)
    st = internal_state[STATS_KEY]
    s = lambda k: jnp.sum(jnp.where(drawn, st[:, STAT_NAMES.index(k)], 0.0))  # noqa: E731
    on = jnp.sum((drawn[:, None] & internal_state[po_module.IN_PATH_KEY] & (internal_state[po_module.APPROACH_KEY] >= 0)).astype(jnp.float32))
    # Name -> (total, denominator, episodes of the EMA step)
    values = {"po_room_area_m2": (s("area_m2"), tries, tries), "po_room_density_drawn": (s("density"), tries, tries),
              "po_room_density": (s("placed"), s("area_m2"), tries), "po_room_objects": (s("placed"), tries, tries),
              "po_room_on_path": (on, tries, tries), "po_room_boxes": (s("boxes"), tries, tries), "po_room_short": (s("short"), tries, tries),
              "po_room_overflow": (jnp.sum((finished & ~internal_state[DRAWN_KEY]).astype(jnp.float32)), every, every)}
    old = internal_state[EMA_KEY]
    out = []
    for k, name in enumerate(EMA_NAMES):
        total, denominator, count = values[name]
        w = jnp.minimum(count / EMA_TRIES, 1.0)
        out.append(jnp.where((count > 0) & (denominator > 0), old[k] * (1.0 - w) + w * total / jnp.maximum(denominator, 1e-6), old[k]))
    return jnp.stack(out)


def log_values(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    ema = internal_state[EMA_KEY]
    return {name: ema[k] for k, name in enumerate(EMA_NAMES)}


def fair_initial_state(num_envs: int, objects: int, long: bool = False) -> Dict[str, jax.Array]:
    out = {HIDDEN_KEY: jnp.zeros((num_envs, objects), bool), FAIR_DROPPED_KEY: jnp.zeros((num_envs,), jnp.float32),
           FAIR_PAST_KEY: jnp.zeros((num_envs,), bool), FAIR_EMA_KEY: jnp.zeros((len(FAIR_EMA_NAMES) + (len(LONG_EMA_NAMES) if long else 0),), jnp.float32)}
    if long:
        out[LONG_KEY] = jnp.full((num_envs, objects), NEVER, jnp.int32)
    return out


def fair_reset_state(room: Mapping[str, jax.Array]) -> Dict[str, jax.Array]:
    out = {HIDDEN_KEY: room["hidden"], FAIR_DROPPED_KEY: room["fair_dropped"], FAIR_PAST_KEY: room["fair_past"]}
    if "long_entry" in room:
        out[LONG_KEY] = room["long_entry"]
    return out


def fair_episode_end(internal_state: Mapping[str, Any], done: jax.Array, episode_length: jax.Array, touched: jax.Array | None = None,
                     met_after: int = 0) -> jax.Array:
    from forget_me_not.environments.jax.tracking import path_obstacles as po_module

    drawn = done & (episode_length > 0) & internal_state[DRAWN_KEY]
    tries = jnp.sum(drawn).astype(jnp.float32)
    hidden = internal_state[HIDDEN_KEY] & (internal_state[po_module.APPROACH_KEY] >= 0) & drawn[:, None]
    met = hidden & internal_state[po_module.MET_KEY]
    f = lambda m: jnp.sum(m.astype(jnp.float32))  # noqa: E731
    values = {"po_fair_dropped": (jnp.sum(jnp.where(drawn, internal_state[FAIR_DROPPED_KEY], 0.0)), tries, tries),
              "po_fair_hidden_on_path": (f(hidden), tries, tries), "po_fair_met_hidden": (f(met), tries, tries),
              "po_fair_avoided_hidden": (f(met & ~internal_state[po_module.TOUCHED_KEY]), f(met), tries),
              "po_fair_past_budget": (f(drawn & internal_state[FAIR_PAST_KEY]), tries, tries)}
    names = FAIR_EMA_NAMES
    if LONG_KEY in internal_state:
        from forget_me_not.environments.jax.tracking import command as command_module

        entry = internal_state[LONG_KEY]
        long = (entry < NEVER) & (internal_state[po_module.APPROACH_KEY] >= 0) & drawn[:, None]
        hit = internal_state[po_module.TOUCHED_KEY] if touched is None else internal_state[po_module.TOUCHED_KEY] | touched
        time = internal_state[command_module.TIME_KEY][:, None]
        met_long = long & ((time >= entry + int(met_after)) | (hit & (time >= entry - int(met_after))))
        values.update({"po_fair_long_on_path": (f(long), tries, tries), "po_fair_met_long": (f(met_long), tries, tries),
                       "po_fair_avoided_long": (f(met_long & ~hit), f(met_long), tries)})
        names = FAIR_EMA_NAMES + LONG_EMA_NAMES
    old = internal_state[FAIR_EMA_KEY]
    out = []
    for k, name in enumerate(names):
        total, denominator, count = values[name]
        w = jnp.minimum(count / EMA_TRIES, 1.0)
        out.append(jnp.where((count > 0) & (denominator > 0), old[k] * (1.0 - w) + w * total / jnp.maximum(denominator, 1e-6), old[k]))
    return jnp.stack(out)


def fair_log_values(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    ema = internal_state[FAIR_EMA_KEY]
    return {name: ema[k] for k, name in enumerate((FAIR_EMA_NAMES + LONG_EMA_NAMES)[: int(ema.shape[0])])}


def family_initial_state() -> Dict[str, jax.Array]:
    return {FAMILY_EMA_KEY: jnp.zeros((len(FAMILY_EMA_NAMES),), jnp.float32)}


def family_episode_end(cfg: RoomConfig, internal_state: Mapping[str, Any], done: jax.Array, episode_length: jax.Array) -> jax.Array:
    from forget_me_not.environments.jax.tracking import path_obstacles as po_module

    drawn = done & (episode_length > 0) & internal_state[DRAWN_KEY]
    tries = jnp.sum(drawn).astype(jnp.float32)
    met = internal_state[po_module.MET_KEY] & (internal_state[po_module.APPROACH_KEY] >= 0) & drawn[:, None]
    hit = met & internal_state[po_module.TOUCHED_KEY]
    fam = internal_state[FAMILY_KEY]
    f = lambda m: jnp.sum(m.astype(jnp.float32))  # noqa: E731
    is_fam = [fam == len(cfg.families) + j for j in range(len(EXTRA_NAMES))]
    values = [(f(met & m), tries) for m in is_fam] + [(f(hit & m), f(met & m)) for m in is_fam]
    old = internal_state[FAMILY_EMA_KEY]
    w = jnp.minimum(tries / EMA_TRIES, 1.0)
    out = [jnp.where((tries > 0) & (den > 0), old[k] * (1.0 - w) + w * total / jnp.maximum(den, 1e-6), old[k]) for k, (total, den) in enumerate(values)]
    return jnp.stack(out)


def family_log_values(internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
    ema = internal_state[FAMILY_EMA_KEY]
    return {name: ema[k] for k, name in enumerate(FAMILY_EMA_NAMES)}


def reference_touches(spheres: Any, body_pos: jax.Array, body_quat: jax.Array, centres: jax.Array, halves: jax.Array, yaw: jax.Array,
                      owner: jax.Array, objects: int) -> jax.Array:
    """Return the objects [N, objects] that the robot's spheres touch at the reference poses."""
    from forget_me_not.environments.jax.tracking import obstacles as obstacles_module

    radius = jnp.asarray(spheres.radius)

    def one(carry, inputs):
        pos, quat = inputs
        balls = obstacles_module.reference_spheres_jnp(spheres, pos, quat)
        dist = box_distance_yaw(balls, centres, halves, yaw)
        hit = jnp.any((dist < radius[None, :, None]) & (owner >= 0)[:, None, :], axis=1)
        return carry | touched_objects(hit, owner, objects), None

    init = jnp.zeros((centres.shape[0], objects), bool)
    out, _ = jax.lax.scan(one, init, (jnp.moveaxis(body_pos, 1, 0), jnp.moveaxis(body_quat, 1, 0)))
    return out


def box_support_faults(c, h, whole: bool = False, tol: float = 1e-3) -> Tuple[int, int]:
    """Return the count of raised boxes of one object and the count of those that lack a support."""
    c, h = np.asarray(c, np.float64), np.asarray(h, np.float64)
    bot, top = c[:, 2] - h[:, 2], c[:, 2] + h[:, 2]
    ok = bot <= tol
    raised = int(np.sum(~ok))
    grid = np.stack(np.meshgrid(np.linspace(-0.999, 0.999, 5), np.linspace(-0.999, 0.999, 5)), -1).reshape(-1, 2)
    for _ in range(len(c)):
        for b in np.nonzero(~ok)[0]:
            near = [k for k in np.nonzero(ok)[0] if np.all(np.abs(c[k] - c[b]) <= h[k] + h[b] + tol)]
            under = [k for k in near if abs(top[k] - bot[b]) <= tol]
            on = bool(under) and all(any(np.all(np.abs(q - c[k, :2]) <= h[k, :2] + tol) for k in under) for q in c[b, :2] + grid * h[b, :2])
            centre = any(np.all(np.abs(c[b, :2] - c[k, :2]) <= h[k, :2] + tol) for k in near)
            sides = any((c[k, a] - c[b, a]) * (c[m, a] - c[b, a]) < 0.0 for a in (0, 1) for k in near for m in near)
            ok[b] = on or (not whole and (centre or sides))
    return raised, int(np.sum(~ok))
