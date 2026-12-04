from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.scipy.special  # noqa: F401
import numpy as np

from forget_me_not.environments.jax import randomization as randomization_module

from forget_me_not.environments.jax.camera_noise_spec import APPEARANCE_GROUPS, D435_DEPTH_NOISE, D435_RGB_NOISE, D435_RGB_NOISE_OOD, DEPLOYMENT, PALETTES, DEPTH_NOISE_PARAM, NOISE_LEVEL_FULL_PARAM, RGB_NOISE_PARAM, DepthNoiseSpec, RgbNoiseSpec, as_dict, specs_from_params

# Random streams of the draws, folded into dr_key
TERM_CAMERA_EPISODE = 1101
TERM_CAMERA_FRAME = 1102


@dataclasses.dataclass(frozen=True)
class CameraGeometry:
    width: int
    height: int
    fovy_deg: float

    @property
    def focal_px(self) -> float:
        return (self.height / 2.0) / math.tan(math.radians(self.fovy_deg) / 2.0)


def _split(keys: jax.Array, count: int) -> jax.Array:
    return jnp.moveaxis(jax.vmap(lambda key: jax.random.split(key, count))(keys), 1, 0)


def _uniform(keys: jax.Array, shape: Tuple[int, ...], low: float = 0.0, high: float = 1.0) -> jax.Array:
    return jax.vmap(lambda key: jax.random.uniform(key, shape, minval=low, maxval=high))(keys)


def _normal(keys: jax.Array, shape: Tuple[int, ...]) -> jax.Array:
    return jax.vmap(lambda key: jax.random.normal(key, shape))(keys)


def _draw(keys: jax.Array, value_range: Tuple[float, float], shape: Tuple[int, ...] = ()) -> jax.Array:
    low, high = value_range
    if low == high:
        return jnp.full((keys.shape[0], *shape), float(low), dtype=jnp.float32)
    return _uniform(keys, shape, float(low), float(high))


def _draw_int(keys: jax.Array, value_range: Tuple[int, int], shape: Tuple[int, ...] = ()) -> jax.Array:
    low, high = value_range
    if low == high:
        return jnp.full((keys.shape[0], *shape), int(low), dtype=jnp.int32)
    return jax.vmap(lambda key: jax.random.randint(key, shape, int(low), int(high) + 1))(keys)


def episode_keys(internal_state: Mapping[str, Any], camera_index: int) -> jax.Array:
    return randomization_module.term_keys(
        internal_state[randomization_module.DR_KEY], TERM_CAMERA_EPISODE + 16 * camera_index,
        internal_state[randomization_module.EPISODE_INDEX_KEY])


def frame_keys(internal_state: Mapping[str, Any], camera_index: int, counter: jax.Array) -> jax.Array:
    episode = internal_state[randomization_module.EPISODE_INDEX_KEY]
    return randomization_module.term_keys(
        internal_state[randomization_module.DR_KEY], TERM_CAMERA_FRAME + 16 * camera_index, episode,
        jnp.broadcast_to(counter, episode.shape).astype(jnp.int32))


def _rotation(axis: int, angle: jax.Array) -> jax.Array:
    c, s = jnp.cos(angle), jnp.sin(angle)
    one, zero = jnp.ones_like(angle), jnp.zeros_like(angle)
    if axis == 0:
        rows = ((one, zero, zero), (zero, c, -s), (zero, s, c))
    elif axis == 1:
        rows = ((c, zero, s), (zero, one, zero), (-s, zero, c))
    else:
        rows = ((c, -s, zero), (s, c, zero), (zero, zero, one))
    return jnp.stack([jnp.stack(row, axis=-1) for row in rows], axis=-2)


def turned_rotation(rotation: jax.Array, now: jax.Array, pitch_rad: float) -> jax.Array:
    """Return rotation turned by pitch_rad about the camera x axis where now is True."""
    turned = _matmul3(rotation, _rotation(0, jnp.full(now.shape, float(pitch_rad), dtype=rotation.dtype)))
    return jnp.where(now[:, None, None], turned, rotation)


def _matmul3(a: jax.Array, b: jax.Array) -> jax.Array:
    """Return a @ b for [..., 3, 3] stacks. Written out to avoid XLA's TF32 matmul on a GPU."""
    return jnp.stack([jnp.stack([a[..., i, 0] * b[..., 0, j] + a[..., i, 1] * b[..., 1, j] + a[..., i, 2] * b[..., 2, j]
                                 for j in range(3)], axis=-1) for i in range(3)], axis=-2)


def _matvec3(a: jax.Array, v: jax.Array) -> jax.Array:
    return jnp.stack([a[..., i, 0] * v[..., 0] + a[..., i, 1] * v[..., 1] + a[..., i, 2] * v[..., 2] for i in range(3)], axis=-1)


# Per-episode depth fields in internal_state
DEPTH_EPISODE_FIELDS = ("rotation", "intrinsics", "offset", "k", "correlated", "bias", "hole", "blob", "shadow", "fly",
                        "latency", "drop")
ROBOT_HOLE_FIELD, LEFT_BAND_FIELD = "robot_hole", "left_band"
ROBOT_HOLE_STREAM, LEFT_BAND_STREAM = 23, 29
EDGE_BLUR_FIELD, RANGE_BIAS_FIELD = "edge_blur", "range_bias"
EDGE_BLUR_STREAM, RANGE_BIAS_STREAM, RANGE_BIAS_NOISE_STREAM = 31, 37, 41
MATERIAL_HOLE_FIELD, MATERIAL_HOLE_STREAM = "material_hole", 43
FAR_EDGE_FIELD, FAR_EDGE_STREAM = "far_edge", 47
FAR_EDGE_CREASE_M = 0.005  # depth step that marks a near edge
NOISE_SCALE_FIELD = "noise_scale"
LEVEL_KEY = "difficulty"
LEVEL_SCALED_FIELDS = ("k", "correlated", "bias", "hole", "blob", "shadow", "fly")
EDGE_BLUR_MAX_PX = 2.0
RANGE_BIAS_START_M, RANGE_BIAS_FULL_M = 1.0, 2.0
RANGE_BIAS_SLANT = 0.15  # band slant, rows per column
# Thin occluders close to the camera, such as cables
OCCLUDER_FIELD, OCCLUDER_START_FIELD, OCCLUDER_STREAM = "occluder", "occluder_start", 53
(OCC_ON, OCC_ACTIVE, OCC_ENTRY_C, OCC_ENTRY_R, OCC_END_C, OCC_END_R, OCC_WIDTH, OCC_HALO, OCC_SIDE, OCC_DEPTH, OCC_BEND,
 OCC_SWAY_W, OCC_SWAY_PHASE, OCC_SWAY_PX, OCC_SWING_W, OCC_SWING_PHASE, OCC_SWING_RAD, OCC_FADE_W, OCC_FADE_PHASE, OCC_FADE_LEVEL,
 OCC_CORE_HOLE, OCC_BLOB_PX, OCC_SEED, OCC_HALO_OTHER) = range(24)
OCCLUDER_COLUMNS = 24
OCCLUDER_FADE_RAMP = 0.6
OCCLUDER_RAGGED_CELL_PX = 2.5
OCCLUDER_HOLE_CELL_PX = 1.5
OCCLUDER_NOISE_RATE_HZ = 0.6
# View blocker of the lower image, training only
BLOCKER_FIELD, BLOCKER_END_FIELD, BLOCKER_STREAM = "blocker", "blocker_end", 59
MIN_Z_FIELD, MIN_Z_STREAM = "min_z", 61
LATENCY_STEPS_FIELD, LATENCY_STEPS_STREAM = "latency_steps", 67
BOX_NOHIT_FIELD, BOX_NOHIT_STREAM = "box_nohit", 97
# Share of the masked box pixels that read valid at the minimum range
BOX_VALID_FIELD, BOX_VALID_STREAM = "box_valid", 101
BOX_VALID_SEED_FIELD, BOX_VALID_SEED_STREAM = "box_valid_seed", 103
BOX_VALID_GRID = (6, 10)


ROBOT_DROP_FIELD, EDGE_SNAP_FIELD, FATTEN_FIELD = "robot_drop", "edge_snap", "fatten"
ROBOT_DROP_STREAM, EDGE_SNAP_STREAM, FATTEN_STREAM = 71, 73, 79
ROBOT_DROP_FRAME_STREAM = 1201
FATTEN_SEED_FIELD, FATTEN_SEED_STREAM = "fatten_seed", 89
ROBOT_DROP_CELL_PX = 3
EDGE_SNAP_RADIUS_PX = 4


def robot_drop_on(spec: Optional[DepthNoiseSpec]) -> bool:
    return spec is not None and spec.robot_drop_prob[1] > 0.0


def edge_snap_on(spec: Optional[DepthNoiseSpec]) -> bool:
    return spec is not None and spec.edge_snap_ratio[1] > 0.0


def fatten_on(spec: Optional[DepthNoiseSpec]) -> bool:
    return spec is not None and spec.fatten_prob[1] > 0.0


def min_z_on(spec: DepthNoiseSpec) -> bool:
    return spec.min_z_range[1] > 0.0


def latency_steps_on(spec: Optional[DepthNoiseSpec]) -> bool:
    return spec is not None and spec.latency_in_steps
(BLK_ACTIVE, BLK_ON, BLK_ROWS, BLK_COL0, BLK_COLS, BLK_DEPTH, BLK_LENGTH_S) = range(7)
BLOCKER_COLUMNS = 7


def edge_blur_on(spec: DepthNoiseSpec) -> bool:
    return spec.edge_blur_px_per_m[1] > 0.0


def range_bias_on(spec: DepthNoiseSpec) -> bool:
    return spec.range_bias_frac != (0.0, 0.0) or spec.range_bias_wave[1] > 0.0


def far_edge_on(spec: DepthNoiseSpec) -> bool:
    return spec.far_edge_prob > 0.0 and spec.far_edge_band_m[1] > 0.0


def occluder_on(spec: DepthNoiseSpec) -> bool:
    return spec.occluder_prob > 0.0


def blocker_on(spec: Optional[DepthNoiseSpec]) -> bool:
    return spec is not None and spec.blocker_prob > 0.0


def blind_on(spec: Optional[DepthNoiseSpec]) -> bool:
    return spec is not None and spec.blind_prob > 0.0


BLIND_ON_KEY = "bs_on"  # [N] bool, set by blind_stretch


def evaluation_depth_spec(spec: Optional[DepthNoiseSpec]) -> Optional[DepthNoiseSpec]:
    """Return the depth model for evaluation, the training model without its training-only parts."""
    if blocker_on(spec):
        spec = dataclasses.replace(spec, blocker_prob=0.0)
    if blind_on(spec):
        spec = dataclasses.replace(spec, blind_prob=0.0, blind_far_m=None)
    return stall_off(spec)


def depth_episode_fields(spec: DepthNoiseSpec) -> Tuple[str, ...]:
    fields = DEPTH_EPISODE_FIELDS
    if spec.shadow_rule == "threshold":
        fields = fields + ("shadow_threshold",)
    if spec.robot_hole_m[1] > 0.0:
        fields = fields + (ROBOT_HOLE_FIELD,)
    if spec.left_band:
        fields = fields + (LEFT_BAND_FIELD,)
    if edge_blur_on(spec):
        fields = fields + (EDGE_BLUR_FIELD,)
    if range_bias_on(spec):
        fields = fields + (RANGE_BIAS_FIELD,)
    if spec.material_hole_prob:
        fields = fields + (MATERIAL_HOLE_FIELD,)
    if far_edge_on(spec):
        fields = fields + (FAR_EDGE_FIELD,)
    if occluder_on(spec):
        fields = fields + (OCCLUDER_FIELD, OCCLUDER_START_FIELD)
    if blocker_on(spec):
        fields = fields + (BLOCKER_FIELD, BLOCKER_END_FIELD)
    if min_z_on(spec):
        fields = fields + (MIN_Z_FIELD,)
    if latency_steps_on(spec):
        fields = fields + (LATENCY_STEPS_FIELD,)
    for on, name in ((robot_drop_on, ROBOT_DROP_FIELD), (edge_snap_on, EDGE_SNAP_FIELD), (fatten_on, FATTEN_FIELD)):
        if on(spec):
            fields = fields + (name,)
    if fatten_on(spec):
        fields = fields + (FATTEN_SEED_FIELD,)
    return fields + stall_fields(spec)
CAMERA_EPISODE_FIELDS = ("exposure", "white_balance", "gamma", "saturation", "hue", "contrast", "brightness", "blur", "shift", "noise_std")
APPEARANCE_EPISODE_FIELDS = {
    "uniform": ("slot_rgb", "light", "ambient", "diffuse"),
    "materials": ("slot_rgb", "light", "light_rgb", "ambient_rgb", "texture_amplitude", "texture_cell", "texture_offset"),
}


def rgb_episode_fields(spec: RgbNoiseSpec) -> Tuple[str, ...]:
    return APPEARANCE_EPISODE_FIELDS[spec.appearance] + CAMERA_EPISODE_FIELDS


HOLE_FREE_STREAM = 17
# Training iteration that a noise schedule reads, written by the rollout
TRAIN_ITERATION_KEY = "camera_noise_train_iteration"
QUIET_STREAM = 19


def draw_depth_episode(spec: DepthNoiseSpec, geometry: CameraGeometry, keys: jax.Array) -> Dict[str, jax.Array]:
    k = _split(keys, 16)
    deg = math.pi / 180.0
    pitch, yaw, roll = (_draw(k[i], getattr(spec, name)) * deg for i, name in enumerate(("pitch_deg", "yaw_deg", "roll_deg")))
    rotation = _matmul3(_matmul3(_rotation(1, yaw), _rotation(0, pitch)), _rotation(2, roll))
    scale = _draw(k[3], spec.focal_scale)
    principal = _draw(k[4], spec.principal_px, (2,)) / geometry.focal_px  # normalised image units
    zero, one = jnp.zeros_like(scale), jnp.ones_like(scale)
    # Map each ray of the nominal pinhole to the ray of the true pinhole (z < 0 looks out)
    intrinsics = jnp.stack([jnp.stack([one / scale, zero, principal[:, 0] / scale], -1),
                            jnp.stack([zero, one / scale, -principal[:, 1] / scale], -1),
                            jnp.stack([zero, zero, one], -1)], axis=-2)
    out = {
        "rotation": rotation,
        "intrinsics": intrinsics,
        "offset": _draw(k[5], spec.offset_m, (3,)),
        "k": _draw(k[6], spec.k),
        "correlated": _draw(k[7], spec.correlated),
        "bias": _draw(k[8], spec.bias_px),
        "hole": _draw(k[9], spec.hole_prob),
        "blob": _draw(k[10], spec.blob_prob),
        "shadow": _draw(k[11], spec.shadow_scale),
        "fly": _draw(k[12], spec.fly_prob),
        "latency": _draw_int(k[13], spec.latency_frames),
        "drop": _draw(k[14], spec.drop_prob),
        **({"shadow_threshold": _draw(k[15], spec.shadow_threshold)} if spec.shadow_rule == "threshold" else {}),
    }
    if spec.robot_hole_m[1] > 0.0:
        out[ROBOT_HOLE_FIELD] = _draw(jax.vmap(lambda key: jax.random.fold_in(key, ROBOT_HOLE_STREAM))(keys), spec.robot_hole_m)
    if spec.left_band:
        out[LEFT_BAND_FIELD] = _draw(jax.vmap(lambda key: jax.random.fold_in(key, LEFT_BAND_STREAM))(keys), spec.left_band_px)
    if edge_blur_on(spec):
        out[EDGE_BLUR_FIELD] = _draw(jax.vmap(lambda key: jax.random.fold_in(key, EDGE_BLUR_STREAM))(keys), spec.edge_blur_px_per_m)
    if range_bias_on(spec):
        # [N, 5] mean share, band amplitude (1/m), wavelength (rows), slant, phase (rad)
        b = _split(jax.vmap(lambda key: jax.random.fold_in(key, RANGE_BIAS_STREAM))(keys), 5)
        out[RANGE_BIAS_FIELD] = jnp.stack([
            _draw(b[0], spec.range_bias_frac), _draw(b[1], spec.range_bias_wave), _draw(b[2], spec.range_bias_wavelength_px),
            _draw(b[3], (-RANGE_BIAS_SLANT, RANGE_BIAS_SLANT)), _draw(b[4], (0.0, 2.0 * math.pi))], axis=-1)
    if spec.material_hole_prob:
        from forget_me_not.environments.jax.camera_noise_spec import MATERIAL_GROUPS

        m = _split(jax.vmap(lambda key: jax.random.fold_in(key, MATERIAL_HOLE_STREAM))(keys), len(spec.material_hole_prob))
        rates = [jnp.zeros(keys.shape[:1])] * len(MATERIAL_GROUPS)
        for i, (group, low, high) in enumerate(spec.material_hole_prob):
            rates[MATERIAL_GROUPS.index(group)] = _draw(m[i], (low, high))
        out[MATERIAL_HOLE_FIELD] = jnp.stack(rates, axis=-1)
    if far_edge_on(spec):
        # [N, 2] band (m, 0 = off) and jump threshold (m)
        f = _split(jax.vmap(lambda key: jax.random.fold_in(key, FAR_EDGE_STREAM))(keys), 3)
        has = _uniform(f[0], ()) < spec.far_edge_prob
        out[FAR_EDGE_FIELD] = jnp.stack([jnp.where(has, _draw(f[1], spec.far_edge_band_m), 0.0), _draw(f[2], spec.far_edge_jump_m)], axis=-1)
    if occluder_on(spec):
        out[OCCLUDER_FIELD] = draw_occluders(spec, geometry, jax.vmap(lambda key: jax.random.fold_in(key, OCCLUDER_STREAM))(keys))
        out[OCCLUDER_START_FIELD] = jnp.zeros(keys.shape[:1], jnp.int32)
    if blocker_on(spec):
        out[BLOCKER_FIELD] = draw_blocker(spec, geometry, jax.vmap(lambda key: jax.random.fold_in(key, BLOCKER_STREAM))(keys))
        out[BLOCKER_END_FIELD] = jnp.zeros(keys.shape[:1], jnp.int32)
    if min_z_on(spec):
        out[MIN_Z_FIELD] = _draw(jax.vmap(lambda key: jax.random.fold_in(key, MIN_Z_STREAM))(keys), spec.min_z_range)
    if latency_steps_on(spec):
        out[LATENCY_STEPS_FIELD] = _draw_int(jax.vmap(lambda key: jax.random.fold_in(key, LATENCY_STEPS_STREAM))(keys),
                                             spec.latency_steps).astype(jnp.int32)
    for on, name, stream, value_range in ((robot_drop_on, ROBOT_DROP_FIELD, ROBOT_DROP_STREAM, spec.robot_drop_prob),
                                          (edge_snap_on, EDGE_SNAP_FIELD, EDGE_SNAP_STREAM, spec.edge_snap_ratio),
                                          (fatten_on, FATTEN_FIELD, FATTEN_STREAM, spec.fatten_prob)):
        if on(spec):
            out[name] = _draw(jax.vmap(lambda key, stream=stream: jax.random.fold_in(key, stream))(keys), value_range)
    if fatten_on(spec):
        out[FATTEN_SEED_FIELD] = _fold(keys, FATTEN_SEED_STREAM)
    if spec.hole_free_prob > 0.0:
        free = _uniform(jax.vmap(lambda key: jax.random.fold_in(key, HOLE_FREE_STREAM))(keys), ()) < spec.hole_free_prob
        for name in ("hole", "blob", "shadow"):
            out[name] = jnp.where(free, 0.0, out[name])
        if MATERIAL_HOLE_FIELD in out:
            out[MATERIAL_HOLE_FIELD] = jnp.where(free[:, None], 0.0, out[MATERIAL_HOLE_FIELD])
        if ROBOT_DROP_FIELD in out:
            out[ROBOT_DROP_FIELD] = jnp.where(free, 0.0, out[ROBOT_DROP_FIELD])
    return draw_stall(spec, keys, out)


def draw_occluders(spec: DepthNoiseSpec, geometry: CameraGeometry, keys: jax.Array) -> jax.Array:
    """Draw the occluder strands of one episode in policy pixels. Shape [N, S, OCCLUDER_COLUMNS]."""
    num, strands = keys.shape[0], int(spec.occluder_count[1])
    width, height = float(geometry.width), float(geometry.height)
    k = _split(keys, 28)
    shape = (strands,)
    # OCC_ON holds u / p, a strand is on below 1
    on = jnp.broadcast_to((_uniform(k[0], ()) / spec.occluder_prob)[:, None], (num, strands))
    count = _draw_int(k[1], spec.occluder_count)
    active = (jnp.arange(strands)[None, :] < count[:, None]).astype(jnp.float32)
    edge = _uniform(k[2], shape)
    side_right = _uniform(k[3], shape) < 0.5
    top = edge < spec.occluder_top_share
    along_top, along_side = _uniform(k[4], shape, 0.0, width), _uniform(k[5], shape, 0.0, 0.6 * height)
    entry_c = jnp.where(top, along_top, jnp.where(side_right, width + 1.0, -1.0))
    entry_r = jnp.where(top, -1.0, along_side)
    end_c = _uniform(k[6], shape, -0.2 * width, 1.2 * width)
    end_r = _uniform(k[7], shape, 0.5 * height, 1.5 * height)
    # Halo side, +1 is the image left for a strand that runs down
    d_c, d_r = end_c - entry_c, end_r - entry_r
    left_sign = jnp.where(-d_r <= 0.0, -1.0, 1.0)
    side = jnp.where(_uniform(k[8], shape) < spec.occluder_left_share, left_sign, -left_sign)

    def omega(key):
        return 2.0 * math.pi / _draw(key, spec.occluder_period_s, shape)

    fades = _uniform(k[9], shape) < spec.occluder_fade_prob
    fade_level = jnp.where(fades, _uniform(k[10], shape, -0.6, 0.6), -1.0 - 2.0 * OCCLUDER_FADE_RAMP)
    blob = jnp.where(_uniform(k[11], shape) < spec.occluder_blob_prob, _draw(k[12], spec.occluder_blob_px, shape), 0.0)
    columns = [
        on, active, entry_c, entry_r, end_c, end_r,
        _draw(k[13], spec.occluder_width_px, shape), _draw(k[14], spec.occluder_halo_px, shape), side,
        _draw(k[15], spec.occluder_depth_m, shape), _uniform(k[16], shape, -1.0, 1.0) * spec.occluder_bend_px,
        omega(k[17]), _uniform(k[18], shape, 0.0, 2.0 * math.pi), _uniform(k[19], shape, 0.0, spec.occluder_sway_px),
        omega(k[20]), _uniform(k[21], shape, 0.0, 2.0 * math.pi), _uniform(k[22], shape, 0.0, spec.occluder_swing_deg * math.pi / 180.0),
        omega(k[23]), _uniform(k[24], shape, 0.0, 2.0 * math.pi), fade_level,
        _draw(k[25], spec.occluder_core_hole, shape), blob, _uniform(k[26], shape, 0.0, 512.0),
        _uniform(k[27], shape, 0.0, spec.occluder_halo_other),
    ]
    return jnp.stack([jnp.broadcast_to(c, (num, strands)).astype(jnp.float32) for c in columns], axis=-1)


def occluder_frame(spec: DepthNoiseSpec, shape: Tuple[int, int], strands: jax.Array, time_s: jax.Array
                   ) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return the core mask, the halo mask and the near depth (m) of the strands at time_s [N]."""
    height, width = shape
    p = lambda i: strands[..., i][..., None, None]
    t = time_s.astype(jnp.float32)[:, None, None, None]
    rows = jnp.arange(height, dtype=jnp.float32)[:, None] + 0.5
    cols = jnp.arange(width, dtype=jnp.float32)[None, :] + 0.5
    swing = p(OCC_SWING_RAD) * jnp.sin(p(OCC_SWING_W) * t + p(OCC_SWING_PHASE))
    v_c, v_r = p(OCC_END_C) - p(OCC_ENTRY_C), p(OCC_END_R) - p(OCC_ENTRY_R)
    length = jnp.maximum(jnp.sqrt(v_c * v_c + v_r * v_r), 1.0)
    cos, sin = jnp.cos(swing), jnp.sin(swing)
    d_c, d_r = (cos * v_c - sin * v_r) / length, (sin * v_c + cos * v_r) / length
    n_c, n_r = -d_r, d_c
    sway = p(OCC_SWAY_PX) * jnp.sin(p(OCC_SWAY_W) * t + p(OCC_SWAY_PHASE))
    e_c, e_r = p(OCC_ENTRY_C) + sway * n_c, p(OCC_ENTRY_R) + sway * n_r
    shown = jnp.clip((jnp.sin(p(OCC_FADE_W) * t + p(OCC_FADE_PHASE)) - p(OCC_FADE_LEVEL)) / OCCLUDER_FADE_RAMP, 0.0, 1.0)
    q_c, q_r = cols - e_c, rows - e_r
    along = q_c * d_c + q_r * d_r
    u = jnp.clip(along / length, 0.0, 1.0)
    across = q_c * n_c + q_r * n_r - 4.0 * p(OCC_BEND) * u * (1.0 - u)  # distance to the bent centre line
    slow = OCCLUDER_NOISE_RATE_HZ * t + p(OCC_SEED)
    zeros = jnp.zeros_like(along)

    def noise(a, b, c):
        return 2.0 * value_noise(jnp.stack([a + zeros, b + zeros, c + zeros], axis=-1)) - 1.0

    rag_core = spec.occluder_ragged_px * noise(along / OCCLUDER_RAGGED_CELL_PX, p(OCC_SEED), slow)
    rag_halo = spec.occluder_ragged_px * noise(along / OCCLUDER_RAGGED_CELL_PX, p(OCC_SEED) + 17.0, slow)
    half = jnp.maximum(0.5 * p(OCC_WIDTH) + rag_core, 0.35)
    halo_width = jnp.maximum(p(OCC_HALO) + rag_halo, 0.0) * jnp.where(p(OCC_SIDE) * across > 0.0, 1.0, p(OCC_HALO_OTHER))
    halo_out = half + halo_width
    live = (p(OCC_ON) < 1.0) & (p(OCC_ACTIVE) > 0.5) & (along <= shown * length) & (shown > 0.0)
    core = live & (jnp.abs(across) <= half)
    halo = live & ~core & (jnp.abs(across) <= halo_out)
    # Blob near the entry, such as a knot or a buckle
    radius = p(OCC_BLOB_PX)
    b_c, b_r = e_c + d_c * (radius + 1.0), e_r + d_r * (radius + 1.0)
    r_c, r_r = cols - b_c, rows - b_r
    dist = jnp.sqrt(r_c * r_c + r_r * r_r)
    blob_live = (p(OCC_ON) < 1.0) & (p(OCC_ACTIVE) > 0.5) & (radius > 0.0) & (shown > 0.0)
    blob_core = blob_live & (dist <= radius + 0.5 * rag_core)
    blob_halo = (blob_live & ~blob_core & (p(OCC_SIDE) * (r_c * n_c + r_r * n_r) > 0.0)
                 & (dist <= radius + jnp.maximum(p(OCC_HALO) + rag_halo, 0.0)))
    core, halo = core | blob_core, (halo | blob_halo) & ~(core | blob_core)
    patch = 0.5 * (noise(along / OCCLUDER_HOLE_CELL_PX, across / OCCLUDER_HOLE_CELL_PX, slow + 101.0) + 1.0)
    core_hole = core & (patch < p(OCC_CORE_HOLE))
    near = jnp.min(jnp.where(core & ~core_hole, p(OCC_DEPTH), jnp.inf), axis=1)
    any_core = jnp.isfinite(near)
    # The returning core of a strand wins over the halo or hole of another
    no_return = jnp.any(halo | core_hole, axis=1) & ~any_core
    return any_core, no_return, near


def blocker_window(spec: DepthNoiseSpec, geometry: CameraGeometry, keys: jax.Array, on: jax.Array) -> jax.Array:
    height, width = float(geometry.height), float(geometry.width)
    k = _split(keys, 6)
    rows = jnp.clip(jnp.round(_draw(k[0], spec.blocker_height) * height), 1.0, height)
    cols = jnp.clip(jnp.round(_draw(k[1], spec.blocker_width) * width), 0.0, width)
    cols = jnp.minimum(cols, jnp.floor(spec.blocker_max_share * height * width / rows + 1.0e-4))
    col0 = jnp.minimum(jnp.floor(_uniform(k[2], ()) * (width - cols + 1.0)), width - cols)
    length = jnp.where(on, _draw(k[4], spec.blocker_on_s), _draw(k[5], spec.blocker_off_s))
    return jnp.stack([rows, col0, cols, _draw(k[3], spec.blocker_depth_m), length], axis=-1).astype(jnp.float32)


def draw_blocker(spec: DepthNoiseSpec, geometry: CameraGeometry, keys: jax.Array) -> jax.Array:
    k = _split(keys, 3)
    active = _uniform(k[0], ()) < spec.blocker_prob
    on = _uniform(k[1], ()) < 0.5
    flags = jnp.stack([active, on], axis=-1).astype(jnp.float32)
    return jnp.concatenate([flags, blocker_window(spec, geometry, k[2], on)], axis=-1)


def window_steps(length_s: jax.Array, step_dt: float) -> jax.Array:
    return jnp.maximum(jnp.round(length_s / float(step_dt)), 1.0).astype(jnp.int32)


def advance_blocker(spec: DepthNoiseSpec, geometry: CameraGeometry, blocker: jax.Array, end: jax.Array, fresh: jax.Array,
                    counter: jax.Array, keys: jax.Array, step_dt: float) -> Tuple[jax.Array, jax.Array]:
    """Start or switch the windows of the view blocker at this render. Returns blocker, end."""
    now = jnp.asarray(counter, jnp.int32)
    end = jnp.where(fresh, now + window_steps(blocker[:, BLK_LENGTH_S], step_dt), end)
    switch = ~fresh & (now >= end)
    on_next = blocker[:, BLK_ON] < 0.5
    window = blocker_window(spec, geometry, keys, on_next)
    following = jnp.concatenate([blocker[:, BLK_ACTIVE:BLK_ACTIVE + 1], on_next[:, None].astype(jnp.float32), window], axis=-1)
    return (jnp.where(switch[:, None], following, blocker),
            jnp.where(switch, now + window_steps(window[:, BLK_LENGTH_S - BLK_ROWS], step_dt), end))


def blocker_mask(shape: Tuple[int, int], blocker: jax.Array) -> jax.Array:
    height, width = shape
    rows = jnp.arange(height, dtype=jnp.float32)[None, :, None]
    cols = jnp.arange(width, dtype=jnp.float32)[None, None, :]
    b = lambda i: blocker[:, i][:, None, None]  # noqa: E731
    shown = (b(BLK_ACTIVE) > 0.5) & (b(BLK_ON) > 0.5)
    return shown & (rows >= float(height) - b(BLK_ROWS)) & (cols >= b(BLK_COL0)) & (cols < b(BLK_COL0) + b(BLK_COLS))


def apply_blocker(z: jax.Array, blocker: jax.Array, robot: Optional[jax.Array] = None, material: Optional[jax.Array] = None
                  ) -> Tuple[jax.Array, Optional[jax.Array], Optional[jax.Array]]:
    covered = blocker_mask(z.shape[1:], blocker) & (blocker[:, BLK_DEPTH][:, None, None] < z)
    out = jnp.where(covered, blocker[:, BLK_DEPTH][:, None, None].astype(z.dtype), z)
    if robot is not None:
        robot = robot & ~covered
    if material is not None:
        from forget_me_not.environments.jax.camera_noise_spec import MATERIAL_GROUPS

        material = jnp.where(covered, MATERIAL_GROUPS.index("other"), material).astype(material.dtype)
    return out, robot, material


def scale_depth_episode(params: Mapping[str, jax.Array], scale: jax.Array) -> Dict[str, jax.Array]:
    """Scale the image artefacts of the depth parameters of an episode by scale [N] in [0, 1]."""
    out = dict(params)
    s = scale.astype(jnp.float32)
    for name in LEVEL_SCALED_FIELDS:
        if name in out:
            out[name] = out[name] * s.astype(out[name].dtype)
    if EDGE_BLUR_FIELD in out:
        out[EDGE_BLUR_FIELD] = out[EDGE_BLUR_FIELD] * s
    for name in (ROBOT_DROP_FIELD, EDGE_SNAP_FIELD, FATTEN_FIELD):
        if name in out:
            out[name] = out[name] * s
    if RANGE_BIAS_FIELD in out:
        out[RANGE_BIAS_FIELD] = out[RANGE_BIAS_FIELD] * jnp.stack([s, s] + [jnp.ones_like(s)] * 3, axis=-1)
    if MATERIAL_HOLE_FIELD in out:
        out[MATERIAL_HOLE_FIELD] = out[MATERIAL_HOLE_FIELD] * s[:, None]
    if FAR_EDGE_FIELD in out:
        out[FAR_EDGE_FIELD] = out[FAR_EDGE_FIELD] * jnp.stack([s, jnp.ones_like(s)], axis=-1)
    if OCCLUDER_FIELD in out:
        on = out[OCCLUDER_FIELD][..., OCC_ON] / jnp.maximum(s, 1.0e-6)[:, None]
        out[OCCLUDER_FIELD] = out[OCCLUDER_FIELD].at[..., OCC_ON].set(on)
    return out


def level_scale(internal_state: Mapping[str, Any], level_full: float) -> jax.Array:
    if LEVEL_KEY not in internal_state:
        raise ValueError(f"camera_depth {NOISE_LEVEL_FULL_PARAM}: this environment keeps no per-world course level ('{LEVEL_KEY}')")
    return jnp.clip(internal_state[LEVEL_KEY].astype(jnp.float32) / float(level_full), 0.0, 1.0)



def hsv_to_rgb(hsv: jax.Array) -> jax.Array:
    """Convert HSV [..., 3] with hue in turns to RGB, all in [0, 1]."""
    h, s_, v = hsv[..., 0], jnp.clip(hsv[..., 1], 0.0, 1.0), jnp.clip(hsv[..., 2], 0.0, 1.0)
    h6 = (h - jnp.floor(h)) * 6.0

    def channel(n):
        k = jnp.mod(n + h6, 6.0)
        return v - v * s_ * jnp.clip(jnp.minimum(k, 4.0 - k), 0.0, 1.0)

    return jnp.stack([channel(5.0), channel(3.0), channel(1.0)], axis=-1)


def temperature_rgb(kelvin: jax.Array) -> jax.Array:
    t = kelvin / 100.0
    red = jnp.where(t <= 66.0, 255.0, 329.698727446 * jnp.maximum(t - 60.0, 1e-3) ** -0.1332047592)
    green = jnp.where(t <= 66.0, 99.4708025861 * jnp.log(t) - 161.1195681661, 288.1221695283 * jnp.maximum(t - 60.0, 1e-3) ** -0.0755148492)
    blue = jnp.where(t >= 66.0, 255.0, jnp.where(t <= 19.0, 0.0, 138.5177312231 * jnp.log(jnp.maximum(t - 10.0, 1e-3)) - 305.0447927307))
    rgb = jnp.clip(jnp.stack([red, green, blue], axis=-1), 0.0, 255.0) / 255.0
    return rgb / (0.299 * rgb[..., 0:1] + 0.587 * rgb[..., 1:2] + 0.114 * rgb[..., 2:3])


def _palette_table(palette: str) -> Tuple[np.ndarray, np.ndarray]:
    entries = [PALETTES[palette][group] for group in APPEARANCE_GROUPS]
    width = max(len(e) for e in entries)
    table = np.array([[list(e[i % len(e)]) for i in range(width)] for e in entries], dtype=np.float32)
    return table, np.array([len(e) for e in entries], dtype=np.int32)


ROBOT_GROUP = APPEARANCE_GROUPS.index("robot")
BACKGROUND_GROUP = APPEARANCE_GROUPS.index("background")


def _camera_params(spec: RgbNoiseSpec, k: jax.Array) -> Dict[str, jax.Array]:
    return {
        "exposure": _draw(k[0], spec.exposure),
        "white_balance": _draw(k[1], spec.white_balance, (3,)),
        "gamma": _draw(k[2], spec.gamma),
        "saturation": _draw(k[3], spec.saturation),
        "hue": _draw(k[4], spec.hue),
        "contrast": _draw(k[5], spec.contrast),
        "brightness": _draw(k[6], spec.brightness),
        "blur": _draw(k[7], spec.blur_px),
        "shift": jnp.stack([_draw_int(k[8], spec.shift_x_px), _draw_int(k[9], spec.shift_y_px)], -1),
        "noise_std": _draw(k[10], spec.noise_std),
    }


def draw_rgb_episode(spec: RgbNoiseSpec, base_rgb: np.ndarray, keys: jax.Array,
                     slot_group: Optional[np.ndarray] = None) -> Dict[str, jax.Array]:
    k = _split(keys, 32)
    num_envs, slots = keys.shape[0], base_rgb.shape[0]
    deg = math.pi / 180.0
    elevation, azimuth = _draw(k[0], spec.light_elevation_deg) * deg, _draw(k[1], spec.light_azimuth_deg) * deg
    light = jnp.stack([jnp.cos(elevation) * jnp.cos(azimuth), jnp.cos(elevation) * jnp.sin(azimuth), jnp.sin(elevation)], -1)
    out = {"light": light, **_camera_params(spec, k[20:])}
    if spec.appearance == "uniform":
        mix = _draw(k[2], spec.colour_mix)[:, None, None]
        out.update(slot_rgb=(1.0 - mix) * jnp.asarray(base_rgb, jnp.float32)[None] + mix * _uniform(k[3], (slots, 3)),
                   ambient=_draw(k[4], spec.ambient), diffuse=_draw(k[5], spec.diffuse))
        return out
    if slot_group is None:
        raise ValueError("the materials appearance needs every slot's group (slot_groups)")
    groups = len(APPEARANCE_GROUPS)
    table, counts = _palette_table(spec.palette)
    choice = jnp.minimum((_uniform(k[2], (groups,)) * counts[None]).astype(jnp.int32), counts[None] - 1)
    ranges = jnp.take_along_axis(jnp.asarray(table)[None], choice[:, :, None, None], axis=2)[:, :, 0]
    u = _uniform(k[3], (groups, 3))
    group_hsv = ranges[..., 0::2] + u * (ranges[..., 1::2] - ranges[..., 0::2])
    group_index = jnp.asarray(slot_group, jnp.int32)
    slot_hsv = jnp.take(group_hsv, group_index, axis=1)
    variation = jnp.stack([_draw(k[4], spec.instance_hue, (slots,)), _draw(k[5], spec.instance_saturation, (slots,)),
                           _draw(k[6], spec.instance_value, (slots,))], axis=-1)
    slot_hsv = jnp.stack([slot_hsv[..., 0] + variation[..., 0], slot_hsv[..., 1] * variation[..., 1], slot_hsv[..., 2] * variation[..., 2]], -1)
    albedo = hsv_to_rgb(slot_hsv)
    robot = (group_index == ROBOT_GROUP)[None, :, None]
    albedo = jnp.where(robot, jnp.asarray(base_rgb, jnp.float32)[None] * _draw(k[7], spec.robot_value, (slots,))[..., None], albedo)
    tint = temperature_rgb(_draw(k[8], spec.light_temperature_k))
    intensity = _draw(k[9], spec.light_intensity)[:, None]
    ambient = _draw(k[10], spec.ambient)[:, None]
    textured = np.array([name not in ("robot", "background") for name in APPEARANCE_GROUPS], dtype=np.float32)
    out.update(
        slot_rgb=jnp.clip(albedo, 0.0, 1.0),
        light_rgb=intensity * tint,
        ambient_rgb=ambient * (0.5 + 0.5 * tint),
        texture_amplitude=_draw(k[11], spec.texture_amplitude, (groups,)) * jnp.asarray(textured)[None],
        texture_cell=_draw(k[12], spec.texture_cell_m, (groups,)),
        texture_offset=_uniform(k[13], (groups, 3), 0.0, 1000.0),
    )
    return out


def _hash01(ix: jax.Array, iy: jax.Array, iz: jax.Array) -> jax.Array:
    h = ix.astype(jnp.uint32) * jnp.uint32(0x8DA6B343) ^ iy.astype(jnp.uint32) * jnp.uint32(0xD8163841) ^ iz.astype(jnp.uint32) * jnp.uint32(0xCB1AB31F)
    h = (h ^ (h >> 15)) * jnp.uint32(0x2C1B3C6D)
    h = (h ^ (h >> 12)) * jnp.uint32(0x297A2D39)
    h = h ^ (h >> 15)
    return (h >> 8).astype(jnp.float32) / float(1 << 24)


def value_noise(p: jax.Array) -> jax.Array:
    """Return smooth 3-D value noise in [0, 1] at p [..., 3] in lattice units."""
    cell = jnp.floor(p)
    f = p - cell
    w = f * f * (3.0 - 2.0 * f)
    i = cell.astype(jnp.int32)
    total = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                weight = (w[..., 0] if dx else 1.0 - w[..., 0]) * (w[..., 1] if dy else 1.0 - w[..., 1]) * (w[..., 2] if dz else 1.0 - w[..., 2])
                total = total + weight * _hash01(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz)
    return total


def material_colour(winner: jax.Array, local: jax.Array, cosine: jax.Array, episode: Mapping[str, jax.Array],
                    slot_group: np.ndarray) -> jax.Array:
    """Return the shaded colour image [N, H, W, 3] of the materials model from the surface pass."""
    num_envs, height, width = winner.shape
    flat = winner.reshape(num_envs, -1)
    albedo = jnp.take_along_axis(episode["slot_rgb"], flat[..., None], axis=1)
    group = jnp.take(jnp.asarray(slot_group, jnp.int32), flat)
    amplitude = jnp.take_along_axis(episode["texture_amplitude"], group, axis=1)
    cell = jnp.take_along_axis(episode["texture_cell"], group, axis=1)
    offset = jnp.take_along_axis(episode["texture_offset"], group[..., None], axis=1)
    slot_shift = (flat.astype(jnp.float32) * 37.719)[..., None] * jnp.asarray([1.0, 0.61, 0.37])
    noise = value_noise(local.reshape(num_envs, -1, 3) / cell[..., None] + offset + slot_shift)
    albedo = albedo * (1.0 + amplitude * (2.0 * noise - 1.0))[..., None]
    lit = episode["ambient_rgb"][:, None, :] + episode["light_rgb"][:, None, :] * jnp.maximum(cosine.reshape(num_envs, -1), 0.0)[..., None]
    background = (group == BACKGROUND_GROUP)[..., None]
    colour = jnp.where(background, albedo * (0.6 + 0.4 * episode["light_rgb"][:, None, :]), albedo * lit)
    return jnp.clip(colour, 0.0, 1.0).reshape(num_envs, height, width, 3)


def terrain_roles(terrain: Any) -> Dict[int, str]:
    """Return the appearance group per geom id of the terrain boxes, empty for unknown terrain."""
    from forget_me_not.environments.jax import terrain as terrain_module

    roles: Dict[int, str] = {}
    if type(terrain).__name__ == "VelocityTerrain":
        ids = np.asarray(terrain.box_geom_ids)
        return {int(geom): "floor" if index == 0 else "platforms" for index, geom in enumerate(ids)}
    corridor = getattr(terrain, "corridor", terrain)
    ids = getattr(corridor, "box_geom_ids", None)
    if ids is None:
        return roles
    ids = np.asarray(ids)
    corridor_boxes = terrain_module.FIRST_STONE + int(getattr(corridor, "num_stones", len(ids) - terrain_module.FIRST_STONE))
    for index, geom in enumerate(ids[:corridor_boxes]):
        roles[int(geom)] = "floor" if index == 0 else "platforms" if index < terrain_module.FIRST_STONE else "stones"
    if hasattr(terrain, "num_walls"):
        from forget_me_not.environments.jax import arena as arena_module

        every = np.asarray(terrain.box_geom_ids)
        walls = every[terrain.num_corridor_boxes:terrain.num_corridor_boxes + terrain.num_walls]
        roles.update({int(geom): "walls" for geom in walls})
        floors = every[terrain.num_corridor_boxes + terrain.num_walls:]
        roles.update({int(geom): "floor" if k % arena_module.FLOOR_BOXES_PER_ROOM == 0 else "stairs" for k, geom in enumerate(floors)})
    return roles


def slot_groups(renderer: Any, mj_model: Any, roles: Optional[Mapping[int, str]] = None) -> np.ndarray:
    """Return the APPEARANCE_GROUPS index of each renderer slot, then of the background."""
    import mujoco

    roles = dict(roles or {})
    out = []
    for group in renderer.groups.values():
        for geom in group.geom_ids:
            geom = int(geom)
            name = (mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom) or "").lower()
            body = (mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, int(mj_model.geom_bodyid[geom])) or "").lower()
            root = (mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, int(mj_model.body_rootid[mj_model.geom_bodyid[geom]])) or "").lower()
            if geom in roles:
                kind = roles[geom]
            elif root.startswith("robot") or body.startswith("robot"):
                kind = "robot"
            elif "pillar" in name:
                kind = "obstacles"
            elif "box" in name and not name.startswith("floor_box"):
                kind = "boxes"
            elif name in ("floor", "ground", "terrain") or int(mj_model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                kind = "floor"
            elif name.startswith("floor_box"):
                kind = "stones"
            else:
                kind = "obstacles"
            out.append(APPEARANCE_GROUPS.index(kind))
    out.append(BACKGROUND_GROUP)
    return np.asarray(out, dtype=np.int32)


def jitter_pose(cam_xpos: jax.Array, cam_xmat: jax.Array, episode: Mapping[str, jax.Array]) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return the true camera position, orientation and ray matrix (orientation @ intrinsics)."""
    orientation = _matmul3(cam_xmat, episode["rotation"])
    position = cam_xpos + _matvec3(cam_xmat, episode["offset"])
    return position, orientation, _matmul3(orientation, episode["intrinsics"])


# Image operations on [N, H, W] or [N, H, W, C]


def _shift(x: jax.Array, offset: int, axis: int, fill: Any) -> jax.Array:
    """Return out[i] = x[i + offset] along axis (1 rows, 2 columns), fill outside."""
    size = x.shape[axis]
    if offset == 0:
        return x
    if abs(offset) >= size:
        return jnp.full_like(x, fill)
    pad = jnp.full_like(jax.lax.slice_in_dim(x, 0, abs(offset), axis=axis), fill)
    if offset > 0:
        return jnp.concatenate([jax.lax.slice_in_dim(x, offset, size, axis=axis), pad], axis=axis)
    return jnp.concatenate([pad, jax.lax.slice_in_dim(x, 0, size + offset, axis=axis)], axis=axis)


def _shift_edge(x: jax.Array, offset: int, axis: int) -> jax.Array:
    size = x.shape[axis]
    if offset == 0:
        return x
    index = jnp.clip(jnp.arange(size) + offset, 0, size - 1)
    return jnp.take(x, index, axis=axis)


def _box_mean_wrap(x: jax.Array, width: int, axis: int) -> jax.Array:
    if width <= 1:
        return x
    total = jnp.zeros_like(x)
    for offset in range(-(width // 2), width - width // 2):
        total = total + jnp.roll(x, -offset, axis=axis)
    return total / float(width)


def correlated_field(keys: jax.Array, shape: Tuple[int, int], width: int) -> jax.Array:
    """Return unit-variance noise correlated over width pixels. Shape [N, H, W]."""
    white = _normal(keys, shape)
    return _box_mean_wrap(_box_mean_wrap(white, width, 1), width, 2) * float(width)


def neighbour_range(z: jax.Array) -> Tuple[jax.Array, jax.Array]:
    shifted = [z, _shift_edge(z, 1, 1), _shift_edge(z, -1, 1), _shift_edge(z, 1, 2), _shift_edge(z, -1, 2)]
    low, high = shifted[0], shifted[0]
    for s in shifted[1:]:
        low, high = jnp.minimum(low, s), jnp.maximum(high, s)
    return low, high


FAR_STANDIN_M = 10.0  # stands in for far and no-hit pixels


def shadow_fraction(z: jax.Array, focal_baseline: float, scale: jax.Array, search: int) -> jax.Array:
    """Return each pixel's share in the occlusion band of a nearer surface on its right."""
    zf = jnp.minimum(z, FAR_STANDIN_M)
    fraction = jnp.zeros_like(zf)
    inv_far = 1.0 / zf
    for j in range(1, search + 1):
        near = _shift(zf, j, 2, FAR_STANDIN_M)  # the surface j columns to the right
        width = focal_baseline * (1.0 / near - inv_far) * scale[:, None, None]
        fraction = jnp.maximum(fraction, jnp.clip(width - (j - 1), 0.0, 1.0))
    return fraction


def blob_mask(keys: jax.Array, shape: Tuple[int, int], count: int, size: Tuple[float, float]) -> jax.Array:
    height, width = shape
    k = _split(keys, 4)
    rows = jnp.arange(height, dtype=jnp.float32)[None, None, :, None] + 0.5
    cols = jnp.arange(width, dtype=jnp.float32)[None, None, None, :] + 0.5
    centre_r = _uniform(k[0], (count,), 0.0, float(height))[:, :, None, None]
    centre_c = _uniform(k[1], (count,), 0.0, float(width))[:, :, None, None]
    radius_r = _uniform(k[2], (count,), size[0], size[1])[:, :, None, None] / 2.0
    radius_c = _uniform(k[3], (count,), size[0], size[1])[:, :, None, None] / 2.0
    inside = ((rows - centre_r) / radius_r) ** 2 + ((cols - centre_c) / radius_c) ** 2 <= 1.0
    return jnp.any(inside, axis=1)


def left_band_mask(z: jax.Array, focal_baseline: float, extra: jax.Array) -> jax.Array:
    """Return the pixels at the left image edge that the right imager cannot see."""
    columns = jnp.arange(z.shape[-1], dtype=jnp.float32)[None, None, :]
    width = focal_baseline / jnp.minimum(z, FAR_STANDIN_M) + extra[:, None, None]
    return jnp.clip(width - columns, 0.0, 1.0) > 0.5


def _gauss_taps(sigma: float, radius: int) -> np.ndarray:
    taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return taps / taps.sum()


def _blur_edge(x: jax.Array, taps: np.ndarray) -> jax.Array:
    radius = len(taps) // 2
    for axis in (1, 2):
        x = sum(float(t) * _shift_edge(x, i - radius, axis) for i, t in enumerate(taps))
    return x


def range_blurred_disparity(disparity: jax.Array, z: jax.Array, per_m: jax.Array) -> jax.Array:
    """Blur disparity [N, H, W] with a sigma of per_m [N] times the range z, in policy pixels."""
    sigma = jnp.clip(per_m[:, None, None] * jnp.minimum(z, FAR_STANDIN_M), 0.0, EDGE_BLUR_MAX_PX)
    one = _blur_edge(disparity, _gauss_taps(1.0, 2))
    two = _blur_edge(disparity, _gauss_taps(2.0, 4))
    low = disparity + jnp.clip(sigma, 0.0, 1.0) * (one - disparity)
    return jnp.where(sigma <= 1.0, low, one + (sigma - 1.0) * (two - one))


def range_bias_depth(depth: jax.Array, params: jax.Array) -> jax.Array:
    _, height, width = depth.shape
    frac, wave, length, slant, phase = (params[:, i, None, None] for i in range(5))
    rows = jnp.arange(height, dtype=depth.dtype)[None, :, None]
    cols = jnp.arange(width, dtype=depth.dtype)[None, None, :]
    ramp = jnp.clip((depth - RANGE_BIAS_START_M) / (RANGE_BIAS_FULL_M - RANGE_BIAS_START_M), 0.0, 1.0)
    bands = jnp.sin(2.0 * math.pi * (rows + slant * cols) / length + phase)
    return depth * (1.0 - frac * ramp) + wave * depth * depth * bands * ramp


def far_edge_tops(z: jax.Array, focal_px: float, jump: jax.Array, search: int) -> Dict[str, jax.Array]:
    """Find the tops seen from above per column of z [N, H, W] (m, +inf no hit, row 0 far)."""
    _, height, width = z.shape
    zf = jnp.minimum(z, FAR_STANDIN_M)
    first = (_shift_edge(zf, -1, 1) - zf) > jump[:, None, None]  # far-edge row of a top
    last = (_shift_edge(zf, 1, 1) - zf) > FAR_EDGE_CREASE_M  # near-edge row of a top
    up = jnp.full(z.shape, -1, jnp.int32)
    alive = jnp.ones(z.shape, bool)
    for j in range(search + 1):
        if j > 0:
            alive = alive & ~_shift(last, -j, 1, True)
        hit = _shift(first, -j, 1, False)
        up = jnp.where(alive & hit & (up < 0), j, up)
        alive = alive & ~hit
    down = jnp.full(z.shape, -1, jnp.int32)
    alive = jnp.ones(z.shape, bool)
    for i in range(search + 1):
        if i > 0:
            alive = alive & ~_shift(first, i, 1, True)
        hit = _shift(last, i, 1, False)
        down = jnp.where(alive & hit & (down < 0), i, down)
        alive = alive & ~hit
    on = (up >= 0) & (down >= 0)
    rows = jnp.arange(height, dtype=jnp.int32)[None, :, None]
    e = jnp.clip(rows - up, 0, height - 1)
    k = jnp.clip(rows + down, 0, height - 1)
    ze, zk = jnp.take_along_axis(zf, e, axis=1), jnp.take_along_axis(zf, k, axis=1)
    cols = (jnp.arange(width, dtype=zf.dtype)[None, None, :] + 0.5 - width / 2.0) / focal_px
    ve, vk = (e.astype(zf.dtype) + 0.5 - height / 2.0) / focal_px, (k.astype(zf.dtype) + 0.5 - height / 2.0) / focal_px
    span = jnp.sqrt((cols * (ze - zk)) ** 2 + (ve * ze - vk * zk) ** 2 + (ze - zk) ** 2)
    n = up + down
    length = jnp.where(n > 0, span * (n + 1) / jnp.maximum(n, 1), zf / focal_px)
    background = jnp.take_along_axis(zf, jnp.clip(e - 1, 0, height - 1), axis=1)
    return {"up": jnp.where(on, up, -1), "down": jnp.where(on, down, -1), "background": background,
            "length_m": jnp.where(on, length, jnp.inf)}


def far_edge_weight(d: jax.Array, band: jax.Array, ramp: float) -> jax.Array:
    width = jnp.maximum(ramp * band, 1.0e-6)
    t = jnp.clip((d - band) / width + 0.5, 0.0, 1.0)
    return jnp.where(band > 0.0, 1.0 - t * t * (3.0 - 2.0 * t), 0.0)


def far_edge_depth(spec: DepthNoiseSpec, geometry: CameraGeometry, z: jax.Array, params: jax.Array) -> jax.Array:
    band = params[:, 0][:, None, None]
    tops = far_edge_tops(z, geometry.focal_px, params[:, 1], spec.far_edge_search_px)
    up, down, length = tops["up"], tops["down"], tops["length_m"]
    on = (up >= 0) & (length <= spec.far_edge_max_top_m) & jnp.isfinite(z)
    d = (up + 0.5) / jnp.maximum(up + down + 1, 1) * jnp.where(on, length, 0.0)
    w = jnp.where(on, far_edge_weight(d, band, spec.far_edge_ramp), 0.0)
    return jnp.where(w > 0.0, jnp.where(on, z, 0.0) + w * (tops["background"] - jnp.where(on, z, 0.0)), z)


def _fold(keys: jax.Array, stream: int) -> jax.Array:
    return jax.vmap(lambda key: jax.random.fold_in(key, stream))(keys)


def box_valid_field(seed: jax.Array, shape: Tuple[int, int]) -> jax.Array:
    height, width = shape
    rows, cols = BOX_VALID_GRID
    nodes = _normal(seed, (rows + 1, cols + 1)).reshape(seed.shape[0], -1)
    y = (np.arange(height) + 0.5) * rows / height
    x = (np.arange(width) + 0.5) * cols / width
    r0 = np.minimum(np.floor(y).astype(np.int64), rows - 1)
    c0 = np.minimum(np.floor(x).astype(np.int64), cols - 1)
    fy, fx = y - r0, x - c0
    total, squares = None, np.zeros(height * width)
    for dr, wy in ((0, 1.0 - fy), (1, fy)):
        for dc, wx in ((0, 1.0 - fx), (1, fx)):
            index = ((r0 + dr)[:, None] * (cols + 1) + (c0 + dc)[None, :]).reshape(-1)
            weight = (wy[:, None] * wx[None, :]).reshape(-1)
            term = jnp.asarray(weight.astype(np.float32))[None, :] * jnp.take(nodes, jnp.asarray(index.astype(np.int32)), axis=1)
            total = term if total is None else total + term
            squares = squares + weight * weight
    return (total / jnp.asarray(np.sqrt(squares).astype(np.float32))[None, :]).reshape(seed.shape[0], height, width)


def box_valid_threshold(share: jax.Array) -> jax.Array:
    p = jnp.clip(share, 1.0e-7, 1.0 - 1.0e-7)
    return jnp.where(share <= 0.0, -jnp.inf, jnp.where(share >= 1.0, jnp.inf, jax.scipy.special.ndtri(p)))


def box_valid_mask(seed: jax.Array, share: jax.Array, shape: Tuple[int, int]) -> jax.Array:
    """Return the field pixels below the share threshold, the same during the whole episode."""
    return box_valid_field(seed, shape) < box_valid_threshold(share)[:, None, None]


def _quantile(share: jax.Array) -> jax.Array:
    p = jnp.clip(share, 1.0e-7, 1.0 - 1.0e-7)
    return jnp.where(share <= 0.0, -jnp.inf, jax.scipy.special.ndtri(p))


def fatten_depth(z: jax.Array, share: jax.Array, jump: float, seed: jax.Array, robot: Optional[jax.Array] = None,
                 material: Optional[jax.Array] = None) -> Tuple[jax.Array, Optional[jax.Array], Optional[jax.Array]]:
    """Grow the near surface by one pixel where the episode's fixed pixel draw is below share."""
    zf = jnp.minimum(z, FAR_STANDIN_M)
    best, best_robot, best_material = zf, robot, material
    for offset, axis in ((1, 1), (-1, 1), (1, 2), (-1, 2)):
        nb = _shift_edge(zf, offset, axis)
        closer = nb < best
        best = jnp.where(closer, nb, best)
        if robot is not None:
            best_robot = jnp.where(closer, _shift_edge(robot, offset, axis), best_robot)
        if material is not None:
            best_material = jnp.where(closer, _shift_edge(material, offset, axis), best_material)
    grow = ((zf - best) > jump) & (_uniform(seed, z.shape[1:]) < share[:, None, None])
    return (jnp.where(grow, best, z), None if robot is None else jnp.where(grow, best_robot, robot),
            None if material is None else jnp.where(grow, best_material, material))


def snap_disparity(blurred: jax.Array, sharp: jax.Array, z: jax.Array, ratio: jax.Array, jump: float) -> jax.Array:
    """Snap the blurred disparity to one side near a depth step of z larger than jump (m)."""
    zf = jnp.minimum(z, FAR_STANDIN_M)
    step = jnp.zeros(zf.shape, bool)
    slope = {}
    for axis in (1, 2):
        ahead, behind = _shift_edge(zf, 1, axis), _shift_edge(zf, -1, axis)
        step = step | (jnp.abs(ahead + behind - 2.0 * zf) > jump)
        slope[axis] = jnp.minimum(jnp.abs(ahead - zf), jnp.abs(zf - behind))
    near_edge = step
    candidates = [(sharp, jnp.ones(sharp.shape, bool))]
    for distance in range(1, EDGE_SNAP_RADIUS_PX + 1):
        for offset, axis in ((distance, 1), (-distance, 1), (distance, 2), (-distance, 2)):
            near_edge = near_edge | _shift(step, offset, axis, False)
            gap = jnp.abs(_shift_edge(zf, offset, axis) - zf)
            across = (gap > jump) & (gap > 2.0 * distance * slope[axis])
            candidates.append((_shift_edge(sharp, offset, axis), across))
    best, d1 = sharp, jnp.abs(blurred - sharp)
    for c, ok in candidates[1:]:
        g = jnp.where(ok, jnp.abs(blurred - c), jnp.inf)
        best, d1 = jnp.where(g < d1, c, best), jnp.minimum(g, d1)
    side = jnp.sign(best - blurred)
    d2 = jnp.full_like(blurred, jnp.inf)
    for c, ok in candidates:
        delta = c - blurred
        d2 = jnp.where(ok & (jnp.sign(delta) == -side), jnp.minimum(d2, jnp.abs(delta)), d2)
    q = d1 / jnp.maximum(d1 + d2, 1.0e-9)
    snap = near_edge & (q < ratio[:, None, None])
    return jnp.where(snap, best, blurred)


def noisy_depth(spec: DepthNoiseSpec, geometry: CameraGeometry, z: jax.Array, episode: Mapping[str, jax.Array],
                keys: jax.Array, robot: Optional[jax.Array] = None, material: Optional[jax.Array] = None,
                time_s: Optional[jax.Array] = None) -> jax.Array:
    """Apply the depth camera model to the rendered depth z [N, H, W] (m). +inf means no return."""
    num_envs, height, width = z.shape
    shape = (height, width)
    fb = geometry.focal_px * spec.baseline_m  # policy pixels * metres
    k = _split(keys, 10)
    if fatten_on(spec):
        # Grow the near surface before every other step
        z, robot, material = fatten_depth(z, episode[FATTEN_FIELD], spec.fly_jump_m, episode[FATTEN_SEED_FIELD], robot, material)
    # Far-edge loss, the holes and flying pixels below keep the clean frame
    seen = far_edge_depth(spec, geometry, z, episode[FAR_EDGE_FIELD]) if far_edge_on(spec) else z
    min_z = episode[MIN_Z_FIELD][:, None, None] if min_z_on(spec) else spec.min_z
    valid = jnp.isfinite(seen) & (seen >= min_z)
    safe_z = jnp.where(valid, seen, 1.0)
    disparity = fb / safe_z
    if edge_blur_on(spec):
        # Edge blur, invalid pixels enter with disparity 0
        sharp = jnp.where(valid, disparity, 0.0)
        disparity = range_blurred_disparity(sharp, safe_z, episode[EDGE_BLUR_FIELD])
        if edge_snap_on(spec):
            disparity = snap_disparity(disparity, sharp, seen, episode[EDGE_SNAP_FIELD], spec.fly_jump_m)
        valid = valid & (disparity > fb / FAR_STANDIN_M / 4.0)
        disparity = jnp.where(valid, disparity, 1.0)
    # Disparity noise, white plus a correlated share
    rho = episode["correlated"][:, None, None]
    white = _normal(k[0], shape)
    if spec.correlated[1] > 0.0:
        noise = jnp.sqrt(1.0 - rho) * white + jnp.sqrt(rho) * correlated_field(k[1], shape, spec.correlation_px)
    else:
        noise = white
    sigma_d = (episode["k"] * fb)[:, None, None]
    disparity = disparity + episode["bias"][:, None, None] + sigma_d * noise
    # Quantisation of the disparity
    step = spec.subpixel * width / spec.stream_width
    if step > 0.0:
        disparity = jnp.round(disparity / step) * step
    tiny = fb / 1.0e3  # disparity at 1 km
    valid = valid & (disparity > tiny)
    depth = fb / jnp.where(valid, disparity, 1.0)
    if range_bias_on(spec):
        depth = range_bias_depth(depth, episode[RANGE_BIAS_FIELD])
    # Flying pixels at depth jumps of the clean frame
    clean = jnp.minimum(z, FAR_STANDIN_M)
    low, high = neighbour_range(clean)
    edge = (high - low) > spec.fly_jump_m
    fly = edge & (_uniform(k[2], shape) < episode["fly"][:, None, None])
    depth = jnp.where(fly, low + _uniform(k[3], shape) * (high - low), depth)
    valid = valid | (fly & (low >= min_z))
    # Holes
    holes = _uniform(k[4], shape) < episode["hole"][:, None, None]
    if spec.shadow_search_px > 0:
        covered = shadow_fraction(z, fb, episode["shadow"], spec.shadow_search_px)
        if spec.shadow_rule == "threshold":  # same pixels every frame
            holes = holes | (covered > episode["shadow_threshold"][:, None, None])
        else:  # redrawn per pixel and frame
            holes = holes | (_uniform(k[5], shape) < covered)
    if spec.blob_count > 0 and spec.blob_prob[1] > 0.0:
        frame_has = _uniform(k[6], ()) < episode["blob"]
        holes = holes | (frame_has[:, None, None] & blob_mask(k[7], shape, spec.blob_count, spec.blob_size_px))
    if spec.robot_hole_m[1] > 0.0:
        if robot is None:
            raise ValueError("depth_noise.robot_hole_m needs the renderer's robot mask (cameras.py: a depth-only camera)")
        holes = holes | (robot & (z < episode[ROBOT_HOLE_FIELD][:, None, None]))
    if spec.left_band:
        holes = holes | left_band_mask(z, fb, episode[LEFT_BAND_FIELD])
    if spec.material_hole_prob:
        if material is None:
            raise ValueError("depth_noise.material_hole_prob needs the renderer's material map (cameras.py: a depth-only camera)")
        rate = jnp.take_along_axis(episode[MATERIAL_HOLE_FIELD], material.reshape(num_envs, -1), axis=1).reshape(z.shape)
        holes = holes | (_uniform(k[8], shape) < rate)
    if robot_drop_on(spec):
        if robot is None:
            raise ValueError("depth_noise.robot_drop_prob needs the renderer's robot mask (cameras.py: a depth-only camera)")
        field = correlated_field(_fold(keys, ROBOT_DROP_FRAME_STREAM), shape, ROBOT_DROP_CELL_PX)
        holes = holes | (robot & (field < _quantile(episode[ROBOT_DROP_FIELD])[:, None, None]))
    out = jnp.where(valid & ~holes, depth, jnp.inf)
    if occluder_on(spec):
        # Thin occluders on top, the core reads near and its shadow reads no return
        if time_s is None:
            raise ValueError("depth_noise.occluder_prob needs the time since the episode's first render (CameraNoise.end_frame)")
        core, no_return, near = occluder_frame(spec, shape, episode[OCCLUDER_FIELD], time_s)
        out = jnp.where(core, near, jnp.where(no_return, jnp.inf, out))
    return out


def _luminance(c: jax.Array) -> jax.Array:
    return 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]


def _hue_matrix(turns: jax.Array) -> jax.Array:
    angle = 2.0 * math.pi * turns
    c, s = jnp.cos(angle), jnp.sin(angle)
    a = 1.0 / math.sqrt(3.0)
    kx = ky = kz = a
    t = 1.0 - c
    rows = ((c + kx * kx * t, kx * ky * t - kz * s, kx * kz * t + ky * s),
            (ky * kx * t + kz * s, c + ky * ky * t, ky * kz * t - kx * s),
            (kz * kx * t - ky * s, kz * ky * t + kx * s, c + kz * kz * t))
    return jnp.stack([jnp.stack(row, -1) for row in rows], -2)


def _blur(c: jax.Array, sigma: jax.Array) -> jax.Array:
    taps = jnp.arange(-2, 3, dtype=jnp.float32)
    safe = jnp.maximum(sigma, 1.0e-3)[:, None]
    weights = jnp.exp(-0.5 * (taps[None] / safe) ** 2)
    weights = weights / jnp.sum(weights, axis=-1, keepdims=True)
    for axis in (1, 2):
        out = jnp.zeros_like(c)
        for index, offset in enumerate(range(-2, 3)):
            out = out + weights[:, index][:, None, None, None] * _shift_edge(c, offset, axis)
        c = out
    return c


def fov_mask(geometry: CameraGeometry, fov_deg: Optional[Tuple[float, float]]) -> Optional[np.ndarray]:
    """Return the pixels [H, W] whose centre ray lies inside fov_deg (horizontal, vertical)."""
    if fov_deg is None:
        return None
    f = geometry.focal_px
    u = (np.arange(geometry.width) + 0.5 - geometry.width / 2.0) / f
    v = (np.arange(geometry.height) + 0.5 - geometry.height / 2.0) / f
    inside_u = np.abs(u) <= math.tan(math.radians(fov_deg[0]) / 2.0)
    inside_v = np.abs(v) <= math.tan(math.radians(fov_deg[1]) / 2.0)
    return inside_v[:, None] & inside_u[None, :]


def noisy_rgb(spec: RgbNoiseSpec, colour: jax.Array, episode: Mapping[str, jax.Array], keys: jax.Array,
              mask: Optional[np.ndarray], sensor: bool = True) -> jax.Array:
    """Pass the rendered colour image [N, H, W, 3] through the camera model, values in [0, 1]."""
    num_envs, height, width, _ = colour.shape
    k = _split(keys, 4)
    gain = episode["exposure"] * (1.0 + spec.flicker * _normal(k[0], ())) if sensor else episode["exposure"]
    c = colour * gain[:, None, None, None] * episode["white_balance"][:, None, None, :]
    c = jnp.clip(c, 0.0, 1.0) ** episode["gamma"][:, None, None, None]
    grey = _luminance(c)[..., None]
    c = grey + episode["saturation"][:, None, None, None] * (c - grey)
    c = _matvec3(_hue_matrix(episode["hue"])[:, None, None], c)
    c = (c - 0.5) * episode["contrast"][:, None, None, None] + 0.5 + episode["brightness"][:, None, None, None]
    if not sensor:
        c = jnp.clip(c, 0.0, 1.0)
        return c if mask is None else jnp.where(jnp.asarray(mask)[None, :, :, None], c, 0.0)
    if spec.blur_px[1] > 0.0:
        c = _blur(c, episode["blur"])
    c = c + episode["noise_std"][:, None, None, None] * _normal(k[1], (height, width, 3))
    c = jnp.clip(c, 0.0, 1.0)
    if spec.levels > 0:
        c = jnp.round(c * spec.levels) / spec.levels
    rows = jnp.clip(jnp.arange(height)[None, :] - episode["shift"][:, 1:2], 0, height - 1)
    cols = jnp.clip(jnp.arange(width)[None, :] - episode["shift"][:, 0:1], 0, width - 1)
    c = jnp.take_along_axis(c, rows[:, :, None, None], axis=1)
    c = jnp.take_along_axis(c, cols[:, None, :, None], axis=2)
    if mask is not None:
        c = jnp.where(jnp.asarray(mask)[None, :, :, None], c, 0.0)
    return c


@dataclasses.dataclass(frozen=True)
class CameraNoise:
    sensor: str
    index: int
    geometry: CameraGeometry
    depth: Optional[DepthNoiseSpec]
    rgb: Optional[RgbNoiseSpec]
    colour: bool = False
    base_rgb: Optional[np.ndarray] = None  # [S + 1, 3] slot colours, background
    slot_group: Optional[np.ndarray] = None  # [S + 1] APPEARANCE_GROUPS index
    track_age: bool = False
    start_iteration: int = 0
    ramp_iterations: int = 0  # ramp length in iterations, 0 = switch
    level_full: float = 0.0  # curriculum difficulty of full noise, 0 = off
    step_dt: float = 0.02
    decimation: int = 1  # time steps per render
    box_nohit_prob: Optional[float] = None
    box_valid_probs: Optional[Tuple[float, float]] = None  # P(all valid), P(uniform share valid)

    def __post_init__(self) -> None:
        if int(self.decimation) < 1:
            raise ValueError(f"camera '{self.sensor}': the decimation must be >= 1, got {self.decimation}")
        if self.level_full < 0.0:
            raise ValueError(f"camera '{self.sensor}': noise_level_full must be >= 0, got {self.level_full}")
        if self.level_full > 0.0 and (self.start_iteration > 0 or self.ramp_iterations > 0):
            raise ValueError(f"camera '{self.sensor}': noise_level_full (the level ramp) replaces noise_from_iteration / "
                             "noise_ramp_iterations: set one of them")
        if self.level_full > 0.0 and self.depth is None:
            raise ValueError(f"camera '{self.sensor}': noise_level_full scales the depth model: the term has no depth_noise")
        if self.box_nohit_prob is not None and (self.depth is None or not 0.0 <= float(self.box_nohit_prob) <= 1.0):
            raise ValueError(f"camera '{self.sensor}': box_nohit_prob needs the depth model and a probability in [0, 1], got "
                             f"{self.box_nohit_prob!r}")
        if self.box_valid_probs is not None:
            p_all, p_part = (float(p) for p in self.box_valid_probs)
            if self.box_nohit_prob is None or not (0.0 <= p_all <= 1.0 and 0.0 <= p_part <= 1.0 and p_all + p_part <= 1.0 + 1.0e-9):
                raise ValueError(f"camera '{self.sensor}': box_valid_probs needs box_nohit_prob and two probabilities with a sum of "
                                 f"at most 1, got {self.box_valid_probs!r}")

    @property
    def prefix(self) -> str:
        return noise_prefix(self.sensor)

    @property
    def frames_key(self) -> str:
        """Return the key of the depth ring [N, L + 1, H, W] (m), newest first, +inf = no return."""
        return frames_key(self.sensor)

    @property
    def rgb_frames_key(self) -> str:
        return rgb_frames_key(self.sensor)

    @property
    def episode_seen_key(self) -> str:
        return f"{self.prefix}episode"

    @property
    def buffer_frames(self) -> int:
        return 1 if self.depth is None else self.depth.ring_frames(self.decimation)

    @property
    def keeps_capture(self) -> bool:
        return self.track_age or latency_steps_on(self.depth)

    def episode_fields(self) -> Tuple[str, ...]:
        fields = depth_episode_fields(self.depth) if self.depth is not None else ()
        fields = fields + ((BOX_NOHIT_FIELD,) if self.box_nohit_prob is not None else ())
        fields = fields + ((BOX_VALID_FIELD, BOX_VALID_SEED_FIELD) if self.box_valid_probs is not None else ())
        fields = fields + ((NOISE_SCALE_FIELD,) if self.level_full > 0.0 else ())
        return fields + (rgb_episode_fields(self.rgb) if self.rgb is not None else ())

    def episode_state(self, internal_state: Mapping[str, Any]) -> Dict[str, jax.Array]:
        return {name: internal_state[self.prefix + name] for name in self.episode_fields()}

    def draw_episode(self, keys: jax.Array) -> Dict[str, jax.Array]:
        out = {}
        if self.depth is not None:
            out.update(draw_depth_episode(self.depth, self.geometry, jax.vmap(lambda key: jax.random.fold_in(key, 0))(keys)))
        if self.box_nohit_prob is not None:
            box_keys = _fold(jax.vmap(lambda key: jax.random.fold_in(key, 0))(keys), BOX_NOHIT_STREAM)
            out[BOX_NOHIT_FIELD] = _uniform(box_keys, ()) < float(self.box_nohit_prob)
        if self.box_valid_probs is not None:
            p_all, p_part = (float(p) for p in self.box_valid_probs)
            depth_keys = jax.vmap(lambda key: jax.random.fold_in(key, 0))(keys)
            kind_keys, part_keys = _split(_fold(depth_keys, BOX_VALID_STREAM), 2)
            kind, part = _uniform(kind_keys, ()), _uniform(part_keys, ())
            out[BOX_VALID_FIELD] = jnp.where(kind < p_all, 1.0, jnp.where(kind < p_all + p_part, part, 0.0)).astype(jnp.float32)
            out[BOX_VALID_SEED_FIELD] = _fold(depth_keys, BOX_VALID_SEED_STREAM)
        if self.rgb is not None:
            out.update(draw_rgb_episode(self.rgb, self.base_rgb, jax.vmap(lambda key: jax.random.fold_in(key, 1))(keys), self.slot_group))
        if self.level_full > 0.0:  # set from the curriculum difficulty in begin_frame
            out[NOISE_SCALE_FIELD] = jnp.ones(keys.shape[:1], jnp.float32)
        return out

    def initial_state(self, num_envs: int) -> Dict[str, jax.Array]:
        """Return placeholder state with the right shapes, filled at the first render."""
        height, width = self.geometry.height, self.geometry.width
        dummy = jnp.zeros((num_envs, 2), dtype=jnp.uint32)
        episode = jax.eval_shape(self.draw_episode, dummy)
        state = {self.prefix + name: jnp.zeros(value.shape, value.dtype) for name, value in episode.items()}
        state[self.episode_seen_key] = jnp.full((num_envs,), -1, dtype=jnp.int32)
        state[self.frames_key] = jnp.full((num_envs, self.buffer_frames, height, width), jnp.inf, dtype=jnp.float32)
        if self.colour:
            state[self.rgb_frames_key] = jnp.zeros((num_envs, self.buffer_frames, height, width, 3), dtype=jnp.float32)
        if self.keeps_capture:
            state[captured_ring_key(self.sensor)] = jnp.zeros((num_envs, self.buffer_frames), dtype=jnp.int32)
        if self.start_iteration > 0 or self.ramp_iterations > 0:
            state[TRAIN_ITERATION_KEY] = jnp.zeros((), dtype=jnp.int32)
        if self.ramp_iterations > 0:
            state[self.quiet_episode_key] = jnp.ones((num_envs,), dtype=bool)
        return state

    @property
    def quiet_episode_key(self) -> str:
        """Return the key of the ramp draw per episode, True = clean camera. Shape [N], bool."""
        return f"{self.prefix}quiet_episode"

    def quiet(self, internal_state: Mapping[str, Any], fresh: Optional[jax.Array] = None) -> Optional[jax.Array]:
        """Return where the schedule gives clean renders, None without a schedule."""
        if self.ramp_iterations > 0:
            iteration = internal_state[TRAIN_ITERATION_KEY]
            share = jnp.clip((iteration - self.start_iteration) / float(self.ramp_iterations), 0.0, 1.0)
            keys = jax.vmap(lambda key: jax.random.fold_in(key, QUIET_STREAM))(episode_keys(internal_state, self.index))
            drawn = _uniform(keys, ()) >= share
            kept = internal_state[self.quiet_episode_key]
            return drawn if fresh is None else jnp.where(fresh, drawn, kept)
        if self.start_iteration <= 0:
            return None
        return internal_state[TRAIN_ITERATION_KEY] < self.start_iteration

    def begin_frame(self, internal_state: Mapping[str, Any]) -> Tuple[Dict[str, jax.Array], jax.Array]:
        """Return the episode parameters of this render and fresh [N], True in a new episode."""
        episode_now = internal_state[randomization_module.EPISODE_INDEX_KEY]
        fresh = episode_now != internal_state[self.episode_seen_key]
        drawn = self.draw_episode(episode_keys(internal_state, self.index))
        if self.level_full > 0.0:
            scale = level_scale(internal_state, self.level_full)
            drawn = {**scale_depth_episode(drawn, scale), NOISE_SCALE_FIELD: scale}
        kept = self.episode_state(internal_state)
        params = {name: jnp.where(fresh.reshape((-1,) + (1,) * (value.ndim - 1)), drawn[name], value) for name, value in kept.items()}
        return params, fresh

    def end_frame(self, internal_state: Mapping[str, Any], params: Mapping[str, jax.Array], fresh: jax.Array,
                  depth: jax.Array, colour: Optional[jax.Array], counter: jax.Array,
                  quiet: Optional[jax.Array] = None, robot: Optional[jax.Array] = None,
                  material: Optional[jax.Array] = None) -> Dict[str, jax.Array]:
        """Add the noise to this frame, push it onto the ring and return the new state entries."""
        keys = frame_keys(internal_state, self.index, counter)
        k = _split(keys, 3)
        time_s = None
        if self.depth is not None and occluder_on(self.depth):
            start = jnp.where(fresh, jnp.asarray(counter, jnp.int32), params[OCCLUDER_START_FIELD])
            params = {**params, OCCLUDER_START_FIELD: start}
            time_s = (jnp.asarray(counter, jnp.int32) - start).astype(jnp.float32) * float(self.step_dt)
        if blocker_on(self.depth):
            # View blocker, put into the rendered frame before the model
            blocker, end = advance_blocker(self.depth, self.geometry, params[BLOCKER_FIELD], params[BLOCKER_END_FIELD], fresh, counter,
                                           jax.vmap(lambda key: jax.random.fold_in(key, BLOCKER_STREAM))(keys), self.step_dt)
            params = {**params, BLOCKER_FIELD: blocker, BLOCKER_END_FIELD: end}
            depth, robot, material = apply_blocker(depth, blocker, robot, material)
        out = {self.prefix + name: value for name, value in params.items()}
        out[self.episode_seen_key] = internal_state[randomization_module.EPISODE_INDEX_KEY]
        processed = (noisy_depth(self.depth, self.geometry, depth, params, k[0], robot, material, time_s)
                     if self.depth is not None else depth)
        if self.depth is not None and self.depth.drop_prob[1] > 0.0:
            dropped = (_uniform(k[1], ()) < params["drop"]) & ~fresh
        else: dropped = jnp.zeros_like(fresh)  # noqa: E701
        dropped = stall_dropped(self, out, params, fresh, counter, keys, dropped)
        if quiet is not None:
            per_frame = quiet if quiet.ndim == 0 else quiet[:, None, None]
            processed = jnp.where(per_frame, depth, processed)
            dropped = dropped & ~quiet
            fresh = fresh | quiet
            if self.ramp_iterations > 0:
                out[self.quiet_episode_key] = quiet
        if blind_on(self.depth):
            # Blind stretch: the frame reads no return and rides the ring like any other frame
            if BLIND_ON_KEY not in internal_state:
                raise ValueError(f"depth_noise.blind_prob needs '{BLIND_ON_KEY}' in internal_state (the env's blind_stretch state)")
            blank = internal_state[BLIND_ON_KEY][:, None, None]
            if self.depth.blind_far_m is not None:
                # Only the pixels beyond blind_far_m go blind, so the robot still sees what it holds
                blank = blank & ~(processed <= float(self.depth.blind_far_m))
            processed = jnp.where(blank, jnp.inf, processed)
        out[self.frames_key] = self._push(internal_state[self.frames_key], processed, fresh, dropped)
        if self.keeps_capture:
            now = jnp.broadcast_to(jnp.asarray(counter, jnp.int32), fresh.shape)
            out[captured_ring_key(self.sensor)] = self._push(internal_state[captured_ring_key(self.sensor)], now, fresh, dropped)
        if self.colour:
            processed_rgb = colour
            if self.rgb is not None:
                mask = fov_mask(self.geometry, self.rgb.colour_fov_deg)
                processed_rgb = noisy_rgb(self.rgb, colour, params, k[2], mask)
                if quiet is not None:
                    # The clean phase keeps the colour response and leaves out the sensor artefacts
                    clean_rgb = noisy_rgb(self.rgb, colour, params, k[2], mask, sensor=False)
                    processed_rgb = jnp.where(quiet if quiet.ndim == 0 else quiet[:, None, None, None], clean_rgb, processed_rgb)
            out[self.rgb_frames_key] = self._push(internal_state[self.rgb_frames_key], processed_rgb, fresh, dropped)
        return out

    @staticmethod
    def _push(ring: jax.Array, frame: jax.Array, fresh: jax.Array, dropped: jax.Array) -> jax.Array:
        frames = ring.shape[1]
        rolled = jnp.concatenate([frame[:, None], ring[:, :-1]], axis=1)
        repeated = jnp.concatenate([ring[:, :1], ring[:, :-1]], axis=1)
        filled = jnp.repeat(frame[:, None], frames, axis=1)
        shape = (-1,) + (1,) * (ring.ndim - 1)
        return jnp.where(fresh.reshape(shape), filled, jnp.where(dropped.reshape(shape), repeated, rolled))



def noise_prefix(sensor: str) -> str:
    return f"camera_noise_{sensor}_"


def frames_key(sensor: str) -> str:
    return f"{noise_prefix(sensor)}frames"


def rgb_frames_key(sensor: str) -> str:
    return f"{noise_prefix(sensor)}rgb_frames"


def captured_ring_key(sensor: str) -> str:
    return f"{noise_prefix(sensor)}captured"


def counter_key(sensor: str) -> str:
    """Return the key of the render counter of the camera, in time steps since the reset."""
    return f"camera_step_{sensor}"


def ring_index(internal_state: Mapping[str, Any], sensor: str) -> Optional[jax.Array]:
    """Return the index of the frame that the policy sees under the latency, None for the newest."""
    prefix = noise_prefix(sensor)
    steps_key = prefix + LATENCY_STEPS_FIELD
    if steps_key in internal_state:
        ring_key = captured_ring_key(sensor)
        if ring_key not in internal_state or counter_key(sensor) not in internal_state:
            raise ValueError(f"camera '{sensor}': latency_steps needs '{ring_key}' and '{counter_key(sensor)}' in internal_state")
        captured = internal_state[ring_key]
        frames = captured.shape[1]
        latest = jnp.asarray(internal_state[counter_key(sensor)], jnp.int32) - internal_state[steps_key].astype(jnp.int32)
        old_enough = captured <= latest[:, None]
        first = jnp.argmax(old_enough, axis=1).astype(jnp.int32)
        return jnp.where(jnp.any(old_enough, axis=1), first, jnp.int32(frames - 1))
    latency_key = prefix + "latency"
    if latency_key not in internal_state:
        return None
    return internal_state[latency_key]


def observed_capture_step(internal_state: Mapping[str, Any], sensor: str) -> jax.Array:
    ring = internal_state[captured_ring_key(sensor)]
    index = ring_index(internal_state, sensor) if ring.shape[1] > 1 else None
    if index is None:
        return ring[:, 0]
    return jnp.take_along_axis(ring, index[:, None], axis=1)[:, 0]


def observed(internal_state: Mapping[str, Any], sensor: str, rgb: bool = False) -> jax.Array:
    """Return the frame that the policy sees now. Shape [N, H, W] (m), with rgb [N, H, W, 3]."""
    key = rgb_frames_key(sensor) if rgb else frames_key(sensor)
    if key not in internal_state:
        raise ValueError(f"camera_depth with a noise model needs '{key}' in internal_state (is the camera's noise wired?)")
    ring = internal_state[key]
    index = ring_index(internal_state, sensor) if ring.shape[1] > 1 else None
    if index is None:
        return ring[:, 0]
    index = index.reshape((-1, 1) + (1,) * (ring.ndim - 2))
    return jnp.take_along_axis(ring, index, axis=1)[:, 0]


# Camera stall: rate per episode (1/s), end of the stall (time step), draw stream
STALL_FIELD, STALL_END_FIELD, STALL_STREAM = "stall", "stall_end", 107


def stall_on(spec: Optional[DepthNoiseSpec]) -> bool:
    return spec is not None and spec.stall_rate[1] > 0.0


def stall_off(spec: Optional[DepthNoiseSpec]) -> Optional[DepthNoiseSpec]:
    return dataclasses.replace(spec, stall_rate=(0.0, 0.0)) if stall_on(spec) else spec


def stall_fields(spec: DepthNoiseSpec) -> Tuple[str, ...]:
    return (STALL_FIELD, STALL_END_FIELD) if stall_on(spec) else ()


def draw_stall(spec: DepthNoiseSpec, keys: jax.Array, out: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
    if not stall_on(spec):
        return out
    return {**out, STALL_FIELD: _draw(_fold(keys, STALL_STREAM), spec.stall_rate),
            STALL_END_FIELD: jnp.zeros(keys.shape[:1], jnp.int32)}


def advance_stall(spec: DepthNoiseSpec, rate: jax.Array, end: jax.Array, fresh: jax.Array, counter: jax.Array, keys: jax.Array,
                  step_dt: float, render_dt: float) -> Tuple[jax.Array, jax.Array]:
    """Return whether a stall loses this render and the end step of the stall. Shape [N] each."""
    now = jnp.asarray(counter, jnp.int32)
    k = _split(keys, 2)
    end = jnp.where(fresh, now, end)
    start = ~fresh & (now >= end) & (_uniform(k[0], ()) < rate * float(render_dt))
    end = jnp.where(start, now + window_steps(_draw(k[1], spec.stall_s), step_dt), end)
    return ~fresh & (now < end), end


def stall_dropped(noise: CameraNoise, out: Dict[str, jax.Array], params: Mapping[str, jax.Array], fresh: jax.Array,
                  counter: jax.Array, keys: jax.Array, dropped: jax.Array) -> jax.Array:
    """Return dropped with the renders lost to a camera stall, and write the stall end into out."""
    if not stall_on(noise.depth):
        return dropped
    stalled, end = advance_stall(noise.depth, params[STALL_FIELD], params[STALL_END_FIELD], fresh, counter,
                                 _fold(keys, STALL_STREAM), noise.step_dt, float(noise.step_dt) * int(noise.decimation))
    out[noise.prefix + STALL_END_FIELD] = end
    return dropped | stalled
