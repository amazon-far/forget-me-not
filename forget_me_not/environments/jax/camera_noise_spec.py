from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Optional, Tuple

DEPTH_NOISE_PARAM = "depth_noise"
RGB_NOISE_PARAM = "rgb_noise"
NOISE_FROM_ITERATION_PARAM = "noise_from_iteration"
NOISE_RAMP_ITERATIONS_PARAM = "noise_ramp_iterations"
NOISE_LEVEL_FULL_PARAM = "noise_level_full"

# How the robot turns the raw depth stream into the depth image of the policy
DEPLOYMENT = {
    "stream": "RealSense D435i depth, 424 x 240 (full 87 x 58 degree field, Min-Z about 0.1 m), z16 in mm, 0 = no return",
    "grid": "the policy's pinhole: 72 x 42, 58.0 degrees vertical, square pixels (87.07 degrees across), f = 37.885 px, "
            "the principal point at the centre; mapped through the unit's calibrated intrinsics (fx, fy, cx, cy at 424 x 240): "
            "policy column i spans u in [(i - 36) / 37.885, (i - 35) / 37.885], i.e. raw columns cx + fx u, and row j spans "
            "v in [(j - 21) / 37.885, (j - 20) / 37.885], raw rows cy + fy v (rows grow downward in both)",
    "reduce": "per policy pixel: the lower median (an actual reading) of the non-zero raw readings of its block (about "
              "5.9 x 5.7 raw pixels)",
    "hole": "a block with fewer than half of its readings non-zero is a hole; a hole reads d_max (4.0 m), i.e. 1.0 after "
            "(clip(z, d_min, d_max) - d_min) / (d_max - d_min)",
    "near": "a valid reading below d_min (0.2 m) reads d_min (the near clamp), i.e. 0.0 after normalisation",
    "valid": "with camera_depth valid_channel: a second plane after the depth plane, 1 where the block is not a hole and its "
             "lower median is nearer than d_max (4.0 m) - a near-clamped block included - and 0 for a hole or a median at or "
             "beyond 4.0 m; the depth plane is unchanged (a hole still reads 1.0 there)",
    "filters": "no librealsense post-processing (no temporal, spatial or hole-filling filter): they add latency or invent depth",
    "age": "the camera_frame_age observation: (now - the shown frame's RealSense capture timestamp) / the control period "
           "(20 ms), a float in control steps - the sim's exact counterpart is the render counter minus the shown frame's capture step",
    "rate": "the newest frame at each 10 Hz policy camera tick (the stream runs at 30-90 fps)",
}


def _pair(value: Any, name: str, integer: bool = False) -> Tuple[Any, Any]:
    if isinstance(value, (int, float)):
        value = (value, value)
    if len(value) != 2:
        raise ValueError(f"camera noise: {name} must be a [low, high] pair, got {value!r}")
    low, high = (int(value[0]), int(value[1])) if integer else (float(value[0]), float(value[1]))
    if low > high:
        raise ValueError(f"camera noise: {name} = [{low}, {high}] has low > high")
    return low, high


@dataclasses.dataclass(frozen=True)
class DepthNoiseSpec:
    """Parameters of the depth noise model. A (low, high) pair is a uniform draw per episode."""

    # Camera axes: x right, y up, looking along -z
    pitch_deg: Tuple[float, float] = (-3.0, 3.0)
    yaw_deg: Tuple[float, float] = (-1.0, 1.0)
    roll_deg: Tuple[float, float] = (-1.0, 1.0)
    offset_m: Tuple[float, float] = (-0.015, 0.015)
    focal_scale: Tuple[float, float] = (0.97, 1.03)
    principal_px: Tuple[float, float] = (-0.5, 0.5)
    baseline_m: float = 0.05
    k: Tuple[float, float] = (0.0015, 0.012)  # sigma_z = k z^2 for small noise, 1/m
    correlated: Tuple[float, float] = (0.0, 0.6)
    correlation_px: int = 4
    bias_px: Tuple[float, float] = (-0.01, 0.01)
    stream_width: int = 424
    subpixel: float = 1.0 / 32.0  # quantisation step, raw px, 0 = off
    min_z: float = 0.1  # m, a nearer surface reads as a hole
    min_z_range: Tuple[float, float] = (0.0, 0.0)  # m, drawn per episode, (0, 0) = min_z
    hole_prob: Tuple[float, float] = (0.0, 0.01)  # per pixel and frame
    blob_prob: Tuple[float, float] = (0.0, 0.3)
    blob_count: int = 2
    blob_size_px: Tuple[float, float] = (1.0, 6.0)
    shadow_scale: Tuple[float, float] = (0.8, 1.5)
    shadow_search_px: int = 6
    shadow_rule: str = "probability"
    shadow_threshold: Tuple[float, float] = (0.35, 0.65)
    hole_free_prob: float = 0.0
    robot_hole_m: Tuple[float, float] = (0.0, 0.0)  # m, nearer robot pixels read as holes
    left_band: bool = False
    left_band_px: Tuple[float, float] = (0.0, 0.0)
    edge_blur_px_per_m: Tuple[float, float] = (0.0, 0.0)
    range_bias_frac: Tuple[float, float] = (0.0, 0.0)
    range_bias_wave: Tuple[float, float] = (0.0, 0.0)  # amplitude of the wavy bands, 1/m
    range_bias_wavelength_px: Tuple[float, float] = (6.0, 14.0)
    material_hole_prob: Tuple[Tuple[str, float, float], ...] = ()  # (group, low, high) hole rate
    # Far edge: the far part of a small top surface reads the depth of the surface behind it
    far_edge_prob: float = 0.0
    far_edge_band_m: Tuple[float, float] = (0.0, 0.24)
    far_edge_ramp: float = 2.0
    far_edge_jump_m: Tuple[float, float] = (0.1, 0.3)
    far_edge_max_top_m: float = 0.75
    far_edge_search_px: int = 16
    occluder_prob: float = 0.0
    occluder_count: Tuple[int, int] = (1, 3)
    occluder_top_share: float = 0.6
    occluder_width_px: Tuple[float, float] = (1.0, 4.0)
    occluder_halo_px: Tuple[float, float] = (1.0, 3.0)
    occluder_halo_other: float = 0.0
    occluder_left_share: float = 0.75
    occluder_depth_m: Tuple[float, float] = (0.05, 0.19)
    occluder_bend_px: float = 6.0
    occluder_period_s: Tuple[float, float] = (0.5, 2.0)
    occluder_sway_px: float = 4.0
    occluder_swing_deg: float = 10.0
    occluder_fade_prob: float = 0.5
    occluder_core_hole: Tuple[float, float] = (0.0, 0.4)
    occluder_ragged_px: float = 0.8
    occluder_blob_prob: float = 0.3
    occluder_blob_px: Tuple[float, float] = (1.5, 4.0)
    # View blocker: a flat surface covers the lower part of the image for random time windows
    blocker_prob: float = 0.0
    blocker_on_s: Tuple[float, float] = (1.0, 4.0)
    blocker_off_s: Tuple[float, float] = (1.0, 4.0)
    blocker_height: Tuple[float, float] = (0.25, 0.5)
    blocker_width: Tuple[float, float] = (0.4, 0.9)
    blocker_depth_m: Tuple[float, float] = (0.25, 0.45)
    blocker_max_share: float = 0.5
    # Blind stretches: the image is all holes for a part of the walk
    blind_prob: float = 0.0
    blind_count: Tuple[int, int] = (1, 3)
    blind_lead_m: Tuple[float, float] = (0.5, 1.5)
    blind_max_s: float = 3.0
    blind_move_speed: float = 0.1
    blind_pass_m: float = 0.25
    blind_far_m: Optional[float] = None
    blind_home_share: float = 0.5
    blind_count_all: bool = False
    fly_prob: Tuple[float, float] = (0.0, 0.1)  # per frame and pixel next to a depth jump
    fly_jump_m: float = 0.1
    latency_frames: Tuple[int, int] = (0, 2)
    drop_prob: Tuple[float, float] = (0.0, 0.1)
    stall_rate: Tuple[float, float] = (0.0, 0.0)
    stall_s: Tuple[float, float] = (0.1, 1.5)
    latency_steps: Tuple[int, int] = (0, 0)  # control steps, replaces latency_frames
    robot_drop_prob: Tuple[float, float] = (0.0, 0.0)
    edge_snap_ratio: Tuple[float, float] = (0.0, 0.0)
    fatten_prob: Tuple[float, float] = (0.0, 0.0)

    _INTEGER_PAIRS = ("latency_frames", "occluder_count", "blind_count", "latency_steps")

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "DepthNoiseSpec":
        return _spec_from_params(cls, params, "depth_noise")

    def check(self) -> None:
        for group, low, high in self.material_hole_prob:
            if group not in MATERIAL_GROUPS or not 0.0 <= low <= high <= 1.0:
                raise ValueError(f"depth_noise: material_hole_prob {group}: a group of {MATERIAL_GROUPS} and 0 <= low <= high <= 1, got {(low, high)}")
        for name in ("hole_prob", "blob_prob", "fly_prob", "drop_prob", "correlated", "robot_drop_prob", "fatten_prob"):
            low, high = getattr(self, name)
            if not 0.0 <= low <= high <= 1.0:
                raise ValueError(f"depth_noise: {name} must lie in [0, 1], got {(low, high)}")
        if not 0.0 <= self.stall_rate[0] <= self.stall_rate[1] or not 0.0 < self.stall_s[0] <= self.stall_s[1]:
            raise ValueError("depth_noise: stall_rate needs 0 <= low <= high (stalls per second) and stall_s 0 < low <= high (s), "
                             f"got {self.stall_rate} and {self.stall_s}")
        if self.latency_frames[0] < 0:
            raise ValueError(f"depth_noise: latency_frames must be >= 0, got {self.latency_frames}")
        if self.latency_steps[0] < 0:
            raise ValueError(f"depth_noise: latency_steps must be >= 0, got {self.latency_steps}")
        if self.latency_steps[1] > 0 and tuple(self.latency_frames) != (0, 0):
            raise ValueError(f"depth_noise: latency_steps (control steps) replaces latency_frames: set latency_frames [0, 0], got "
                             f"latency_frames {self.latency_frames} with latency_steps {self.latency_steps}")
        if self.k[0] < 0.0 or self.baseline_m <= 0.0 or self.stream_width <= 0 or self.subpixel < 0.0:
            raise ValueError("depth_noise: k, baseline_m, stream_width and subpixel must be positive (subpixel may be 0)")
        if self.focal_scale[0] <= 0.0 or self.correlation_px < 1 or self.shadow_search_px < 0 or self.blob_count < 0:
            raise ValueError("depth_noise: focal_scale > 0, correlation_px >= 1, shadow_search_px >= 0, blob_count >= 0")
        if self.shadow_rule not in ("probability", "threshold"):
            raise ValueError(f"depth_noise: shadow_rule must be 'probability' or 'threshold', got {self.shadow_rule!r}")
        if self.robot_hole_m[0] < 0.0:
            raise ValueError(f"depth_noise: robot_hole_m must be >= 0, got {self.robot_hole_m}")
        if self.min_z_range[1] > 0.0 and not 0.0 <= self.min_z_range[0] <= self.min_z_range[1]:
            raise ValueError(f"depth_noise: min_z_range must be [low, high] with 0 <= low <= high, got {self.min_z_range}")
        if self.edge_blur_px_per_m[0] < 0.0 or self.range_bias_wave[0] < 0.0 or self.range_bias_wavelength_px[0] <= 0.0:
            raise ValueError("depth_noise: edge_blur_px_per_m and range_bias_wave must be >= 0, range_bias_wavelength_px > 0")
        if not -0.2 <= self.range_bias_frac[0] <= self.range_bias_frac[1] <= 0.2:
            raise ValueError(f"depth_noise: range_bias_frac must lie in [-0.2, 0.2], got {self.range_bias_frac}")
        if not 0.0 <= self.far_edge_prob <= 1.0 or self.far_edge_band_m[0] < 0.0 or self.far_edge_ramp <= 0.0:
            raise ValueError(f"depth_noise: far_edge_prob must lie in [0, 1], far_edge_band_m be >= 0 and far_edge_ramp > 0, got "
                             f"{self.far_edge_prob}, {self.far_edge_band_m}, {self.far_edge_ramp}")
        if self.far_edge_jump_m[0] < 0.0 or self.far_edge_max_top_m <= 0.0 or self.far_edge_search_px < 1:
            raise ValueError(f"depth_noise: far_edge_jump_m >= 0, far_edge_max_top_m > 0 and far_edge_search_px >= 1, got "
                             f"{self.far_edge_jump_m}, {self.far_edge_max_top_m}, {self.far_edge_search_px}")
        if not 0.0 <= self.occluder_prob <= 1.0 or self.occluder_count[0] < 0 or self.occluder_count[1] < max(1, self.occluder_count[0]):
            raise ValueError(f"depth_noise: occluder_prob must lie in [0, 1] and occluder_count be 0 <= low <= high, high >= 1, got "
                             f"{self.occluder_prob}, {self.occluder_count}")
        for name in ("occluder_top_share", "occluder_left_share", "occluder_fade_prob", "occluder_blob_prob", "occluder_halo_other"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"depth_noise: {name} must lie in [0, 1], got {getattr(self, name)}")
        if (self.occluder_width_px[0] <= 0.0 or self.occluder_halo_px[0] < 0.0 or self.occluder_depth_m[0] <= 0.0
                or self.occluder_period_s[0] <= 0.0 or self.occluder_blob_px[0] <= 0.0
                or not 0.0 <= self.occluder_core_hole[0] <= self.occluder_core_hole[1] <= 1.0
                or min(self.occluder_bend_px, self.occluder_sway_px, self.occluder_swing_deg, self.occluder_ragged_px) < 0.0):
            raise ValueError("depth_noise: occluder_width_px, occluder_depth_m, occluder_period_s and occluder_blob_px must be > 0, "
                             "occluder_halo_px, occluder_bend_px, occluder_sway_px, occluder_swing_deg and occluder_ragged_px >= 0, "
                             "occluder_core_hole in [0, 1]")
        if (not 0.0 <= self.blocker_prob <= 1.0 or self.blocker_on_s[0] <= 0.0 or self.blocker_off_s[0] <= 0.0
                or not 0.0 < self.blocker_height[0] <= self.blocker_height[1] <= 1.0
                or not 0.0 < self.blocker_width[0] <= self.blocker_width[1] <= 1.0
                or self.blocker_depth_m[0] <= 0.0 or not 0.0 < self.blocker_max_share <= 1.0):
            raise ValueError("depth_noise: blocker_prob in [0, 1], blocker_on_s / blocker_off_s / blocker_depth_m > 0, blocker_height / "
                             f"blocker_width in (0, 1] and blocker_max_share in (0, 1], got {self.blocker_prob}, {self.blocker_on_s}, "
                             f"{self.blocker_off_s}, {self.blocker_height}, {self.blocker_width}, {self.blocker_depth_m}, {self.blocker_max_share}")
        if (not 0.0 <= self.blind_prob <= 1.0 or not 1 <= self.blind_count[0] <= self.blind_count[1]
                or not 0.0 < self.blind_lead_m[0] <= self.blind_lead_m[1] or self.blind_max_s <= 0.0 or self.blind_move_speed < 0.0
                or self.blind_pass_m < 0.0):
            raise ValueError("depth_noise: blind_prob in [0, 1], blind_count 1 <= low <= high, blind_lead_m 0 < low <= high, blind_max_s > 0, "
                             f"blind_move_speed and blind_pass_m >= 0, got {self.blind_prob}, {self.blind_count}, {self.blind_lead_m}, "
                             f"{self.blind_max_s}, {self.blind_move_speed}, {self.blind_pass_m}")
        if not 0.0 <= self.blind_home_share <= 1.0:
            raise ValueError(f"depth_noise: blind_home_share must lie in [0, 1], got {self.blind_home_share}")
        if self.blind_far_m is not None and not self.blind_far_m > 0.0:
            raise ValueError(f"depth_noise: blind_far_m must be None (the whole image) or > 0 m, got {self.blind_far_m}")
        if not 0.0 <= self.edge_snap_ratio[0] <= self.edge_snap_ratio[1] <= 0.5:
            raise ValueError(f"depth_noise: edge_snap_ratio must lie in [0, 0.5], got {self.edge_snap_ratio}")
        if not 0.0 <= self.hole_free_prob <= 1.0 or self.shadow_scale[0] < 0.0:
            raise ValueError(f"depth_noise: hole_free_prob must lie in [0, 1] and shadow_scale be >= 0, got {self.hole_free_prob}, {self.shadow_scale}")

    @property
    def buffer_frames(self) -> int:
        return int(self.latency_frames[1]) + 1

    @property
    def latency_in_steps(self) -> bool:
        return int(self.latency_steps[1]) > 0

    def ring_frames(self, decimation: int) -> int:
        """Return the frames to store when the camera renders every decimation control steps."""
        if not self.latency_in_steps:
            return self.buffer_frames
        if int(decimation) < 1:
            raise ValueError(f"depth_noise: the camera's decimation must be >= 1, got {decimation}")
        return -(-int(self.latency_steps[1]) // int(decimation)) + 1


APPEARANCE_GROUPS = ("floor", "platforms", "stones", "stairs", "walls", "boxes", "obstacles", "robot", "background")

# HSV ranges (h_low, h_high, s_low, s_high, v_low, v_high), hue in turns
_CONCRETE = (0.0, 1.0, 0.0, 0.06, 0.35, 0.75)
_ASPHALT = (0.0, 1.0, 0.0, 0.05, 0.12, 0.28)
_STONE = (0.05, 0.12, 0.05, 0.25, 0.30, 0.70)
_SANDSTONE = (0.08, 0.13, 0.25, 0.45, 0.55, 0.85)
_WOOD = (0.06, 0.10, 0.35, 0.65, 0.28, 0.62)
_TILE = (0.05, 0.12, 0.08, 0.30, 0.50, 0.85)
_CARPET = (0.0, 1.0, 0.12, 0.40, 0.18, 0.50)
_DIRT = (0.07, 0.10, 0.30, 0.50, 0.22, 0.45)
_RUBBER = (0.0, 1.0, 0.0, 0.10, 0.08, 0.22)
_PAINT = (0.0, 1.0, 0.02, 0.20, 0.65, 0.95)
_BRICK = (0.00, 0.05, 0.40, 0.60, 0.33, 0.58)
_CARDBOARD = (0.07, 0.11, 0.35, 0.60, 0.45, 0.75)
_PLASTIC = (0.0, 1.0, 0.0, 0.10, 0.55, 0.92)
_BLACK = (0.0, 1.0, 0.0, 0.10, 0.04, 0.18)
_MUTED = (0.0, 1.0, 0.18, 0.45, 0.35, 0.70)
_SKY = (0.55, 0.65, 0.05, 0.35, 0.60, 0.95)
_HAZE = (0.0, 1.0, 0.0, 0.08, 0.45, 0.90)
_SATURATED = (0.0, 1.0, 0.65, 1.00, 0.55, 1.00)
_GARISH = (0.0, 1.0, 0.60, 1.00, 0.40, 0.90)
PALETTES = {
    "train": {
        "floor": (_CONCRETE, _ASPHALT, _TILE, _CARPET, _WOOD, _DIRT),
        "platforms": (_CONCRETE, _STONE, _SANDSTONE, _WOOD),
        "stones": (_CONCRETE, _STONE, _SANDSTONE, _WOOD, _RUBBER),
        "stairs": (_CONCRETE, _WOOD, _CARPET, _STONE),
        "walls": (_PAINT, _CONCRETE, _BRICK, _WOOD),
        "boxes": (_CARDBOARD, _CARDBOARD, _PLASTIC, _BLACK),
        "obstacles": (_WOOD, _PLASTIC, _BLACK, _MUTED),
        "robot": ((0.0, 0.0, 0.0, 0.0, 1.0, 1.0),),  # unused, the robot keeps its colours
        "background": (_SKY, _HAZE),
    },
    "ood": {
        "floor": (_GARISH,),
        "platforms": (_SATURATED,),
        "stones": (_SATURATED,),
        "stairs": (_SATURATED,),
        "walls": (_SATURATED,),
        "boxes": (_SATURATED,),
        "obstacles": (_SATURATED,),
        "robot": ((0.0, 0.0, 0.0, 0.0, 1.0, 1.0),),
        "background": (_GARISH,),
    },
}


@dataclasses.dataclass(frozen=True)
class RgbNoiseSpec:
    """Parameters of the colour noise model. A (low, high) pair is a uniform draw per episode."""

    appearance: str = "materials"
    palette: str = "train"
    instance_hue: Tuple[float, float] = (-0.015, 0.015)  # turns
    instance_saturation: Tuple[float, float] = (0.9, 1.1)
    instance_value: Tuple[float, float] = (0.92, 1.08)
    robot_value: Tuple[float, float] = (0.95, 1.05)
    texture_amplitude: Tuple[float, float] = (0.0, 0.25)
    texture_cell_m: Tuple[float, float] = (0.15, 0.6)
    light_elevation_deg: Tuple[float, float] = (25.0, 90.0)
    light_azimuth_deg: Tuple[float, float] = (0.0, 360.0)
    light_intensity: Tuple[float, float] = (0.6, 1.2)
    light_temperature_k: Tuple[float, float] = (3000.0, 7500.0)
    ambient: Tuple[float, float] = (0.15, 0.45)
    # Only with appearance uniform
    colour_mix: Tuple[float, float] = (1.0, 1.0)
    diffuse: Tuple[float, float] = (0.4, 0.8)
    exposure: Tuple[float, float] = (0.6, 1.5)
    white_balance: Tuple[float, float] = (0.9, 1.1)
    gamma: Tuple[float, float] = (0.8, 1.25)
    saturation: Tuple[float, float] = (0.7, 1.3)
    hue: Tuple[float, float] = (-0.02, 0.02)  # turns
    contrast: Tuple[float, float] = (0.8, 1.2)
    brightness: Tuple[float, float] = (-0.08, 0.08)
    blur_px: Tuple[float, float] = (0.0, 1.0)
    shift_x_px: Tuple[int, int] = (-2, 2)  # shift of colour against depth, policy pixels
    shift_y_px: Tuple[int, int] = (-1, 1)
    colour_fov_deg: Optional[Tuple[float, float]] = (69.4, 42.5)  # (horizontal, vertical), None = depth's
    flicker: float = 0.02  # std of the per-frame exposure gain
    noise_std: Tuple[float, float] = (0.0, 0.02)
    levels: int = 255  # quantisation levels, 0 = off

    _INTEGER_PAIRS = ("shift_x_px", "shift_y_px")

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> "RgbNoiseSpec":
        return _spec_from_params(cls, params, "rgb_noise")

    def check(self) -> None:
        if self.appearance not in ("materials", "uniform"):
            raise ValueError(f"rgb_noise: appearance must be 'materials' or 'uniform', got {self.appearance!r}")
        if self.palette not in PALETTES:
            raise ValueError(f"rgb_noise: palette must be one of {sorted(PALETTES)}, got {self.palette!r}")
        low, high = self.colour_mix
        if not 0.0 <= low <= high <= 1.0:
            raise ValueError(f"rgb_noise: colour_mix must lie in [0, 1], got {self.colour_mix}")
        if self.exposure[0] <= 0.0 or self.gamma[0] <= 0.0 or self.white_balance[0] <= 0.0 or self.blur_px[0] < 0.0:
            raise ValueError("rgb_noise: exposure, gamma and white_balance must be positive, blur_px >= 0")
        if self.texture_cell_m[0] <= 0.0 or self.light_temperature_k[0] < 1000.0 or self.light_temperature_k[1] > 40000.0:
            raise ValueError("rgb_noise: texture_cell_m > 0 and light_temperature_k within [1000, 40000] K")
        if self.colour_fov_deg is not None and not all(0.0 < v < 180.0 for v in self.colour_fov_deg):
            raise ValueError(f"rgb_noise: colour_fov_deg must be two angles in (0, 180), got {self.colour_fov_deg}")


MATERIAL_GROUPS = ("other", "floor", "mats", "posts", "handles", "grid", "walls", "stairs", "pillars", "robot")


def _spec_from_params(cls, params: Mapping[str, Any], label: str):
    if not isinstance(params, Mapping):
        raise ValueError(f"camera_depth {label} must be a dict (or null), got {type(params).__name__}")
    fields = {field.name: field for field in dataclasses.fields(cls)}
    unknown = sorted(set(params) - set(fields))
    if unknown:
        raise ValueError(f"camera_depth {label}: unknown keys {unknown}; the model's keys are {sorted(fields)}")
    values = {}
    for name, value in params.items():
        default = fields[name].default
        if value is None:
            values[name] = None
        elif name == "material_hole_prob":
            if not isinstance(value, Mapping):
                raise ValueError(f"camera noise: {label}.{name} must be {{group: [low, high]}}, got {value!r}")
            values[name] = tuple((str(g), *_pair(v, f"{label}.{name}.{g}")) for g, v in sorted(value.items()))
        elif name == "colour_fov_deg":
            if len(value) != 2:
                raise ValueError(f"camera noise: {label}.{name} must be [horizontal, vertical] degrees, got {value!r}")
            values[name] = (float(value[0]), float(value[1]))
        elif isinstance(default, tuple):
            values[name] = _pair(value, f"{label}.{name}", integer=name in cls._INTEGER_PAIRS)
        elif isinstance(default, str):
            values[name] = str(value)
        elif isinstance(default, bool):
            values[name] = bool(value)
        elif isinstance(default, int):
            values[name] = int(value)
        else:
            values[name] = float(value)
    spec = cls(**values)
    spec.check()
    return spec


def as_dict(spec: Any) -> Dict[str, Any]:
    out = {}
    for field in dataclasses.fields(spec):
        value = getattr(spec, field.name)
        if field.name == "material_hole_prob":
            out[field.name] = {g: [lo, hi] for g, lo, hi in value}
            continue
        out[field.name] = list(value) if isinstance(value, tuple) else value
    return out


# Field groups that the default depth model leaves out. They are off by default.
DEPTH_FIELDS_ROBOT_HOLE = ("robot_hole_m", "left_band", "left_band_px")
DEPTH_FIELDS_RANGE_BIAS = ("edge_blur_px_per_m", "range_bias_frac", "range_bias_wave", "range_bias_wavelength_px",
                     "material_hole_prob")
DEPTH_FIELDS_FAR_EDGE = ("far_edge_prob", "far_edge_band_m", "far_edge_ramp", "far_edge_jump_m", "far_edge_max_top_m", "far_edge_search_px")
DEPTH_FIELDS_OCCLUDER = ("occluder_prob", "occluder_count", "occluder_top_share", "occluder_width_px", "occluder_halo_px", "occluder_halo_other",
                       "occluder_left_share", "occluder_depth_m", "occluder_bend_px", "occluder_period_s", "occluder_sway_px",
                       "occluder_swing_deg", "occluder_fade_prob", "occluder_core_hole", "occluder_ragged_px", "occluder_blob_prob",
                       "occluder_blob_px")
DEPTH_FIELDS_BLOCKER = ("blocker_prob", "blocker_on_s", "blocker_off_s", "blocker_height", "blocker_width", "blocker_depth_m",
                       "blocker_max_share")
DEPTH_FIELDS_BLIND = ("blind_prob", "blind_count", "blind_lead_m", "blind_max_s", "blind_move_speed", "blind_pass_m")
DEPTH_FIELDS_BLIND_FAR = ("blind_far_m",)
DEPTH_FIELDS_BLIND_HOME = ("blind_home_share", "blind_count_all")
DEPTH_FIELDS_MIN_Z = ("min_z_range",)
DEPTH_FIELDS_LATENCY = ("latency_steps",)
DEPTH_FIELDS_ROBOT_DROP = ("robot_drop_prob", "edge_snap_ratio", "fatten_prob")
DEPTH_FIELDS_STALL = ("stall_rate", "stall_s")
DEPTH_FIELDS_AFTER_FREEZE = ("shadow_rule", "shadow_threshold", "hole_free_prob", *DEPTH_FIELDS_ROBOT_HOLE, *DEPTH_FIELDS_RANGE_BIAS,
                             *DEPTH_FIELDS_FAR_EDGE, *DEPTH_FIELDS_OCCLUDER, *DEPTH_FIELDS_BLOCKER, *DEPTH_FIELDS_BLIND,
                             *DEPTH_FIELDS_BLIND_FAR, *DEPTH_FIELDS_BLIND_HOME, *DEPTH_FIELDS_MIN_Z, *DEPTH_FIELDS_LATENCY, *DEPTH_FIELDS_ROBOT_DROP,
                             *DEPTH_FIELDS_STALL)
DEPTH_FIELDS_AFTER_COMPONENTS = ("hole_free_prob", *DEPTH_FIELDS_ROBOT_HOLE, *DEPTH_FIELDS_RANGE_BIAS, *DEPTH_FIELDS_FAR_EDGE,
                                 *DEPTH_FIELDS_OCCLUDER, *DEPTH_FIELDS_BLOCKER, *DEPTH_FIELDS_BLIND, *DEPTH_FIELDS_BLIND_FAR,
                                 *DEPTH_FIELDS_BLIND_HOME, *DEPTH_FIELDS_MIN_Z, *DEPTH_FIELDS_LATENCY, *DEPTH_FIELDS_ROBOT_DROP,
                                 *DEPTH_FIELDS_STALL)
FAR_EDGE_LAB_FIT = {"far_edge_prob": 0.8, "far_edge_band_m": [0.0, 0.24], "far_edge_ramp": 2.0, "far_edge_jump_m": [0.1, 0.3],
                    "far_edge_max_top_m": 0.75, "far_edge_search_px": 16}
D435_DEPTH_NOISE = {key: value for key, value in as_dict(DepthNoiseSpec()).items() if key not in DEPTH_FIELDS_AFTER_FREEZE}
D435_RGB_NOISE = as_dict(RgbNoiseSpec())
OOD_LIGHT = {"light_intensity": (0.25, 0.45), "light_temperature_k": (1900.0, 2600.0), "ambient": (0.05, 0.12)}
D435_RGB_NOISE_OOD = as_dict(RgbNoiseSpec(palette="ood", **OOD_LIGHT))
D435_RGB_NOISE_OOD_COLOUR = as_dict(RgbNoiseSpec(palette="ood"))
D435_RGB_NOISE_OOD_LIGHT = as_dict(RgbNoiseSpec(**OOD_LIGHT))
D435_RGB_NOISE_V2 = {**D435_RGB_NOISE, "noise_std": [0.0, 0.005]}
D435_RGB_NOISE_OOD_V2 = {**D435_RGB_NOISE_OOD, "noise_std": [0.0, 0.005]}


def _doubled(value: Tuple[float, float], cap: float | None = None) -> Tuple[float, float]:
    low, high = 2.0 * value[0], 2.0 * value[1]
    return (low, high) if cap is None else (min(low, cap), min(high, cap))


_DEPTH = DepthNoiseSpec()
D435_DEPTH_NOISE_2X = {key: value for key, value in as_dict(dataclasses.replace(
    _DEPTH, k=_doubled(_DEPTH.k), bias_px=_doubled(_DEPTH.bias_px), hole_prob=_doubled(_DEPTH.hole_prob, 1.0),
    blob_prob=_doubled(_DEPTH.blob_prob, 1.0), fly_prob=_doubled(_DEPTH.fly_prob, 1.0), drop_prob=_doubled(_DEPTH.drop_prob, 1.0))).items()
    if key not in DEPTH_FIELDS_AFTER_FREEZE}
_SILENT = dict(pitch_deg=(0.0, 0.0), yaw_deg=(0.0, 0.0), roll_deg=(0.0, 0.0), offset_m=(0.0, 0.0), focal_scale=(1.0, 1.0),
               principal_px=(0.0, 0.0), k=(0.0, 0.0), correlated=(0.0, 0.0), bias_px=(0.0, 0.0), subpixel=0.0, min_z=0.0,
               hole_prob=(0.0, 0.0), blob_prob=(0.0, 0.0), shadow_search_px=0, fly_prob=(0.0, 0.0), latency_frames=(0, 0),
               drop_prob=(0.0, 0.0))
DEPTH_COMPONENTS = {
    "geometry": ("pitch_deg", "yaw_deg", "roll_deg", "offset_m", "focal_scale", "principal_px"),
    "stereo": ("k", "correlated", "bias_px", "subpixel"),
    "holes": ("min_z", "hole_prob", "blob_prob", "shadow_search_px"),
    "edges": ("fly_prob",),
    "time": ("latency_frames", "drop_prob"),
}


def depth_component(name: str) -> Dict[str, Any]:
    """Return the default depth model with only the component name switched on."""
    on = DEPTH_COMPONENTS[name] if name in DEPTH_COMPONENTS else DEPTH_HOLE_PARTS[name]
    fields = {key: value for key, value in _SILENT.items() if key not in on}
    return {key: value for key, value in as_dict(dataclasses.replace(_DEPTH, **fields)).items() if key not in DEPTH_FIELDS_AFTER_COMPONENTS}


BAND_WIDTH_MODELS = {
    "d435_bands_half": {"shadow_scale": [0.4, 0.75]},
    "d435_bands_double": {"shadow_scale": [1.6, 3.0], "shadow_search_px": 12},
    "d435_no_bands": {"shadow_search_px": 0},
}


D435_DEPTH_NOISE_WIDE_BANDS = {**D435_DEPTH_NOISE, "shadow_scale": [0.4, 3.0], "shadow_search_px": 12}
D435_DEPTH_NOISE_HOLES_FROM_ZERO = {**D435_DEPTH_NOISE, "shadow_scale": [0.0, 1.5], "hole_free_prob": 0.15}
D435_DEPTH_NOISE_HOLES_FROM_ZERO_WIDE = {**D435_DEPTH_NOISE_HOLES_FROM_ZERO, "shadow_scale": [0.0, 3.0], "shadow_search_px": 12}
D435_DEPTH_NOISE_HOLES_FROM_ZERO_LAG4 = {**D435_DEPTH_NOISE_HOLES_FROM_ZERO, "latency_frames": [0, 4]}
D435_DEPTH_NOISE_HOLES_FROM_ZERO_WIDE_LAG4 = {**D435_DEPTH_NOISE_HOLES_FROM_ZERO_WIDE, "latency_frames": [0, 4]}


HOLE_RATE_SCALES = {"d435_holes0": 0.0, "d435_holes05": 0.5, "d435_holes15": 1.5}


def holes_scaled(scale: float) -> Dict[str, Any]:
    base = D435_DEPTH_NOISE
    return {**base, "shadow_scale": [base["shadow_scale"][0] * scale, base["shadow_scale"][1] * scale],
            "shadow_search_px": max(int(base["shadow_search_px"]), int(math.ceil(base["shadow_search_px"] * scale))),
            "hole_prob": [base["hole_prob"][0] * scale, base["hole_prob"][1] * scale],
            "blob_prob": [base["blob_prob"][0] * scale, min(1.0, base["blob_prob"][1] * scale)]}


LATENCY_MODELS = {f"d435_lag{frames}": frames for frames in (0, 2, 3, 4)}


DEPTH_HOLE_PARTS = {
    "bands": ("shadow_search_px",),
    "dropout": ("min_z", "hole_prob", "blob_prob"),
}


EVAL_CAMERA_MODELS = {
    "d435": (D435_DEPTH_NOISE, D435_RGB_NOISE),
    "ood": (D435_DEPTH_NOISE, D435_RGB_NOISE_OOD),
    "ood_colour": (D435_DEPTH_NOISE, D435_RGB_NOISE_OOD_COLOUR),
    "ood_light": (D435_DEPTH_NOISE, D435_RGB_NOISE_OOD_LIGHT),
    "depth2x": (D435_DEPTH_NOISE_2X, D435_RGB_NOISE),
    "steady_bands": ({**D435_DEPTH_NOISE, "shadow_rule": "threshold"}, D435_RGB_NOISE),
    **{f"only_{name}": (depth_component(name), D435_RGB_NOISE) for name in DEPTH_COMPONENTS},
    **{f"only_{name}": (depth_component(name), D435_RGB_NOISE) for name in DEPTH_HOLE_PARTS},
    **{name: ({**D435_DEPTH_NOISE, **fields}, D435_RGB_NOISE) for name, fields in BAND_WIDTH_MODELS.items()},
    **{name: (holes_scaled(scale), D435_RGB_NOISE) for name, scale in HOLE_RATE_SCALES.items()},
    **{name: ({**D435_DEPTH_NOISE, "latency_frames": [frames, frames]}, D435_RGB_NOISE) for name, frames in LATENCY_MODELS.items()},
    "d435_rgbv2": (D435_DEPTH_NOISE, D435_RGB_NOISE_V2),
    "ood_rgbv2": (D435_DEPTH_NOISE, D435_RGB_NOISE_OOD_V2),
}




def specs_from_params(params: Mapping[str, Any]) -> Tuple[Optional[DepthNoiseSpec], Optional[RgbNoiseSpec]]:
    depth = params.get(DEPTH_NOISE_PARAM)
    rgb = params.get(RGB_NOISE_PARAM)
    return (None if depth is None else DepthNoiseSpec.from_params(depth),
            None if rgb is None else RgbNoiseSpec.from_params(rgb))


CAMERA_NOISE_CHOICES = ("checkpoint", "off", *EVAL_CAMERA_MODELS)
CAMERA_NOISE_HELP = ("the head camera's sim-to-real noise (envs/jax/camera_noise.py) for this evaluation: as the checkpoint trained "
                     "(default), off (the actor's camera term without depth_noise / rgb_noise), or a named model of "
                     "camera_noise_spec.EVAL_CAMERA_MODELS: d435 (the defaults), ood (the held-out appearance set: saturated colours "
                     "and a dim warm light), ood_colour / ood_light (its halves), depth2x (every depth-noise magnitude doubled); "
                     "rgb_noise applies to an RGB-D term only. JAX environment only")


def with_camera_noise(config, mode: str):
    """Return the config with the camera noise of the actor set to mode: off or a named model."""
    groups = dict(config.observation.groups)
    actor = groups["actor_obs"]
    term = actor.terms.get("camera_depth")
    if term is None:
        return config
    dropped = ("depth_noise", "rgb_noise") + ((NOISE_FROM_ITERATION_PARAM, NOISE_RAMP_ITERATIONS_PARAM, NOISE_LEVEL_FULL_PARAM) if mode == "off" else ())
    params = {key: value for key, value in term.params.items() if key not in dropped}
    if mode != "off":
        depth_noise, rgb_noise = EVAL_CAMERA_MODELS[mode]
        params["depth_noise"] = depth_noise
        if params.get("rgb"):
            params["rgb_noise"] = rgb_noise
    groups["actor_obs"] = dataclasses.replace(actor, terms={**actor.terms, "camera_depth": dataclasses.replace(term, params=params)})
    return dataclasses.replace(config, observation=dataclasses.replace(config.observation, groups=groups))


def with_camera_view(config, pitch_deg=None, yaw_deg=None, return_pitch_deg=None):
    """Turn the actor's camera in the config. return_pitch_deg acts only on the way back."""
    groups = dict(config.observation.groups)
    actor = groups["actor_obs"]
    term = actor.terms.get("camera_depth")
    if term is None:
        raise ValueError("the views cells turn the actor's camera: this config's actor has no camera_depth term")
    params = dict(term.params)
    if pitch_deg is not None or yaw_deg is not None:
        if params.get("depth_noise") is None:
            raise ValueError("a fixed view pins the depth noise model's extrinsic draw: the camera term has no depth_noise")
        noise = dict(params["depth_noise"])
        if pitch_deg is not None:
            noise["pitch_deg"] = [float(pitch_deg), float(pitch_deg)]
        if yaw_deg is not None:
            noise["yaw_deg"] = [float(yaw_deg), float(yaw_deg)]
        params["depth_noise"] = noise
    if return_pitch_deg is not None:
        if params.get("depth_noise") is None:
            raise ValueError("the return-only view turns the depth noise model's extrinsic rotation: the camera term has no depth_noise")
        params["return_pitch_deg"] = float(return_pitch_deg)
    groups["actor_obs"] = dataclasses.replace(actor, terms={**actor.terms, "camera_depth": dataclasses.replace(term, params=params)})
    return dataclasses.replace(config, observation=dataclasses.replace(config.observation, groups=groups))


def camera_noise_of(config) -> str:
    """Return the actor's camera noise model: off, a model name, depth or depth+rgb."""
    term = config.observation.groups["actor_obs"].terms.get("camera_depth")
    params = {} if term is None else term.params
    models = [name for name, key in (("depth", "depth_noise"), ("rgb", "rgb_noise")) if params.get(key) is not None]
    if not models:
        return "off"
    for name, (depth_noise, rgb_noise) in EVAL_CAMERA_MODELS.items():
        if _same(params.get("depth_noise"), depth_noise) and (params.get("rgb_noise") is None or _same(params.get("rgb_noise"), rgb_noise)):
            return name + ("+rgb" if params.get("rgb_noise") is not None else "")
    return "+".join(models)


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    for cls in (DepthNoiseSpec, RgbNoiseSpec):
        try:
            return cls.from_params(a) == cls.from_params(b)
        except ValueError:
            continue
    return False


