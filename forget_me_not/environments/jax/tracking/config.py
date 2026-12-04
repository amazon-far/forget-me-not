from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Tuple

from holosoma.config_types.command import MotionConfig, NoiseToInitialPoseConfig

WBT_ENV_CLASS = "holosoma.envs.wbt.wbt_manager.WholeBodyTrackingManager"
MOTION_COMMAND = "motion_command"
TRACKER_PARAMS_KEY = "tracker"

CLIP_MODES = ("forward", "reverse", "round_trip", "out_back")
# A piece of the way back continues from the clip's last pose, or keeps its recorded world pose
BACK_ALIGNS = ("continue", "world")


def is_tracking_config(config: Any) -> bool:
    return str(getattr(config, "env_class", "")) == WBT_ENV_CLASS


def _tracker_params(config: Any) -> dict:
    command = getattr(config, "command", None)
    terms = dict(getattr(command, "setup_terms", None) or {})
    term = terms.get(MOTION_COMMAND)
    return dict((getattr(term, "params", None) or {}).get(TRACKER_PARAMS_KEY) or {}) if term is not None else {}


def is_scene_tracking_config(config: Any) -> bool:
    return is_tracking_config(config) and bool(_tracker_params(config).get("scene"))


def is_xy_tracking_config(config: Any) -> bool:
    return is_scene_tracking_config(config) and bool(_tracker_params(config).get("xy"))


def is_box_tracking_config(config: Any) -> bool:
    if not is_tracking_config(config):
        return False
    command = getattr(config, "command", None)
    terms = dict(getattr(command, "setup_terms", None) or {})
    term = terms.get(MOTION_COMMAND)
    tracker = dict((getattr(term, "params", None) or {}).get(TRACKER_PARAMS_KEY) or {}) if term is not None else {}
    return bool(tracker.get("box"))


@dataclasses.dataclass(frozen=True)
class ClipSpec:
    file: str
    # round_trip stands for stand_s between the two ways, out_back returns over the pieces of back
    mode: str = "forward"
    stand_s: float = 1.0
    name: str | None = None
    start_s: float = 0.0
    end_s: float | None = None
    lead_s: float = 0.0  # hold of the cut's first frame (s)
    chain: int = 1  # copies of the cut clip in a row
    chain_blend_s: float = 0.5
    seam_in_place: bool = True  # seam blends keep the root's own path
    # Pieces of the way back for out_back: mappings with start_s, end_s, file, reverse, align
    back: Tuple[Mapping[str, Any], ...] = ()
    back_blend_s: float = 1.0
    # Pieces that build the clip: mappings with start_s, end_s and optionally file, reverse, chain,
    # extra_yaw_deg, hold_s, wait, carry, chord_deg, or {"pose": "default", "duration_s": s}
    pieces: Tuple[Mapping[str, Any], ...] = ()
    axis: str | None = None  # None, x: the clip's chord along +x
    axis_piece: int = -1
    segment: Tuple[float, float] | None = None  # (start_s, end_s) of the built clip
    segment_stand: bool = False
    no_box: bool = False
    no_obstacles: bool = False
    box_turn_deg: float = 0.0  # 0, 90, -90, 180 about the box up axis

    def __post_init__(self) -> None:
        if self.mode not in CLIP_MODES:
            raise ValueError(f"clip mode must be one of {CLIP_MODES}, got {self.mode!r}")
        if self.mode == "out_back":
            if not self.back:
                raise ValueError("clip mode out_back needs at least one piece in back")
            if self.chain > 1:
                raise NotImplementedError("clip mode out_back with chain > 1 is not built")
            for piece in self.back:
                unknown = set(piece) - {"file", "start_s", "end_s", "reverse", "align"}
                if unknown or "start_s" not in piece or "end_s" not in piece:
                    raise ValueError(f"an out_back piece needs start_s and end_s (and may have file, reverse, align), got {dict(piece)}")
                if float(piece["end_s"]) <= float(piece["start_s"]) or float(piece["start_s"]) < 0.0:
                    raise ValueError(f"an out_back piece's cut [{piece['start_s']}, {piece['end_s']}) is empty or negative")
                if piece.get("align", "continue") not in BACK_ALIGNS:
                    raise ValueError(f"an out_back piece's align must be one of {BACK_ALIGNS}, got {piece.get('align')!r}")
            if self.back_blend_s <= 0.0:
                raise ValueError(f"back_blend_s must be > 0, got {self.back_blend_s}")
        elif self.back:
            raise ValueError(f"back is for clip mode out_back, not {self.mode!r}")
        if self.stand_s < 0.0:
            raise ValueError(f"stand_s must be >= 0, got {self.stand_s}")
        if self.start_s < 0.0 or (self.end_s is not None and self.end_s <= self.start_s):
            raise ValueError(f"clip cut [{self.start_s}, {self.end_s}) is empty or negative")
        if self.lead_s < 0.0:
            raise ValueError(f"lead_s must be >= 0, got {self.lead_s}")
        if self.chain < 1 or self.chain_blend_s < 0.0:
            raise ValueError(f"chain must be >= 1 and chain_blend_s >= 0, got {self.chain}, {self.chain_blend_s}")
        if self.pieces:
            if self.mode == "out_back" or self.chain > 1 or self.start_s > 0.0 or self.end_s is not None:
                raise ValueError("ClipSpec.pieces builds the clip itself: no out_back, chain or cut on the spec")
            for piece in self.pieces:
                if piece.get("pose") is not None:
                    if piece.get("pose") != "default" or float(piece.get("duration_s", 0.0)) <= 0.0 or set(piece) - {"pose", "duration_s", "hold_s"}:
                        raise ValueError(f"a pose piece is {{'pose': 'default', 'duration_s': > 0}} (and may have hold_s), got {dict(piece)}")
                    continue
                unknown = set(piece) - {"file", "start_s", "end_s", "reverse", "chain", "extra_yaw_deg", "hold_s", "wait", "carry", "chord_deg"}
                if unknown or "start_s" not in piece or "end_s" not in piece:
                    raise ValueError(f"a piece needs start_s and end_s (and may have file, reverse, chain, extra_yaw_deg, hold_s, wait), got {dict(piece)}")
                if float(piece["end_s"]) <= float(piece["start_s"]) or float(piece["start_s"]) < 0.0:
                    raise ValueError(f"a piece's cut [{piece['start_s']}, {piece['end_s']}) is empty or negative")
                if int(piece.get("chain", 1)) < 1 or float(piece.get("hold_s", 0.0)) < 0.0:
                    raise ValueError(f"a piece's chain must be >= 1 and hold_s >= 0, got {dict(piece)}")
            if sum(bool(piece.get("wait")) for piece in self.pieces) > 1:
                raise ValueError("at most one piece is the wait")
            if any(piece.get("wait") for piece in self.pieces) and self.mode != "forward":
                raise ValueError("a wait piece makes the clip's stand itself: mode must be forward")
        if self.segment is not None and (len(self.segment) != 2 or float(self.segment[1]) <= float(self.segment[0]) or float(self.segment[0]) < 0.0):
            raise ValueError(f"ClipSpec.segment must be (start_s, end_s) with 0 <= start_s < end_s, got {self.segment!r}")
        if self.segment_stand and (self.segment is None or not any(piece.get("wait") for piece in self.pieces)):
            raise ValueError("ClipSpec.segment_stand needs a segment of a clip with a wait piece")
        if float(self.box_turn_deg) not in (0.0, 90.0, -90.0, 180.0):
            raise ValueError(f"ClipSpec.box_turn_deg must be 0, 90, -90 or 180, got {self.box_turn_deg!r}")
        if self.axis not in (None, "x"):
            raise ValueError(f"ClipSpec.axis must be None or 'x', got {self.axis!r}")

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        stem = self.file.rsplit("/", 1)[-1].removesuffix(".npz")
        return stem if self.mode == "forward" else f"{stem}_{self.mode}"


@dataclasses.dataclass(frozen=True)
class TrackerConfig:
    """Settings of the JAX tracker, read from the tracker params of the motion_command term."""

    motion: MotionConfig
    clips: Tuple[ClipSpec, ...]
    recompute_velocities: bool = True
    # Share of each clip, from its start, in which an episode may start
    start_fraction: float = 1.0
    # chord projects the root on the line of the way out, arc is the walked path length
    place_mode: str = "chord"
    episode_ends_with_clip: bool = True
    # Range (lo, hi) of a stand at the far end that is drawn per episode (s)
    stand_draw_s: Tuple[float, float] | None = None
    # One-second bins over which the failure-weighted start sampler looks ahead, 1 = off
    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8  # decay of the look-ahead per bin
    # even gives environment w the clip w % C, failure weights the clips by their failure rate
    clip_split: str | None = None
    clip_split_floor: float = 0.5  # share of environments spread evenly
    clip_split_alpha: float = 0.001  # rate of the failure average
    frame_storage: str = "full"  # full, fk: root and joints only
    frame_table: str = "constant"
    # Expected library size as {"clips": C, "frames": T}, checked when training starts
    expect_library: Mapping[str, int] | None = None
    start_draw: str = "cdf"
    # Turn the robot at a reset so that its torso heading equals the reference's
    start_yaw_anchor: bool = False
    # Centre and half-width of a constant bias per episode on the actor's base_ang_vel (deg/s)
    gyro_bias_deg_s: Tuple[float, float, float] | None = None
    gyro_bias_range_deg_s: Tuple[float, float, float] | None = None
    # Margin to a box under which a body part's tracking terms fade to 0 at contact (m)
    oaw_margin_m: float | None = None

    @property
    def noise(self) -> NoiseToInitialPoseConfig:
        return self.motion.noise_to_initial_pose


def motion_command_params(config: Any) -> Mapping[str, Any]:
    command = getattr(config, "command", None)
    terms = dict(getattr(command, "setup_terms", None) or {})
    if MOTION_COMMAND not in terms:
        raise ValueError(f"a tracking config needs command.setup_terms[{MOTION_COMMAND!r}]; found {sorted(terms)}")
    return dict(terms[MOTION_COMMAND].params or {})


def _motion_config(value: Any) -> MotionConfig:
    if isinstance(value, MotionConfig):
        return value
    value = dict(value)
    noise = value.get("noise_to_initial_pose")
    if isinstance(noise, Mapping):
        value["noise_to_initial_pose"] = NoiseToInitialPoseConfig(**noise)
    return MotionConfig(**value)


def tracker_config(config: Any) -> TrackerConfig:
    params = motion_command_params(config)
    if "motion_config" not in params:
        raise ValueError("command.setup_terms['motion_command'].params has no 'motion_config'")
    motion = _motion_config(params["motion_config"])
    if motion.motion_dir:
        raise NotImplementedError("motion_config.motion_dir: list the clips in params['tracker']['clips'] instead")
    tracker = dict(params.get(TRACKER_PARAMS_KEY) or {})
    tracker.pop("obstacles", None)
    tracker.pop("box", None)
    tracker.pop("scene", None)
    tracker.pop("xy", None)
    tracker.pop("clip_metrics", None)
    tracker.pop("long_horizon", None)
    tracker.pop("chain_draw", None)
    tracker.pop("gear_ring", None)
    tracker.pop("path_obstacles", None)
    tracker.pop("detour_target", None)
    tracker.pop("free_target", None)
    tracker.pop("place_noise", None)
    tracker.pop("solid_room", None)
    tracker.pop("far_start", None)
    tracker.pop("failstart", None)
    tracker.pop("zgate", None)
    bones_params = tracker.pop("bones", None)
    if tracker.get("stand_draw_s") is not None:
        tracker["stand_draw_s"] = tuple(float(v) for v in tracker["stand_draw_s"])
    for name in ("gyro_bias_deg_s", "gyro_bias_range_deg_s"):
        if tracker.get(name) is not None:
            tracker[name] = tuple(float(v) for v in tracker[name])
    clips = tracker.pop("clips", None)
    if clips:
        def clip_spec(clip):
            fields = dict(clip)
            if "back" in fields:
                fields["back"] = tuple(dict(piece) for piece in fields["back"])
            if "pieces" in fields:
                fields["pieces"] = tuple(dict(piece) for piece in fields["pieces"])
            if fields.get("segment") is not None:
                fields["segment"] = tuple(float(v) for v in fields["segment"])
            return ClipSpec(**fields)

        def many(clip):
            if isinstance(clip, ClipSpec) or not isinstance(clip, Mapping) or "file" in clip or not ({"bones", "bones_chains"} & set(clip)):
                return None
            from forget_me_not.environments.jax.tracking import bones as bones_module

            return bones_module.expand_clip_entry(clip)

        expanded = []
        for clip in clips:
            entries = many(clip)
            if entries is None:
                expanded.append(clip_spec(clip) if not isinstance(clip, ClipSpec) else clip)
            else:
                expanded.extend(clip_spec(entry) for entry in entries)
        clip_specs = tuple(expanded)
    elif bones_params:
        clip_specs = ()
    else:
        clip_specs = (ClipSpec(file=motion.motion_file),)
    if bones_params:
        from forget_me_not.environments.jax.tracking import bones as bones_module

        selection = bones_module.selection_from_params(bones_params)
        clip_specs = clip_specs + tuple(ClipSpec(**fields) for fields in bones_module.clip_dicts(selection))
    unknown = set(tracker) - {field.name for field in dataclasses.fields(TrackerConfig)}
    if unknown:
        raise ValueError(f"unknown tracker settings {sorted(unknown)}")
    result = TrackerConfig(motion=motion, clips=clip_specs, **tracker)
    if not 0.0 <= result.start_fraction <= 1.0:
        raise ValueError(f"tracker.start_fraction must be in [0, 1], got {result.start_fraction}")
    if result.place_mode not in ("chord", "arc"):
        raise ValueError(f"tracker.place_mode must be 'chord' or 'arc', got {result.place_mode!r}")
    if int(result.adaptive_kernel_size) != result.adaptive_kernel_size or result.adaptive_kernel_size < 1 or not result.adaptive_lambda > 0.0:
        raise ValueError(f"tracker.adaptive_kernel_size must be a whole number >= 1 and adaptive_lambda > 0, got "
                         f"{result.adaptive_kernel_size} and {result.adaptive_lambda}")
    if result.clip_split not in (None, "even", "failure"):
        raise ValueError(f"tracker.clip_split must be None, 'even' or 'failure', got {result.clip_split!r}")
    if not (0.0 <= result.clip_split_floor <= 1.0 and 0.0 < result.clip_split_alpha <= 1.0):
        raise ValueError(f"tracker.clip_split_floor must be in [0, 1] and clip_split_alpha in (0, 1], got {result.clip_split_floor}, "
                         f"{result.clip_split_alpha}")
    if result.frame_storage not in ("full", "fk"):
        raise ValueError(f"tracker.frame_storage must be 'full' or 'fk', got {result.frame_storage!r}")
    if result.frame_table not in ("constant", "buffer"):
        raise ValueError(f"tracker.frame_table must be 'constant' or 'buffer', got {result.frame_table!r}")
    if result.start_draw not in ("cdf", "two_stage"):
        raise ValueError(f"tracker.start_draw must be 'cdf' or 'two_stage', got {result.start_draw!r}")
    from forget_me_not.environments.jax import gyro_bias as gyro_bias_module

    # Raises on a malformed gyro bias
    gyro_bias_module.from_degrees(result.gyro_bias_deg_s, result.gyro_bias_range_deg_s)
    if result.frame_storage == "fk" and not result.recompute_velocities:
        raise ValueError("tracker.frame_storage fk computes every velocity from the poses: it needs recompute_velocities")
    if not result.episode_ends_with_clip:
        raise NotImplementedError("tracker.episode_ends_with_clip: false (WBT's resample-without-done) is not ported")
    if result.stand_draw_s is not None:
        lo, hi = result.stand_draw_s
        if not 0.0 <= lo <= hi:
            raise ValueError(f"tracker.stand_draw_s must be 0 <= lo <= hi, got {result.stand_draw_s}")
        short = [clip.label for clip in result.clips
                 if not (clip.segment is not None and not clip.segment_stand)
                 and ((clip.mode not in ("round_trip", "out_back") and not any(piece.get("wait") for piece in clip.pieces)) or clip.stand_s + 1e-9 < hi)]
        if short:
            raise ValueError(f"tracker.stand_draw_s up to {hi} s needs every clip a round trip (or out_back) standing at least that long: {short}")
    return result
