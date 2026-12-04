from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp


DIFFICULTY_KEY = "difficulty"
LEVELS_IN_A_ROW_KEY = "levels_in_a_row"
SUCCESS_RATE_KEY = "success_rate"
FORWARD_SUCCESS_RATE_KEY = "forward_success_rate"

PENALTY_SCALE_KEY = "penalty_scale"
PENALTY_LEVELS_IN_A_ROW_KEY = "penalty_levels_in_a_row"
PENALTY_EPISODE_STEPS_KEY = "penalty_episode_steps"
PENALTY_WALK_SCALE_KEY = "penalty_scale_walk"
PENALTY_WALK_LEVELS_KEY = "penalty_walk_levels_in_a_row"
PENALTY_WALK_STEPS_KEY = "penalty_walk_steps"
PENALTY_WALK_XY_ERROR_KEY = "penalty_walk_xy_error"
PENALTY_WALK_SUCCESS_RATE_KEY = "penalty_walk_success_rate"
WALK_PENALTY_KEYS = (PENALTY_WALK_SCALE_KEY, PENALTY_WALK_LEVELS_KEY, PENALTY_WALK_STEPS_KEY, PENALTY_WALK_XY_ERROR_KEY,
                     PENALTY_WALK_SUCCESS_RATE_KEY)
PENALTY_WALK_OUT_STEPS_KEY = "penalty_walk_out_steps"
PENALTY_WALK_OUT_CLAMPED_KEY = "penalty_walk_out_clamped"
PENALTY_WALK_CLAMPED_SHARE_KEY = "penalty_walk_clamped_share"
PENALTY_EPISODE_XY_ERROR_KEY = "penalty_episode_xy_error"
PENALTY_XY_TRACKING_ERROR_KEY = "penalty_xy_tracking_error"
PENALTY_SUCCESS_RATE_KEY = "penalty_success_rate"

LAST_PUSH_STEP_KEY = "last_push_step"  # time step of the last push, -1 = never

LENGTH_LEVEL_KEY = "corridor_length_level"

REPLAY_KEY = "corridor_replay"
REPLAY_FOLD = 0x5EF1A7
BAND_KEY = "corridor_band"
BAND_FOLD = 0xBA4D

# In the field order of CorridorState
CORRIDOR_STATE_KEYS: Tuple[str, ...] = (
    DIFFICULTY_KEY,
    LEVELS_IN_A_ROW_KEY,
    SUCCESS_RATE_KEY,
    FORWARD_SUCCESS_RATE_KEY,
)

# In the field order of TrackingPenaltyState
TRACKING_PENALTY_STATE_KEYS: Tuple[str, ...] = (
    PENALTY_SCALE_KEY,
    PENALTY_LEVELS_IN_A_ROW_KEY,
    PENALTY_EPISODE_STEPS_KEY,
    PENALTY_EPISODE_XY_ERROR_KEY,
    PENALTY_XY_TRACKING_ERROR_KEY,
    PENALTY_SUCCESS_RATE_KEY,
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class CorridorState:
    difficulty: jax.Array  # [N] in [0, 1]
    levels_in_a_row: jax.Array  # [N] signed streak, successes count up and failures count down
    success_rate: jax.Array  # moving average of finished round trips
    forward_success_rate: jax.Array  # moving average of episodes that reach the goal

    def replace(self, **changes: Any) -> CorridorState:
        return dataclasses.replace(self, **changes)

    def to_internal_state(self) -> Dict[str, jax.Array]:
        return dict(zip(CORRIDOR_STATE_KEYS, (getattr(self, f.name) for f in dataclasses.fields(self))))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TrackingPenaltyState:
    scale: jax.Array
    levels_in_a_row: jax.Array
    episode_steps: jax.Array
    episode_xy_error: jax.Array
    xy_tracking_error: jax.Array
    success_rate: jax.Array

    def replace(self, **changes: Any) -> TrackingPenaltyState:
        return dataclasses.replace(self, **changes)

    def to_internal_state(self) -> Dict[str, jax.Array]:
        return dict(zip(TRACKING_PENALTY_STATE_KEYS, (getattr(self, f.name) for f in dataclasses.fields(self))))


def corridor_from_internal_state(internal_state: Mapping[str, Any]) -> CorridorState:
    return CorridorState(*(internal_state[key] for key in CORRIDOR_STATE_KEYS))


def tracking_penalty_from_internal_state(internal_state: Mapping[str, Any]) -> TrackingPenaltyState:
    return TrackingPenaltyState(*(internal_state[key] for key in TRACKING_PENALTY_STATE_KEYS))


@dataclasses.dataclass(frozen=True)
class CorridorSpec:
    """Settings of the curriculum difficulty of the stepping stones tasks."""

    degree: float
    averaging_episodes: int
    push_grace_seconds: float
    dt: float
    fixed_difficulty: float | None = None
    gate: str = "round_trip"  # round_trip, forward, forward_leaky
    return_failure_demote_probability: float = 0.5
    return_timeout_is_failure: bool = False
    replay_probability: float = 0.0  # share of episodes that play below the current difficulty
    replay_moves_none: bool = False
    band_probability: float = 0.0  # share of episodes with a difficulty from [band_low, band_high]
    band_low: float = 0.3
    band_high: float = 0.9
    strength_gate: float = 0.0  # least penalty scale for a promotion, 0 = off
    initial_level_max: float = 0.0  # the start difficulties are spread over [0, this value]


@dataclasses.dataclass(frozen=True)
class WalkPenaltySpec:
    """Settings of the penalty scale of the walk phases (walk_scale)."""

    degree: float
    initial_scale: float
    min_scale: float
    max_scale: float
    success_steps: int = 250
    xy_vel_diff: float = 0.5  # largest mean xy velocity error of a success (m/s)
    rise_clearance: float = 0.3
    carry_shift: float = 0.0
    # Limits on the share of time steps on the way to the goal whose reward was clamped to 0
    clamp_hold: float = 0.0
    clamp_drop: float = 0.0
    clamp_min_steps: int = 25
    ramp_steps: int = 0
    ramp_max: float = 0.0
    test_legs: str = "both"  # both, out
    floor_g: float = 0.0  # lower bound as a share of the general penalty scale


WALK_TEST_LEGS = ("both", "out")


@dataclasses.dataclass(frozen=True)
class TrackingPenaltySpec:
    """Settings of the penalty scale curriculum (tracking_penalty)."""

    degree: float
    initial_scale: float
    min_scale: float
    max_scale: float
    level_success_episode_length: int
    level_success_xy_vel_diff: float
    tag: str
    truncation_is_success: bool = False
    episode_ramp: float = 0.0  # step of the scale per ended episode
    success_end_is_success: bool = False
    walk: WalkPenaltySpec | None = None  # None = one scale for all time steps
    ramp_steps: int = 0
    home_starts_only: bool = False
    stand_free: bool = False  # time steps with a stand command add no error
    success_long: bool = False
    failure_only: bool = False  # only a termination is a failure
    decide_at_arrival: bool = False
    late_ramp_start: int = 0
    late_ramp_steps: int = 0
    ratchet: bool = False  # the scale never falls
    # How the task difficulty moves with the penalty scale. signal: both take the same step.
    # one: the difficulty rises at the full scale. lead: it rises once the scale is at shared_lead.
    shared_level: str = "off"
    shared_lead: float = 1.0
    level_floor_max: float = 0.0
    # A pass also needs a finished round trip: always (all) or at the full penalty scale (stones)
    round_trip: str = "off"
    # A pass also needs the box placed (placed) or carried (home) to the start platform
    box_success: str = "off"
    penalty_floor: float = 0.0
    stones_xy_vel_diff: float = 0.0
    speed_test_below_full: bool = False
    censor_far_box_failures: bool = False
    censor_on_far_mat: bool = False
    # A pass without a box lift decides nothing (skip) or is a failure (fail)
    lift_to_pass: str = "off"
    box_cap_margin: float | None = None  # penalty scale <= difficulty of the box task + margin
    length_skips_wait: bool = False


SHARED_LEVELS = ("off", "signal", "one", "lead")
ROUND_TRIP_TESTS = ("off", "all", "stones")
BOX_SUCCESS_MODES = ("off", "placed", "home")
LIFT_TO_PASS_MODES = ("off", "skip", "fail")


PENALTY_RAMP_STEP_KEY = "penalty_ramp_step"
PENALTY_WAIT_STEPS_KEY = "penalty_wait_steps"


def corridor_spec(config: Any, dt: float) -> CorridorSpec:
    term = config.curriculum.setup_terms.get("corridor")
    if term is None:
        raise NotImplementedError("no 'corridor' curriculum term configured")
    params = term.params or {}
    fixed = getattr(config.terrain.terrain_term, "fixed_difficulty", None)
    return CorridorSpec(
        degree=float(params["degree"]),
        averaging_episodes=int(params["averaging_episodes"]),
        push_grace_seconds=float(params["push_grace_seconds"]),
        dt=float(dt),
        fixed_difficulty=None if fixed is None else float(fixed),
        gate=str(params.get("gate", "round_trip")),
        return_failure_demote_probability=float(params.get("return_failure_demote_probability", 0.5)),
        return_timeout_is_failure=bool(params.get("return_timeout_is_failure", False)),
        replay_probability=_replay_probability(params.get("replay_probability", 0.0)),
        replay_moves_none=_replay_moves_none(params),
        strength_gate=float(params.get("strength_gate", 0.0) or 0.0),
        initial_level_max=_initial_level_max(params.get("initial_level_max", 0.0)),
        **_band(params),
    )


def _initial_level_max(value: Any) -> float:
    out = float(value or 0.0)
    if not 0.0 <= out <= 1.0:
        raise ValueError(f"corridor curriculum: initial_level_max must be in [0, 1], got {value!r}")
    return out


def _band(params: Mapping[str, Any]) -> Dict[str, float]:
    probability = float(params.get("band_probability", 0.0) or 0.0)
    low, high = float(params.get("band_low", 0.3)), float(params.get("band_high", 0.9))
    if not 0.0 <= probability < 1.0:
        raise ValueError(f"corridor curriculum: params.band_probability must be in [0, 1), got {probability!r}")
    if probability > 0.0 and not 0.0 <= low < high <= 1.0:
        raise ValueError(f"corridor curriculum: the level band needs 0 <= band_low < band_high <= 1, got {low!r}, {high!r}")
    if probability + float(params.get("replay_probability", 0.0) or 0.0) >= 1.0:
        raise ValueError("corridor curriculum: band_probability + replay_probability must stay under 1")
    return {"band_probability": probability, "band_low": low, "band_high": high}


def _replay_moves_none(params: Mapping[str, Any]) -> bool:
    value = params.get("replay_moves_none", False)
    if not isinstance(value, bool):
        raise ValueError(f"corridor curriculum: params.replay_moves_none must be true or false, got {value!r}")
    if value and not float(params.get("replay_probability", 0.0) or 0.0) > 0.0:
        raise ValueError("corridor curriculum: replay_moves_none needs replay_probability > 0")
    return value


def _replay_probability(value: Any) -> float:
    probability = float(value or 0.0)
    if not 0.0 <= probability < 1.0:
        raise ValueError(f"corridor curriculum: params.replay_probability must be in [0, 1), got {value!r}")
    return probability


def draw_replay(spec: CorridorSpec, key: jax.Array, level: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return (replay, difficulty). A replay episode plays at a difficulty drawn from [0, level)."""
    coin_key, depth_key = jax.random.split(key)
    replay = jax.random.uniform(coin_key, level.shape) < spec.replay_probability
    below = level * jax.random.uniform(depth_key, level.shape, dtype=level.dtype)
    return replay, jnp.where(replay, below, level)


def draw_band(spec: CorridorSpec, key: jax.Array, difficulty: jax.Array, probability: Any, replay: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """Return (band, difficulty). A band episode plays at a difficulty drawn from the band."""
    coin_key, depth_key = jax.random.split(key)
    band = (jax.random.uniform(coin_key, difficulty.shape) < probability) & ~replay
    inside = spec.band_low + (spec.band_high - spec.band_low) * jax.random.uniform(depth_key, difficulty.shape, dtype=difficulty.dtype)
    return band, jnp.where(band, inside, difficulty)


def tracking_penalty_spec(config: Any) -> TrackingPenaltySpec:
    term = config.curriculum.setup_terms.get("tracking_penalty")
    if term is None:
        raise NotImplementedError("no 'tracking_penalty' curriculum term configured")
    params = term.params or {}
    return TrackingPenaltySpec(
        degree=float(params["degree"]),
        initial_scale=float(params["initial_scale"]),
        min_scale=float(params["min_scale"]),
        max_scale=float(params["max_scale"]),
        level_success_episode_length=int(params["level_success_episode_length"]),
        level_success_xy_vel_diff=float(params["level_success_xy_vel_diff"]),
        tag=str(params["tag"]),
        truncation_is_success=bool(params.get("truncation_is_success", False)),
        episode_ramp=float(params.get("episode_ramp", 0.0)),
        success_end_is_success=bool(params.get("success_end_is_success", False)),
        walk=_walk_penalty_spec(params),
        ramp_steps=int(params.get("ramp_steps", 0) or 0),
        home_starts_only=bool(params.get("home_starts_only", False)),
        stand_free=bool(params.get("stand_free", False)),
        success_long=bool(params.get("success_long", False)),
        failure_only=bool(params.get("failure_only", False)),
        decide_at_arrival=bool(params.get("decide_at_arrival", False)),
        ratchet=bool(params.get("ratchet", False)),
        shared_level=_shared_level(params),
        shared_lead=_shared_lead(params),
        level_floor_max=_level_floor_max(params),
        round_trip=_round_trip(params),
        box_success=_box_success(params),
        penalty_floor=_penalty_floor(params),
        stones_xy_vel_diff=_stones_xy_vel_diff(params),
        speed_test_below_full=_speed_test_below_full(params),
        censor_far_box_failures=_censor_far_box_failures(params),
        censor_on_far_mat=_censor_on_far_mat(params),
        lift_to_pass=_lift_to_pass(params),
        box_cap_margin=_box_cap_margin(params),
        length_skips_wait=bool(params.get("length_skips_wait", False)),
        **_late_ramp(params),
    )


def _lift_to_pass(params: Mapping[str, Any]) -> str:
    mode = str(params.get("lift_to_pass", "off") or "off")
    if mode not in LIFT_TO_PASS_MODES:
        raise ValueError(f"tracking_penalty: lift_to_pass must be one of {LIFT_TO_PASS_MODES}, got {mode!r}")
    if mode != "off" and params.get("decide_at_arrival"):
        raise ValueError("tracking_penalty: lift_to_pass decides at the episode's end, decide_at_arrival at the box")
    return mode


def _box_cap_margin(params: Mapping[str, Any]) -> float | None:
    value = params.get("box_cap_margin")
    if value is None:
        return None
    value = float(value)
    if value < 0.0:
        raise ValueError(f"tracking_penalty: box_cap_margin must be >= 0 (None: off), got {value}")
    if str(params.get("shared_level", "off") or "off") not in ("off", "one"):
        raise ValueError("tracking_penalty: box_cap_margin is built for shared_level 'off' and 'one'")
    if int(params.get("ramp_steps", 0) or 0) > 0 or int(params.get("late_ramp_steps", 0) or 0) > 0:
        raise ValueError("tracking_penalty: box_cap_margin with a ramp of the strength is not built")
    return value


def box_cap_step(spec: TrackingPenaltySpec, before_scale: jax.Array, before_level: jax.Array | None, after_scale: jax.Array,
                 after_level: jax.Array | None, box_level: jax.Array, applies: jax.Array | None = None
                 ) -> Tuple[jax.Array, jax.Array | None]:
    """Return (scale, level) with the penalty scale capped at box difficulty + box_cap_margin."""
    cap = box_level.astype(jnp.float32) + float(spec.box_cap_margin)
    cap = jnp.where(cap >= spec.max_scale, jnp.inf, cap)
    if applies is not None:
        cap = jnp.where(applies, cap, jnp.inf)
    if spec.shared_level == "one":
        old = before_scale + before_level
        new = after_scale + after_level
        capped = jnp.where((old < spec.max_scale) & (new > old), jnp.minimum(new, jnp.maximum(old, cap)), new)
        return (jnp.clip(capped, spec.min_scale, spec.max_scale).astype(after_scale.dtype),
                jnp.clip(capped - spec.max_scale, 0.0, 1.0).astype(after_level.dtype))
    if spec.shared_level != "off":
        raise ValueError(f"box_cap_step: built for shared_level 'off' and 'one', got {spec.shared_level!r}")
    capped = jnp.where(after_scale > before_scale, jnp.minimum(after_scale, jnp.maximum(before_scale, cap)), after_scale)
    return capped.astype(after_scale.dtype), after_level


def _censor_far_box_failures(params: Mapping[str, Any]) -> bool:
    value = bool(params.get("censor_far_box_failures", False))
    if value and str(params.get("shared_level", "off") or "off") != "one":
        raise ValueError("tracking_penalty: censor_far_box_failures needs shared_level 'one' (the one level it leaves alone)")
    if value and params.get("decide_at_arrival"):
        raise ValueError("tracking_penalty: censor_far_box_failures decides at the episode's end, decide_at_arrival at the box")
    return value


def _censor_on_far_mat(params: Mapping[str, Any]) -> bool:
    value = bool(params.get("censor_on_far_mat", False))
    if value and not params.get("censor_far_box_failures", False):
        raise ValueError("tracking_penalty: censor_on_far_mat needs censor_far_box_failures")
    return value


def _box_success(params: Mapping[str, Any]) -> str:
    mode = str(params.get("box_success", "off") or "off")
    if mode not in BOX_SUCCESS_MODES:
        raise ValueError(f"tracking_penalty: box_success must be one of {BOX_SUCCESS_MODES}, got {mode!r}")
    if mode != "off" and params.get("decide_at_arrival"):
        raise ValueError("tracking_penalty: box_success decides at the episode's end, decide_at_arrival at the box")
    return mode


def _speed_test_below_full(params: Mapping[str, Any]) -> bool:
    value = bool(params.get("speed_test_below_full", False))
    if value and str(params.get("round_trip", "off") or "off") == "off":
        raise ValueError("tracking_penalty: speed_test_below_full needs round_trip 'stones' or 'all' (the pass at full strength)")
    return value


def _stones_xy_vel_diff(params: Mapping[str, Any]) -> float:
    value = float(params.get("stones_xy_vel_diff", 0.0) or 0.0)
    if value < 0.0:
        raise ValueError(f"tracking_penalty: stones_xy_vel_diff must be >= 0, got {value}")
    if value > 0.0 and str(params.get("shared_level", "off") or "off") != "one":
        raise ValueError("tracking_penalty: stones_xy_vel_diff needs shared_level 'one' (the stones part of the one level)")
    return value


def pass_xy_limit(spec: TrackingPenaltySpec, state: TrackingPenaltyState) -> Any:
    """Return the limit of the mean xy velocity error of a pass (m/s), a float or [N]."""
    if spec.stones_xy_vel_diff <= 0.0:
        return spec.level_success_xy_vel_diff
    return jnp.where(state.scale >= spec.max_scale, jnp.float32(spec.stones_xy_vel_diff), jnp.float32(spec.level_success_xy_vel_diff))


def _penalty_floor(params: Mapping[str, Any]) -> float:
    floor = float(params.get("penalty_floor", 0.0) or 0.0)
    if not 0.0 <= floor <= 1.0:
        raise ValueError(f"tracking_penalty: penalty_floor must be in [0, 1], got {floor}")
    return floor


def applied_penalty_scale(spec: TrackingPenaltySpec, scale: jax.Array) -> jax.Array:
    if spec.penalty_floor <= 0.0:
        return scale
    return jnp.maximum(scale, jnp.asarray(spec.penalty_floor, dtype=scale.dtype))


def _round_trip(params: Mapping[str, Any]) -> str:
    mode = str(params.get("round_trip", "off") or "off")
    if mode not in ROUND_TRIP_TESTS:
        raise ValueError(f"tracking_penalty: round_trip must be one of {ROUND_TRIP_TESTS}, got {mode!r}")
    if mode == "stones" and str(params.get("shared_level", "off") or "off") != "one":
        raise ValueError("tracking_penalty: round_trip 'stones' needs shared_level 'one' (the stones part of the one level)")
    return mode


def _shared_level(params: Mapping[str, Any]) -> str:
    mode = str(params.get("shared_level", "off") or "off")
    if mode not in SHARED_LEVELS:
        raise ValueError(f"tracking_penalty: shared_level must be one of {SHARED_LEVELS}, got {mode!r}")
    if mode != "off":
        bad = [k for k in ("walk_scale", "ratchet") if params.get(k)]
        bad += [k for k in ("ramp_steps", "episode_ramp", "late_ramp_steps") if float(params.get(k, 0) or 0) > 0]
        if bad:
            raise ValueError(f"tracking_penalty: shared_level {mode!r} is one curriculum, so it cannot have {bad}")
    return mode


def _shared_lead(params: Mapping[str, Any]) -> float:
    mode = str(params.get("shared_level", "off") or "off")
    if "shared_lead" in params and mode != "lead":
        raise ValueError("tracking_penalty: shared_lead needs shared_level 'lead'")
    lead = float(params.get("shared_lead", params.get("max_scale", 1.0) if mode == "lead" else 1.0))
    if mode == "lead" and not 0.0 <= lead <= float(params["max_scale"]):
        raise ValueError(f"tracking_penalty: shared_lead must be in [0, max_scale], got {lead}")
    return lead


def _level_floor_max(params: Mapping[str, Any]) -> float:
    out = float(params.get("level_floor_max", 0.0) or 0.0)
    if out and str(params.get("shared_level", "off") or "off") != "one":
        raise ValueError("tracking_penalty: level_floor_max needs shared_level 'one'")
    if not 0.0 <= out <= 1.0:
        raise ValueError(f"tracking_penalty: level_floor_max must be in [0, 1], got {out}")
    return out


def level_floor(spec: TrackingPenaltySpec, num_envs: int) -> jax.Array:
    return spec.max_scale + spec.level_floor_max * (jnp.arange(num_envs, dtype=jnp.float32) + 0.5) / float(num_envs)


def shared_level_key(task_has_pickup: bool = False) -> str:
    del task_has_pickup
    return DIFFICULTY_KEY


def shared_level_step(spec: TrackingPenaltySpec, before: TrackingPenaltyState, after: TrackingPenaltyState,
                      level: jax.Array) -> Tuple[TrackingPenaltyState, jax.Array]:
    """Return (after, level) with the task difficulty moved by the change of the streak."""
    # A decided episode always changes the streak
    moved = after.levels_in_a_row != before.levels_in_a_row
    step = jnp.where(moved, after.levels_in_a_row.astype(jnp.float32) * spec.degree, 0.0)
    if spec.shared_level == "signal":
        return after, jnp.clip(level + step, 0.0, 1.0)
    if spec.shared_level == "one":
        total = jnp.clip(before.scale + level + step, spec.min_scale, spec.max_scale + 1.0)
        if spec.level_floor_max > 0.0:
            total = jnp.maximum(total, level_floor(spec, level.shape[0]))
        return (after.replace(scale=jnp.clip(total, spec.min_scale, spec.max_scale).astype(after.scale.dtype)),
                jnp.clip(total - spec.max_scale, 0.0, 1.0).astype(level.dtype))
    if spec.shared_level == "lead":
        lead = spec.shared_lead
        total = jnp.clip(jnp.where(level > 0.0, level + lead, before.scale) + step, spec.min_scale, lead + 1.0)
        return (after.replace(scale=jnp.clip(total, spec.min_scale, spec.max_scale).astype(after.scale.dtype)),
                jnp.clip(total - lead, 0.0, 1.0).astype(level.dtype))
    raise ValueError(f"shared_level_step: the spec's shared_level is {spec.shared_level!r}")


def _late_ramp(params: Mapping[str, Any]) -> Dict[str, int]:
    start, steps = int(params.get("late_ramp_start", 0) or 0), int(params.get("late_ramp_steps", 0) or 0)
    if start < 0 or steps < 0 or (start > 0 and steps == 0):
        raise ValueError(f"tracking_penalty: the late ramp needs late_ramp_steps > 0 and late_ramp_start >= 0, got {start}, {steps}")
    if steps > 0 and int(params.get("ramp_steps", 0) or 0) > 0:
        raise ValueError("tracking_penalty: the late ramp and ramp_steps both replace the general streak, so take one")
    return {"late_ramp_start": start, "late_ramp_steps": steps}


def init_late_ramp(spec: TrackingPenaltySpec) -> Dict[str, jax.Array]:
    return {PENALTY_RAMP_STEP_KEY: jnp.zeros((), dtype=jnp.int32)} if spec.late_ramp_steps > 0 else {}


def init_wait_steps(spec: TrackingPenaltySpec, num_envs: int) -> Dict[str, jax.Array]:
    return {PENALTY_WAIT_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32)} if spec.length_skips_wait else {}


def length_steps(spec: TrackingPenaltySpec, state: "TrackingPenaltyState", wait_steps: jax.Array | None) -> jax.Array:
    if not spec.length_skips_wait:
        return state.episode_steps
    if wait_steps is None:
        raise ValueError("tracking_penalty: length_skips_wait needs the episode's wait-stand steps (PENALTY_WAIT_STEPS_KEY)")
    return state.episode_steps - wait_steps


def late_ramp(spec: TrackingPenaltySpec, before: TrackingPenaltyState, after: TrackingPenaltyState, step: jax.Array) -> TrackingPenaltyState:
    # Move 1 / (steps left) of the way to max_scale, which gives a linear rise
    left = jnp.maximum(spec.late_ramp_start + spec.late_ramp_steps - step, 1).astype(before.scale.dtype)
    ramped = jnp.clip(before.scale + (spec.max_scale - before.scale) / left, spec.min_scale, spec.max_scale)
    return after.replace(scale=jnp.where(step >= spec.late_ramp_start, ramped, after.scale))


def _walk_penalty_spec(params: Mapping[str, Any]) -> WalkPenaltySpec | None:
    walk = params.get("walk_scale")
    if not walk:
        return None
    walk = dict(walk)
    known = {f.name for f in dataclasses.fields(WalkPenaltySpec)}
    unknown = set(walk) - known
    if unknown:
        raise ValueError(f"tracking_penalty: walk_scale has unknown keys {sorted(unknown)}")
    for key in ("degree", "initial_scale", "min_scale", "max_scale"):
        walk.setdefault(key, params[key])
    out = WalkPenaltySpec(**{k: (int(v) if k in ("success_steps", "clamp_min_steps", "ramp_steps") else str(v) if k == "test_legs" else float(v))
                             for k, v in walk.items()})
    if out.test_legs not in WALK_TEST_LEGS:
        raise ValueError(f"tracking_penalty: walk_scale's test_legs must be one of {WALK_TEST_LEGS}, got {walk!r}")
    if not out.min_scale <= out.initial_scale <= out.max_scale:
        raise ValueError(f"tracking_penalty: walk_scale needs min_scale <= initial_scale <= max_scale, got {walk!r}")
    if out.ramp_steps < 0 or out.ramp_max < 0.0 or (out.ramp_steps > 0 and out.ramp_max == 0.0):
        raise ValueError(f"tracking_penalty: walk_scale's ramp needs ramp_max > 0 and ramp_steps >= 0, got {walk!r}")
    if out.ramp_max > 0.0 and not out.min_scale <= out.ramp_max <= out.max_scale:
        raise ValueError(f"tracking_penalty: walk_scale needs min_scale <= ramp_max <= max_scale, got {walk!r}")
    if not 0.0 <= out.floor_g <= out.max_scale:
        raise ValueError(f"tracking_penalty: walk_scale's floor_g must be in [0, max_scale], got {walk!r}")
    if out.ramp_max > 0.0 and clamp_gate_on(out):
        raise ValueError(f"tracking_penalty: walk_scale's ramp replaces the streak, so the clamp gate must be off, got {walk!r}")
    return out


@dataclasses.dataclass(frozen=True)
class LengthCurriculumSpec:
    """Settings of the length curriculum: each environment has its own number of stone columns."""

    start: int
    columns_min: int
    columns_max: int
    frontier: int = 2  # only episodes with more than level - frontier stone columns decide
    demote_probability: float = 0.5
    push_grace_seconds: float = 2.0
    dt: float = 0.02


def length_curriculum_spec(config: Any, dt: float) -> LengthCurriculumSpec | None:
    term = config.curriculum.setup_terms.get("corridor") if config.curriculum else None
    params = (term.params or {}) if term is not None else {}
    if params.get("length_start") is None:
        return None
    terrain = config.terrain.terrain_term
    columns_min = getattr(terrain, "corridor_stone_columns_min", None)
    if columns_min is None:
        raise ValueError("the length curriculum (length_start) needs corridor_stone_columns_min, the range it moves in")
    columns_max = int(terrain.corridor_stone_columns)
    start, frontier = int(params["length_start"]), int(params.get("length_frontier", 2))
    if not int(columns_min) <= start <= columns_max:
        raise ValueError(f"length_start {start} is outside the column range [{columns_min}, {columns_max}]")
    if frontier < 1:
        raise ValueError(f"length_frontier must be at least 1, got {frontier}")
    return LengthCurriculumSpec(
        start=start,
        columns_min=int(columns_min),
        columns_max=columns_max,
        frontier=frontier,
        demote_probability=float(params.get("length_demote_probability", 0.5)),
        push_grace_seconds=float(params["push_grace_seconds"]),
        dt=float(dt),
    )


def init_length_level(spec: LengthCurriculumSpec, num_envs: int) -> jax.Array:
    return jnp.full((num_envs,), spec.start, dtype=jnp.int32)


def length_pre_reset(
    spec: LengthCurriculumSpec,
    level: jax.Array,
    done: jax.Array,
    episode_length: jax.Array,
    truncated: jax.Array,
    command_phase: jax.Array,
    started_backward: jax.Array,
    column_count: jax.Array,
    coin: jax.Array,
    last_push_step: jax.Array | None = None,
    manual_reset: jax.Array | None = None,
) -> jax.Array:
    completed = done & (episode_length > 0) & ~started_backward
    if manual_reset is not None:
        completed = completed & ~manual_reset
    success = command_phase == 3
    forward_success = command_phase >= 1
    failure = ~truncated
    if last_push_step is not None and spec.push_grace_seconds > 0.0:
        recently_pushed = (last_push_step >= 0) & ((episode_length - last_push_step) * spec.dt <= spec.push_grace_seconds)
        failure = failure & ~recently_pushed
    at_frontier = completed & (column_count > level - spec.frontier)
    promote = at_frontier & success
    demote = at_frontier & failure & forward_success & ~success & (coin < spec.demote_probability)
    return jnp.clip(level + promote.astype(level.dtype) - demote.astype(level.dtype), spec.columns_min, spec.columns_max)


def init_corridor(spec: CorridorSpec, num_envs: int) -> CorridorState:
    difficulty = jnp.zeros((num_envs,))
    if spec.initial_level_max > 0.0:
        difficulty = spec.initial_level_max * (jnp.arange(num_envs, dtype=jnp.float32) + 0.5) / float(num_envs)
    if spec.fixed_difficulty is not None:
        difficulty = jnp.full((num_envs,), spec.fixed_difficulty)
    return CorridorState(
        difficulty=difficulty,
        levels_in_a_row=jnp.zeros((num_envs,), dtype=jnp.int32),
        success_rate=jnp.zeros(()),
        forward_success_rate=jnp.zeros(()),
    )


def init_tracking_penalty(spec: TrackingPenaltySpec, num_envs: int) -> TrackingPenaltyState:
    return TrackingPenaltyState(
        scale=jnp.full((num_envs,), spec.initial_scale, dtype=jnp.float32),
        levels_in_a_row=jnp.zeros((num_envs,), dtype=jnp.int32),
        episode_steps=jnp.zeros((num_envs,), dtype=jnp.int32),
        episode_xy_error=jnp.zeros((num_envs,)),
        xy_tracking_error=jnp.zeros(()),
        success_rate=jnp.zeros(()),
    )


def _streak(levels: jax.Array, success: jax.Array, failure: jax.Array) -> jax.Array:
    """Return the signed streak. A success after failures restarts it at 1, a failure at -1."""
    up = jnp.maximum(levels, 0) + 1
    down = jnp.minimum(levels, 0) - 1
    return jnp.where(success, up, jnp.where(failure, down, levels))


def _masked_mean(values: jax.Array, mask: jax.Array, count: jax.Array) -> jax.Array:
    total = jnp.sum(jnp.where(mask, values, 0.0))
    return total / jnp.maximum(count, 1).astype(total.dtype)


def _lerp(current: jax.Array, target: jax.Array, weight: jax.Array) -> jax.Array:
    return current + weight * (target - current)


def corridor_pre_reset(
    spec: CorridorSpec,
    state: CorridorState,
    done: jax.Array,
    episode_length: jax.Array,
    truncated: jax.Array,
    command_phase: jax.Array,
    started_backward: jax.Array,
    last_push_step: jax.Array | None = None,
    manual_reset: jax.Array | None = None,
    leak: jax.Array | None = None,
    replay: jax.Array | None = None,
    penalty_scale: jax.Array | None = None,
) -> CorridorState:
    """Return the curriculum state after the episodes that end now."""
    if spec.fixed_difficulty is not None:
        return state.replace(difficulty=jnp.full_like(state.difficulty, spec.fixed_difficulty))

    completed = done & (episode_length > 0) & ~started_backward
    if manual_reset is not None:
        completed = completed & ~manual_reset
    if replay is not None:
        completed = completed & ~replay
    count = jnp.sum(completed)

    success = command_phase == 3
    forward_success = command_phase >= 1

    failure = ~truncated
    if last_push_step is not None and spec.push_grace_seconds > 0.0:
        recently_pushed = (last_push_step >= 0) & (
            (episode_length - last_push_step) * spec.dt <= spec.push_grace_seconds
        )
        failure = failure & ~recently_pushed

    weight = jnp.minimum(count / spec.averaging_episodes, 1.0)
    weight = jnp.where(count > 0, weight, 0.0)
    success_rate = _lerp(state.success_rate, _masked_mean(success.astype(jnp.float32), completed, count), weight)
    forward_success_rate = _lerp(
        state.forward_success_rate, _masked_mean(forward_success.astype(jnp.float32), completed, count), weight
    )

    if spec.gate not in ("round_trip", "forward", "forward_leaky"):
        raise ValueError(f"corridor curriculum: params.gate must be 'round_trip', 'forward' or 'forward_leaky', got {spec.gate!r}")
    if spec.return_timeout_is_failure and spec.gate != "forward_leaky":
        raise ValueError("corridor curriculum: return_timeout_is_failure is a rule of the 'forward_leaky' gate")
    if spec.gate == "round_trip":
        promote, demote = success, failure
    elif spec.gate == "forward":
        promote, demote = forward_success, failure & ~forward_success
    else:
        # A return failure demotes only where leak is under the probability
        if leak is None:
            raise ValueError("gate 'forward_leaky' needs `leak`: a [num_envs] uniform draw in [0, 1)")
        return_failure = failure & forward_success & ~success
        if spec.return_timeout_is_failure:
            return_failure = return_failure | (truncated & forward_success & ~success)
        promote = forward_success & success
        demote = (failure & ~forward_success) | (return_failure & (leak < spec.return_failure_demote_probability))

    if spec.strength_gate > 0.0:
        if penalty_scale is None:
            raise ValueError("corridor curriculum: strength_gate needs the worlds' general penalty scale (penalty_scale)")
        promote = promote & (penalty_scale >= spec.strength_gate)
    levels = _streak(state.levels_in_a_row, promote, demote)
    levels = jnp.where(completed, levels, state.levels_in_a_row)
    updated = jnp.clip(state.difficulty + levels * spec.degree, 0.0, 1.0)
    difficulty = jnp.where(completed & (promote | demote), updated, state.difficulty)

    return CorridorState(
        difficulty=difficulty,
        levels_in_a_row=levels,
        success_rate=success_rate,
        forward_success_rate=forward_success_rate,
    )


STAND_TOLD_M_S = 0.1  # a command speed up to this value counts as standing


def stand_free_error(xy_error: jax.Array, told_xy: jax.Array) -> jax.Array:
    told = jnp.sqrt(jnp.sum(told_xy[:, :2] * told_xy[:, :2], axis=-1))
    return jnp.where(told > STAND_TOLD_M_S, xy_error, jnp.zeros_like(xy_error))


def record_tracking_error(state: TrackingPenaltyState, xy_error: jax.Array) -> TrackingPenaltyState:
    return state.replace(
        episode_steps=state.episode_steps + 1,
        episode_xy_error=state.episode_xy_error + xy_error,
    )


def tracking_penalty_outcome(
    spec: TrackingPenaltySpec,
    state: TrackingPenaltyState,
    done: jax.Array,
    manual_reset: jax.Array | None = None,
    truncated: jax.Array | None = None,
    success_end: jax.Array | None = None,
    counted: jax.Array | None = None,
    given_success: jax.Array | None = None,
    box_done: jax.Array | None = None,
    lifted: jax.Array | None = None,
    wait_steps: jax.Array | None = None,
) -> Tuple[jax.Array, jax.Array]:
    """Return (completed, success): the episodes that decide the scale now, and which pass."""
    completed = done & (state.episode_steps > 0)
    if counted is not None:
        completed = completed & counted
    if manual_reset is not None:
        completed = completed & ~manual_reset

    mean_xy_error = state.episode_xy_error / jnp.maximum(state.episode_steps, 1).astype(state.episode_xy_error.dtype)
    if given_success is not None:
        success = given_success
    else:
        long_enough = length_steps(spec, state, wait_steps) >= spec.level_success_episode_length
        if spec.success_long:
            if success_end is None:
                raise ValueError("tracking_penalty: success_long needs the step's success ends")
            long_enough = long_enough | success_end
        if spec.truncation_is_success:
            if truncated is None:
                raise ValueError("tracking_penalty: truncation_is_success needs the step's truncations")
            long_enough = long_enough | truncated
        tracked = mean_xy_error <= pass_xy_limit(spec, state)
        if spec.speed_test_below_full:
            tracked = tracked | (state.scale >= spec.max_scale)
        success = long_enough & tracked
        if spec.round_trip != "off":
            if success_end is None:
                raise ValueError("tracking_penalty: round_trip needs the step's success ends")
            needs = jnp.ones_like(success) if spec.round_trip == "all" else state.scale >= spec.max_scale
            success = success & (success_end | ~needs)
        if spec.success_end_is_success:
            if success_end is None:
                raise ValueError("tracking_penalty: success_end_is_success needs the step's success ends")
            success = success | success_end
        if spec.box_success != "off":
            if box_done is None or truncated is None:
                raise ValueError("tracking_penalty: box_success needs the episodes' box event and the step's truncations")
            success = success & box_done & truncated
        if spec.lift_to_pass != "off":
            if lifted is None:
                raise ValueError("tracking_penalty: lift_to_pass needs the episodes' lift latch (pickup.lifted_once)")
            if spec.lift_to_pass == "skip":
                completed = completed & ~(success & ~lifted)
            success = success & lifted
    return completed, success


def tracking_penalty_pre_reset(
    spec: TrackingPenaltySpec,
    state: TrackingPenaltyState,
    done: jax.Array,
    manual_reset: jax.Array | None = None,
    truncated: jax.Array | None = None,
    success_end: jax.Array | None = None,
    counted: jax.Array | None = None,
    given_success: jax.Array | None = None,
    box_done: jax.Array | None = None,
    lifted: jax.Array | None = None,
    wait_steps: jax.Array | None = None,
) -> TrackingPenaltyState:
    """Return the state with the penalty scale moved by the streak of the episodes that end now."""
    completed, success = tracking_penalty_outcome(spec, state, done, manual_reset, truncated, success_end, counted, given_success,
                                                  box_done, lifted, wait_steps)
    count = jnp.sum(completed)
    mean_xy_error = state.episode_xy_error / jnp.maximum(state.episode_steps, 1).astype(state.episode_xy_error.dtype)
    failure = ~success
    if spec.failure_only:
        if truncated is None:
            raise ValueError("tracking_penalty: failure_only needs the step's truncations")
        failure = failure & ~truncated
    levels = _streak(state.levels_in_a_row, success, failure)
    levels = jnp.where(completed, levels, state.levels_in_a_row)
    updated = jnp.clip(state.scale + levels * spec.degree + spec.episode_ramp, spec.min_scale, spec.max_scale)
    scale = jnp.where(completed, updated, state.scale)
    if spec.ramp_steps > 0:
        # The fixed ramp replaces the streak's scale
        scale = jnp.clip(state.scale + 1.0 / float(spec.ramp_steps), spec.min_scale, spec.max_scale)
    if spec.ratchet:
        scale = jnp.maximum(scale, state.scale)

    any_completed = count > 0
    xy_tracking_error = jnp.where(
        any_completed, _masked_mean(mean_xy_error, completed, count), state.xy_tracking_error
    )
    success_rate = jnp.where(
        any_completed, _masked_mean(success.astype(jnp.float32), completed, count), state.success_rate
    )

    return state.replace(
        scale=scale,
        levels_in_a_row=levels,
        xy_tracking_error=xy_tracking_error,
        success_rate=success_rate,
    )


def init_walk_penalty(spec: TrackingPenaltySpec, num_envs: int) -> Dict[str, jax.Array]:
    if spec.walk is None:
        return {}
    out = {PENALTY_WALK_SCALE_KEY: jnp.full((num_envs,), spec.walk.initial_scale, dtype=jnp.float32),
           PENALTY_WALK_LEVELS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
           PENALTY_WALK_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
           PENALTY_WALK_XY_ERROR_KEY: jnp.zeros((num_envs,)),
           PENALTY_WALK_SUCCESS_RATE_KEY: jnp.zeros(())}
    if clamp_gate_on(spec.walk):
        out.update({PENALTY_WALK_OUT_STEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
                    PENALTY_WALK_OUT_CLAMPED_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
                    PENALTY_WALK_CLAMPED_SHARE_KEY: jnp.zeros(())})
    return out


def clamp_gate_on(walk: WalkPenaltySpec | None) -> bool:
    return walk is not None and (walk.clamp_hold > 0.0 or walk.clamp_drop > 0.0)


def record_walk_clamp(internal_state: Mapping[str, Any], walk_out: jax.Array, clamped: jax.Array) -> Dict[str, jax.Array]:
    return {PENALTY_WALK_OUT_STEPS_KEY: internal_state[PENALTY_WALK_OUT_STEPS_KEY] + walk_out.astype(jnp.int32),
            PENALTY_WALK_OUT_CLAMPED_KEY: internal_state[PENALTY_WALK_OUT_CLAMPED_KEY] + (walk_out & clamped).astype(jnp.int32)}


def record_walk_error(internal_state: Mapping[str, Any], walk: jax.Array, xy_error: jax.Array) -> Dict[str, jax.Array]:
    return {PENALTY_WALK_STEPS_KEY: internal_state[PENALTY_WALK_STEPS_KEY] + walk.astype(jnp.int32),
            PENALTY_WALK_XY_ERROR_KEY: internal_state[PENALTY_WALK_XY_ERROR_KEY] + jnp.where(walk, xy_error, 0.0)}


def walk_penalty_pre_reset(spec: TrackingPenaltySpec, internal_state: Mapping[str, Any], done: jax.Array, ended_walking: jax.Array,
                           require_steps: bool = True) -> Dict[str, jax.Array]:
    w = spec.walk
    steps = internal_state[PENALTY_WALK_STEPS_KEY]
    error = internal_state[PENALTY_WALK_XY_ERROR_KEY]
    mean = error / jnp.maximum(steps, 1).astype(error.dtype)
    enough = steps >= w.success_steps if require_steps else steps >= 1
    success = enough & (mean <= w.xy_vel_diff) & ~ended_walking
    failure = ended_walking | (enough & (mean > w.xy_vel_diff))
    extra = {}
    if clamp_gate_on(w):
        out_steps = internal_state[PENALTY_WALK_OUT_STEPS_KEY]
        share = internal_state[PENALTY_WALK_OUT_CLAMPED_KEY] / jnp.maximum(out_steps, 1).astype(jnp.float32)
        measured = out_steps >= w.clamp_min_steps
        hold = measured & (share >= w.clamp_hold) if w.clamp_hold > 0.0 else jnp.zeros_like(measured)
        drop = measured & (share > w.clamp_drop) if w.clamp_drop > 0.0 else jnp.zeros_like(measured)
        success = success & ~hold & ~drop
        failure = failure | (done & drop)
        n_measured = jnp.sum(done & measured)
        extra[PENALTY_WALK_CLAMPED_SHARE_KEY] = jnp.where(n_measured > 0, _masked_mean(share, done & measured, n_measured),
                                                          internal_state[PENALTY_WALK_CLAMPED_SHARE_KEY])
    decided = done & (success | failure)
    previous = internal_state[PENALTY_WALK_LEVELS_KEY]
    levels = jnp.where(decided, _streak(previous, success, failure), previous)
    scale = internal_state[PENALTY_WALK_SCALE_KEY]
    if w.ramp_max > 0.0:
        step = w.ramp_max / float(w.ramp_steps) if w.ramp_steps > 0 else w.ramp_max
        scale = jnp.clip(scale + step, w.min_scale, w.ramp_max)
    else:
        lo = (jnp.maximum(w.min_scale, w.floor_g * internal_state[PENALTY_SCALE_KEY]) if w.floor_g > 0.0 and PENALTY_SCALE_KEY in internal_state
              else w.min_scale)
        scale = jnp.where(decided, jnp.clip(scale + levels * w.degree, lo, w.max_scale), scale)
    count = jnp.sum(decided)
    rate = jnp.where(count > 0, _masked_mean(success.astype(jnp.float32), decided, count), internal_state[PENALTY_WALK_SUCCESS_RATE_KEY])
    return {PENALTY_WALK_SCALE_KEY: scale, PENALTY_WALK_LEVELS_KEY: levels, PENALTY_WALK_SUCCESS_RATE_KEY: rate, **extra}


def penalty_arrival_pre_reset(spec: TrackingPenaltySpec, state: TrackingPenaltyState, internal_state: Mapping[str, Any],
                              arrived: jax.Array, ended: jax.Array, walk_on: bool) -> Tuple[TrackingPenaltyState, Dict[str, jax.Array]]:
    decide, given = arrival_outcome(spec, state, arrived, ended)
    state = tracking_penalty_pre_reset(spec, state, decide, given_success=given)
    out = walk_penalty_pre_reset(spec, internal_state, decide, ended, require_steps=False) if walk_on else {}
    return state, out


def arrival_outcome(spec: TrackingPenaltySpec, state: TrackingPenaltyState, arrived: jax.Array, ended: jax.Array
                    ) -> Tuple[jax.Array, jax.Array]:
    mean = state.episode_xy_error / jnp.maximum(state.episode_steps, 1).astype(state.episode_xy_error.dtype)
    return arrived | ended, arrived & (mean <= pass_xy_limit(spec, state))


def walk_penalty_reset(internal_state: Mapping[str, Any], done: jax.Array) -> Dict[str, jax.Array]:
    out = {PENALTY_WALK_STEPS_KEY: jnp.where(done, 0, internal_state[PENALTY_WALK_STEPS_KEY]),
           PENALTY_WALK_XY_ERROR_KEY: jnp.where(done, 0.0, internal_state[PENALTY_WALK_XY_ERROR_KEY])}
    if PENALTY_WALK_OUT_STEPS_KEY in internal_state:
        out.update({PENALTY_WALK_OUT_STEPS_KEY: jnp.where(done, 0, internal_state[PENALTY_WALK_OUT_STEPS_KEY]),
                    PENALTY_WALK_OUT_CLAMPED_KEY: jnp.where(done, 0, internal_state[PENALTY_WALK_OUT_CLAMPED_KEY])})
    return out


def tracking_penalty_reset(state: TrackingPenaltyState, done: jax.Array) -> TrackingPenaltyState:
    """Zero the sums of the environments that reset. Call it after tracking_penalty_pre_reset."""
    return state.replace(
        episode_steps=jnp.where(done, 0, state.episode_steps),
        episode_xy_error=jnp.where(done, 0.0, state.episode_xy_error),
    )


BOX_SPLIT_NO_PLACE_KEY = "penalty_box_fail_no_place"
BOX_SPLIT_TRACKING_KEY = "penalty_box_fail_tracking"
BOX_SPLIT_SHORT_OR_FALL_KEY = "penalty_box_fail_short_or_fall"
BOX_SPLIT_KEYS: Tuple[str, ...] = (BOX_SPLIT_NO_PLACE_KEY, BOX_SPLIT_TRACKING_KEY, BOX_SPLIT_SHORT_OR_FALL_KEY)


def init_box_success_split(spec: TrackingPenaltySpec) -> Dict[str, jax.Array]:
    if spec.box_success == "off":
        return {}
    return {key: jnp.zeros(()) for key in BOX_SPLIT_KEYS}


def box_success_split(
    spec: TrackingPenaltySpec,
    state: TrackingPenaltyState,
    internal_state: Mapping[str, Any],
    done: jax.Array,
    truncated: jax.Array,
    success_end: jax.Array | None,
    counted: jax.Array | None,
    box_done: jax.Array,
) -> Dict[str, jax.Array]:
    """Return the share of each failure cause over the deciding episodes. Causes may overlap."""
    completed = done & (state.episode_steps > 0)
    if counted is not None:
        completed = completed & counted
    count = jnp.sum(completed)
    long_enough = state.episode_steps >= spec.level_success_episode_length
    if spec.success_long and success_end is not None:
        long_enough = long_enough | success_end
    if spec.truncation_is_success:
        long_enough = long_enough | truncated
    mean_xy_error = state.episode_xy_error / jnp.maximum(state.episode_steps, 1).astype(state.episode_xy_error.dtype)
    causes = {BOX_SPLIT_NO_PLACE_KEY: ~box_done, BOX_SPLIT_TRACKING_KEY: mean_xy_error > pass_xy_limit(spec, state),
              BOX_SPLIT_SHORT_OR_FALL_KEY: ~long_enough | ~truncated}
    any_completed = count > 0
    return {key: jnp.where(any_completed, _masked_mean(cause.astype(jnp.float32), completed, count), internal_state[key])
            for key, cause in causes.items()}


PASS_STRENGTH_KEY = "curriculum_log_pass_strength"
PASS_STONES_KEY = "curriculum_log_pass_stones"
STONES_SHARE_KEY = "curriculum_log_stones_share"
PASS_SPLIT_KEYS: Tuple[str, ...] = (PASS_STRENGTH_KEY, PASS_STONES_KEY, STONES_SHARE_KEY)
PASS_SPLIT_LOG_NAMES = {PASS_STRENGTH_KEY: "penalty_success_rate_strength", PASS_STONES_KEY: "penalty_success_rate_stones",
                        STONES_SHARE_KEY: "penalty_decided_share_stones"}
X_LEVEL_PASS_KEY = "curriculum_log_x_level_pass"
CENSORED_SHARE_KEY = "curriculum_log_censored_share"
CENSORED_SHARE_LOG_NAME = "penalty_censored_share"
LOG_ONLY_STATE_KEYS: Tuple[str, ...] = (*PASS_SPLIT_KEYS, X_LEVEL_PASS_KEY, CENSORED_SHARE_KEY)


def init_pass_split() -> Dict[str, jax.Array]:
    return {key: jnp.zeros(()) for key in PASS_SPLIT_KEYS}


def pass_split(spec: TrackingPenaltySpec, state: TrackingPenaltyState, internal_state: Mapping[str, Any], completed: jax.Array,
               success: jax.Array) -> Dict[str, jax.Array]:
    full = state.scale >= spec.max_scale
    out = {}
    for key, group in ((PASS_STRENGTH_KEY, completed & ~full), (PASS_STONES_KEY, completed & full)):
        n = jnp.sum(group)
        out[key] = jnp.where(n > 0, _masked_mean(success.astype(jnp.float32), group, n), internal_state[key]).astype(jnp.float32)
    count = jnp.sum(completed)
    out[STONES_SHARE_KEY] = jnp.where(count > 0, _masked_mean(full.astype(jnp.float32), completed, count),
                                      internal_state[STONES_SHARE_KEY]).astype(jnp.float32)
    return out


def level_pass_share(completed: jax.Array, promote: jax.Array, held: jax.Array) -> jax.Array:
    """Return the share of the completed episodes that promote, held when none completes."""
    n = jnp.sum(completed)
    return jnp.where(n > 0, _masked_mean(promote.astype(jnp.float32), completed, n), held).astype(jnp.float32)


# Name prefixes of the termination terms that are the box's own endings
BOX_END_PREFIXES: Tuple[str, ...] = ("pk_", "pick_timeout", "unplaced_timeout", "drill_")
RETURN_PHASE = 2


def box_end_lookup(term_names: Sequence[str], is_timeout: Sequence[bool]) -> Tuple[bool, ...]:
    """Return for each end code whether it is a box ending. Code 0 is no end, 1 + i is term i."""
    return (False, *(not t and str(n).startswith(BOX_END_PREFIXES) for n, t in zip(term_names, is_timeout)))


def far_box_failure(lookup: Sequence[bool], cause: jax.Array, terminated: jax.Array, phase: jax.Array,
                    on_far: jax.Array | None = None) -> jax.Array:
    """Return where an episode ends now in a box ending before the return. Shape [N] bool."""
    if not any(lookup):
        return jnp.zeros_like(terminated)
    out = terminated & jnp.asarray(lookup, dtype=bool)[cause] & (phase < RETURN_PHASE)
    return out if on_far is None else out & on_far


def censor_far_box_failures(state: TrackingPenaltyState, internal_state: Mapping[str, Any], done: jax.Array, counted: jax.Array,
                            censored: jax.Array) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    would = done & (state.episode_steps > 0) & counted
    share = level_pass_share(would, censored, internal_state[CENSORED_SHARE_KEY])
    return counted & ~censored, {CENSORED_SHARE_KEY: share}


def strength_percentiles(scale: jax.Array) -> Dict[str, jax.Array]:
    q = jnp.percentile(scale, jnp.asarray([10.0, 50.0, 90.0]))
    return {"penalty_scale_p10": q[0], "penalty_scale_p50": q[1], "penalty_scale_p90": q[2]}
