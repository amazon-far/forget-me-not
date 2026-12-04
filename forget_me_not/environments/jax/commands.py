from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from forget_me_not.environments.jax.terminations import get_euler_xyz, wrap_to_pi

# Command phases: 0 walk to the goal, 1 wait, 2 return, 3 back on the start platform

COMMANDS_KEY = "commands"
PHASE_KEY = "command_phase"
WAIT_STEPS_KEY = "command_wait_steps"
GOAL_POSITION_KEY = "command_goal_position"
START_POSITION_KEY = "command_start_position"
CORRIDOR_HEADING_KEY = "command_corridor_heading"
STARTED_BACKWARD_KEY = "command_started_backward"
DISTANCE_TO_GOAL_KEY = "command_distance_to_goal"
WAYPOINT_COMMANDS_KEY = "waypoint_commands"
WAIT_TARGET_KEY = "command_wait_target"
TURNED_KEY = "command_turned"
TURN_SIGN_KEY = "command_turn_sign"
HOME_STEPS_KEY = "command_home_steps"
HOME_TARGET_KEY = "command_home_target"
TURN_ACTIVE_KEY = "command_turn_active"
BOX_TASK_KEY = "command_box_task"
WAIT_STANDING_KEY = "command_wait_standing"
TOLD_RAMP_KINDS: Tuple[str, ...] = ("sqrt", "cosine")

# Same order as the fields of CommandState
STATE_KEYS: Tuple[str, ...] = (
    COMMANDS_KEY,
    PHASE_KEY,
    WAIT_STEPS_KEY,
    GOAL_POSITION_KEY,
    START_POSITION_KEY,
    CORRIDOR_HEADING_KEY,
    STARTED_BACKWARD_KEY,
    DISTANCE_TO_GOAL_KEY,
    WAYPOINT_COMMANDS_KEY,
)


def _norm(vec: jax.Array, axis: int = -1) -> jax.Array:
    """Return the vector norm, written out so that XLA cannot turn it into a dot."""
    return jnp.sqrt(jnp.sum(vec * vec, axis=axis))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class CommandState:
    commands: jax.Array  # [N, 3] vx, vy, yaw rate
    phase: jax.Array
    wait_steps: jax.Array
    goal_position: jax.Array
    start_position: jax.Array
    corridor_heading: jax.Array  # world yaw from the start to the goal
    started_backward: jax.Array
    distance_to_goal: jax.Array
    waypoint_commands: jax.Array
    wait_target: jax.Array | None = None
    turned: jax.Array | None = None
    turn_sign: jax.Array | None = None  # +1, -1, or 0 before the turn
    home_steps: jax.Array | None = None
    turn_active: jax.Array | None = None
    box_task: jax.Array | None = None
    home_target: jax.Array | None = None
    wait_standing: jax.Array | None = None

    def replace(self, **changes: Any) -> CommandState:
        return dataclasses.replace(self, **changes)

    def to_internal_state(self) -> Dict[str, jax.Array]:
        entries = dict(zip(STATE_KEYS, (getattr(self, key) for key in _STATE_FIELDS)))
        if self.wait_target is not None:
            entries[WAIT_TARGET_KEY] = self.wait_target
        if self.turned is not None:
            entries[TURNED_KEY] = self.turned
            entries[TURN_SIGN_KEY] = self.turn_sign
        if self.home_steps is not None:
            entries[HOME_STEPS_KEY] = self.home_steps
        if self.turn_active is not None:
            entries[TURN_ACTIVE_KEY] = self.turn_active
        if self.box_task is not None:
            entries[BOX_TASK_KEY] = self.box_task
        if self.home_target is not None:
            entries[HOME_TARGET_KEY] = self.home_target
        if self.wait_standing is not None:
            entries[WAIT_STANDING_KEY] = self.wait_standing
        return entries


_STATE_FIELDS: Tuple[str, ...] = (
    "commands", "phase", "wait_steps", "goal_position", "start_position", "corridor_heading", "started_backward",
    "distance_to_goal", "waypoint_commands",
)


def from_internal_state(internal_state: Mapping[str, Any]) -> CommandState:
    return CommandState(*(internal_state[key] for key in STATE_KEYS), wait_target=internal_state.get(WAIT_TARGET_KEY),
                        turned=internal_state.get(TURNED_KEY), turn_sign=internal_state.get(TURN_SIGN_KEY),
                        home_steps=internal_state.get(HOME_STEPS_KEY), turn_active=internal_state.get(TURN_ACTIVE_KEY),
                        box_task=internal_state.get(BOX_TASK_KEY), home_target=internal_state.get(HOME_TARGET_KEY),
                        wait_standing=internal_state.get(WAIT_STANDING_KEY))


@dataclasses.dataclass(frozen=True)
class CommandSpec:
    """Parameters of the goal command of the stepping stones tasks."""

    goal_tolerance: float
    heading_gain: float
    max_linear_velocity: float
    max_yaw_velocity: float
    wait_steps: int
    backward_start_probability: float | None
    waypoint_lookahead: float | None = None  # m along the stone path, None = off
    wait_steps_max: int | None = None
    return_turn: bool = False
    turn_tolerance: float = 0.2
    success_end_steps: int | None = None  # time steps on the start platform that end the episode
    success_end_steps_max: int | None = None
    wait_on_goal: bool = False
    pick_radius: float = 0.0  # m, goal radius of the task with box, 0 = off
    pick_approach_gain: float = 1.0  # 1/s
    approach_stop: str = "zone"  # zone, stand
    approach_stop_tolerance: float = 0.0  # m, 0 = goal_tolerance
    home_stop_tolerance: float = 0.0
    home_radius: float = 0.0
    unclamp_after_count: bool = False  # no only_positive_rewards on the return
    random_start_margin: float = 0.0  # m, 0 = spawn at the platform centre
    return_walk_radius: float = 0.0
    wait_departure_tau: float = 0.0  # s, 0 = off
    wait_departure_radius: float = 0.3
    wait_long_probability: float = 0.0  # share of episodes with a long, log-uniform waiting time
    wait_long_steps_max: int | None = None

    def __post_init__(self) -> None:
        if self.home_radius < 0.0 or (self.home_radius > 0.0 and (self.home_stop_tolerance > 0.0 or not self.wait_on_goal)):
            raise ValueError(f"home_radius ({self.home_radius}) must be >= 0; > 0 needs wait_on_goal and no home_stop_tolerance")
        if not 0.0 <= self.wait_long_probability <= 1.0:
            raise ValueError(f"wait_long_probability is a share in [0, 1], got {self.wait_long_probability}")
        if self.wait_long_probability > 0.0 and (self.wait_steps_max is None or self.wait_long_steps_max is None
                                                 or self.wait_long_steps_max <= self.wait_steps_max):
            raise ValueError("wait_long_probability needs wait_seconds_max and a longer wait_long_seconds_max (the log-uniform range "
                             f"[wait_seconds_max, wait_long_seconds_max]); got {self.wait_steps_max} and {self.wait_long_steps_max} steps")
        if self.pick_radius > 0.0 and (not self.wait_on_goal or self.pick_radius < self.goal_tolerance):
            raise ValueError(f"pick_radius {self.pick_radius} needs wait_on_goal and at least goal_tolerance ({self.goal_tolerance})")
        if self.wait_departure_tau > 0.0 and self.wait_departure_radius <= 0.0:
            raise ValueError("wait_departure_tau needs a wait_departure_radius > 0")
        self._check_rush()
        self._check_outcome_rules()
        if self.heading_follows_path and (self.waypoint_lookahead is None or self.waypoint_lookahead <= 0.0):
            raise ValueError("heading_follows_path needs waypoint_lookahead > 0 (the pursuit point the told heading faces)")
    wait_standoff: float = 0.0  # m short of the goal, 0 = off
    told_ramp_m: float = 0.0
    told_ramp_kind: str = "sqrt"  # sqrt, cosine
    told_stop_speed: float = 0.1
    stand_tol_m: float = 0.0

    wait_zone: str = "goal"  # goal, platform
    wait_centre_max: float = 0.0
    wait_centre_gain: float = 1.0
    wait_centre_dead: float = 0.1
    wait_as_standing: bool = False
    wait_band_min_steps: int = 0
    wait_band_share: float = 0.0  # share of the waiting time, 0 = off
    heading_follows_path: bool = False

    def _check_rush(self) -> None:
        if self.told_ramp_m < 0.0 or self.stand_tol_m < 0.0:
            raise ValueError(f"told_ramp_m ({self.told_ramp_m}) and stand_tol_m ({self.stand_tol_m}) must be >= 0")
        if self.told_ramp_m > 0.0:
            if self.pick_radius <= 0.0:
                raise ValueError("told_ramp_m needs pick_radius > 0 (the approach to the box)")
            if self.told_ramp_kind not in TOLD_RAMP_KINDS:
                raise ValueError(f"told_ramp_kind must be one of {TOLD_RAMP_KINDS}, not {self.told_ramp_kind!r}")
            if not 0.0 <= self.told_stop_speed < self.max_linear_velocity:
                raise ValueError(f"told_stop_speed ({self.told_stop_speed}) must be in [0, max_linear_velocity {self.max_linear_velocity})")
        if self.stand_tol_m > 0.0:
            if self.pick_radius <= 0.0 or self.approach_stop != "stand":
                raise ValueError("stand_tol_m needs pick_radius > 0 and approach_stop 'stand'")
            if stand_radius(self) > self.pick_radius:
                raise ValueError(f"the stand radius with stand_tol_m ({stand_radius(self)}) must not exceed pick_radius ({self.pick_radius}): "
                                 "the command would stand where the robot has not arrived")


    def _check_outcome_rules(self) -> None:
        if self.wait_zone not in WAIT_ZONES:
            raise ValueError(f"wait_zone must be one of {WAIT_ZONES}, not {self.wait_zone!r}")
        if self.wait_zone == "platform" and (not self.wait_on_goal or self.pick_radius > 0.0):
            raise ValueError("wait_zone 'platform' needs wait_on_goal and no pick_radius (the box line keeps its pick zone)")
        if self.wait_centre_max < 0.0 or self.wait_centre_gain <= 0.0 or self.wait_centre_dead < 0.0:
            raise ValueError(f"wait_centre_max ({self.wait_centre_max}) >= 0, wait_centre_gain ({self.wait_centre_gain}) > 0 and "
                             f"wait_centre_dead ({self.wait_centre_dead}) >= 0")
        if self.wait_band_min_steps < 0 or not 0.0 <= self.wait_band_share < 1.0:
            raise ValueError(f"wait_band_min_s >= 0 and wait_band_share in [0, 1), got {self.wait_band_min_steps} steps, {self.wait_band_share}")
        if (self.wait_centre_max > 0.0 or self.wait_as_standing or band_on(self) or self.wait_zone != "goal") and not self.wait_on_goal:
            raise ValueError("the wait keys (wait_zone, wait_centre_max, wait_as_standing, wait_band_*) need wait_on_goal")


WAIT_ZONES: Tuple[str, ...] = ("goal", "platform")


def band_on(spec: CommandSpec) -> bool:
    return spec.wait_band_min_steps > 0 or spec.wait_band_share > 0.0


def band_steps(spec: CommandSpec, threshold: Any) -> jax.Array:
    """Return the tolerance band around the waiting time in time steps. Shape [N]."""
    told = jnp.asarray(threshold, dtype=jnp.float32)
    return jnp.maximum(jnp.float32(spec.wait_band_min_steps), jnp.round(spec.wait_band_share * told)).astype(jnp.int32)


def wait_threshold(spec: CommandSpec, state: CommandState) -> Any:
    """Return the waiting time of the episode in time steps."""
    return spec.wait_steps if state.wait_target is None else state.wait_target


def in_wait_zone(spec: CommandSpec, distance: jax.Array, wait_zone: jax.Array | None = None) -> jax.Array:
    """Return True where the robot is in the zone where the waiting time counts. Shape [N]."""
    radius = spec.pick_radius if spec.pick_radius > 0.0 else spec.goal_tolerance
    near = distance <= radius
    if spec.wait_zone == "platform" and wait_zone is not None:
        near = near | wait_zone
    return near


def centring_command(spec: CommandSpec, distance: jax.Array, movement_heading_error: jax.Array) -> jax.Array:
    """Return the command toward the goal during the wait, in the yaw-only body frame, [N, 3]."""
    v = jnp.minimum(spec.wait_centre_gain * jnp.maximum(distance - spec.wait_centre_dead, 0.0), spec.wait_centre_max)
    return jnp.stack([v * jnp.cos(movement_heading_error), v * jnp.sin(movement_heading_error), jnp.zeros_like(v)], axis=1)


@dataclasses.dataclass(frozen=True)
class GaitSpec:
    dt: float
    gait_period: float
    gait_period_randomization_width: float
    randomize_phase: bool
    stand_phase_value: float

    @property
    def mean_gait_freq(self) -> float:
        return 1.0 / self.gait_period


def command_spec(config: Any, dt: float) -> CommandSpec:
    term = config.command.setup_terms.get("locomotion_command")
    if term is None:
        raise NotImplementedError("no 'locomotion_command' setup term; only the corridor goal command is ported")
    func_name = str(term.func).split(":")[-1]
    if func_name not in ("GoalLocomotionCommand", "StairsBoxCommand"):
        raise NotImplementedError(f"command term resolves to '{func_name}'; only GoalLocomotionCommand and StairsBoxCommand are ported")
    params = term.params or {}
    return CommandSpec(
        goal_tolerance=float(params["goal_tolerance"]),
        heading_gain=float(params["heading_gain"]),
        max_linear_velocity=float(params["max_linear_velocity"]),
        max_yaw_velocity=float(params["max_yaw_velocity"]),
        # With wait_seconds 0 the wait phase lasts one time step
        wait_steps=math.ceil(float(params.get("wait_seconds", 0.0)) / float(dt)),
        waypoint_lookahead=(None if params.get("waypoint_lookahead") is None else float(params["waypoint_lookahead"])),
        backward_start_probability=(
            float(params["backward_start_probability"]) if "backward_start_probability" in params else None
        ),
        wait_steps_max=_wait_steps_max(params, dt),
        return_turn=bool(params.get("return_turn", False)),
        turn_tolerance=float(params.get("turn_tolerance", 0.2)),
        success_end_steps=_success_end_steps(params, dt),
        success_end_steps_max=_success_end_steps_max(params, dt),
        wait_standoff=_wait_standoff(params),
        wait_on_goal=bool(params.get("wait_on_goal", False)),
        pick_radius=float(params.get("pick_radius", 0.0)),
        pick_approach_gain=float(params.get("pick_approach_gain", 1.0)),
        approach_stop=_approach_stop(params.get("approach_stop", "zone")),
        approach_stop_tolerance=float(params.get("approach_stop_tolerance", 0.0)),
        home_stop_tolerance=float(params.get("home_stop_tolerance", 0.0)),
        home_radius=float(params.get("home_radius", 0.0) or 0.0),
        unclamp_after_count=bool(params.get("unclamp_after_count", False)),
        random_start_margin=float(params.get("random_start_margin", 0.0)),
        return_walk_radius=float(params.get("return_walk_radius", 0.0)),
        wait_departure_tau=float(params.get("wait_departure_tau", 0.0)),
        wait_departure_radius=float(params.get("wait_departure_radius", 0.3)),
        wait_long_probability=float(params.get("wait_long_probability", 0.0) or 0.0),
        wait_long_steps_max=(None if params.get("wait_long_seconds_max") is None else math.ceil(float(params["wait_long_seconds_max"]) / float(dt))),
        told_ramp_m=float(params.get("told_ramp_m", 0.0) or 0.0),
        told_ramp_kind=str(params.get("told_ramp_kind", "sqrt")),
        told_stop_speed=float(params.get("told_stop_speed", 0.1)),
        stand_tol_m=_stand_tol_m(params),
        wait_zone=str(params.get("wait_zone", "goal") or "goal"),
        wait_centre_max=float(params.get("wait_centre_max", 0.0) or 0.0),
        wait_centre_gain=float(params.get("wait_centre_gain", 1.0)),
        wait_centre_dead=float(params.get("wait_centre_dead", 0.1)),
        wait_as_standing=bool(params.get("wait_as_standing", False)),
        wait_band_min_steps=int(math.ceil(float(params.get("wait_band_min_s", 0.0) or 0.0) / float(dt) - 1e-9)),
        wait_band_share=float(params.get("wait_band_share", 0.0) or 0.0),
        heading_follows_path=bool(params.get("heading_follows_path", False)),
    )


def _stand_tol_m(params: Mapping[str, Any]) -> float:
    pickup = params.get("pickup")
    return float(pickup.get("stand_tol_m", 0.0) or 0.0) if isinstance(pickup, Mapping) else 0.0


def _wait_standoff(params: Mapping[str, Any]) -> float:
    standoff = float(params.get("wait_standoff", 0.0))
    if standoff < 0.0:
        raise ValueError(f"wait_standoff must be >= 0, got {standoff}")
    if 0.0 < standoff <= 2.0 * float(params["goal_tolerance"]):
        raise ValueError(f"wait_standoff ({standoff}) must exceed twice goal_tolerance ({params['goal_tolerance']}): the robot "
                         "that arrived at the wait's place must still be outside the goal's tolerance, or the wait's end has no signal")
    return standoff


def _success_end_steps(params: Mapping[str, Any], dt: float) -> int | None:
    if params.get("end_at_success_seconds") is None:
        return None
    seconds = float(params["end_at_success_seconds"])
    if seconds < 0.0:
        raise ValueError(f"end_at_success_seconds must be >= 0, got {seconds}")
    return math.ceil(seconds / float(dt))


def _success_end_steps_max(params: Mapping[str, Any], dt: float) -> int | None:
    if params.get("end_at_success_seconds_max") is None:
        return None
    low = _success_end_steps(params, dt)
    if low is None:
        raise ValueError("end_at_success_seconds_max (the stay at home) needs end_at_success_seconds (its shortest stand)")
    high = math.ceil(float(params["end_at_success_seconds_max"]) / float(dt))
    if high < low:
        raise ValueError(f"end_at_success_seconds_max ({params['end_at_success_seconds_max']}) is below end_at_success_seconds "
                         f"({params['end_at_success_seconds']})")
    return high


def home_target_steps(spec: CommandSpec, internal_state: Mapping[str, Any]) -> Any:
    if spec.success_end_steps_max is None:
        return spec.success_end_steps
    return internal_state[HOME_TARGET_KEY]


def staying(spec: CommandSpec, internal_state: Mapping[str, Any]) -> jax.Array | None:
    """Return True where the stay on the start platform runs, or None without a drawn stay."""
    if spec.success_end_steps_max is None:
        return None
    return (internal_state[PHASE_KEY] == 3) & (internal_state[HOME_STEPS_KEY] < internal_state[HOME_TARGET_KEY])


STAY_PREFIX = "Stay/"
STAY_HOME, STAY_STAYED, STAY_LEFT, STAY_FELL, STAY_LEFT_S = (STAY_PREFIX + name for name in ("home", "stayed", "left", "fell", "left_s_sum"))
STAY_KEYS: Tuple[str, ...] = (STAY_HOME, STAY_STAYED, STAY_LEFT, STAY_FELL, STAY_LEFT_S)


def stay_info(internal_state: Mapping[str, Any], done: jax.Array, terminated: jax.Array, served: jax.Array,
              left_flags: jax.Array | None, per_term: Mapping[str, jax.Array], termination_spec: Any, dt: float) -> Dict[str, jax.Array]:
    home = done & (internal_state[PHASE_KEY] == 3)
    other = jnp.zeros_like(done)
    for term in termination_spec.terms:
        if not term.is_timeout and term.name != "left_home" and term.name in per_term:
            other = other | per_term[term.name]
    left_now = jnp.zeros_like(done) if left_flags is None else left_flags
    stayed = home & served
    left = home & ~stayed & terminated & left_now & ~other
    fell = home & ~stayed & ~left
    seconds = internal_state[HOME_STEPS_KEY].astype(jnp.float32) * float(dt)
    as_float = lambda flags: flags.astype(jnp.float32)  # noqa: E731
    return {STAY_HOME: as_float(home), STAY_STAYED: as_float(stayed), STAY_LEFT: as_float(left), STAY_FELL: as_float(fell),
            STAY_LEFT_S: jnp.where(left, seconds, 0.0).astype(jnp.float32)}


def stay_blank(num_envs: int) -> Dict[str, jax.Array]:
    return {key: jnp.zeros((num_envs,), dtype=jnp.float32) for key in STAY_KEYS}


def stay_shares(values: Mapping[str, float]) -> Dict[str, float] | None:
    if STAY_HOME not in values:
        return None
    home = float(values[STAY_HOME])
    if home <= 0.0:
        return {"stay_home": 0.0}
    out = {"stay_home": home, "stay_stayed": float(values[STAY_STAYED]) / home, "stay_left": float(values[STAY_LEFT]) / home,
           "stay_fell": float(values[STAY_FELL]) / home}
    left = float(values[STAY_LEFT])
    if left > 0.0:
        out["stay_left_after_s"] = float(values[STAY_LEFT_S]) / left
    return out


def _wait_steps_max(params: Mapping[str, Any], dt: float) -> int | None:
    if params.get("wait_seconds_max") is None:
        return None
    low, high = math.ceil(float(params.get("wait_seconds", 0.0)) / float(dt)), math.ceil(float(params["wait_seconds_max"]) / float(dt))
    if high < low:
        raise ValueError(f"wait_seconds_max ({params['wait_seconds_max']}) is below wait_seconds ({params.get('wait_seconds', 0.0)})")
    return high


def gait_spec(config: Any, dt: float) -> GaitSpec:
    term = config.command.setup_terms.get("locomotion_gait")
    params = {} if term is None else (term.params or {})
    return GaitSpec(
        dt=float(dt),
        gait_period=float(params.get("gait_period", 1.0)),
        gait_period_randomization_width=float(params.get("gait_period_randomization_width", 0.0)),
        randomize_phase=bool(params.get("randomize_phase", True)),
        stand_phase_value=float(params.get("stand_phase_value", math.pi)),
    )


def wait_over(spec: CommandSpec, state: CommandState) -> jax.Array:
    threshold = spec.wait_steps if state.wait_target is None else state.wait_target
    return state.wait_steps >= threshold


def command_goal(spec: CommandSpec, state: CommandState) -> jax.Array:
    if spec.wait_standoff <= 0.0:
        return state.goal_position
    heading = state.corridor_heading
    offset = spec.wait_standoff * jnp.stack([jnp.cos(heading), jnp.sin(heading), jnp.zeros_like(heading)], axis=-1)
    short = (state.phase == 0) | ((state.phase == 1) & ~wait_over(spec, state))
    return jnp.where(short[:, None], state.goal_position - offset, state.goal_position)


def waypoint_targets(spec: CommandSpec, state: CommandState, root_pos: jax.Array, stone_columns: jax.Array, path: Any = None) -> jax.Array:
    """Return the pure-pursuit point on the stone path. Shape [N, 2]."""
    positions = root_pos[:, :2]
    forward = (state.phase < 2)[:, None]
    if path is None:
        along = (stone_columns[:, :, 0] - positions[:, :1]) * jnp.where(forward, 1.0, -1.0)
    else:
        along = (path.coordinate(stone_columns) - path.coordinate(positions[:, None, :])) * jnp.where(forward, 1.0, -1.0)
    distance = _norm(stone_columns - positions[:, None, :], axis=-1)
    candidate = (along > 0.0) & (distance >= spec.waypoint_lookahead)
    index = jnp.argmin(jnp.where(candidate, along, jnp.inf), axis=1)
    target = jnp.take_along_axis(stone_columns, index[:, None, None], axis=1)[:, 0]
    return jnp.where(jnp.any(candidate, axis=1)[:, None], target, command_goal(spec, state)[:, :2])


def slowdown_radius(spec: CommandSpec) -> Tuple[float, float]:
    """Return the slowdown distance from the goal (m) before the return and on the return."""
    slow = spec.max_linear_velocity / spec.pick_approach_gain
    before = ((spec.pick_radius if spec.approach_stop == "zone" else 0.0) + slow) if spec.pick_radius > 0.0 else spec.goal_tolerance
    if spec.told_ramp_m > 0.0:
        before = stand_radius(spec) + spec.told_ramp_m
    after = slow if spec.home_stop_tolerance > 0.0 else spec.goal_tolerance
    return float(before), float(after)


def stand_radius(spec: CommandSpec) -> float:
    if spec.approach_stop == "zone":
        return float(spec.pick_radius)
    base = spec.approach_stop_tolerance if spec.approach_stop_tolerance > 0.0 else spec.goal_tolerance
    return float(base + spec.stand_tol_m) if spec.stand_tol_m > 0.0 else float(base)


def approach_factor(spec: CommandSpec, distance: jax.Array) -> jax.Array:
    """Return the approach speed of the command as a share of max_linear_velocity. Shape [N]."""
    if spec.told_ramp_m <= 0.0:
        offset = spec.pick_radius if spec.approach_stop == "zone" else 0.0
        return jnp.clip(spec.pick_approach_gain * (distance - offset) / spec.max_linear_velocity, 0.0, 1.0)
    x = jnp.clip((distance - stand_radius(spec)) / spec.told_ramp_m, 0.0, 1.0)
    v0, v1 = spec.told_stop_speed, spec.max_linear_velocity
    if spec.told_ramp_kind == "sqrt":
        told = jnp.sqrt(v0 * v0 + (v1 * v1 - v0 * v0) * x)
    else:
        told = v0 + (v1 - v0) * 0.5 * (1.0 - jnp.cos(jnp.pi * x))
    return jnp.clip(told / v1, 0.0, 1.0)


def approach_told_speed(spec: CommandSpec, distance: jax.Array) -> jax.Array:
    distance = jnp.asarray(distance, dtype=jnp.float32)
    return jnp.where(distance <= stand_radius(spec), 0.0, spec.max_linear_velocity * approach_factor(spec, distance))


def _approach_stop(value: Any) -> str:
    if value not in ("zone", "stand"):
        raise ValueError(f"locomotion_command: approach_stop must be 'zone' or 'stand', not {value!r}")
    return str(value)


def update_commands(
    spec: CommandSpec,
    state: CommandState,
    root_pos: jax.Array,
    root_quat: jax.Array,
    stone_columns: jax.Array | None = None,
    path: Any = None,
    in_zone: jax.Array | None = None,
) -> CommandState:
    """Return the state with the velocity command of the current phase. root_quat: xyzw."""
    position_error = command_goal(spec, state)[:, :2] - root_pos[:, :2]
    distance = _norm(position_error, axis=1)

    _, _, yaw = get_euler_xyz(root_quat)
    movement_heading = jnp.arctan2(position_error[:, 1], position_error[:, 0])
    movement_heading_error = wrap_to_pi(movement_heading - yaw)
    if path is not None:
        state = state.replace(corridor_heading=path.heading(root_pos[:, :2]))
    heading_error = wrap_to_pi(heading_target(spec, state) - yaw)

    command_x = spec.max_linear_velocity * jnp.cos(movement_heading_error)
    command_y = spec.max_linear_velocity * jnp.sin(movement_heading_error)
    command_yaw = jnp.clip(spec.heading_gain * heading_error, -spec.max_yaw_velocity, spec.max_yaw_velocity)
    turning = None
    if spec.return_turn:
        turning = (state.phase == 2) & ~state.turned
        command_x = jnp.where(turning, 0.0, command_x)
        command_y = jnp.where(turning, 0.0, command_y)
        command_yaw = jnp.where(turning, turn_yaw_command(spec, heading_error, state.turn_sign), command_yaw)

    approach = None
    if spec.pick_radius > 0.0:
        approach = approach_factor(spec, distance)
        approach = jnp.where(state.phase <= 1, approach, 1.0)
        if state.box_task is not None:
            approach = jnp.where(state.box_task, approach, 1.0)
        command_x = command_x * approach
        command_y = command_y * approach
    if spec.home_stop_tolerance > 0.0:
        home_slow = jnp.where(state.phase == 2, jnp.clip(spec.pick_approach_gain * distance / spec.max_linear_velocity, 0.0, 1.0), 1.0)
        command_x = command_x * home_slow
        command_y = command_y * home_slow
        approach = home_slow if approach is None else approach * home_slow
    if spec.wait_standoff > 0.0:
        standing = (distance <= spec.goal_tolerance) | ((state.phase == 1) & ~wait_over(spec, state)) | (state.phase == 3)
    elif spec.wait_on_goal:
        # During the wait the command stands only at the goal and sends a robot that left it back
        home_tolerance = (spec.home_stop_tolerance if spec.home_stop_tolerance > 0.0
                          else spec.home_radius if spec.home_radius > 0.0 else spec.goal_tolerance)
        tolerance = jnp.where(state.phase <= 1, stand_radius(spec), home_tolerance) if spec.pick_radius > 0.0 else home_tolerance
        if spec.pick_radius > 0.0 and state.box_task is not None:
            tolerance = jnp.where(state.box_task, tolerance, home_tolerance)
        standing = (distance <= tolerance) | (state.phase == 3)
    else:
        standing = (distance <= spec.goal_tolerance) | (state.phase == 1) | (state.phase == 3)
    commands = jnp.stack([command_x, command_y, command_yaw], axis=1)
    commands = jnp.where(standing[:, None], 0.0, commands)

    # Privileged command, aimed at the stone path
    if spec.waypoint_lookahead is None or stone_columns is None:
        waypoint_commands = commands
    else:
        error = waypoint_targets(spec, state, root_pos, stone_columns, path) - root_pos[:, :2]
        waypoint_heading_error = wrap_to_pi(jnp.arctan2(error[:, 1], error[:, 0]) - yaw)
        waypoint_x = spec.max_linear_velocity * jnp.cos(waypoint_heading_error)
        waypoint_y = spec.max_linear_velocity * jnp.sin(waypoint_heading_error)
        if approach is not None:
            waypoint_x = waypoint_x * approach
            waypoint_y = waypoint_y * approach
        if turning is not None:
            waypoint_x = jnp.where(turning, 0.0, waypoint_x)
            waypoint_y = jnp.where(turning, 0.0, waypoint_y)
        waypoint_yaw = command_yaw
        if spec.heading_follows_path:
            path_error = wrap_to_pi(path_heading_target(spec, state, error) - yaw)
            waypoint_yaw = jnp.clip(spec.heading_gain * path_error, -spec.max_yaw_velocity, spec.max_yaw_velocity)
            if turning is not None:
                waypoint_yaw = jnp.where(turning, command_yaw, waypoint_yaw)
        waypoint_commands = jnp.stack([waypoint_x, waypoint_y, waypoint_yaw], axis=1)
        waypoint_commands = jnp.where(standing[:, None], 0.0, waypoint_commands)
    if spec.wait_centre_max > 0.0 or spec.wait_as_standing:
        waiting = (state.phase == 1) & (in_wait_zone(spec, distance) if in_zone is None else in_zone)
        if spec.wait_centre_max > 0.0:
            centre = centring_command(spec, distance, movement_heading_error)
            commands = jnp.where(waiting[:, None], centre, commands)
            waypoint_commands = jnp.where(waiting[:, None], centre, waypoint_commands)
        if spec.wait_as_standing:
            state = state.replace(wait_standing=waiting)
    return state.replace(commands=commands, distance_to_goal=distance, waypoint_commands=waypoint_commands)


def step(
    spec: CommandSpec,
    state: CommandState,
    root_pos: jax.Array,
    root_quat: jax.Array,
    stone_columns: jax.Array | None = None,
    path: Any = None,
    pickup_gate: jax.Array | None = None,
    place_gate: jax.Array | None = None,
    wait_gate: jax.Array | None = None,
    home_point: jax.Array | None = None,
    home_gate: jax.Array | None = None,
    wait_zone: jax.Array | None = None,
) -> CommandState:
    """Advance the phase of every environment, then compute the new command."""
    goal_distance = _norm(command_goal(spec, state)[:, :2] - root_pos[:, :2], axis=1)
    arrived = goal_distance <= spec.goal_tolerance
    arrived_box = goal_distance <= spec.pick_radius if spec.pick_radius > 0.0 else arrived
    if spec.pick_radius > 0.0 and state.box_task is not None:
        arrived_box = jnp.where(state.box_task, arrived_box, arrived)
    if spec.wait_zone == "platform" and wait_zone is not None:
        arrived_box = arrived_box | wait_zone
    counting = (state.phase == 1) & arrived_box if spec.wait_on_goal else state.phase == 1
    wait_steps = state.wait_steps + counting.astype(state.wait_steps.dtype)

    if spec.home_stop_tolerance > 0.0:
        phase = jnp.where((state.phase == 2) & (goal_distance <= spec.home_stop_tolerance), 3, state.phase)
    elif spec.home_radius > 0.0:
        phase = jnp.where((state.phase == 2) & (goal_distance <= spec.home_radius), 3, state.phase)
    else:
        phase = jnp.where((state.phase == 2) & arrived, 3, state.phase)
    phase = jnp.where((phase == 0) & (arrived_box if pickup_gate is None else arrived_box & pickup_gate), 1, phase)

    threshold = spec.wait_steps if state.wait_target is None else state.wait_target
    start_backward = (phase == 1) & (wait_steps >= threshold)
    if band_on(spec):
        # A robot that leaves the wait zone within the tolerance band has served its waiting time
        start_backward = start_backward | ((phase == 1) & ~arrived_box & (wait_steps >= threshold - band_steps(spec, threshold)))
    if wait_gate is not None:
        start_backward = start_backward & wait_gate
    goal_position = jnp.where(start_backward[:, None], state.start_position, state.goal_position)
    phase = jnp.where(start_backward, 2, phase)
    if home_point is not None:
        goal_position = jnp.where((phase >= 2)[:, None], home_point, goal_position)

    advanced = state.replace(phase=phase, wait_steps=wait_steps, goal_position=goal_position)
    if state.home_steps is not None:
        # Count with the old phase so that the arriving time step does not count as a stay
        at_home = state.phase == 3 if place_gate is None else (state.phase == 3) & place_gate
        if home_gate is not None:
            at_home = (state.phase >= 2) & home_gate & (True if place_gate is None else place_gate)
        advanced = advanced.replace(home_steps=state.home_steps + at_home.astype(state.home_steps.dtype))
    if spec.return_turn:
        _, _, yaw = get_euler_xyz(root_quat)
        advanced = advance_turn(spec, advanced, yaw)
    zone_now = arrived_box if (spec.wait_centre_max > 0.0 or spec.wait_as_standing) else None
    return update_commands(spec, advanced, root_pos, root_quat, stone_columns, path, in_zone=zone_now)


def heading_target(spec: CommandSpec, state: CommandState) -> jax.Array:
    if not spec.return_turn:
        return state.corridor_heading
    if state.turn_active is None:
        return jnp.where(state.phase >= 2, state.corridor_heading + jnp.pi, state.corridor_heading)
    return jnp.where((state.phase >= 2) & state.turn_active, state.corridor_heading + jnp.pi, state.corridor_heading)


def path_heading_target(spec: CommandSpec, state: CommandState, pursuit_error: jax.Array) -> jax.Array:
    base = heading_target(spec, state)
    if not spec.return_turn:
        forward_return = jnp.zeros_like(state.phase, dtype=bool)
    else:
        forward_return = jnp.ones_like(state.phase, dtype=bool) if state.turn_active is None else state.turn_active
    forwards = (state.phase == 0) | ((state.phase == 2) & forward_return)
    sign = jnp.where(forwards, 1.0, -1.0)
    leg = jnp.arctan2(sign * pursuit_error[:, 1], sign * pursuit_error[:, 0])
    reach = jnp.clip(_norm(pursuit_error, axis=1) / spec.waypoint_lookahead, 0.0, 1.0)
    reach = reach * reach
    reach = jnp.where((state.phase == 0) | (state.phase == 2), reach, 0.0)
    return base + reach * wrap_to_pi(leg - base)


def turn_yaw_command(spec: CommandSpec, heading_error: jax.Array, turn_sign: jax.Array) -> jax.Array:
    other_way = (heading_error * turn_sign < 0.0) & (jnp.abs(heading_error) > 0.5 * jnp.pi)
    error = jnp.where(other_way, heading_error + 2.0 * jnp.pi * turn_sign, heading_error)
    return jnp.clip(spec.heading_gain * error, -spec.max_yaw_velocity, spec.max_yaw_velocity)


def advance_turn(spec: CommandSpec, state: CommandState, yaw: jax.Array) -> CommandState:
    """Fix the turn direction at the start of the return and mark the end of the turn."""
    returning = state.phase == 2
    error = wrap_to_pi(state.corridor_heading + jnp.pi - yaw)
    unlatched = returning & ~state.turned & (state.turn_sign == 0.0)
    turn_sign = jnp.where(unlatched, jnp.where(error < 0.0, -1.0, 1.0), state.turn_sign)
    turned = state.turned | (returning & (jnp.abs(error) < spec.turn_tolerance))
    return state.replace(turn_sign=turn_sign, turned=turned)


def reset(
    spec: CommandSpec,
    key: jax.Array,
    goal_position: jax.Array,
    start_position: jax.Array,
    root_pos: jax.Array,
    root_quat: jax.Array,
    difficulty: jax.Array,
    is_evaluating: bool = False,
    stone_columns: jax.Array | None = None,
    heading_reference: jax.Array | None = None,
    path: Any = None,
    turn_active: jax.Array | None = None,
    random_wait: jax.Array | None = None,
    box_task: jax.Array | None = None,
    backward_probability: jax.Array | None = None,
) -> Tuple[CommandState, jax.Array]:
    """Return the reset state and the root shift that the caller must add. root_quat: xyzw."""
    if turn_active is not None and not spec.return_turn:
        raise ValueError("turn_active (the mode coin) needs the return's turn (return_turn)")
    if random_wait is not None and spec.wait_steps_max is None:
        raise ValueError("random_wait (the wait coin) needs the per-episode wait (wait_seconds_max)")
    num_envs = start_position.shape[0]
    axis_goal = goal_position if heading_reference is None else heading_reference
    corridor_heading = jnp.arctan2(
        axis_goal[:, 1] - start_position[:, 1], axis_goal[:, 0] - start_position[:, 0]
    )
    phase = jnp.zeros((num_envs,), dtype=jnp.int32)
    wait_steps = jnp.zeros((num_envs,), dtype=jnp.int32)

    if is_evaluating or spec.backward_start_probability is None:
        started_backward = jnp.zeros((num_envs,), dtype=bool)
        delta = jnp.zeros_like(start_position)
    else:
        draw = jax.random.uniform(key, (num_envs,))
        started_backward = (difficulty == 0.0) & (draw < (spec.backward_start_probability if backward_probability is None
                                                          else backward_probability))
        delta = jnp.where(started_backward[:, None], goal_position - start_position, 0.0)
        goal_position = jnp.where(started_backward[:, None], start_position, goal_position)
        phase = jnp.where(started_backward, 2, phase)

    wait_target = None
    if spec.wait_steps_max is not None:
        wait_target = jax.random.randint(
            jax.random.fold_in(key, 1), (num_envs,), spec.wait_steps, spec.wait_steps_max + 1, dtype=jnp.int32
        )
        if spec.wait_long_probability > 0.0:
            low, high = math.log(max(spec.wait_steps_max, 1)), math.log(spec.wait_long_steps_max)
            u = jax.random.uniform(jax.random.fold_in(key, 11), (num_envs,))
            long_wait = jnp.round(jnp.exp(low + u * (high - low))).astype(jnp.int32)
            coin = jax.random.uniform(jax.random.fold_in(key, 12), (num_envs,)) < spec.wait_long_probability
            wait_target = jnp.where(coin, long_wait, wait_target)
        if random_wait is not None:
            wait_target = jnp.where(random_wait, wait_target, jnp.int32(spec.wait_steps))
        if spec.wait_on_goal:
            # A backward start begins on the second platform with no waiting time left
            wait_target = jnp.where(started_backward, jnp.int32(0), wait_target)

    home_target = None
    if spec.success_end_steps_max is not None:
        home_target = jax.random.randint(
            jax.random.fold_in(key, 113), (num_envs,), spec.success_end_steps, spec.success_end_steps_max + 1, dtype=jnp.int32
        )

    state = CommandState(
        commands=jnp.zeros((num_envs, 3)),
        phase=phase,
        wait_steps=wait_steps,
        goal_position=goal_position,
        start_position=start_position,
        corridor_heading=corridor_heading,
        started_backward=started_backward,
        distance_to_goal=jnp.zeros((num_envs,)),
        waypoint_commands=jnp.zeros((num_envs, 3)),
        wait_target=wait_target,
        turned=(None if not spec.return_turn else jnp.zeros((num_envs,), dtype=bool) if turn_active is None else ~turn_active),
        turn_sign=jnp.zeros((num_envs,)) if spec.return_turn else None,
        home_steps=jnp.zeros((num_envs,), dtype=jnp.int32) if spec.success_end_steps is not None else None,
        turn_active=turn_active,
        box_task=box_task,
        home_target=home_target,
    )
    return update_commands(spec, state, root_pos + delta, root_quat, stone_columns, path), delta


def reset_gait(
    spec: GaitSpec, key: jax.Array, num_envs: int, is_evaluating: bool = False
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Return (phase_offset, gait_freq, phase_dt) with the two feet in anti-phase."""
    freq_key, phase_key = jax.random.split(key)

    if is_evaluating or spec.gait_period_randomization_width <= 0.0:
        gait_freq = jnp.full((num_envs, 1), spec.mean_gait_freq)
    else:
        gait_freq = jax.random.uniform(
            freq_key,
            (num_envs, 1),
            minval=spec.mean_gait_freq - spec.gait_period_randomization_width,
            maxval=spec.mean_gait_freq + spec.gait_period_randomization_width,
        )

    if is_evaluating:
        first = jnp.zeros((num_envs, 1))
        second = jnp.full((num_envs, 1), -jnp.pi)
    elif spec.randomize_phase:
        first = jax.random.uniform(phase_key, (num_envs, 1), minval=-jnp.pi, maxval=jnp.pi)
        second = jnp.fmod(first + 2 * jnp.pi, 2 * jnp.pi) - jnp.pi
    else:
        first = jnp.zeros((num_envs, 1))
        second = jnp.zeros((num_envs, 1))

    phase_offset = jnp.concatenate([first, second], axis=1)
    phase_dt = 2 * jnp.pi * spec.dt * gait_freq
    return phase_offset, gait_freq, phase_dt


def gait_phase(
    spec: GaitSpec,
    episode_length: jax.Array,
    phase_dt: jax.Array,
    phase_offset: jax.Array,
    commands: jax.Array,
    force_run: jax.Array | None = None,
) -> jax.Array:
    phase = episode_length[:, None] * phase_dt + phase_offset
    phase = jnp.fmod(phase + jnp.pi, 2 * jnp.pi) - jnp.pi
    standing = (_norm(commands[:, :2], axis=1) < 0.01) & (jnp.abs(commands[:, 2]) < 0.01)
    if force_run is not None:
        standing = standing & ~force_run
    return jnp.where(standing[:, None], spec.stand_phase_value, phase)


def departure_count_end(count_end_step: jax.Array, count_end_pos: jax.Array, phase_before: jax.Array, phase_now: jax.Array,
                        episode_length: jax.Array, root_xy: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return the time step and the robot's xy position where the wait of this episode ended."""
    ended_now = (phase_before == 1) & (phase_now == 2)
    return (jnp.where(ended_now, episode_length, count_end_step), jnp.where(ended_now[:, None], root_xy, count_end_pos))


def departure_pay(count_end_step: jax.Array, count_end_pos: jax.Array, departed: jax.Array, episode_length: jax.Array,
                  root_xy: jax.Array, radius: float, tau: float, dt: float) -> tuple[jax.Array, jax.Array]:
    """Return (reward, departed), paid once when the robot has moved radius away after the wait."""
    moved = jnp.sqrt(jnp.sum(jnp.square(root_xy - count_end_pos), axis=-1))
    now = (count_end_step >= 0) & (moved > radius) & ~departed
    delay = jnp.maximum(episode_length - count_end_step, 0).astype(jnp.float32) * dt
    return jnp.where(now, jnp.exp(-delay / tau), 0.0).astype(jnp.float32), departed | now

