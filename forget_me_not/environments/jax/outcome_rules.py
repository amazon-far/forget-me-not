"""Time limits that end a stalled episode, and logs of why and where each episode ends."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp

PICK_TERM, HOME_TERM, LEFT_TERM, DEPART_TERM = "pick_timeout", "unplaced_timeout", "left_early", "stood_far"
TERM_NAMES = (PICK_TERM, HOME_TERM, LEFT_TERM, DEPART_TERM)

# The clocks count time steps
PICK_CLOCK_KEY = "outcome_pick_clock"
HOME_CLOCK_KEY = "outcome_home_clock"
DEPART_CLOCK_KEY = "outcome_depart_clock"
DEPARTED_KEY = "outcome_departed"
PICK_STAND_CLOCK_KEY = "outcome_pick_stand_clock"
PICK_STARTS = ("zone", "stand")

# The phase is 0 on the way out, 1 in the waiting time, 2 on the return and 3 at the start platform
PLACES: Tuple[str, ...] = ("out", "far", "back", "home")
OUT, FAR, BACK, HOME = range(4)
TIMEOUT, SUCCESS, RETURN, NONFINITE = "timeout", "home", "return_timeout", "nonfinite"
DRILL = "drill_done"
END_PREFIX = "EndCause/"
START_PREFIX = "EndStart/"
START_GROUPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("home", ("spawn",)), ("pick", ("pick", "rise", "squat", "squat_rise")), ("carry", ("carry", "carry_own", "walk")),
    ("place", ("place", "setdown")))
PASS_ALL_KEY = "Env/pass_all"


@dataclasses.dataclass(frozen=True)
class ClockParams:
    seconds: float
    start: str = "zone"

    def steps(self, dt: float) -> int:
        return int(math.ceil(float(self.seconds) / float(dt) - 1e-9))


def params_from_term(term: Any) -> ClockParams | None:
    if term is None:
        return None
    given = dict(term.params or {})
    allowed = {"seconds", "start"} if term.name == PICK_TERM else {"seconds"}
    unknown = set(given) - allowed
    if unknown or "seconds" not in given:
        extra = " (and optionally start)" if term.name == PICK_TERM else ""
        raise ValueError(f"{term.name}: needs exactly the param seconds{extra}, got {sorted(given)}")
    start = str(given.get("start", "zone"))
    if start not in PICK_STARTS:
        raise ValueError(f"{term.name}: start must be one of {PICK_STARTS}, not {start!r}")
    out = ClockParams(seconds=float(given["seconds"]), start=start)
    if not out.seconds > 0.0:
        raise ValueError(f"{term.name}: seconds must be > 0, got {out.seconds}")
    if term.is_timeout:
        raise ValueError(f"{term.name} is a real termination (is_timeout false): a stall is a failure")
    return out


def initial_state(num_envs: int, pick: bool, home: bool, depart: bool = False, pick_stand: bool = False) -> Dict[str, jax.Array]:
    out = {}
    if pick_stand:
        out[PICK_STAND_CLOCK_KEY] = jnp.zeros((num_envs,), dtype=jnp.int32)
    if depart:
        out[DEPART_CLOCK_KEY] = jnp.zeros((num_envs,), dtype=jnp.int32)
        out[DEPARTED_KEY] = jnp.zeros((num_envs,), dtype=bool)
    if pick:
        out[PICK_CLOCK_KEY] = jnp.zeros((num_envs,), dtype=jnp.int32)
    if home:
        out[HOME_CLOCK_KEY] = jnp.zeros((num_envs,), dtype=jnp.int32)
    return out


def tick(clock: jax.Array, on: jax.Array) -> jax.Array:
    """Advance the clock by one step where it already runs or where on starts it."""
    return jnp.where((clock > 0) | on, clock + 1, clock).astype(jnp.int32)


def pick_clocks(params: ClockParams, zone_clock: jax.Array, stand_clock: jax.Array | None, phase: jax.Array, dist: jax.Array,
                pick_radius: float, stand_radius: float, dt: float) -> Tuple[jax.Array, jax.Array | None, jax.Array]:
    """Return the zone clock, the stand clock and the clock that the pick time limit reads."""
    zone = tick(zone_clock, (phase <= 1) & (dist <= pick_radius))
    if params.start == "zone":
        return zone, None, zone
    if stand_clock is None:
        raise ValueError("pick_clocks: start 'stand' needs the stand clock (initial_state pick_stand)")
    stand = tick(stand_clock, (phase <= 1) & ((dist <= stand_radius) | (zone >= params.steps(dt))))
    return zone, stand, stand


def pick_over(clock: jax.Array, phase: jax.Array, threshold: Any, extra_steps: int) -> jax.Array:
    return (clock >= jnp.asarray(threshold, dtype=jnp.int32) + int(extra_steps)) & (phase <= 1)


def home_over(clock: jax.Array, home_steps: jax.Array, window_steps: int) -> jax.Array:
    return (clock >= int(window_steps)) & (home_steps <= 0)


def departed(was: jax.Array, phase: jax.Array, turned: jax.Array | None, on_far: jax.Array) -> jax.Array:
    done = jnp.ones_like(was) if turned is None else turned.astype(bool)
    return was | ((phase >= 2) & done & ~on_far)


def depart_over(clock: jax.Array, phase: jax.Array, gone: jax.Array, on_home: jax.Array, window_steps: int) -> jax.Array:
    return (clock >= int(window_steps)) & (phase == 2) & ~gone & ~on_home


def split_left_early(no_progress: jax.Array, phase: jax.Array, in_zone: jax.Array) -> Tuple[jax.Array, jax.Array]:
    left = no_progress & (phase == 1) & ~in_zone
    return no_progress & ~left, left


def place(phase: jax.Array, on_start: jax.Array, on_far: jax.Array) -> jax.Array:
    home = (phase == 3) | ((phase >= 2) & on_start)
    return jnp.where(home, HOME, jnp.where(on_far, FAR, jnp.where(phase <= 0, OUT, BACK))).astype(jnp.int32)


def cause_names(termination_spec: Any, drill: bool = False) -> Tuple[str, ...]:
    return tuple(t.name for t in termination_spec.terms if not t.is_timeout) + (TIMEOUT, SUCCESS, RETURN, NONFINITE) + ((DRILL,) if drill else ())


def cause_code(termination_spec: Any, per_term: Mapping[str, jax.Array], truncated: jax.Array, success: jax.Array,
               return_pass: jax.Array, drill_end: jax.Array | None = None) -> jax.Array:
    """Return the index into cause_names of what ends each episode."""
    fired = [t for t in termination_spec.terms if not t.is_timeout]
    n = len(fired)
    code = jnp.where(truncated, jnp.where(success, n + 1, jnp.where(return_pass, n + 2, n)), n + 3).astype(jnp.int32)
    if drill_end is not None:
        code = jnp.where(truncated & drill_end & ~success & ~return_pass, n + 4, code).astype(jnp.int32)
    for index in reversed(range(n)):
        code = jnp.where(per_term[fired[index].name], index, code)
    return code


def _cells(names: Sequence[str]) -> Tuple[Tuple[str, int, int], ...]:
    return tuple((name, i, p) for i, name in enumerate(names) for p in range(len(PLACES)) if not (name == SUCCESS and p != HOME))


def end_info(termination_spec: Any, code: jax.Array, where: jax.Array, drill: bool = False) -> Dict[str, jax.Array]:
    return {f"{END_PREFIX}{name}@{PLACES[p]}": ((code == i) & (where == p)).astype(jnp.float32)
            for name, i, p in _cells(cause_names(termination_spec, drill))}


def start_group(start: jax.Array, start_types: Sequence[str]) -> jax.Array:
    group = jnp.full(start.shape, -1, dtype=jnp.int32)
    for g, (_, names) in enumerate(START_GROUPS):
        for name in names:
            if name in start_types:
                group = jnp.where(start == start_types.index(name), g, group)
    return group


def start_info(termination_spec: Any, code: jax.Array, where: jax.Array, group: jax.Array, drill: bool = False) -> Dict[str, jax.Array]:
    out = {}
    for g, (gname, _) in enumerate(START_GROUPS):
        in_group = group == g
        out[f"{START_PREFIX}start@{gname}"] = in_group.astype(jnp.float32)
        for name, i, p in _cells(cause_names(termination_spec, drill)):
            out[f"{START_PREFIX}{name}@{PLACES[p]}@{gname}"] = ((code == i) & (where == p) & in_group).astype(jnp.float32)
    return out


def blank(termination_spec: Any, num_envs: int, box: bool, drill: bool = False) -> Dict[str, jax.Array]:
    z = jnp.zeros((num_envs,), dtype=jnp.int32)
    out = end_info(termination_spec, z - 1, z, drill)
    if box:
        out.update(start_info(termination_spec, z - 1, z, z - 1, drill))
    out[PASS_ALL_KEY] = jnp.zeros((num_envs,), dtype=jnp.float32)
    return {k: jnp.zeros_like(v) for k, v in out.items()}
