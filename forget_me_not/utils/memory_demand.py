"""Set the stone columns and the waiting time of a config and size its episode and terrain."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

# Reference round trip that the rules scale from, lengths in m
E6_COLUMNS = 8
E6_PITCH = 0.69
E6_PLATFORM_SIZE = 2.4
E6_TERRAIN_LENGTH = 11.0
E6_EPISODE_S = 30.0
COMMAND_SPEED = 0.7  # m/s
GOAL_TOLERANCE = 0.2

FAR_PLATFORM_OFFSET = 0.9  # m, centre past the last column
FAR_PLATFORM_LENGTH = 1.8


def far_edge(columns: int, pitch: float = E6_PITCH, platform_size: float = E6_PLATFORM_SIZE) -> float:
    return 0.5 + platform_size + columns * pitch + FAR_PLATFORM_LENGTH


def one_way_m(columns: int, pitch: float = E6_PITCH, platform_size: float = E6_PLATFORM_SIZE,
              tolerance: float = GOAL_TOLERANCE) -> float:
    return 0.5 * platform_size + columns * pitch + FAR_PLATFORM_OFFSET - tolerance


def walk_s(columns: int, pitch: float = E6_PITCH, platform_size: float = E6_PLATFORM_SIZE,
           speed: float = COMMAND_SPEED) -> float:
    return 2.0 * one_way_m(columns, pitch, platform_size) / speed


def episode_length_s(columns: int, wait: float = 0.0, pitch: float = E6_PITCH,
                     platform_size: float = E6_PLATFORM_SIZE) -> float:
    """Scale the episode of the reference round trip to the walk time, then add the waiting time."""
    slack = E6_EPISODE_S / walk_s(E6_COLUMNS)
    needed = slack * walk_s(columns, pitch, platform_size) + wait
    return float(max(E6_EPISODE_S, math.ceil(round(needed, 6))))


TURN_SECONDS = 5.0
MOVING_SECONDS = 12.0
REAL_BOX_SECONDS = 8.0
WAIT_FIRST_SECONDS = 2.0


def has_turn(config: Any) -> bool:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    return term is not None and bool((term.params or {}).get("return_turn", False))


def has_moving_stones(config: Any) -> bool:
    return bool(getattr(config.terrain.terrain_term, "corridor_moving_stones", False))


def has_real_box(config: Any) -> bool:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    return term is not None and bool((term.params or {}).get("pickup_box"))


def with_full_box_range(config: Any) -> Any:
    """Return config with the box drawn from its full size range at every curriculum difficulty."""
    if not has_real_box(config):
        return config
    term = config.command.setup_terms["locomotion_command"]
    pickup = dict((term.params or {}).get("pickup") or {})
    if pickup.get("draw_level_source") == "stones":
        pickup["draw_level_source"] = "full"
    elif pickup.get("size_scale_range_start") is None:
        return config
    else:
        del pickup["size_scale_range_start"]
    term = dataclasses.replace(term, params={**term.params, "pickup": pickup})
    command = dataclasses.replace(config.command, setup_terms={**config.command.setup_terms, "locomotion_command": term})
    return dataclasses.replace(config, command=command)


def has_wait_first(config: Any) -> bool:
    term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
    return term is not None and float((term.params or {}).get("wait_standoff") or 0.0) > 0.0


def s_episode_length_s(columns: int, wait: float = 0.0, turn: bool = False, moving: bool = False, pitch: float = E6_PITCH,
                       platform_size: float = E6_PLATFORM_SIZE, real_box: bool = False, wait_first: bool = False) -> float:
    """Return the episode length in s of a stepping stones task with its extra times."""
    return (episode_length_s(columns, wait, pitch, platform_size) + TURN_SECONDS * bool(turn) + REAL_BOX_SECONDS * bool(real_box)
            + WAIT_FIRST_SECONDS * bool(wait_first) + MOVING_SECONDS * bool(moving))


def tile_length(columns: int, terrain_term: Any) -> float:
    grown = terrain_term.terrain_length + (columns - terrain_term.corridor_stone_columns) * terrain_term.corridor_stone_pitch
    length = float(max(terrain_term.terrain_length, math.ceil(round(grown, 6))))
    edge = far_edge(columns, terrain_term.corridor_stone_pitch, terrain_term.platform_size)
    assert edge <= length + 1e-6, f"{columns} columns need a {edge:.2f} m tile, the rule gave {length}"
    return length


LENGTH_CURRICULUM_KEYS = ("length_start", "length_frontier", "length_demote_probability")


def without_length_curriculum(config: Any) -> Any:
    curriculum = getattr(config, "curriculum", None)
    terms = dict(getattr(curriculum, "setup_terms", None) or {})
    term = terms.get("corridor")
    params = dict(term.params or {}) if term is not None else {}
    if params.get("length_start") is None:
        return config
    for key in LENGTH_CURRICULUM_KEYS:
        params.pop(key, None)
    terms["corridor"] = dataclasses.replace(term, params=params)
    return dataclasses.replace(config, curriculum=dataclasses.replace(curriculum, setup_terms=terms))


MIX_LENGTH_KEYS = ("mix_random_length_probability", "mix_fixed_columns")
MIX_WAIT_KEYS = ("mix_random_wait_probability",)
MIX_PARAMS = ("mix_forward_box_probability", "mix_random_wait_probability", "mix_random_length_probability",
              "mix_moving_stones_probability", "mix_fixed_columns")


def _without_command_params(config: Any, keys: tuple) -> Any:
    command = getattr(config, "command", None)
    term = command.setup_terms.get("locomotion_command") if command is not None else None
    if term is None or not set(keys) & set(term.params or {}):
        return config
    params = {key: value for key, value in dict(term.params).items() if key not in keys}
    setup_terms = {**command.setup_terms, "locomotion_command": dataclasses.replace(term, params=params)}
    return dataclasses.replace(config, command=dataclasses.replace(command, setup_terms=setup_terms))


def with_stone_columns(config: Any, columns: int) -> Any:
    term = config.terrain.terrain_term
    if columns < 1:
        raise ValueError(f"a corridor needs at least one column, got {columns}")
    replaced = dataclasses.replace(term, corridor_stone_columns=columns, terrain_length=tile_length(columns, term))
    if getattr(term, "corridor_stone_columns_min", None) is not None:
        replaced = dataclasses.replace(replaced, corridor_stone_columns_min=None)
    config = _without_command_params(without_length_curriculum(config), MIX_LENGTH_KEYS)
    return dataclasses.replace(config, terrain=dataclasses.replace(config.terrain, terrain_term=replaced))


def with_terrain_fields(config: Any, assignments: list[str]) -> Any:
    term = config.terrain.terrain_term
    known = {field.name for field in dataclasses.fields(term)}
    changes = {}
    for assignment in assignments:
        name, sep, raw = assignment.partition("=")
        if not sep or name not in known:
            raise ValueError(f"{assignment!r}: not FIELD=VALUE for a terrain_term field")
        current = getattr(term, name)
        text = raw.strip()
        if text.lower() == "none":
            value = None
        elif isinstance(current, bool):
            if text.lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{assignment!r}: {name} is a bool")
            value = text.lower() in ("true", "1")
        elif isinstance(current, int):
            value = int(text)
        elif isinstance(current, float) or current is None:
            value = float(text)
        else:
            value = type(current)(text)
        changes[name] = value
    replaced = dataclasses.replace(term, **changes)
    return dataclasses.replace(config, terrain=dataclasses.replace(config.terrain, terrain_term=replaced))


def locomotion_command_params(config: Any) -> dict:
    term = config.command.setup_terms.get("locomotion_command")
    if term is None:
        raise ValueError("no locomotion_command setup term: the wait belongs to the corridor's goal command")
    return dict(term.params or {})


def observes_wait(config: Any) -> bool:
    groups = getattr(getattr(config, "observation", None), "groups", None) or {}
    return any("wait_time" in (getattr(group, "terms", None) or {}) for group in groups.values())


LONG_WAIT_KEYS = ("wait_long_probability", "wait_long_seconds_max")


def with_wait_seconds(config: Any, wait: float) -> Any:
    """Return config with a waiting time of wait seconds on the second platform in every episode."""
    if wait < 0.0:
        raise ValueError(f"the wait is a duration, got {wait}")
    params = locomotion_command_params(config)
    params["wait_seconds"] = float(wait)
    if observes_wait(config):
        params["wait_seconds_max"] = float(wait)
    else:
        params.pop("wait_seconds_max", None)
    for key in MIX_WAIT_KEYS:
        params.pop(key, None)
    for key in LONG_WAIT_KEYS:
        params.pop(key, None)
    term = dataclasses.replace(config.command.setup_terms["locomotion_command"], params=params)
    setup_terms = {**config.command.setup_terms, "locomotion_command": term}
    return dataclasses.replace(config, command=dataclasses.replace(config.command, setup_terms=setup_terms))


def describe(config: Any) -> dict:
    term = config.terrain.terrain_term
    params = locomotion_command_params(config)
    described = {
        "stone_columns": int(term.corridor_stone_columns),
        "stone_columns_min": getattr(term, "corridor_stone_columns_min", None),
        "stone_pitch": float(term.corridor_stone_pitch),
        "terrain_length": float(term.terrain_length),
        "wait_seconds": float(params.get("wait_seconds", 0.0)),
        "wait_seconds_max": params.get("wait_seconds_max"),
        "max_episode_length_s": float(config.simulator.config.sim.max_episode_length_s),
    }
    mix = {key: params[key] for key in MIX_PARAMS if params.get(key) is not None}
    if mix:
        described["task_mix"] = mix
    return described
