from __future__ import annotations

import dataclasses
from typing import Any, Mapping

STOOL_BODIES = ("pickup_stool", "place_stool")
STOOL_PARAMS = ("stool", "place_stool", "stool_top_max", "stool_top_min", "place_top_max", "place_top_min")
OLD_TOP_DEFAULTS = {"stool_top_max": 0.70, "stool_top_min": 0.0, "place_top_max": 0.70, "place_top_min": 0.0}
DISTRACTOR_STOOLS = "arena_distractor_stools"
FLOOR_TOL = 1e-9  # m


def stool_params_without_stool(pickup: Mapping[str, Any] | None, scene_has_stools: bool = False) -> dict:
    """Return the pickup params without the stool params and reject a stool above the floor."""
    pickup = dict(pickup or {})
    named = [key for key in STOOL_PARAMS if key in pickup]
    if named or scene_has_stools:
        tops = {key: float(pickup.get(key, default)) for key, default in OLD_TOP_DEFAULTS.items()}
        raised = {key: value for key, value in tops.items() if abs(value) > FLOOR_TOL}
        if raised:
            raise ValueError(f"pickup: this config stands the box on a raised stool ({raised}), and the stool is removed "
                             "(the box is always on the floor). Train or evaluate it on a commit before the removal.")
    return {key: value for key, value in pickup.items() if key not in STOOL_PARAMS}


def _locomotion_term(config: Any):
    command = getattr(config, "command", None)
    terms = getattr(command, "setup_terms", None) or {}
    return terms.get("locomotion_command")


def retire(config: Any) -> None:
    """Remove the stool content of an older ExperimentConfig in place, so that it still loads."""
    scene = getattr(config, "scene", None)
    objects = dict(getattr(scene, "rigid_objects", None) or {})
    scene_has_stools = any(name in objects for name in STOOL_BODIES)
    term = _locomotion_term(config)
    params = dict(getattr(term, "params", None) or {})
    pickup = params.get("pickup")
    has_params = isinstance(pickup, Mapping) and any(key in pickup for key in STOOL_PARAMS)
    terrain_term = getattr(getattr(config, "terrain", None), "terrain_term", None)
    terrain_config = dict(getattr(terrain_term, "terrain_config", None) or {})
    has_distractor_stools = DISTRACTOR_STOOLS in terrain_config
    if not (scene_has_stools or has_params or has_distractor_stools):
        return
    if float(terrain_config.get(DISTRACTOR_STOOLS, 0.0)) > 0.5:
        raise ValueError(f"terrain_config.{DISTRACTOR_STOOLS}: the distractors stood on stools as high as the target's, and the "
                         "stool is removed. Train or evaluate this config on a commit before the removal.")
    if scene_has_stools or has_params:
        if not isinstance(pickup, Mapping):
            raise ValueError("scene: the stool bodies of an older config without the physical box's pickup params; the stool is removed")
        params["pickup"] = stool_params_without_stool(pickup, scene_has_stools)
        command = config.command
        terms = {**command.setup_terms, "locomotion_command": dataclasses.replace(term, params=params)}
        object.__setattr__(config, "command", dataclasses.replace(command, setup_terms=terms))
    if scene_has_stools:
        kept = {name: value for name, value in objects.items() if name not in STOOL_BODIES}
        object.__setattr__(config, "scene", dataclasses.replace(scene, rigid_objects=kept))
    if has_distractor_stools:
        terrain_config.pop(DISTRACTOR_STOOLS)
        terrain = config.terrain
        object.__setattr__(config, "terrain", dataclasses.replace(terrain, terrain_term=dataclasses.replace(terrain_term,
                                                                                                         terrain_config=terrain_config)))


def at_the_floor(cfg: dict) -> dict:
    """Set every stool height of a loaded config dict to the floor, in place."""
    params = (((cfg.get("command") or {}).get("setup_terms") or {}).get("locomotion_command") or {}).get("params") or {}
    if isinstance(params.get("pickup"), dict):
        params["pickup"].update({key: 0.0 for key in OLD_TOP_DEFAULTS})
    terrain_config = (((cfg.get("terrain") or {}).get("terrain_term") or {}).get("terrain_config")) or {}
    terrain_config.pop(DISTRACTOR_STOOLS, None)
    return cfg
