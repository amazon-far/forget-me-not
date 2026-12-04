"""Robot profiles that hold the values of one robot type in one yaml file."""

from __future__ import annotations

import copy
import functools
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple

import yaml

PROFILES_DIR = Path(__file__).resolve().parent / "robot_profiles"
DEFAULT_PROFILE = "g1_29dof"
CONFIG_KEY = "robot_profile"  # top-level key of a config
REF_PREFIX = "@robot:"  # '@robot:a.b' reads values.a.b
DATASET_KINDS = {"read_noise": ("rms", "shape"), "thermal_fit": ("file",), "torque_caps": ("file",), "box_set": ("file",)}
_TOP_KEYS = {"name", "robot_model", "about", "datasets", "values"}
_LEAF_KEYS = {"value", "source", "kind", "measured", "note"}
LEAF_KINDS = ("measured", "range", "design")


class ProfileError(ValueError):
    pass


def names() -> List[str]:
    return sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))


def profile_path(name: str | None = None) -> Path:
    """Return the path of a profile. The name can also be the path of a yaml file."""
    name = DEFAULT_PROFILE if name is None else str(name)
    path = Path(name)
    if path.suffix not in (".yaml", ".yml"):
        path = PROFILES_DIR / f"{name}.yaml"
    if not path.is_file():
        raise ProfileError(f"unknown robot profile {name!r}: no {path} (committed: {names()})")
    return path.resolve()


def _is_leaf(node: Any) -> bool:
    return isinstance(node, Mapping) and "value" in node and set(node) <= _LEAF_KEYS


def _walk_leaves(node: Any, prefix: str, out: Dict[str, Mapping[str, Any]], where: Path) -> None:
    if _is_leaf(node):
        if not isinstance(node.get("source"), str) or not node["source"].strip():
            raise ProfileError(f"{where}: values.{prefix} has no source (one plain note on the value)")
        if "kind" in node and node["kind"] not in LEAF_KINDS:
            raise ProfileError(f"{where}: values.{prefix} kind {node['kind']!r} is not one of {LEAF_KINDS}")
        out[prefix] = node
        return
    if not isinstance(node, Mapping) or not node:
        raise ProfileError(f"{where}: values.{prefix} is neither a section nor a leaf {{value, source}} (got {node!r})")
    for key, child in node.items():
        if "." in str(key) or str(key).startswith("@"):
            raise ProfileError(f"{where}: values key {key!r} must not hold '.' or start with '@'")
        _walk_leaves(child, f"{prefix}.{key}" if prefix else str(key), out, where)


@functools.lru_cache(maxsize=None)
def _load_path(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text()) or {}
    unknown = set(data) - _TOP_KEYS
    if unknown or "values" not in data or "name" not in data:
        raise ProfileError(f"{path}: top-level keys {sorted(_TOP_KEYS)} (name, values required), got {sorted(data)}")
    if path.parent == PROFILES_DIR.resolve() and data["name"] != path.stem:
        raise ProfileError(f"{path}: name {data['name']!r} must be the file's stem {path.stem!r}")
    leaves: Dict[str, Mapping[str, Any]] = {}
    _walk_leaves(data["values"], "", leaves, path)
    sets = {}
    for set_name, spec in (data.get("datasets") or {}).items():
        kind = spec.get("kind") if isinstance(spec, Mapping) else None
        if kind not in DATASET_KINDS:
            raise ProfileError(f"{path}: dataset {set_name!r} kind {kind!r} is not one of {sorted(DATASET_KINDS)}")
        if not isinstance(spec.get("source"), str) or not spec["source"].strip():
            raise ProfileError(f"{path}: dataset {set_name!r} has no source")
        files = {}
        for field in DATASET_KINDS[kind]:
            rel = spec.get(field)
            if rel is None:
                if field in ("rms", "file"):
                    raise ProfileError(f"{path}: dataset {set_name!r} ({kind}) needs {field!r}")
                continue
            file = (path.parent / rel).resolve()
            if not file.is_file():
                raise ProfileError(f"{path}: dataset {set_name!r} {field} {rel!r}: no file {file}")
            files[field] = file
        sets[str(set_name)] = {"kind": kind, "files": files, "source": spec["source"], "profile": data["name"]}
    return {"data": data, "leaves": leaves, "datasets": sets, "path": path}


def load(name: str | None = None) -> Dict[str, Any]:
    return copy.deepcopy(_load_path(profile_path(name))["data"])


def entry(key: str, name: str | None = None) -> Dict[str, Any]:
    """Return the whole leaf {value, source, ...} at values.<key>."""
    leaves = _load_path(profile_path(name))["leaves"]
    if key not in leaves:
        raise ProfileError(f"robot profile {name or DEFAULT_PROFILE!r} has no value {key!r} (has: {sorted(leaves)})")
    return copy.deepcopy(dict(leaves[key]))


def value(key: str, name: str | None = None) -> Any:
    return entry(key, name)["value"]


def leaves(name: str | None = None) -> Dict[str, Any]:
    return {k: copy.deepcopy(v["value"]) for k, v in _load_path(profile_path(name))["leaves"].items()}


_EXTRA: Dict[Path, None] = {}


def register(name: str) -> None:
    """Add the data sets of a profile outside robot_profiles/ to the registry."""
    path = profile_path(name)
    if path in _EXTRA or path.parent == PROFILES_DIR.resolve():
        return
    _EXTRA[path] = None
    _registry.cache_clear()
    try:
        _registry()
    except ProfileError:
        del _EXTRA[path]
        _registry.cache_clear()
        raise


@functools.lru_cache(maxsize=None)
def _registry() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    paths = [p.resolve() for p in sorted(PROFILES_DIR.glob("*.yaml"))] + list(_EXTRA)
    for path in dict.fromkeys(paths):
        for set_name, spec in _load_path(path)["datasets"].items():
            if set_name in out and (out[set_name]["kind"], out[set_name]["files"]) != (spec["kind"], spec["files"]):
                raise ProfileError(f"data set {set_name!r} is named by both {out[set_name]['profile']} and {spec['profile']} "
                                   "with different files: give the new robot's set its own name")
            out[set_name] = spec
    return out


def dataset_names(kind: str | None = None) -> List[str]:
    return sorted(n for n, s in _registry().items() if kind is None or s["kind"] == kind)


@functools.lru_cache(maxsize=None)
def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def dataset(set_name: str, kind: str) -> Dict[str, Any]:
    reg = _registry()
    if set_name not in reg or reg[set_name]["kind"] != kind:
        raise ProfileError(f"unknown {kind} data set {set_name!r} (known: {dataset_names(kind)})")
    files = reg[set_name]["files"]
    return {field: (copy.deepcopy(_read_json(files[field])) if field in files else None) for field in DATASET_KINDS[kind]}


def _refs(node: Any, path: str = "") -> Iterator[Tuple[str, str]]:
    if isinstance(node, str):
        if node.startswith(REF_PREFIX):
            yield path, node[len(REF_PREFIX):]
    elif isinstance(node, Mapping):
        for k, v in node.items():
            yield from _refs(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            yield from _refs(v, f"{path}[{i}]")


def refs_in(node: Any) -> List[Tuple[str, str]]:
    return list(_refs(node))


def _substitute(node: Any, name: str) -> Any:
    if isinstance(node, str) and node.startswith(REF_PREFIX):
        return value(node[len(REF_PREFIX):], name)
    if isinstance(node, Mapping):
        return {k: _substitute(v, name) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute(v, name) for v in node]
    if isinstance(node, tuple):
        return tuple(_substitute(v, name) for v in node)
    return node


def resolve(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a copy of a raw config with each reference replaced by the profile's value."""
    found = refs_in({k: v for k, v in raw.items() if k != CONFIG_KEY})
    name = raw.get(CONFIG_KEY)
    if name is None:
        if found:
            raise ProfileError(f"'{REF_PREFIX}' references need the top-level key {CONFIG_KEY}: (first: {found[0][0]} -> {found[0][1]})")
        return dict(raw)
    register(str(name))
    leaf_keys = _load_path(profile_path(str(name)))["leaves"]
    missing = [(p, k) for p, k in found if k not in leaf_keys]
    if missing:
        raise ProfileError(f"robot profile {name!r} has no value for {missing[:5]} ({len(missing)} unknown references)")
    return {k: (v if k == CONFIG_KEY else _substitute(v, str(name))) for k, v in raw.items()}


def resolve_init_data(data: Any) -> Any:
    """Resolve the references in the init data of ExperimentConfig before validation."""
    try:
        from pydantic_core import ArgsKwargs
    except ImportError:  # pragma: no cover
        ArgsKwargs = None  # type: ignore[assignment]
    if ArgsKwargs is not None and isinstance(data, ArgsKwargs):
        kwargs = data.kwargs or {}
        if kwargs.get(CONFIG_KEY) is None and not refs_in(kwargs):
            return data
        return ArgsKwargs(data.args, resolve(kwargs))
    if isinstance(data, Mapping):
        if data.get(CONFIG_KEY) is None and not refs_in(data):
            return data
        return resolve(data)
    return data


O = "observation.groups.actor_obs.terms"
DEPTH = f"{O}.camera_depth.params.depth_noise"
LOCO = "command.setup_terms.locomotion_command.params"
TRACKER = "command.setup_terms.motion_command.params.tracker"
ACT = "randomization.setup_terms.actuator_randomizer_state.params"
FRIC = "randomization.reset_terms.randomize_joint_friction.params"
RING_FIELDS = ("f_sag_hz", "f_lat_hz", "zeta_sag", "zeta_lat", "amp_sag", "amp_lat", "k_ep", "free_share", "sigma", "p_pos", "beta",
               "gamma", "v_ref", "gain_hip_pitch", "gain_ankle_pitch", "gain_hip_yaw", "gain_hip_roll", "gain_jitter", "on_n",
               "min_air_substeps", "play_substeps")
DEPTH_MODEL = ("pitch_deg", "yaw_deg", "roll_deg", "offset_m", "k", "correlated", "correlation_px", "edge_blur_px_per_m", "robot_hole_m",
              "left_band_px", "range_bias_frac", "range_bias_wave", "hole_prob", "blob_prob")
DEPTH_MODEL_REFIT = ("robot_drop_prob", "robot_hole_m", "min_z_range", "edge_snap_ratio", "fatten_prob", "left_band_px", "correlated",
              "correlation_px", "range_bias_frac")
OCCLUDER = ("occluder_prob", "occluder_count", "occluder_top_share", "occluder_width_px", "occluder_halo_px", "occluder_halo_other",
            "occluder_left_share", "occluder_depth_m", "occluder_bend_px", "occluder_period_s", "occluder_sway_px", "occluder_swing_deg",
            "occluder_fade_prob", "occluder_core_hole", "occluder_ragged_px", "occluder_blob_prob", "occluder_blob_px")
KD_JOINTS = ("ankle_pitch", "ankle_roll", "waist_roll", "waist_pitch")
MOTOR_THERMAL_PARAMS = ("fit", "a_scale_range", "tc_scale_range", "start_c_range", "housing_c_range", "cut_c", "warn_c")


def _depth_candidates(key: str) -> List[str]:
    out = [f"camera.depth_model_refit.{key}"] if key in DEPTH_MODEL_REFIT else []
    return out + ([f"camera.depth_model.{key}"] if key in DEPTH_MODEL else [])


# (config path pattern with "*" for any key, [profile keys]): the leaf must equal one key's value
BINDINGS: List[Tuple[str, List[str]]] = [
    (f"{O}.dof_vel.noise_motion", ["joint_read_noise.table", "joint_read_noise.table_mix", "joint_read_noise.table_quiet",
                                   "joint_read_noise.table_quiet_mix"]),
    (f"{O}.dof_vel.noise_motion_scale_range", ["joint_read_noise.scale_range", "joint_read_noise.scale_range_mix"]),
    (f"{O}.dof_vel.bias_range", ["joint_read_noise.rest_bias_range"]),
    (f"{O}.dof_vel.noise_std", ["sensor_noise.dof_vel_std_per_joint", "sensor_noise.dof_vel_std"]),
    (f"{O}.base_ang_vel.noise_std", ["sensor_noise.gyro_std"]),
    (f"{O}.projected_gravity.bias_pitch_deg_range", ["imu.pitch_bias_deg_range"]),
    (f"{LOCO}.gyro_bias_deg_s", ["imu.gyro_bias_deg_s"]),
    (f"{LOCO}.gyro_bias_range_deg_s", ["imu.gyro_bias_range_deg_s"]),
    (f"{ACT}.kp_range", ["actuator.kp_range"]),
    (f"{ACT}.kd_range", ["actuator.kd_range"]),
    *[(f"{ACT}.kd_joint_ranges.{j}", [f"actuator.kd_joint_ranges.{j}"] + (["actuator.kd_waist_roll_real"] if j == "waist_roll" else []))
      for j in KD_JOINTS],
    (f"{FRIC}.joint_names", ["actuator.joint_friction_joints"]),
    (f"{FRIC}.frictionloss_range", ["actuator.joint_friction_range"]),
    (f"{FRIC}.joint_ranges.left_ankle_pitch_joint", ["actuator.ankle_pitch_friction_range"]),
    (f"{FRIC}.joint_ranges.right_ankle_pitch_joint", ["actuator.ankle_pitch_friction_range"]),
    ("randomization.setup_terms.mass_randomizer.params.added_mass_range", ["body.added_mass_range"]),
    ("randomization.setup_terms.setup_action_delay_buffers.params.substep_delay_max", ["timing.action_delay_substeps_max"]),
    ("randomization.setup_terms.setup_action_delay_buffers.params.substep_delay_min_bound", ["timing.action_delay_min_bound"]),
    (f"{DEPTH}.latency_steps", ["timing.depth_latency_steps"]),
    ("sensor.*.mount.position", ["camera.mount_position"]),
    ("sensor.*.mount.orientation", ["camera.mount_orientation"]),
    *[(f"{DEPTH}.{k}", _depth_candidates(k)) for k in dict.fromkeys(DEPTH_MODEL_REFIT + DEPTH_MODEL)],
    *[(f"{DEPTH}.{k}", [f"camera.thin_occluder.{k}"]) for k in OCCLUDER],
    *[(f"{base}.gear_ring.{f}", [f"gear_ring.{f}"]) for base in (LOCO, TRACKER) for f in RING_FIELDS],
    (f"{LOCO}.pickup.centre_half", ["boxes.small_box_centre_half"]),
    (f"{LOCO}.pickup.box_set", ["boxes.tall_box_set", "boxes.box_93_set"]),
    *[(f"randomization.reset_terms.motor_thermal.params.{p}", [f"motor_thermal.{p}"]) for p in MOTOR_THERMAL_PARAMS],
    ("action.terms.joint_control.params.torque_limits", ["actuator.torque_caps"]),
    ("termination.terms.watchdog_torque.params.frac", ["safety.torque_stop_frac"]),
    ("termination.terms.watchdog_torque.params.hold_steps", ["safety.torque_stop_hold_steps"]),
    ("termination.terms.watchdog_joint_limit.params.margin", ["safety.joint_limit_margin_rad"]),
    ("termination.terms.watchdog_joint_limit.params.hold_steps", ["safety.joint_limit_hold_steps"]),
    ("termination.terms.watchdog_joint_speed.params.frac", ["safety.joint_speed_frac"]),
    ("termination.terms.watchdog_joint_speed.params.hold_steps", ["safety.joint_speed_hold_steps"]),
    ("termination.terms.watchdog_tilt.params.max_angle", ["safety.tilt_stop_rad"]),
]
# (dict path pattern, {param: profile key}): the dict gets each param that it lacks as a reference
INJECT: List[Tuple[str, Dict[str, str]]] = [
    ("randomization.reset_terms.motor_thermal.params", {p: f"motor_thermal.{p}" for p in MOTOR_THERMAL_PARAMS}),
    *[(f"{base}.gear_ring", {f: f"gear_ring.{f}" for f in RING_FIELDS}) for base in (LOCO, TRACKER)],
]


def _match(node: Any, parts: Sequence[str], path: Tuple[str, ...] = ()) -> Iterator[Tuple[Tuple[str, ...], Dict[str, Any], str]]:
    if not isinstance(node, dict) or not parts:
        return
    head, rest = parts[0], parts[1:]
    keys = list(node) if head == "*" else ([head] if head in node else [])
    for key in keys:
        if rest:
            yield from _match(node[key], rest, path + (str(key),))
        else:
            yield path + (str(key),), node, key


def _same(a: Any, b: Any) -> bool:
    """Compare two config leaves as JSON text, so that 1 and 1.0 differ."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def bind_leaf(path: str, literal: Any, candidates: Sequence[str], source: str | None = None) -> str:
    """Return the reference to the first candidate key whose profile value equals the literal."""
    src = leaves(source)
    for key in candidates:
        if key not in src:
            raise ProfileError(f"{path}: the binding names {key!r}, which robot profile {source or DEFAULT_PROFILE!r} lacks")
        if _same(src[key], literal):
            return REF_PREFIX + key
    raise ProfileError(f"{path} = {literal!r} is no value of robot profile {source or DEFAULT_PROFILE!r} (candidates "
                       f"{ {k: src[k] for k in candidates} }): record it in the profile (with its source) or leave the path unbound")


def to_refs(cfg: Mapping[str, Any], name: str = DEFAULT_PROFILE, source: str | None = None,
            bindings: Sequence[Tuple[str, Sequence[str]]] = tuple(BINDINGS),
            inject: Sequence[Tuple[str, Mapping[str, str]]] = tuple(INJECT)) -> Dict[str, Any]:
    """Return a copy of a literal config with each robot value replaced by a reference.
    The values are matched in the profile source. The returned config selects the profile name.
    """
    out = copy.deepcopy(dict(cfg))
    if out.get(CONFIG_KEY) is not None or refs_in(out):
        raise ProfileError("to_refs takes a literal config (no robot_profile key, no references)")
    for pattern, candidates in bindings:
        for path, parent, key in list(_match(out, pattern.split("."))):
            parent[key] = bind_leaf(".".join(path), parent[key], candidates, source)
    for pattern, params in inject:
        for path, parent, key in list(_match(out, pattern.split("."))):
            d = parent[key]
            if d is None:
                d = parent[key] = {}
            if not isinstance(d, dict):
                continue
            for param, profile_key in params.items():
                if param not in d:
                    d[param] = REF_PREFIX + profile_key
    # Fail early when the target profile is missing
    leaves(name)
    missing = [k for _, k in refs_in(out) if k not in leaves(name)]
    if missing:
        raise ProfileError(f"robot profile {name!r} lacks {sorted(set(missing))}, which the twin references")
    return {CONFIG_KEY: name, **out}


def profiled_path(root: Path, name: str, gen: str, arm: str) -> Path:
    return Path(root) / "profiled" / name / gen / f"{arm}.yaml"


TWIN_HEADER = ("# PROFILED TWIN of experiments/{gen}/{arm}.yaml (holosoma/robot_profile.py to_refs): the same config with every robot value\n"
               "# a reference into the robot profile '{name}'. With the profile it was built from it is the same program.\n"
               "# Swap robot_profile to train the same arm on another robot. Not a launch file of its own: a launch\n"
               "# of a twin with the same profile is a second seed of the literal arm.\n")


def profiled_text(cfg: Mapping[str, Any], gen: str, arm: str, name: str = DEFAULT_PROFILE, source: str | None = None) -> str:
    return TWIN_HEADER.format(gen=gen, arm=arm, name=name) + yaml.safe_dump(to_refs(cfg, name, source), sort_keys=False)


def write_profiled(root: Path, cfg: Mapping[str, Any], gen: str, arm: str, name: str = DEFAULT_PROFILE, source: str | None = None) -> Path:
    path = profiled_path(root, name, gen, arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profiled_text(cfg, gen, arm, name, source))
    return path
