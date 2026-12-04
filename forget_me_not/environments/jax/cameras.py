from __future__ import annotations

import dataclasses
import os
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from holosoma.config_types.frequency import resolve_decimation
from forget_me_not.environments.jax import camera_noise as camera_noise_module
from forget_me_not.environments.jax import camera_noise_spec as camera_noise_spec_module
from forget_me_not.environments.jax.analytic_depth import JaxAnalyticDepth, box_first_depth, box_near_clamp_mask

DEPTH_TERM = "camera_depth"
# The motion image is the current frame minus the frame of MOTION_LAG renders earlier
MOTION_TERM = "camera_depth_motion"
MOTION_LAG = 4
AGE_TERM = "camera_frame_age"  # control steps since capture


def frame_key(sensor: str) -> str:
    """Return the key of the last depth frame, [num_envs, H, W] metres, +inf for no hit."""
    return f"camera_frame_{sensor}"


def history_key(sensor: str) -> str:
    """Return the key of the previous frames, [num_envs, MOTION_LAG, H, W] metres, oldest first."""
    return f"camera_history_{sensor}"


def rgb_key(sensor: str) -> str:
    """Return the key of the last colour image, [num_envs, H, W, 3] in [0, 1]."""
    return f"camera_rgb_{sensor}"


def captured_key(sensor: str) -> str:
    return f"camera_captured_{sensor}"


def reads_rgb(term_cfg: Any) -> bool:
    return bool((getattr(term_cfg, "params", None) or {}).get("rgb", False))


def step_key(sensor: str) -> str:
    return f"camera_step_{sensor}"


# Hole rules: legacy_zero sets a pixel without a depth reading to 0 m, robot keeps it at +inf
DEPTH_HOLES_PARAM = "depth_holes"
DEPTH_HOLES_LEGACY = "legacy_zero"
DEPTH_HOLES_ROBOT = "robot"
DEPTH_HOLES_RULES = (DEPTH_HOLES_LEGACY, DEPTH_HOLES_ROBOT)


def keep_holes(value: jax.Array) -> jax.Array:
    if not (isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jnp.floating)):
        return value
    return jnp.where(jnp.isfinite(value), value, jnp.inf).astype(value.dtype)


def hole_keys(cameras: Mapping[str, "DepthCamera"]) -> frozenset:
    """Return the internal_state keys that the robot hole rule keeps at +inf."""
    keys = set()
    for camera in cameras.values():
        if getattr(camera, "depth_holes", DEPTH_HOLES_LEGACY) != DEPTH_HOLES_ROBOT:
            continue
        keys.add(camera.frame_key)
        if camera.history:
            keys.add(camera.history_key)
        if camera.noise is not None:
            keys.add(camera.noise.frames_key)
    return frozenset(keys)


def depth_holes_rules(observation_cfg: Any) -> Dict[str, str]:
    rules: Dict[str, str] = {}
    for group_cfg in observation_cfg.groups.values():
        for name, term_cfg in group_cfg.terms.items():
            if name != DEPTH_TERM:
                continue
            params = getattr(term_cfg, "params", None) or {}
            if DEPTH_HOLES_PARAM not in params:
                continue
            rule, sensor = str(params[DEPTH_HOLES_PARAM]), str(params["sensor"])
            if rule not in DEPTH_HOLES_RULES:
                raise ValueError(f"camera_depth {DEPTH_HOLES_PARAM} must be one of {DEPTH_HOLES_RULES}, got {rule!r}")
            if rules.setdefault(sensor, rule) != rule:
                raise ValueError(f"camera '{sensor}': two camera_depth terms ask for different {DEPTH_HOLES_PARAM} rules")
    return rules


# The renderer misses a carried box that contains the camera or cuts the near plane.
# box_near_clamp true draws it at d_min. A minz value draws it as holes or very near readings.
BOX_NEAR_CLAMP_PARAM = "box_near_clamp"
BOX_NEAR_CLAMP_ENV = "HOLOSOMA_BOX_NEAR_CLAMP"  # overrides the param for all cameras
BOX_NO_RETURN_VALUE = "noreturn"
BOX_NO_RETURN_DEPTH = 0.01  # m, below Min-Z so the pixel becomes a hole
# minz draws holes with box_near_nohit_prob per episode, else a very near surface
BOX_MINZ_VALUE = "minz"
BOX_MINZ_NOHIT_VALUE = "minz_nohit"
BOX_MINZ_NEAR_VALUE = "minz_near"
# minz_valid and minz_mix let a share of those pixels read a valid depth at Min-Z
BOX_MINZ_VALID_VALUE = "minz_valid"
BOX_MINZ_MIX_VALUE = "minz_mix"
BOX_MINZ_VALUES = (BOX_MINZ_VALUE, BOX_MINZ_NOHIT_VALUE, BOX_MINZ_NEAR_VALUE, BOX_MINZ_VALID_VALUE, BOX_MINZ_MIX_VALUE)
BOX_NOHIT_PROB_PARAM = "box_near_nohit_prob"
BOX_NOHIT_PROB_DEFAULT = 0.5
BOX_VALID_ALL_PROB_PARAM = "box_near_valid_all_prob"
BOX_VALID_PART_PROB_PARAM = "box_near_valid_part_prob"
BOX_VALID_MIX = (1.0 / 3.0, 1.0 / 3.0)
BOX_TIE_M = 1.0e-3


@dataclasses.dataclass(frozen=True)
class BoxMinZRule:
    nohit_prob: float
    valid_all_prob: float = 0.0
    valid_part_prob: float = 0.0

    @property
    def valid_on(self) -> bool:
        return self.valid_all_prob > 0.0 or self.valid_part_prob > 0.0


def box_near_clamp_rules(observation_cfg: Any) -> Dict[str, Any]:
    """Return sensor -> clamp depth or BoxMinZRule for every camera with box_near_clamp on."""
    mode = os.environ.get(BOX_NEAR_CLAMP_ENV, "")
    if mode.startswith(BOX_MINZ_VALUE) and mode not in BOX_MINZ_VALUES:
        raise ValueError(f"{BOX_NEAR_CLAMP_ENV}={mode!r}: the Min-Z forms are {BOX_MINZ_VALUES}")
    forced = mode in ("1", BOX_NO_RETURN_VALUE) + BOX_MINZ_VALUES
    rules: Dict[str, Any] = {}
    for group_cfg in observation_cfg.groups.values():
        for name, term_cfg in group_cfg.terms.items():
            if name != DEPTH_TERM:
                continue
            params = getattr(term_cfg, "params", None) or {}
            value = params.get(BOX_NEAR_CLAMP_PARAM, False)
            own_minz = isinstance(value, str) and value in BOX_MINZ_VALUES
            if not (value is None or isinstance(value, bool) or own_minz):
                raise ValueError(f"camera_depth {BOX_NEAR_CLAMP_PARAM} takes true, false or one of {BOX_MINZ_VALUES}, got {value!r}")
            if BOX_NOHIT_PROB_PARAM in params and value != BOX_MINZ_VALUE:
                raise ValueError(f"camera_depth {BOX_NOHIT_PROB_PARAM} is read only with {BOX_NEAR_CLAMP_PARAM}: {BOX_MINZ_VALUE}, "
                                 f"got {BOX_NEAR_CLAMP_PARAM}: {value!r}")
            own_valid = BOX_VALID_ALL_PROB_PARAM in params or BOX_VALID_PART_PROB_PARAM in params
            if own_valid and value != BOX_MINZ_VALUE:
                raise ValueError(f"camera_depth {BOX_VALID_ALL_PROB_PARAM} / {BOX_VALID_PART_PROB_PARAM} are read only with "
                                 f"{BOX_NEAR_CLAMP_PARAM}: {BOX_MINZ_VALUE}, got {BOX_NEAR_CLAMP_PARAM}: {value!r}")
            if not (forced or bool(value)):
                continue
            sensor, d_min = str(params["sensor"]), float(params.get("d_min", 0.2))
            if mode == BOX_NO_RETURN_VALUE:
                d_min = BOX_NO_RETURN_DEPTH
            form = mode if forced else value
            if isinstance(form, str) and form in BOX_MINZ_VALUES:
                prob = {BOX_MINZ_NOHIT_VALUE: 1.0, BOX_MINZ_NEAR_VALUE: 0.0}.get(form)
                if prob is None:
                    prob = float(params.get(BOX_NOHIT_PROB_PARAM, BOX_NOHIT_PROB_DEFAULT))
                if not 0.0 <= prob <= 1.0:
                    raise ValueError(f"camera '{sensor}': {BOX_NOHIT_PROB_PARAM} must lie in [0, 1], got {prob}")
                own_shares = (float(params.get(BOX_VALID_ALL_PROB_PARAM, 0.0)), float(params.get(BOX_VALID_PART_PROB_PARAM, 0.0)))
                if form == BOX_MINZ_VALID_VALUE:
                    shares = (1.0, 0.0)
                elif form == BOX_MINZ_MIX_VALUE:
                    shares = own_shares if own_valid else BOX_VALID_MIX
                elif form == BOX_MINZ_VALUE and not forced:
                    shares = own_shares
                else:
                    shares = (0.0, 0.0)
                if not (0.0 <= shares[0] <= 1.0 and 0.0 <= shares[1] <= 1.0 and shares[0] + shares[1] <= 1.0 + 1.0e-9):
                    raise ValueError(f"camera '{sensor}': {BOX_VALID_ALL_PROB_PARAM} and {BOX_VALID_PART_PROB_PARAM} must lie in "
                                     f"[0, 1] with a sum of at most 1, got {shares}")
                d_min = BoxMinZRule(prob, shares[0], shares[1])
            if rules.setdefault(sensor, d_min) != d_min:
                raise ValueError(f"camera '{sensor}': {BOX_NEAR_CLAMP_PARAM} with two different d_min")
    return rules


def apply_box_near_clamp(depth: jax.Array, robot: Any, mask: jax.Array, clamp_depth: float) -> Tuple[jax.Array, Any]:
    """Draw the box at clamp_depth where mask [N, H, W] is set and the box is nearer."""
    wins = mask & (jnp.asarray(clamp_depth, dtype=depth.dtype) < depth)
    depth = jnp.where(wins, jnp.asarray(clamp_depth, dtype=depth.dtype), depth)
    return depth, (None if robot is None else robot & ~wins)


def apply_box_no_return(depth: jax.Array, robot: Any, mask: jax.Array, first: jax.Array, nohit: jax.Array, valid: Any = None,
                        min_z: Any = None) -> Tuple[jax.Array, Any]:
    """Turn the box into holes where mask is set and the box is the first surface.
    mask, first, valid: [N, H, W], nohit: [N] bool, min_z: float or [N]. valid pixels read min_z.
    """
    wins = mask & (first.astype(depth.dtype) <= depth + jnp.asarray(BOX_TIE_M, dtype=depth.dtype))
    value = jnp.where(nohit, jnp.inf, BOX_NO_RETURN_DEPTH).astype(depth.dtype)[:, None, None]
    if valid is not None:
        floor = jnp.asarray(min_z, dtype=depth.dtype)
        value = jnp.where(valid, floor.reshape((-1, 1, 1)) if floor.ndim else floor, value)
    depth = jnp.where(wins, value, depth)
    return depth, (None if robot is None else robot & ~wins)


def with_depth_holes(config: Any, rule: str = DEPTH_HOLES_ROBOT) -> Any:
    if rule not in DEPTH_HOLES_RULES:
        raise ValueError(f"{DEPTH_HOLES_PARAM} must be one of {DEPTH_HOLES_RULES}, got {rule!r}")
    groups = dict(config.observation.groups)
    changed = False
    for group_name, group in groups.items():
        if DEPTH_TERM not in group.terms:
            continue
        terms = dict(group.terms)
        terms[DEPTH_TERM] = dataclasses.replace(terms[DEPTH_TERM], params={**(terms[DEPTH_TERM].params or {}), DEPTH_HOLES_PARAM: rule})
        groups[group_name] = dataclasses.replace(group, terms=terms)
        changed = True
    if not changed:
        return config
    return dataclasses.replace(config, observation=dataclasses.replace(config.observation, groups=groups))


def depth_sensors(observation_cfg: Any) -> Tuple[str, ...]:
    sensors = set()
    for group_cfg in observation_cfg.groups.values():
        for name, term_cfg in group_cfg.terms.items():
            if name in (DEPTH_TERM, MOTION_TERM, AGE_TERM):
                params = getattr(term_cfg, "params", None) or {}
                if "sensor" not in params:
                    raise ValueError(f"observation term '{name}' has no 'sensor' parameter")
                sensors.add(str(params["sensor"]))
    return tuple(sorted(sensors))


@dataclasses.dataclass(frozen=True)
class DepthCameraSpec:
    name: str
    cam_id: int
    width: int
    height: int
    near: float
    far: float
    decimation: int  # control steps per render
    geoms: str
    control_hz: float = 50.0


def depth_camera_spec(config: Any, mj_model: mujoco.MjModel, name: str, control_hz: float) -> DepthCameraSpec:
    cameras = getattr(config, "sensor", None) or {}
    if name not in cameras:
        raise ValueError(f"no camera named '{name}' in config.sensor; defined cameras: {sorted(cameras)}")
    camera = cameras[name]
    if "depth" not in camera.data_types:
        raise ValueError(f"camera '{name}' does not produce depth (data_types={list(camera.data_types)})")
    mujoco_cfg = camera.mujoco
    renderer = "mjwarp" if mujoco_cfg is None else mujoco_cfg.renderer
    if renderer != "analytic":
        raise NotImplementedError(
            f"camera '{name}' renders depth with MuJoCo-Warp's raytracer (renderer={renderer!r}), which a JAX program "
            "cannot call. Set sensor."
            f"{name}.mujoco.renderer to 'analytic' - experiments/eval.py --analytic-depth does exactly that."
        )
    cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cam_id < 0:
        raise ValueError(f"camera '{name}' is not in the compiled model (was the scene built with this sensor?)")
    fovy = float(mj_model.cam_fovy[cam_id])
    if abs(fovy - float(camera.vertical_fov)) > 1e-6:
        raise ValueError(f"camera '{name}': the model's fovy {fovy} differs from the config's {camera.vertical_fov}")
    decimation = resolve_decimation(camera.update_decimation, control_hz, field=f"camera '{name}' update_decimation")
    return DepthCameraSpec(
        name=name,
        cam_id=int(cam_id),
        width=int(camera.width),
        height=int(camera.height),
        near=float(camera.near),
        far=float(camera.far),
        decimation=int(decimation),
        geoms=str(mujoco_cfg.analytic_geoms),
        control_hz=float(control_hz),
    )


class DepthCamera:
    """Depth camera that renders at its own rate and keeps its last frame in internal_state."""

    def __init__(self, spec: DepthCameraSpec, mj_model: mujoco.MjModel, history: int = 0, rgb: bool = False,
                 noise: Tuple[Any, Any] = (None, None), index: int = 0, roles: Mapping[int, str] | None = None,
                 frame_age: bool = False, noise_from_iteration: int = 0, noise_ramp_iterations: int = 0,
                 materials: Mapping[int, str] | None = None, depth_holes: str = DEPTH_HOLES_LEGACY, noise_level_full: float = 0.0,
                 cull: Tuple[Any, int] | None = None):
        self.spec = spec
        if depth_holes not in DEPTH_HOLES_RULES:
            raise ValueError(f"camera '{spec.name}': {DEPTH_HOLES_PARAM} must be one of {DEPTH_HOLES_RULES}, got {depth_holes!r}")
        self.depth_holes = str(depth_holes)
        self.history = int(history)
        self.history_key = history_key(spec.name)
        self.rgb = bool(rgb)
        self.rgb_key = rgb_key(spec.name)
        self.renderer = JaxAnalyticDepth(
            mj_model, spec.cam_id, spec.width, spec.height, spec.near, spec.far, geoms=spec.geoms,
            **({} if cull is None else {"cull_geom_ids": np.asarray(cull[0]), "cull_keep": int(cull[1])})
        )
        self.frame_key = frame_key(spec.name)
        self.step_key = step_key(spec.name)
        self.frame_age = bool(frame_age)
        self.captured_key = captured_key(spec.name)
        depth_noise, rgb_noise = noise
        self.noise = None
        if depth_noise is not None or rgb_noise is not None:
            if rgb_noise is not None and not self.rgb:
                raise ValueError(f"camera '{spec.name}': rgb_noise needs the colour image (camera_depth params rgb: true)")
            if self.history:
                raise NotImplementedError(f"camera '{spec.name}': the camera noise model and the motion image "
                                          f"({MOTION_TERM}) are not combined yet")
            self.noise = camera_noise_module.CameraNoise(
                sensor=spec.name, index=int(index),
                geometry=camera_noise_module.CameraGeometry(spec.width, spec.height, float(mj_model.cam_fovy[spec.cam_id])),
                depth=depth_noise, rgb=rgb_noise, colour=self.rgb, start_iteration=int(noise_from_iteration),
                ramp_iterations=int(noise_ramp_iterations), level_full=float(noise_level_full), step_dt=1.0 / float(spec.control_hz),
                decimation=int(spec.decimation),
                base_rgb=self.renderer.slot_rgb() if rgb_noise is not None else None, track_age=self.frame_age,
                slot_group=(camera_noise_module.slot_groups(self.renderer, mj_model, roles)
                            if rgb_noise is not None and rgb_noise.appearance == "materials" else None))
        self.robot_slots = None
        if depth_noise is not None and (depth_noise.robot_hole_m[1] > 0.0 or depth_noise.robot_drop_prob[1] > 0.0):
            if self.rgb:
                raise NotImplementedError(f"camera '{spec.name}': depth_noise.robot_hole_m is built for depth-only cameras")
            groups = camera_noise_module.slot_groups(self.renderer, mj_model, roles)[:-1]
            self.robot_slots = groups == camera_noise_module.ROBOT_GROUP
            if not self.robot_slots.any():
                raise ValueError(f"camera '{spec.name}': depth_noise.robot_hole_m, but the renderer draws none of the robot's geoms")
        self.material_table = None
        if depth_noise is not None and depth_noise.material_hole_prob:
            if self.rgb:
                raise NotImplementedError(f"camera '{spec.name}': depth_noise.material_hole_prob is built for depth-only cameras")
            self.material_table = material_table(self.renderer, mj_model, roles, materials)
        self.box_clamp = None  # (box geom id, clamp depth)
        self.box_min_z = None

    def set_box_near_clamp(self, mj_model: mujoco.MjModel, box_geom: int, clamp_depth: float) -> None:
        """Turn on box_near_clamp for the box geom with a clamp depth in metres or a BoxMinZRule."""
        if self.rgb or self.material_table is not None:
            raise NotImplementedError(f"camera '{self.spec.name}': {BOX_NEAR_CLAMP_PARAM} is built for depth-only cameras without "
                                      "the material dropout")
        box_geom = int(box_geom)
        if int(mj_model.geom_type[box_geom]) != int(mujoco.mjtGeom.mjGEOM_BOX):
            raise ValueError(f"camera '{self.spec.name}': {BOX_NEAR_CLAMP_PARAM} needs a box geom, geom {box_geom} is not one")
        if not np.any(self.renderer.slot_geom_ids() == box_geom):
            raise ValueError(f"camera '{self.spec.name}': {BOX_NEAR_CLAMP_PARAM}, but the renderer draws no slot of geom {box_geom}")
        if isinstance(clamp_depth, BoxMinZRule):
            rule, noise = clamp_depth, self.noise
            if noise is None or noise.depth is None:
                raise NotImplementedError(f"camera '{self.spec.name}': {BOX_NEAR_CLAMP_PARAM} {BOX_MINZ_VALUES} needs the depth model "
                                          "(depth_noise: its Min-Z and its per-episode draws)")
            if noise.start_iteration > 0 or noise.ramp_iterations > 0:
                raise NotImplementedError(f"camera '{self.spec.name}': {BOX_NEAR_CLAMP_PARAM} {BOX_MINZ_VALUES} is not built for a "
                                          "noise schedule (noise_from_iteration / noise_ramp_iterations: its clean phase has no Min-Z)")
            if self.depth_holes != DEPTH_HOLES_ROBOT:
                raise ValueError(f"camera '{self.spec.name}': {BOX_NEAR_CLAMP_PARAM} {BOX_MINZ_VALUES} needs {DEPTH_HOLES_PARAM}: "
                                 f"{DEPTH_HOLES_ROBOT} (a no-return pixel must stay a hole)")
            lowest = noise.depth.min_z_range[0] if camera_noise_module.min_z_on(noise.depth) else noise.depth.min_z
            if not float(self.spec.near) <= float(lowest) < float(self.spec.far):
                raise ValueError(f"camera '{self.spec.name}': {BOX_NEAR_CLAMP_PARAM} {BOX_MINZ_VALUES} needs a Min-Z at or above the "
                                 f"renderer's near plane {self.spec.near} (a face between them would stay see-through), got {lowest}")
            self.box_min_z = rule
            self.noise = dataclasses.replace(noise, box_nohit_prob=float(rule.nohit_prob))
            if rule.valid_on:
                self.noise = dataclasses.replace(self.noise, box_valid_probs=(float(rule.valid_all_prob), float(rule.valid_part_prob)))
            clamp_depth = BOX_NO_RETURN_DEPTH
        if not 0.0 < float(clamp_depth) < float(self.spec.far):
            raise ValueError(f"camera '{self.spec.name}': {BOX_NEAR_CLAMP_PARAM} clamp depth {clamp_depth} outside (0, far)")
        self.box_clamp = (box_geom, float(clamp_depth))

    def _box_near_clamp(self, depth: jax.Array, robot: Any, position: jax.Array, matrix: jax.Array, data: Any,
                        geom_size: jax.Array, params: Any = None) -> Tuple[jax.Array, Any]:
        if self.box_clamp is None:
            return depth, robot
        box_geom, clamp_depth = self.box_clamp
        half = geom_size[:, box_geom]
        if half.shape[0] != depth.shape[0]:
            half = jnp.broadcast_to(half, (depth.shape[0], 3))
        if self.box_min_z is not None:
            if params is None:
                raise ValueError(f"camera '{self.spec.name}': {BOX_NEAR_CLAMP_PARAM} {BOX_MINZ_VALUES} renders with the episode's "
                                 "parameters only (the depth model's render, DepthCamera._render_true)")
            spec = self.noise.depth
            min_z = params[camera_noise_module.MIN_Z_FIELD][:, None] if camera_noise_module.min_z_on(spec) else spec.min_z
            meets, first = box_first_depth(position, matrix, data.geom_xpos[:, box_geom], data.geom_xmat[:, box_geom], half,
                                           self.renderer._rays, self.renderer._cosine)
            mask = meets & (first < min_z)
            if self.box_min_z.valid_on:
                valid = camera_noise_module.box_valid_mask(params[camera_noise_module.BOX_VALID_SEED_FIELD],
                                                           params[camera_noise_module.BOX_VALID_FIELD], tuple(depth.shape[1:]))
                floor = params[camera_noise_module.MIN_Z_FIELD] if camera_noise_module.min_z_on(spec) else spec.min_z
                return apply_box_no_return(depth, robot, mask.reshape(depth.shape), first.reshape(depth.shape),
                                           params[camera_noise_module.BOX_NOHIT_FIELD], valid, floor)
            return apply_box_no_return(depth, robot, mask.reshape(depth.shape), first.reshape(depth.shape),
                                       params[camera_noise_module.BOX_NOHIT_FIELD])
        mask = box_near_clamp_mask(position, matrix, data.geom_xpos[:, box_geom], data.geom_xmat[:, box_geom], half,
                                   self.renderer._rays, self.renderer._cosine, self.renderer.near)
        return apply_box_near_clamp(depth, robot, mask.reshape(depth.shape), clamp_depth)

    @property
    def frame_shape(self) -> Tuple[int, int]:
        return self.spec.height, self.spec.width

    def initial_state(self, num_envs: int) -> Dict[str, jax.Array]:
        state = {
            self.frame_key: jnp.full((num_envs, *self.frame_shape), jnp.inf, dtype=jnp.float32),
            self.step_key: jnp.zeros((), dtype=jnp.int32),
        }
        if self.history:
            state[self.history_key] = jnp.full((num_envs, self.history, *self.frame_shape), jnp.inf, dtype=jnp.float32)
        if self.rgb:
            state[self.rgb_key] = jnp.zeros((num_envs, *self.frame_shape, 3), dtype=jnp.float32)
        if self.noise is not None:
            state.update(self.noise.initial_state(num_envs))
        elif self.frame_age:
            state[self.captured_key] = jnp.zeros((num_envs,), dtype=jnp.int32)
        return state

    def render_rgbd(self, mjx_model: Any, data: Any) -> Tuple[jax.Array, jax.Array]:
        cam_id = self.spec.cam_id
        geom_size = jnp.asarray(mjx_model.geom_size)
        if geom_size.ndim == 2:
            geom_size = geom_size[None]
        return self.renderer.render_rgbd(
            data.cam_xpos[:, cam_id], data.cam_xmat[:, cam_id], data.geom_xpos, data.geom_xmat, geom_size
        )

    def render(self, mjx_model: Any, data: Any) -> jax.Array:
        """Return the depth [num_envs, H, W] in metres from the poses in data."""
        cam_id = self.spec.cam_id
        geom_size = jnp.asarray(mjx_model.geom_size)
        if geom_size.ndim == 2:  # [ngeom, 3], shared by all environments
            geom_size = geom_size[None]
        depth = self.renderer.render(
            data.cam_xpos[:, cam_id], data.cam_xmat[:, cam_id], data.geom_xpos, data.geom_xmat, geom_size
        )
        if self.box_clamp is None:
            return depth
        return self._box_near_clamp(depth, None, data.cam_xpos[:, cam_id], data.cam_xmat[:, cam_id], data, geom_size)[0]

    def update(
        self, internal_state: Mapping[str, Any], mjx_model: Any, data: Any, first: bool = False
    ) -> Dict[str, jax.Array]:
        """Return the camera's internal_state values after this control step."""
        if self.noise is not None:
            return self._update_noisy(internal_state, mjx_model, data, first)
        if first:
            if self.rgb:
                frame, colour = self.render_rgbd(mjx_model, data)
            else:
                frame = self.render(mjx_model, data)
            out = {self.frame_key: frame, self.step_key: jnp.zeros((), dtype=jnp.int32)}
            if self.frame_age:
                out[self.captured_key] = jnp.zeros((frame.shape[0],), dtype=jnp.int32)
            if self.rgb:
                out[self.rgb_key] = colour
            if self.history:
                out[self.history_key] = jnp.repeat(frame[:, None], self.history, axis=1)
            return out
        counter = internal_state[self.step_key] + 1
        due = (counter % self.spec.decimation) == 0
        held = internal_state[self.frame_key]
        if self.rgb:
            held_rgb = internal_state[self.rgb_key]
            frame, colour = jax.lax.cond(due, lambda: self.render_rgbd(mjx_model, data), lambda: (held, held_rgb))
        else:
            frame = jax.lax.cond(due, lambda: self.render(mjx_model, data), lambda: held)
        out = {self.frame_key: frame, self.step_key: counter}
        if self.frame_age:
            out[self.captured_key] = jnp.where(due, counter, internal_state[self.captured_key])
        if self.rgb:
            out[self.rgb_key] = colour
        if self.history:
            old = internal_state[self.history_key]
            out[self.history_key] = jnp.where(due, jnp.concatenate((old[:, 1:], held[:, None]), axis=1), old)
        return out

    def _render_true(self, mjx_model: Any, data: Any, params: Mapping[str, jax.Array]) -> Tuple[jax.Array, Any, Any]:
        """Return (depth, colour, robot mask) at the camera pose that the noise model drew."""
        cam_id = self.spec.cam_id
        geom_size = jnp.asarray(mjx_model.geom_size)
        if geom_size.ndim == 2:
            geom_size = geom_size[None]
        position, orientation, rays = data.cam_xpos[:, cam_id], data.cam_xmat[:, cam_id], None
        if self.noise.depth is not None:
            position, orientation, rays = camera_noise_module.jitter_pose(position, orientation, params)
        if not self.rgb:
            if self.material_table is not None:
                depth, winner = self.renderer.render_winner(position, rays, data.geom_xpos, data.geom_xmat, geom_size)
                material = jnp.take(jnp.asarray(self.material_table), winner)
                robot = None
                if self.robot_slots is not None:
                    robot = jnp.take(jnp.asarray(np.concatenate([self.robot_slots, [False]])), winner)
                return depth, None, (robot, material)
            if self.robot_slots is not None:
                depth, robot = self.renderer.render_split(position, rays, data.geom_xpos, data.geom_xmat, geom_size, self.robot_slots)
                if self.box_clamp is not None:
                    depth, robot = self._box_near_clamp(depth, robot, position, rays, data, geom_size, params)
                return depth, None, robot
            depth = self.renderer.render(position, rays, data.geom_xpos, data.geom_xmat, geom_size)
            if self.box_clamp is not None:
                depth = self._box_near_clamp(depth, None, position, orientation if rays is None else rays, data, geom_size, params)[0]
            return depth, None, None
        if self.noise.rgb is not None and self.noise.rgb.appearance == "materials":
            depth, winner, local, cosine = self.renderer.render_surface(
                position, orientation, data.geom_xpos, data.geom_xmat, geom_size, params["light"], ray_matrix=rays)
            return depth, camera_noise_module.material_colour(winner, local, cosine, params, self.noise.slot_group), None
        extra = {}
        if rays is not None:
            extra["ray_matrix"] = rays
        if self.noise.rgb is not None:
            extra.update(slot_rgb=params["slot_rgb"], light=params["light"], ambient=params["ambient"], diffuse=params["diffuse"])
        return (*self.renderer.render_rgbd(position, orientation, data.geom_xpos, data.geom_xmat, geom_size, **extra), None)

    def _render_clean(self, mjx_model: Any, data: Any, params: Mapping[str, jax.Array]) -> Tuple[jax.Array, Any]:
        if not self.rgb:
            return self.render(mjx_model, data), None
        if self.noise.rgb is None:
            return self.render_rgbd(mjx_model, data)
        cam_id = self.spec.cam_id
        geom_size = jnp.asarray(mjx_model.geom_size)
        if geom_size.ndim == 2:
            geom_size = geom_size[None]
        position, orientation = data.cam_xpos[:, cam_id], data.cam_xmat[:, cam_id]
        if self.noise.rgb.appearance == "materials":
            depth, winner, local, cosine = self.renderer.render_surface(
                position, orientation, data.geom_xpos, data.geom_xmat, geom_size, params["light"])
            return depth, camera_noise_module.material_colour(winner, local, cosine, params, self.noise.slot_group)
        return self.renderer.render_rgbd(position, orientation, data.geom_xpos, data.geom_xmat, geom_size, slot_rgb=params["slot_rgb"],
                                         light=params["light"], ambient=params["ambient"], diffuse=params["diffuse"])

    def _update_noisy(self, internal_state: Mapping[str, Any], mjx_model: Any, data: Any, first: bool) -> Dict[str, jax.Array]:
        counter = jnp.zeros((), dtype=jnp.int32) if first else internal_state[self.step_key] + 1
        noise = self.noise
        # The rollout writes the training iteration key, so the camera does not return it
        noise_keys = tuple(name for name in noise.initial_state(1) if name != camera_noise_module.TRAIN_ITERATION_KEY)

        def render() -> Dict[str, jax.Array]:
            params, fresh = noise.begin_frame(internal_state)
            if first:
                fresh = jnp.ones_like(fresh)
            quiet = noise.quiet(internal_state, fresh)
            def clean():
                frame, colour = self._render_clean(mjx_model, data, params)
                # An empty robot mask gives both branches of jax.lax.cond the same structure
                mask = None if self.robot_slots is None else jnp.zeros(frame.shape, dtype=bool)
                if self.material_table is not None:
                    mask = (mask, jnp.zeros(frame.shape, dtype=jnp.int32))
                return frame, colour, mask

            robot = None
            # quiet: None without a noise schedule, a scalar for the switch, [num_envs] for the ramp
            if quiet is None:
                frame, colour, robot = self._render_true(mjx_model, data, params)
            elif quiet.ndim == 0:
                frame, colour, robot = jax.lax.cond(quiet, clean, lambda: self._render_true(mjx_model, data, params))
            else:
                clean_frame, clean_colour, _ = clean()
                true_frame, true_colour, robot = self._render_true(mjx_model, data, params)
                frame = jnp.where(quiet[:, None, None], clean_frame, true_frame)
                colour = None if true_colour is None else jnp.where(quiet[:, None, None, None], clean_colour, true_colour)
            material = None
            if self.material_table is not None:
                robot, material = robot
            out = noise.end_frame(internal_state, params, fresh, frame, colour, counter, quiet=quiet, robot=robot, material=material)
            # frame_key and rgb_key hold the rendered frame without the sensor noise
            out[self.frame_key] = frame
            if self.rgb:
                out[self.rgb_key] = colour
            return out

        if first:
            out = render()
        else:
            held_keys = noise_keys + (self.frame_key,) + ((self.rgb_key,) if self.rgb else ())
            due = (counter % self.spec.decimation) == 0
            out = jax.lax.cond(due, render, lambda: {name: internal_state[name] for name in held_keys})
        out[self.step_key] = counter
        return out

    def frames_produced(self, internal_state: Mapping[str, Any]) -> jax.Array:
        return internal_state[self.step_key] // self.spec.decimation + 1


ROLE_MATERIAL = {"floor": "floor", "platforms": "mats", "stones": "posts", "walls": "walls", "stairs": "stairs"}


def material_table(renderer: Any, mj_model: mujoco.MjModel, roles: Mapping[int, str] | None,
                   materials: Mapping[int, str] | None) -> np.ndarray:
    """Return the MATERIAL_GROUPS index of each renderer slot, then of no hit. Shape [S + 1]."""
    groups = camera_noise_spec_module.MATERIAL_GROUPS
    appearance = camera_noise_module.slot_groups(renderer, mj_model, roles)[:-1]
    materials, roles = dict(materials or {}), dict(roles or {})
    out = []
    for slot, geom in enumerate(int(g) for group in renderer.groups.values() for g in group.geom_ids):
        name = materials.get(geom) or ROLE_MATERIAL.get(roles.get(geom, ""))
        if name is None:
            name = "robot" if appearance[slot] == camera_noise_module.ROBOT_GROUP else "other"
        out.append(groups.index(name))
    return np.asarray(out + [groups.index("other")], dtype=np.int32)


def depth_cameras(
    config: Any, mj_model: mujoco.MjModel, observation_cfg: Any, control_hz: float, roles: Mapping[int, str] | None = None,
    evaluating: bool = False, materials: Mapping[int, str] | None = None, cull: Tuple[Any, int] | None = None,
) -> Dict[str, DepthCamera]:
    motion, colour, noise, age, schedule = set(), set(), {}, set(), {}
    for group_cfg in observation_cfg.groups.values():
        for name, term_cfg in group_cfg.terms.items():
            if name == AGE_TERM:
                age.add(str((getattr(term_cfg, "params", None) or {})["sensor"]))
            if name == MOTION_TERM:
                motion.add(str((getattr(term_cfg, "params", None) or {})["sensor"]))
            if name == DEPTH_TERM and reads_rgb(term_cfg):
                colour.add(str((getattr(term_cfg, "params", None) or {})["sensor"]))
            if name == DEPTH_TERM:
                params = getattr(term_cfg, "params", None) or {}
                specs = camera_noise_module.specs_from_params(params)
                if specs != (None, None):
                    sensor = str(params["sensor"])
                    if noise.setdefault(sensor, specs) != specs:
                        raise ValueError(f"camera '{sensor}': two camera_depth terms ask for different noise models")
                    start = int(params.get(camera_noise_spec_module.NOISE_FROM_ITERATION_PARAM) or 0)
                    ramp = int(params.get(camera_noise_spec_module.NOISE_RAMP_ITERATIONS_PARAM) or 0)
                    level_full = float(params.get(camera_noise_spec_module.NOISE_LEVEL_FULL_PARAM) or 0.0)
                    if start < 0 or ramp < 0 or level_full < 0 or schedule.setdefault(sensor, (start, ramp, level_full)) != (start, ramp, level_full):
                        raise ValueError(f"camera '{sensor}': noise_from_iteration / noise_ramp_iterations / noise_level_full must be >= 0 "
                                         "and the same in every term")
                elif (params.get(camera_noise_spec_module.NOISE_FROM_ITERATION_PARAM) or params.get(camera_noise_spec_module.NOISE_RAMP_ITERATIONS_PARAM)
                      or params.get(camera_noise_spec_module.NOISE_LEVEL_FULL_PARAM)):
                    raise ValueError(f"camera '{params.get('sensor')}': a noise schedule without depth_noise or rgb_noise")
    holes = depth_holes_rules(observation_cfg)
    # An evaluation applies the noise from the first step and drops the training-only parts
    if evaluating:
        noise = {name: (camera_noise_module.evaluation_depth_spec(depth), rgb) for name, (depth, rgb) in noise.items()}
    return {
        name: DepthCamera(depth_camera_spec(config, mj_model, name, control_hz), mj_model, history=MOTION_LAG if name in motion else 0,
                          rgb=name in colour, noise=noise.get(name, (None, None)), index=index, roles=roles, frame_age=name in age,
                          materials=materials, depth_holes=holes.get(name, DEPTH_HOLES_LEGACY),
                          noise_from_iteration=0 if evaluating else schedule.get(name, (0, 0, 0.0))[0],
                          noise_ramp_iterations=0 if evaluating else schedule.get(name, (0, 0, 0.0))[1],
                          noise_level_full=0.0 if evaluating else schedule.get(name, (0, 0, 0.0))[2],
                          **({} if cull is None else {"cull": cull}))
        for index, name in enumerate(depth_sensors(observation_cfg))
    }
