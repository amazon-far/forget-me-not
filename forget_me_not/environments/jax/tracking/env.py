from __future__ import annotations

import dataclasses
import functools
import math
import os
import time as time_module
import types
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from holosoma.config_types.simulator import MujocoWarpConfig
from forget_me_not.environments.jax import cameras as cameras_module
from forget_me_not.environments.jax import curriculum as curriculum_module
from forget_me_not.environments.jax import joint_velocity_mean as dq_mean_module
from forget_me_not.environments.jax import leg_kinematics as leg_kin_module
from forget_me_not.environments.jax import gyro_bias as gyro_bias_module
from forget_me_not.environments.jax import gear_ring as gear_ring_module
from forget_me_not.environments.jax import foot_force as foot_force_module
from forget_me_not.environments.jax import place_noise as place_noise_module
from forget_me_not.environments.jax import ankle_linkage as ankle_linkage_module
from forget_me_not.environments.jax import motor_thermal as motor_thermal_module
from forget_me_not.environments.jax import smooth as smooth_module
from forget_me_not.environments.jax import torque_near_limit as torque_near_limit_module
from forget_me_not.environments.jax import observations as corridor_observations
from forget_me_not.environments.jax import randomization as randomization_module
from forget_me_not.environments.jax import self_collision as self_collision_module
from forget_me_not.environments.jax import terminations as terminations_module
from forget_me_not.environments.jax import terrain as terrain_module
from forget_me_not.algorithms.ppo import speed_switches
from forget_me_not.environments.jax.state import CHAIN_DRAW_COND_SWITCH, RESET_COND_SWITCH, State, merge_done, reset_cond
from forget_me_not.environments.jax.tracking import barrier as barrier_module
from forget_me_not.environments.jax.tracking import touch_margins as touch_margins_module
from forget_me_not.environments.jax.tracking import limb_near as limb_near_module
from forget_me_not.environments.jax.tracking import solid_room as solid_module
from forget_me_not.environments.jax.tracking import failure_restarts as failstart_module
from forget_me_not.environments.jax.tracking import far_starts as far_starts_module
from forget_me_not.environments.jax.tracking import height_gate as zgate_module
from forget_me_not.environments.jax.tracking import chain_draw as chain_draw_module
from forget_me_not.environments.jax.tracking import detour_target as detour_target_module
from forget_me_not.environments.jax.tracking import free_target_env as free_target_module
from forget_me_not.environments.jax.tracking import command as command_module
from forget_me_not.environments.jax.tracking import contact_schedule as contact_schedule_module
from forget_me_not.environments.jax.tracking import contact_switch as contact_switch_module
from forget_me_not.environments.jax.tracking import dense_room as dense_room_module
from forget_me_not.environments.jax.tracking import drift as drift_module
from forget_me_not.environments.jax.tracking import fk_frames as fk_frames_module
from forget_me_not.environments.jax.tracking import long_horizon as lt_module
from forget_me_not.environments.jax.tracking import near_obstacles as lt_near_module
from forget_me_not.environments.jax.tracking import clip_metrics as clip_metrics_module
from forget_me_not.environments.jax.tracking import obstacles as obstacles_module
from forget_me_not.environments.jax.tracking import path_obstacles as path_obstacles_module
from forget_me_not.environments.jax.tracking import rejoin as rejoin_module
from forget_me_not.environments.jax.tracking import rotations
from forget_me_not.environments.jax.tracking import terms as terms_module
from forget_me_not.environments.jax.tracking.config import TRACKER_PARAMS_KEY, motion_command_params, tracker_config
from forget_me_not.environments.jax.tracking.motion import assemble_library, build_clip, build_library

SUCCESS_EPISODES = 1000.0  # episodes in the success rate average

LOG_KEYS_PREFIX = "log/"
PHYS_LOG_SWITCH = "HOLOSOMA_PHYS_LOG"
CROUCH_LOG_SWITCH = "HOLOSOMA_CROUCH_LOG"
CROUCH_REF_BELOW_M = 0.4
CROUCH_LOG_NAMES = ("motion/crouch_share", "motion/crouch_above_x_share")
RING_LOG_NAMES = ("gear_ring/td_hz", "gear_ring/v_sag_rms", "gear_ring/v_lat_rms")


def crouch_metrics(robot_pelvis_z: jax.Array, ref_pelvis_z: jax.Array, below: float = CROUCH_REF_BELOW_M) -> Dict[str, jax.Array]:
    crouch = ref_pelvis_z < below
    return {"motion/crouch_share": crouch.astype(jnp.float32),
            "motion/crouch_above_x_share": jnp.where(crouch, robot_pelvis_z - ref_pelvis_z, 0.0).astype(jnp.float32)}
PHYS_LOG_NAMES = ("phys_nacon_frac", "phys_nacon_peak", "phys_ncollision_peak", "phys_nefc_max_frac", "phys_nefc_peak",
                  "phys_overflow_share", "phys_overflow_bits")
EVAL_KEYS_PREFIX = "eval/"
EVAL_CAUSES = ("bad_ref_pos", "bad_ref_ori", "bad_body_pos", "obstacle", "lane", "yaw", "clip_end", "timeout")
OBSTACLE_TOUCHED = "obstacle_touched"
TERMINATION_CAUSES = ("bad_ref_pos", "bad_ref_ori", "bad_body_pos", "obstacle", "lane", "yaw")
ENDING_VALUES = ("height_m", "tilt_robot_deg", "tilt_human_deg", "tilt_gz_diff", "wrist_ankle_m", "wrist_ankle_body", "path_m", "heading_deg")
END_CAUSE_PREFIX = "EndCause/"
PATH_TERM = "motion_path_distance_exp"
BODY_SUBSET_TERM = "motion_relative_body_subset_position_error_exp"
FEET_PRICE_TERM = "motion_relative_feet_position_error_linear"
END_CAUSE_LEGS = ("out", "wait", "back", "home")


def curriculum_failure(terminated: jax.Array, obstacle: jax.Array | None, demote: str) -> jax.Array:
    if demote == "any":
        return terminated
    if demote == "obstacle":
        if obstacle is None:
            raise ValueError("curriculum_demote 'obstacle' needs the step's obstacle cause")
        return terminated & obstacle
    raise ValueError(f"curriculum_demote must be 'any' or 'obstacle', got {demote!r}")


def end_cause_cells(termination_causes: Tuple[str, ...]) -> Tuple[Tuple[str, str, str], ...]:
    """Return (log key, cause, leg of the round trip) for every logged end cause."""
    cells = [(f"{END_CAUSE_PREFIX}{name}@{leg}", name, leg) for name in (*termination_causes, "timeout", "nonfinite") for leg in END_CAUSE_LEGS[:3]]
    return tuple(cells + [(f"{END_CAUSE_PREFIX}home@home", "home", "home")])

# Evaluation modes that test the memory at the turnaround of a round trip
BATTERY_MODES = ("base", "reversal", "midway", "return", "newobstacles", "pose_reset", "pose_reset_newobstacles", "blind_return", "freeze_return", "unseen_return", "peek_return",
                 "unseen_ahead_return", "unseen_passed_return")
# The environment applies these modes, the evaluation script applies the others
ENV_BATTERY_MODES = ("newobstacles", "pose_reset", "pose_reset_newobstacles", "blind_return", "freeze_return", "unseen_return", "peek_return",
                     "unseen_ahead_return", "unseen_passed_return")
SPLIT_UNSEEN_MODES = ("unseen_ahead_return", "unseen_passed_return")
CONTACT_END_KEY = "battery_contact_end"  # [N, slots] frame, -1 = no obstacle
LANDMARKS_ON_KEY = "landmarks_on"
DRAWN_KEY = "obstacle_drawn"  # [N, slots] candidate, -1 = no obstacle
GYRO_MEAN_KEY = "gyro_step_mean"
SIDE_TERM = "next_hidden_side"
CLIP_CUE_TERMS = ("clip_onehot", "clip_text")
CLIP_CUE_MODULE = "forget_me_not.managers.observation.terms.motion_prior_task"
TRY_CLOCK_TERM = "try_clock"
TRY_CLOCK_DEFAULTS = {"scale_s": 60.0, "period_s": 10.0}


def try_clock_value(episode_length: jax.Array, dt: float, scale_s: float = 60.0, period_s: float = 10.0) -> jax.Array:
    t = jnp.asarray(episode_length).astype(jnp.float32) * float(dt)
    phase = (2.0 * np.pi / float(period_s)) * t
    return jnp.stack([t / float(scale_s), jnp.sin(phase), jnp.cos(phase)], axis=-1)
FROZEN_FRAME_PREFIX = "battery_frozen_"
TURNAROUND_JUMPS = ("shift_xy", "yaw", "joint_max", "joint_speed_max", "root_speed")
UNSEEN_FRAME_PREFIX = "battery_unseen_"
PLANE_BOX_HALF = (1.0e4, 1.0e4, 0.05)

LIMITS_TERM = "limits_dof_pos"


def _self_contact_term(view: Any, **_: Any) -> jax.Array:
    return view.self_contact


def _smooth_term(key: str):
    def term(view: Any, **_: Any) -> jax.Array:
        if view.smooth is None or key not in view.smooth:
            raise ValueError(f"the smoothness term needs the env's value {key!r} in the view (TrackingView.smooth)")
        return view.smooth[key]

    term.__name__ = f"smooth_{key}"
    return term


@dataclasses.dataclass(frozen=True)
class RewardTerm:
    name: str
    fn: Any
    weight: float
    params: Dict[str, Any]


@dataclasses.dataclass(frozen=True)
class TrackingTerminations:
    ee_index: np.ndarray
    ref_pos_threshold: float
    ref_ori_threshold: float
    body_pos_threshold: float
    max_episode_length: int
    body_pos_ends: bool = True  # a hand or foot error ends the episode
    body_pos_all_axes: bool = False
    lane_max_distance: float | None = None
    yaw_max_angle: float | None = None
    obstacle_contact: bool = False
    lane_window: int | None = None  # frames either side of the current one
    lane_skip_obstacle_clips: bool = False
    yaw_skip_obstacle_clips: bool = False
    lane_to_target: bool = False
    lane_excuse_far_start: bool = False



def _flag(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def _finite(tree: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda leaf: jnp.nan_to_num(leaf, nan=0.0, posinf=0.0, neginf=0.0)
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating) else leaf,
        tree,
    )


class TrackingEnvJax:
    """Motion tracking environment as two pure functions, reset(key) and step(state, action)."""

    def __init__(
        self,
        config: Any,
        mj_model: mujoco.MjModel,
        num_envs: int,
        impl: str = "jax",
        device: Any = None,
        naconmax: int | None = None,
        njmax: int | None = None,
        is_evaluating: bool = False,
        battery: str | None = None,
        candidates: Any = None,
    ):
        """candidates reuses the obstacle table of an environment that has the same config."""
        self.config = config
        self.num_envs = int(num_envs)
        self.impl = impl
        self.mj_model = mj_model
        self.is_evaluating = bool(is_evaluating)
        self.termination_causes = TERMINATION_CAUSES
        self.eval_causes = EVAL_CAUSES
        if battery is not None and battery not in BATTERY_MODES:
            raise ValueError(f"battery mode {battery!r}; one of {BATTERY_MODES}")
        if battery is not None and not self.is_evaluating:
            raise ValueError("the memory battery is an evaluation: build the environment with is_evaluating=True")
        self.battery = battery if battery in ENV_BATTERY_MODES else None

        robot_cfg = config.robot
        control_cfg = robot_cfg.control
        sim_cfg = config.simulator.config.sim
        if not bool(getattr(config.simulator.config, "feet_only_contacts", False)):
            raise NotImplementedError("the JAX tracker simulates foot contacts only: set simulator.config.feet_only_contacts")

        self.dof_names = list(robot_cfg.dof_names)
        self.num_dof = len(self.dof_names)
        self.decimation = int(sim_cfg.control_decimation_steps)
        self.sim_dt = float(mj_model.opt.timestep)
        self.dt = self.decimation * self.sim_dt
        self._resolve_addresses()

        # Actions
        action_terms = dict(getattr(config.action, "terms", {}) or {})
        if len(action_terms) != 1 or not str(next(iter(action_terms.values())).func).endswith("JointPositionActionTerm"):
            raise NotImplementedError(f"the JAX tracker takes one joint-position action term, got {sorted(action_terms)}")
        self.torque_caps = motor_thermal_module.torque_caps(getattr(next(iter(action_terms.values())), "params", None), self.dof_names,
                                                            robot_cfg.dof_effort_limit_list)
        self.dim_actions = self.num_dof
        self.memory_action_dim = 0

        # PD control
        if str(control_cfg.control_type) != "P":
            raise NotImplementedError(f"control_type {control_cfg.control_type!r}; only position control is ported")
        self.clip_actions = bool(control_cfg.clip_actions)
        self.action_clip_value = float(control_cfg.action_clip_value)
        self.clip_torques = bool(control_cfg.clip_torques)
        p_gains = np.zeros(self.num_dof, dtype=np.float32)
        d_gains = np.zeros(self.num_dof, dtype=np.float32)
        for index, name in enumerate(self.dof_names):
            matched = False
            for pattern, stiffness in control_cfg.stiffness.items():
                if pattern in name:
                    p_gains[index] = stiffness
                    d_gains[index] = control_cfg.damping[pattern]
                    matched = True
            if not matched:
                raise ValueError(f"no PD gains configured for DOF '{name}'")
        self.p_gains, self.d_gains = jnp.asarray(p_gains), jnp.asarray(d_gains)
        if control_cfg.action_scales_by_effort_limit_over_p_gain:
            efforts = np.asarray(robot_cfg.dof_effort_limit_list, dtype=np.float32)
            safe_gains = np.where(p_gains == 0.0, 1.0, p_gains)
            scales = np.where(p_gains == 0.0, 0.0, float(control_cfg.action_scale) * efforts / safe_gains)
        else:
            scales = np.full(self.num_dof, float(control_cfg.action_scale), dtype=np.float32)
        from forget_me_not.utils.action_scale_floor import apply_floor, floor_of

        scales = apply_floor(scales, p_gains, floor_of(control_cfg))
        self.action_scales = jnp.asarray(scales.astype(np.float32))
        self.torque_limits = jnp.asarray(np.asarray(robot_cfg.dof_effort_limit_list, dtype=np.float32))
        if self.torque_caps is not None:
            self.torque_limits = jnp.asarray(self.torque_caps)
            cap_prefix = next((c for c in ("", "robot_") if mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, c + self.dof_names[0]) != -1), None)
            if cap_prefix is None:
                raise ValueError(f"torque_limits: no joint in the model matches DOF name {self.dof_names[0]!r}")
            motor_thermal_module.apply_caps(self.mj_model, self.dof_names, self.torque_caps, cap_prefix)
        default_dof_pos = np.asarray([robot_cfg.init_state.default_joint_angles[name] for name in self.dof_names], dtype=np.float32)
        self.default_dof_pos = jnp.asarray(default_dof_pos)
        self.ankle_linkage = ankle_linkage_module.spec_from(getattr(next(iter(action_terms.values())), "params", None), self.dof_names)
        if self.ankle_linkage is not None:
            ankle_prefix = next((c for c in ("", "robot_") if mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, c + self.dof_names[0]) != -1), None)
            if ankle_prefix is None:
                raise ValueError(f"ankle_linkage: no joint in the model matches DOF name {self.dof_names[0]!r}")
            ankle_caps = ankle_linkage_module.lifted_caps(self.ankle_linkage, np.asarray(self.torque_limits))
            self.torque_limits = jnp.asarray(ankle_caps)
            motor_thermal_module.apply_caps(self.mj_model, self.dof_names, ankle_caps, ankle_prefix)
            if self.ankle_linkage.inertia == "stance":
                for pitch, roll, sign in self.ankle_linkage.ankles:
                    reflected = ankle_linkage_module.armature_at(float(default_dof_pos[pitch]), sign * float(default_dof_pos[roll]))
                    for index, value in zip((pitch, roll), reflected):
                        joint = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, ankle_prefix + self.dof_names[index])
                        self.mj_model.dof_armature[self.mj_model.jnt_dofadr[joint]] = value
        from forget_me_not.utils.residual_to_reference import mask_of, residual_of

        self.residual_to_reference = residual_of(control_cfg)
        _mask = mask_of(control_cfg, self.dof_names)
        self.residual_mask = None if _mask is None else jnp.asarray(_mask)  # None = every joint
        self.hard_dof_limits = np.stack(
            [np.asarray(robot_cfg.dof_pos_lower_limit_list, dtype=np.float32), np.asarray(robot_cfg.dof_pos_upper_limit_list, dtype=np.float32)], axis=-1
        )

        # Terrain
        terrain_cfg = config.terrain.terrain_term
        mesh_type = getattr(terrain_cfg.mesh_type, "value", terrain_cfg.mesh_type)
        self.terrain_mesh_type = str(mesh_type)
        if mesh_type == "plane":
            ground_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, terrain_cfg.name)
            if ground_id == -1:
                raise ValueError(f"the ground plane geom '{terrain_cfg.name}' is not in the model")
            self.ground_geom_ids = np.asarray([ground_id])
            self.box_geom_ids = np.zeros((0,), dtype=np.int64)
            self.obstacle_geom_ids = np.zeros((0,), dtype=np.int64)
            slots = 0
        elif mesh_type == "boxes":
            if not str(terrain_cfg.func).endswith(":TerrainTrackerRoom"):
                raise NotImplementedError(f"box terrain {terrain_cfg.func}: the tracker runs in TerrainTrackerRoom")
            slots = int(terrain_cfg.tracker_obstacle_slots)
            names = [terrain_cfg.name] + [f"{terrain_cfg.name}_box_{index}" for index in range(1, slots + 1)]
            ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names]
            if min(ids) == -1:
                raise ValueError(f"room box geoms {names} are not all in the model")
            self.box_geom_ids = np.asarray(ids)
            self.obstacle_geom_ids = self.box_geom_ids[1:]
            self.ground_geom_ids = self.box_geom_ids
        else:
            raise NotImplementedError(f"terrain mesh_type {mesh_type!r}; the tracker runs on a plane or in its room")

        # Reference motions
        self.tracker = tracker_config(config)
        self.gyro_bias = gyro_bias_module.from_degrees(self.tracker.gyro_bias_deg_s, self.tracker.gyro_bias_range_deg_s)
        body_names, body_ids = command_module.robot_bodies(mj_model, str(robot_cfg.torso_name))
        self.robot_body_names, self.robot_body_ids = body_names, body_ids
        started = time_module.time()
        self.library = self._build_library(body_names, body_ids)
        table = fk_frames_module.describe(self.library.frames)
        print(f"[tracker] library {self.library.num_clips} clips, {self.library.num_frames} frames "
              f"({self.library.num_frames / self.library.fps / 3600.0:.2f} h), frame table "
              f"{sum(int(leaf.nbytes) for leaf in jax.tree.leaves(self.library.frames)) / 1e9:.3f} GB, built in {time_module.time() - started:.1f} s"
              + (f", storage {self.tracker.frame_storage} ({table['bytes_per_frame']:.0f} bytes a frame), programs {self.tracker.frame_table}"
                 if (self.tracker.frame_storage, self.tracker.frame_table) != ("full", "constant") else ""), flush=True)
        expect = self.tracker.expect_library
        if expect is not None and not self.is_evaluating and (int(expect.get("clips", self.library.num_clips)) != self.library.num_clips
                                   or int(expect.get("frames", self.library.num_frames)) != self.library.num_frames):
            raise ValueError(f"tracker.expect_library {dict(expect)}: the build has {self.library.num_clips} clips and {self.library.num_frames} frames")
        self._section_clock = time_module.time()
        tracker_params = dict(motion_command_params(config).get(TRACKER_PARAMS_KEY) or {})
        self.chain_cfg = chain_draw_module.chain_draw_config(tracker_params.get("chain_draw"))
        self.ring = (gear_ring_module.RingParams.from_params(dict(tracker_params[gear_ring_module.RING_PARAM] or {}))
                     if gear_ring_module.RING_PARAM in tracker_params else None)
        if self.ring is not None:
            if self.ring.pd_reads_ring:
                raise NotImplementedError("tracker.gear_ring: pd_reads_ring is not ported to the tracker (the PD reads the true encoders)")
            if self.ring.min_air_substeps < self.decimation:
                raise ValueError(f"gear_ring: min_air_substeps {self.ring.min_air_substeps} < the {self.decimation} substeps per control step")
            self.ring_legs = gear_ring_module.leg_indices(self.dof_names)
            _feet = []
            for side in ("left", "right"):
                ids = [i for i in range(mj_model.nbody) if (mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, i) or "").endswith(f"{side}_ankle_roll_link")]
                if len(ids) != 1:
                    raise ValueError(f"tracker.gear_ring: no single body named *{side}_ankle_roll_link")
                _feet += ids
            self.ring_foot_ids = np.asarray(_feet, dtype=np.int32)
            self.ring_feet = foot_force_module.foot_geoms(mj_model, tuple(int(i) for i in _feet))
        self.store_library = None
        self.chain_tables = None
        self._chain_fail = self.chain_cfg is not None and self.chain_cfg.failure_floor is not None
        if self.chain_cfg is not None:
            if self.tracker.clip_split is not None or self.tracker.stand_draw_s is not None or self.tracker.motion.use_adaptive_timesteps_sampler:
                raise ValueError("tracker.chain_draw: every world tracks its own chain (no clip_split, stand_draw_s or adaptive sampler)")
            if self.tracker.start_draw != "two_stage":
                raise ValueError("tracker.chain_draw: the start inside the world's chain is the two_stage draw (tracker.start_draw two_stage)")
            store = self.library
            self.store_library = store
            self.chain_tables = chain_draw_module.store_tables(self.chain_cfg, store.frames, store.clip_names, store.clip_start, store.clip_end, store.fps)
            if self.chain_cfg.row_index_frames and int(self.chain_cfg.row_index_frames) > int(round(self.chain_cfg.min_piece_s * store.fps)):
                raise ValueError("tracker.chain_draw.row_index_frames: at most min_piece_s at the store's rate (one piece start per bin)")
            chain_frames = chain_draw_module.ChainFrames(store.frames, self.num_envs, int(round(self.chain_cfg.chain_s * store.fps)),
                                                         int(round(self.chain_cfg.blend_s * store.fps)), int(self.chain_cfg.row_index_frames),
                                                         in_place=bool(self.chain_cfg.seam_in_place))
            self.library = chain_draw_module.virtual_library(store, self.chain_cfg, self.num_envs, self.tracker.start_fraction, chain_frames)
            self._virtual_library_built()
            print(f"[tracker] chain_draw: {store.num_clips} store clips in {len(self.chain_tables.categories)} categories "
                  f"{self.chain_tables.categories}, {self.num_envs} chains of {self.chain_cfg.chain_s:.0f} s, room +-{self.chain_cfg.room_half_m} m, "
                  f"{int(self.chain_tables.block_radius.shape[0])} blocks", flush=True)
            self._init_section("chain_draw store tables")
        self.po_cfg = path_obstacles_module.path_obstacle_config(tracker_params.get("path_obstacles"))
        self.dt_cfg = detour_target_module.detour_target_config(tracker_params.get("detour_target"))
        self.ft_cfg = free_target_module.leaf_config(tracker_params.get("free_target"))
        self.place_noise = place_noise_module.place_noise_config(tracker_params.get("place_noise"))
        self.solid_room = solid_module.solid_room_config(tracker_params.get(solid_module.CONFIG_KEY))
        self._solid_rearm = None if self.solid_room is None else solid_module.rearm_steps(self.solid_room, self.dt)
        self.failstart = failstart_module.failstart_config(tracker_params.get(failstart_module.CONFIG_KEY))
        self._failstart_on = self.failstart is not None and not self.is_evaluating
        self.far_start = None if self.is_evaluating else far_starts_module.far_start_config(tracker_params.get(far_starts_module.CONFIG_KEY))
        self.zgate = zgate_module.zgate_config(tracker_params.get(zgate_module.CONFIG_KEY))
        self._zgate_on = self.zgate is not None and not self.is_evaluating
        self.command_spec = command_module.command_spec(self.tracker, self.library, body_names, robot_cfg, self.dt)
        if self.chain_cfg is not None:
            self.command_spec = dataclasses.replace(self.command_spec, own_slot=True)
        if self.chain_cfg is not None:
            self._ref_xy = None
        elif fk_frames_module.is_fk(self.library.frames):
            self._ref_xy = jnp.asarray(self.library.frames.body_column("body_pos_w", self.command_spec.ref_body)[:, :2])
        else:
            self._ref_xy = jnp.asarray(np.asarray(self.library.frames.body_pos_w)[:, self.command_spec.ref_body, :2])
        tracked = self.command_spec.tracked
        self.tracked_model_ids = jnp.asarray(body_ids[tracked])
        self.tracked_root_ids = jnp.asarray(np.asarray(mj_model.body_rootid)[body_ids[tracked]])
        self.ref_model_id = int(body_ids[self.command_spec.ref_body])
        self.ref_root_id = int(mj_model.body_rootid[self.ref_model_id])
        self.clip_last = jnp.asarray(self.library.clip_end - 1)
        self.stand_draw = None
        if self.tracker.stand_draw_s is not None:
            lo, hi = self.tracker.stand_draw_s
            self.stand_draw = (int(round(lo * self.library.fps)), int(round(hi * self.library.fps)))
        if self.chain_cfg is not None:
            place_args = None
        elif fk_frames_module.is_fk(self.library.frames):
            if self.command_spec.root_body != 0:
                raise ValueError("tracker.frame_storage fk: the library's root must be its first body")
            place_args = (self.library.frames.root_pos[:, None, :], 0, self.library.clip_start, self.library.clip_end, self.library.clip_reversal)
        else:
            place_args = (np.asarray(self.library.frames.body_pos_w), self.command_spec.root_body, self.library.clip_start, self.library.clip_end, self.library.clip_reversal)
        if place_args is None:
            self.path_places = None
        elif self.tracker.place_mode == "arc":
            self.path_places = terms_module.arc_places(*place_args, clip_replays=self.library.clip_replays)
        else:
            self.path_places = terms_module.path_places(*place_args)
        self._init_section("command spec, lane and places")

        # Obstacles
        self.obstacles = obstacles_module.obstacle_config(dict(motion_command_params(config).get(TRACKER_PARAMS_KEY) or {}).get("obstacles"))
        if self.obstacles.slots != slots:
            raise ValueError(f"tracker.obstacles.slots {self.obstacles.slots} but the terrain has {slots} obstacle slots")
        self.lt = lt_module.lt_config(dict(motion_command_params(config).get(TRACKER_PARAMS_KEY) or {}).get("long_horizon"))
        lt_landmarks = None if self.lt is None else self.lt.landmarks
        if self.lt is not None and (self.obstacles.count > 0 or self.obstacles.landmarks > 0 or (lt_landmarks is not None and lt_landmarks.count > slots)):
            raise ValueError(f"tracker.long_horizon: the room's {slots} slots are LT's landmarks, so no drawn obstacles and at most {slots} landmarks")
        self.lt_near = None if self.lt is None else self.lt.near
        if self.lt_near is not None and max(self.lt_near.count, self.lt_near.eval_count) > slots:
            raise ValueError(f"tracker.long_horizon.near: at most {slots} obstacles (the room's slots), got count {self.lt_near.count} and eval_count {self.lt_near.eval_count}")
        if self.po_cfg is not None:
            if self.lt is None or self.lt_near is not None or self.lt.landmarks is not None or self.obstacles.count > 0 or not slots:
                raise ValueError("tracker.path_obstacles: the room's slots must be free (tracker.long_horizon {}, no near / landmarks / obstacles.count)")
        self.po_room = None if self.po_cfg is None else self.po_cfg.room
        if self.po_room is not None and self.is_evaluating:
            forced = os.environ.get("HOLOSOMA_TRACKING_EVAL_ROOM", "")
            if forced not in ("", "empty", "landmark"):
                raise ValueError(f"HOLOSOMA_TRACKING_EVAL_ROOM is '', 'empty' or 'landmark', got {forced!r}")
            if self.po_room.kinds or forced:
                self.po_room = dataclasses.replace(self.po_room, empty_share=1.0 if forced == "empty" else 0.0,
                                                   landmark_share=1.0 if forced == "landmark" else 0.0)
                print(f"[tracker] evaluation room: {forced or 'as before (the training room kinds are off in an evaluation)'}", flush=True)
        if self.po_room is not None and self.dt_cfg is not None:
            raise NotImplementedError("tracker.detour_target with tracker.path_obstacles.room: the target assumes axis-aligned boxes")
        if self.po_room is not None:
            pairs = int(mj_model.npair) and bool(np.any(np.isin(np.asarray(mj_model.pair_geom1), self.obstacle_geom_ids)
                                                       | np.isin(np.asarray(mj_model.pair_geom2), self.obstacle_geom_ids)))
            bits = bool(np.any(np.asarray(mj_model.geom_contype)[self.obstacle_geom_ids]) or np.any(np.asarray(mj_model.geom_conaffinity)[self.obstacle_geom_ids]))
            if self.po_room.contact_free and (pairs or bits):
                raise ValueError("tracker.path_obstacles.room.contact_free needs terrain.terrain_term.terrain_config.tracker_room_contact_free: 1.0 "
                                 "(the scene deletes the room slots' explicit foot pairs and clears their bits)")
            if not self.po_room.contact_free and not (pairs or bits):
                raise ValueError("tracker.path_obstacles.room.contact_free false, but the scene built the room slots contact-free "
                                 "(terrain_config.tracker_room_contact_free)")
        self.spheres = None
        if slots:
            try:
                self.spheres = obstacles_module.robot_spheres(mj_model, body_ids)
            except NotImplementedError:
                # The robot's collision spheres are needed only when the room has obstacles
                if self.obstacles.count > 0 or self.obstacles.landmarks > 0 or self.lt is not None:
                    skip = self._obstacle_sphere_skip_geoms(mj_model)
                    if not skip:
                        raise
                    self.spheres = obstacles_module.robot_spheres(mj_model, body_ids, skip_geoms=skip)
        self._torso_model_id = int(body_ids[body_names.index(str(robot_cfg.torso_name))])
        self._view_camera = obstacles_module.camera_model(config)
        self._po_torso_body = body_names.index(str(robot_cfg.torso_name))
        self.candidates = None
        self.draw_tables = None
        if self.obstacles.count > 0:
            self.candidates = candidates if candidates is not None else obstacles_module.build_candidates(
                self.obstacles, self.library, self.spheres, obstacles_module.camera_model(config), body_names.index(str(robot_cfg.torso_name)), self.command_spec.root_body,
                places=self.path_places, skip_clips=tuple(int(i) for i in np.flatnonzero(self.clip_no_obstacles())),
            )
            self.draw_tables = obstacles_module.draw_tables(self.obstacles, self.candidates, self.library, self.command_spec.root_body)
        self.lt_table = None
        if lt_landmarks is not None:
            self.lt_table = lt_module.build_table(lt_landmarks, self.library, self.spheres, self.command_spec.root_body)
        self.near_table = None
        self._near_arrays = None
        if self.lt_near is not None:
            self.near_table = lt_near_module.build_table(self.lt_near, self.library, self.spheres, self.command_spec.root_body)
            self._near_arrays = lt_near_module.device_table(self.near_table)
            self._init_section("near obstacle table")
        self.landmark_table = None
        if self.obstacles.landmarks > 0:
            if self.draw_tables is None:
                raise ValueError("obstacles.landmarks: the posts take slots after the drawn obstacles, so obstacles.count must be > 0")
            self.landmark_table = obstacles_module.landmark_table(self.obstacles, self.library, body_names.index(str(robot_cfg.torso_name)))
        if self.battery in ("newobstacles", "pose_reset_newobstacles", "unseen_return", "peek_return", *SPLIT_UNSEEN_MODES) and self.draw_tables is None:
            raise ValueError(f"battery {self.battery}: the config draws no obstacles")
        self._contact_end_frames = None if self.candidates is None else jnp.asarray(self.candidates.contact_end_frame)
        self.reversal_frames = jnp.asarray(self.library.clip_reversal)
        if (self.battery is not None or self.obstacles.recenter_at_reversal or self.obstacles.reset_body_at_reversal) and not bool(np.all(self.library.clip_reversal >= 0)):
            raise ValueError("the battery and recenter_at_reversal act at the reversal: every clip must be a round trip")
        self.curriculum_spec = None
        if self.obstacles.curriculum:
            self.curriculum_spec = curriculum_module.CorridorSpec(
                degree=float(self.obstacles.curriculum_degree), averaging_episodes=1000,
                push_grace_seconds=float(self.obstacles.curriculum_push_grace_s), dt=float(self.dt), gate="round_trip",
            )

        # Rewards and terminations
        self.self_spheres = self_collision_module.build_from_config(mj_model, config)
        self_options = self_collision_module.options_of(config.reward)
        self._self_ref_slots = (self_collision_module.reference_slots(self.self_spheres, self.robot_body_ids)
                                if self_options is not None and self_options["ref_exclude"] else None)
        self._self_ref_margin = float(self_options["ref_exclude_margin"]) if self_options is not None else 0.0
        self.reward_terms, self.only_positive_rewards, self.clip_rewards = self._reward_spec(config)
        _sm_spec = types.SimpleNamespace(terms=[types.SimpleNamespace(name=n, params=getattr(t, "params", None), weight=t.weight,
                                                                     gate_by=getattr(t, "gate_by", None))
                                                for n, t in config.reward.terms.items()])
        self.smooth = smooth_module.params_from_spec(_sm_spec, np.asarray(self.p_gains), robot_cfg.dof_effort_limit_list,
                                                     robot_cfg.dof_vel_limit_list, np.asarray(self.action_scales), self.dt)
        self.torque_near_limit = torque_near_limit_module.params_from_spec(_sm_spec, robot_cfg.dof_effort_limit_list)
        self.rj_spec = rejoin_module.spec_from_terms(self._rejoin_params)
        if self.rj_spec is not None and not len(self.obstacle_geom_ids):
            raise ValueError("the rejoin reward terms need the room's obstacle slots")
        self.barrier_on = bool(self._barrier_params or self._field_params)
        if self.barrier_on and not len(self.obstacle_geom_ids):
            raise ValueError("motion_obstacle_barrier / motion_obstacle_field need the room's obstacle slots")
        self.stall_spec = barrier_module.stall_spec(self._stall_params)
        if self.dt_cfg is not None:
            plane = (terms_module.motion_global_ref_position_error_exp, terms_module.motion_global_ref_proximity_linear,
                     terms_module.motion_global_ref_closing_rate)
            if not len(self.obstacle_geom_ids) or not any(term.fn in plane for term in self.reward_terms):
                raise ValueError("tracker.detour_target needs the room's obstacle slots and a plane reward term (the global position "
                                 "kernel, the proximity or the closing rate)")
        if self.ft_cfg is not None:
            if self.dt_cfg is not None:
                raise ValueError("tracker.free_target and tracker.detour_target are two targets for the same plane terms: set one")
            plane = (terms_module.motion_global_ref_position_error_exp, terms_module.motion_global_ref_proximity_linear,
                     terms_module.motion_global_ref_closing_rate)
            if self.spheres is None or not len(self.obstacle_geom_ids) or not any(term.fn in plane for term in self.reward_terms):
                raise ValueError("tracker.free_target needs the room's obstacle slots, the robot's spheres and a plane reward term (the "
                                 "global position kernel, the proximity or the closing rate)")
            sphere_bodies = touch_margins_module.sphere_bodies(self.robot_body_names, self.spheres.body_index)
            self._ft_legs = jnp.asarray(free_target_module.leg_spheres(sphere_bodies))
            self._ft_sets = jnp.asarray(free_target_module.tracked_sets(list(self.tracker.motion.body_names_to_track), sphere_bodies))
        self._touch_term = any(term.fn is terms_module.motion_obstacle_touch for term in self.reward_terms)
        self.terminations = self._termination_spec(config)
        if self.solid_room is not None and not self.is_evaluating:
            if getattr(self, "po_room", None) is None or not len(self.obstacle_geom_ids):
                raise ValueError("tracker.solid_room needs the dense room (tracker.path_obstacles.room) and its obstacle slots")
            if not (self.terminations.obstacle_contact and self._touch_term):
                raise ValueError("tracker.solid_room needs the ObstacleContact ending and the motion_obstacle_touch term")
            # 8 is MujocoSceneManager.WALL_CONTACT_BIT, the contact bit of solid walls
            if self.po_room.contact_free or not bool(np.all(np.asarray(mj_model.geom_contype)[self.obstacle_geom_ids] & 8)):
                raise ValueError("tracker.solid_room in training needs solid slots: terrain_config tracker_room_solid 1.0 and "
                                 "tracker.path_obstacles.room.contact_free false")
        if self._zgate_on and not float(self.zgate.floor_m) < float(self.terminations.ref_pos_threshold):
            raise ValueError("tracker.zgate.floor_m must lie below BadTrackingZOnly's bad_ref_pos_threshold (the gate's ceiling)")
        self._zgate_persist = int(round(float(self.zgate.persist_s) / float(self.dt))) if self._zgate_on else 0
        if self._failstart_on:
            if self.chain_cfg is None or self.chain_cfg.bank or not len(self.obstacle_geom_ids):
                raise ValueError("tracker.failstart needs tracker.chain_draw (no bank) and the room's obstacle slots")
            if self.draw_tables is not None or self.tracker.clip_split is not None or not self.command_spec.own_slot:
                raise ValueError("tracker.failstart: the chains' own-slot start draw only (no obstacle tables, no clip split)")
            failstart_module.check_ring_size(self.failstart, self.num_envs)
            self._fs_lead = int(round(float(self.failstart.lead_s) * float(self.library.fps)))
        self.motor_thermal = motor_thermal_module.spec_from(dict(getattr(config.randomization, "reset_terms", None) or {}).get(
            motor_thermal_module.TERM), tuple(dict(config.termination.terms)), self.dof_names)
        if self.motor_thermal is not None:
            self.termination_causes = tuple(self.termination_causes) + (motor_thermal_module.TERM,)
            self.eval_causes = tuple(self.eval_causes) + (motor_thermal_module.TERM,)
        self.max_episode_length = self.terminations.max_episode_length
        self.max_episode_length_s = float(sim_cfg.max_episode_length_s)
        if self.lt_near is not None and not self.is_evaluating and self.max_episode_length_s > self.lt_near.horizon_s:
            raise ValueError(f"tracker.long_horizon.near: the time limit {self.max_episode_length_s} s is above horizon_s {self.lt_near.horizon_s} s")
        self.episode_sum_names = tuple(f"rew_{term.name}" for term in self.reward_terms) + tuple(f"raw_rew_{term.name}" for term in self.reward_terms)
        curriculum_params = dict(getattr(config.curriculum, "params", None) or {}) if config.curriculum else {}
        self.num_compute_average_epl = max(1, int(float(curriculum_params.get("num_compute_average_epl", 1000)) * self.num_envs / 4096))
        self.init_at_random_ep_len = bool(getattr(config.algo.config, "init_at_random_ep_len", False))

        # Domain randomization
        self.randomization_spec = randomization_module.randomization_spec(config, mj_model, self.ground_geom_ids, self.num_dof)
        if self.randomization_spec.joint_lag_ranges is not None or self.randomization_spec.init_hold_range is not None:
            raise NotImplementedError("randomize_joint_lag / init_hold are not built in the tracking env")
        if self.randomization_spec.randomize_dof_state:
            raise NotImplementedError("randomize_dof_state: the tracker's reset state comes from the reference (RSI), drop the term")
        self.randomize_ctrl_delay = self.randomization_spec.randomize_action_delay
        self.action_queue_length = self.randomization_spec.action_delay_range[1] + 1
        self.substep_delay_max = int(self.randomization_spec.substep_delay_max)
        if self.substep_delay_max:
            if self.randomization_spec.substep_delay_level and not self.obstacles.curriculum:
                raise ValueError("setup_action_delay_buffers substep_delay_level: the tracker has no course level without the obstacle "
                                 "curriculum (its difficulty stays 0, so the delay would be 0); set substep_delay_level false")
            self.action_queue_length = randomization_module.substep_queue_length(self.substep_delay_max, self.decimation)

        # Observations and cameras
        self._store_drawn = any(SIDE_TERM in group.terms for group in config.observation.groups.values())
        self._store_start_pose = any(term in group.terms for group in config.observation.groups.values()
                                     for term in (*corridor_observations.POSE_TERMS, lt_module.POSE_TARGET_TERM))
        self._store_own_step = any(term in group.terms for group in config.observation.groups.values() for term in corridor_observations.ODOMETER_STEP_TERMS)
        if self._store_drawn and self.draw_tables is None:
            raise ValueError(f"{SIDE_TERM} needs obstacles drawn from candidates (obstacles.count > 0)")
        self._touch_margins_margin_obs = False
        self.observation_groups = self._group_specs(config.observation)
        self.touch_margins_aux = float(getattr(config.algo.config, "aux_touch_coef", 0.0) or 0.0) > 0.0
        self.touch_margins_oaw = self.tracker.oaw_margin_m
        self.touch_margins_on = bool(self._touch_margins_margin_obs or self._touch_margins_reward or self.touch_margins_aux or self.touch_margins_oaw is not None)
        import os as _os
        self.phys_log = _os.environ.get(PHYS_LOG_SWITCH, "0") == "1" and str(impl) == "warp"
        self.crouch_log_index = None
        if _os.environ.get(CROUCH_LOG_SWITCH, "0") == "1":
            tracked_bodies = list(self.tracker.motion.body_names_to_track)
            if "pelvis" not in tracked_bodies:
                raise ValueError(f"{CROUCH_LOG_SWITCH}=1 needs the pelvis among motion.body_names_to_track")
            self.crouch_log_index = tracked_bodies.index("pelvis")
        if self.touch_margins_on:
            if self.spheres is None or not len(self.obstacle_geom_ids):
                raise ValueError("touch_margins (obstacle_body_margin, motion_obstacle_near_miss, aux_touch_coef, oaw_margin_m) needs the room's obstacle slots")
            sphere_bodies = touch_margins_module.sphere_bodies(self.robot_body_names, self.spheres.body_index)
            self._touch_margins_groups = jnp.asarray([touch_margins_module.group_of(body) for body in sphere_bodies], dtype=jnp.int32)
            if self.touch_margins_oaw is not None:
                if not float(self.touch_margins_oaw) > 0:
                    raise ValueError("tracker.oaw_margin_m must be > 0")
                unique = list(dict.fromkeys(sphere_bodies))
                self._oaw_order = jnp.asarray(touch_margins_module.body_order(unique, sphere_bodies))
                self._oaw_bodies = len(unique)
                self._oaw_body_sets = jnp.asarray(touch_margins_module.oaw_body_sets(list(self.tracker.motion.body_names_to_track), unique))
                self._oaw_joint_sets = jnp.asarray(touch_margins_module.oaw_joint_sets(self.dof_names, unique))
        self.obs_noise_ranged = corridor_observations.ranged_terms(self.observation_groups)
        self.dq_mean_steps = dq_mean_module.steps_from_config(config)
        self._init_section("rewards, randomization, observations")
        self.clip_observations = None if config.observation.clip_observations is None else float(config.observation.clip_observations)
        roles = {int(geom): "floor" for geom in self.ground_geom_ids[:1]}
        roles.update({int(geom): "obstacles" for geom in self.obstacle_geom_ids})
        room_cull = None
        if getattr(self, "po_room", None) is not None and self.po_room.render_keep is not None:
            room_cull = (np.asarray(self.obstacle_geom_ids), int(self.po_room.render_keep))
        self.cameras = cameras_module.depth_cameras(config, mj_model, config.observation, control_hz=1.0 / self.dt, roles=roles,
                                                    evaluating=self.is_evaluating, **({} if room_cull is None else {"cull": room_cull}))
        # Store the local camera poses because mjx.kinematics does not update cam_xpos and cam_xmat
        cam_ids = np.asarray([camera.spec.cam_id for camera in self.cameras.values()], dtype=np.int64)
        if len(cam_ids) and np.any(np.asarray(mj_model.cam_mode)[cam_ids] != int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED)):
            raise NotImplementedError("the tracker's depth cameras must be fixed to their body (cam_mode fixed)")
        local_mat = np.zeros((len(cam_ids), 9))
        for index, cam in enumerate(cam_ids):
            mujoco.mju_quat2Mat(local_mat[index], np.asarray(mj_model.cam_quat[cam], dtype=np.float64))
        self._cam_ids = cam_ids
        self._cam_body = np.asarray(mj_model.cam_bodyid)[cam_ids]
        self._cam_local_pos = jnp.asarray(np.asarray(mj_model.cam_pos)[cam_ids], dtype=jnp.float32)
        self._cam_local_mat = jnp.asarray(local_mat.reshape(-1, 3, 3), dtype=jnp.float32)

        # MJX model and data
        self.mjx_model = mjx.put_model(mj_model, device=device, impl=impl)
        try:
            _ank_prefix = next((c for c in ("", "robot_") if mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, c + self.dof_names[0]) != -1), "")
            _ank_dofs = [int(mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, _ank_prefix + n)])
                         for n in self.dof_names if "ankle" in n]
            print("ANKLE_LINKAGE_STATE", "ON" if self.ankle_linkage is not None else "OFF",
                  "motor_torque", None if self.ankle_linkage is None else self.ankle_linkage.motor_torque,
                  "inertia", None if self.ankle_linkage is None else self.ankle_linkage.inertia,
                  "ankle_armature", [round(float(mj_model.dof_armature[d]), 5) for d in _ank_dofs],
                  "ankle_caps", [round(float(np.asarray(self.torque_limits)[i]), 1) for i, n in enumerate(self.dof_names) if "ankle" in n],
                  "ntendon", int(mj_model.ntendon), "neq", int(mj_model.neq), "nv", int(mj_model.nv),
                  "integrator", int(mj_model.opt.integrator), "timestep", float(mj_model.opt.timestep), "env", "tracking", flush=True)
        except Exception as _ank_error:  # noqa: BLE001
            print("ANKLE_LINKAGE_STATE UNREADABLE", repr(_ank_error), flush=True)
        self.naconmax, self.njmax = self._contact_budgets(config, mj_model, naconmax, njmax)
        self.reference_data = mjx.make_data(mj_model, device=device, impl=impl, naconmax=self.naconmax, njmax=self.njmax)
        self.qpos0 = jnp.asarray(np.asarray(mj_model.qpos0, dtype=np.float32))
        self._init_section("cameras and MJX")
        self._clip_metrics_params = clip_metrics_module.params_from_config(config)
        if self._csched and self._clip_metrics_params is None:
            raise ValueError("the contact schedule pay reads the contact height of the leg swing logs: set the tracker's clip_metrics params")
        self._clip_metrics = None

    def _init_section(self, name: str) -> None:
        if getattr(self, "tracker", None) is None or self.tracker.frame_storage != "fk":
            return
        now = time_module.time()
        print(f"[tracker] init {name}: {now - getattr(self, '_section_clock', now):.1f} s", flush=True)
        self._section_clock = now

    def fk_target_ids(self, body_names: Tuple[str, ...], body_ids: np.ndarray) -> np.ndarray:
        from forget_me_not.environments.jax.tracking.motion import FAKE_BODY_NAME_ALIASES

        model = self.mj_model
        full = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(body_ids[0])) or ""
        prefix = full[: len(full) - len(body_names[0])]
        ids = []
        for name, body_id in zip(body_names, body_ids):
            alias = FAKE_BODY_NAME_ALIASES.get(name)
            target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + alias) if alias else int(body_id)
            if target == -1:
                raise ValueError(f"reference_fk: alias target {prefix + alias} of {name} is not in the model")
            ids.append(target)
        return np.asarray(ids, dtype=np.int64)

    def fk_model(self, body_names: Tuple[str, ...], body_ids: np.ndarray) -> fk_frames_module.FKModel:
        cached = getattr(self, "_fk_model", None)
        if cached is None:
            cached = self._fk_model = fk_frames_module.FKModel.from_model(self.mj_model, self.fk_target_ids(body_names, body_ids), self.dof_qpos_addrs)
        return cached

    def start_anchor_fk_model(self) -> fk_frames_module.FKModel:
        """Return the kinematic chain from the free joint to the torso."""
        cached = getattr(self, "_start_anchor_fk", None)
        if cached is None:
            cached = self._start_anchor_fk = fk_frames_module.FKModel.from_model(self.mj_model, [self.ref_model_id], self.dof_qpos_addrs)
        return cached

    def fk_frames_builder(self, body_names: Tuple[str, ...], body_ids: np.ndarray):
        model = self.fk_model(body_names, body_ids)
        return lambda clips, starts, ends: fk_frames_module.frames_from_clips(clips, starts, ends, model, 1.0 / float(self.dt))

    def reference_fk(self, body_names: Tuple[str, ...], body_ids: np.ndarray):
        """Return a forward kinematics function. Its quaternions are in xyzw order."""
        from forget_me_not.environments.jax.tracking.motion import FAKE_BODY_NAME_ALIASES

        model = self.mj_model
        full = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(body_ids[0])) or ""
        prefix = full[: len(full) - len(body_names[0])]
        ids = []
        for name, body_id in zip(body_names, body_ids):
            alias = FAKE_BODY_NAME_ALIASES.get(name)
            target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + alias) if alias else int(body_id)
            if target == -1:
                raise ValueError(f"reference_fk: alias target {prefix + alias} of {name} is not in the model")
            ids.append(target)
        ids = np.asarray(ids, dtype=np.int64)
        data = mujoco.MjData(model)

        def fk(root_pos: np.ndarray, root_quat: np.ndarray, joint_pos: np.ndarray):
            positions, quats = [], []
            for position, quat, joints in zip(root_pos, root_quat, joint_pos):
                data.qpos[:] = model.qpos0
                data.qpos[self.root_pos_slice] = position
                data.qpos[self.root_quat_slice] = np.asarray(quat)[[3, 0, 1, 2]]
                data.qpos[self.dof_qpos_addrs] = joints
                mujoco.mj_kinematics(model, data)
                positions.append(data.xpos[ids].copy())
                quats.append(data.xquat[ids][:, [1, 2, 3, 0]].copy())
            return np.stack(positions), np.stack(quats)

        return fk

    def _resolve_addresses(self) -> None:
        model = self.mj_model
        prefix = None
        first = self.dof_names[0]
        for candidate in ("", "robot_"):
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, candidate + first) != -1:
                prefix = candidate
                break
        if prefix is None:
            raise ValueError(f"no joint in the model matches DOF name '{first}'")
        self._dof_joint_prefix = prefix
        qpos_addrs, qvel_addrs = [], []
        for name in self.dof_names:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
            if joint_id == -1:
                raise ValueError(f"DOF joint '{prefix + name}' not found in the model")
            qpos_addrs.append(int(model.jnt_qposadr[joint_id]))
            qvel_addrs.append(int(model.jnt_dofadr[joint_id]))
        self.dof_qpos_addrs = np.asarray(qpos_addrs)
        self.dof_qvel_addrs = np.asarray(qvel_addrs)
        free_joints = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free_joints) != 1:
            raise NotImplementedError(f"expected exactly one free joint (the robot root), found {len(free_joints)}")
        root_qpos, root_qvel = int(model.jnt_qposadr[free_joints[0]]), int(model.jnt_dofadr[free_joints[0]])
        self.root_pos_slice = slice(root_qpos, root_qpos + 3)
        self.root_quat_slice = slice(root_qpos + 3, root_qpos + 7)
        self.root_lin_vel_slice = slice(root_qvel, root_qvel + 3)
        self.root_ang_vel_slice = slice(root_qvel + 3, root_qvel + 6)
        if model.nu != self.num_dof:
            raise NotImplementedError(f"model has {model.nu} actuators for {self.num_dof} DOFs")
        for index, name in enumerate(self.dof_names):
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + name) != index:
                raise NotImplementedError(f"actuator order does not match DOF order at '{name}'")

    def _contact_budgets(self, config: Any, mj_model: mujoco.MjModel, naconmax: int | None, njmax: int | None) -> Tuple[int, int]:
        """Return the contact budget of all environments and the constraint budget of one."""
        warp_cfg = getattr(config.simulator.config, "mujoco_warp", None) or MujocoWarpConfig()
        per_env = int(warp_cfg.nconmax_per_env)
        if naconmax is None:
            naconmax = per_env * self.num_envs
        if njmax is None:
            njmax = warp_cfg.njmax_per_env if warp_cfg.njmax_per_env is not None else max(per_env * 6, int(mj_model.nv) * 4)
        return int(naconmax), int(njmax)

    def _reward_spec(self, config: Any) -> Tuple[Tuple[RewardTerm, ...], bool, float | None]:
        reward_cfg = config.reward
        limits = terms_module.make_limits_dof_pos(self.hard_dof_limits)
        result = []
        self._path_window = None
        self._rejoin_params = {}
        self._barrier_params = {}
        self._field_params = {}
        self._stall_params = {}
        self._touch_margins_reward = False
        self._csched = False
        self._cswitch = False
        for name, term in reward_cfg.terms.items():
            func = str(term.func)
            extra = self._extra_reward_term(name, term)
            if extra is not None:
                result.append(extra)
                continue
            if func.startswith("forget_me_not.managers.reward.terms.sim_to_real:") and func.rsplit(":", 1)[1] in smooth_module.TERM_NAMES:
                short = func.rsplit(":", 1)[1]
                if name != short:
                    raise ValueError(f"reward term {name!r}: the smoothness terms keep their own names ({short})")
                if getattr(term, "gate_by", None) or list(getattr(term, "tags", []) or []):
                    raise NotImplementedError(f"reward term {name!r}: the tracker prices the smoothness set on every step (no gate, no tags)")
                result.append(RewardTerm(name=name, fn=_smooth_term(smooth_module.KEYS[short]), weight=float(term.weight), params={}))
                continue
            if func.endswith(":" + contact_schedule_module.TERM_NAME):
                if name != contact_schedule_module.TERM_NAME:
                    raise ValueError(f"reward term {name!r}: the contact schedule term keeps its own name ({contact_schedule_module.TERM_NAME})")
                if getattr(term, "gate_by", None) or list(getattr(term, "tags", []) or []) or dict(getattr(term, "params", None) or {}):
                    raise NotImplementedError(f"reward term {name!r}: the contact schedule pay has no gate, no tags and no params")
                tracked = list(self.tracker.motion.body_names_to_track)
                self._csched_feet = np.asarray([tracked.index(foot) for foot in clip_metrics_module.FEET], dtype=np.int32)
                self._csched = True
                result.append(RewardTerm(name=name, fn=_smooth_term(contact_schedule_module.VALUE_KEY), weight=float(term.weight), params={}))
                continue
            if func.endswith(":" + contact_switch_module.TERM_NAME):
                if name != contact_switch_module.TERM_NAME:
                    raise ValueError(f"reward term {name!r}: the extra contact switch term keeps its own name ({contact_switch_module.TERM_NAME})")
                cs_params = dict(getattr(term, "params", None) or {})
                if getattr(term, "gate_by", None) or list(getattr(term, "tags", []) or []) or set(cs_params) - {contact_switch_module.WINDOW_PARAM}:
                    raise NotImplementedError(f"reward term {name!r}: no gate, no tags, the one param is {contact_switch_module.WINDOW_PARAM}")
                self._cswitch_window = int(cs_params.get(contact_switch_module.WINDOW_PARAM, contact_switch_module.WINDOW_STEPS))
                if self._cswitch_window < 1:
                    raise ValueError(f"reward term {name!r}: {contact_switch_module.WINDOW_PARAM} must be 1 or more")
                tracked = list(self.tracker.motion.body_names_to_track)
                self._cswitch_feet = np.asarray([tracked.index(foot) for foot in clip_metrics_module.FEET], dtype=np.int32)
                self._cswitch = True
                result.append(RewardTerm(name=name, fn=_smooth_term(contact_switch_module.VALUE_KEY), weight=float(term.weight), params={}))
                continue
            if func == "forget_me_not.managers.reward.terms.sim_to_real:" + torque_near_limit_module.TERM_NAME:
                if name != torque_near_limit_module.TERM_NAME:
                    raise ValueError(f"reward term {name!r}: the torque-near-limit term keeps its own name ({torque_near_limit_module.TERM_NAME})")
                if getattr(term, "gate_by", None) or list(getattr(term, "tags", []) or []):
                    raise NotImplementedError(f"reward term {name!r}: the tracker prices the torque near the limit on every step (no gate, no tags)")
                result.append(RewardTerm(name=name, fn=_smooth_term(torque_near_limit_module.VALUE_KEY), weight=float(term.weight), params={}))
                continue
            if func.endswith(":" + self_collision_module.TERM_NAME):
                result.append(RewardTerm(name=name, fn=_self_contact_term, weight=float(term.weight), params={}))
                continue
            if not func.startswith("forget_me_not.managers.reward.terms.wbt:"):
                raise NotImplementedError(f"reward term {name!r} ({func}) is not a WBT term")
            short = func.rsplit(":", 1)[1]
            if short == touch_margins_module.NEAR_MISS_TERM:
                if getattr(term, "gate_by", None) or list(getattr(term, "tags", []) or []):
                    raise NotImplementedError(f"reward term {name!r}: gates and tags are not ported for the tracker")
                params = touch_margins_module.near_miss_params(name, term.params)
                self._touch_margins_reward = True
                result.append(RewardTerm(name=name, fn=touch_margins_module.motion_obstacle_near_miss, weight=float(term.weight), params=params))
                continue
            if short == limb_near_module.TERM:
                if getattr(term, "gate_by", None) or list(getattr(term, "tags", []) or []):
                    raise NotImplementedError(f"reward term {name!r}: gates and tags are not ported for the tracker")
                if self.spheres is None:
                    raise ValueError(f"reward term {name!r} needs the robot's collision spheres (the room's obstacle slots)")
                params = limb_near_module.limb_near_params(name, term.params)
                order, links = limb_near_module.link_order(self.spheres.body_index)
                self._touch_margins_reward = True
                result.append(RewardTerm(name=name, fn=limb_near_module.motion_obstacle_limb_near, weight=float(term.weight),
                                         params={**params, "order": order, "links": links}))
                continue
            if short in barrier_module.TERMS:
                if getattr(term, "gate_by", None) or list(getattr(term, "tags", []) or []):
                    raise NotImplementedError(f"reward term {name!r}: gates and tags are not ported for the tracker")
                if short == barrier_module.BARRIER_TERM:
                    params = barrier_module.barrier_params(name, term.params)
                    self._barrier_params[name] = params
                    fn = barrier_module.motion_obstacle_barrier
                elif short == barrier_module.FIELD_TERM:
                    params = barrier_module.field_params(name, term.params)
                    self._field_params[name] = params
                    fn = barrier_module.motion_obstacle_field
                else:
                    params = barrier_module.stall_params(name, term.params)
                    self._stall_params[name] = dict(term.params or {})
                    fn = barrier_module.motion_reference_stall
                result.append(RewardTerm(name=name, fn=fn, weight=float(term.weight), params=params))
                continue
            if short in rejoin_module.TERMS:
                self._rejoin_params[name] = dict(term.params or {})
                fn = rejoin_module.motion_obstacle_rejoin if short == rejoin_module.REJOIN_TERM else rejoin_module.motion_obstacle_far_after
                result.append(RewardTerm(name=name, fn=fn, weight=float(term.weight), params={}))
                continue
            if short == PATH_TERM:
                self._path_window = int(round(float((term.params or {}).get("window_s", 2.0)) / self.dt))
                result.append(RewardTerm(name=name, fn=terms_module.motion_path_distance_exp, weight=float(term.weight), params=dict(term.params or {})))
                continue
            if short == FEET_PRICE_TERM:
                if getattr(term, "gate_by", None) or list(getattr(term, "tags", []) or []):
                    raise NotImplementedError(f"reward term {name!r}: gates and tags are not ported for the tracker")
                params = dict(term.params or {})
                tracked = list(self.tracker.motion.body_names_to_track)
                index = np.asarray([tracked.index(body) for body in params.pop("body_names")], dtype=np.int32)
                cap_m = float(params.pop("cap_m"))
                if params or index.size == 0 or not cap_m > 0.0:
                    raise ValueError(f"reward term {name!r}: the feet price takes body_names (at least one) and cap_m > 0 alone, got extra {sorted(params)}, cap_m {cap_m}")
                fn = functools.partial(terms_module.motion_relative_feet_position_error_linear, index=index)
                result.append(RewardTerm(name=name, fn=fn, weight=float(term.weight), params={"cap_m": cap_m}))
                continue
            if short == BODY_SUBSET_TERM:
                params = dict(term.params or {})
                tracked = list(self.tracker.motion.body_names_to_track)
                index = np.asarray([tracked.index(body) for body in params.pop("body_names")], dtype=np.int32)
                fn = functools.partial(terms_module.motion_relative_body_subset_position_error_exp, index=index)
                if terms_module.FAR_GATE_PARAM in params:
                    fn = terms_module.with_far_gate(fn, *terms_module.far_gate_params(name, params.pop(terms_module.FAR_GATE_PARAM)))
                result.append(RewardTerm(name=name, fn=fn, weight=float(term.weight), params=params))
                continue
            term_params = dict(term.params or {})
            if short == LIMITS_TERM:
                fn = limits
            elif short == "penalty_action_rate" and term_params.pop(terms_module.ACTION_RATE_REF_PARAM, False):
                if getattr(self, "residual_to_reference", False):
                    raise ValueError(f"reward term {name!r}: ref_relative and robot.control.residual_to_reference charge the "
                                     "reference's step twice; use the plain action rate with residual targets")
                fn = terms_module.make_penalty_action_rate_ref(np.asarray(self.action_scales), self.dt)
            elif short in terms_module.REWARD_TERMS:
                fn = terms_module.REWARD_TERMS[short]
            elif short == drift_module.NO_DRIFT_TERM:
                fn = drift_module.no_drift_exp
            else:
                raise NotImplementedError(f"reward term {name!r} ({short}) is not ported (undesired_contacts has no contacts under feet_only_contacts)")
            if getattr(term, "gate_by", None) or list(getattr(term, "tags", []) or []):
                raise NotImplementedError(f"reward term {name!r}: gates and tags are not ported for the tracker")
            if terms_module.FAR_GATE_PARAM in term_params:
                fn = terms_module.with_far_gate(fn, *terms_module.far_gate_params(name, term_params.pop(terms_module.FAR_GATE_PARAM)))
            result.append(RewardTerm(name=name, fn=fn, weight=float(term.weight), params=term_params))
        return tuple(result), bool(reward_cfg.only_positive_rewards), None if reward_cfg.clip_rewards is None else float(reward_cfg.clip_rewards)

    def _termination_spec(self, config: Any) -> TrackingTerminations:
        terms = dict(config.termination.terms)
        evaluating = bool(getattr(self, "is_evaluating", False))
        bad = None
        extra: Dict[str, Any] = {}
        for name, term in terms.items():
            func = str(term.func)
            if func.endswith(":timeout_exceeded"):
                if not term.is_timeout:
                    raise ValueError("timeout must be is_timeout: true")
                continue
            if func.endswith(":BadTrackingZOnly"):
                bad = dict(term.params or {})
                continue
            if func == "forget_me_not.managers.termination.terms.tracker:lane_departure":
                params = dict(term.params or {})
                if evaluating and _flag(params.get("training_only", False), f"{name} training_only"):
                    continue
                extra["lane_max_distance"] = float(params.get("max_distance", 0.6))
                extra["lane_skip_obstacle_clips"] = bool(params.get("skip_obstacle_clips", False))
                extra["lane_to_target"] = _flag(params.get("to_target", False), f"{name} to_target")
                if extra["lane_to_target"] and getattr(self, "ft_cfg", None) is None and getattr(self, "dt_cfg", None) is None:
                    raise ValueError(f"{name}: to_target needs the pay's re-based target, tracker.free_target or tracker.detour_target")
                if _flag(params.get("excuse_far_start", False), f"{name} excuse_far_start"):
                    if getattr(self, "far_start", None) is None and not evaluating:
                        raise ValueError(f"{name}: excuse_far_start needs tracker.far_start")
                    extra["lane_excuse_far_start"] = getattr(self, "far_start", None) is not None
                continue
            if func == "forget_me_not.managers.termination.terms.tracker:path_departure":
                params = dict(term.params or {})
                if "to_target" in params:
                    raise ValueError(f"{name}: to_target is a lane_departure param (the path's window reads the library's reference)")
                if "excuse_far_start" in params:
                    raise ValueError(f"{name}: excuse_far_start is a lane_departure param")
                if evaluating and _flag(params.get("training_only", False), f"{name} training_only"):
                    continue
                extra["lane_max_distance"] = float(params.get("max_distance", 0.6))
                extra["lane_window"] = int(round(float(params.get("window_s", 1.5)) / self.dt))
                extra["lane_skip_obstacle_clips"] = bool(params.get("skip_obstacle_clips", False))
                continue
            if func == "forget_me_not.managers.termination.terms.tracker:torso_yaw_departure":
                if evaluating and _flag((term.params or {}).get("training_only", False), f"{name} training_only"):
                    continue
                extra["yaw_max_angle"] = float((term.params or {}).get("max_angle", 0.785))
                extra["yaw_skip_obstacle_clips"] = bool((term.params or {}).get("skip_obstacle_clips", False))
                continue
            if func == "forget_me_not.managers.termination.terms.tracker:ObstacleContact":
                extra["obstacle_contact"] = True
                continue
            if name == motor_thermal_module.TERM and func.endswith(f":{motor_thermal_module.TERM}"):
                motor_thermal_module.check_termination(term)
                continue
            if self._extra_termination_term(name, term):
                continue
            raise NotImplementedError(f"termination term {name!r} ({func}) is not ported to the tracker")
        if bad is None:
            raise ValueError("a tracking config needs the BadTrackingZOnly termination")
        if list(bad["body_names_to_track"]) != list(self.tracker.motion.body_names_to_track):
            raise ValueError("termination body_names_to_track differs from the motion command's")
        tracked = list(bad["body_names_to_track"])
        ee_index = np.asarray([tracked.index(name) for name in bad["bad_motion_body_pos_body_names"]], dtype=np.int32)
        steps = math.ceil(float(config.simulator.config.sim.max_episode_length_s) / self.dt)
        return TrackingTerminations(
            ee_index=ee_index,
            ref_pos_threshold=float(bad["bad_ref_pos_threshold"]),
            ref_ori_threshold=float(bad["bad_ref_ori_threshold"]),
            body_pos_threshold=float(bad["bad_motion_body_pos_threshold"]),
            max_episode_length=int(steps),
            body_pos_ends=(_flag(bad.get("bad_motion_body_pos_ends", True), "BadTrackingZOnly bad_motion_body_pos_ends")
                           and not (evaluating and _flag(bad.get("bad_motion_body_pos_ends_training_only", False),
                                                   "BadTrackingZOnly bad_motion_body_pos_ends_training_only"))),
            body_pos_all_axes=_flag(bad.get("bad_motion_body_pos_all_axes", False), "BadTrackingZOnly bad_motion_body_pos_all_axes"),
            **extra,
        )

    def _group_specs(self, observation_cfg: Any) -> Dict[str, corridor_observations.GroupSpec]:
        """Build the observation groups. A term is fn(view, internal_state) on a TrackingView."""
        specs = {}
        # The actor of the Oracle reads privileged observations
        actor_cfg = observation_cfg.groups.get("actor_obs")
        oracle_actor = actor_cfg is not None and ("terrain_height_samples" in actor_cfg.terms or terms_module.OBSTACLE_TERM in actor_cfg.terms)
        self._gyro_step_mean = False
        self._leg_kin_on = False
        self._leg_kin_copy = ()
        for group_name, group_cfg in observation_cfg.groups.items():
            group_terms = []
            for name, term_cfg in sorted(group_cfg.terms.items()):
                params = dict(getattr(term_cfg, "params", None) or {})
                if name == cameras_module.DEPTH_TERM:
                    depth = corridor_observations.TERM_BUILDERS[name](params)
                    fn = lambda view, internal_state, depth=depth: depth(None, internal_state)  # noqa: E731
                elif name == SIDE_TERM:
                    if str(term_cfg.func) != terms_module.OBSERVATION_FUNCS[name]:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {terms_module.OBSERVATION_FUNCS[name]}")
                    if self.candidates is None or group_name == "actor_obs":
                        raise ValueError(f"{name}: a privileged training target of the obstacle candidates, so a critic term of a config with obstacles")
                    term = terms_module.make_next_hidden_side(self.candidates.contact_frame, self.candidates.hidden, self.candidates.free_side,
                                                              self.library.clip_reversal)
                    fn = lambda view, internal_state, term=term: term(view, internal_state[DRAWN_KEY], internal_state[command_module.CLIP_KEY])  # noqa: E731
                elif name == solid_module.TERM:
                    if str(term_cfg.func) != solid_module.TERM_FUNC:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {solid_module.TERM_FUNC}")
                    if group_name == "actor_obs":
                        raise ValueError(f"{name}: privileged (the try's ending rule), a critic term only")
                    if self.solid_room is None:
                        raise ValueError(f"observation term {name!r} needs tracker.solid_room")
                    fn = lambda view, internal_state: solid_module.goes_on_term(internal_state)  # noqa: E731
                elif name == touch_margins_module.MARGIN_TERM:
                    if str(term_cfg.func) != touch_margins_module.MARGIN_FUNC:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {touch_margins_module.MARGIN_FUNC}")
                    if group_name == "actor_obs":
                        raise ValueError(f"{name}: privileged (the true boxes), a critic term only")
                    if self.spheres is None or not len(self.obstacle_geom_ids):
                        raise ValueError(f"{name}: needs the room's obstacle slots and the robot spheres")
                    bodies = list(params.get("bodies") or [])
                    order = touch_margins_module.body_order(bodies, touch_margins_module.sphere_bodies(self.robot_body_names, self.spheres.body_index))
                    clip_m = float(params.get("clip_m", 0.5))
                    unknown = set(params) - {"bodies", "clip_m"}
                    if unknown:
                        raise ValueError(f"{name}: unknown params {sorted(unknown)}")
                    self._touch_margins_margin_obs = True
                    fn = lambda view, internal_state, order=jnp.asarray(order), count=len(bodies), clip_m=clip_m: touch_margins_module.margin_observation(  # noqa: E731
                        view, order, count, clip_m)
                elif name == terms_module.OBSTACLE_TERM:
                    if str(term_cfg.func) != terms_module.OBSERVATION_FUNCS[name]:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {terms_module.OBSERVATION_FUNCS[name]}")
                    if self.obstacles.slots == 0:
                        raise ValueError(f"{name}: the room has no obstacle slots (tracker.obstacles.slots 0)")
                    nearest = None if params.get("nearest") is None else int(params["nearest"])
                    fn = lambda view, internal_state, nearest=nearest: terms_module.obstacles_b(view, nearest)  # noqa: E731
                elif name == lt_module.POSE_TARGET_TERM:
                    if group_name == "actor_obs" and not oracle_actor:
                        raise ValueError(f"{name}: a privileged training target (the true pose and the reference against the robot), never an actor input but the oracle's")
                    fn = lambda view, internal_state: lt_module.pose_and_target_value(  # noqa: E731
                        view.root_pos, view.root_quat, internal_state[corridor_observations.START_POSE_KEY],
                        terms_module.target_ref_pos(view), view.reference.ref_quat, view.robot_ref_pos, view.robot_ref_quat)
                elif name in corridor_observations.POSE_TERMS:
                    if group_name == "actor_obs" and not oracle_actor:
                        raise ValueError(f"{name}: a privileged training target (the true pose from the start), never an actor input but the oracle's")
                    fn = lambda view, internal_state: corridor_observations.pose_from_start_value(  # noqa: E731
                        view.root_pos, view.root_quat, internal_state[corridor_observations.START_POSE_KEY])
                elif name == place_noise_module.VALID_TERM:
                    if str(term_cfg.func) != place_noise_module.VALID_FUNC:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {place_noise_module.VALID_FUNC}")
                    if self.place_noise is None:
                        raise ValueError(f"observation term {name!r} needs tracker.place_noise (the LIO place)")
                    if params:
                        raise ValueError(f"{name}: takes no params, got {params}")
                    fn = lambda view, internal_state: place_noise_module.valid_term(  # noqa: E731
                        self.place_noise, internal_state, float(self.dt), self._place_noise_horizon())
                elif name in corridor_observations.ODOMETER_STEP_TERMS:
                    if group_name != corridor_observations.TRUE_ODOMETER_GROUP:
                        raise ValueError(f"{name}: the robot's true own step is privileged, the group {corridor_observations.TRUE_ODOMETER_GROUP!r} only (never an actor input)")
                    fn = lambda view, internal_state: corridor_observations.own_step_value(  # noqa: E731
                        internal_state[corridor_observations.ODO_PREV_POSE_KEY],
                        corridor_observations.planar_pose_wxyz(view.robot_ref_pos, view.robot_ref_quat[:, jnp.array([3, 0, 1, 2])]))
                elif name in ("motion_future", "motion_place", "terrain_height_samples"):
                    expected = terms_module.OBSERVATION_FUNCS[name]
                    if str(term_cfg.func) != expected:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {expected}")
                    future_params = {k: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in params.items()}
                    if name == "motion_future" and self.stand_draw is not None:
                        term = terms_module.make_motion_future(self.library.frames, self.command_spec.root_body, self.library.fps, self.library.clip_reversal)
                        fn = lambda view, internal_state, term=term, params=future_params: term(  # noqa: E731
                            view, skip=internal_state[command_module.SKIP_KEY], clip=internal_state[command_module.CLIP_KEY], **params)
                    elif name == "motion_future":
                        term = terms_module.make_motion_future(self.library.frames, self.command_spec.root_body, self.library.fps)
                        fn = lambda view, internal_state, term=term, params=future_params: term(view, **params)  # noqa: E731
                    elif name == "motion_place":
                        term = terms_module.make_motion_place(self.path_places)
                        fn = lambda view, internal_state, term=term: term(view)  # noqa: E731
                    else:
                        term = terms_module.make_height_samples(params)
                        fn = lambda view, internal_state, term=term: term(view)  # noqa: E731
                elif name == "motion_future_joints":
                    expected = terms_module.OBSERVATION_FUNCS[name]
                    if str(term_cfg.func) != expected:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {expected}")
                    if self.stand_draw is not None:
                        raise ValueError("motion_future_joints reads the frames ahead without a drawn stand's skip (TrackerConfig.stand_draw_s)")
                    term = terms_module.make_motion_future_joints(self.library.frames, self.library.fps)
                    joint_params = {k: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in params.items()}
                    fn = lambda view, internal_state, term=term, params=joint_params: term(view, **params)  # noqa: E731
                elif name == "motion_ref_step":
                    expected = terms_module.OBSERVATION_FUNCS[name]
                    if str(term_cfg.func) != expected:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {expected}")
                    if self.stand_draw is not None:
                        raise ValueError("motion_ref_step reads the frame before the motion time; a drawn stand's skip jumps (TrackerConfig.stand_draw_s)")
                    term = terms_module.make_motion_ref_step(self.library.frames, self.command_spec.ref_body)
                    if getattr(self, "far_start", None) is not None:
                        term = lambda view, internal_state=None, plain=term: plain(view, internal_state[far_starts_module.JUMP_KEY])  # noqa: E731
                    unknown = set(params) - {terms_module.REF_STEP_ZERO_PARAM}
                    if unknown:
                        raise ValueError(f"motion_ref_step: unknown params {sorted(unknown)}")
                    if bool(params.get(terms_module.REF_STEP_ZERO_PARAM, False)):
                        if getattr(self, "far_start", None) is not None:
                            fn = lambda view, internal_state, term=term: terms_module.ref_step_zero_at_start(term(view, internal_state), internal_state)  # noqa: E731
                        else:
                            fn = lambda view, internal_state, term=term: terms_module.ref_step_zero_at_start(term(view), internal_state)  # noqa: E731
                    elif getattr(self, "far_start", None) is not None:
                        fn = lambda view, internal_state, term=term: term(view, internal_state)  # noqa: E731
                    else:
                        fn = lambda view, internal_state, term=term: term(view)  # noqa: E731
                elif name == terms_module.GYRO_MEAN_TERM:
                    expected = terms_module.OBSERVATION_FUNCS[name]
                    if str(term_cfg.func) != expected:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {expected}")
                    if params:
                        raise ValueError(f"{name}: takes no params, got {params}")
                    self._gyro_step_mean = True
                    fn = lambda view, internal_state: internal_state[GYRO_MEAN_KEY]  # noqa: E731
                elif name == leg_kin_module.TERM:
                    # Placeholder zeros, observe_leg_kin writes the value
                    expected = terms_module.OBSERVATION_FUNCS[name]
                    if str(term_cfg.func) != expected:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {expected}")
                    role = leg_kin_module.group_role(group_name, actor_cfg is not None and leg_kin_module.TERM in actor_cfg.terms, name)
                    if (params or float(term_cfg.scale) != 1.0 or float(term_cfg.noise) != 0.0 or term_cfg.clip is not None
                            or getattr(term_cfg, "noise_std", None) is not None or getattr(term_cfg, "noise_std_range", None) is not None):
                        raise ValueError(f"{name}: no params, scale 1, no noise and no clip (it is computed from the shown dof_pos, projected_gravity and gyro)")
                    if role == "own":
                        self._leg_kin_on = True
                    else:
                        self._leg_kin_copy = (*self._leg_kin_copy, group_name)
                    fn = lambda view, internal_state: jnp.zeros((view.root_pos.shape[0], leg_kin_module.WIDTH), jnp.float32)  # noqa: E731
                elif name == motor_thermal_module.OBS_TERM:
                    if group_name == "actor_obs":
                        raise ValueError(f"{name}: the motors' winding temperatures are a privileged critic input, never an actor input")
                    if self.motor_thermal is None:
                        raise ValueError(f"{name} needs the model: randomization.reset_terms.{motor_thermal_module.TERM}")
                    fn = lambda view, internal_state: motor_thermal_module.observation(self.motor_thermal, internal_state)  # noqa: E731
                elif name in CLIP_CUE_TERMS:
                    expected = f"{CLIP_CUE_MODULE}:{name}"
                    if str(term_cfg.func) != expected:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {expected}")
                    fn = self._clip_cue_term(name, params)
                elif name == TRY_CLOCK_TERM:
                    expected = f"{CLIP_CUE_MODULE}:{name}"
                    if str(term_cfg.func) != expected:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {expected}")
                    fn = self._try_clock_term(params)
                elif name in terms_module.OBSERVATION_TERMS:
                    expected = terms_module.OBSERVATION_FUNCS[name]
                    if str(term_cfg.func) != expected:
                        raise ValueError(f"observation term {name!r} is {term_cfg.func}, the tracker implements {expected}")
                    term = terms_module.make_actions(self.action_scales) if name == "actions" else terms_module.OBSERVATION_TERMS[name]
                    fn = lambda view, internal_state, term=term, params=params: term(view, **params)  # noqa: E731
                else:
                    fn = self._extra_observation_term(name, term_cfg, params)
                    if fn is None:
                        raise NotImplementedError(f"observation term {name!r} is not ported to the tracker")
                if self.place_noise is not None and name in place_noise_module.TERMS and group_name == place_noise_module.GROUP:
                    index = place_noise_module.TERMS.index(name)
                    fn = lambda view, internal_state, index=index: place_noise_module.place_terms(  # noqa: E731
                        self.place_noise, view, internal_state, float(self.dt), self._place_noise_horizon())[index]
                if self.gyro_bias is not None and name in gyro_bias_module.TERMS:
                    if group_name == gyro_bias_module.GROUP:
                        fn = gyro_bias_module.wrap(fn)
                    elif group_name != "critic_obs":
                        raise ValueError(f"tracker.gyro_bias_deg_s: group {group_name!r} reads {name}; only actor_obs (biased) and critic_obs (true) are defined")
                group_terms.append(
                    corridor_observations.TermSpec(
                        name=name,
                        scale=float(term_cfg.scale),
                        noise=float(term_cfg.noise),
                        clip=None if term_cfg.clip is None else (float(term_cfg.clip[0]), float(term_cfg.clip[1])),
                        fn=fn,
                        noise_std=corridor_observations._term_noise_std(getattr(term_cfg, "noise_std", None)),
                        noise_std_range=corridor_observations._term_noise_std_range(getattr(term_cfg, "noise_std_range", None),
                                                                                    getattr(term_cfg, "noise_std", None), name),
                        noise_motion=corridor_observations._term_noise_motion(term_cfg, name)[0],
                        noise_motion_scale_range=corridor_observations._term_noise_motion(term_cfg, name)[1],
                        bias_pitch_range=corridor_observations._term_bias_pitch(term_cfg, name),
                        bias_range=corridor_observations._term_range(getattr(term_cfg, "bias_range", None), name, "bias_range", low_bound=None),
                    )
                )
            specs[group_name] = corridor_observations.GroupSpec(
                name=group_name,
                terms=tuple(group_terms),
                enable_noise=bool(group_cfg.enable_noise),
                history_length=int(group_cfg.history_length),
                concatenate=bool(group_cfg.concatenate),
            )
        return specs

    def clip_metrics_hook(self) -> clip_metrics_module.ClipMetrics | None:
        if getattr(self, "_clip_metrics_params", None) is None:
            return None
        if self._clip_metrics is None:
            self._clip_metrics = clip_metrics_module.ClipMetrics(self, self._clip_metrics_params)
        return self._clip_metrics

    def _virtual_library_built(self) -> None:
        """Let a subclass rebuild its tables once the library holds chains of motion pieces."""

    def _bind_chains(self, internal_state: Dict[str, Any]) -> None:
        """Bind every environment's chain of motion pieces to the frame table before a read."""
        if self.chain_cfg is not None:
            self.library.frames.bind(internal_state[chain_draw_module.INT_KEY], internal_state[chain_draw_module.FLOAT_KEY],
                                     internal_state.get(chain_draw_module.INDEX_KEY))

    def _unbind_chains(self) -> None:
        if self.chain_cfg is not None:
            self.library.frames.bound = None

    def _redraw_chains(self, internal_state: Dict[str, Any], done: jax.Array, key: jax.Array, budget: int | None,
                       first: bool = False, lazy: bool = False) -> Dict[str, Any]:
        if self.chain_cfg.bank and not self.is_evaluating:
            if first:
                internal_state = chain_draw_module.fill_bank(self.chain_tables, self.chain_cfg, jax.random.fold_in(key, 7), internal_state,
                                                             float(self.library.fps))
            internal_state = chain_draw_module.redraw_from_bank(self.chain_tables, self.chain_cfg, key, internal_state, done, float(self.library.fps))
            self._bind_chains(internal_state)
            return internal_state
        cum = None
        if self._chain_fail and not self.is_evaluating:
            cum = jax.lax.optimization_barrier(chain_draw_module.failure_member_cum(
                self.chain_tables, self.chain_cfg, jax.lax.optimization_barrier(internal_state[chain_draw_module.FAIL_KEY]), float(self.library.fps)))
        if cum is None:
            internal_state = chain_draw_module.redraw(self.chain_tables, self.chain_cfg, key, internal_state, done, float(self.library.fps), budget,
                                                      **({"lazy": True} if lazy else {}))
        else:
            internal_state = chain_draw_module.redraw(self.chain_tables, self.chain_cfg, key, internal_state, done, float(self.library.fps), budget,
                                                      member_cum_dyn=cum)
        self._bind_chains(internal_state)
        return internal_state

    def _build_library(self, body_names: Tuple[str, ...], body_ids: np.ndarray):
        if self.tracker.frame_storage == "fk":
            clips = tuple(build_clip(spec, body_names[:1], self.dof_names, False, fk=fk_frames_module.root_fk) for spec in self.tracker.clips)
            return assemble_library(self.tracker, clips, self.tracker.clips, self.dt, frames_builder=self.fk_frames_builder(body_names, body_ids))
        return build_library(self.tracker, body_names, self.dof_names, self.dt, fk=self.reference_fk(body_names, body_ids))

    def _obstacle_sphere_skip_geoms(self, mj_model: mujoco.MjModel) -> Tuple[int, ...]:
        return ()

    def clip_has_obstacles(self) -> np.ndarray:
        if self.obstacles.count == 0:
            return np.zeros(self.library.num_clips, dtype=bool)
        return ~np.asarray(self.clip_no_obstacles(), dtype=bool)

    def clip_no_obstacles(self) -> np.ndarray:
        flags = getattr(self, "_clip_no_obstacles", None)
        if flags is not None:
            return np.asarray(flags, dtype=bool)
        wanted = {spec.label for spec in self.tracker.clips if spec.no_obstacles}
        names = tuple(self.library.clip_names)
        missing = wanted - set(names)
        if missing:
            raise ValueError(f"ClipSpec.no_obstacles on clips that are not library clips: {sorted(missing)}")
        return np.asarray([name in wanted for name in names], dtype=bool)

    def _failure_frames(self, internal_state: Dict[str, Any]) -> jax.Array:
        return internal_state[command_module.TIME_KEY]

    def _extra_reward_term(self, name: str, term: Any) -> RewardTerm | None:
        return None

    def _extra_termination_term(self, name: str, term: Any) -> bool:
        return False

    def _place_noise_horizon(self) -> int:
        cfg = self.place_noise
        if cfg is not None and cfg.horizon_s is not None:
            return max(int(round(float(cfg.horizon_s) / float(self.dt))), 1)
        return int(self.max_episode_length)

    def _extra_observation_term(self, name: str, term_cfg: Any, params: Dict[str, Any]):
        return None

    def _extra_terminations(self, view: Any, internal_state: Dict[str, Any], data: Any) -> Dict[str, jax.Array]:
        return {}

    def extra_log_names(self) -> Tuple[str, ...]:
        return ()

    def _clip_cue_term(self, name: str, params: Dict[str, Any]):
        names = [str(n) for n in params["names"]]
        table = np.asarray(params["table"], dtype=np.float32)
        if table.ndim != 2 or table.shape[0] != len(names):
            raise ValueError(f"observation term {name!r}: table must be [len(names), D], got {table.shape} for {len(names)} names")
        library_to_id = clip_metrics_module.match_clip_ids(self.library.clip_names, [{"id": i, "name": n} for i, n in enumerate(names)])
        rows = jnp.asarray(table)
        return lambda view, internal_state: rows[clip_metrics_module.cue_ids(internal_state, library_to_id)]  # noqa: E731

    def _try_clock_term(self, params: Dict[str, Any]):
        unknown = set(params) - set(TRY_CLOCK_DEFAULTS)
        if unknown:
            raise ValueError(f"observation term {TRY_CLOCK_TERM!r}: unknown params {sorted(unknown)} (known: {sorted(TRY_CLOCK_DEFAULTS)})")
        values = {key: float(params.get(key, default)) for key, default in TRY_CLOCK_DEFAULTS.items()}
        if not (values["scale_s"] > 0.0 and values["period_s"] > 0.0):
            raise ValueError(f"observation term {TRY_CLOCK_TERM!r}: scale_s and period_s must be > 0, got {values}")
        if self.init_at_random_ep_len:
            raise ValueError(f"observation term {TRY_CLOCK_TERM!r} reads episode_length, which init_at_random_ep_len draws at random for the first try")
        dt = float(self.dt)
        return lambda view, internal_state: try_clock_value(internal_state["episode_length"], dt, **values)  # noqa: E731

    def clip_split_log_names(self) -> Tuple[str, ...]:
        tracker = getattr(self, "tracker", None)
        if tracker is None or tracker.clip_split != "failure":
            return ()
        return tuple(f"clip_split/weight_{name}" for name in self.library.clip_names)

    def _extra_metrics(self, view: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        return {}

    def ending_value_names(self) -> Tuple[str, ...]:
        return ENDING_VALUES + self._extra_ending_value_names()

    def _extra_ending_value_names(self) -> Tuple[str, ...]:
        return ()

    def ending_values(self, view: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        """Return the values that the terminations compare with their limits. Shape [N] each."""
        spec = self.terminations
        gz_ref = terms_module._projected_gravity_z(view.reference.ref_quat)
        gz_robot = terms_module._projected_gravity_z(view.robot_ref_quat)
        ee = jnp.asarray(spec.ee_index)
        signed = view.robot_body_pos[:, ee, -1] - view.body_pos_relative[:, ee, -1]
        worst = jnp.argmax(jnp.abs(signed), axis=-1)
        if spec.lane_window is None:
            path = rotations.norm(view.reference.ref_pos[:, :2] - view.robot_ref_pos[:, :2])
        else:
            time, clip = internal_state[command_module.TIME_KEY], internal_state[command_module.CLIP_KEY]
            path = terms_module.path_distance(view, self._ref_xy, time, jnp.asarray(self.library.clip_start)[clip],
                                              jnp.asarray(self.library.clip_end)[clip] - 1, spec.lane_window)
        heading = terms_module.wrap_to_pi(terms_module.lateral_heading(view.robot_ref_quat) - terms_module.lateral_heading(view.reference.ref_quat))
        values = {
            "height_m": view.robot_ref_pos[:, -1] - view.reference.ref_pos[:, -1],
            "tilt_robot_deg": jnp.degrees(jnp.arccos(jnp.clip(-gz_robot, -1.0, 1.0))),
            "tilt_human_deg": jnp.degrees(jnp.arccos(jnp.clip(-gz_ref, -1.0, 1.0))),
            "tilt_gz_diff": jnp.abs(gz_ref - gz_robot),
            "wrist_ankle_m": jnp.take_along_axis(signed, worst[:, None], axis=-1)[:, 0],
            "wrist_ankle_body": worst,
            "path_m": path,
            "heading_deg": jnp.degrees(heading),
            **self._extra_ending_values(view, internal_state),
        }
        return {name: values[name].astype(jnp.float32) for name in self.ending_value_names()}

    def _extra_ending_values(self, view: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        return {}

    def _reset_objects(self, mjx_model: mjx.Model, qpos: jax.Array, qvel: jax.Array, time: jax.Array, clip: jax.Array, key: jax.Array,
                       internal_state: Dict[str, Any]) -> Tuple[mjx.Model, jax.Array, jax.Array, Dict[str, Any]]:
        return mjx_model, qpos, qvel, internal_state

    def _pre_substep(self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any]) -> mjx.Data:
        return data

    def _pre_terminations(self, view: Any, internal_state: Dict[str, Any], data: mjx.Data) -> Tuple[Any, Dict[str, Any]]:
        return view, internal_state

    def _episode_end(self, internal_state: Dict[str, Any], done: jax.Array, terminated: jax.Array, truncated: jax.Array,
                     causes: Dict[str, jax.Array]) -> Dict[str, Any]:
        return internal_state

    def _tracked_episodes(self, internal_state: Dict[str, Any]) -> jax.Array | None:
        """Return which episodes count for the start sampler and the success rate, None = all."""
        return None

    def model_axes(self, mjx_model: mjx.Model) -> Any:
        return jax.tree_util.tree_map(lambda leaf, reference: 0 if jnp.ndim(leaf) == jnp.ndim(reference) + 1 else None, mjx_model, self.mjx_model)

    def _step_physics(self, mjx_model: mjx.Model, data: mjx.Data) -> mjx.Data:
        return jax.vmap(mjx.step, in_axes=(self.model_axes(mjx_model), 0))(mjx_model, data)

    def _forward_physics(self, mjx_model: mjx.Model, data: mjx.Data) -> mjx.Data:
        return jax.vmap(mjx.forward, in_axes=(self.model_axes(mjx_model), 0))(mjx_model, data)

    def _kinematics(self, mjx_model: mjx.Model, data: mjx.Data) -> mjx.Data:
        return jax.vmap(mjx.kinematics, in_axes=(self.model_axes(mjx_model), 0))(mjx_model, data)

    def _batch_data(self) -> mjx.Data:
        template = self.reference_data
        qpos = jnp.broadcast_to(template.qpos, (self.num_envs, *template.qpos.shape))
        return jax.vmap(lambda world_qpos: template.replace(qpos=world_qpos))(qpos)

    def reference_joint_pos(self, internal_state: Dict[str, Any]) -> jax.Array:
        return self.command_spec.library.frames.joint_pos[internal_state[command_module.TIME_KEY]]

    def pd_target(self, actions_after_delay: jax.Array, internal_state: Dict[str, Any]) -> jax.Array:
        from forget_me_not.utils.residual_to_reference import pd_target

        reference = self.reference_joint_pos(internal_state) if self.residual_to_reference else None
        return pd_target(actions_after_delay * self.action_scales, internal_state["default_dof_pos"], reference, self.residual_to_reference,
                         mask=getattr(self, "residual_mask", None), where=jnp.where)

    def torques(self, data: mjx.Data, actions_after_delay: jax.Array, internal_state: Dict[str, Any]) -> jax.Array:
        dof_pos = data.qpos[:, self.dof_qpos_addrs]
        dof_vel = data.qvel[:, self.dof_qvel_addrs]
        if getattr(self, "residual_to_reference", False):
            torques = internal_state["kp_scale"] * self.p_gains * (self.pd_target(actions_after_delay, internal_state) - dof_pos) - internal_state["kd_scale"] * self.d_gains * dof_vel
        else:
            scaled = actions_after_delay * self.action_scales
            torques = internal_state["kp_scale"] * self.p_gains * (scaled + internal_state["default_dof_pos"] - dof_pos) - internal_state["kd_scale"] * self.d_gains * dof_vel
        if self.clip_torques:
            torques = jnp.clip(torques, -self.torque_clip_limits(internal_state), self.torque_clip_limits(internal_state))
            torques = self.ankle_motor_clip(torques, data, internal_state)
        return torques

    def ankle_motor_clip(self, torques: jax.Array, data: mjx.Data, internal_state: Dict[str, Any]) -> jax.Array:
        if self.ankle_linkage is None:
            return torques
        return ankle_linkage_module.motor_clip(self.ankle_linkage, torques, data.qpos[:, self.dof_qpos_addrs], jnp,
                                               internal_state.get(randomization_module.TORQUE_LIMIT_SCALE_KEY))

    def pd_demand(self, data: mjx.Data, actions_after_delay: jax.Array, internal_state: Dict[str, Any]) -> jax.Array:
        """Return the PD torque before the torque clip."""
        dof_pos = data.qpos[:, self.dof_qpos_addrs]
        dof_vel = data.qvel[:, self.dof_qvel_addrs]
        if getattr(self, "residual_to_reference", False):
            target = self.pd_target(actions_after_delay, internal_state)
        else:
            target = actions_after_delay * self.action_scales + internal_state["default_dof_pos"]
        return internal_state["kp_scale"] * self.p_gains * (target - dof_pos) - internal_state["kd_scale"] * self.d_gains * dof_vel

    def torque_clip_limits(self, internal_state: Dict[str, Any]) -> jax.Array:
        if randomization_module.TORQUE_LIMIT_SCALE_KEY in internal_state:
            return self.torque_limits * internal_state[randomization_module.TORQUE_LIMIT_SCALE_KEY]
        return self.torque_limits

    def process_actions(self, action: jax.Array, internal_state: Dict[str, Any]) -> Tuple[jax.Array, Dict[str, Any]]:
        internal_state = dict(internal_state)
        internal_state["prev_actions"] = internal_state["actions"]
        internal_state["actions"] = action
        processed = jnp.clip(action, -self.action_clip_value, self.action_clip_value) if self.clip_actions else action
        if self.randomize_ctrl_delay:
            queue = jnp.concatenate([processed[:, None], internal_state["action_queue"][:, :-1]], axis=1)
            internal_state["action_queue"] = queue
            if getattr(self, "substep_delay_max", 0):
                delayed = self._substep_action(internal_state, self.decimation - 1)
            else:
                delayed = jnp.take_along_axis(queue, internal_state["action_delay_idx"][:, None, None], axis=1)[:, 0]
        else:
            delayed = processed
        return delayed, internal_state

    def _substep_action(self, internal_state: Dict[str, Any], substep: int) -> jax.Array:
        return randomization_module.substep_delayed(internal_state["action_queue"], internal_state[randomization_module.ACTION_DELAY_SUBSTEPS_KEY],
                                                    substep, self.decimation)

    def _root(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        quat_mj = data.qpos[:, self.root_quat_slice]
        base_quat = quat_mj[:, jnp.array([1, 2, 3, 0])]
        ang_body = data.qvel[:, self.root_ang_vel_slice]
        return data.qpos[:, self.root_pos_slice], base_quat, data.qvel[:, self.root_lin_vel_slice], corridor_observations.quat_rotate(base_quat, ang_body)

    def robot_ref_pose(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        """Return the position and quaternion (xyzw) of the robot's own torso."""
        return data.xpos[:, self.ref_model_id], data.xquat[:, self.ref_model_id][:, jnp.array([1, 2, 3, 0])]

    def odometer_target_shift(self, internal_state: Dict[str, Any]) -> jax.Array | None:
        return free_target_module.odometer_shift(getattr(self, "ft_cfg", None), internal_state)

    def _robot_planar_pose(self, data: mjx.Data) -> jax.Array:
        pos, quat = self.robot_ref_pose(data)
        return corridor_observations.planar_pose_wxyz(pos, quat[:, jnp.array([3, 0, 1, 2])])

    def view(self, data: mjx.Data, internal_state: Dict[str, Any], mjx_model: mjx.Model | None = None) -> terms_module.TrackingView:
        """Collect the robot state, the reference and the terrain boxes that the terms read."""
        box_pos, box_half = self.terrain_boxes(self.mjx_model if mjx_model is None else mjx_model)
        root_pos, root_quat, root_lin_vel, root_ang_vel = self._root(data)
        ids = self.tracked_model_ids
        body_lin_vel, body_ang_vel = terms_module.body_velocities(data, ids, self.tracked_root_ids)
        ref_lin_vel, ref_ang_vel = terms_module.body_velocities(data, jnp.asarray([self.ref_model_id]), jnp.asarray([self.ref_root_id]))
        ref_pos, ref_quat = self.robot_ref_pose(data)
        return terms_module.TrackingView(
            root_pos=root_pos,
            root_quat=root_quat,
            root_lin_vel=root_lin_vel,
            root_ang_vel=root_ang_vel,
            dof_pos=data.qpos[:, self.dof_qpos_addrs],
            dof_vel=data.qvel[:, self.dof_qvel_addrs],
            default_dof_pos=internal_state["default_dof_pos"],
            robot_ref_pos=ref_pos,
            robot_ref_quat=ref_quat,
            robot_ref_lin_vel=ref_lin_vel[:, 0],
            robot_ref_ang_vel=ref_ang_vel[:, 0],
            robot_body_pos=data.xpos[:, ids],
            robot_body_quat=data.xquat[:, ids][..., jnp.array([1, 2, 3, 0])],
            robot_body_lin_vel=body_lin_vel,
            robot_body_ang_vel=body_ang_vel,
            reference=command_module.reference(self.command_spec, internal_state[command_module.TIME_KEY]),
            body_pos_relative=internal_state[command_module.BODY_POS_RELATIVE_KEY],
            body_quat_relative=internal_state[command_module.BODY_QUAT_RELATIVE_KEY],
            actions=internal_state["actions"],
            prev_actions=internal_state["prev_actions"],
            motion_time=internal_state[command_module.TIME_KEY],
            clip_last=self.clip_last[internal_state[command_module.CLIP_KEY]],
            terrain_box_pos=box_pos,
            terrain_box_half=box_half,
            terrain_box_yaw=self.terrain_box_yaw(self.mjx_model if mjx_model is None else mjx_model),
            **self._self_contact_fields(data, internal_state),
            **self._touch_margins_fields(data, box_pos, box_half, mjx_model),
        )

    def _touch_margins_fields(self, data: mjx.Data, box_pos: jax.Array, box_half: jax.Array, mjx_model: mjx.Model | None) -> Dict[str, Any]:
        if not getattr(self, "touch_margins_on", False):
            return {}
        centres, halves = box_pos[:, 1:], box_half[:, 1:]
        box_yaw = self.terrain_box_yaw(self.mjx_model if mjx_model is None else mjx_model)
        yaw = None if (getattr(self, "po_room", None) is None or box_yaw is None) else box_yaw[:, 1:]
        margin = touch_margins_module.sphere_margins(obstacles_module.sphere_centres(data, self.spheres), jnp.asarray(self.spheres.radius), centres,
                                               halves, centres[..., 2] > -1.0, yaw)
        if getattr(self, "touch_margins_oaw", None) is None:
            return {"sphere_margin": margin}
        body_fade, joint_fade = touch_margins_module.oaw_fades(margin, self._oaw_order, self._oaw_bodies, self._oaw_body_sets, self._oaw_joint_sets,
                                                         float(self.touch_margins_oaw))
        return {"sphere_margin": margin, "oaw_body_fade": body_fade, "oaw_joint_fade": joint_fade}

    def _self_contact_fields(self, data: mjx.Data, internal_state: Dict[str, Any]) -> Dict[str, Any]:
        if self.self_spheres is None:
            return {"self_contact": None}
        if getattr(self, "_self_ref_slots", None) is None:
            return {"self_contact": self_collision_module.count(data, self.self_spheres)}
        pos, quat = command_module.reference_body_poses(self.command_spec, internal_state[command_module.TIME_KEY])
        if pos.shape[1] != len(self.robot_body_ids):
            raise ValueError(f"penalty_self_collision ref_exclude: the frame table has {pos.shape[1]} bodies, the robot {len(self.robot_body_ids)}")
        reference = self_collision_module.reference_pair_contacts(pos, quat, self._self_ref_slots, self.self_spheres,
                                                                  margin=getattr(self, "_self_ref_margin", 0.0))
        robot = self_collision_module.pair_contacts(data.xpos, data.xmat, self.self_spheres)
        return {"self_contact": jnp.sum((robot & ~reference).astype(jnp.float32), axis=-1),
                "self_contact_robot": jnp.sum(robot.astype(jnp.float32), axis=-1),
                "self_contact_ref": jnp.sum(reference.astype(jnp.float32), axis=-1)}

    def terrain_box_yaw(self, mjx_model: mjx.Model) -> jax.Array | None:
        if getattr(self, "po_room", None) is not None:
            quat = terrain_module._per_world(mjx_model.geom_quat, self.num_envs)[:, self.box_geom_ids]
            return 2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])
        return None

    def room_slot_yaw(self, view: terms_module.TrackingView) -> jax.Array | None:
        if getattr(self, "po_room", None) is None or view.terrain_box_yaw is None:
            return None
        return view.terrain_box_yaw[:, 1:]

    def terrain_boxes(self, mjx_model: mjx.Model) -> Tuple[jax.Array, jax.Array]:
        """Return (centres, half sizes) of the terrain boxes. Flat ground is one large floor box."""
        if len(self.box_geom_ids) == 0:
            pos = jnp.broadcast_to(jnp.array([0.0, 0.0, -PLANE_BOX_HALF[2]]), (self.num_envs, 1, 3))
            return pos, jnp.broadcast_to(jnp.asarray(PLANE_BOX_HALF), (self.num_envs, 1, 3))
        return terrain_module.read_box_model(mjx_model, self.box_geom_ids, self.num_envs)

    def raw_observation_terms(self, data: mjx.Data, internal_state: Dict[str, Any], mjx_model: mjx.Model | None = None) -> Dict[str, Dict[str, jax.Array]]:
        view = self.view(data, internal_state, mjx_model)
        if getattr(self, "ft_cfg", None) is not None:
            view = dataclasses.replace(view, target_shift=internal_state[free_target_module.OFFSET_KEY])
        raw = {name: {term.name: term.fn(view, internal_state) for term in group.terms} for name, group in self.observation_groups.items()}
        if getattr(self, "dq_mean_steps", 0):
            actor_terms = dict(raw[dq_mean_module.GROUP])
            actor_terms[dq_mean_module.TERM] = dq_mean_module.value(
                internal_state[dq_mean_module.KEY], self._dq_mean_q(view.dof_pos, internal_state), self.dq_mean_steps, self.dt)
            raw = {**raw, dq_mean_module.GROUP: actor_terms}
        return raw

    def _dq_mean_q(self, dof_pos: jax.Array, internal_state: Dict[str, Any]) -> jax.Array:
        """Return the joint angles that the encoders show, with their touchdown oscillation."""
        if getattr(self, "ring", None) is not None:
            return dof_pos + gear_ring_module.additive(internal_state, self.ring_legs, self.num_dof)[gear_ring_module.TERMS[0]]
        return dof_pos

    def observe(self, data: mjx.Data, internal_state: Dict[str, Any], key: jax.Array, mjx_model: mjx.Model | None = None) -> Dict[str, jax.Array]:
        if getattr(self, "_leg_kin_on", False):
            return self.observe_leg_kin(data, internal_state, key, mjx_model)[0]
        return self._observe_plain(data, internal_state, key, mjx_model)

    def _leg_kin_tables(self) -> leg_kin_module.LegKin:
        if getattr(self, "_leg_kin", None) is None:
            self._leg_kin = leg_kin_module.build(self.mj_model, self.dof_qpos_addrs, body=int(self.ref_model_id))
        return self._leg_kin

    def observe_leg_kin(self, data: mjx.Data, internal_state: Dict[str, Any], key: jax.Array,
                        mjx_model: mjx.Model | None = None) -> Tuple[Dict[str, jax.Array], jax.Array]:
        raw = self.raw_observation_terms(data, internal_state, mjx_model)
        groups = self._observe_plain(data, internal_state, key, mjx_model, raw)
        group = self.observation_groups[leg_kin_module.GROUP]
        cols = leg_kin_module.columns([(term.name, raw[group.name][term.name].shape[-1], term.scale) for term in group.terms if term.implemented])
        row, carried = leg_kin_module.fill(self._leg_kin_tables(), cols, groups[group.name], internal_state[leg_kin_module.STATE_KEY],
                                           internal_state["episode_length"] == 0, internal_state["default_dof_pos"], float(self.dt))
        out = {**groups, group.name: row}
        copies = getattr(self, "_leg_kin_copy", ())
        if copies:
            targets = {name: leg_kin_module.term_offset([(term.name, raw[name][term.name].shape[-1]) for term in self.observation_groups[name].terms if term.implemented])
                       for name in copies}
            out = leg_kin_module.copy_term(out, cols.term, targets)
        return out, carried

    def _observe_plain(self, data: mjx.Data, internal_state: Dict[str, Any], key: jax.Array, mjx_model: mjx.Model | None = None,
                       raw: Dict[str, Dict[str, jax.Array]] | None = None) -> Dict[str, jax.Array]:
        raw = self.raw_observation_terms(data, internal_state, mjx_model) if raw is None else raw
        keys = jax.random.split(key, len(self.observation_groups))
        draws = corridor_observations.noise_std_draws(self.observation_groups, raw, internal_state) if self.obs_noise_ranged else {}
        if getattr(self, "ring", None) is not None:
            ring_add = gear_ring_module.additive(internal_state, self.ring_legs, self.num_dof)
            if getattr(self, "dq_mean_steps", 0):
                # The mean joint speed already holds the encoder oscillation
                ring_add = {name: value for name, value in ring_add.items() if name != dq_mean_module.TERM}
            return {
                name: corridor_observations.assemble(group, raw[name], keys[index], self.clip_observations, draws.get(name),
                                                     additive=ring_add if name == gear_ring_module.GROUP else None)
                for index, (name, group) in enumerate(sorted(self.observation_groups.items()))
            }
        return {
            name: corridor_observations.assemble(group, raw[name], keys[index], self.clip_observations, draws.get(name))
            for index, (name, group) in enumerate(sorted(self.observation_groups.items()))
        }

    def rewards(self, view: terms_module.TrackingView) -> Tuple[jax.Array, Dict[str, jax.Array], Dict[str, jax.Array], jax.Array]:
        raw, scaled = {}, {}
        total = jnp.zeros((self.num_envs,))
        for term in self.reward_terms:
            raw[term.name] = term.fn(view, **term.params)
        for term in self.reward_terms:
            scaled[term.name] = raw[term.name] * term.weight * self.dt
            total = total + scaled[term.name]
        if self.only_positive_rewards:
            total = jnp.maximum(total, 0.0)
        non_finite = ~jnp.isfinite(total)
        total = jnp.nan_to_num(total, nan=0.0, posinf=0.0, neginf=0.0)
        if self.clip_rewards is not None:
            total = jnp.clip(total, -self.clip_rewards, self.clip_rewards)
        return total, raw, scaled, non_finite

    def check_terminations(self, view: terms_module.TrackingView, internal_state: Dict[str, Any], data: mjx.Data | None = None) -> Tuple[jax.Array, jax.Array, Dict[str, jax.Array]]:
        spec = self.terminations
        ref_pos_threshold = (zgate_module.threshold(self.zgate, internal_state, float(spec.ref_pos_threshold))
                             if getattr(self, "_zgate_on", False) else spec.ref_pos_threshold)
        zgate_v2 = getattr(self, "_zgate_on", False) and self.zgate.v2
        if zgate_v2:
            ref_pos_threshold = spec.ref_pos_threshold
        bad_pos, bad_ori, bad_body = terms_module.bad_tracking_z_only(view, jnp.asarray(spec.ee_index), ref_pos_threshold, spec.ref_ori_threshold, spec.body_pos_threshold,
                                                                         body_all_axes=spec.body_pos_all_axes)
        zgate_over = None
        if zgate_v2:
            bad_pos, zgate_over = zgate_module.ending_v2(self.zgate, internal_state, jnp.abs(view.reference.ref_pos[:, -1] - view.robot_ref_pos[:, -1]),
                                                         view.reference.root_pos[:, 2], float(spec.ref_pos_threshold), self._zgate_persist)
        time = internal_state[command_module.TIME_KEY]
        clip = internal_state[command_module.CLIP_KEY]
        clip_end = time >= jnp.asarray(self.library.clip_end)[clip] - 1
        timeout = internal_state["episode_length"] >= spec.max_episode_length
        false = jnp.zeros((self.num_envs,), dtype=bool)
        obstacle = false
        if spec.obstacle_contact and len(self.obstacle_geom_ids):
            centres, halves = view.terrain_box_pos[:, 1:], view.terrain_box_half[:, 1:]
            obstacle = obstacles_module.contact(data, self.spheres, centres, halves, centres[..., 2] > -1.0, yaw=self.room_slot_yaw(view))
        solid_touch = None
        if getattr(self, "solid_room", None) is not None:
            solid_touch = obstacle
            obstacle = solid_module.ending(obstacle, internal_state)
        lane_armed = None
        if spec.lane_max_distance is None:
            lane = false
        elif spec.lane_window is None:
            lane = (terms_module.target_lane_departure(view, spec.lane_max_distance) if spec.lane_to_target
                    else terms_module.lane_departure(view, spec.lane_max_distance))
            if spec.lane_excuse_far_start:
                lane, lane_armed = terms_module.lane_after_reach(lane, internal_state[far_starts_module.ARMED_KEY], far_starts_module.jump_pending(internal_state))
        else:
            lane = terms_module.path_departure(view, self._ref_xy, time, jnp.asarray(self.library.clip_start)[clip], jnp.asarray(self.library.clip_end)[clip] - 1,
                                               spec.lane_window, spec.lane_max_distance)
        yaw = terms_module.torso_yaw_departure(view, spec.yaw_max_angle) if spec.yaw_max_angle is not None else false
        if spec.lane_skip_obstacle_clips or spec.yaw_skip_obstacle_clips:
            has_obstacles = jnp.asarray(self.clip_has_obstacles())
            if spec.lane_skip_obstacle_clips:
                lane = terms_module.off_on_obstacle_clips(lane, clip, has_obstacles)
            if spec.yaw_skip_obstacle_clips:
                yaw = terms_module.off_on_obstacle_clips(yaw, clip, has_obstacles)
        stray = bad_body
        if not spec.body_pos_ends:
            bad_body = false
        reset = bad_pos | bad_ori | bad_body | obstacle | lane | yaw
        causes = {"bad_ref_pos": bad_pos, "bad_ref_ori": bad_ori, "bad_body_pos": bad_body, "obstacle": obstacle, "lane": lane, "yaw": yaw, "clip_end": clip_end, "timeout": timeout,
                  "stray": stray,
                  "success": clip_end}
        if solid_touch is not None:
            causes["solid_touch"] = solid_touch
        if zgate_over is not None:
            causes["zgate_over"] = zgate_over
        if lane_armed is not None:
            causes["lane_armed"] = lane_armed
        extra = self._extra_terminations(view, internal_state, data)
        if self.motor_thermal is not None:
            extra = {**extra, motor_thermal_module.TERM: motor_thermal_module.cut(self.motor_thermal, internal_state)}
        for name, value in extra.items():
            reset = reset | value
            causes[name] = value
        return reset, timeout | clip_end, causes

    def initial_internal_state(self, dr_key: jax.Array) -> Dict[str, Any]:
        """Return every key of internal_state. The rollout scan needs a fixed set of keys."""
        num_envs, num_bodies = self.num_envs, len(self.command_spec.tracked)
        state = {
            "actions": jnp.zeros((num_envs, self.dim_actions)),
            "prev_actions": jnp.zeros((num_envs, self.dim_actions)),
            "action_queue": jnp.zeros((num_envs, self.action_queue_length, self.num_dof)),
            "action_delay_idx": jnp.zeros((num_envs,), dtype=jnp.int32),
            **({randomization_module.ACTION_DELAY_SUBSTEPS_KEY: jnp.zeros((num_envs,), dtype=jnp.int32)} if self.substep_delay_max else {}),
            "torques": jnp.zeros((num_envs, self.num_dof)),
            "default_dof_pos": jnp.broadcast_to(self.default_dof_pos, (num_envs, self.num_dof)),
            "kp_scale": jnp.ones((num_envs, self.num_dof)),
            "kd_scale": jnp.ones((num_envs, self.num_dof)),
            **({randomization_module.TORQUE_LIMIT_SCALE_KEY: jnp.ones((num_envs, self.num_dof))}
               if self.randomization_spec.torque_limit_factor_range is not None else {}),
            "episode_length": jnp.zeros((num_envs,), dtype=jnp.int32),
            "average_episode_length": jnp.zeros(()),
            **command_module.command_state(
                time=jnp.zeros((num_envs,), dtype=jnp.int32),
                clip=jnp.zeros((num_envs,), dtype=jnp.int32),
                body_pos_relative=jnp.zeros((num_envs, num_bodies, 3)),
                body_quat_relative=jnp.zeros((num_envs, num_bodies, 4)).at[..., 3].set(1.0),
                failures=command_module.initial_sampler_state(self.command_spec),
            ),
            curriculum_module.DIFFICULTY_KEY: jnp.zeros((num_envs,)),
            curriculum_module.LEVELS_IN_A_ROW_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
            curriculum_module.SUCCESS_RATE_KEY: jnp.zeros(()),
            curriculum_module.FORWARD_SUCCESS_RATE_KEY: jnp.zeros(()),
            curriculum_module.PENALTY_SCALE_KEY: jnp.ones((num_envs,)),
            curriculum_module.PENALTY_LEVELS_IN_A_ROW_KEY: jnp.zeros((num_envs,), dtype=jnp.int32),
            **({curriculum_module.X_LEVEL_PASS_KEY: jnp.zeros(())} if self.curriculum_spec is not None else {}),
            **{f"{LOG_KEYS_PREFIX}{name}": jnp.zeros(()) for name in self.log_names()},
            **drift_module.initial_state(num_envs),
            **randomization_module.init_state(dr_key, num_envs),
            **{key: value for camera in self.cameras.values() for key, value in camera.initial_state(num_envs).items()},
        }
        if self.stand_draw is not None:
            state[command_module.SKIP_KEY] = jnp.full((num_envs,), jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
        if self._gyro_step_mean:
            state[GYRO_MEAN_KEY] = jnp.zeros((num_envs, 3))
        if getattr(self, "_leg_kin_on", False):
            state[leg_kin_module.STATE_KEY] = jnp.zeros((num_envs, leg_kin_module.state_width(self._leg_kin_tables())), jnp.float32)
        if self.gyro_bias is not None:
            state[gyro_bias_module.GYRO_BIAS_KEY] = gyro_bias_module.initial(num_envs)
        if getattr(self, "ring", None) is not None:
            state.update(gear_ring_module.initial_state(self.ring, num_envs, self.sim_dt))
        if getattr(self, "dq_mean_steps", 0):
            state.update(dq_mean_module.initial_state(self.dq_mean_steps, num_envs, self.num_dof))
        if getattr(self, "place_noise", None) is not None:
            state[place_noise_module.PLACE_KEY] = place_noise_module.initial(num_envs)
        if getattr(self, "solid_room", None) is not None:
            state.update(solid_module.initial_state(num_envs, self._solid_rearm))
        if getattr(self, "far_start", None) is not None:
            state.update(far_starts_module.initial_state(num_envs))
            if getattr(getattr(self, "terminations", None), "lane_excuse_far_start", False):
                state[far_starts_module.ARMED_KEY] = far_starts_module.lane_armed_at_reset(state[far_starts_module.GAP_KEY])
        if getattr(self, "_zgate_on", False):
            state.update(zgate_module.initial_state(self.zgate, float(self.terminations.ref_pos_threshold), num_envs))
        if getattr(self, "_failstart_on", False):
            bins = chain_draw_module.index_bins(self.chain_cfg, float(self.library.fps)) if self.chain_cfg.row_index_frames else 0
            state.update(failstart_module.initial_state(self.failstart, num_envs, int(self.chain_cfg.max_pieces), len(self.obstacle_geom_ids), bins))
        if self.motor_thermal is not None:
            state.update(motor_thermal_module.initial_state(self.motor_thermal, num_envs))
        if self.smooth is not None:
            state.update(smooth_module.initial_state(num_envs))
        if self.torque_near_limit is not None:
            state.update(torque_near_limit_module.initial_state(num_envs, self.torque_near_limit))
        if self._csched:
            state.update(contact_schedule_module.initial_state(num_envs))
        if self._cswitch:
            state.update(contact_switch_module.initial_state(num_envs, self._cswitch_window))
        if self.obs_noise_ranged:
            state[corridor_observations.NOISE_EPISODE_KEY] = jnp.zeros((num_envs, 2), dtype=jnp.uint32)
        if self.near_table is not None:
            state.update(lt_near_module.initial_state(num_envs, len(self.obstacle_geom_ids)))
        if self.chain_cfg is not None:
            state.update(chain_draw_module.initial_state(num_envs, self.chain_cfg, float(self.library.fps)))
            if self._chain_fail:
                state[chain_draw_module.FAIL_KEY] = chain_draw_module.failure_initial(self.chain_tables)
                state[chain_draw_module.CLIPS_KEY] = jnp.zeros((num_envs, int(self.chain_cfg.max_pieces)), jnp.int32)
        if self.po_cfg is not None:
            po_width = len(self.obstacle_geom_ids) if self.po_room is None else int(self.po_room.objects)
            state.update(path_obstacles_module.initial_state(num_envs, po_width))
            if self.po_room is not None:
                state.update(dense_room_module.initial_state(num_envs, len(self.obstacle_geom_ids), int(self.po_room.objects)))
                if self.po_cfg.seen_first is not None:
                    state.update(dense_room_module.fair_initial_state(num_envs, int(self.po_room.objects), self.po_cfg.seen_first.long_label))
                if self.po_room.extra:
                    state.update(dense_room_module.family_initial_state())
            if self.is_evaluating:
                state.update({f"{EVAL_KEYS_PREFIX}po/{name}": jnp.zeros((num_envs,), jnp.float32) for name in path_obstacles_module.EVAL_NAMES})
        if self.dt_cfg is not None:
            state.update(detour_target_module.initial_state(num_envs, len(self.obstacle_geom_ids)))
        if self.ft_cfg is not None:
            state.update(free_target_module.initial_state(num_envs, int(self._ft_legs.shape[0]), self.ft_cfg.target.rebase_to_robot))
        if self.rj_spec is not None:
            state.update(rejoin_module.initial_state(num_envs, len(self.obstacle_geom_ids)))
        if getattr(self, "stall_spec", None) is not None:
            state.update(barrier_module.initial_state(num_envs))
        if self.tracker.clip_split == "failure":
            state[command_module.CLIP_HAZARD_KEY] = command_module.initial_clip_hazard(self.library.num_clips)
        hook = self.clip_metrics_hook()
        if hook is not None:
            state.update(hook.initial_state(num_envs, self.num_dof))
            if self.is_evaluating:
                state.update(hook.eval_state(num_envs))
        if self.battery in SPLIT_UNSEEN_MODES:
            state[CONTACT_END_KEY] = jnp.full((num_envs, self.obstacles.slots), -1, dtype=jnp.int32)
        if self.battery in ("freeze_return", "unseen_return", "peek_return"):
            prefix = FROZEN_FRAME_PREFIX if self.battery == "freeze_return" else UNSEEN_FRAME_PREFIX
            state.update({f"{prefix}{camera.frame_key}": jnp.full((num_envs, *camera.frame_shape), jnp.inf, dtype=jnp.float32) for camera in self.cameras.values()})
        if self.is_evaluating:
            state.update({f"{EVAL_KEYS_PREFIX}{name}": jnp.zeros((num_envs,)) for name in self.log_names()
                          if name.startswith(("motion/", "self_contact_"))})
            state.update({f"{EVAL_KEYS_PREFIX}cause/{name}": jnp.zeros((num_envs,), dtype=bool) for name in self.eval_causes})
            state[f"{EVAL_KEYS_PREFIX}tracked_time"] = jnp.zeros((num_envs,), dtype=jnp.int32)
            state[f"{EVAL_KEYS_PREFIX}tracked_clip"] = jnp.zeros((num_envs,), dtype=jnp.int32)
            state.update({f"{EVAL_KEYS_PREFIX}ending/{name}": jnp.zeros((num_envs,), dtype=jnp.float32) for name in self.ending_value_names()})
            state[f"{EVAL_KEYS_PREFIX}{OBSTACLE_TOUCHED}"] = jnp.zeros((num_envs, max(len(self.obstacle_geom_ids), 1)), dtype=bool)
            state.update({f"{EVAL_KEYS_PREFIX}turnaround/{name}": jnp.zeros((num_envs,)) for name in TURNAROUND_JUMPS})
            if self.battery == "peek_return":
                state[f"{EVAL_KEYS_PREFIX}peek/pillar_in_view"] = jnp.zeros((num_envs,), dtype=bool)
                state[f"{EVAL_KEYS_PREFIX}peek/returning"] = jnp.zeros((num_envs,), dtype=bool)
                state[f"{EVAL_KEYS_PREFIX}peek/pillar_behind"] = jnp.zeros((num_envs,), dtype=bool)
                state[f"{EVAL_KEYS_PREFIX}peek/extra_tilt_deg"] = jnp.zeros((num_envs,))
                state[f"{EVAL_KEYS_PREFIX}peek/yaw_off_deg"] = jnp.zeros((num_envs,))
                state[f"{EVAL_KEYS_PREFIX}peek/pillar_ahead"] = jnp.zeros((num_envs, self.obstacles.slots), dtype=bool)
                state[f"{EVAL_KEYS_PREFIX}peek/pillar_seen"] = jnp.zeros((num_envs, self.obstacles.slots), dtype=bool)
                state[f"{EVAL_KEYS_PREFIX}peek/pillar_behind_m"] = jnp.zeros((num_envs, self.obstacles.slots))
            state[f"{EVAL_KEYS_PREFIX}turnaround/triggered"] = jnp.zeros((num_envs,), dtype=bool)
            state[f"{EVAL_KEYS_PREFIX}episode_length"] = jnp.zeros((num_envs,), dtype=jnp.int32)
        return state

    def log_names(self) -> Tuple[str, ...]:
        return (
            "motion/error_ref_pos", "motion/error_ref_rot", "motion/error_ref_lin_vel", "motion/error_ref_ang_vel",
            "motion/error_body_pos", "motion/error_body_pos_global", "motion/error_body_rot", "motion/error_body_lin_vel",
            "motion/error_body_ang_vel", "motion/error_joint_pos", "motion/error_joint_vel", *drift_module.STEP_METRICS,
            *(f"termination/{name}" for name in self.termination_causes), "termination/clip_end", "termination/timeout",
            *drift_module.LOG_NAMES,
            *(detour_target_module.LOG_NAMES if getattr(self, "dt_cfg", None) is not None else ()),
            *free_target_module.log_names(getattr(self, "ft_cfg", None)),
            *(rejoin_module.LOG_NAMES if getattr(self, "rj_spec", None) is not None else ()),
            *(f"{name}_active" for name in {**getattr(self, "_barrier_params", {}), **getattr(self, "_field_params", {}),
                                            **getattr(self, "_stall_params", {})}),
            *self.extra_log_names(),
            *self.clip_split_log_names(),
            *(("self_contact_share", "self_contact_pairs", *(f"self_contact_{kind}" for kind in self_collision_module.CLASS_NAMES))
              if getattr(self, "self_spheres", None) is not None else ()),
            *(("self_contact_robot_share", "self_contact_ref_share") if getattr(self, "_self_ref_slots", None) is not None else ()),
            *(("stray_share",) if not self.terminations.body_pos_ends else ()),
            *(PHYS_LOG_NAMES if getattr(self, "phys_log", False) else ()),
            *(solid_module.LOG_NAMES if getattr(self, "solid_room", None) is not None else ()),
            *(failstart_module.LOG_NAMES if getattr(self, "_failstart_on", False) else ()),
            *(zgate_module.LOG_NAMES if getattr(self, "_zgate_on", False) else ()),
            *(zgate_module.LOG_NAMES_V2 if getattr(self, "_zgate_on", False) and self.zgate.v2 else ()),
            *(CROUCH_LOG_NAMES if getattr(self, "crouch_log_index", None) is not None else ()),
            *(RING_LOG_NAMES if getattr(self, "ring", None) is not None else ()),
        )

    def _phys_log(self, data: mjx.Data, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        impl, p = data._impl, LOG_KEYS_PREFIX
        nacon = jnp.reshape(impl.nacon, (-1,))[0].astype(jnp.float32) / float(self.naconmax)
        ncollision = jnp.reshape(impl.ncollision, (-1,))[0].astype(jnp.float32) / float(self.naconmax)
        nefc = jnp.max(jnp.reshape(impl.nefc, (-1,))).astype(jnp.float32) / float(self.njmax)
        overflow = jnp.reshape(impl.overflow, (-1,)).astype(jnp.int32)
        bits = jax.lax.reduce(overflow, np.int32(0), jax.lax.bitwise_or, (0,))
        return {f"{p}phys_nacon_frac": nacon, f"{p}phys_nacon_peak": jnp.maximum(internal_state[f"{p}phys_nacon_peak"], nacon),
                f"{p}phys_ncollision_peak": jnp.maximum(internal_state[f"{p}phys_ncollision_peak"], ncollision),
                f"{p}phys_nefc_max_frac": nefc, f"{p}phys_nefc_peak": jnp.maximum(internal_state[f"{p}phys_nefc_peak"], nefc),
                f"{p}phys_overflow_share": jnp.mean((overflow != 0).astype(jnp.float32)), f"{p}phys_overflow_bits": bits.astype(jnp.float32)}

    def _camera_poses(self, data: mjx.Data) -> mjx.Data:
        if not len(self._cam_ids):
            return data
        body = jnp.asarray(self._cam_body)
        xmat = data.xmat[:, body].reshape(self.num_envs, len(self._cam_ids), 3, 3)
        xpos = data.xpos[:, body]
        local_pos, local_mat = self._cam_local_pos, self._cam_local_mat
        cam_xpos = xpos + jnp.sum(xmat * local_pos[None, :, None, :], axis=-1)
        cam_xmat = jnp.stack([jnp.sum(xmat * local_mat[None, :, None, :, k], axis=-1) for k in range(3)], axis=-1)
        ids = jnp.asarray(self._cam_ids)
        return data.replace(cam_xpos=data.cam_xpos.at[:, ids].set(cam_xpos),
                            cam_xmat=data.cam_xmat.at[:, ids].set(cam_xmat.reshape(data.cam_xmat[:, ids].shape)))

    def _camera_data(self, data: mjx.Data, hide: jax.Array) -> mjx.Data:
        """Return data with the obstacles of the environments in hide [N] moved under the floor."""
        parked = jnp.broadcast_to(jnp.array([0.0, 0.0, obstacles_module.PARK_Z]), (self.num_envs, len(self.obstacle_geom_ids), 3))
        current = data.geom_xpos[:, jnp.asarray(self.obstacle_geom_ids)]
        return terrain_module.write_box_geom_xpos(data, self.obstacle_geom_ids, jnp.where(hide[:, None, None], parked, current))

    def _camera_data_slots(self, data: mjx.Data, hide: jax.Array) -> mjx.Data:
        """Return data with the obstacle slots in hide [N, slots] moved under the floor."""
        parked = jnp.broadcast_to(jnp.array([0.0, 0.0, obstacles_module.PARK_Z]), (self.num_envs, len(self.obstacle_geom_ids), 3))
        current = data.geom_xpos[:, jnp.asarray(self.obstacle_geom_ids)]
        return terrain_module.write_box_geom_xpos(data, self.obstacle_geom_ids, jnp.where(hide[..., None], parked, current))

    def _returning(self, internal_state: Dict[str, Any], offset: int = 0) -> jax.Array:
        clip = internal_state[command_module.CLIP_KEY]
        reversal = self.reversal_frames[clip]
        return (reversal >= 0) & (internal_state[command_module.TIME_KEY] + offset >= reversal)

    def finite_state(self, internal_state: Dict[str, Any]) -> Dict[str, Any]:
        frames = {camera.frame_key for camera in self.cameras.values()}
        # A depth image marks a hole with +inf, so +inf stays there
        holes = cameras_module.hole_keys(self.cameras)
        return {key: cameras_module.keep_holes(value) if key in holes
                else value if (key in frames or key.startswith((FROZEN_FRAME_PREFIX, UNSEEN_FRAME_PREFIX))) else _finite(value)
                for key, value in internal_state.items()}

    def _render_cameras(self, internal_state: Dict[str, Any], mjx_model: mjx.Model, data: mjx.Data, first: bool = False) -> Dict[str, Any]:
        internal_state = dict(internal_state)
        if self.obstacles.hide_from_camera_on_return and len(self.obstacle_geom_ids):
            data = self._camera_data(data, self._returning(internal_state))
        if self.battery in SPLIT_UNSEEN_MODES:
            passed = internal_state[command_module.TIME_KEY][:, None] > internal_state[CONTACT_END_KEY]
            hide = self._returning(internal_state)[:, None] & (~passed if self.battery == "unseen_ahead_return" else passed)
            drawn_slot = jnp.arange(self.obstacles.slots) < self.obstacles.count
            data = self._camera_data_slots(data, hide & drawn_slot[None, :])
        for camera in self.cameras.values():
            internal_state.update(camera.update(internal_state, mjx_model, data, first=first))
            if self.battery in ("unseen_return", "peek_return"):
                unseen = f"{UNSEEN_FRAME_PREFIX}{camera.frame_key}"
                parked = terrain_module.write_box_geom_xpos(data, self.obstacle_geom_ids, jnp.broadcast_to(
                    jnp.array([0.0, 0.0, obstacles_module.PARK_Z]), (self.num_envs, len(self.obstacle_geom_ids), 3)))
                if first:
                    internal_state[unseen] = camera.render(mjx_model, parked)
                else:
                    due = (internal_state[camera.step_key] % camera.spec.decimation) == 0
                    held = internal_state[unseen]
                    internal_state[unseen] = jax.lax.cond(due, lambda: camera.render(mjx_model, parked), lambda: held)
        return internal_state

    def _eval_clear_obstacles(self, key: jax.Array, clip: jax.Array, time: jax.Array, internal_state: Dict[str, Any]) -> Tuple[jax.Array, jax.Array, jax.Array]:
        if self.landmark_table is not None or self.battery in SPLIT_UNSEEN_MODES:
            raise ValueError("CommandSpec.eval_obstacle_redraws: not with landmark posts or a split-unseen battery")
        level = self.obstacle_level(internal_state)
        pos = jnp.asarray(self.library.frames.body_pos_w)[time]
        quat = jnp.asarray(self.library.frames.body_quat_w)[time]
        draws = []
        for k in range(int(self.command_spec.eval_obstacle_redraws)):
            sub = jax.random.fold_in(key, 1000 + k)
            level_key = None if level is None else jax.random.fold_in(sub, 1)
            centres, halves, _, _, drawn = obstacles_module.draw_with_index(self.obstacles, self.draw_tables, sub, clip, level=level, level_key=level_key)
            draws.append((centres, halves, drawn, obstacles_module.start_gap(self.spheres, pos, quat, centres, halves)))
        centres = jnp.stack([d[0] for d in draws])  # [R, N, slots, 3]
        halves = jnp.stack([d[1] for d in draws])
        drawn = jnp.stack([d[2] for d in draws])  # [R, N, slots]
        gaps = jnp.stack([d[3] for d in draws])  # [R, N]
        ok = gaps >= float(self.obstacles.start_clearance_m)
        # Take the first draw with enough clearance, else the draw with the largest gap
        pick = jnp.where(jnp.any(ok, axis=0), jnp.argmax(ok, axis=0), jnp.argmax(gaps, axis=0))
        take = lambda a: jnp.take_along_axis(a, pick.reshape((1, -1) + (1,) * (a.ndim - 2)), axis=0)[0]  # noqa: E731
        return take(centres), take(halves), take(drawn)

    def _reset(self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any], key: jax.Array) -> Tuple[mjx.Model, mjx.Data, Dict[str, Any]]:
        """Reset every environment. step() keeps the result only where the episode is done."""
        start_key, rsi_key = jax.random.split(key)
        internal_state = dict(internal_state)
        spec = self.randomization_spec
        dr_state = randomization_module.reset_state(internal_state)
        internal_state.update(dr_state)
        dr_key = dr_state[randomization_module.DR_KEY]
        episode = dr_state[randomization_module.EPISODE_INDEX_KEY]
        kp_scale, kd_scale = randomization_module.actuator_scales(spec, dr_key, episode)
        internal_state["kp_scale"], internal_state["kd_scale"] = kp_scale, kd_scale
        internal_state["action_delay_idx"] = randomization_module.action_delay_steps(spec, dr_key, episode)
        if self.substep_delay_max:
            internal_state[randomization_module.ACTION_DELAY_SUBSTEPS_KEY] = randomization_module.action_delay_substeps(
                spec, dr_key, episode, internal_state[curriculum_module.DIFFICULTY_KEY] if spec.substep_delay_level else None)
        if self.torque_near_limit is not None and self.torque_near_limit.windowed:
            internal_state.update(torque_near_limit_module.reset_state(self.torque_near_limit, self.num_envs))
        mjx_model, _ = randomization_module.apply_friction(spec, mjx_model, dr_key, episode)
        mjx_model, _ = randomization_module.apply_joint_friction(spec, mjx_model, dr_key, episode)
        if spec.randomizes_factors:
            mjx_model, factors = randomization_module.apply_factors(spec, mjx_model, self.mjx_model, dr_key, episode)
            if spec.torque_limit_factor_range is not None:
                internal_state[randomization_module.TORQUE_LIMIT_SCALE_KEY] = factors.torque_limit

        failures = internal_state[command_module.SAMPLER_KEY]
        if self.draw_tables is None and self.tracker.clip_split is not None and not self.is_evaluating:
            split_key, frame_key = jax.random.split(start_key)
            clip = command_module.split_clips(split_key, self.num_envs, self.library.num_clips, self.tracker.clip_split,
                                              internal_state.get(command_module.CLIP_HAZARD_KEY), self.tracker.clip_split_floor)
            time = command_module.sample_start_before(self.command_spec, frame_key, failures, clip, jnp.asarray(self.library.start_last)[clip],
                                                      self.is_evaluating)
        elif self.draw_tables is None:
            time, clip = command_module.sample_start(self.command_spec, start_key, failures, self.num_envs, self.is_evaluating)
            if getattr(self, "_failstart_on", False):
                fs_entry = internal_state[failstart_module.ENTRY_KEY]
                fs_time = jnp.asarray(self.library.clip_start)[clip] + internal_state[failstart_module.RING_REL][fs_entry]
                fs_root = self.library.frames.body_pos_w[fs_time, self.command_spec.root_body][:, None, :]
                fs_ok = failstart_module.clear(fs_root, internal_state[failstart_module.RING_CENTRE][fs_entry],
                                               internal_state[failstart_module.RING_HALF][fs_entry], internal_state[failstart_module.RING_YAW][fs_entry],
                                               float(self.failstart.clear_m), obstacles_module.box_distance)
                fs_active = internal_state[failstart_module.PICK_KEY] & fs_ok
                time = jnp.where(fs_active, fs_time, time).astype(time.dtype)
        elif self.is_evaluating and self.command_spec.eval_start_frames is not None and int(self.command_spec.eval_obstacle_redraws) > 0:
            time, clip = command_module.sample_start(self.command_spec, start_key, failures, self.num_envs, self.is_evaluating)
            centres, halves, drawn = self._eval_clear_obstacles(jax.random.split(start_key, 3)[1], clip, time, internal_state)
            if self._store_drawn:
                internal_state[DRAWN_KEY] = drawn.astype(jnp.int32)
        else:
            clip_key, obstacle_key, frame_key = jax.random.split(start_key, 3)
            if self.tracker.clip_split is not None and not self.is_evaluating:
                clip = command_module.split_clips(clip_key, self.num_envs, self.library.num_clips, self.tracker.clip_split,
                                                  internal_state.get(command_module.CLIP_HAZARD_KEY), self.tracker.clip_split_floor)
            else:
                clip = command_module.sample_clip(self.command_spec, clip_key, failures, self.num_envs, self.is_evaluating)
            level, level_key = self.obstacle_level(internal_state), None
            if level is not None:
                level_key = jax.random.fold_in(obstacle_key, 1)
            centres, halves, _, latest, drawn = obstacles_module.draw_with_index(self.obstacles, self.draw_tables, obstacle_key, clip, level=level, level_key=level_key)
            if self._store_drawn:
                internal_state[DRAWN_KEY] = drawn.astype(jnp.int32)
            if self.landmark_table is not None:
                share = self.obstacles.landmark_eval if (self.is_evaluating and self.obstacles.landmark_eval is not None) else self.obstacles.landmark_probability
                centres, halves, landmarks_on = obstacles_module.place_landmarks(self.obstacles, self.landmark_table, jax.random.fold_in(obstacle_key, 23), clip,
                                                                                  centres, halves, float(share))
                internal_state[LANDMARKS_ON_KEY] = landmarks_on
            time = command_module.sample_start_before(self.command_spec, frame_key, failures, clip, latest, self.is_evaluating)
            if self.obstacles.start_rule == "clearance":
                tries = jnp.stack([command_module.sample_start_before(self.command_spec, jax.random.fold_in(frame_key, 101 + k), failures, clip,
                                                                      jnp.asarray(self.library.start_last)[clip], self.is_evaluating)
                                   for k in range(int(self.obstacles.start_tries))])
                time, _ = obstacles_module.clear_start(self.obstacles, self.spheres, self.library.frames, tries, time, centres, halves)
            if self.battery in SPLIT_UNSEEN_MODES:
                internal_state[CONTACT_END_KEY] = jnp.where(drawn >= 0, self._contact_end_frames[jnp.maximum(drawn, 0)], -1).astype(jnp.int32)
        lt_boxes = None
        if self.lt_table is not None:
            lt_boxes = lt_module.draw(self.lt.landmarks, self.lt_table, jax.random.fold_in(start_key, 47), clip, len(self.obstacle_geom_ids))
        if self.near_table is not None:
            lt_boxes, internal_state = self._near_reset(internal_state, jax.random.fold_in(start_key, 53), clip, time)
        room_yaw = None
        if self.po_cfg is not None and self.po_room is not None:
            cfg = self.po_cfg
            end = jnp.minimum(time + int(self.max_episode_length), jnp.asarray(self.library.clip_end)[clip] - 1)
            samples = int(self.max_episode_length) // int(cfg.path_stride) + 2
            path_fn = lambda t0, t1: path_obstacles_module.window_path(self.library.frames, self.command_spec.root_body, t0, t1, int(cfg.path_stride), samples)  # noqa: E731
            budget = None if (self.is_evaluating or getattr(self, "_room_draw_all", False)) else self.po_room.draw_budget
            view = None
            if cfg.seen_first is not None:
                view = (self._view_camera, lambda fr: (self.library.frames.body_pos_w[fr, self._po_torso_body],
                                                       self.library.frames.body_quat_w[fr, self._po_torso_body]))
            room, room_drawn, room_overflow = dense_room_module.draw_worlds(cfg, self.po_room, jax.random.fold_in(start_key, 59), path_fn, time, end,
                                                                           internal_state.get(dense_room_module.MASK_KEY), float(self.library.fps),
                                                                           len(self.obstacle_geom_ids), budget, view)
            lt_boxes, room_yaw = (room["centres"], room["halves"]), room["yaw"]
            internal_state = dict(internal_state)
            internal_state.update(path_obstacles_module.reset_state({"approach": room["approach"], "in_path": room["in_path"]}))
            internal_state.update(dense_room_module.reset_state(room, room_drawn))
            if cfg.seen_first is not None:
                internal_state.update(dense_room_module.fair_reset_state(room))
            del room_overflow
        elif self.po_cfg is not None:
            cfg = self.po_cfg
            end = jnp.minimum(time + int(self.max_episode_length), jnp.asarray(self.library.clip_end)[clip] - 1)
            samples = int(self.max_episode_length) // int(cfg.path_stride) + 2
            xy, frame, valid = path_obstacles_module.window_path(self.library.frames, self.command_spec.root_body, time, end, int(cfg.path_stride), samples)
            drawn = path_obstacles_module.draw(cfg, jax.random.fold_in(start_key, 59), xy, frame, valid, float(self.library.fps), len(self.obstacle_geom_ids))
            lt_boxes = (drawn["centres"], drawn["halves"])
            internal_state = dict(internal_state)
            internal_state.update(path_obstacles_module.reset_state(drawn))
        if getattr(self, "_failstart_on", False):
            internal_state = dict(internal_state)
            if lt_boxes is not None:
                lt_boxes = (jnp.where(fs_active[:, None, None], internal_state[failstart_module.RING_CENTRE][fs_entry], lt_boxes[0]),
                            jnp.where(fs_active[:, None, None], internal_state[failstart_module.RING_HALF][fs_entry], lt_boxes[1]))
            if room_yaw is not None:
                room_yaw = jnp.where(fs_active[:, None], internal_state[failstart_module.RING_YAW][fs_entry], room_yaw)
            internal_state[failstart_module.ACTIVE_KEY] = fs_active
            internal_state[failstart_module.T0_KEY] = (time - jnp.asarray(self.library.clip_start)[clip]).astype(jnp.int32)
        start_ref = command_module.reference(self.command_spec, time)
        init = command_module.initial_state(self.command_spec, rsi_key, start_ref)
        if self.tracker.start_yaw_anchor:
            torso_pos, torso_quat = fk_frames_module.forward_kinematics(self.start_anchor_fk_model(), init.root_pos, init.root_quat, init.dof_pos)
            init, _ = command_module.anchor_start_yaw(init, start_ref.ref_quat, torso_pos[:, 0], torso_quat[:, 0])
        qpos = jnp.broadcast_to(self.qpos0, (self.num_envs, self.mj_model.nq))
        qpos = qpos.at[:, self.root_pos_slice].set(init.root_pos)
        qpos = qpos.at[:, self.root_quat_slice].set(init.root_quat[:, jnp.array([3, 0, 1, 2])])
        qpos = qpos.at[:, self.dof_qpos_addrs].set(init.dof_pos)
        qvel = jnp.zeros((self.num_envs, self.mj_model.nv))
        qvel = qvel.at[:, self.root_lin_vel_slice].set(init.root_lin_vel)
        # MuJoCo keeps the angular velocity of the root in the body frame
        qvel = qvel.at[:, self.root_ang_vel_slice].set(corridor_observations.quat_rotate_inverse(init.root_quat, init.root_ang_vel))
        qvel = qvel.at[:, self.dof_qvel_addrs].set(init.dof_vel)
        if self.draw_tables is not None:
            mjx_model = terrain_module.write_box_model(mjx_model, self.obstacle_geom_ids, centres, halves)
            data = terrain_module.write_box_geom_xpos(data, self.obstacle_geom_ids, centres)
        elif lt_boxes is not None:
            mjx_model = terrain_module.write_box_model(mjx_model, self.obstacle_geom_ids, lt_boxes[0], lt_boxes[1])
            data = terrain_module.write_box_geom_xpos(data, self.obstacle_geom_ids, lt_boxes[0])
            if room_yaw is not None:
                ids = self.obstacle_geom_ids
                mjx_model = mjx_model.tree_replace({"geom_quat": terrain_module._per_world(mjx_model.geom_quat, self.num_envs).at[:, ids].set(dense_room_module.yaw_quat_wxyz(room_yaw))})
                data = data.replace(geom_xmat=data.geom_xmat.at[:, ids].set(dense_room_module.yaw_matrix(room_yaw)))
        mjx_model, qpos, qvel, internal_state = self._reset_objects(mjx_model, qpos, qvel, time, clip, key, internal_state)
        if self.dt_cfg is not None:
            internal_state = dict(internal_state)
            internal_state.update(detour_target_module.initial_state(self.num_envs, len(self.obstacle_geom_ids)))
        if self.ft_cfg is not None:
            internal_state = dict(internal_state)
            internal_state.update(free_target_module.initial_state(self.num_envs, int(self._ft_legs.shape[0]), self.ft_cfg.target.rebase_to_robot))
        if self.rj_spec is not None:
            internal_state = dict(internal_state)
            internal_state.update(rejoin_module.initial_state(self.num_envs, len(self.obstacle_geom_ids)))
        if self.stall_spec is not None:
            internal_state = dict(internal_state)
            internal_state.update(barrier_module.initial_state(self.num_envs))
        data = self._kinematics(mjx_model, data.replace(qpos=qpos, qvel=qvel, ctrl=jnp.zeros((self.num_envs, self.mj_model.nu))))
        if self._gyro_step_mean:
            internal_state[GYRO_MEAN_KEY] = data.qvel[:, self.root_ang_vel_slice]
        if self._store_start_pose:
            internal_state[corridor_observations.START_POSE_KEY] = corridor_observations.start_pose(qpos[:, self.root_pos_slice], qpos[:, self.root_quat_slice])
        if self._store_own_step:
            internal_state[corridor_observations.ODO_PREV_POSE_KEY] = self._robot_planar_pose(data)

        internal_state.update(
            actions=jnp.zeros((self.num_envs, self.dim_actions)),
            prev_actions=jnp.zeros((self.num_envs, self.dim_actions)),
            action_queue=jnp.zeros((self.num_envs, self.action_queue_length, self.num_dof)),
            torques=jnp.zeros((self.num_envs, self.num_dof)),
            episode_length=jnp.zeros((self.num_envs,), dtype=jnp.int32),
            **{command_module.TIME_KEY: time, command_module.CLIP_KEY: clip},
        )
        if self.far_start is not None:
            far_frames, far_root = self.library.frames, self.command_spec.root_body
            far_shift, far_gap = far_starts_module.draw(self.far_start, jax.random.fold_in(start_key, far_starts_module.STREAM),
                                                   lambda frame: far_frames.body_pos_w[frame, far_root][..., :2], time,
                                                   jnp.asarray(self.library.clip_end)[clip] - 1, float(self.library.fps))
            internal_state.update(far_starts_module.reset_state(far_shift, far_gap))
            if getattr(self.terminations, "lane_excuse_far_start", False):
                internal_state[far_starts_module.ARMED_KEY] = far_starts_module.lane_armed_at_reset(far_gap)
        if self.stand_draw is not None:
            internal_state[command_module.SKIP_KEY] = command_module.draw_skip(self.library, jax.random.fold_in(start_key, 11), clip, self.stand_draw)
        if self.gyro_bias is not None:
            internal_state[gyro_bias_module.GYRO_BIAS_KEY] = gyro_bias_module.draw(self.gyro_bias, jax.random.fold_in(start_key, gyro_bias_module.STREAM), self.num_envs)
        if self.ring is not None:
            internal_state.update(gear_ring_module.reset_state(self.ring, self.num_envs, jax.random.fold_in(start_key, gear_ring_module.RESET_STREAM),
                                                            self.sim_dt))
        if self.dq_mean_steps:
            internal_state[dq_mean_module.KEY] = dq_mean_module.reset_state(
                self.dq_mean_steps, self._dq_mean_q(data.qpos[:, self.dof_qpos_addrs], internal_state),
                dq=data.qvel[:, self.dof_qvel_addrs], dt=self.dt)
        if self.place_noise is not None:
            internal_state[place_noise_module.PLACE_KEY] = place_noise_module.episode_keys(start_key, self.num_envs)
        if self.solid_room is not None:
            internal_state.update(solid_module.draw(self.solid_room, start_key, self.num_envs, self.is_evaluating, self._solid_rearm))
        if self.motor_thermal is not None:
            internal_state.update(motor_thermal_module.reset_draws(self.motor_thermal, self.num_envs, key, internal_state))
        if self.obs_noise_ranged:
            internal_state[corridor_observations.NOISE_EPISODE_KEY] = corridor_observations.noise_episode_keys(key, self.num_envs)
        return mjx_model, data, internal_state

    def _detour_target(self, view: terms_module.TrackingView, internal_state: Dict[str, Any]) -> Tuple[terms_module.TrackingView, Dict[str, Any]]:
        cfg = self.dt_cfg
        time = internal_state[command_module.TIME_KEY]
        clip = internal_state[command_module.CLIP_KEY]
        frames, lag = detour_target_module.window_frames(cfg, float(self.library.fps), time, jnp.asarray(self.library.clip_start)[clip],
                                                         self.clip_last[clip])
        path = self.library.frames.body_pos_w[frames, self.command_spec.root_body][..., :2]  # [N, M, 2]
        centres, halves = view.terrain_box_pos[:, 1:], view.terrain_box_half[:, 1:]
        candidates, side, active = detour_target_module.shifts(cfg, path, lag, centres[..., :2], halves[..., :2], centres[..., 2] > -1.0,
                                                               internal_state[detour_target_module.SIDE_KEY], internal_state[detour_target_module.ACTIVE_KEY])
        index, shift, scale = detour_target_module.pick(cfg, view.robot_ref_pos[:, :2], view.reference.ref_pos[:, :2], candidates)
        before = jnp.take_along_axis(internal_state[detour_target_module.OFFSET_KEY], index[:, None, None].repeat(2, axis=-1), axis=1)[:, 0] * scale[:, None]
        first = (internal_state["episode_length"] <= 1)[:, None]
        rate = jnp.where(first, 0.0, (shift - before) / float(self.dt))
        internal_state = dict(internal_state)
        internal_state.update({detour_target_module.SIDE_KEY: side, detour_target_module.ACTIVE_KEY: active,
                               detour_target_module.OFFSET_KEY: candidates})
        size = jnp.sqrt(jnp.sum(shift * shift, axis=-1))
        moving = size > 0.0
        internal_state[f"{LOG_KEYS_PREFIX}dt_shift_m"] = jnp.mean(size)
        internal_state[f"{LOG_KEYS_PREFIX}dt_active_share"] = jnp.mean(moving.astype(jnp.float32))
        internal_state[f"{LOG_KEYS_PREFIX}dt_other_share"] = jnp.sum((moving & (index == 1)).astype(jnp.float32)) / jnp.maximum(jnp.sum(moving.astype(jnp.float32)), 1.0)
        return dataclasses.replace(view, plane_shift=shift, plane_shift_rate=rate), internal_state

    def _free_target(self, view: terms_module.TrackingView, internal_state: Dict[str, Any]) -> Tuple[terms_module.TrackingView, Dict[str, Any]]:
        cfg = self.ft_cfg
        body_pos, body_quat = command_module.reference_body_poses(self.command_spec, internal_state[command_module.TIME_KEY])
        spheres = obstacles_module.reference_spheres_jnp(self.spheres, body_pos, body_quat).astype(jnp.float32)  # [N, S, 3]
        radius = jnp.asarray(self.spheres.radius, jnp.float32)
        centres, halves = view.terrain_box_pos[:, 1:], view.terrain_box_half[:, 1:]
        placed = centres[..., 2] > -1.0
        yaw = self.room_slot_yaw(view)
        rebase_args = {}
        if cfg.target.rebase_to_robot:
            far = getattr(self, "far_start", None) is not None
            rebase_args = {"robot_xy": view.root_pos[:, :2], "jumped": internal_state[far_starts_module.JUMP_KEY] > 0 if far else None}
        update, shift, rate, info = free_target_module.advance(cfg.target, internal_state, view.reference.root_pos[:, :2], spheres, radius,
                                                               self._ft_legs, centres, halves, placed, yaw, float(self.dt), **rebase_args)
        internal_state = dict(internal_state)
        internal_state.update(update)
        ref_margin = free_target_module.sphere_margins(spheres, radius, centres, halves, placed, yaw)
        target_margin = free_target_module.sphere_margins(spheres, radius, centres, halves, placed, yaw, shift)
        mask = None if cfg.mask_m is None else free_target_module.place_mask(target_margin, self._ft_sets, cfg.mask_m)
        for name, value in free_target_module.log_values(shift, rate, info, mask, ref_margin, target_margin, self._ft_legs).items():
            internal_state[f"{LOG_KEYS_PREFIX}{name}"] = value
        return dataclasses.replace(view, plane_shift=shift, plane_shift_rate=rate, plane_body_rate=rate, place_body_mask=mask), internal_state

    def _rejoin(self, view: terms_module.TrackingView, internal_state: Dict[str, Any]) -> Tuple[terms_module.TrackingView, Dict[str, Any]]:
        centres, halves = view.terrain_box_pos[:, 1:], view.terrain_box_half[:, 1:]
        count, far, new = rejoin_module.step(self.rj_spec, internal_state, view.reference.root_pos[:, :2], view.robot_ref_pos[:, :2],
                                             view.reference.ref_pos[:, :2], centres[..., :2], halves[..., :2], centres[..., 2] > -1.0,
                                             internal_state["episode_length"], float(self.dt),
                                             None if view.terrain_box_yaw is None else view.terrain_box_yaw[:, 1:])
        exits = jnp.sum((internal_state[rejoin_module.IN_KEY] & ~new[rejoin_module.IN_KEY]).astype(jnp.float32), axis=-1)
        internal_state = dict(internal_state)
        internal_state.update(new)
        internal_state[f"{LOG_KEYS_PREFIX}rj_exits"] = jnp.mean(exits)
        internal_state[f"{LOG_KEYS_PREFIX}rj_rejoins"] = jnp.mean(count)
        internal_state[f"{LOG_KEYS_PREFIX}rj_far_share"] = jnp.mean(far)
        return dataclasses.replace(view, rejoin_count=count, far_after=far), internal_state

    def _barrier_stall(self, view: terms_module.TrackingView, internal_state: Dict[str, Any], data: mjx.Data
                       ) -> Tuple[terms_module.TrackingView, Dict[str, Any]]:
        fields: Dict[str, Any] = {}
        if self.barrier_on:
            centres, halves = view.terrain_box_pos[:, 1:], view.terrain_box_half[:, 1:]
            placed, yaw, radius = centres[..., 2] > -1.0, self.room_slot_yaw(view), jnp.asarray(self.spheres.radius)
            gap, normal = barrier_module.nearest_normals(obstacles_module.sphere_centres(data, self.spheres), radius, centres, halves, placed, yaw)
            fields.update(obstacle_gap=gap, obstacle_normal_xy=normal)
        internal_state = dict(internal_state)
        if self.stall_spec is not None:
            internal_state.update(barrier_module.update(self.stall_spec, internal_state, view.root_lin_vel[:, :2], view.reference.root_lin_vel[:, :2],
                                                        float(self.dt)))
            fields.update(stall_robot_v=internal_state[barrier_module.ROBOT_V_KEY], stall_ref_v=internal_state[barrier_module.REF_V_KEY])
        view = dataclasses.replace(view, **fields)
        for name, params in self._barrier_params.items():
            excess = barrier_module.motion_obstacle_barrier(view, **params)
            internal_state[f"{LOG_KEYS_PREFIX}{name}_active"] = jnp.mean((excess > 0).astype(jnp.float32))
        for name, params in getattr(self, "_field_params", {}).items():
            pay = barrier_module.motion_obstacle_field(view, **params)
            internal_state[f"{LOG_KEYS_PREFIX}{name}_active"] = jnp.mean((pay != 0).astype(jnp.float32))
        for name in self._stall_params:
            params = barrier_module.stall_params(name, self._stall_params[name])
            internal_state[f"{LOG_KEYS_PREFIX}{name}_active"] = jnp.mean(barrier_module.motion_reference_stall(view, **params))
        return view, internal_state

    def _near_reset(self, internal_state: Dict[str, Any], key: jax.Array, clip: jax.Array, time: jax.Array) -> Tuple[Tuple[jax.Array, jax.Array], Dict[str, Any]]:
        cfg = self.lt_near
        rung = jnp.asarray(cfg.eval_rung, dtype=jnp.int32) if self.is_evaluating else internal_state[lt_near_module.LEVEL_KEY]
        count = cfg.eval_count if self.is_evaluating else cfg.count
        end = jnp.minimum(time + int(self.max_episode_length), jnp.asarray(self.library.clip_end)[clip] - 1)
        frames = self.library.frames
        centres, halves, approach = lt_near_module.draw(cfg, self._near_arrays, self.near_table.fps, key, clip, rung, time, end, count, self.spheres,
                                                        frames.body_pos_w[time], frames.body_quat_w[time], len(self.obstacle_geom_ids))
        internal_state = dict(internal_state)
        internal_state[lt_near_module.APPROACH_KEY] = approach
        internal_state[lt_near_module.CLEARANCE_KEY] = jnp.broadcast_to(cfg.clearance(rung.astype(jnp.float32)), (self.num_envs,))
        internal_state[lt_near_module.LEAST_KEY] = jnp.full((self.num_envs, len(self.obstacle_geom_ids)), lt_near_module.FAR_M)
        return (centres, halves), internal_state

    def _near_step(self, internal_state: Dict[str, Any], view: terms_module.TrackingView, data: mjx.Data, done: jax.Array, terminated: jax.Array,
                   obstacle: jax.Array) -> Dict[str, Any]:
        internal_state = dict(internal_state)
        gaps = lt_near_module.robot_gaps(data, self.spheres, view.terrain_box_pos[:, 1:], view.terrain_box_half[:, 1:])
        internal_state[lt_near_module.LEAST_KEY] = jnp.minimum(internal_state[lt_near_module.LEAST_KEY], gaps)
        if not self.is_evaluating:
            internal_state.update(lt_near_module.gate(self.lt_near, internal_state, done, internal_state["episode_length"], terminated & obstacle))
        return internal_state

    def obstacle_level(self, internal_state: Dict[str, Any]) -> jax.Array | None:
        """Return the probability that an obstacle slot is active in the next episode. Shape [N]."""
        if not self.obstacles.curriculum:
            return None
        if self.is_evaluating:
            return jnp.full((self.num_envs,), float(self.obstacles.eval_level))
        if self.obstacles.train_level is not None:
            return jnp.full((self.num_envs,), float(self.obstacles.train_level))
        return internal_state[curriculum_module.DIFFICULTY_KEY]

    def curriculum_update(self, internal_state: Dict[str, Any], done: jax.Array, terminated: jax.Array, truncated: jax.Array, clip_end: jax.Array,
                          obstacle: jax.Array | None = None) -> Dict[str, Any]:
        state = curriculum_module.corridor_from_internal_state(internal_state)
        success = truncated & clip_end
        updated = curriculum_module.corridor_pre_reset(
            self.curriculum_spec,
            state,
            done=done,
            episode_length=internal_state["episode_length"],
            truncated=~curriculum_failure(terminated, obstacle, self.obstacles.curriculum_demote),
            command_phase=jnp.where(success, 3, 0),
            started_backward=jnp.zeros_like(done),
            last_push_step=internal_state[randomization_module.PUSH_STEP_KEY],
        )
        internal_state = dict(internal_state)
        internal_state[curriculum_module.DIFFICULTY_KEY] = updated.difficulty
        internal_state[curriculum_module.LEVELS_IN_A_ROW_KEY] = updated.levels_in_a_row
        if curriculum_module.X_LEVEL_PASS_KEY in internal_state:
            completed = done & (internal_state["episode_length"] > 0)
            internal_state[curriculum_module.X_LEVEL_PASS_KEY] = curriculum_module.level_pass_share(
                completed, success, internal_state[curriculum_module.X_LEVEL_PASS_KEY])
        return internal_state

    def reference_body_state(self, ref: command_module.Reference) -> Tuple[jax.Array, jax.Array]:
        qpos = jnp.broadcast_to(self.qpos0, (self.num_envs, self.mj_model.nq))
        qpos = qpos.at[:, self.root_pos_slice].set(ref.root_pos)
        qpos = qpos.at[:, self.root_quat_slice].set(ref.root_quat[:, jnp.array([3, 0, 1, 2])])
        qpos = qpos.at[:, self.dof_qpos_addrs].set(ref.joint_pos)
        qvel = jnp.zeros((self.num_envs, self.mj_model.nv))
        qvel = qvel.at[:, self.root_lin_vel_slice].set(ref.root_lin_vel)
        qvel = qvel.at[:, self.root_ang_vel_slice].set(corridor_observations.quat_rotate_inverse(ref.root_quat, ref.root_ang_vel))
        qvel = qvel.at[:, self.dof_qvel_addrs].set(ref.joint_vel)
        return qpos, qvel

    def next_time(self, internal_state: Dict[str, Any]) -> jax.Array:
        """Return the reference frame index after the next command step. Shape [N]."""
        clip = internal_state[command_module.CLIP_KEY]
        skip = internal_state.get(command_module.SKIP_KEY) if self.stand_draw is not None else None
        return command_module.advance(internal_state[command_module.TIME_KEY], skip, self.reversal_frames[clip])

    def at_reversal(self, internal_state: Dict[str, Any]) -> jax.Array:
        clip = internal_state[command_module.CLIP_KEY]
        reversal = self.reversal_frames[clip]
        return (reversal >= 0) & (self.next_time(internal_state) == reversal) & (internal_state[command_module.TIME_KEY] < reversal)

    def turnaround(self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any], key: jax.Array) -> Tuple[mjx.Model, mjx.Data, Dict[str, Any]]:
        """Change the robot and the obstacles as configured when the reference turns back."""
        trigger = self.at_reversal(internal_state)
        time = self.next_time(internal_state)
        ref = command_module.reference(self.command_spec, jnp.where(trigger, time, internal_state[command_module.TIME_KEY]))
        qpos, qvel = data.qpos, data.qvel
        before_qpos, before_qvel = qpos, qvel
        if self.obstacles.reset_body_at_reversal:
            reset_qpos, reset_qvel = self.reference_body_state(ref)
            qpos = jnp.where(trigger[:, None], reset_qpos, qpos)
            qvel = jnp.where(trigger[:, None], reset_qvel, qvel)
            # Fill the action history with the action whose joint targets are the reference pose
            held = (ref.joint_pos - internal_state["default_dof_pos"]) / self.action_scales
            if getattr(self, "residual_to_reference", False):
                mask = getattr(self, "residual_mask", None)
                held = jnp.zeros_like(held) if mask is None else jnp.where(mask, 0.0, held)
            if self.clip_actions:
                held = jnp.clip(held, -self.action_clip_value, self.action_clip_value)
            internal_state = dict(internal_state)
            for name in ("actions", "prev_actions"):
                internal_state[name] = jnp.where(trigger[:, None], held, internal_state[name])
            internal_state["action_queue"] = jnp.where(trigger[:, None, None], held[:, None, :], internal_state["action_queue"])
        elif self.obstacles.recenter_at_reversal:
            # data.xpos is the torso pose from before the last substep, which is close enough here
            robot_xy = data.xpos[:, self.ref_model_id, :2]
            shift = jnp.where(trigger[:, None], ref.ref_pos[:, :2] - robot_xy, 0.0)
            qpos = qpos.at[:, self.root_pos_slice.start : self.root_pos_slice.start + 2].add(shift)
        if self.battery in ("pose_reset", "pose_reset_newobstacles"):
            reset_qpos, reset_qvel = self.reference_body_state(ref)
            qpos = jnp.where(trigger[:, None], reset_qpos, qpos)
            qvel = jnp.where(trigger[:, None], reset_qvel, qvel)
        if self.battery in ("newobstacles", "pose_reset_newobstacles"):
            clip = internal_state[command_module.CLIP_KEY]
            level = self.obstacle_level(internal_state)
            centres, halves, _, _ = obstacles_module.draw(
                self.obstacles, self.draw_tables, key, clip, level=level, level_key=None if level is None else jax.random.fold_in(key, 1)
            )
            old_pos, old_half = self.terrain_boxes(mjx_model)
            centres = jnp.where(trigger[:, None, None], centres, old_pos[:, 1:])
            halves = jnp.where(trigger[:, None, None], halves, old_half[:, 1:])
            mjx_model = terrain_module.write_box_model(mjx_model, self.obstacle_geom_ids, centres, halves)
            data = terrain_module.write_box_geom_xpos(data, self.obstacle_geom_ids, centres)
        if self.obstacles.recenter_at_reversal or self.obstacles.reset_body_at_reversal or self.battery in ("pose_reset", "pose_reset_newobstacles"):
            data = self._kinematics(mjx_model, data.replace(qpos=qpos, qvel=qvel))
        if self.obstacles.reset_body_at_reversal and self.cameras:
            # The kinematics pass does not move the cameras, so recompute their poses
            data = self._camera_poses(data)
            camera_data = self._camera_data(data, trigger) if self.obstacles.hide_from_camera_on_return and len(self.obstacle_geom_ids) else data
            internal_state = self._render_reset_worlds(internal_state, mjx_model, camera_data, trigger)
        if self.is_evaluating:
            internal_state = dict(internal_state)
            root = self.root_pos_slice.start
            quat_before = before_qpos[:, self.root_quat_slice][:, jnp.array([1, 2, 3, 0])]
            quat_after = qpos[:, self.root_quat_slice][:, jnp.array([1, 2, 3, 0])]
            jumps = {
                "shift_xy": jnp.linalg.norm(qpos[:, root : root + 2] - before_qpos[:, root : root + 2], axis=-1),
                "yaw": jnp.abs(terms_module.wrap_to_pi(terms_module.yaw_of(quat_after) - terms_module.yaw_of(quat_before))),
                "joint_max": jnp.max(jnp.abs(qpos[:, self.dof_qpos_addrs] - before_qpos[:, self.dof_qpos_addrs]), axis=-1),
                "joint_speed_max": jnp.max(jnp.abs(qvel[:, self.dof_qvel_addrs] - before_qvel[:, self.dof_qvel_addrs]), axis=-1),
                "root_speed": jnp.linalg.norm(qvel[:, self.root_lin_vel_slice] - before_qvel[:, self.root_lin_vel_slice], axis=-1),
            }
            for name, value in jumps.items():
                internal_state[f"{EVAL_KEYS_PREFIX}turnaround/{name}"] = jnp.where(trigger, value, 0.0)
            internal_state[f"{EVAL_KEYS_PREFIX}turnaround/triggered"] = trigger
        return mjx_model, data, internal_state

    def _render_reset_worlds(self, internal_state: Dict[str, Any], mjx_model: mjx.Model, data: mjx.Data, trigger: jax.Array) -> Dict[str, Any]:
        internal_state = dict(internal_state)
        count = self.num_envs if self.is_evaluating else min(64, self.num_envs)
        # Sort the triggered environments to the front, because only the first count are rendered
        order = jnp.argsort(jnp.where(trigger, 0, 1))[:count]
        valid = trigger[order]
        for camera in self.cameras.values():
            cam_id = camera.spec.cam_id
            geom_size = jnp.asarray(mjx_model.geom_size)
            geom_size = geom_size[order] if geom_size.ndim == 3 else geom_size[None]
            frames = camera.renderer.render(data.cam_xpos[order, cam_id], data.cam_xmat[order, cam_id], data.geom_xpos[order], data.geom_xmat[order], geom_size)
            held = internal_state[camera.frame_key]
            internal_state[camera.frame_key] = held.at[order].set(jnp.where(valid[:, None, None], frames, held[order]))
        return internal_state

    def battery_observation_state(self, internal_state: Dict[str, Any]) -> Dict[str, Any]:
        """Replace the camera frames on the way back as the memory test mode asks."""
        if self.battery not in ("blind_return", "freeze_return", "unseen_return"):
            return internal_state
        clip = internal_state[command_module.CLIP_KEY]
        returning = internal_state[command_module.TIME_KEY] >= self.reversal_frames[clip]
        view = dict(internal_state)
        for camera in self.cameras.values():
            frame = internal_state[camera.frame_key]
            if self.battery == "blind_return":
                replacement = jnp.full_like(frame, jnp.inf)
            elif self.battery == "unseen_return":
                replacement = internal_state[f"{UNSEEN_FRAME_PREFIX}{camera.frame_key}"]
            else:
                replacement = internal_state[f"{FROZEN_FRAME_PREFIX}{camera.frame_key}"]
            view[camera.frame_key] = jnp.where(returning[:, None, None], replacement, frame)
        return view

    def command_step(self, data: mjx.Data, internal_state: Dict[str, Any]) -> Dict[str, Any]:
        internal_state = dict(internal_state)
        time = self.next_time(internal_state)
        if getattr(self, "far_start", None) is not None:
            time, far_state = far_starts_module.jump(internal_state, time)
            internal_state.update(far_state)
        internal_state[command_module.TIME_KEY] = time
        root_pos, root_quat, _, _ = self._root(data)
        ref_pos, ref_quat = self.robot_ref_pose(data)
        body_pos_relative, body_quat_relative = command_module.relative_poses(
            command_module.reference(self.command_spec, time), ref_pos, ref_quat, root_pos, root_quat, internal_state["episode_length"]
        )
        internal_state[command_module.BODY_POS_RELATIVE_KEY] = body_pos_relative
        internal_state[command_module.BODY_QUAT_RELATIVE_KEY] = body_quat_relative
        return internal_state

    def reset(self, key: jax.Array, difficulty: jax.Array | None = None) -> State:
        key, dr_key, reset_key, ep_len_key, observation_key = jax.random.split(key, 5)
        internal_state = self.initial_internal_state(dr_key)
        if difficulty is not None:
            internal_state[curriculum_module.DIFFICULTY_KEY] = jnp.asarray(difficulty, dtype=jnp.float32).reshape(self.num_envs)
        mjx_model, _ = randomization_module.apply_startup(self.randomization_spec, self.mjx_model, internal_state[randomization_module.DR_KEY])
        data = self._batch_data()
        if self.chain_cfg is not None:
            internal_state = self._redraw_chains(internal_state, jnp.ones((self.num_envs,), bool), jax.random.fold_in(reset_key, 61), None, first=True)
        self._room_draw_all = True
        try:
            mjx_model, data, internal_state = self._reset(mjx_model, data, internal_state, reset_key)
        finally:
            self._room_draw_all = False
        data = self._forward_physics(mjx_model, data)
        internal_state = self.command_step(data, internal_state)
        internal_state = self._render_cameras(internal_state, mjx_model, data, first=True)
        internal_state = self.finite_state(internal_state)
        if getattr(self, "_leg_kin_on", False):
            observation, internal_state[leg_kin_module.STATE_KEY] = self.observe_leg_kin(data, internal_state, observation_key, mjx_model)
        else:
            observation = self.observe(data, internal_state, observation_key, mjx_model)
        if self.init_at_random_ep_len and not self.is_evaluating:
            internal_state["episode_length"] = jax.random.randint(ep_len_key, (self.num_envs,), 0, self.max_episode_length, dtype=jnp.int32)
        episode_store = {name: jnp.zeros((self.num_envs,)) for name in self.episode_sum_names}
        self._unbind_chains()
        return State(
            mjx_model=mjx_model,
            data=data,
            observation=observation,
            actual_next_observation=observation,
            reward=jnp.zeros((self.num_envs,)),
            terminated=jnp.zeros((self.num_envs,), dtype=bool),
            truncated=jnp.zeros((self.num_envs,), dtype=bool),
            info={**self.episode_info(episode_store), **self.end_cause_info(),
                  **(touch_margins_module.zero_info(self.num_envs) if getattr(self, "touch_margins_on", False) else {})},
            episode_store=episode_store,
            internal_state=internal_state,
            key=key,
        )

    def episode_info(self, episode_sums: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
        return {name: total / self.max_episode_length_s for name, total in episode_sums.items()}

    def end_cause_info(self, causes: Dict[str, jax.Array] | None = None, terminated: jax.Array | None = None,
                       truncated: jax.Array | None = None, internal_state: Dict[str, Any] | None = None) -> Dict[str, jax.Array]:
        cells = end_cause_cells(self.termination_causes)
        if causes is None:
            return {key: jnp.zeros((self.num_envs,), dtype=jnp.float32) for key, _, _ in cells}
        time = internal_state[command_module.TIME_KEY]
        clip = internal_state[command_module.CLIP_KEY]
        reversal = jnp.asarray(np.asarray(self.library.clip_reversal))[clip]
        stand_frames = self.library.clip_stand
        stand = jnp.asarray(np.zeros_like(np.asarray(self.library.clip_reversal)) if stand_frames is None else np.asarray(stand_frames))[clip]
        leg = jnp.where(reversal < 0, 0, jnp.where(time >= reversal, 2, jnp.where(time >= reversal - stand, 1, 0)))
        names = (*self.termination_causes, "timeout", "nonfinite", "home")
        code = jnp.where(truncated, jnp.where(causes.get("success", causes["clip_end"]), names.index("home"), names.index("timeout")), names.index("nonfinite"))
        for index in reversed(range(len(self.termination_causes))):
            code = jnp.where(terminated & causes[self.termination_causes[index]], index, code)
        done = terminated | truncated
        out = {}
        for key, name, leg_name in cells:
            hit = done & (code == names.index(name))
            if leg_name != "home":
                hit = hit & (leg == END_CAUSE_LEGS.index(leg_name))
            out[key] = hit.astype(jnp.float32)
        return out

    def log_terms(self, state: State) -> Dict[str, jax.Array]:
        internal = state.internal_state
        out = {name: internal[f"{LOG_KEYS_PREFIX}{name}"] for name in self.log_names()}
        out["average_episode_length"] = internal["average_episode_length"]
        out["tracker_success_rate"] = internal[curriculum_module.SUCCESS_RATE_KEY]
        out["tracker_level"] = jnp.mean(internal[curriculum_module.DIFFICULTY_KEY])
        if getattr(self, "motor_thermal", None) is not None:
            out.update(motor_thermal_module.log_terms(internal))
        if getattr(self, "smooth", None) is not None:
            out.update(smooth_module.log_terms(internal))
        if getattr(self, "torque_near_limit", None) is not None:
            out.update(torque_near_limit_module.log_terms(internal))
        if getattr(self, "substep_delay_max", 0) and randomization_module.ACTION_DELAY_SUBSTEPS_KEY in internal:
            out["delay_substeps_mean"] = jnp.mean(internal[randomization_module.ACTION_DELAY_SUBSTEPS_KEY].astype(jnp.float32))
        if curriculum_module.X_LEVEL_PASS_KEY in internal:
            out["x_level_success_rate"] = internal[curriculum_module.X_LEVEL_PASS_KEY]
        if len(self.obstacle_geom_ids):
            pos, _ = self.terrain_boxes(state.mjx_model)
            out["tracker_obstacles_active"] = jnp.mean(jnp.sum((pos[:, 1:, 2] > -1.0).astype(jnp.float32), axis=1))
        if getattr(self, "near_table", None) is not None:
            out.update(lt_near_module.log_terms(self.lt_near, internal))
        if getattr(self, "chain_cfg", None) is not None:
            out.update(chain_draw_module.log_values(internal))
            if getattr(self, "_chain_fail", False) and chain_draw_module.FAIL_KEY in internal:
                out.update(chain_draw_module.failure_log(self.chain_tables, self.chain_cfg, internal[chain_draw_module.FAIL_KEY]))
        if getattr(self, "po_cfg", None) is not None:
            out.update(path_obstacles_module.log_values(internal))
        if getattr(self, "po_room", None) is not None:
            out.update(dense_room_module.log_values(internal))
            if self.po_cfg.seen_first is not None:
                out.update(dense_room_module.fair_log_values(internal))
            if self.po_room.extra:
                out.update(dense_room_module.family_log_values(internal))
        if getattr(self, "far_start", None) is not None:
            out.update(far_starts_module.log_values(internal))
            if far_starts_module.ARMED_KEY in internal:
                out.update(far_starts_module.lane_log_values(internal))
        if self.clip_actions:
            clipped = jnp.clip(internal["actions"], -self.action_clip_value, self.action_clip_value)
            out["action_clip_frac"] = jnp.mean((jnp.abs(clipped) == self.action_clip_value).astype(jnp.float32))
        hook = self.clip_metrics_hook()
        if hook is not None:
            out.update(hook.log_terms(internal))
        if self.randomization_spec.randomizes_factors:
            out.update(randomization_module.draw_range_logs(self.randomization_spec, state.mjx_model, self.mjx_model, internal))
            out.update(self._camera_draw_logs(internal))
        return out

    CAMERA_DRAW_FIELDS = ("offset", "k", "correlated", "hole", "blob", "shadow", "fly", "latency", "drop", "robot_hole", "edge_blur", "range_bias")

    def _camera_draw_logs(self, internal: Dict[str, Any]) -> Dict[str, jax.Array]:
        out = {}
        for sensor, camera in self.cameras.items():
            noise = getattr(camera, "noise", None)
            if noise is None:
                continue
            tag = "cam" if len(self.cameras) == 1 else f"cam_{sensor}"
            rotation = internal.get(noise.prefix + "rotation")
            if rotation is not None and rotation.shape[-2:] == (3, 3):
                trace = rotation[..., 0, 0] + rotation[..., 1, 1] + rotation[..., 2, 2]
                angle = jnp.degrees(jnp.arccos(jnp.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
                out[f"dr_{tag}_tilt_deg_max"] = jnp.max(angle)
            for field in self.CAMERA_DRAW_FIELDS:
                value = internal.get(noise.prefix + field)
                if value is None or not jnp.issubdtype(value.dtype, jnp.floating) and not jnp.issubdtype(value.dtype, jnp.integer):
                    continue
                value = value.astype(jnp.float32)
                if field == "range_bias" and value.ndim >= 2:
                    value = value[:, 0]
                out[f"dr_{tag}_{field}_min"] = jnp.min(value)
                out[f"dr_{tag}_{field}_max"] = jnp.max(value)
            occluder = internal.get(noise.prefix + "occluder")  # [N, strands, columns]
            if occluder is not None and occluder.ndim == 3:
                # Column 0 is below 1 in an episode with occluders, column 1 marks the active ones
                on = (occluder[:, 0, 0] < 1.0).astype(jnp.float32)
                out[f"dr_{tag}_occluder_share"] = jnp.mean(on)
                out[f"dr_{tag}_occluder_strands_max"] = jnp.max(on * jnp.sum(occluder[..., 1], axis=-1))
        return out

    def step(self, state: State, action: jax.Array) -> State:
        key, observation_key, final_observation_key, reset_key = jax.random.split(state.key, 4)
        self._bind_chains(state.internal_state)
        delayed, internal_state = self.process_actions(action, state.internal_state)
        if self.dq_mean_steps:
            internal_state[dq_mean_module.KEY] = dq_mean_module.push(
                internal_state[dq_mean_module.KEY], self._dq_mean_q(state.data.qpos[:, self.dof_qpos_addrs], state.internal_state))
        mjx_model, data = state.mjx_model, state.data
        torques = None
        gyro_sum = None
        thermal_tau_sq = None
        if self.smooth is not None:
            sm_dq_before, sm_tau_prev = data.qvel[:, self.dof_qvel_addrs], internal_state["torques"]
        tnl_demand = None
        tnl_reads_demand = self.torque_near_limit is not None and self.torque_near_limit.reads_demand
        ring_inputs = [] if self.ring is not None else None
        # Physics
        for substep in range(self.decimation):
            applied = (self._substep_action(internal_state, substep) if self.substep_delay_max and substep < self.decimation - 1 else delayed)
            if tnl_reads_demand and substep == self.decimation - 1:
                tnl_demand = self.pd_demand(data, applied, internal_state)
            torques = self.torques(data, applied, internal_state)
            if self.motor_thermal is not None:
                thermal_tau_sq = jnp.square(torques) if thermal_tau_sq is None else thermal_tau_sq + jnp.square(torques)
            data = self._step_physics(mjx_model, self._pre_substep(mjx_model, data, internal_state).replace(ctrl=torques))
            if ring_inputs is not None:
                ring_inputs.append((foot_force_module.read(data, self.ring_feet, self.num_envs)[1], data.xpos[:, jnp.asarray(self.ring_foot_ids), 2],
                                    torques[:, jnp.asarray(self.ring_legs[:, gear_ring_module.KNEE])]))
            if self._gyro_step_mean:
                rate = data.qvel[:, self.root_ang_vel_slice]
                gyro_sum = rate if gyro_sum is None else gyro_sum + rate
        internal_state["torques"] = torques
        if ring_inputs is not None:
            ring_state = gear_ring_module.begin_step(internal_state)
            ring_n, ring_u = gear_ring_module.step_draws(jax.random.fold_in(state.key, gear_ring_module.STEP_SALT), self.num_envs)
            for ring_in in ring_inputs:
                ring_state.update(gear_ring_module.substep(self.ring, ring_state, *ring_in, ring_n, ring_u, self.sim_dt))
            internal_state.update(gear_ring_module.pack(ring_state))
        if self.torque_near_limit is not None:
            internal_state.update(torque_near_limit_module.update(self.torque_near_limit, tnl_demand if tnl_reads_demand else torques,
                                                                  internal_state))
        if gyro_sum is not None:
            internal_state[GYRO_MEAN_KEY] = gyro_sum / float(self.decimation)
        if self.motor_thermal is not None:
            internal_state.update(motor_thermal_module.update(self.motor_thermal, internal_state, thermal_tau_sq / float(self.decimation), self.dt))
        internal_state = self._render_cameras(internal_state, mjx_model, data)
        if self.smooth is not None:
            sm_first = internal_state["episode_length"] == 0
            clip = (lambda a: jnp.clip(a, -self.action_clip_value, self.action_clip_value)) if self.clip_actions else (lambda a: a)
            internal_state.update(smooth_module.values(
                self.smooth, clip(internal_state["actions"]), clip(internal_state["prev_actions"]), sm_dq_before, data.qvel[:, self.dof_qvel_addrs],
                sm_tau_prev, torques, sm_first, jnp.zeros_like(sm_first)))
        internal_state["episode_length"] = internal_state["episode_length"] + 1

        # Terminations
        view = self.view(data, internal_state, mjx_model)
        view, internal_state = self._pre_terminations(view, internal_state, data)
        if self.dt_cfg is not None:
            view, internal_state = self._detour_target(view, internal_state)
        if self.ft_cfg is not None:
            view, internal_state = self._free_target(view, internal_state)
        if self.rj_spec is not None:
            view, internal_state = self._rejoin(view, internal_state)
        if self.barrier_on or self.stall_spec is not None:
            view, internal_state = self._barrier_stall(view, internal_state, data)
        if self._path_window is not None:
            clip_now = internal_state[command_module.CLIP_KEY]
            view = dataclasses.replace(view, path_distance=terms_module.path_distance(
                view, self._ref_xy, internal_state[command_module.TIME_KEY], jnp.asarray(self.library.clip_start)[clip_now],
                jnp.asarray(self.library.clip_end)[clip_now] - 1, self._path_window))
        reset_flags, timeout_flags, causes = self.check_terminations(view, internal_state, data)
        if "lane_armed" in causes:
            internal_state[far_starts_module.ARMED_KEY] = causes["lane_armed"]
        touch_cost = causes["obstacle"]
        if self.solid_room is not None:
            onset, solid_updates = solid_module.step(causes["solid_touch"], internal_state, self._solid_rearm)
            internal_state[solid_module.QUIET_KEY] = solid_updates.pop(solid_module.QUIET_KEY)
            internal_state.update({f"{LOG_KEYS_PREFIX}{name}": value for name, value in solid_updates.items()})
            touch_cost = touch_cost | onset
        if self._touch_term:
            view = dataclasses.replace(view, obstacle_touch=touch_cost)
        if getattr(self, "_zgate_on", False):
            zg_err = jnp.abs(view.reference.ref_pos[:, -1] - view.robot_ref_pos[:, -1])
            if self.zgate.v2:
                zg_state, zg_logs = zgate_module.update_v2(self.zgate, internal_state, zg_err, view.reference.root_pos[:, 2],
                                                           float(self.terminations.ref_pos_threshold))
            else:
                zg_state, zg_logs = zgate_module.update(self.zgate, internal_state, zg_err, float(self.terminations.ref_pos_threshold))
            internal_state.update(zg_state)
            internal_state.update({f"{LOG_KEYS_PREFIX}{name}": value for name, value in zg_logs.items()})
        if getattr(self, "_failstart_on", False):
            fs_fail = causes["obstacle"] | causes["bad_ref_pos"] | causes["bad_ref_ori"]
            fs_clip = internal_state[command_module.CLIP_KEY]
            fs_rel = jnp.maximum(internal_state[command_module.TIME_KEY] - jnp.asarray(self.library.clip_start)[fs_clip] - self._fs_lead,
                                 internal_state[failstart_module.T0_KEY])
            fs_yaw = self.room_slot_yaw(view)
            fs_before = internal_state[failstart_module.RING_COUNT]
            internal_state.update(failstart_module.push(
                self.failstart, internal_state, fs_fail, internal_state[chain_draw_module.INT_KEY], internal_state[chain_draw_module.FLOAT_KEY],
                internal_state.get(chain_draw_module.INDEX_KEY), fs_rel, view.terrain_box_pos[:, 1:], view.terrain_box_half[:, 1:],
                jnp.zeros(view.terrain_box_pos[:, 1:, 0].shape, jnp.float32) if fs_yaw is None else fs_yaw))
            internal_state[f"{LOG_KEYS_PREFIX}failstart/active"] = jnp.mean(internal_state[failstart_module.ACTIVE_KEY].astype(jnp.float32))
            internal_state[f"{LOG_KEYS_PREFIX}failstart/ring_fill"] = internal_state[failstart_module.RING_COUNT].astype(jnp.float32) / float(self.failstart.ring)
            internal_state[f"{LOG_KEYS_PREFIX}failstart/pushed"] = jnp.sum(fs_fail.astype(jnp.float32))
            del fs_before
        if self._csched:
            cs_feet = jnp.asarray(self._csched_feet)
            internal_state.update(contact_schedule_module.update(
                internal_state,
                jnp.stack([view.robot_body_pos[:, cs_feet, 2], view.reference.body_pos[:, cs_feet, 2]], axis=1),
                jnp.stack([rotations.norm(view.robot_body_lin_vel[:, cs_feet, :2]), rotations.norm(view.reference.body_lin_vel[:, cs_feet, :2])], axis=1),
                float(self._clip_metrics_params.foot_contact_z)))
        if self._cswitch:
            cw_feet = jnp.asarray(self._cswitch_feet)
            internal_state.update(contact_switch_module.update(
                internal_state,
                jnp.stack([view.robot_body_pos[:, cw_feet, 2], view.reference.body_pos[:, cw_feet, 2]], axis=1),
                jnp.stack([rotations.norm(view.robot_body_lin_vel[:, cw_feet, :2]), rotations.norm(view.reference.body_lin_vel[:, cw_feet, :2])], axis=1),
                float(self._clip_metrics_params.foot_contact_z)))
        if self.smooth is not None or self.torque_near_limit is not None or self._csched or self._cswitch:
            env_values = {key: internal_state[key] for key in smooth_module.KEYS.values()} if self.smooth is not None else {}
            if self.torque_near_limit is not None:
                env_values[torque_near_limit_module.VALUE_KEY] = internal_state[torque_near_limit_module.VALUE_KEY]
            if self._csched:
                env_values[contact_schedule_module.VALUE_KEY] = internal_state[contact_schedule_module.VALUE_KEY]
            if self._cswitch:
                env_values[contact_switch_module.VALUE_KEY] = internal_state[contact_switch_module.VALUE_KEY]
            view = dataclasses.replace(view, smooth=env_values)
        # Rewards
        reward, raw, scaled, reward_non_finite = self.rewards(view)
        episode_sums = dict(state.episode_store)
        for term in self.reward_terms:
            episode_sums[f"rew_{term.name}"] = episode_sums[f"rew_{term.name}"] + scaled[term.name]
            episode_sums[f"raw_rew_{term.name}"] = episode_sums[f"raw_rew_{term.name}"] + raw[term.name]
        metrics = {**terms_module.tracking_metrics(view), **self._extra_metrics(view, internal_state)}
        metrics.update(drift_module.step_metrics(view))
        if self.ring is not None:
            rv = gear_ring_module.unpack(internal_state)
            metrics.update({RING_LOG_NAMES[0]: jnp.mean(rv[gear_ring_module.TD_KEY].astype(jnp.float32), axis=-1) / float(self.dt),
                            RING_LOG_NAMES[1]: jnp.sqrt(jnp.mean(jnp.square(rv[gear_ring_module.V_KEY][..., 0]), axis=-1)),
                            RING_LOG_NAMES[2]: jnp.sqrt(jnp.mean(jnp.square(rv[gear_ring_module.V_KEY][..., 1]), axis=-1))})
        if self.crouch_log_index is not None:
            metrics.update(crouch_metrics(view.robot_body_pos[:, self.crouch_log_index, 2], view.reference.body_pos[:, self.crouch_log_index, 2]))
        if view.self_contact is not None:
            metrics["self_contact_share"] = (view.self_contact > 0).astype(jnp.float32)
            metrics["self_contact_pairs"] = view.self_contact
            _, kinds = self_collision_module.count_and_classes(data, self.self_spheres)
            for k, kind in enumerate(self_collision_module.CLASS_NAMES):
                metrics[f"self_contact_{kind}"] = kinds[:, k]
            if view.self_contact_ref is not None:
                metrics["self_contact_robot_share"] = (view.self_contact_robot > 0).astype(jnp.float32)
                metrics["self_contact_ref_share"] = (view.self_contact_ref > 0).astype(jnp.float32)

        final_observation = self.observe(data, internal_state, final_observation_key, mjx_model)
        state_finite = (
            jnp.all(jnp.isfinite(view.root_pos), axis=1) & jnp.all(jnp.isfinite(view.root_quat), axis=1)
            & jnp.all(jnp.isfinite(view.dof_pos), axis=1) & jnp.all(jnp.isfinite(view.dof_vel), axis=1)
        )
        observation_finite = jnp.ones((self.num_envs,), dtype=bool)
        for value in final_observation.values():
            if value.ndim == 2:
                observation_finite = observation_finite & jnp.all(jnp.isfinite(value), axis=1)
        final_observation = {name: jnp.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0) for name, value in final_observation.items()}
        terminated, truncated = terminations_module.aggregate(reset_flags, timeout_flags, non_finite=~state_finite | reward_non_finite | ~observation_finite)
        done = terminations_module.done(terminated, truncated)
        if self._csched:
            internal_state.update(contact_schedule_module.after_done(internal_state, done))
        if self._cswitch:
            internal_state.update(contact_switch_module.after_done(internal_state, done))
        if "zgate_over" in causes:
            internal_state[zgate_module.OVER_KEY] = jnp.where(done, 0, causes["zgate_over"]).astype(jnp.int32)

        # Success rate and logs
        tracked = self._tracked_episodes(internal_state)
        counted, failed = (done, terminated) if tracked is None else (done & tracked, terminated & tracked)
        counts = command_module.failure_counts(self.command_spec, failed, self._failure_frames(internal_state))
        finished = jnp.sum(counted).astype(jnp.float32)
        succeeded = jnp.sum(counted & truncated & causes["success"]).astype(jnp.float32)
        weight = jnp.minimum(finished / SUCCESS_EPISODES, 1.0)
        rate = internal_state[curriculum_module.SUCCESS_RATE_KEY]
        rate = jnp.where(finished > 0, rate * (1 - weight) + weight * succeeded / jnp.maximum(finished, 1.0), rate)
        internal_state[curriculum_module.SUCCESS_RATE_KEY] = rate
        internal_state[curriculum_module.FORWARD_SUCCESS_RATE_KEY] = rate
        for name, value in metrics.items():
            internal_state[f"{LOG_KEYS_PREFIX}{name}"] = jnp.mean(value)
        if getattr(self, "phys_log", False):
            internal_state.update(self._phys_log(data, internal_state))
        for name in self.termination_causes:
            internal_state[f"{LOG_KEYS_PREFIX}termination/{name}"] = jnp.mean((causes[name] & terminated).astype(jnp.float32))
        if not self.terminations.body_pos_ends:
            internal_state[f"{LOG_KEYS_PREFIX}stray_share"] = jnp.mean(causes["stray"].astype(jnp.float32))
        end_info = self.end_cause_info(causes, terminated, truncated, internal_state)
        if self.touch_margins_on:
            end_info = {**end_info, **touch_margins_module.info(touch_margins_module.touch_groups(view.sphere_margin, self._touch_margins_groups,
                                                                                      causes["obstacle"] & terminated))}
        internal_state = self._episode_end(internal_state, done, terminated, truncated, causes)
        internal_state = drift_module.episode_update(internal_state, metrics[drift_module.STEP_METRIC], metrics[drift_module.STEP_METRIC_YAW], done,
                                                     truncated & causes["success"], float(self.dt), LOG_KEYS_PREFIX, SUCCESS_EPISODES)
        internal_state[f"{LOG_KEYS_PREFIX}termination/clip_end"] = jnp.mean((causes["clip_end"] & truncated).astype(jnp.float32))
        internal_state[f"{LOG_KEYS_PREFIX}termination/timeout"] = jnp.mean((causes["timeout"] & truncated & ~causes["clip_end"]).astype(jnp.float32))
        hook = self.clip_metrics_hook()
        if hook is not None:
            internal_state = hook.step(self, view, internal_state, data, causes, terminated, truncated, reward, metrics)

        if self.curriculum_spec is not None and not self.is_evaluating:
            internal_state = self.curriculum_update(internal_state, done, terminated, truncated, causes["success"], causes["obstacle"])
        if self.near_table is not None:
            internal_state = self._near_step(internal_state, view, data, done, terminated, causes["obstacle"])
        po_counts = None
        if self.po_cfg is not None:
            centres, halves = view.terrain_box_pos[:, 1:], view.terrain_box_half[:, 1:]
            touched = obstacles_module.contact_slots(data, self.spheres, centres, halves, centres[..., 2] > -1.0, yaw=self.room_slot_yaw(view))
            if self.po_room is not None:
                touched = dense_room_module.touched_objects(touched, internal_state[dense_room_module.OWNER_KEY], int(self.po_room.objects))
                internal_state[dense_room_module.EMA_KEY] = dense_room_module.episode_end(internal_state, done, internal_state["episode_length"])
            internal_state.update(path_obstacles_module.step(self.po_cfg, internal_state, internal_state[command_module.TIME_KEY], touched,
                                                             view.root_pos[:, :2], view.reference.root_pos[:, :2], float(self.library.fps)))
            internal_state[path_obstacles_module.EMA_KEY] = path_obstacles_module.episode_end(internal_state, done, internal_state["episode_length"],
                                                                                               self.po_cfg.detour_net)
            if self.po_room is not None:
                # These logs read the flags that path_obstacles.step wrote above
                if self.po_cfg.seen_first is not None:
                    internal_state[dense_room_module.FAIR_EMA_KEY] = dense_room_module.fair_episode_end(
                        internal_state, done, internal_state["episode_length"], touched, int(round(float(self.po_cfg.met_after_s) * float(self.library.fps))))
                if self.po_room.extra:
                    internal_state[dense_room_module.FAMILY_EMA_KEY] = dense_room_module.family_episode_end(self.po_room, internal_state, done, internal_state["episode_length"])
            if self.is_evaluating:
                po_counts = path_obstacles_module.try_counts(internal_state, self.po_cfg.detour_net)

        # Reset
        episode_length_ended = internal_state["episode_length"]
        if self._chain_fail and not self.is_evaluating:
            fail = chain_draw_module.failure_update(
                self.chain_tables, self.chain_cfg, internal_state[chain_draw_module.FAIL_KEY], internal_state[chain_draw_module.INT_KEY],
                internal_state[command_module.TIME_KEY], terminated, float(self.library.fps), int(round(self.chain_cfg.chain_s * self.library.fps)),
                row_clips=internal_state[chain_draw_module.CLIPS_KEY])
            # The optimization barrier keeps these arrays out of the compiler's fusion of the step
            internal_state[chain_draw_module.FAIL_KEY] = jax.lax.optimization_barrier(fail)
        lazy = (not self.is_evaluating) and speed_switches.on(RESET_COND_SWITCH)
        lazy_draw = lazy or ((not self.is_evaluating) and speed_switches.on(CHAIN_DRAW_COND_SWITCH))
        if self.chain_cfg is not None:
            internal_state = self._redraw_chains(internal_state, done, jax.random.fold_in(reset_key, 61),
                                                 None if self.is_evaluating else int(self.chain_cfg.draw_budget), lazy=lazy_draw)
            if getattr(self, "_failstart_on", False):
                fs_pick, fs_entry = failstart_module.pick(self.failstart, internal_state, done, jax.random.fold_in(reset_key, 67))
                internal_state.update(failstart_module.transplant(internal_state, fs_pick, fs_entry, chain_draw_module.INT_KEY,
                                                                  chain_draw_module.FLOAT_KEY, chain_draw_module.INDEX_KEY))
                internal_state[failstart_module.PICK_KEY], internal_state[failstart_module.ENTRY_KEY] = fs_pick, fs_entry
                self._bind_chains(internal_state)
        if getattr(self, "po_room", None) is not None:
            internal_state[dense_room_module.MASK_KEY] = done
        keep = state.replace(mjx_model=mjx_model, data=data, internal_state=internal_state)
        if lazy:
            reset_model, reset_data, reset_internal = reset_cond(done, lambda: self._reset(mjx_model, data, internal_state, reset_key),
                                                                 (mjx_model, data, internal_state))
        else:
            reset_model, reset_data, reset_internal = self._reset(mjx_model, data, internal_state, reset_key)
        merged = merge_done(done, keep.replace(mjx_model=reset_model, data=reset_data, internal_state=reset_internal), keep, self.num_envs)
        mjx_model, data = merged.mjx_model, merged.data
        internal_state = dict(merged.internal_state)
        # A reset writes only qpos and qvel, so clear the non-finite values that it leaves
        data = _finite(data)
        internal_state = self.finite_state(internal_state)
        self._bind_chains(internal_state)
        internal_state[command_module.SAMPLER_KEY] = command_module.fold_failures(internal_state[command_module.SAMPLER_KEY], counts)
        if self.tracker.clip_split == "failure":
            hazard = command_module.fold_clip_hazard(internal_state[command_module.CLIP_HAZARD_KEY], failed, keep.internal_state[command_module.CLIP_KEY],
                                                     self.tracker.clip_split_alpha)
            internal_state[command_module.CLIP_HAZARD_KEY] = hazard
            weights = command_module.clip_split_weights(hazard, self.tracker.clip_split_floor)
            for index, name in enumerate(self.clip_split_log_names()):
                internal_state[f"{LOG_KEYS_PREFIX}{name}"] = weights[index]
        if self.is_evaluating:
            # Write the evaluation values after the merge so that reset environments report them too
            internal_state.update({f"{EVAL_KEYS_PREFIX}{name}": value for name, value in metrics.items()})
            internal_state.update({f"{EVAL_KEYS_PREFIX}cause/{name}": causes[name] for name in self.eval_causes})
            internal_state[f"{EVAL_KEYS_PREFIX}tracked_time"] = keep.internal_state[command_module.TIME_KEY]
            internal_state[f"{EVAL_KEYS_PREFIX}tracked_clip"] = keep.internal_state[command_module.CLIP_KEY]
            internal_state.update({f"{EVAL_KEYS_PREFIX}ending/{name}": value for name, value in self.ending_values(view, keep.internal_state).items()})
            touched = jnp.zeros((self.num_envs, max(len(self.obstacle_geom_ids), 1)), dtype=bool)
            if self.terminations.obstacle_contact and len(self.obstacle_geom_ids):
                box_pos, box_half = self.terrain_boxes(keep.mjx_model)
                keep_yaw = None if getattr(self, "po_room", None) is None else self.terrain_box_yaw(keep.mjx_model)[:, 1:]
                touched = obstacles_module.contact_slots(keep.data, self.spheres, box_pos[:, 1:], box_half[:, 1:], box_pos[:, 1:, 2] > -1.0, yaw=keep_yaw)
            internal_state[f"{EVAL_KEYS_PREFIX}{OBSTACLE_TOUCHED}"] = touched
            if self.battery == "peek_return":
                returning = keep.internal_state[command_module.TIME_KEY] >= self.reversal_frames[keep.internal_state[command_module.CLIP_KEY]]
                seen = jnp.zeros((self.num_envs,), dtype=bool)
                for camera in self.cameras.values():
                    frame = keep.internal_state[camera.frame_key]
                    unseen = keep.internal_state[f"{UNSEEN_FRAME_PREFIX}{camera.frame_key}"]
                    gap = jnp.where(jnp.isfinite(frame) & jnp.isfinite(unseen), jnp.abs(frame - unseen), jnp.where(jnp.isfinite(frame) != jnp.isfinite(unseen), 9.0, 0.0))
                    seen = seen | jnp.any(gap > 0.05, axis=(1, 2))
                internal_state[f"{EVAL_KEYS_PREFIX}peek/pillar_in_view"] = returning & seen
                internal_state[f"{EVAL_KEYS_PREFIX}peek/returning"] = returning
                box_pos, _ = self.terrain_boxes(keep.mjx_model)
                heading = terms_module.yaw_of(view.reference.ref_quat)
                rel = box_pos[:, 1, :2] - view.robot_ref_pos[:, :2]
                ahead = rel[:, 0] * jnp.cos(heading) + rel[:, 1] * jnp.sin(heading)
                internal_state[f"{EVAL_KEYS_PREFIX}peek/pillar_behind"] = returning & (ahead < -0.05)
                box_half = self.terrain_boxes(keep.mjx_model)[1]
                slots_pos, slots_half = box_pos[:, 1 : 1 + self.obstacles.slots], box_half[:, 1 : 1 + self.obstacles.slots]
                rel_all = slots_pos[..., :2] - view.robot_ref_pos[:, None, :2]
                ahead_all = rel_all[..., 0] * jnp.cos(heading)[:, None] + rel_all[..., 1] * jnp.sin(heading)[:, None]
                present = slots_pos[..., 2] > obstacles_module.PARK_Z / 2.0
                internal_state[f"{EVAL_KEYS_PREFIX}peek/pillar_ahead"] = returning[:, None] & present & (ahead_all < -0.05)
                internal_state[f"{EVAL_KEYS_PREFIX}peek/pillar_behind_m"] = jnp.where(returning[:, None] & present, jnp.maximum(-ahead_all, 0.0), 0.0)
                torso_quat = keep.data.xquat[:, self._torso_model_id][:, jnp.array([1, 2, 3, 0])]
                in_view = obstacles_module.boxes_in_view(self._view_camera, keep.data.xpos[:, self._torso_model_id], torso_quat, slots_pos, slots_half)
                internal_state[f"{EVAL_KEYS_PREFIX}peek/pillar_seen"] = returning[:, None] & present & in_view
                tilt_robot = jnp.degrees(jnp.arccos(jnp.clip(-terms_module._projected_gravity_z(view.robot_ref_quat), -1.0, 1.0)))
                tilt_ref = jnp.degrees(jnp.arccos(jnp.clip(-terms_module._projected_gravity_z(view.reference.ref_quat), -1.0, 1.0)))
                internal_state[f"{EVAL_KEYS_PREFIX}peek/extra_tilt_deg"] = jnp.where(returning, tilt_robot - tilt_ref, 0.0)
                yaw_off = jnp.degrees(terms_module.wrap_to_pi(terms_module.lateral_heading(view.robot_ref_quat) - terms_module.lateral_heading(view.reference.ref_quat)))
                internal_state[f"{EVAL_KEYS_PREFIX}peek/yaw_off_deg"] = jnp.where(returning, yaw_off, 0.0)
            internal_state[f"{EVAL_KEYS_PREFIX}episode_length"] = episode_length_ended
            if po_counts is not None:
                internal_state.update({f"{EVAL_KEYS_PREFIX}po/{name}": po_counts[name].astype(jnp.float32) for name in path_obstacles_module.EVAL_NAMES})
        count = jnp.sum(done)
        average_weight = jnp.minimum(count.astype(jnp.float32) / self.num_compute_average_epl, 1.0)
        mean_length = jnp.sum(jnp.where(done, episode_length_ended, 0)).astype(jnp.float32) / jnp.maximum(count, 1)
        average = internal_state["average_episode_length"]
        internal_state["average_episode_length"] = jnp.where(count > 0, average * (1.0 - average_weight) + mean_length * average_weight, average)

        # Turnaround, command step and pushes
        if self.obstacles.recenter_at_reversal or self.obstacles.reset_body_at_reversal or self.battery is not None:
            if self.battery == "freeze_return":
                trigger = self.at_reversal(internal_state)
                for camera in self.cameras.values():
                    frozen = f"{FROZEN_FRAME_PREFIX}{camera.frame_key}"
                    internal_state[frozen] = jnp.where(trigger[:, None, None], internal_state[camera.frame_key], internal_state[frozen])
            mjx_model, data, internal_state = self.turnaround(mjx_model, data, internal_state, jax.random.fold_in(reset_key, 7))
        internal_state = self.command_step(data, internal_state)
        qvel, last_push_step, _ = randomization_module.push(
            self.randomization_spec,
            internal_state[randomization_module.DR_KEY],
            internal_state[randomization_module.EPISODE_INDEX_KEY],
            internal_state["episode_length"],
            data.qvel,
            self.root_lin_vel_slice.start,
            internal_state[randomization_module.PUSH_STEP_KEY],
            is_evaluating=self.is_evaluating,
        )
        internal_state[randomization_module.PUSH_STEP_KEY] = last_push_step
        data = data.replace(qvel=qvel)

        # Observations
        if getattr(self, "_leg_kin_on", False):
            observation, internal_state[leg_kin_module.STATE_KEY] = self.observe_leg_kin(
                data, self.battery_observation_state(internal_state), observation_key, mjx_model)
        else:
            observation = self.observe(data, self.battery_observation_state(internal_state), observation_key, mjx_model)
        if self._store_own_step:
            # Store the pose after the observation, which reads the pose of the previous time step
            internal_state[corridor_observations.ODO_PREV_POSE_KEY] = self._robot_planar_pose(data)
        self._unbind_chains()
        return merged.replace(
            mjx_model=mjx_model,
            data=data,
            observation=observation,
            actual_next_observation=final_observation,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info={**self.episode_info(episode_sums), **end_info},
            episode_store={name: jnp.where(done, 0.0, total) for name, total in episode_sums.items()},
            internal_state=internal_state,
            key=key,
        )
