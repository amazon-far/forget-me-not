from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from holosoma.config_types.simulator import MujocoWarpConfig
from forget_me_not.environments.jax import ankle_linkage as ankle_linkage_module
from forget_me_not.environments.jax import finite_mean as finite_mean_module
from forget_me_not.environments.jax import arena as arena_module
from forget_me_not.environments.jax import arena_task as arena_task_module
from forget_me_not.environments.jax import body_touch as body_touch_module
from forget_me_not.environments.jax import blind_stretch as blind_stretch_module
from forget_me_not.environments.jax import box_view as box_view_module
from forget_me_not.environments.jax import joint_velocity_mean as dq_mean_module
from forget_me_not.environments.jax import camera_noise as camera_noise_module
from forget_me_not.environments.jax import cameras as cameras_module
from forget_me_not.environments.jax import carry_box as carry_box_module
from forget_me_not.environments.jax import inner_walls as inner_walls_module
from forget_me_not.environments.jax import narrow as narrow_module
from forget_me_not.environments.jax import physics_target as physics_target_module
from forget_me_not.environments.jax import pickup as pickup_module
from forget_me_not.environments.jax import commands as commands_module
from forget_me_not.environments.jax import curriculum as curriculum_module
from forget_me_not.environments.jax import moving_stones as moving_stones_module
from forget_me_not.environments.jax import pillars as pillars_module
from forget_me_not.environments.jax import distractors as distractors_module
from forget_me_not.environments.jax import clutter as clutter_module
from forget_me_not.environments.jax import realism as realism_module
from forget_me_not.environments.jax import funnel as funnel_module
from forget_me_not.environments.jax import foothold as foothold_module
from forget_me_not.environments.jax import gait_log as gait_log_module
from forget_me_not.environments.jax import gait_quality as gait_quality_module
from forget_me_not.environments.jax import time_neutral as time_neutral_module
from forget_me_not.environments.jax import observations
from forget_me_not.environments.jax import randomization as randomization_module
from forget_me_not.environments.jax import rewards as rewards_module
from forget_me_not.environments.jax import sim_to_real as sim_to_real_module
from forget_me_not.environments.jax import sole_overhang as sole_overhang_module
from forget_me_not.environments.jax import watchdog as watchdog_module
from forget_me_not.environments.jax import sole_side as sole_side_module
from forget_me_not.environments.jax import post_room as post_room_module
from forget_me_not.environments.jax import foothold_pay as foothold_pay_module
from forget_me_not.environments.jax import touchdown_precision as touchdown_precision_module
from forget_me_not.environments.jax import fast_touchdown as fast_touchdown_module
from forget_me_not.environments.jax import calm_walk as calm_walk_module
from forget_me_not.environments.jax import edge_price as edge_price_module
from forget_me_not.environments.jax import gyro_bias as gyro_bias_module
from forget_me_not.environments.jax import gear_ring as gear_ring_module
from forget_me_not.environments.jax import torque_near_limit as torque_near_limit_module
from forget_me_not.environments.jax import heat_price as heat_price_module
from forget_me_not.environments.jax import end_stop as end_stop_module
from forget_me_not.environments.jax import motor_thermal as motor_thermal_module
from forget_me_not.environments.jax import smooth as smooth_module
from forget_me_not.environments.jax import pit_fall as pit_fall_module
from forget_me_not.environments.jax import progress_pay as progress_pay_module
from forget_me_not.environments.jax import progress_rule as progress_rule_module
from forget_me_not.environments.jax import return_window as return_window_module
from forget_me_not.environments.jax import handle_touch as handle_touch_module
from forget_me_not.environments.jax import try_logs as try_logs_module
from forget_me_not.environments.jax import outcome_rules as outcome_rules_module
from forget_me_not.environments.jax import wait_band as wait_band_module
from forget_me_not.environments.jax import torso_height as torso_height_module
from forget_me_not.environments.jax import foot_force as foot_force_module
from forget_me_not.environments.jax import feet as feet_module
from forget_me_not.environments.jax import self_collision as self_collision_module

FAR_GOAL_KEY = "command_far_goal"  # [N, 2]
DEPARTED_KEY = "command_departed"  # [N] bool
COUNT_END_STEP_KEY = "command_count_end_step"  # [N] int32
COUNT_END_POS_KEY = "command_count_end_pos"  # [N, 2]
from forget_me_not.environments.jax import stairs as stairs_module
from forget_me_not.environments.jax import stairs_box as stairs_box_module
from forget_me_not.environments.jax import task_mix as task_mix_module
from forget_me_not.environments.jax import multi_task as multi_task_module
from forget_me_not.environments.jax import terminations as terminations_module
from forget_me_not.environments.jax import terrain as terrain_module
from forget_me_not.environments.jax import velocity as velocity_module
from forget_me_not.environments.jax.observations import RobotView
from forget_me_not.environments.jax.state import State, merge_done


ARENA_GOAL_START_SECONDS = 40.0
ARENA_LEG_START_SHARE = 0.7  # share of the return's first leg


def _quat_mul_wxyz(a: jax.Array, b: jax.Array) -> jax.Array:
    aw, ax, ay, az = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bw, bx, by, bz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def _finite(tree: Any) -> Any:
    """Replace NaN and inf by 0 in every floating leaf of tree."""
    return jax.tree_util.tree_map(
        lambda leaf: jnp.nan_to_num(leaf, nan=0.0, posinf=0.0, neginf=0.0)
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating) else leaf,
        tree,
    )


RETURN_STILL_KEY = "command_return_still_steps"
SF_LOG_KEYS = ("pickup_sf_low_share", "pickup_sf_mean", "pickup_sf_window_share")
AL_LOG_KEYS = ("pickup_approach_speed", "pickup_approach_told", "pickup_approach_share")
AL_ARM_KEY = "pickup_approach_arm_dev"
AL_RATE_KEY = "pickup_approach_step_rate"
AL_STEP_KEYS = ("pickup_approach_step_len", "pickup_approach_swing_s")
CM_LOG_KEYS = ("pickup_approach_clock_near", "pickup_approach_clock_far")
RF_LOG_KEYS = ("pickup_rf_match_walk", "pickup_rf_factor_walk")
SF_TASK_LOG_KEYS = ("pickup_sf_pick_share", "pickup_sf_home_share", "pickup_sf_pick_progress")
PF_LOG_KEYS = ("pickup_pf_factor_out", "pickup_pf_factor_home", "pickup_pf_rate_out", "pickup_pf_rate_home")
GF_FACTOR_KEY, GF_RATE_KEY = "gf_factor", "gf_rate"
GF_BOX_FACTOR_KEY = "gf_box_factor"
PFB_LOG_KEYS = ("pickup_band_share", "pickup_band_factor", "pickup_band_gf", "pickup_band_uf")
RETURN_STILL_SPEED = 0.1  # m/s
CLAMP_EDGE_LOGS = True


ARENA_GOAL_APPROACH_KEY = "arena_goal_approach"


def _sole_hq_barrier() -> bool:
    """Return whether the sole height queries get an optimization barrier."""
    import os

    return os.environ.get("HOLOSOMA_SOLE_HQ_BARRIER", "0") == "1"

def _odometer_self_pose(config) -> bool:
    """Return whether the learned odometer reads the robot's pose at the episode's start."""
    try:
        modules = config.algo.config.module_dict
    except AttributeError:
        return False
    actor = modules.get("actor") if isinstance(modules, dict) else getattr(modules, "actor", None)
    odometer = None if actor is None else (actor.get("odometer") if isinstance(actor, dict) else getattr(actor, "odometer", None))
    if odometer is None:
        return False
    target = odometer.get("target", "lt") if isinstance(odometer, dict) else getattr(odometer, "target", "lt")
    # A reference that stays in place needs the same start pose
    reference = odometer.get("reference_step", "learned") if isinstance(odometer, dict) else getattr(odometer, "reference_step", "learned")
    return str(target) == "self_pose" or (str(target) == "lt" and str(reference) == "none")


class CorridorEnvJax:
    """Stepping stones environment as the pure functions reset(key) and step(state, action)."""

    _home_backward: bool = False

    def __init__(
        self,
        config: Any,
        mj_model: mujoco.MjModel,
        num_envs: int,
        impl: str = "jax",  # jax, warp
        device: Any = None,
        naconmax: int | None = None,
        njmax: int | None = None,
        is_evaluating: bool = False,
    ):
        self.config = config
        self.num_envs = int(num_envs)
        self.impl = impl
        self.mj_model = mj_model
        self.is_evaluating = bool(is_evaluating)

        robot_cfg = config.robot
        control_cfg = robot_cfg.control
        sim_cfg = config.simulator.config.sim

        self.dof_names = list(robot_cfg.dof_names)
        self.num_dof = len(self.dof_names)
        self.decimation = int(sim_cfg.control_decimation_steps)
        self.sim_dt = float(mj_model.opt.timestep)
        self.dt = self.decimation * self.sim_dt

        self._resolve_addresses()

        # Action layout
        action_terms = dict(getattr(config.action, "terms", {}) or {})
        self.memory_action_dim, self.memory_action_scale = 0, 1.0
        self.synergy_params = None
        self.torque_caps = None
        self.ankle_linkage = None
        for index, (term_name, term) in enumerate(action_terms.items()):
            func = str(getattr(term, "func", ""))
            if index == 0:
                if not func.endswith("JointPositionActionTerm"):
                    raise NotImplementedError(f"the first action term is {func!r}; the port assumes the joint targets come first")
                self.torque_caps = motor_thermal_module.torque_caps(getattr(term, "params", None), self.dof_names,
                                                                    robot_cfg.dof_effort_limit_list)
                self.ankle_linkage = ankle_linkage_module.spec_from(getattr(term, "params", None), self.dof_names)
                continue
            if func.endswith("MemoryActionTerm"):
                params = term.params or {}
                self.memory_action_dim = int(params.get("dim", 16))
                self.memory_action_scale = float(params.get("scale", 10.0))
                continue
            if func.endswith("GraspSynergyActionTerm") and index == len(action_terms) - 1:
                self.synergy_params = dict(term.params or {})
                continue
            raise NotImplementedError(f"action term {term_name!r} ({func}) is not ported to the JAX environment")
        self.dim_actions = self.num_dof + self.memory_action_dim
        self.synergy_dim, self.synergy_matrix = 0, None

        # PD control
        self.control_type = str(control_cfg.control_type)
        if self.control_type != "P":
            raise NotImplementedError(f"control_type {self.control_type!r}; only position control is ported")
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
        self.p_gains = jnp.asarray(p_gains)
        self.d_gains = jnp.asarray(d_gains)

        if control_cfg.action_scales_by_effort_limit_over_p_gain:
            efforts = np.asarray(robot_cfg.dof_effort_limit_list, dtype=np.float32)
            safe_gains = np.where(p_gains == 0.0, 1.0, p_gains)
            scales = np.where(p_gains == 0.0, 0.0, float(control_cfg.action_scale) * efforts / safe_gains)
        else:
            scales = np.full(self.num_dof, float(control_cfg.action_scale), dtype=np.float32)
        from forget_me_not.utils.action_scale_floor import apply_floor, floor_of

        scales = apply_floor(scales, p_gains, floor_of(control_cfg))
        self.action_scales = jnp.asarray(scales.astype(np.float32))
        from forget_me_not.utils.residual_to_reference import residual_of

        if residual_of(control_cfg):
            raise NotImplementedError("robot.control.residual_to_reference needs a reference motion: the tracking environment only")
        self.torque_limits = jnp.asarray(np.asarray(robot_cfg.dof_effort_limit_list, dtype=np.float32))
        if self.torque_caps is not None:
            self.torque_limits = jnp.asarray(self.torque_caps)
            motor_thermal_module.apply_caps(self.mj_model, self.dof_names, self.torque_caps, self.joint_prefix)

        default_dof_pos = np.zeros(self.num_dof, dtype=np.float32)
        for index, name in enumerate(self.dof_names):
            if name not in robot_cfg.init_state.default_joint_angles:
                raise ValueError(f"missing default joint angle for DOF '{name}'")
            default_dof_pos[index] = robot_cfg.init_state.default_joint_angles[name]
        self.default_dof_pos = jnp.asarray(default_dof_pos)
        if self.ankle_linkage is not None:
            # The ankle's per-motor clip is the limit, so its per-axis caps are lifted
            self.ankle_linkage = ankle_linkage_module.with_axis_caps(self.ankle_linkage, np.asarray(self.torque_limits))
            ankle_caps = ankle_linkage_module.lifted_caps(self.ankle_linkage, np.asarray(self.torque_limits))
            self.torque_limits = jnp.asarray(ankle_caps)
            motor_thermal_module.apply_caps(self.mj_model, self.dof_names, ankle_caps, self.joint_prefix)
            if self.ankle_linkage.inertia == "stance":
                for pitch, roll, sign in self.ankle_linkage.ankles:
                    reflected = ankle_linkage_module.armature_at(float(default_dof_pos[pitch]), sign * float(default_dof_pos[roll]))
                    for index, value in zip((pitch, roll), reflected):
                        joint = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, self.joint_prefix + self.dof_names[index])
                        self.mj_model.dof_armature[self.mj_model.jnt_dofadr[joint]] = value
        _ank_dofs = [int(self.mj_model.jnt_dofadr[mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, self.joint_prefix + n)])
                     for n in self.dof_names if "ankle" in n]
        print("ANKLE_LINKAGE_STATE", "ON" if self.ankle_linkage is not None else "OFF",
              "motor_torque", None if self.ankle_linkage is None else self.ankle_linkage.motor_torque,
              "inertia", None if self.ankle_linkage is None else self.ankle_linkage.inertia,
              "ankle_armature", [round(float(self.mj_model.dof_armature[d]), 5) for d in _ank_dofs],
              "ankle_caps", [round(float(np.asarray(self.torque_limits)[i]), 1) for i, n in enumerate(self.dof_names) if "ankle" in n],
              "ntendon", int(self.mj_model.ntendon), "neq", int(self.mj_model.neq), "nv", int(self.mj_model.nv),
              "integrator", int(self.mj_model.opt.integrator), "timestep", float(self.mj_model.opt.timestep), flush=True)
        print("ANKLE_GUARD_STATE", "ON" if self.ankle_linkage is not None and self.ankle_linkage.guard else "OFF",
              "axis_caps", None if self.ankle_linkage is None else self.ankle_linkage.axis_caps, flush=True)
        if self.synergy_params is not None:
            from forget_me_not.managers.action.terms.grasp_synergy import synergy_rows

            rows = np.asarray(synergy_rows(self.synergy_params, self.dof_names), dtype=np.float32)
            safe = np.where(np.asarray(scales) == 0.0, 1.0, np.asarray(scales, dtype=np.float32))
            self.synergy_matrix = jnp.asarray(rows / safe[None, :])
            self.synergy_dim = int(rows.shape[0])
            self.synergy_clip = float(self.synergy_params.get("clip", 3.0))
            self.dim_actions = self.num_dof + self.memory_action_dim + self.synergy_dim

        # Terrain
        self.velocity = velocity_module.velocity_spec(config) if velocity_module.is_velocity(config) else None
        self.velocity_eval = None  # {types: [N], commands: [N, 3]}
        if self.velocity is not None:
            terrain_class = velocity_module.VelocityTerrain
        elif stairs_box_module.is_stairs_box(config):
            terrain_class = stairs_box_module.StairsBoxTerrain
        elif arena_module.is_arena(config):
            terrain_class = arena_module.ArenaTerrain
        else:
            terrain_class = stairs_module.StairsTerrain if stairs_module.is_stairs(config) else terrain_module.CorridorTerrain
            if realism_module.is_realism(config):
                terrain_class = realism_module.RealismTerrain
            if stairs_module.is_stairs_turn(config):
                terrain_class = stairs_module.StairsTurnTerrain
        self.terrain = terrain_class.from_config(config, mj_model)
        self.moving_stones = moving_stones_module.MovingStones.from_config(config, mj_model, self.terrain, self.dt, self.sim_dt, self.decimation)
        self.clutter = clutter_module.Clutter.from_config(config, mj_model, self.terrain) if clutter_module.is_cluttered(config) else None
        self.realism = None
        if realism_module.is_realism(config):
            if self.moving_stones is not None or self.clutter is None:
                raise NotImplementedError("realism: the plain S corridor with the room clutter only (no moving stones)")
            self.realism = realism_module.Realism.from_config(config, mj_model, self.terrain)
            self.terrain = self.terrain.with_extras(np.concatenate([self.realism.grid_ids, self.realism.handle_ids,
                                                                       self.realism.room_ids, self.realism.leg_ids,
                                                                       self.realism.pillar_ids]))
        self.arena_spec = arena_task_module.arena_spec(config, self.dt) if arena_module.is_arena(config) else None
        self.pillars = pillars_module.Pillars.from_config(config, mj_model, self.dt) if self.arena_spec is not None else None
        self.inner_walls = inner_walls_module.InnerWalls.from_config(config, self.terrain) if self.arena_spec is not None else None
        self.narrow = narrow_module.Narrow.from_config(config, mj_model, self.terrain) if self.arena_spec is not None else None
        if self.narrow is None and narrow_module.is_narrow(config):
            raise NotImplementedError("arena_narrow needs the arena (terrain_term TerrainArena)")
        if self.pillars is None and pillars_module.is_pillared(config):
            raise NotImplementedError("arena_pillar_slots needs the arena (terrain_term TerrainArena)")
        self.arena_floors = self.arena_spec is not None and self.arena_spec.floors
        self.arena_goal_approach = (self.arena_spec is not None
                                    and float(dict(config.terrain.terrain_term.terrain_config or {}).get(ARENA_GOAL_APPROACH_KEY, 0.0) or 0.0) > 0.5)

        # Rewards and tasks
        self.reward_spec = rewards_module.reward_spec(config, self.dt, self.num_dof)
        self.body_indices = rewards_module.body_indices(mj_model, robot_cfg)
        self.gait_legs, self.gait_arms = gait_log_module.joint_groups(self.dof_names)
        try:
            self.gait_walk_arm_pose = pickup_module.walk_arm_pose(self.gait_arms, tuple(self.dof_names)) if self.gait_arms else None
        except ValueError:
            # Skip the arm deviation for a robot that lacks these arm joints
            self.gait_walk_arm_pose = None
        self.gait_settle_steps = gait_log_module.settle_steps(self.dt)
        self.sim_to_real_corridor = (type(self.terrain) in (terrain_module.CorridorTerrain, realism_module.RealismTerrain)
                             and self.arena_spec is None)
        self.sim_to_real_arena = self.arena_spec is not None
        self.s2r = sim_to_real_module.spec_from_config(config)
        _sim_to_real_terms = [t.name for t in self.reward_spec.terms if t.name in sim_to_real_module.TERM_NAMES]
        if self.s2r is None and _sim_to_real_terms:
            raise ValueError(f"sim_to_real: the reward terms {_sim_to_real_terms} need the locomotion command's '{sim_to_real_module.SIM_TO_REAL_PARAM}' params")
        if self.s2r is not None:
            if not self.sim_to_real_corridor and (not self.sim_to_real_arena or self.s2r.edge_c > 0.0 or self.s2r.sole_on or "sim_to_real_edge" in _sim_to_real_terms):
                raise NotImplementedError("sim_to_real: the footholds are read on the corridor's stones only (not the arena or the stairs); the "
                                          "arena has the contact parts only (no edge factor or term, no sole randomization)")
            if self.s2r.factor_on and not any(sim_to_real_module.SIM_TO_REAL_TAG in t.tags for t in self.reward_spec.terms):
                raise ValueError(f"sim_to_real: the factor needs reward terms tagged {sim_to_real_module.SIM_TO_REAL_TAG!r}")
        self.sim_to_real_sole = (sim_to_real_module.sole_geoms(mj_model, self.body_indices.prefix)
                         if self.s2r is not None and self.s2r.sole_on else None)
        _fp = next((t for t in self.reward_spec.terms if t.name == "feet_phase"), None)
        self.gq_feet_phase = (float((_fp.params if _fp is not None else {}).get("swing_height", 0.08)),
                              float((_fp.params if _fp is not None else {}).get("tracking_sigma", 0.25)))
        self.gq_stance_half = bool((_fp.params if _fp is not None else {}).get("stance_half", False))
        self.feet_phase_support_gap = rewards_module.feet_phase_support_from_spec(self.reward_spec)
        self.self_spheres = self_collision_module.build_from_config(mj_model, config)
        if self.self_spheres is not None and self_collision_module.options_of(config.reward)["ref_exclude"]:
            raise NotImplementedError("penalty_self_collision ref_exclude reads a motion reference: the motion tracker only")
        self.box_task = (
            stairs_box_module.BoxTask.from_config(config, mj_model, self.robot_root_body, self.body_indices.prefix)
            if stairs_box_module.is_stairs_box(config)
            else None
        )
        if self.moving_stones is not None and self.box_task is not None:
            raise NotImplementedError("moving stones and the box task in one scene")
        # Box that is fixed to the torso
        self.carry_box = carry_box_module.CarryBoxSpec.from_config(config, mj_model) if carry_box_module.is_carry_box(config) else None
        if self.carry_box is not None and self.arena_spec is not None and abs(self.carry_box.ground_offset - self.arena_spec.pickup_offset) > 1e-6:
            raise ValueError(f"the box stands carry_box_ground_offset ({self.carry_box.ground_offset}) beyond the goal, the arena "
                             f"draws it arena_pickup_offset ({self.arena_spec.pickup_offset}) beyond: they must agree")
        if self.carry_box is not None and self.box_task is not None:
            raise NotImplementedError("the carried box and the staircase box task are separate tasks")
        # Free box that the robot picks up
        self.pickup = (pickup_module.PickupSpec.from_config(config, mj_model, tuple(self.dof_names), self.dt)
                       if pickup_module.is_pickup(config) else None)
        box_success = curriculum_module.tracking_penalty_spec(config).box_success
        if box_success != "off" and self.pickup is None:
            raise ValueError(f"tracking_penalty: box_success {box_success!r} is for the box tasks (a pickup command)")
        _tp_spec = curriculum_module.tracking_penalty_spec(config)
        if _tp_spec.lift_to_pass != "off" and self.pickup is None:
            raise ValueError(f"tracking_penalty: lift_to_pass {_tp_spec.lift_to_pass!r} is for the box tasks (a pickup command)")
        if _tp_spec.box_cap_margin is not None and (self.pickup is None or self.pickup.params.level_source != "pickup"):
            raise ValueError("tracking_penalty: box_cap_margin reads the box level, so it needs the box task with level_source 'pickup'")
        if box_success == "home":
            self.pickup = dataclasses.replace(self.pickup, home_box_latch=True)
        if self.pickup is not None and self.pickup.params.fit_mats and self.realism is None:
            raise ValueError("pickup.fit_mats fits the box onto the realism course's drawn mats (W / W2): the config has no realism scene")
        if self.pickup is not None and self.pickup.params.stone_rule_in_arena and self.arena_spec is None:
            raise ValueError("pickup.stone_rule_in_arena is for the arena (A): the corridor's stone rules need return_needs_way_out")
        if self.pickup is not None:
            if self.carry_box is not None or self.box_task is not None or (self.moving_stones is not None and self.arena_spec is None):
                raise NotImplementedError("the physical box (pickup) runs on the plain corridor or in the arena (no carried box, staircase box, "
                                          "or moving stones on the corridor)")
            self.pickup_torso_from_root = jnp.asarray(pickup_module.torso_from_root(mj_model, self.pickup, dict(robot_cfg.init_state.default_joint_angles)))
            for _on, _tag in ((self.pickup.params.carry_hold_sigma > 0.0, pickup_module.CARRY_HOLD_TAG),
                              (self.pickup.params.box_pay_cap > 0.0, pickup_module.BOX_CAPPED_TAG)):
                if _on and not any(_tag in term.tags for term in self.reward_spec.terms):
                    raise ValueError(f"pickup: carry_hold_sigma / box_pay_cap need reward terms tagged {_tag!r}")
            if self.pickup.params.penalty_factor_p0 > 0.0:
                rewards_module.check_penalty_factor(self.reward_spec)
            for _on, _tag in ((self.pickup.params.posture_general, pickup_module.PG_TAG), (self.pickup.params.upright_factor_tilt_sigma2 > 0.0, pickup_module.UF_TAG),
                              (self.pickup.params.arrival_factor or self.pickup.params.aag_sigma > 0.0 or self.pickup.params.srg_rate > 0.0
                               or pickup_module.rush_gates_on(self.pickup.params), pickup_module.AF_TAG), (self.pickup.params.walk_only, pickup_module.WO_TAG)):
                if _on and not any(_tag in term.tags for term in self.reward_spec.terms):
                    raise ValueError(f"pickup: posture_general / upright_factor_tilt_sigma2 / arrival_factor need reward terms tagged {_tag!r}")
            if self.pickup.params.sf_form and not any(pickup_module.STAGE_TAG in term.tags for term in self.reward_spec.terms):
                raise ValueError(f"pickup: sf_form needs reward terms tagged {pickup_module.STAGE_TAG!r}")
            pickup_module.activate(self.pickup.params, list(self.dof_names))
            if self.pickup.params.setdown_from_lift > 0.0 and self.arena_spec is not None:
                raise ValueError("pickup setdown_from_lift runs on the plain corridor, not in the arena: the arena's reset "
                                 "has no SETDOWN start")
            if (self.pickup.params.pick_from_arrival > 0.0 or self.pickup.params.pick_walk_share > 0.0) and self.arena_spec is not None:
                raise ValueError("pickup pick_from_arrival / pick_walk_share run on the plain corridor only for now: the arena has no port yet")
            if self.pickup.params.knocked_pick_share > 0.0 and (self.arena_spec is not None or type(self.terrain) is not terrain_module.CorridorTerrain):
                raise ValueError("pickup knocked_pick_share runs on the plain corridor (its far platform) only")
            if pickup_module.lp_approach_on(self.pickup.params) and self.arena_spec is not None:
                raise ValueError("pickup start_lp_mode 'failure' with approach starts runs on the plain corridor only for now")
            if self.pickup.params.start_fade_level > 0.0 and self.arena_spec is not None:
                raise ValueError("pickup start_fade_level runs on the corridor only")
            if self.pickup.params.start_lp and self.arena_spec is not None and self.pickup.params.setdown_from_lift > 0.0:
                raise ValueError("pickup start_lp in the arena: no SETDOWN starts there (setdown_from_lift)")
            if self.pickup.params.approach_start_probability > 0.0 and self.arena_spec is None and not isinstance(
                    self.terrain, terrain_module.CorridorTerrain):
                raise ValueError("pickup approach_start_probability runs on the stone corridor and in the arena: the stairs have no "
                                 "straight line to the box")
            if (self.pickup.params.approach_start_probability > 0.0 and self.arena_spec is not None
                    and self.pickup.params.approach_d_init < self.pickup.params.approach_d_cap):
                raise ValueError("pickup approach starts in the arena draw every distance at once: approach_d_init must be "
                                 "approach_d_cap (no curriculum there)")
        self.distractors = None
        if distractors_module.is_distracted(config):
            if self.arena_spec is None:
                raise NotImplementedError("distractor boxes need the arena (terrain_term TerrainArena)")
            self.distractors = distractors_module.Distractors.from_config(config, mj_model, self.carry_box, self.pickup)
        if self.arena_spec is not None and self.arena_spec.told_polar and self.distractors is not None:
            if 2.0 * self.arena_spec.goal_area_radius_max > self.distractors.separation + 1e-6:
                raise ValueError(f"a told area of radius up to {self.arena_spec.goal_area_radius_max} m can hold a distractor "
                                 f"{self.distractors.separation} m from the target: keep it at most half the separation")
        self.arena_told_eval = None  # None, as_trained, hidden, distractor
        self.termination_spec = terminations_module.termination_spec(config, self.dt)
        if "pk_carry_zone" in self.termination_spec.names:
            if getattr(self, "pickup", None) is None:
                raise ValueError("pk_carry_zone is the physical box's ending: it needs the corridor command's pickup_box")
            _cam_local, _cam_source = pickup_module.camera_mount_local(mj_model, self.pickup.torso)
            pickup_module.activate_camera(_cam_local)
            print(f"[pk_carry_zone] the head camera at {[round(v, 4) for v in _cam_local]} in the torso frame ({_cam_source})", flush=True)
        self.robot_capsules = None
        self.terminations_need_wall_touch = "wall_touch" in self.termination_spec.names
        self.terminations_need_pillar_touch = "pillar_touch" in self.termination_spec.names
        self.terminations_need_wrong_box = "wrong_box" in self.termination_spec.names
        self.terminations_need_box_touch = "box_touch" in self.termination_spec.names
        if (self.terminations_need_wrong_box or self.terminations_need_box_touch) != (self.distractors is not None) or (
                self.distractors is not None and not (self.terminations_need_wrong_box and self.terminations_need_box_touch)):
            raise ValueError("distractor boxes go with both the wrong_box and the box_touch terminations, and those with the boxes")
        if self.terminations_need_wall_touch or self.terminations_need_pillar_touch or self.terminations_need_box_touch:
            if not arena_module.is_arena(config):
                raise ValueError("the wall_touch and pillar_touch terminations are the arena's: no walls or pillars in this scene")
            self.robot_capsules = body_touch_module.RobotCapsules.from_model(mj_model, body_touch_module.robot_bodies(mj_model, self.robot_root_body))
        if arena_module.is_arena(config) and bool(getattr(config.terrain.terrain_term, "arena_walls_contact_free", False)) and not self.terminations_need_wall_touch:
            raise ValueError("arena_walls_contact_free without the wall_touch termination: the walls would be ghosts")
        if self.terminations_need_pillar_touch and self.pillars is None:
            raise ValueError("the pillar_touch termination needs pillars (terrain arena_pillar_slots)")
        if self.pillars is not None and not self.terminations_need_pillar_touch:
            raise ValueError("arena_pillar_slots without the pillar_touch termination: the pillars would be ghosts")
        self.terminations_need_feet_quat = any(term.name in terminations_module.FEET_QUAT_TERMS for term in self.termination_spec.terms)
        self.terminations_need_command_phase = terminations_module.needs_command_phase(self.termination_spec)
        self.terminations_need_home_distance = any(term.name in terminations_module.HOME_DISTANCE_TERMS for term in self.termination_spec.terms)
        self.terminations_need_command_phase = self.terminations_need_command_phase or self.terminations_need_home_distance
        self.terminations_need_corridor_heading = any(term.name in terminations_module.CORRIDOR_HEADING_TERMS for term in self.termination_spec.terms)
        self.termination_turned = next((term for term in self.termination_spec.terms if term.name in terminations_module.TURNED_TERMS), None)
        self.watchdog = watchdog_module.spec_from(self.termination_spec, robot_cfg.dof_names, robot_cfg.dof_effort_limit_list,
                                                  robot_cfg.dof_pos_lower_limit_list, robot_cfg.dof_pos_upper_limit_list,
                                                  robot_cfg.dof_vel_limit_list) if any(
            term.name in watchdog_module.TERMS for term in self.termination_spec.terms) else None
        self.watchdog_source = self.watchdog.torque_source if self.watchdog is not None else watchdog_module.SOURCE_APPLIED
        self.motor_thermal = motor_thermal_module.spec_from(dict(getattr(config.randomization, "reset_terms", None) or {}).get(
            motor_thermal_module.TERM), self.termination_spec.names, self.dof_names)
        for term in self.termination_spec.terms:
            if term.name == motor_thermal_module.TERM:
                motor_thermal_module.check_termination(term)
        self.wants_policy_mean = self.watchdog_source == watchdog_module.SOURCE_MEAN
        self.overhang = sole_overhang_module.spec_from_config(config)
        self.termination_overhang = next((term for term in self.termination_spec.terms if term.name == sole_overhang_module.TERMINATION_NAME), None)
        _oh_terms = [t.name for t in self.reward_spec.terms if t.name == sole_overhang_module.TERM_NAME]
        if self.overhang is None and (_oh_terms or self.termination_overhang is not None):
            raise ValueError(f"overhang: {sole_overhang_module.TERM_NAME} / {sole_overhang_module.TERMINATION_NAME} need the locomotion "
                             f"command's '{sole_overhang_module.OVERHANG_PARAM}' params")
        if self.overhang is not None and not self.sim_to_real_corridor:
            raise ValueError("overhang: the sole's overhang reads the corridor's stones (a corridor course)")
        self.clamp_edge_logs = bool(CLAMP_EDGE_LOGS)
        _reward_names = {term.name for term in self.reward_spec.terms}
        self.edge_log_penalties = tuple(t for t in sole_overhang_module.PENALTY_LOGS if t in _reward_names)
        self.side_margin = sole_side_module.spec_from_config(config)
        if self.side_margin is None and any(t.name == sole_side_module.TERM_NAME for t in self.reward_spec.terms):
            raise ValueError(f"side margin: {sole_side_module.TERM_NAME} needs the locomotion command's '{sole_side_module.SIDE_PARAM}' params")
        if self.side_margin is not None and not self.sim_to_real_corridor:
            raise ValueError("side margin: the sole's side margin reads the corridor's stones (a corridor course)")
        self.post_room = post_room_module.spec_from_config(config)
        _room_terms = [t.name for t in self.reward_spec.terms if post_room_module.term_uses_room(t)]
        if (self.post_room is None) != (not _room_terms):
            raise ValueError("post_room: the locomotion command's 'post_room' params and the post terms' post_room switch go together "
                             f"(params {self.post_room}, terms {_room_terms})")
        if self.post_room is not None and (self.side_margin is None or self.overhang is None or self.s2r is None):
            raise ValueError("post_room reads the side margin's stance stone, the overhang and sim_to_real's footholds (the locomotion "
                             "command's 'side_margin', 'overhang' and 'sim_to_real' params)")
        self.foothold_pay = foothold_pay_module.params_from_spec(self.reward_spec)
        if self.foothold_pay is not None and self.post_room is None:
            raise ValueError(f"{foothold_pay_module.TERM_NAME} reads the post room (the locomotion command's 'post_room' params)")
        if self.foothold_pay is not None and float(self.foothold_pay.pad) != float(self.overhang.pad):
            raise ValueError(f"{foothold_pay_module.TERM_NAME}: its pad {self.foothold_pay.pad} must be the overhang's {self.overhang.pad} (the room's)")
        self.touchdown_precision = touchdown_precision_module.params_from_spec(self.reward_spec, terrain_module.FIRST_STONE)
        if self.touchdown_precision is not None and self.post_room is None:
            raise ValueError(f"{touchdown_precision_module.TERM_NAME} reads the side measure (the locomotion command's 'post_room' params)")
        self.fast_touchdown = fast_touchdown_module.params_from_spec(self.reward_spec)
        if self.fast_touchdown is not None and self.post_room is None:
            raise ValueError(f"{fast_touchdown_module.TERM_NAME} reads the side measure's contact (the locomotion command's 'post_room' params)")
        self.calm_pace = calm_walk_module.pace_params_from_spec(self.reward_spec)
        self.calm_edge = calm_walk_module.edge_params_from_spec(self.reward_spec, terrain_module.FIRST_STONE)
        if self.calm_edge is not None and self.post_room is None:
            raise ValueError(f"{calm_walk_module.EDGE_TERM} reads the side measure (the locomotion command's 'post_room' params)")
        self.calm_range = calm_walk_module.range_params_from_spec(self.reward_spec, robot_cfg.dof_pos_lower_limit_list,
                                                               robot_cfg.dof_pos_upper_limit_list, np.asarray(self.default_dof_pos),
                                                               np.asarray(self.action_scales))
        _calm_loco = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
        self.rest_start_share = calm_walk_module.rest_start_share((_calm_loco.params or {}) if _calm_loco is not None else None)
        self.edge_price_approach = edge_price_module.params_from_spec(self.reward_spec, terrain_module.FIRST_STONE)
        if self.edge_price_approach is not None and self.post_room is None:
            raise ValueError(f"{edge_price_module.APPROACH_TERM} reads the side measure (the locomotion command's 'post_room' params)")
        self.edge_price_log = edge_price_module.log_on((_calm_loco.params or {}) if _calm_loco is not None else None)
        if self.edge_price_log and (self.calm_edge is None or self.post_room is None):
            raise ValueError(f"{edge_price_module.LOG_PARAM} reads B's touch-downs ({calm_walk_module.EDGE_TERM}) and the side measure")
        if self.pickup is not None and pickup_module.pick_stand_on(self.pickup.params) and self.post_room is None:
            raise ValueError("pickup.pick_stand_s reads the side measure's contact (the locomotion command's 'post_room' params)")
        self.torque_near_limit = torque_near_limit_module.params_from_spec(self.reward_spec, robot_cfg.dof_effort_limit_list)
        if self.torque_near_limit is not None and self.watchdog is not None and not np.array_equal(self.torque_near_limit.effort,
                                                                                                  self.watchdog.effort):
            raise ValueError(f"{torque_near_limit_module.TERM_NAME}: its effort limits must be the watchdog's")
        self.heat_price = heat_price_module.params_from_spec(self.reward_spec, self.motor_thermal)
        self.end_stop = end_stop_module.params_from_spec(self.reward_spec, robot_cfg.dof_names, robot_cfg.dof_pos_lower_limit_list,
                                                         robot_cfg.dof_pos_upper_limit_list)
        self.smooth = smooth_module.params_from_spec(self.reward_spec, np.asarray(self.p_gains), robot_cfg.dof_effort_limit_list,
                                                     robot_cfg.dof_vel_limit_list, np.asarray(self.action_scales), self.dt)
        self.pit_fall_endings = (pit_fall_module.endings(tuple(t.name for t in self.termination_spec.terms))
                                 if pit_fall_module.params_from_spec(self.reward_spec) is not None else None)
        self.progress_pay = progress_pay_module.params_from_spec(self.reward_spec)
        self.gf_floor = rewards_module.gait_factor_floor_from_config(config)
        if self.gf_floor is not None and rewards_module.gait_factor_from_config(config) is None:
            raise ValueError("gait factor: the floor needs the gf terms")
        self.gf_floors = rewards_module.gait_factor_floors_from_config(config)
        self.gf_box = rewards_module.gait_factor_box_from_config(config)
        if self.gf_box is not None:
            if rewards_module.gait_factor_from_config(config) is None:
                raise ValueError("gait factor: the box factor needs the gf terms")
            rewards_module.check_gait_factor_box(self.reward_spec, self.gf_box)
        self.torso_low = torso_height_module.params_from_spec(self.reward_spec)
        if self.torso_low is not None and (self.s2r is None or not self.sim_to_real_corridor):
            raise ValueError(f"{torso_height_module.TERM_NAME} needs sim_to_real's state on a corridor course (the locomotion command's 'sim_to_real')")
        self.max_episode_length = self.termination_spec.max_episode_length
        self.max_episode_length_s = float(sim_cfg.max_episode_length_s)
        self.episode_sum_names = tuple(f"rew_{term.name}" for term in self.reward_spec.terms) + tuple(
            f"raw_rew_{term.name}" for term in self.reward_spec.terms
        )
        curriculum_params = dict(getattr(config.curriculum, "params", None) or {}) if config.curriculum else {}
        base_average_episodes = float(curriculum_params.get("num_compute_average_epl", 1000))
        self.num_compute_average_epl = max(1, int(base_average_episodes * self.num_envs / 4096))
        if self.velocity is not None:
            if self.moving_stones is not None or self.carry_box is not None or self.box_task is not None or self.arena_spec is not None:
                raise NotImplementedError("the velocity field is its own scene: no moving stones, carried box, box task or arena")
            # The velocity task draws its own command, so this command stays at zero
            self.command_spec = commands_module.CommandSpec(goal_tolerance=0.0, heading_gain=0.0, max_linear_velocity=0.0,
                                                            max_yaw_velocity=0.0, wait_steps=0, backward_start_probability=None)
        else:
            self.command_spec = commands_module.command_spec(config, self.dt)
        self.depart_reward = self.command_spec.wait_departure_tau > 0.0
        self.return_pitch_rad = 0.0
        if config.observation is not None:
            for group_cfg in config.observation.groups.values():
                for term_name, term_cfg in group_cfg.terms.items():
                    if term_name == cameras_module.DEPTH_TERM and (getattr(term_cfg, "params", None) or {}).get("return_pitch_deg"):
                        self.return_pitch_rad = math.radians(float(term_cfg.params["return_pitch_deg"]))
        if self.return_pitch_rad and not self.command_spec.wait_on_goal:
            raise ValueError("return_pitch_deg turns the view at the count's end: it needs the goal command's wait_on_goal")
        if self.depart_reward and self.arena_spec is None and not self.command_spec.wait_on_goal:
            raise ValueError("wait_departure_tau needs wait_on_goal (the corridor's wait) or the arena's told wait")
        command_term = config.command.setup_terms.get("locomotion_command") if config.command is not None else None
        still_seconds = float(((command_term.params or {}) if command_term is not None else {}).get("return_after_still_seconds") or 0.0)
        self.return_still_steps = int(math.ceil(still_seconds / self.dt)) if still_seconds > 0.0 else 0
        if self.command_spec.success_end_steps is not None and (self.arena_spec is not None or self.box_task is not None):
            raise ValueError("end_at_success_seconds is the corridor command's success end; the arena and the box task have their own")
        if self.terminations_need_home_distance and (self.command_spec.success_end_steps is None or self.pickup is not None
                                                     or self.arena_spec is not None or self.box_task is not None):
            raise ValueError("left_home (the stay at home) needs the corridor command's success end (end_at_success_seconds) and no box task")
        if self.command_spec.wait_standoff > 0.0 and (self.arena_spec is not None or self.box_task is not None or self.velocity is not None):
            raise ValueError("wait_standoff is the corridor command's wait place; the arena, the box task and V have their own")
        if self.pickup is not None and self.pickup.params.pick_after_wait and (self.arena_spec is not None or self.command_spec.wait_standoff <= 0.0):
            raise ValueError("pickup pick_after_wait needs the corridor command's wait_standoff > 0 (and the plain corridor, not the arena)")
        self.gait_spec = commands_module.gait_spec(config, self.dt)
        self.corridor_spec = curriculum_module.corridor_spec(config, self.dt)
        self._corridor_replay = ((self.corridor_spec.replay_probability > 0.0 or self.corridor_spec.band_probability > 0.0)
                                 and not self.is_evaluating and self.velocity is None and self.corridor_spec.fixed_difficulty is None)
        self.length_spec = curriculum_module.length_curriculum_spec(config, self.dt)
        self.tracking_penalty_spec = curriculum_module.tracking_penalty_spec(config)
        self._box_end_lookup = None
        if self.tracking_penalty_spec.censor_far_box_failures:
            self._box_end_lookup = curriculum_module.box_end_lookup(self.termination_spec.names,
                                                                    tuple(t.is_timeout for t in self.termination_spec.terms))
            if self.pickup is None or not any(self._box_end_lookup):
                raise ValueError("tracking_penalty: censor_far_box_failures needs the box task (pickup) and its box endings")
        if self.s2r is not None and self.s2r.pf_p0 > 0.0:
            if self.pickup is not None or self.command_spec.return_walk_radius <= 0.0:
                raise ValueError("sim_to_real: pf_p0 needs the corridor walker's walk home (return_walk_radius), no box")
            rewards_module.check_penalty_factor(self.reward_spec)
        self.task_mix = task_mix_module.mix_spec(config)
        if self.task_mix is not None:
            self._check_task_mix()
        self.multi_task = multi_task_module.multi_task_spec(config, self.dt)
        if self.pickup is not None and self.pickup.params.place_home_mat and (self.arena_spec is not None or self.multi_task is not None):
            raise ValueError("pickup.place_home_mat is the corridor's box line: not the arena and not the multi-task union")
        self._home_backward = self.pickup is not None and self.pickup.params.home_backward
        if self._home_backward:
            self._check_home_backward()
        if (self.pickup is not None and self.pickup.params.set_small_squat_starts
                and (self.arena_spec is not None or self.multi_task is not None or self.task_mix is not None)):
            raise ValueError("pickup.set_small_squat_starts runs on the corridor's box reset: not the arena, the multi-task union or the task mix")
        self.termination_progress = next((t for t in self.termination_spec.terms if t.name == progress_rule_module.TERM_NAME), None)
        self.progress = (progress_rule_module.params_from_term(self.termination_progress.params)
                         if self.termination_progress is not None else None)
        self.termination_return = next((t for t in self.termination_spec.terms if t.name == return_window_module.TERM_NAME), None)
        self.return_window = (return_window_module.params_from_term(self.termination_return.params)
                              if self.termination_return is not None else None)
        if self.tracking_penalty_spec.censor_on_far_mat and self.progress is None and self.return_window is None:
            raise ValueError("tracking_penalty: censor_on_far_mat needs the progress rule (no_progress) or the return rule (return_timeout)")
        self.termination_handle = next((t for t in self.termination_spec.terms if t.name == handle_touch_module.TERM_NAME), None)
        if self.termination_progress is not None and self.termination_progress.is_timeout:
            raise ValueError("no_progress is a real termination (is_timeout false): a stall is a failure")
        if self.termination_handle is not None and self.termination_handle.is_timeout:
            raise ValueError("handle_touch is a real termination (is_timeout false)")
        if self.termination_return is not None and not self.termination_return.is_timeout:
            raise ValueError("return_timeout is a time-out (is_timeout true): it is bootstrapped and counts as a pass")
        if self.progress is not None or self.return_window is not None:
            if (self.arena_spec is not None or self.velocity is not None or self.box_task is not None or self.multi_task is not None
                    or self.realism is None):
                raise ValueError("no_progress and return_timeout are the realism corridor's rules (its start mat, commands.step's goal)")
            if self.pickup is not None and not self.pickup.params.place_home_mat:
                raise ValueError("no_progress and return_timeout on the box line need pickup.place_home_mat (the place on the home mat)")
        if self.return_window is not None and self.pickup is None and self.command_spec.success_end_steps is None:
            raise ValueError("return_timeout without the box needs the corridor's success end at home (end_at_success_seconds)")
        self.try_logs = self.progress is not None or self.return_window is not None
        self._init_outcome_rules()
        if self.pickup is not None and self.pickup.params.level_counts_reached and self.outcome_pick is None:
            raise ValueError("pickup.level_counts_reached needs the pick window (the termination term pick_timeout): its clock says "
                             "which home starts reached the box")
        self.handle_geoms = None
        if self.termination_handle is not None:
            if self.realism is None:
                raise ValueError("handle_touch reads realism's post handles (a realism course)")
            self.handle_geoms = handle_touch_module.handle_geoms(
                mj_model, self.body_indices.feet, np.concatenate([self.realism.handle_ids, self.realism.leg_ids]))
        if self.multi_task is not None:
            self._check_multi_task()
        self.random_start_margin = float(self.command_spec.random_start_margin)
        if self.random_start_margin > 0.0:
            if (self.velocity is not None or self.box_task is not None or self.pickup is not None or self.carry_box is not None
                    or self.arena_spec is not None or self.multi_task is not None
                    or type(self.terrain) not in (terrain_module.CorridorTerrain, realism_module.RealismTerrain)):
                raise NotImplementedError("commands.random_start_margin: the plain stone corridor only (S without a box)")
            self.start_platform_depth = float(config.terrain.terrain_term.platform_size)
            if not 0.0 < 2.0 * self.random_start_margin < self.start_platform_depth:
                raise ValueError(f"random_start_margin {self.random_start_margin} leaves no room on a {self.start_platform_depth} m platform")
        self.feet = feet_module.spec_from_config(config)
        _knees = feet_module.KNEE_NAMES
        self.feet_knees = tuple(self.dof_names.index(n) for n in _knees) if all(n in self.dof_names for n in _knees) else None
        self.feet_on = self.velocity is None and self.feet_knees is not None and len(self.body_indices.feet) == 2
        if self.feet is not None:
            if not self.feet_on:
                raise NotImplementedError("feet: the feet params need the legs of the corridor or arena tasks and G1's knees")
            if self.feet.factor_on and not any(feet_module.FEET_TAG in t.tags for t in self.reward_spec.terms):
                raise ValueError(f"feet: the factor needs reward terms tagged {feet_module.FEET_TAG!r}")
        self.feet_box = self.feet_on and self.pickup is not None and self.arena_spec is None
        self.feet_log_names = feet_module.log_names(self.feet_box) if self.feet_on else ()
        self.feet_win = self.feet_box
        self.feet_win_s = self.feet_on and self.pickup is None and self.arena_spec is None and self.multi_task is None
        self.feet_win = self.feet_win or self.feet_win_s
        self.feet_win_a = self.feet_on and self.pickup is not None and self.arena_spec is not None and self.multi_task is None
        self.feet_win = self.feet_win or self.feet_win_a
        self.feet_win_windows = (gait_log_module.ARENA_WINDOWS if self.feet_win_a else gait_log_module.NOBOX_WINDOWS
                                 if self.feet_win_s else gait_log_module.WINDOWS) if self.feet_win else ()
        self.feet_win_names = feet_module.win_log_names(self.feet_win_windows) if self.feet_win else ()
        _statics, _halves = getattr(self.terrain, "static_positions", None), getattr(self.terrain, "static_half_sizes", None)
        self.feet_home_edge_x = (float(_statics[1, 0] + _halves[1, 0]) if _statics is not None and _halves is not None
                                 else -math.inf)
        self.gait_factor = rewards_module.gait_factor_from_config(config)
        self.moving_pay = rewards_module.moving_pay_from_config(config)
        self.moving_pay_legs = rewards_module.moving_pay_legs_from_config(config)
        if self.moving_pay_legs == "out" and self.pickup is None:
            raise ValueError("moving pay: legs 'out' keys on the pick-up, so it needs the box task")
        self.moving_pay_turn = rewards_module.moving_pay_turn_from_config(config)
        self.moving_pay_min_told = rewards_module.moving_pay_min_told_from_config(config)
        self.moving_pay_follow = (rewards_module.moving_pay_follow_sigma(self.reward_spec)
                                  if self.moving_pay is not None and rewards_module.moving_pay_follow_from_config(config) else None)
        self.moving_pay_window = rewards_module.moving_pay_window_from_config(config) if self.moving_pay is not None else None
        self.moving_pay_window_alpha = None
        self.moving_pay_window_params: Dict[str, Any] = {}
        if self.moving_pay_window is not None:
            if self.moving_pay_follow is None:
                raise ValueError("moving pay: window_s needs follow true")
            self.moving_pay_window_alpha = rewards_module.moving_pay_window_alpha(self.moving_pay_window, float(self.dt))
            self.moving_pay_window_params = dict(next(t for t in self.reward_spec.terms if t.name == "tracking_lin_vel").params)
        if self.moving_pay_turn and not self.command_spec.return_turn:
            raise ValueError("moving pay: turn needs the return turn (command return_turn)")
        if (self.pickup is not None and self.pickup.params.pick_price_scale
                and not any("penalty_curriculum" in term.tags for term in self.reward_spec.terms)):
            raise ValueError("pickup: pick_price_scale scales the penalty_curriculum tag, so it needs terms with that tag")
        _moving_tagged = [term.name for term in self.reward_spec.terms if rewards_module.MOVING_PAY_TAG in term.tags]
        if (self.moving_pay is not None) != bool(_moving_tagged):
            raise ValueError(f"moving pay: the command's '{rewards_module.MOVING_PAY_PARAM}' param and the reward terms tagged "
                             f"{rewards_module.MOVING_PAY_TAG!r} come together (param {self.moving_pay}, tagged {_moving_tagged})")
        if self.gait_factor is not None:
            rewards_module.check_gait_factor(self.reward_spec, self.gait_factor)
        self.arms_band = self.pickup.params.arms_band if self.pickup is not None else ""
        if self.arms_band:
            pickup_module.check_arms_band(self.pickup.params, self.reward_spec, self.command_spec, self.arena_spec is not None,
                                          self.gait_factor)
        elif any(term.name in ("pose_arms_band", "sb_arms_band") for term in self.reward_spec.terms):
            raise ValueError("pose_arms_band / sb_arms_band need pickup.arms_band 'price'")
        self.posture_band = self.arms_band == "posture"
        self.posture_band_gf = pickup_module.posture_band_gf_terms(self.gait_factor) if self.posture_band else ()
        self.funnel_on = self.pickup is not None
        self.randomization_spec = randomization_module.randomization_spec(
            config, mj_model, self.terrain.box_geom_ids, self.num_dof
        )

        # Action delay
        self.randomize_ctrl_delay = self.randomization_spec.randomize_action_delay
        self.ctrl_delay_step_range = self.randomization_spec.action_delay_range
        self.action_queue_length = self.ctrl_delay_step_range[1] + 1
        self.substep_delay_max = int(self.randomization_spec.substep_delay_max)
        if self.substep_delay_max:
            self.action_queue_length = randomization_module.substep_queue_length(self.substep_delay_max, self.decimation)
        self.joint_lag = self.randomization_spec.joint_lag_ranges is not None
        self.joint_lag_length = randomization_module.joint_lag_length(self.randomization_spec, self.dt)
        if self.joint_lag and self.watchdog_source == watchdog_module.SOURCE_MEAN:
            raise NotImplementedError("randomize_joint_lag with watchdog_torque torque_source mean_action is not built")
        if self.joint_lag and self.substep_delay_max:
            raise NotImplementedError("randomize_joint_lag with setup_action_delay_buffers substep_delay_max > 0 is not built")
        self.init_hold = self.randomization_spec.init_hold_range is not None
        self.init_hold_box_home = self.init_hold and bool(getattr(self.randomization_spec, "init_hold_box_home_only", False))
        self.init_hold_keep_memory = self.init_hold and bool(getattr(self.randomization_spec, "init_hold_keep_memory", False))
        if self.init_hold_box_home and (self.pickup is None or self.box_task is not None or self.carry_box is not None
                                        or self.arena_spec is not None or self.multi_task is not None or self.velocity is not None):
            raise NotImplementedError("init_hold.box_home_only is built for the stepping stones box task (the corridor's pickup env) only")
        if self.init_hold and not self.init_hold_box_home and (
                self.pickup is not None or self.box_task is not None or self.carry_box is not None or self.arena_spec is not None
                or self.multi_task is not None or self.velocity is not None):
            raise NotImplementedError("init_hold is built for S without a box (the corridor's standing start); this env has another start")

        # Spawn
        spawn_cfg = config.terrain.terrain_term.spawn
        if float(getattr(spawn_cfg, "xy_offset_range", 0.0)) != 0.0:
            raise NotImplementedError(
                "terrain.spawn.xy_offset_range is nonzero; the spawn jitter is not ported (set it to 0)"
            )
        if bool(getattr(spawn_cfg, "query_terrain_height", False)):
            raise NotImplementedError(
                "terrain.spawn.query_terrain_height is on; spawning at the queried terrain height is not ported"
            )
        init_state = robot_cfg.init_state
        base_init = np.asarray(
            list(init_state.pos) + list(init_state.rot) + list(init_state.lin_vel) + list(init_state.ang_vel),
            dtype=np.float32,
        )
        if base_init.shape != (13,):
            raise ValueError(f"robot.init_state does not describe 13 root states, got {base_init.shape[0]}")
        self.init_root_pos = jnp.asarray(base_init[:3] + self.terrain.env_origin)
        self.init_root_z = float(base_init[2] + self.terrain.env_origin[2])
        self.init_root_quat = jnp.asarray(base_init[3:7])  # xyzw
        self.init_root_quat_mj = jnp.asarray(base_init[[6, 3, 4, 5]])  # wxyz
        self.env_origin = jnp.asarray(self.terrain.env_origin)
        self.goal_position = jnp.asarray(self.terrain.goal_position)
        self.qpos0 = jnp.asarray(np.asarray(mj_model.qpos0, dtype=np.float32))

        self.init_at_random_ep_len = bool(getattr(config.algo.config, "init_at_random_ep_len", False))

        # Observations
        self.observation_groups = observations.group_specs(config.observation)
        self.observation_groups = physics_target_module.bind(self.observation_groups, self.randomization_spec, self.dof_qvel_addrs)
        self.observation_groups = motor_thermal_module.bind(self.observation_groups, self.motor_thermal)
        self.gyro_bias = gyro_bias_module.spec_from_config(config)
        self.observation_groups = gyro_bias_module.bind(self.observation_groups, self.gyro_bias)
        self.dq_mean_steps = dq_mean_module.steps_from_config(config)
        self.obs_noise_ranged = observations.ranged_terms(self.observation_groups)
        self.observations_need_feet = any(term.name in observations.FEET_TERMS for group in self.observation_groups.values() for term in group.terms)
        self.observations_need_moving_stones = any(term.name in observations.MOVING_STONE_TERMS for group in self.observation_groups.values() for term in group.terms)
        if self.observations_need_moving_stones and self.moving_stones is None and type(self.terrain) is not terrain_module.CorridorTerrain:
            raise NotImplementedError(f"moving_stone_state reports the corridor's stone columns; {type(self.terrain).__name__} has none")
        self.observations_need_moving_near = any(term.name in observations.MOVING_NEAR_TERMS for group in self.observation_groups.values() for term in group.terms)
        self.observations_need_start_pose = any(term.name in observations.POSE_TERMS for group in self.observation_groups.values() for term in group.terms)
        self.odometer_self_start = _odometer_self_pose(config)
        observations.check_true_odometer_groups(self.observation_groups)
        self.observations_need_own_step = any(term.name in observations.ODOMETER_STEP_TERMS for group in self.observation_groups.values() for term in group.terms)
        _ff_on = (any(term.name == foot_force_module.OBS_TERM for group in self.observation_groups.values() for term in group.terms)
                  or any(t.name == foot_force_module.PENALTY_TERM for t in self.reward_spec.terms)
                  or (self.s2r is not None and self.s2r.foot_force > 0.0))
        self.foot_force = foot_force_module.foot_geoms(mj_model, self.body_indices.feet) if _ff_on else None
        self.ring = gear_ring_module.spec_from_config(config)
        if self.ring is not None:
            if len(self.body_indices.feet) != 2:
                raise ValueError("gear_ring: needs two feet (body_indices.feet)")
            self.ring_legs = gear_ring_module.leg_indices(self.dof_names)
            if self.ring.min_air_substeps < self.decimation:
                raise ValueError(f"gear_ring: min_air_substeps {self.ring.min_air_substeps} < the {self.decimation} substeps per control step (one "
                                 "kick draw per leg and control step)")
            self.ring_feet = self.foot_force if self.foot_force is not None else foot_force_module.foot_geoms(mj_model, self.body_indices.feet)
            _ring_group = self.observation_groups.get(gear_ring_module.GROUP)
            if _ring_group is None or not any(term.name in gear_ring_module.TERMS for term in _ring_group.terms):
                raise ValueError(f"gear_ring: the {gear_ring_module.GROUP} group reads none of {gear_ring_module.TERMS}")
        _ff_obs = [group.terms[foot_force_module.OBS_TERM] for group in config.observation.groups.values()
                   if foot_force_module.OBS_TERM in group.terms]
        self.foot_force_obs_params = dict(_ff_obs[0].params or {}) if _ff_obs else None
        self.unload_read = (foot_force_module.support_geoms(mj_model, self.pickup.box_geom, self.pickup.robot_geom)
                            if self.pickup is not None and self.pickup.unload else None)
        pickup_module.check_unload_obs(self.observation_groups, self.pickup)
        if (self.pickup is not None and self.pickup.params.box_set_mass == "bound"
                and pickup_module.MASS_BOUND_DOWN_TERM not in self.termination_spec.names):
            raise ValueError("pickup.box_set_mass 'bound' steps the mass bound down on the pick timeout's ending: it needs the "
                             f"termination term {pickup_module.MASS_BOUND_DOWN_TERM}")
        if self.observations_need_moving_near and self.moving_stones is None and type(self.terrain) is not terrain_module.CorridorTerrain:
            raise NotImplementedError(f"moving_stone_near reports the corridor's stone columns; {type(self.terrain).__name__} has none")
        if any(term.name in observations.TASK_MIX_TERMS for group in self.observation_groups.values() for term in group.terms):
            if self.task_mix is None or len(self.task_mix.coins()) != len(task_mix_module.COINS):
                raise ValueError("task_mix_flags reads all four S2-mix coins (mix_*_probability); configure every one")
        self.clip_observations = (
            None if config.observation.clip_observations is None else float(config.observation.clip_observations)
        )

        # Depth cameras
        self.cameras = cameras_module.depth_cameras(config, mj_model, config.observation, control_hz=1.0 / self.dt,
                                                    roles=camera_noise_module.terrain_roles(self.terrain),
                                                    evaluating=self.is_evaluating,
                                                    materials=self.realism.material_roles() if getattr(self, "realism", None) is not None else None)
        _box_clamp = cameras_module.box_near_clamp_rules(config.observation) if self.cameras else {}
        if _box_clamp:
            if getattr(self, "pickup", None) is None:
                raise ValueError(f"camera_depth {cameras_module.BOX_NEAR_CLAMP_PARAM} draws the carried box: it needs the box task (a pickup command)")
            for _name, _clamp_depth in sorted(_box_clamp.items()):
                if _name in self.cameras:
                    self.cameras[_name].set_box_near_clamp(mj_model, self.pickup.box_geom, _clamp_depth)
        self.blind = blind_stretch_module.from_cameras(self.cameras)
        if self.blind is not None and not hasattr(self.terrain, "box_geom_ids"):
            raise ValueError("depth_noise.blind_prob needs the corridor's posts (a boxes terrain)")
        self._camera_noise_scale_key = next((camera.noise.prefix + camera_noise_module.NOISE_SCALE_FIELD for camera in self.cameras.values()
                                             if camera.noise is not None and camera.noise.level_full > 0.0), None)
        self.box_view = None
        if getattr(self, "pickup", None) is not None and self.pickup.params.box_view_log:
            if not self.cameras:
                raise ValueError("pickup.box_view_log needs a depth camera (the head camera the box hides the ground from)")
            _bv_name = "head_depth" if "head_depth" in self.cameras else next(iter(self.cameras))
            _bv_stones = bool(self.pickup.params.box_view_stones)
            if _bv_stones and not hasattr(self.terrain, "box_geom_ids"):
                raise ValueError("pickup.box_view_stones needs the stone corridor's boxes (a terrain with box_geom_ids)")
            self.box_view = box_view_module.BoxView(self.cameras[_bv_name], mj_model, self.pickup.box_geom, self.robot_root_body,
                                                    self.pickup.params.box_view_worlds, self.pickup.params.box_view_every,
                                                    box_view_module.depth_d_max(config, _bv_name), stones=_bv_stones,
                                                    d_min=box_view_module.depth_d_min(config, _bv_name))

        # MJX model and data, put once outside jit
        self.mjx_model = mjx.put_model(mj_model, device=device, impl=impl)
        self.naconmax, self.njmax = self._contact_budgets(config, mj_model, naconmax, njmax)
        # The warp branch of make_data accepts only a mujoco.MjModel
        self.reference_data = mjx.make_data(
            mj_model, device=device, impl=impl, naconmax=self.naconmax, njmax=self.njmax
        )

    def _check_multi_task(self) -> None:
        if self.pickup is None or self.arena_spec is not None or self.task_mix is not None:
            raise ValueError("mt_box_probability: the multi-task union is the simple box on the plain corridor (no arena, no task mix)")
        if not self.command_spec.return_turn or self.termination_turned is None:
            raise ValueError("mt_box_probability needs the box task's return_turn and the 'turned' termination in the union")
        if self.pickup.params.pick_after_wait or self.pickup.params.approach_start_probability > 0.0 or self.pickup.params.start_lp:
            raise NotImplementedError("mt_box_probability: pick_after_wait, the approach starts and start_lp are not ported to the multi-task union")
        if self.tracking_penalty_spec.walk is None or self.command_spec.return_walk_radius <= 0.0 or self.pickup.params.sf_walk_rule != "box":
            raise ValueError("mt_box_probability needs the walk scale with the box rule and return_walk_radius")
        if self.tracking_penalty_spec.decide_at_arrival or self.tracking_penalty_spec.walk.test_legs != "both":
            raise NotImplementedError("mt_box_probability: decide_at_arrival and the walk-out test are not ported to the multi-task union")
        box_terms = [term.name for term in self.reward_spec.terms if term.name.startswith(("pk_", "sb_"))]
        untagged = [name for name in box_terms if name not in ("pk_steady",) and multi_task_module.TAG not in
                    next(term for term in self.reward_spec.terms if term.name == name).tags]
        if untagged:
            raise ValueError(f"mt_box_probability: the box terms {untagged} must carry the tag {multi_task_module.TAG!r}")

    def _check_task_mix(self) -> None:
        mix = self.task_mix
        if self.velocity is not None or self.arena_spec is not None or self.box_task is not None:
            raise NotImplementedError("The task mix's coins act on the corridor goal command (commands.step); the velocity field, the "
                                      "arena and the staircase box task run their own")
        if mix.forward_box is not None and not (self.command_spec.return_turn and self.carry_box is not None):
            raise ValueError(f"{task_mix_module.FORWARD_BOX_PARAM} needs the forward mode in the union: return_turn and carry_box")
        if mix.random_wait is not None and self.command_spec.wait_steps_max is None:
            raise ValueError(f"{task_mix_module.RANDOM_WAIT_PARAM} needs the random wait in the union: wait_seconds_max")
        if mix.random_length is not None:
            if type(self.terrain) is not terrain_module.CorridorTerrain or self.terrain.columns_min is None:
                raise ValueError(f"{task_mix_module.RANDOM_LENGTH_PARAM} needs the random length in the union: the corridor's "
                                 "corridor_stone_columns_min")
            if not self.terrain.columns_min <= mix.fixed_columns <= self.terrain.num_columns:
                raise ValueError(f"{task_mix_module.FIXED_COLUMNS_PARAM} ({mix.fixed_columns}) is outside the corridor's column "
                                 f"range [{self.terrain.columns_min}, {self.terrain.num_columns}]")
            if self.length_spec is not None:
                raise NotImplementedError(f"{task_mix_module.RANDOM_LENGTH_PARAM} with the length curriculum (length_start): "
                                          "a fixed-length episode at the frontier would move the level")
        if mix.moving_stones is not None and self.moving_stones is None:
            raise ValueError(f"{task_mix_module.MOVING_STONES_PARAM} needs the moving stones in the union: corridor_moving_stones")

    def _contact_budgets(
        self, config: Any, mj_model: mujoco.MjModel, naconmax: int | None, njmax: int | None
    ) -> tuple[int, int]:
        """Return (naconmax, njmax): naconmax is over all environments, njmax is per environment."""
        warp_cfg = getattr(config.simulator.config, "mujoco_warp", None) or MujocoWarpConfig()
        per_env = int(warp_cfg.nconmax_per_env)
        if naconmax is None:
            naconmax = per_env * self.num_envs
        if njmax is None:
            njmax = warp_cfg.njmax_per_env
            if njmax is None:
                njmax = max(per_env * 6, int(mj_model.nv) * 4)
        return int(naconmax), int(njmax)

    def _resolve_addresses(self) -> None:
        model = self.mj_model
        self.joint_prefix = self._joint_prefix()

        qpos_addrs, qvel_addrs = [], []
        for name in self.dof_names:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint_prefix + name)
            if joint_id == -1:
                raise ValueError(f"DOF joint '{self.joint_prefix + name}' not found in the model")
            qpos_addrs.append(int(model.jnt_qposadr[joint_id]))
            qvel_addrs.append(int(model.jnt_dofadr[joint_id]))
        self.dof_qpos_addrs = np.asarray(qpos_addrs)
        self.dof_qvel_addrs = np.asarray(qvel_addrs)

        free_joints = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free_joints) == 1:
            robot_free_joint = free_joints[0]
        else:
            # With a free object in the scene, take the free joint on the robot's root body
            body = int(model.jnt_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint_prefix + self.dof_names[0])])
            while int(model.body_parentid[body]) != 0:
                body = int(model.body_parentid[body])
            robot_free_joint = next((j for j in free_joints if int(model.jnt_bodyid[j]) == body), None)
            if robot_free_joint is None:
                raise NotImplementedError(f"no free joint on the robot's root body among the model's {len(free_joints)}")
        self.robot_root_body = int(model.jnt_bodyid[robot_free_joint])
        root_qpos = int(model.jnt_qposadr[robot_free_joint])
        root_qvel = int(model.jnt_dofadr[robot_free_joint])
        self.root_pos_slice = slice(root_qpos, root_qpos + 3)
        self.root_quat_slice = slice(root_qpos + 3, root_qpos + 7)
        self.root_lin_vel_slice = slice(root_qvel, root_qvel + 3)
        self.root_ang_vel_slice = slice(root_qvel + 3, root_qvel + 6)

        # Torques are written straight into ctrl, so the actuator order must equal the DOF order
        if model.nu != self.num_dof:
            raise NotImplementedError(f"model has {model.nu} actuators for {self.num_dof} DOFs")
        for index, name in enumerate(self.dof_names):
            actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.joint_prefix + name)
            if actuator_id != index:
                raise NotImplementedError(
                    f"actuator order does not match DOF order: '{name}' is actuator {actuator_id}, DOF {index}"
                )

    def _joint_prefix(self) -> str:
        first = self.dof_names[0]
        for candidate in ("", "robot_"):
            if mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, candidate + first) != -1:
                return candidate
        for joint_id in range(self.mj_model.njnt):
            name = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or ""
            if name.endswith(first):
                return name[: len(name) - len(first)]
        raise ValueError(f"no joint in the model matches DOF name '{first}'")

    def model_axes(self, mjx_model: mjx.Model) -> Any:
        """Return in_axes for a vmapped mjx call: 0 for per-environment model leaves, else None."""
        return jax.tree_util.tree_map(
            lambda leaf, like_leaf: 0 if jnp.ndim(leaf) == jnp.ndim(like_leaf) + 1 else None,
            mjx_model,
            self.mjx_model,
        )

    def _step_physics(self, mjx_model: mjx.Model, data: mjx.Data) -> mjx.Data:
        return jax.vmap(mjx.step, in_axes=(self.model_axes(mjx_model), 0))(mjx_model, data)

    def _forward_physics(self, mjx_model: mjx.Model, data: mjx.Data) -> mjx.Data:
        return jax.vmap(mjx.forward, in_axes=(self.model_axes(mjx_model), 0))(mjx_model, data)

    def _batch_data(self) -> mjx.Data:
        template = self.reference_data
        qpos = jnp.broadcast_to(template.qpos, (self.num_envs, *template.qpos.shape))
        # Batch by vmap, which keeps the Warp data's shared fields flat
        return jax.vmap(lambda world_qpos: template.replace(qpos=world_qpos))(qpos)

    def view(self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any]) -> RobotView:
        """Return the robot state that the observation terms read, in holosoma's conventions."""
        quat_mj = data.qpos[:, self.root_quat_slice]
        base_quat = quat_mj[:, jnp.array([1, 2, 3, 0])]
        ang_vel_body = data.qvel[:, self.root_ang_vel_slice]
        view = RobotView(
            root_pos=data.qpos[:, self.root_pos_slice],
            base_quat=base_quat,
            lin_vel_world=data.qvel[:, self.root_lin_vel_slice],
            ang_vel_world=observations.quat_rotate(base_quat, ang_vel_body),
            dof_pos=data.qpos[:, self.dof_qpos_addrs],
            dof_vel=data.qvel[:, self.dof_qvel_addrs],
            default_dof_pos=internal_state["default_dof_pos"],
            terrain_height=self.terrain.height_query(mjx_model, self.num_envs),
        )
        if self.observations_need_feet:
            view = dataclasses.replace(view, feet_pos=rewards_module.body_pose(data, self.body_indices.feet)[0])
        if self.observations_need_moving_stones:
            view = dataclasses.replace(view, moving_stones=self._moving_stone_swing(internal_state))
        if self.observations_need_moving_near:
            view = dataclasses.replace(view, moving_stones_near=self._moving_stone_near(mjx_model, internal_state, view.root_pos))
        if self.pickup is not None:
            box = pickup_module.compute_view(self.pickup, data, internal_state, view.root_pos, quat_mj, internal_state[commands_module.PHASE_KEY],
                                             pick_open=self._pick_open(internal_state))
            return dataclasses.replace(view, box=box)
        if self.box_task is None:
            return view
        box = self.box_task.context(data, view.root_pos, base_quat, view.terrain_height, internal_state)
        return dataclasses.replace(view, box=box)

    def _moving_stone_swing(self, internal_state: Dict[str, Any]) -> jax.Array:
        """Return each stone column's offset and sideways velocity. Shape [num_envs, columns, 2]."""
        if self.moving_stones is None:
            return jnp.zeros((self.num_envs, self.terrain.num_columns, 2), dtype=jnp.float32)
        return self.moving_stones.swing(moving_stones_module.MovingStones.from_internal_state(internal_state))

    def _moving_stone_near(self, mjx_model: mjx.Model, internal_state: Dict[str, Any], root_pos: jax.Array) -> jax.Array:
        """Return the moving-stone target centred on the robot. Shape [num_envs, 5, 4]."""
        if self.moving_stones is None:
            return jnp.zeros((self.num_envs, len(moving_stones_module.NEAR_WINDOW), moving_stones_module.NEAR_PER_COLUMN), dtype=jnp.float32)
        return self.moving_stones.near(moving_stones_module.MovingStones.from_internal_state(internal_state),
                                       self.moving_stones.stone_x(mjx_model, self.num_envs),
                                       self.terrain.column_count(mjx_model, self.num_envs), root_pos[:, 0])

    def _applied_penalty_scale(self, internal_state: Dict[str, Any]) -> jax.Array:
        return curriculum_module.applied_penalty_scale(self.tracking_penalty_spec, internal_state[curriculum_module.PENALTY_SCALE_KEY])

    def _log_posture_band(self, internal_state: Dict[str, Any], band: jax.Array, scales: Dict[str, jax.Array] | None,
                          reward: Any, uf: jax.Array | None) -> None:
        base = scales if scales is not None else rewards_module.tag_scales(internal_state)
        walk_tag = rewards_module.GF_WALK_TAG if self.gait_factor is not None else pickup_module.UF_TAG
        term = next((t for t in self.reward_spec.terms if walk_tag in t.tags), None)
        factor = jnp.ones((self.num_envs,))
        for tag in (term.tags if term is not None else ()):
            if tag in base and tag != rewards_module.MOVING_PAY_TAG:
                factor = factor * base[tag]
        if term is not None and rewards_module.GF_WALK_TAG in term.tags and self.gait_factor is not None:
            factor = factor * reward.gf_factor
        count = jnp.sum(band.astype(jnp.float32))
        internal_state[PFB_LOG_KEYS[0]] = (count / self.num_envs).astype(jnp.float32)
        values = (factor, reward.gf_factor, uf if uf is not None else jnp.ones((self.num_envs,)))
        for key, value in zip(PFB_LOG_KEYS[1:], values):
            internal_state[key] = jnp.where(count > 0.0, jnp.sum(jnp.where(band, value, 0.0)) / jnp.maximum(count, 1.0),
                                            1.0).astype(jnp.float32)

    def _tag_scales(self, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        scales = rewards_module.tag_scales(internal_state)
        if self.tracking_penalty_spec.penalty_floor > 0.0 and "penalty_curriculum" in scales:
            scales = {**scales, "penalty_curriculum": self._applied_penalty_scale(internal_state)}
        return scales

    def raw_observation_terms(
        self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any]
    ) -> Dict[str, Dict[str, jax.Array]]:
        """Return the raw value of every term per group, before noise, scale and clipping."""
        if self.tracking_penalty_spec.penalty_floor > 0.0 and curriculum_module.PENALTY_SCALE_KEY in internal_state:
            # Show the applied penalty scale in the penalty_scale observation
            internal_state = {**internal_state, curriculum_module.PENALTY_SCALE_KEY: self._applied_penalty_scale(internal_state)}
        view = self.view(mjx_model, data, internal_state)
        biased = None
        if sim_to_real_module.DOF_BIAS_KEY in internal_state:
            # The actor reads the biased encoders, the critic the true joint angles
            biased = dataclasses.replace(view, dof_pos=view.dof_pos + internal_state[sim_to_real_module.DOF_BIAS_KEY])
        raw = {
            name: observations.compute_terms(group, biased if (biased is not None and name == "actor_obs") else view, internal_state)
            for name, group in self.observation_groups.items()
        }
        if self.dq_mean_steps:
            actor_terms = dict(raw[dq_mean_module.GROUP])
            actor_terms[dq_mean_module.TERM] = dq_mean_module.value(
                internal_state[dq_mean_module.KEY], self._dq_mean_q(view.dof_pos, internal_state), self.dq_mean_steps, self.dt)
            raw = {**raw, dq_mean_module.GROUP: actor_terms}
        if self.multi_task is not None:
            box = internal_state[multi_task_module.BOX_KEY][:, None]
            raw = {name: {term: (jnp.where(box, value, 0.0) if term in multi_task_module.BOX_OBS_TERMS else value)
                          for term, value in terms.items()} for name, terms in raw.items()}
        return raw

    def _dq_mean_q(self, dof_pos: jax.Array, internal_state: Dict[str, Any]) -> jax.Array:
        """Return the joint angles as the encoder reads them, for the mean joint speed."""
        if self.ring is not None:
            return dof_pos + gear_ring_module.additive(internal_state, self.ring_legs, self.num_dof)[gear_ring_module.TERMS[0]]
        return dof_pos

    def observe(
        self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any], key: jax.Array
    ) -> Dict[str, jax.Array]:
        raw = self.raw_observation_terms(mjx_model, data, internal_state)
        keys = jax.random.split(key, len(self.observation_groups))
        draws = observations.noise_std_draws(self.observation_groups, raw, internal_state) if self.obs_noise_ranged else {}
        if self.ring is not None:
            ring_add = gear_ring_module.additive(internal_state, self.ring_legs, self.num_dof)
            if self.dq_mean_steps:
                # The mean joint speed already holds the gear ring
                ring_add = {name: value for name, value in ring_add.items() if name != dq_mean_module.TERM}
            return {
                name: observations.assemble(group, raw[name], keys[index], self.clip_observations, draws.get(name),
                                            additive=ring_add if name == gear_ring_module.GROUP else None)
                for index, (name, group) in enumerate(sorted(self.observation_groups.items()))
            }
        return {
            name: observations.assemble(group, raw[name], keys[index], self.clip_observations, draws.get(name))
            for index, (name, group) in enumerate(sorted(self.observation_groups.items()))
        }

    def apply_terrain(
        self, mjx_model: mjx.Model, data: mjx.Data, difficulty: jax.Array, key: jax.Array, column_limit: jax.Array | None = None,
        random_length: jax.Array | None = None,
    ) -> tuple[mjx.Model, mjx.Data]:
        """Generate the terrain of every environment and write it into the model and the data.

        Shapes: difficulty and column_limit [num_envs], random_length [num_envs] bool."""
        stone_key, path_key = jax.random.split(key)
        if random_length is None:
            positions, half_sizes = self.terrain.generate(
                difficulty,
                self.terrain.sample_noise(stone_key, self.num_envs),
                self.terrain.sample_path_noise(path_key, self.num_envs),
                **({} if column_limit is None else {"column_limit": column_limit}),
            )
        else:
            noise = self.terrain.sample_noise(stone_key, self.num_envs)
            path_noise = self.terrain.sample_path_noise(path_key, self.num_envs)
            drawn = self.terrain.draw_column_count(path_noise, column_limit)
            positions, half_sizes = self.terrain.generate(
                difficulty, noise, path_noise, **({} if column_limit is None else {"column_limit": column_limit}),
                column_count=jnp.where(random_length, drawn, jnp.int32(self.task_mix.fixed_columns)),
            )
        return self.terrain.write_model(mjx_model, positions, half_sizes), self.terrain.write_geom_xpos(data, positions)

    def apply_arena_terrain(
        self, mjx_model: mjx.Model, data: mjx.Data, difficulty: jax.Array, key: jax.Array, column_limit: jax.Array | None = None
    ) -> tuple[mjx.Model, mjx.Data, arena_module.ArenaLayout]:
        stone_key, path_key = jax.random.split(key)
        room_key = jax.random.fold_in(key, 2)
        extra = {} if column_limit is None else {"column_limit": column_limit}
        if self.terrain.two_floors:
            extra["floor_noise"] = self.terrain.sample_floor_noise(jax.random.fold_in(key, 3), self.num_envs)
        if getattr(self.terrain, "topology", None) is not None:
            extra["topology_noise"] = self.terrain.sample_topology_noise(jax.random.fold_in(key, 4), self.num_envs)
        positions, half_sizes, yaws, layout = self.terrain.generate(
            difficulty,
            self.terrain.sample_noise(stone_key, self.num_envs),
            self.terrain.sample_path_noise(path_key, self.num_envs),
            self.terrain.sample_room_noise(room_key, self.num_envs),
            **extra,
        )
        mjx_model = self.terrain.write_model(mjx_model, positions, half_sizes, yaws)
        return mjx_model, self.terrain.write_geom_xpos(data, positions, yaws), layout

    def _check_waypoint_command_published(self, internal_state: Dict[str, Any]) -> None:
        if self.command_spec.waypoint_lookahead is None:
            return
        if commands_module.WAYPOINT_COMMANDS_KEY not in internal_state:
            raise AssertionError(
                f"waypoint_lookahead is set but {commands_module.WAYPOINT_COMMANDS_KEY!r} is not in internal_state; "
                "the reward would silently track the platform command instead of the stone path"
            )

    def initial_internal_state(self, dr_key: jax.Array) -> Dict[str, Any]:
        """Return internal_state at its start values, with every key that the scan carry needs."""
        corridor = curriculum_module.init_corridor(self.corridor_spec, self.num_envs)
        penalty = curriculum_module.init_tracking_penalty(self.tracking_penalty_spec, self.num_envs)
        return {
            "actions": jnp.zeros((self.num_envs, self.dim_actions)),
            "prev_actions": jnp.zeros((self.num_envs, self.dim_actions)),
            "joint_actions": jnp.zeros((self.num_envs, self.num_dof)),
            "memory_actions": jnp.zeros((self.num_envs, self.memory_action_dim)),
            "action_queue": jnp.zeros((self.num_envs, self.action_queue_length, self.num_dof)),
            **({watchdog_module.MEAN_QUEUE_KEY: jnp.zeros((self.num_envs, self.action_queue_length, self.num_dof))}
               if self._watchdog_mean_queue else {}),
            "action_delay_idx": jnp.zeros((self.num_envs,), dtype=jnp.int32),
            **({randomization_module.ACTION_DELAY_SUBSTEPS_KEY: jnp.zeros((self.num_envs,), dtype=jnp.int32)} if self.substep_delay_max else {}),
            **({randomization_module.JOINT_LAG_KEY: jnp.zeros((self.num_envs, self.num_dof)),
                randomization_module.JOINT_LAG_QUEUE_KEY: jnp.zeros((self.num_envs, self.joint_lag_length, self.num_dof))}
               if self.joint_lag else {}),
            **({randomization_module.INIT_HOLD_LEFT_KEY: jnp.zeros((self.num_envs,), dtype=jnp.int32),
                randomization_module.INIT_HOLD_END_KEY: jnp.zeros((self.num_envs,), dtype=bool)} if self.init_hold else {}),
            "torques": jnp.zeros((self.num_envs, self.num_dof)),
            "default_dof_pos": jnp.broadcast_to(self.default_dof_pos, (self.num_envs, self.num_dof)),
            "kp_scale": jnp.ones((self.num_envs, self.num_dof)),
            "kd_scale": jnp.ones((self.num_envs, self.num_dof)),
            **({randomization_module.TORQUE_LIMIT_SCALE_KEY: jnp.ones((self.num_envs, self.num_dof))}
               if self.randomization_spec.torque_limit_factor_range is not None else {}),
            "episode_length": jnp.zeros((self.num_envs,), dtype=jnp.int32),
            **({terminations_module.TURNED_STEPS_KEY: jnp.zeros((self.num_envs,), dtype=jnp.int32)} if self.termination_turned is not None else {}),
            **(watchdog_module.initial_state(self.watchdog, self.num_envs) if self.watchdog is not None else {}),
            **(motor_thermal_module.initial_state(self.motor_thermal, self.num_envs) if self.motor_thermal is not None else {}),
            **({gyro_bias_module.GYRO_BIAS_KEY: gyro_bias_module.initial(self.num_envs)} if self.gyro_bias is not None else {}),
            **(gear_ring_module.initial_state(self.ring, self.num_envs, self.sim_dt) if self.ring is not None else {}),
            **(dq_mean_module.initial_state(self.dq_mean_steps, self.num_envs, self.num_dof) if self.dq_mean_steps else {}),
            **({observations.NOISE_EPISODE_KEY: jnp.zeros((self.num_envs, 2), dtype=jnp.uint32)} if self.obs_noise_ranged else {}),
            **({RETURN_STILL_KEY: jnp.zeros((self.num_envs,), dtype=jnp.int32)} if self.return_still_steps > 0 else {}),
            # A scalar, so merge_done leaves it alone
            "average_episode_length": jnp.zeros(()),
            "reward_clamped_share": jnp.zeros(()),
            **{key: jnp.zeros(()) for key in gait_log_module.clamp_log_keys(self.pickup is not None)},
            **({key: jnp.zeros(()) for key in SF_LOG_KEYS} if self.pickup is not None and self.pickup.params.sf_form else {}),
            **({key: jnp.zeros(()) for key in AL_LOG_KEYS} if self.pickup is not None and self.pickup.params.approach_log else {}),
            **(box_view_module.initial_state(self.box_view.stones) if self.box_view is not None else {}),
            **({pickup_module.AF_SUM_V_KEY: jnp.zeros((self.num_envs,)), pickup_module.AF_SUM_T_KEY: jnp.zeros((self.num_envs,)),
                pickup_module.AF_COUNT_KEY: jnp.zeros((self.num_envs,)), pickup_module.AF_FACTOR_KEY: jnp.ones((self.num_envs,))}
               if self.pickup is not None and (self.pickup.params.arrival_factor or self.pickup.params.aag_sigma > 0.0
                                               or self.pickup.params.srg_rate > 0.0 or pickup_module.rush_gates_on(self.pickup.params)
                                               or self.pickup.params.rrg_ratio > 0.0 or self.pickup.params.srgr_rate > 0.0
                                               or self.pickup.params.cmg_sigma > 0.0) else {}),
            **({pickup_module.SR_CONTACT_KEY: jnp.ones((self.num_envs, 2), dtype=bool), pickup_module.SR_TD_KEY: jnp.zeros((self.num_envs,)),
                pickup_module.SR_T_KEY: jnp.zeros((self.num_envs,))}
               if self.pickup is not None and pickup_module.band_steps_on(self.pickup.params) else {}),
            **({**{key: jnp.zeros((self.num_envs,)) for key in (pickup_module.CM_NEAR_SUM_KEY, pickup_module.CM_NEAR_N_KEY,
                                                                 pickup_module.CM_FAR_SUM_KEY, pickup_module.CM_FAR_N_KEY)},
                **{key: jnp.zeros(()) for key in CM_LOG_KEYS}}
               if self.pickup is not None and self.pickup.params.cmg_sigma > 0.0 else {}),
            **({pickup_module.RS_N_KEY: jnp.zeros((self.num_envs, 2)), pickup_module.RS_APEX_KEY: jnp.zeros((self.num_envs, 2)),
                pickup_module.RS_LIFTED_KEY: jnp.zeros((self.num_envs, 2), dtype=bool), pickup_module.RS_TD_KEY: jnp.zeros((self.num_envs,))}
               if self.pickup is not None and self.pickup.params.srgr_rate > 0.0 else {}),
            **({pickup_module.RR_TD_FAR_KEY: jnp.zeros((self.num_envs,)), pickup_module.RR_T_FAR_KEY: jnp.zeros((self.num_envs,))}
               if self.pickup is not None and self.pickup.params.rrg_ratio > 0.0 else {}),
            **({AL_RATE_KEY: jnp.zeros(())} if self.pickup is not None and self.pickup.params.approach_log else {}),
            **({pickup_module.RG_AIR_KEY: jnp.zeros((self.num_envs, 2)), pickup_module.RG_LIFT_KEY: jnp.zeros((self.num_envs, 2, 2)),
                pickup_module.RG_SEEN_KEY: jnp.zeros((self.num_envs, 2), dtype=bool),
                pickup_module.RG_LEN_SUM_KEY: jnp.zeros((self.num_envs,)), pickup_module.RG_SWING_SUM_KEY: jnp.zeros((self.num_envs,)),
                **({key: jnp.zeros(()) for key in AL_STEP_KEYS} if self.pickup.params.approach_log else {})}
               if self.pickup is not None and (pickup_module.rush_gates_on(self.pickup.params) or self.pickup.params.approach_log) else {}),
            **({pickup_module.AAG_SUM_KEY: jnp.zeros((self.num_envs,)), pickup_module.AAG_COUNT_KEY: jnp.zeros((self.num_envs,))}
               if self.pickup is not None and self.pickup.params.aag_sigma > 0.0 else {}),
            **({AL_ARM_KEY: jnp.zeros(())} if self.pickup is not None and self.pickup.params.approach_log else {}),
            **({pickup_module.RF_MATCH_KEY: jnp.ones((self.num_envs,)), **{key: jnp.zeros(()) for key in RF_LOG_KEYS}}
               if self.pickup is not None and self.pickup.params.rf_full > 0.0 else {}),
            **({key: jnp.zeros(()) for key in SF_TASK_LOG_KEYS} if self.pickup is not None and self.pickup.params.sf_task else {}),
            **({key: jnp.zeros(()) for key in PF_LOG_KEYS} if self.pickup is not None and self.pickup.params.penalty_factor_p0 > 0.0 else {}),
            **({GF_FACTOR_KEY: jnp.ones(()), GF_RATE_KEY: jnp.zeros(())} if self.gait_factor is not None else {}),
            **({GF_BOX_FACTOR_KEY: jnp.ones(())} if self.gf_box is not None else {}),
            **({rewards_module.MOVING_PAY_FACTOR_SUM_KEY: jnp.zeros(()), rewards_module.MOVING_PAY_MOVING_KEY: jnp.zeros(())}
               if self.moving_pay_follow is not None else {}),
            **({rewards_module.MOVING_PAY_EMA_KEY: jnp.zeros((self.num_envs, 2)), rewards_module.MOVING_PAY_GATE_SUM_KEY: jnp.zeros(())}
               if self.moving_pay_window is not None else {}),
            **({rewards_module.FEET_SUPPORT_KEY: jnp.full((self.num_envs, 2), rewards_module.FEET_SUPPORT_UNSET),
                rewards_module.FEET_SUPPORT_HEIGHT_KEY: jnp.zeros((self.num_envs, 2))}
               if self.feet_phase_support_gap is not None else {}),
            **({key: jnp.zeros(()) if key == PFB_LOG_KEYS[0] else jnp.ones(()) for key in PFB_LOG_KEYS} if self.posture_band else {}),
            "gait_freq": jnp.full((self.num_envs, 1), self.gait_spec.mean_gait_freq),
            "phase_dt": jnp.zeros((self.num_envs, 1)),
            "phase_offset": jnp.zeros((self.num_envs, 2)),
            "gait_phase": jnp.zeros((self.num_envs, 2)),
            **commands_module.CommandState(
                commands=jnp.zeros((self.num_envs, 3)),
                phase=jnp.zeros((self.num_envs,), dtype=jnp.int32),
                wait_steps=jnp.zeros((self.num_envs,), dtype=jnp.int32),
                goal_position=jnp.broadcast_to(self.goal_position, (self.num_envs, 3)),
                start_position=jnp.broadcast_to(self.env_origin, (self.num_envs, 3)),
                corridor_heading=jnp.zeros((self.num_envs,)),
                started_backward=jnp.zeros((self.num_envs,), dtype=bool),
                distance_to_goal=jnp.zeros((self.num_envs,)),
                waypoint_commands=jnp.zeros((self.num_envs, 3)),
                wait_target=(
                    None if self.command_spec.wait_steps_max is None
                    else jnp.full((self.num_envs,), self.command_spec.wait_steps, dtype=jnp.int32)
                ),
                turned=jnp.zeros((self.num_envs,), dtype=bool) if self.command_spec.return_turn else None,
                turn_sign=jnp.zeros((self.num_envs,)) if self.command_spec.return_turn else None,
                home_steps=(jnp.zeros((self.num_envs,), dtype=jnp.int32)
                            if self.command_spec.success_end_steps is not None else None),
                home_target=(jnp.full((self.num_envs,), self.command_spec.success_end_steps, dtype=jnp.int32)
                             if self.command_spec.success_end_steps_max is not None else None),
                turn_active=(jnp.ones((self.num_envs,), dtype=bool)
                             if self.task_mix is not None and self.task_mix.forward_box is not None
                             else jnp.zeros((self.num_envs,), dtype=bool) if self._home_backward else None),
            ).to_internal_state(),
            **corridor.to_internal_state(),
            **(
                {curriculum_module.LENGTH_LEVEL_KEY: curriculum_module.init_length_level(self.length_spec, self.num_envs)}
                if self.length_spec is not None else {}
            ),
            **penalty.to_internal_state(),
            **curriculum_module.init_walk_penalty(self.tracking_penalty_spec, self.num_envs),
            **curriculum_module.init_late_ramp(self.tracking_penalty_spec),
            **curriculum_module.init_wait_steps(self.tracking_penalty_spec, self.num_envs),
            **curriculum_module.init_box_success_split(self.tracking_penalty_spec),
            **curriculum_module.init_pass_split(),
            **({curriculum_module.CENSORED_SHARE_KEY: jnp.zeros(())} if self._box_end_lookup is not None else {}),
            **(funnel_module.init(self.num_envs) if self.funnel_on else {}),
            **({FAR_GOAL_KEY: jnp.zeros((self.num_envs, 2))} if self.command_spec.return_walk_radius > 0.0 else {}),
            **({self_collision_module.SELF_CONTACT_KEY: jnp.zeros((self.num_envs,)),
                self_collision_module.SELF_CONTACT_CLASS_KEY: jnp.zeros((self.num_envs, len(self_collision_module.CLASS_NAMES)))}
               if self.self_spheres is not None else {}),
            **(self._departure_fresh_state() if self.depart_reward else {}),
            **(sim_to_real_module.initial_state(self.num_envs, self.s2r, self.num_dof) if self.s2r is not None else {}),
            **(foot_force_module.initial_state(self.num_envs) if self.foot_force is not None else {}),
            **(sole_overhang_module.initial_state(self.num_envs) if self.overhang is not None else {}),
            **(gait_log_module.clamp_amount_state(self.overhang is not None) if self.clamp_edge_logs else {}),
            **(sole_overhang_module.initial_log_state(self.num_envs, self.edge_log_penalties)
               if self.overhang is not None and self.clamp_edge_logs else {}),
            **(sole_side_module.initial_state(self.num_envs) if self.side_margin is not None else {}),
            **(post_room_module.initial_state(self.num_envs) if self.post_room is not None else {}),
            **(foothold_pay_module.initial_state(self.num_envs) if self.foothold_pay is not None else {}),
            **(touchdown_precision_module.initial_state(self.num_envs, len(self.terrain.box_geom_ids))
               if self.touchdown_precision is not None else {}),
            **(fast_touchdown_module.initial_state(self.num_envs) if self.fast_touchdown is not None else {}),
            **(calm_walk_module.pace_initial_state(self.num_envs) if self.calm_pace is not None else {}),
            **(calm_walk_module.edge_initial_state(self.num_envs) if self.calm_edge is not None else {}),
            **(calm_walk_module.range_initial_state(self.num_envs) if self.calm_range is not None else {}),
            **(edge_price_module.approach_initial_state(self.num_envs) if self.edge_price_approach is not None else {}),
            **(edge_price_module.log_initial_state(self.num_envs) if self.edge_price_log else {}),
            **(pickup_module.pick_stand_initial(self.num_envs) if self.pickup is not None and pickup_module.pick_stand_on(self.pickup.params) else {}),
            **(pit_fall_module.initial_state(self.num_envs) if self.pit_fall_endings is not None else {}),
            **(torque_near_limit_module.initial_state(self.num_envs, self.torque_near_limit)
               if self.torque_near_limit is not None else {}),
            **(heat_price_module.initial_state(self.num_envs) if self.heat_price is not None else {}),
            **(end_stop_module.initial_state(self.num_envs) if self.end_stop is not None else {}),
            **(smooth_module.initial_state(self.num_envs) if self.smooth is not None else {}),
            **(progress_pay_module.initial_state(self.num_envs) if self.progress_pay is not None else {}),
            **(progress_rule_module.initial_state(self.num_envs) if self.progress is not None else {}),
            **(return_window_module.initial_state(self.num_envs) if self.return_window is not None else {}),
            **(try_logs_module.acc_state() if self.try_logs else {}),
            **(outcome_rules_module.initial_state(self.num_envs, self.outcome_pick is not None, self.outcome_home is not None, self.outcome_depart is not None,
                                                     self.outcome_pick is not None and self.outcome_pick.start == "stand") if self.outcome_on else {}),
            **(wait_band_module.initial_state(self.num_envs) if self.outcome_band else {}),
            **(torso_height_module.initial_state(self.num_envs) if self.torso_low is not None else {}),
            **(feet_module.initial_state(self.num_envs, len(self.feet_log_names), self.feet is not None, len(self.feet_win_names))
               if self.feet_on else {}),
            **randomization_module.init_state(dr_key, self.num_envs),
            **{
                key: value
                for camera in self.cameras.values()
                for key, value in camera.initial_state(self.num_envs).items()
            },
            **(blind_stretch_module.initial_state(self.blind, self.num_envs) if self.blind is not None else {}),
            **(self.box_task.initial_state(self.num_envs, self.is_evaluating) if self.box_task is not None else {}),
            **(self.moving_stones.initial_state(self.num_envs) if self.moving_stones is not None else {}),
            **(self.carry_box.initial_state(self.num_envs) if self.carry_box is not None else {}),
            **(self.pickup.initial_state(self.num_envs) if self.pickup is not None else {}),
            **(self.pickup.persistent_state(self.num_envs, self.num_dof) if self.pickup is not None else {}),
            **(arena_task_module.initial_state(self.num_envs) if self.arena_spec is not None else {}),
            **(arena_task_module.initial_floor_state(self.num_envs) if self.arena_floors else {}),
            **(arena_task_module.initial_topology_state(self.num_envs) if self.arena_spec is not None and self.arena_spec.topology else {}),
            **(self.pillars.initial_state(self.num_envs) if self.pillars is not None else {}),
            **({clutter_module.STATE_KEY: jnp.zeros((self.num_envs,))} if self.clutter is not None else {}),
            **({realism_module.START_KEY: jnp.zeros((self.num_envs, 3)), realism_module.PIT_KEY: jnp.zeros((self.num_envs,))}
               if self.realism is not None else {}),
            **(self.inner_walls.initial_state(self.num_envs) if self.inner_walls is not None else {}),
            **(self.narrow.initial_state(self.num_envs) if self.narrow is not None else {}),
            **({arena_task_module.ROUTE_SUFFIX_KEY: jnp.zeros((self.num_envs, arena_task_module.ROUTE_POINTS)),
                arena_task_module.ROUTE_LENGTH_KEY: jnp.ones((self.num_envs,))}
               if self.arena_spec is not None and self.pickup is not None else {}),
            **(arena_task_module.initial_told_state(self.num_envs) if self.arena_spec is not None and self.arena_spec.told_polar else {}),
            **(self.distractors.initial_state(self.num_envs) if self.distractors is not None else {}),
            **({distractors_module.TOLD_AT_KEY: jnp.full((self.num_envs,), distractors_module.TOLD_TARGET, dtype=jnp.int32),
                distractors_module.TAKEN_KEY: jnp.full((self.num_envs,), -1, dtype=jnp.int32)}
               if self.distractors is not None and self.is_evaluating else {}),
            **(velocity_module.initial_state(self.num_envs) if self.velocity is not None else {}),
            **(velocity_module.initial_type_state(self.num_envs) if self.velocity is not None and self.velocity.curriculum.per_type else {}),
            **({velocity_module.EVAL_TYPE_KEY: jnp.asarray(self.velocity_eval["types"], dtype=jnp.int32),
                velocity_module.EVAL_COMMAND_KEY: jnp.asarray(self.velocity_eval["commands"], dtype=jnp.float32)}
               if self.velocity is not None and self.velocity_eval is not None else {}),
            **({terminations_module.END_CAUSE_KEY: jnp.zeros((self.num_envs,), dtype=jnp.int32)} if self.is_evaluating else {}),
            **({pickup_module.DROP_TESTS_KEY: jnp.zeros((self.num_envs, 2), dtype=bool),
                pickup_module.RELEASE_READ_KEY: jnp.zeros((self.num_envs, 2), dtype=jnp.float32)}
               if self.is_evaluating and self.pickup is not None else {}),
            **(task_mix_module.initial_state(self.task_mix, self.num_envs) if self.task_mix is not None else {}),
            **({**multi_task_module.initial_state(self.multi_task, self.num_envs),
                multi_task_module.PARK_KEY: jnp.zeros((self.num_envs, 3))} if self.multi_task is not None else {}),
        }

    def _render_cameras(
        self, internal_state: Dict[str, Any], mjx_model: mjx.Model, data: mjx.Data, first: bool = False
    ) -> Dict[str, Any]:
        internal_state = dict(internal_state)
        if self.blind is not None and not first:
            internal_state.update(self._blind_update(internal_state, mjx_model, data))
        for camera in self.cameras.values():
            internal_state.update(camera.update(internal_state, mjx_model, data, first=first))
        return internal_state

    def _blind_update(self, internal_state: Dict[str, Any], mjx_model: mjx.Model, data: mjx.Data) -> Dict[str, Any]:
        root_pos, _ = self._root_pose(data)
        velocity = data.qvel[:, self.root_lin_vel_slice]
        speed = jnp.sqrt(jnp.sum(jnp.square(velocity[:, :2]), axis=-1))
        ids = jnp.asarray(self.body_indices.feet)
        sole = foothold_module.sole_points(data.xpos[:, ids], data.xquat[:, ids])
        drawn = blind_stretch_module.plan(self.blind, blind_stretch_module.try_keys(internal_state))
        posts = blind_stretch_module.course_posts(self.terrain, mjx_model, self.num_envs)
        return blind_stretch_module.update(self.blind, internal_state, drawn, posts, internal_state[randomization_module.EPISODE_INDEX_KEY],
                                           internal_state[commands_module.PHASE_KEY], root_pos[:, :2], speed,
                                           internal_state[commands_module.GOAL_POSITION_KEY][:, :2], sole, float(self.dt))

    def reset(self, key: jax.Array, difficulty: jax.Array | None = None) -> State:
        key, dr_key, reset_key, ep_len_key, observation_key = jax.random.split(key, 5)

        internal_state = self.initial_internal_state(dr_key)
        self._check_waypoint_command_published(internal_state)
        if difficulty is not None:
            difficulty = jnp.asarray(difficulty, dtype=jnp.float32)
            if difficulty.shape != (self.num_envs,):
                raise ValueError(f"difficulty must be [{self.num_envs}], got {difficulty.shape}")
            internal_state[curriculum_module.DIFFICULTY_KEY] = difficulty
        if self.multi_task is not None and self.multi_task.split_curricula:
            internal_state.update(multi_task_module.initial_banks(internal_state))
        # The startup randomization is drawn once and stays through every later reset
        mjx_model, _ = randomization_module.apply_startup(
            self.randomization_spec, self.mjx_model, internal_state[randomization_module.DR_KEY]
        )
        data = self._batch_data()
        mjx_model, data, internal_state = self._reset(mjx_model, data, internal_state, reset_key)

        # Make xpos, xquat and the camera poses consistent with the reset qpos
        data = self._forward_physics(mjx_model, data)
        internal_state = self._render_cameras(internal_state, mjx_model, data, first=True)
        if self.box_task is not None or self.pickup is not None:
            # Replace non-finite values before the first observation, as every step does
            internal_state = self.finite_state(internal_state)

        observation = self.observe(mjx_model, data, internal_state, observation_key)
        if self.init_at_random_ep_len and not self.is_evaluating:
            internal_state["episode_length"] = jax.random.randint(
                ep_len_key, (self.num_envs,), 0, self.max_episode_length, dtype=jnp.int32
            )
        episode_store = self.initial_episode_store()
        return State(
            mjx_model=mjx_model,
            data=data,
            observation=observation,
            actual_next_observation=observation,
            reward=jnp.zeros((self.num_envs,)),
            terminated=jnp.zeros((self.num_envs,), dtype=bool),
            truncated=jnp.zeros((self.num_envs,), dtype=bool),
            info={**self.episode_info(episode_store),
                  **(terminations_module.end_cause_blank(self.termination_spec, self.num_envs, with_placed=self.pickup is not None)
                     if not self.outcome_places else outcome_rules_module.blank(self.termination_spec, self.num_envs, self.pickup is not None, self.outcome_drill)),
                  **(wait_band_module.blank(self.num_envs) if self.outcome_band else {}),
                  **(funnel_module.blank(self.num_envs) if self.funnel_on else {}),
                  **(commands_module.stay_blank(self.num_envs) if self.command_spec.success_end_steps_max is not None else {}),
                  **(watchdog_module.blank(self.watchdog, self.num_envs) if self.watchdog is not None else {}),
                  **(motor_thermal_module.blank(self.motor_thermal, self.num_envs) if self.motor_thermal is not None else {}),
                  **(try_logs_module.blank(self.num_envs) if self.try_logs else {})},
            episode_store=episode_store,
            internal_state=internal_state,
            key=key,
        )

    def initial_episode_store(self) -> Dict[str, jax.Array]:
        return {name: jnp.zeros((self.num_envs,)) for name in self.episode_sum_names}

    def accumulate_episode_sums(
        self, episode_store: Dict[str, jax.Array], reward: rewards_module.RewardOutput
    ) -> Dict[str, jax.Array]:
        sums = dict(episode_store)
        for term in self.reward_spec.terms:
            sums[f"rew_{term.name}"] = sums[f"rew_{term.name}"] + reward.scaled[term.name]
            sums[f"raw_rew_{term.name}"] = sums[f"raw_rew_{term.name}"] + reward.raw[term.name]
        return sums

    def episode_info(self, episode_sums: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
        return {name: total / self.max_episode_length_s for name, total in episode_sums.items()}

    def track_average_episode_length(
        self, average: jax.Array, episode_length: jax.Array, done: jax.Array
    ) -> jax.Array:
        count = jnp.sum(done)
        weight = jnp.minimum(count.astype(jnp.float32) / self.num_compute_average_epl, 1.0)
        mean_length = jnp.sum(jnp.where(done, episode_length, 0)).astype(jnp.float32) / jnp.maximum(count, 1)
        return jnp.where(count > 0, average * (1.0 - weight) + mean_length * weight, average)

    def log_terms(self, state: State) -> Dict[str, jax.Array]:
        internal_state = state.internal_state
        difficulty = jnp.mean(internal_state[curriculum_module.DIFFICULTY_KEY])
        if self.clip_actions:
            joint_actions = internal_state["actions"][:, : self.num_dof]
            clipped = jnp.clip(joint_actions, -self.action_clip_value, self.action_clip_value)
            clip_fraction = jnp.mean((jnp.abs(clipped) == self.action_clip_value).astype(jnp.float32))
        else:
            clip_fraction = jnp.zeros(())
        terms = {
            "action_clip_frac": clip_fraction,
            "average_episode_length": internal_state["average_episode_length"],
            "clamped_share": internal_state["reward_clamped_share"],
            **{key[len("curriculum_log_"):]: internal_state[key] for key in internal_state
               if key.startswith(gait_log_module.ACC_STATE_PREFIX)},
            **{key[len("reward_"):]: internal_state[key] for key in gait_log_module.CLAMP_STATE_KEYS if key in internal_state},
            **({key[len("pickup_"):]: internal_state[key] for key in SF_LOG_KEYS} if SF_LOG_KEYS[0] in internal_state else {}),
            **({key[len("pickup_"):]: internal_state[key] for key in AL_LOG_KEYS} if AL_LOG_KEYS[0] in internal_state else {}),
            **({key[len("pickup_"):]: internal_state[key] for key in RF_LOG_KEYS} if RF_LOG_KEYS[0] in internal_state else {}),
            **({AL_ARM_KEY[len("pickup_"):]: internal_state[AL_ARM_KEY]} if AL_ARM_KEY in internal_state else {}),
            **({AL_RATE_KEY[len("pickup_"):]: internal_state[AL_RATE_KEY]} if AL_RATE_KEY in internal_state else {}),
            **({key[len("pickup_"):]: internal_state[key] for key in AL_STEP_KEYS} if AL_STEP_KEYS[0] in internal_state else {}),
            **({key[len("pickup_"):]: internal_state[key] for key in CM_LOG_KEYS} if CM_LOG_KEYS[0] in internal_state else {}),
            **({key[len("pickup_"):]: internal_state[key] for key in SF_TASK_LOG_KEYS} if SF_TASK_LOG_KEYS[0] in internal_state else {}),
            **({key[len("pickup_"):]: internal_state[key] for key in PF_LOG_KEYS} if PF_LOG_KEYS[0] in internal_state else {}),
            **({"gf_factor": internal_state[GF_FACTOR_KEY], "gf_rate": internal_state[GF_RATE_KEY]} if GF_FACTOR_KEY in internal_state else {}),
            **({"gf_box_factor": internal_state[GF_BOX_FACTOR_KEY]} if GF_BOX_FACTOR_KEY in internal_state else {}),
            **({key: internal_state[key] for key in PFB_LOG_KEYS} if PFB_LOG_KEYS[0] in internal_state else {}),
            "action_rate": jnp.mean(jnp.sum(jnp.square(internal_state["actions"] - internal_state["prev_actions"]), axis=-1)),
            "corridor_difficulty": difficulty,
            "corridor_sampled_difficulty": difficulty,
            **({"camera_noise_scale": jnp.mean(internal_state[self._camera_noise_scale_key])} if self._camera_noise_scale_key else {}),
            **(blind_stretch_module.log_terms(internal_state) if self.blind is not None else {}), **_blindfold_log(self, internal_state),
            "corridor_success_rate": internal_state[curriculum_module.SUCCESS_RATE_KEY],
            **({"corridor_replay_share": jnp.mean(internal_state[curriculum_module.REPLAY_KEY].astype(jnp.float32))}
               if curriculum_module.REPLAY_KEY in internal_state else {}),
            **({"corridor_band_share": jnp.mean(internal_state[curriculum_module.BAND_KEY].astype(jnp.float32))}
               if curriculum_module.BAND_KEY in internal_state else {}),
            "corridor_forward_success_rate": internal_state[curriculum_module.FORWARD_SUCCESS_RATE_KEY],
            "penalty_scale": jnp.mean(internal_state[curriculum_module.PENALTY_SCALE_KEY]),
            **({"penalty_scale_applied": jnp.mean(self._applied_penalty_scale(internal_state))}
               if self.tracking_penalty_spec.penalty_floor > 0.0 else {}),
            **({"penalty_scale_walk": jnp.mean(internal_state[curriculum_module.PENALTY_WALK_SCALE_KEY]),
                "penalty_walk_success_rate": internal_state[curriculum_module.PENALTY_WALK_SUCCESS_RATE_KEY]}
               if curriculum_module.PENALTY_WALK_SCALE_KEY in internal_state else {}),
            **({"penalty_walk_clamped_share": internal_state[curriculum_module.PENALTY_WALK_CLAMPED_SHARE_KEY]}
               if curriculum_module.PENALTY_WALK_CLAMPED_SHARE_KEY in internal_state else {}),
            "penalty_xy_tracking_error": internal_state[curriculum_module.PENALTY_XY_TRACKING_ERROR_KEY],
            "penalty_success_rate": internal_state[curriculum_module.PENALTY_SUCCESS_RATE_KEY],
            **{name: internal_state[key] for key, name in curriculum_module.PASS_SPLIT_LOG_NAMES.items() if key in internal_state},
            **({curriculum_module.CENSORED_SHARE_LOG_NAME: internal_state[curriculum_module.CENSORED_SHARE_KEY]}
               if curriculum_module.CENSORED_SHARE_KEY in internal_state else {}),
            **({key: internal_state[key] for key in curriculum_module.BOX_SPLIT_KEYS}
               if curriculum_module.BOX_SPLIT_NO_PLACE_KEY in internal_state else {}),
            **(curriculum_module.strength_percentiles(internal_state[curriculum_module.PENALTY_SCALE_KEY])
               if curriculum_module.BOX_SPLIT_NO_PLACE_KEY in internal_state else {}),
        }
        if self.velocity is not None:
            _, base_quat = self._root_pose(state.data)
            lin_vel_b = observations.quat_rotate_inverse(base_quat, state.data.qvel[:, self.root_lin_vel_slice])
            terms.update(velocity_module.log_terms(internal_state, internal_state[curriculum_module.DIFFICULTY_KEY],
                                                   internal_state[commands_module.COMMANDS_KEY], lin_vel_b[:, :2],
                                                   state.data.qvel[:, self.root_ang_vel_slice][:, 2]))
        if self.command_spec.return_turn:
            returning = internal_state[commands_module.PHASE_KEY] == 2
            turned = internal_state[commands_module.TURNED_KEY]
            terms["command_turning"] = jnp.mean((returning & ~turned).astype(jnp.float32))
            if commands_module.TURN_ACTIVE_KEY in internal_state:
                turned = turned & internal_state[commands_module.TURN_ACTIVE_KEY]
            terms["command_turned"] = jnp.mean((returning & turned).astype(jnp.float32))
        if self.carry_box is not None:
            terms["carry_box_attached"] = jnp.mean(internal_state[carry_box_module.ATTACHED_KEY].astype(jnp.float32))
        if self.task_mix is not None:
            terms.update(task_mix_module.log_terms(self.task_mix, internal_state))
        if self.multi_task is not None:
            terms.update(multi_task_module.log_terms(internal_state))
            if self.multi_task.split_curricula:
                terms.update(multi_task_module.split_log_terms(internal_state))
        if self.arena_spec is not None:
            terms.update(arena_task_module.stage_log(internal_state[arena_task_module.STAGE_KEY]))
            for rate_key in arena_task_module.RATE_KEYS:
                terms[rate_key] = internal_state[rate_key]
        if self.arena_floors:
            terms["arena_two_floor_share"] = jnp.mean(internal_state[arena_task_module.TWO_FLOORS_KEY].astype(jnp.float32))
            terms["arena_spawn_upper"] = jnp.mean(internal_state[arena_task_module.SPAWN_UPPER_KEY].astype(jnp.float32))
            terms["arena_goal_upper"] = jnp.mean(internal_state[arena_task_module.GOAL_UPPER_KEY].astype(jnp.float32))
            terms["arena_on_stair_route"] = jnp.mean((internal_state[arena_task_module.VIA_KEY] < 2).astype(jnp.float32))
        if self.pillars is not None:
            terms["pillar_count"] = jnp.mean(jnp.sum(internal_state[pillars_module.ACTIVE_KEY], axis=1).astype(jnp.float32))
        if self.distractors is not None:
            terms.update(distractors_module.log_terms(internal_state))
        if self.clutter is not None:
            terms["clutter_share"] = jnp.mean(internal_state[clutter_module.STATE_KEY])
        if self.narrow is not None:
            terms.update(narrow_module.log_terms(internal_state))
        if curriculum_module.LENGTH_LEVEL_KEY in internal_state:
            terms["corridor_length_level"] = jnp.mean(internal_state[curriculum_module.LENGTH_LEVEL_KEY].astype(jnp.float32))
        if self.moving_stones is not None:
            amplitude, omega = internal_state[moving_stones_module.AMPLITUDE_KEY], internal_state[moving_stones_module.OMEGA_KEY]
            moving = amplitude > 0.0
            terms["moving_stone_count"] = jnp.mean(jnp.sum(moving, axis=1).astype(jnp.float32))
            terms["moving_stone_speed"] = jnp.sum(amplitude * omega) / jnp.maximum(jnp.sum(moving), 1).astype(jnp.float32)  # m/s
        if self.box_task is not None:
            terms.update(stairs_box_module.phase_log(internal_state[commands_module.PHASE_KEY], internal_state[stairs_box_module.STAGE_KEY],
                                                     internal_state[stairs_box_module.STARTED_HOLDING_KEY],
                                                     internal_state.get(stairs_box_module.STAGE_DONE_KEY)))
            if self.box_task.params.adaptive_starts:
                fails = jnp.stack([internal_state[key] for key in stairs_box_module.START_FAIL_KEYS])
                shares = stairs_box_module.adaptive_probabilities(self.box_task.params, fails)
                for k, name in enumerate(stairs_box_module.START_TYPES):
                    terms[f"box_start_{name}_share"] = shares[k]
                    terms[f"box_start_{name}_fail"] = fails[k]
            if self.box_task.params.helper_fade != "none":
                terms["box_helper_level"] = jnp.mean(internal_state[stairs_box_module.HELPER_LEVEL_KEY])
                terms["box_helper_level_min"] = jnp.min(internal_state[stairs_box_module.HELPER_LEVEL_KEY])
            if self.box_task.params.mass_curriculum:
                mass = stairs_box_module.mass_of_level(self.box_task.params, internal_state[stairs_box_module.MASS_LEVEL_KEY])
                terms["box_mass"] = jnp.mean(mass)
                terms["box_mass_max"] = jnp.max(mass)
        if self.self_spheres is not None:
            touching = internal_state[self_collision_module.SELF_CONTACT_KEY] > 0
            terms["self_contact_share"] = jnp.mean(touching.astype(jnp.float32))
            terms["self_contact_pairs"] = jnp.mean(internal_state[self_collision_module.SELF_CONTACT_KEY])
            kinds = internal_state[self_collision_module.SELF_CONTACT_CLASS_KEY]
            for k, kind in enumerate(self_collision_module.CLASS_NAMES):
                terms[f"self_contact_{kind}"] = jnp.mean(kinds[:, k])
            if self.pickup is not None and pickup_module.PICKED_KEY in internal_state:
                carrying = internal_state[pickup_module.PICKED_KEY] & ~internal_state[pickup_module.PLACED_KEY]
                terms["carry_share"] = jnp.mean(carrying.astype(jnp.float32))
                terms["self_contact_carry_share"] = jnp.mean((touching & carrying).astype(jnp.float32))
        if self.pickup is not None:
            terms.update(pickup_module.log_terms(self.pickup, internal_state))
        if self.s2r is not None:
            terms.update(sim_to_real_module.log_terms(internal_state, float(self.dt)))
        if self.s2r is not None and self.sim_to_real_corridor:
            ids = jnp.asarray(self.body_indices.feet)
            sole = foothold_module.sole_points(state.data.xpos[:, ids], state.data.xquat[:, ids])
            nominal = self.torso_low.nominal if self.torso_low is not None else torso_height_module.NOMINAL_M
            d = torso_height_module.drop(state.data.xpos[:, self.body_indices.torso, 2], sole, internal_state[sim_to_real_module.CONTACT_KEY],
                                         nominal)
            terms.update(torso_height_module.log_terms(d, rewards_module._reward_commands(internal_state)[:, :2]))
        if self.ring is not None:
            terms.update(gear_ring_module.log_terms(internal_state, self.dt))
        if self.overhang is not None:
            terms.update(sole_overhang_module.log_terms(self.overhang, internal_state))
        if self.side_margin is not None:
            terms.update(sole_side_module.log_terms(internal_state))
        if self.foothold_pay is not None:
            terms.update(foothold_pay_module.log_terms(internal_state))
        if self.touchdown_precision is not None:
            terms.update(touchdown_precision_module.log_terms(internal_state))
        if self.fast_touchdown is not None:
            terms.update(fast_touchdown_module.log_terms(internal_state))
        if self.calm_pace is not None or self.calm_edge is not None or self.calm_range is not None:
            terms.update(calm_walk_module.log_terms(internal_state))
        if self.edge_price_approach is not None or self.edge_price_log:
            terms.update(edge_price_module.log_terms(internal_state))
        if self.pickup is not None and pickup_module.pick_stand_on(self.pickup.params):
            terms.update(pickup_module.pick_stand_log_terms(internal_state))
        if self.torque_near_limit is not None:
            terms.update(torque_near_limit_module.log_terms(internal_state))
        if self.heat_price is not None:
            terms.update(heat_price_module.log_terms(internal_state))
        if self.end_stop is not None:
            terms.update(end_stop_module.log_terms(internal_state))
        if self.motor_thermal is not None:
            terms.update(motor_thermal_module.log_terms(internal_state))
        if self.smooth is not None:
            terms.update(smooth_module.log_terms(internal_state))
        if self.heat_price is not None or self.end_stop is not None or self.smooth is not None:
            _values = []
            if self.heat_price is not None:
                _values += [internal_state[heat_price_module.VALUE_KEY], internal_state[heat_price_module.KNEE_KEY]]
            if self.end_stop is not None:
                _values += [internal_state[end_stop_module.VALUE_KEY], internal_state[end_stop_module.KNEE_KEY],
                            internal_state[end_stop_module.ANKLE_KEY]]
            if self.smooth is not None:
                _values += [internal_state[key] for key in smooth_module.KEYS.values() if key in internal_state]
            terms["metric_nonfinite_worlds"] = finite_mean_module.nonfinite_worlds(*_values)
        if self.foot_force is not None:
            obs = None
            if self.foot_force_obs_params is not None:
                p = self.foot_force_obs_params
                args = (float(p["f_max"]), float(p.get("clip", 2.0)), str(p.get("form", "linear")), float(p.get("f_ref", 327.1)))
                obs = foot_force_module.observation(internal_state, self._root_pose(state.data)[1], *args)
                terms.update(foot_force_module.log_terms(internal_state, obs, foot_force_module.clip_bound(*args)))
            else:
                terms.update(foot_force_module.log_terms(internal_state))
        if self.feet is not None:
            terms.update({key: jnp.mean(internal_state[key]) for key in feet_module.FACTOR_KEYS})
        if self.velocity is None and commands_module.PHASE_KEY in internal_state:
            terms.update(self._gait_log_terms(state))
        return terms

    def _band_step_rate(self, internal_state: Dict[str, Any], robot: Any, feet_heights: jax.Array) -> None:
        """Count the touch-downs of the feet in the distance band in front of the box."""
        p = self.pickup.params
        d = pickup_module.sb_zone_dist(p, robot.box)
        out = (internal_state[commands_module.PHASE_KEY] == 0) & ~robot.box.picked
        band = out & (d >= pickup_module.APPROACH_LOG_BAND[0]) & (d <= p.arrival_factor_band_far)
        contact_prev_sr = internal_state[pickup_module.SR_CONTACT_KEY]
        contact, touch, td_sum, t_sum = pickup_module.band_step_update(
            feet_heights, internal_state[pickup_module.SR_CONTACT_KEY], band, internal_state[pickup_module.SR_TD_KEY],
            internal_state[pickup_module.SR_T_KEY], float(self.dt))
        internal_state[pickup_module.SR_CONTACT_KEY] = contact
        internal_state[pickup_module.SR_TD_KEY] = td_sum
        internal_state[pickup_module.SR_T_KEY] = t_sum
        if pickup_module.RS_N_KEY in internal_state:
            real, n_air, apex, lifted = pickup_module.real_step_update(
                feet_heights, contact_prev_sr, contact, internal_state[pickup_module.RS_N_KEY], internal_state[pickup_module.RS_APEX_KEY],
                internal_state[pickup_module.RS_LIFTED_KEY], pickup_module.real_swing_steps(float(self.dt), p.srgr_swing_s), p.srgr_apex_m)
            internal_state[pickup_module.RS_N_KEY] = n_air
            internal_state[pickup_module.RS_APEX_KEY] = apex
            internal_state[pickup_module.RS_LIFTED_KEY] = lifted
            internal_state[pickup_module.RS_TD_KEY] = (internal_state[pickup_module.RS_TD_KEY]
                                                       + band.astype(jnp.float32) * jnp.sum(real.astype(jnp.float32), axis=-1)).astype(jnp.float32)
        if pickup_module.RR_TD_FAR_KEY in internal_state:
            far = (out & (d > p.arrival_factor_band_far) & (d <= p.rrg_far)).astype(jnp.float32)
            internal_state[pickup_module.RR_TD_FAR_KEY] = (internal_state[pickup_module.RR_TD_FAR_KEY] + far * touch).astype(jnp.float32)
            internal_state[pickup_module.RR_T_FAR_KEY] = (internal_state[pickup_module.RR_T_FAR_KEY] + far * float(self.dt)).astype(jnp.float32)
        if AL_RATE_KEY in internal_state:
            lo, hi = pickup_module.APPROACH_LOG_BAND
            in_log = (out & (d >= lo) & (d <= hi)).astype(jnp.float32)
            count = jnp.sum(in_log)
            internal_state[AL_RATE_KEY] = jnp.where(count > 0.0, jnp.sum(in_log * touch) / (jnp.maximum(count, 1.0) * float(self.dt)),
                                                    0.0).astype(jnp.float32)

    def _band_rush(self, internal_state: Dict[str, Any], robot: Any, feet_xy: jax.Array, contact_prev: jax.Array) -> None:
        """Sum the step lengths and swing times in the distance band in front of the box."""
        p = self.pickup.params
        d = pickup_module.sb_zone_dist(p, robot.box)
        out = (internal_state[commands_module.PHASE_KEY] == 0) & ~robot.box.picked
        band = out & (d >= pickup_module.APPROACH_LOG_BAND[0]) & (d <= p.arrival_factor_band_far)
        air, lift_xy, seen, touch, step_len, swing, len_sum, swing_sum = pickup_module.band_rush_update(
            feet_xy, contact_prev, internal_state[pickup_module.SR_CONTACT_KEY], internal_state[pickup_module.RG_AIR_KEY],
            internal_state[pickup_module.RG_LIFT_KEY], internal_state[pickup_module.RG_SEEN_KEY], band,
            internal_state[pickup_module.RG_LEN_SUM_KEY], internal_state[pickup_module.RG_SWING_SUM_KEY], float(self.dt))
        internal_state[pickup_module.RG_AIR_KEY] = air
        internal_state[pickup_module.RG_LIFT_KEY] = lift_xy
        internal_state[pickup_module.RG_SEEN_KEY] = seen
        internal_state[pickup_module.RG_LEN_SUM_KEY] = len_sum
        internal_state[pickup_module.RG_SWING_SUM_KEY] = swing_sum
        if AL_STEP_KEYS[0] in internal_state:
            lo, hi = pickup_module.APPROACH_LOG_BAND
            in_log = touch & (out & (d >= lo) & (d <= hi))[:, None]
            count = jnp.sum(in_log.astype(jnp.float32))
            for _key, _value in zip(AL_STEP_KEYS, (step_len, swing)):
                internal_state[_key] = jnp.where(count > 0.0, jnp.sum(jnp.where(in_log, _value, 0.0)) / jnp.maximum(count, 1.0),
                                                 0.0).astype(jnp.float32)

    def _gait_log_terms(self, state: State) -> Dict[str, jax.Array]:
        internal_state, data = state.internal_state, state.data
        root_pos = data.qpos[:, self.root_pos_slice]
        quat_wxyz = data.qpos[:, self.root_quat_slice]
        told = internal_state.get(commands_module.WAYPOINT_COMMANDS_KEY, internal_state[commands_module.COMMANDS_KEY])[:, :2]
        feet = data.xpos[:, jnp.asarray(self.body_indices.feet_height)]
        over = feet[:, :, 2] - self.terrain.height_query(state.mjx_model, self.num_envs)(feet[:, :, :2])
        picked = placed = reach = None
        radius = 0.0
        if self.pickup is not None and pickup_module.PICKED_KEY in internal_state:
            picked, placed = internal_state[pickup_module.PICKED_KEY], internal_state[pickup_module.PLACED_KEY]
            box_xy = data.qpos[:, self.pickup.box_qpos : self.pickup.box_qpos + 2]
            reach = jnp.sqrt(jnp.sum(jnp.square(root_pos[:, :2] - box_xy), axis=-1))
            radius = float(self.pickup.params.reach_radius)
        out, home = gait_log_module.leg_masks(internal_state[commands_module.PHASE_KEY], internal_state["episode_length"],
                                              self.gait_settle_steps, told, picked, placed, reach, radius)
        legs = {"out": out, "home": home}
        if self.multi_task is not None:
            box = internal_state[multi_task_module.BOX_KEY]
            out_nb, home_nb = gait_log_module.leg_masks(internal_state[commands_module.PHASE_KEY], internal_state["episode_length"],
                                                        self.gait_settle_steps, told, None, None, None, 0.0)
            legs = {"out": out & box, "home": home & box, "out_nb": out_nb & ~box, "home_nb": home_nb & ~box}
        arm_pos = (data.qpos[:, self.dof_qpos_addrs[np.asarray(self.gait_arms, dtype=np.int64)]]
                   if self.gait_walk_arm_pose is not None else None)
        foot = self._sim_to_real_foothold(state.mjx_model, data) if self.sim_to_real_corridor else None
        quantities = gait_log_module.step_quantities(
            data.qvel[:, self.root_lin_vel_slice], quat_wxyz, told, feet[:, :, 2], over, internal_state["actions"][:, : self.num_dof],
            internal_state["prev_actions"][:, : self.num_dof], self.gait_legs, self.gait_arms, arm_pos, self.gait_walk_arm_pose,
            data.xquat[:, self.body_indices.torso], foot)
        if feet_module.LOG_KEY in internal_state:
            quantities.update(feet_module.unpack(internal_state[feet_module.LOG_KEY], self.feet_log_names))
        terms = gait_log_module.leg_terms(legs, quantities)
        if self.feet_win and feet_module.WIN_LOG_KEY in internal_state:
            terms.update(gait_log_module.window_terms(feet_module.unpack(internal_state[feet_module.WIN_LOG_KEY], self.feet_win_names)))
            terms.update(gait_log_module.window_step_terms(self._gait_windows(internal_state, data), quantities))
        if self.foot_force is not None:
            # Mean peak foot force at touch-down (N)
            ready, peak = internal_state[foot_force_module.TD_READY_KEY], internal_state[foot_force_module.TD_PEAK_KEY]
            for leg, mask in legs.items():
                on = ready & mask[:, None]
                terms[f"gait_ff_td_peak_{leg}"] = jnp.sum(jnp.where(on, peak, 0.0)) / jnp.maximum(jnp.sum(on), 1).astype(jnp.float32)
        return terms

    def _gait_windows(self, internal_state: Dict[str, Any], data: mjx.Data) -> Dict[str, jax.Array]:
        """Return one boolean mask per step window. Shape [num_envs] each."""
        root_pos = data.qpos[:, self.root_pos_slice]
        told = internal_state.get(commands_module.WAYPOINT_COMMANDS_KEY, internal_state[commands_module.COMMANDS_KEY])[:, :2]
        if self.feet_win_s:
            # Stepping stones without box
            phase, steps = internal_state[commands_module.PHASE_KEY], internal_state["episode_length"]
            out, home = gait_log_module.leg_masks(phase, steps, self.gait_settle_steps, told)
            return gait_log_module.window_masks(out, home, phase, steps, self.gait_settle_steps, None, None, None,
                                                internal_state[commands_module.DISTANCE_TO_GOAL_KEY], root_pos[:, 0],
                                                self.feet_home_edge_x)
        none = jnp.zeros((self.num_envs,), dtype=bool)
        picked = internal_state.get(pickup_module.PICKED_KEY, none)
        placed = internal_state.get(pickup_module.PLACED_KEY, none)
        box_xy = data.qpos[:, self.pickup.box_qpos : self.pickup.box_qpos + 2]
        reach = jnp.sqrt(jnp.sum(jnp.square(root_pos[:, :2] - box_xy), axis=-1))
        phase, steps = internal_state[commands_module.PHASE_KEY], internal_state["episode_length"]
        out, home = gait_log_module.leg_masks(phase, steps, self.gait_settle_steps, told, picked, placed, reach,
                                              float(self.pickup.params.reach_radius))
        final_leg = (internal_state[arena_task_module.STAGE_KEY] == arena_task_module.TO_GOAL) if self.feet_win_a else None
        masks = gait_log_module.window_masks(out, home, phase, steps, self.gait_settle_steps, picked, placed,
                                             internal_state.get(commands_module.TURNED_KEY),
                                             internal_state[commands_module.DISTANCE_TO_GOAL_KEY], root_pos[:, 0], self.feet_home_edge_x,
                                             touched=internal_state.get(pickup_module.TOUCHED_KEY), final_leg=final_leg)
        masks = {name: masks[name] for name in self.feet_win_windows}
        if self.multi_task is not None:
            box = internal_state[multi_task_module.BOX_KEY]
            masks = {name: mask & box for name, mask in masks.items()}
        return masks

    def _sim_to_real_flat_foothold(self, data: mjx.Data, terrain_height: Any) -> Dict[str, jax.Array]:
        ids = jnp.asarray(self.body_indices.feet)
        sole = foothold_module.sole_points(data.xpos[:, ids], data.xquat[:, ids])
        return {**foothold_module.flat_foothold(sole, terrain_height(sole[..., :2])), "sole": sole}

    def _sim_to_real_foothold(self, mjx_model: mjx.Model, data: mjx.Data) -> Dict[str, jax.Array]:
        ids = jnp.asarray(self.body_indices.feet)
        sole = foothold_module.sole_points(data.xpos[:, ids], data.xquat[:, ids])
        box_pos, box_half = self.terrain.read_boxes(mjx_model, self.num_envs)
        return {**foothold_module.foothold(box_pos, box_half, sole), "sole": sole}

    def _overhang_foothold(self, mjx_model: mjx.Model, data: mjx.Data, grow: Any = None) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array]]:
        """Return the footholds and the sole overhang of both feet on the terrain's boxes."""
        ids = jnp.asarray(self.body_indices.feet)
        feet_pos, feet_quat = data.xpos[:, ids], data.xquat[:, ids]
        sole = foothold_module.sole_points(feet_pos, feet_quat)
        box_pos, box_half = self.terrain.read_boxes(mjx_model, self.num_envs)
        foot = {**foothold_module.foothold(box_pos, box_half, sole), "sole": sole}
        quat = terrain_module._per_world(mjx_model.geom_quat, self.num_envs)[:, np.asarray(self.terrain.box_geom_ids)]
        yaw = 2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])
        if _sole_hq_barrier():
            # Compute the box frames once, before the height queries of the sole points
            box_pos, box_half, cosine, sine = jax.lax.optimization_barrier((box_pos, box_half, jnp.cos(yaw), jnp.sin(yaw)))
            return foot, sole_overhang_module.measure(self.overhang, box_pos, box_half, cosine, sine, feet_pos, feet_quat,
                                                      with_margin=self.clamp_edge_logs, grow=grow)
        return foot, sole_overhang_module.measure(self.overhang, box_pos, box_half, jnp.cos(yaw), jnp.sin(yaw), feet_pos, feet_quat,
                                                  with_margin=self.clamp_edge_logs, grow=grow)

    def _side_boxes(self, mjx_model: mjx.Model):
        """Return the terrain's boxes as centres, half sizes, cosine and sine of each yaw."""
        box_pos, box_half = self.terrain.read_boxes(mjx_model, self.num_envs)
        quat = terrain_module._per_world(mjx_model.geom_quat, self.num_envs)[:, np.asarray(self.terrain.box_geom_ids)]
        yaw = 2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])
        return box_pos, box_half, jnp.cos(yaw), jnp.sin(yaw)

    def _side_measure(self, mjx_model: mjx.Model, data: mjx.Data) -> Dict[str, jax.Array]:
        """Measure the side margin of each sole on the terrain's boxes, in the frame of each box."""
        ids = jnp.asarray(self.body_indices.feet)
        box_pos, box_half = self.terrain.read_boxes(mjx_model, self.num_envs)
        quat = terrain_module._per_world(mjx_model.geom_quat, self.num_envs)[:, np.asarray(self.terrain.box_geom_ids)]
        yaw = 2.0 * jnp.arctan2(quat[..., 3], quat[..., 0])
        if _sole_hq_barrier():
            box_pos, box_half, cosine, sine = jax.lax.optimization_barrier((box_pos, box_half, jnp.cos(yaw), jnp.sin(yaw)))
            return sole_side_module.measure(self.side_margin, box_pos, box_half, cosine, sine, data.xpos[:, ids], data.xquat[:, ids])
        return sole_side_module.measure(self.side_margin, box_pos, box_half, jnp.cos(yaw), jnp.sin(yaw), data.xpos[:, ids], data.xquat[:, ids])

    def _departure_fresh_state(self) -> Dict[str, Any]:
        return {DEPARTED_KEY: jnp.zeros((self.num_envs,), dtype=bool),
                COUNT_END_STEP_KEY: jnp.full((self.num_envs,), -1, dtype=jnp.int32),
                COUNT_END_POS_KEY: jnp.zeros((self.num_envs, 2)),
                rewards_module.WAIT_DEPARTURE_PAY_KEY: jnp.zeros((self.num_envs,))}

    def _reset(
        self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any], key: jax.Array
    ) -> tuple[mjx.Model, mjx.Data, Dict[str, Any]]:
        terrain_key, gait_key, command_key = jax.random.split(key, 3)
        internal_state = dict(internal_state)
        # Reset the optional terms
        if self.termination_turned is not None:
            internal_state[terminations_module.TURNED_STEPS_KEY] = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        if self.watchdog is not None:
            internal_state.update(watchdog_module.reset_state(self.watchdog, self.num_envs))
        if self.motor_thermal is not None:
            internal_state.update(motor_thermal_module.reset_draws(self.motor_thermal, self.num_envs, key, internal_state))
        if self.obs_noise_ranged:
            internal_state[observations.NOISE_EPISODE_KEY] = observations.noise_episode_keys(key, self.num_envs)
        if self.gyro_bias is not None:
            internal_state[gyro_bias_module.GYRO_BIAS_KEY] = gyro_bias_module.draw(self.gyro_bias, jax.random.fold_in(key, gyro_bias_module.S_STREAM),
                                                                                   self.num_envs)
        if self.ring is not None:
            internal_state.update(gear_ring_module.reset_state(self.ring, self.num_envs, jax.random.fold_in(key, gear_ring_module.RESET_STREAM),
                                                            self.sim_dt))
        if self.torque_near_limit is not None and self.torque_near_limit.windowed:
            internal_state.update(torque_near_limit_module.reset_state(self.torque_near_limit, self.num_envs))
        if self.return_still_steps > 0:
            internal_state[RETURN_STILL_KEY] = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        if self.moving_pay_window is not None:
            internal_state[rewards_module.MOVING_PAY_EMA_KEY] = jnp.zeros((self.num_envs, 2))
        if self.feet_phase_support_gap is not None:
            internal_state[rewards_module.FEET_SUPPORT_KEY] = jnp.full((self.num_envs, 2), rewards_module.FEET_SUPPORT_UNSET)
            internal_state[rewards_module.FEET_SUPPORT_HEIGHT_KEY] = jnp.zeros((self.num_envs, 2))
        if self.depart_reward:
            internal_state.update(self._departure_fresh_state())
        if self.pickup is not None and self.pickup.params.box_push_interval_s > 0.0:
            internal_state[pickup_module.BOX_PUSHES_KEY] = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        if self.pickup is not None and self.pickup.params.grip_push_interval_s > 0.0:
            internal_state.update(pickup_module.grip_push_fresh_state(self.num_envs))
        if self.pickup is not None and self.pickup.params.aag_sigma > 0.0:
            internal_state[pickup_module.AAG_SUM_KEY] = jnp.zeros((self.num_envs,))
            internal_state[pickup_module.AAG_COUNT_KEY] = jnp.zeros((self.num_envs,))
            internal_state[pickup_module.AF_FACTOR_KEY] = jnp.ones((self.num_envs,))
        if self.pickup is not None and self.pickup.params.arrival_factor:
            internal_state[pickup_module.AF_SUM_V_KEY] = jnp.zeros((self.num_envs,))
            internal_state[pickup_module.AF_SUM_T_KEY] = jnp.zeros((self.num_envs,))
            internal_state[pickup_module.AF_COUNT_KEY] = jnp.zeros((self.num_envs,))
            internal_state[pickup_module.AF_FACTOR_KEY] = jnp.ones((self.num_envs,))
        if self.pickup is not None and pickup_module.band_steps_on(self.pickup.params):
            internal_state[pickup_module.SR_CONTACT_KEY] = jnp.ones((self.num_envs, 2), dtype=bool)
            internal_state[pickup_module.SR_TD_KEY] = jnp.zeros((self.num_envs,))
            internal_state[pickup_module.SR_T_KEY] = jnp.zeros((self.num_envs,))
            if (self.pickup.params.srg_rate > 0.0 or pickup_module.rush_gates_on(self.pickup.params) or self.pickup.params.rrg_ratio > 0.0
                    or self.pickup.params.srgr_rate > 0.0 or self.pickup.params.cmg_sigma > 0.0):
                internal_state[pickup_module.AF_FACTOR_KEY] = jnp.ones((self.num_envs,))
            if pickup_module.CM_NEAR_SUM_KEY in internal_state:
                for _cm_key in (pickup_module.CM_NEAR_SUM_KEY, pickup_module.CM_NEAR_N_KEY, pickup_module.CM_FAR_SUM_KEY, pickup_module.CM_FAR_N_KEY):
                    internal_state[_cm_key] = jnp.zeros((self.num_envs,))
            if pickup_module.RS_N_KEY in internal_state:
                internal_state[pickup_module.RS_N_KEY] = jnp.zeros((self.num_envs, 2))
                internal_state[pickup_module.RS_APEX_KEY] = jnp.zeros((self.num_envs, 2))
                internal_state[pickup_module.RS_LIFTED_KEY] = jnp.zeros((self.num_envs, 2), dtype=bool)
                internal_state[pickup_module.RS_TD_KEY] = jnp.zeros((self.num_envs,))
            if pickup_module.RR_TD_FAR_KEY in internal_state:
                internal_state[pickup_module.RR_TD_FAR_KEY] = jnp.zeros((self.num_envs,))
                internal_state[pickup_module.RR_T_FAR_KEY] = jnp.zeros((self.num_envs,))
            if pickup_module.RG_AIR_KEY in internal_state:
                internal_state[pickup_module.RG_AIR_KEY] = jnp.zeros((self.num_envs, 2))
                internal_state[pickup_module.RG_SEEN_KEY] = jnp.zeros((self.num_envs, 2), dtype=bool)
                internal_state[pickup_module.RG_LEN_SUM_KEY] = jnp.zeros((self.num_envs,))
                internal_state[pickup_module.RG_SWING_SUM_KEY] = jnp.zeros((self.num_envs,))
        if self.pickup is not None and self.pickup.params.rf_full > 0.0:
            internal_state[pickup_module.RF_MATCH_KEY] = jnp.ones((self.num_envs,))
        if self.pickup is not None and self.pickup.params.drop_pads_off_s > 0.0:
            internal_state[pickup_module.PADS_OFF_STEPS_KEY] = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        if self.s2r is not None:
            internal_state.update(sim_to_real_module.reset_state(self.num_envs, self.s2r, jax.random.fold_in(terrain_key, 13), self.num_dof))
        if self.overhang is not None:
            internal_state.update(sole_overhang_module.reset_state(self.num_envs))
            if self.clamp_edge_logs:
                internal_state.update(sole_overhang_module.reset_log_state(self.num_envs))
        if self.side_margin is not None:
            internal_state.update(sole_side_module.reset_state(self.num_envs))
        if self.post_room is not None:
            internal_state.update(post_room_module.initial_state(self.num_envs))
        if self.progress_pay is not None:
            internal_state.update(progress_pay_module.initial_state(self.num_envs))
        if self.foothold_pay is not None:
            internal_state.update(foothold_pay_module.initial_state(self.num_envs))
        if self.touchdown_precision is not None:
            internal_state.update(touchdown_precision_module.initial_state(self.num_envs, len(self.terrain.box_geom_ids)))
        if self.fast_touchdown is not None:
            internal_state.update(fast_touchdown_module.initial_state(self.num_envs))
        if self.calm_pace is not None:
            internal_state.update(calm_walk_module.pace_initial_state(self.num_envs))
        if self.calm_edge is not None:
            internal_state.update(calm_walk_module.edge_initial_state(self.num_envs))
        if self.calm_range is not None:
            internal_state.update(calm_walk_module.range_initial_state(self.num_envs))
        if self.edge_price_approach is not None:
            internal_state.update(edge_price_module.approach_initial_state(self.num_envs))
        if self.edge_price_log:
            internal_state.update(edge_price_module.log_initial_state(self.num_envs))
        if self.pickup is not None and pickup_module.pick_stand_on(self.pickup.params):
            internal_state.update(pickup_module.pick_stand_initial(self.num_envs))
        if self.progress is not None:
            internal_state.update(progress_rule_module.initial_state(self.num_envs))
        if self.return_window is not None:
            internal_state.update(return_window_module.initial_state(self.num_envs))
        if self.outcome_on:
            internal_state.update(outcome_rules_module.initial_state(self.num_envs, self.outcome_pick is not None, self.outcome_home is not None, self.outcome_depart is not None,
                                                     self.outcome_pick is not None and self.outcome_pick.start == "stand"))
            if self.outcome_band:
                internal_state.update(wait_band_module.initial_state(self.num_envs))
        if self.foot_force is not None:
            internal_state.update(foot_force_module.reset_state(self.num_envs))
        if self.feet_on:
            internal_state.update(feet_module.reset_state(self.num_envs))
        spec = self.randomization_spec
        mix = {}
        if self.task_mix is not None:
            mix = task_mix_module.draw(self.task_mix, jax.random.fold_in(key, task_mix_module.FOLD), self.num_envs)
            internal_state.update(mix)
        mt_box = mt_running = None
        if self.multi_task is not None:
            mt_box = multi_task_module.draw(self.multi_task, jax.random.fold_in(key, multi_task_module.FOLD), self.num_envs)
            mt_running = internal_state[multi_task_module.BOX_KEY]
            if self.multi_task.split_curricula and not self.is_evaluating:
                # Load the curriculum state of the new task before the code below reads it
                internal_state.update(multi_task_module.activate(internal_state, mt_box))

        # Domain randomization draws
        dr_state = randomization_module.reset_state(internal_state)
        internal_state.update(dr_state)
        dr_key = dr_state[randomization_module.DR_KEY]
        episode = dr_state[randomization_module.EPISODE_INDEX_KEY]

        kp_scale, kd_scale = randomization_module.actuator_scales(spec, dr_key, episode)
        internal_state["kp_scale"] = kp_scale
        internal_state["kd_scale"] = kd_scale
        internal_state["action_delay_idx"] = randomization_module.action_delay_steps(spec, dr_key, episode)
        if self.substep_delay_max:
            internal_state[randomization_module.ACTION_DELAY_SUBSTEPS_KEY] = randomization_module.action_delay_substeps(
                spec, dr_key, episode, internal_state[curriculum_module.DIFFICULTY_KEY])
        if self.joint_lag:
            internal_state[randomization_module.JOINT_LAG_KEY] = randomization_module.joint_lag_draw(spec, dr_key, episode)
            internal_state[randomization_module.JOINT_LAG_QUEUE_KEY] = jnp.zeros((self.num_envs, self.joint_lag_length, self.num_dof))
        if self.init_hold:
            internal_state[randomization_module.INIT_HOLD_LEFT_KEY] = randomization_module.init_hold_steps(spec, dr_key, episode, self.dt)
            internal_state[randomization_module.INIT_HOLD_END_KEY] = jnp.zeros((self.num_envs,), dtype=bool)

        mjx_model, _ = randomization_module.apply_friction(spec, mjx_model, dr_key, episode)
        mjx_model, _ = randomization_module.apply_joint_friction(spec, mjx_model, dr_key, episode)
        if spec.randomizes_factors:
            # The factors scale the base model, so they do not build up over the episodes
            mjx_model, factors = randomization_module.apply_factors(spec, mjx_model, self.mjx_model, dr_key, episode)
            if spec.torque_limit_factor_range is not None:
                internal_state[randomization_module.TORQUE_LIMIT_SCALE_KEY] = factors.torque_limit
        difficulty = internal_state[curriculum_module.DIFFICULTY_KEY]
        if self._corridor_replay:
            # A replay episode runs at a lower difficulty than the environment has reached
            replay, difficulty = curriculum_module.draw_replay(
                self.corridor_spec, jax.random.fold_in(key, curriculum_module.REPLAY_FOLD), difficulty)
            if self.corridor_spec.band_probability > 0.0:
                band_p = (pickup_module.lp_band_probability(self.pickup.params, internal_state, self.corridor_spec.band_probability)
                          if self.pickup is not None and self.pickup.params.start_lp_band else self.corridor_spec.band_probability)
                band, difficulty = curriculum_module.draw_band(
                    self.corridor_spec, jax.random.fold_in(key, curriculum_module.BAND_FOLD), difficulty, band_p, replay)
                internal_state[curriculum_module.BAND_KEY] = band
                replay = replay | band
            internal_state[curriculum_module.REPLAY_KEY] = replay
        if self.arena_spec is not None:
            mjx_model, data, arena_layout = self.apply_arena_terrain(
                mjx_model, data, difficulty, terrain_key, internal_state.get(curriculum_module.LENGTH_LEVEL_KEY)
            )
        elif self.velocity is not None:
            forced_type = internal_state.get(velocity_module.EVAL_TYPE_KEY)
            type_levels = (internal_state[velocity_module.TYPE_LEVELS_KEY]
                           if self.velocity.curriculum.per_type and forced_type is None else None)
            field_positions, field_half_sizes, terrain_type = self.terrain.generate(difficulty, terrain_key, forced_type, type_levels=type_levels)
            if type_levels is not None:
                internal_state[curriculum_module.DIFFICULTY_KEY] = velocity_module.type_level(type_levels, terrain_type)
            mjx_model = self.terrain.write_model(mjx_model, field_positions, field_half_sizes)
            data = self.terrain.write_geom_xpos(data, field_positions)
        else:
            mjx_model, data = self.apply_terrain(
                mjx_model, data, difficulty, terrain_key, internal_state.get(curriculum_module.LENGTH_LEVEL_KEY),
                **({"random_length": mix[task_mix_module.RANDOM_LENGTH_KEY]} if task_mix_module.RANDOM_LENGTH_KEY in mix else {}),
            )
        if self.moving_stones is not None:
            centre = terrain_module._per_world(mjx_model.geom_pos, self.num_envs)[:, self.moving_stones.stone_geom_ids, 1]
            motion = self.moving_stones.draw(jax.random.fold_in(terrain_key, 7), difficulty,
                                             self.terrain.column_count(mjx_model, self.num_envs), centre,
                                             **({"episode_moves": mix[task_mix_module.MOVING_STONES_KEY]}
                                                if task_mix_module.MOVING_STONES_KEY in mix else {}))
            internal_state.update(motion)
            mjx_model, data = self.moving_stones.place(mjx_model, data, motion)

        realism_pit = None
        if self.realism is not None:
            mjx_model, data, realism_state = self.realism.apply(
                mjx_model, data, jax.random.fold_in(terrain_key, 23), difficulty, self.env_origin)
            internal_state.update(realism_state)
            realism_pit = realism_state[realism_module.PIT_KEY]
        if self.clutter is not None:
            boxes = self.terrain.read_boxes(mjx_model, self.num_envs)
            clutter_c, clutter_h, clutter_on = self.clutter.draw(jax.random.fold_in(terrain_key, 17), *boxes,
                                                                 **({} if realism_pit is None else {"pit_depth": realism_pit}))
            mjx_model, data = self.clutter.place(mjx_model, data, clutter_c, clutter_h)
            internal_state[clutter_module.STATE_KEY] = clutter_on

        if self.sim_to_real_sole is not None:
            mjx_model = sim_to_real_module.write_sole(self.s2r, self.sim_to_real_sole, mjx_model, jax.random.fold_in(terrain_key, 11), self.num_envs)

        dof_pos, dof_vel = randomization_module.dof_state(spec, dr_key, episode, internal_state["default_dof_pos"])
        root_velocity = randomization_module.root_velocity(dr_key, episode)
        if self.rest_start_share > 0.0:
            dof_pos, dof_vel, root_velocity, _ = calm_walk_module.rest_start(
                self.rest_start_share, jax.random.fold_in(terrain_key, calm_walk_module.REST_START_FOLD), dof_pos, dof_vel, root_velocity,
                internal_state["default_dof_pos"])
        if self.init_hold and spec.init_hold_from_default:
            if spec.init_hold_share < 1.0:
                held = internal_state[randomization_module.INIT_HOLD_LEFT_KEY] > 0
                dof_pos = jnp.where(held[:, None], jnp.broadcast_to(internal_state["default_dof_pos"], dof_pos.shape), dof_pos)
                dof_vel = jnp.where(held[:, None], 0.0, dof_vel)
                root_velocity = jnp.where(held[:, None], 0.0, root_velocity)
            else:
                dof_pos = jnp.broadcast_to(internal_state["default_dof_pos"], dof_pos.shape)
                dof_vel = jnp.zeros_like(dof_vel)
                root_velocity = jnp.zeros_like(root_velocity)

        # Start from qpos0 so that the joints of scene objects are reset too
        base_quat = jnp.broadcast_to(self.init_root_quat, (self.num_envs, 4))
        qpos = jnp.broadcast_to(self.qpos0, (self.num_envs, self.mj_model.nq))
        qpos = qpos.at[:, self.root_pos_slice].set(self.init_root_pos)
        qpos = qpos.at[:, self.root_quat_slice].set(self.init_root_quat_mj)
        qpos = qpos.at[:, self.dof_qpos_addrs].set(dof_pos)

        # The root's linear velocity is in the world frame, its angular velocity in the body frame
        qvel = jnp.zeros((self.num_envs, self.mj_model.nv))
        qvel = qvel.at[:, self.root_lin_vel_slice].set(root_velocity[:, 0:3])
        qvel = qvel.at[:, self.root_ang_vel_slice].set(
            observations.quat_rotate_inverse(base_quat, root_velocity[:, 3:6])
        )
        qvel = qvel.at[:, self.dof_qvel_addrs].set(dof_vel)

        if self.arena_spec is not None:
            arena_state, spawn_pos, spawn_yaw = arena_task_module.reset(
                self.arena_spec, command_key, arena_layout, self.init_root_z,
                self._path_columns(mjx_model, internal_state))
            half = 0.5 * spawn_yaw
            turn = jnp.stack([jnp.cos(half), jnp.zeros_like(half), jnp.zeros_like(half), jnp.sin(half)], axis=-1)  # wxyz
            quat_mj = _quat_mul_wxyz(turn, jnp.broadcast_to(self.init_root_quat_mj, (self.num_envs, 4)))
            qpos = qpos.at[:, self.root_pos_slice].set(spawn_pos).at[:, self.root_quat_slice].set(quat_mj)
            base_quat = quat_mj[:, jnp.array([1, 2, 3, 0])]
            qvel = qvel.at[:, self.root_ang_vel_slice].set(observations.quat_rotate_inverse(base_quat, root_velocity[:, 3:6]))
            internal_state.update(arena_state)
            command_state = commands_module.from_internal_state(internal_state)
            root_delta = jnp.zeros((self.num_envs, 3))
            # Distractors and inner walls come before the pillars, which keep clear of them
            if self.distractors is not None:
                given = (internal_state[arena_task_module.GOAL_TOLD_KEY][:, 0] > 0.5 if self.arena_spec.told_polar
                         else jnp.ones((self.num_envs,), dtype=bool))
                decoy_half = None
                if self.pickup is not None and self.distractors.target_sizes:
                    size_key = jax.random.fold_in(command_key, 14)
                    level_now = self.pickup.draw_level(difficulty, internal_state)
                    decoy_half = jnp.stack([self.pickup.draw(jax.random.fold_in(size_key, slot), level_now,
                                                             bound=internal_state.get(pickup_module.MASS_BOUND_KEY))[0]
                                            for slot in range(self.distractors.slots)], axis=1)
                distractor_state = self.distractors.draw(jax.random.fold_in(command_key, 13), self.arena_spec, arena_layout,
                                                         internal_state, given, half=decoy_half)
                internal_state.update(distractor_state)
                mjx_model, data = self.distractors.place(mjx_model, data, distractor_state)
                if self.is_evaluating:
                    internal_state.update(self._told_eval(jax.random.fold_in(command_key, 23), arena_layout, internal_state))
            if self.inner_walls is not None:
                keep_points = [internal_state[arena_task_module.SPAWN_KEY][:, :2], internal_state[arena_task_module.GOAL_KEY][:, :2],
                               internal_state[arena_task_module.BOX_KEY][:, :2]]
                if self.distractors is not None:
                    far = jnp.full_like(internal_state[distractors_module.CENTRE_KEY][..., :2], inner_walls_module.FAR)
                    decoys = jnp.where(internal_state[distractors_module.ACTIVE_KEY][..., None], internal_state[distractors_module.CENTRE_KEY][..., :2], far)
                    keep_points.extend(decoys[:, slot] for slot in range(decoys.shape[1]))
                inner_state = self.inner_walls.draw(jax.random.fold_in(command_key, 29), difficulty, arena_layout, internal_state,
                                                    jnp.stack(keep_points, axis=1))
                internal_state.update(inner_state)
                mjx_model, data = self.inner_walls.place(mjx_model, data, inner_state)
            if self.pillars is not None:
                keepouts = self._pillar_keepouts(internal_state, arena_layout)
                pillar_state = self.pillars.draw(jax.random.fold_in(command_key, 5), difficulty, arena_layout, keepouts)
                if self.pillars.door_patrols:
                    avoid = jnp.stack([internal_state[arena_task_module.SPAWN_KEY][:, :2], internal_state[arena_task_module.GOAL_KEY][:, :2],
                                       internal_state[arena_task_module.BOX_KEY][:, :2]], axis=1)
                    pillar_state = self.pillars.patrol(jax.random.fold_in(command_key, 37), pillar_state, arena_layout, avoid)
                internal_state.update(pillar_state)
                mjx_model, data = self.pillars.place(mjx_model, data, pillar_state, sizes=True)
        elif self.velocity is not None:
            spawn_yaw = jax.random.uniform(jax.random.fold_in(command_key, 1), (self.num_envs,), minval=-jnp.pi, maxval=jnp.pi)
            spawn_ground = terrain_module.query_height(field_positions, field_half_sizes, jnp.broadcast_to(self.env_origin[:2], (self.num_envs, 2)))
            spawn_pos = jnp.broadcast_to(self.init_root_pos, (self.num_envs, 3)).at[:, 2].add(spawn_ground)
            quat_mj = velocity_module.spawn_quaternion_wxyz(spawn_yaw, self.init_root_quat_mj)
            qpos = qpos.at[:, self.root_pos_slice].set(spawn_pos).at[:, self.root_quat_slice].set(quat_mj)
            base_quat = quat_mj[:, jnp.array([1, 2, 3, 0])]
            qvel = qvel.at[:, self.root_ang_vel_slice].set(observations.quat_rotate_inverse(base_quat, root_velocity[:, 3:6]))
            commands = velocity_module.draw_commands(self.velocity.command, command_key, self.num_envs)
            if velocity_module.EVAL_COMMAND_KEY in internal_state:
                commands = internal_state[velocity_module.EVAL_COMMAND_KEY]
            spawn = jnp.broadcast_to(self.env_origin, (self.num_envs, 3))
            command_state = commands_module.CommandState(
                commands=commands, phase=jnp.zeros((self.num_envs,), dtype=jnp.int32), wait_steps=jnp.zeros((self.num_envs,), dtype=jnp.int32),
                goal_position=spawn, start_position=spawn, corridor_heading=spawn_yaw, started_backward=jnp.zeros((self.num_envs,), dtype=bool),
                distance_to_goal=jnp.zeros((self.num_envs,)), waypoint_commands=commands)
            root_delta = jnp.zeros((self.num_envs, 3))
            internal_state.update({**velocity_module.initial_state(self.num_envs), velocity_module.TERRAIN_TYPE_KEY: terrain_type})
        else:
            centred_goal = jnp.broadcast_to(self.goal_position, (self.num_envs, 3))
            goal_position = centred_goal.at[:, 1].add(self.terrain.path_end_offset(mjx_model, self.num_envs))
            goal_x_offset = getattr(self.terrain, "goal_x_offset", None)
            if goal_x_offset is not None:
                goal_position = goal_position.at[:, 0].add(goal_x_offset(mjx_model, self.num_envs))
            start_position = jnp.broadcast_to(self.env_origin, (self.num_envs, 3))
            if self.realism is not None:
                move = internal_state[realism_module.START_KEY]
                start_shift = move.at[:, 2].set(0.0)
                qpos = qpos.at[:, self.root_pos_slice].add(start_shift)
                start_position = start_position + start_shift
                half = 0.5 * move[:, 2]
                turn = jnp.stack([jnp.cos(half), jnp.zeros_like(half), jnp.zeros_like(half), jnp.sin(half)], axis=-1)  # wxyz
                quat_mj = _quat_mul_wxyz(turn, qpos[:, self.root_quat_slice])
                qpos = qpos.at[:, self.root_quat_slice].set(quat_mj)
                base_quat = quat_mj[:, jnp.array([1, 2, 3, 0])]
                qvel = qvel.at[:, self.root_ang_vel_slice].set(observations.quat_rotate_inverse(base_quat, root_velocity[:, 3:6]))
            elif self.random_start_margin > 0.0:
                start_shift = self._random_start_shift(jax.random.fold_in(command_key, 107))
                qpos = qpos.at[:, self.root_pos_slice].add(start_shift)
                start_position = start_position + start_shift
            command_state, root_delta = commands_module.reset(
                self.command_spec,
                command_key,
                goal_position=goal_position,
                start_position=start_position,
                root_pos=qpos[:, self.root_pos_slice],
                root_quat=base_quat,
                difficulty=difficulty,
                is_evaluating=self.is_evaluating,
                stone_columns=self._path_columns(mjx_model, internal_state),
                heading_reference=centred_goal,
                path=self._command_path(mjx_model),
                turn_active=(jnp.zeros((self.num_envs,), dtype=bool) if self._home_backward
                             else mix.get(task_mix_module.FORWARD_BOX_KEY) if mt_box is None else mt_box),
                random_wait=mix.get(task_mix_module.RANDOM_WAIT_KEY),
                **({} if mt_box is None else {
                    "box_task": mt_box,
                    "backward_probability": jnp.where(mt_box, float(self.command_spec.backward_start_probability or 0.0),
                                                      self.multi_task.backward_probability)}),
            )
            if self.command_spec.return_walk_radius > 0.0:
                internal_state[FAR_GOAL_KEY] = goal_position[:, :2]
        if self.box_task is not None:
            command_state, box_state, box_root_delta, dof_pos, dof_vel, box_qpos, box_root_yaw = self.box_task.reset(
                jax.random.fold_in(command_key, 1), self.terrain, mjx_model, self.num_envs, command_state,
                internal_state["default_dof_pos"], dof_pos, dof_vel, self.is_evaluating,
                root_pos=qpos[:, self.root_pos_slice] + root_delta, root_quat=base_quat,
                helper_level=internal_state.get(stairs_box_module.HELPER_LEVEL_KEY),
                start_probabilities=(stairs_box_module.adaptive_probabilities(
                    self.box_task.params, jnp.stack([internal_state[key] for key in stairs_box_module.START_FAIL_KEYS]))
                    if self.box_task.params.adaptive_starts else None),
            )
            root_delta = root_delta + box_root_delta
            if self.box_task.params.hold_start_turned:
                half = 0.5 * box_root_yaw
                turn = jnp.stack([jnp.cos(half), jnp.zeros_like(half), jnp.zeros_like(half), jnp.sin(half)], axis=-1)  # wxyz
                qpos = qpos.at[:, self.root_quat_slice].set(_quat_mul_wxyz(turn, qpos[:, self.root_quat_slice]))
                c, s_ = jnp.cos(box_root_yaw), jnp.sin(box_root_yaw)
                lin = qvel[:, self.root_lin_vel_slice]
                qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.stack([c * lin[:, 0] - s_ * lin[:, 1], s_ * lin[:, 0] + c * lin[:, 1], lin[:, 2]], axis=-1))
            qpos = qpos.at[:, self.dof_qpos_addrs].set(dof_pos)
            qvel = qvel.at[:, self.dof_qvel_addrs].set(dof_vel)
            qpos = qpos.at[:, self.box_task.box_qpos].set(box_qpos)
            qvel = qvel.at[:, self.box_task.box_qvel].set(0.0)
            internal_state.update(box_state)
            if self.box_task.params.mass_curriculum:
                mjx_model = self.box_task.write_mass(mjx_model, internal_state[stairs_box_module.MASS_LEVEL_KEY], self.num_envs)
        if self.pickup is not None and self.arena_spec is not None:
            mjx_model, qpos, qvel = self._pickup_reset_arena(mjx_model, internal_state, command_key, difficulty, qpos, qvel, dof_pos, dof_vel)
            command_state = commands_module.from_internal_state(internal_state)
        elif self.pickup is not None:
            mjx_model, qpos, qvel, root_delta, command_state = self._pickup_reset(
                mjx_model, internal_state, command_key, difficulty, goal_position, command_state, qpos, qvel, dof_pos, dof_vel, root_delta,
                **({} if mt_box is None else {"mt_box": mt_box, "mt_running": mt_running}))
            if mt_box is not None:
                internal_state.update(multi_task_module.flag_entries(mt_box))
            if self.init_hold_box_home:
                home = (internal_state[pickup_module.START_KEY] == pickup_module.SPAWN) & ~command_state.started_backward
                internal_state[randomization_module.INIT_HOLD_LEFT_KEY] = jnp.where(
                    home, internal_state[randomization_module.INIT_HOLD_LEFT_KEY], 0).astype(jnp.int32)
            if self.pickup.params.command_after_starts:
                command_state = commands_module.update_commands(
                    self.command_spec, command_state, qpos[:, self.root_pos_slice] + root_delta,
                    qpos[:, self.root_quat_slice][:, jnp.array([1, 2, 3, 0])],
                    self._path_columns(mjx_model, internal_state), self._command_path(mjx_model))
        qpos = qpos.at[:, self.root_pos_slice].add(root_delta)
        if self.narrow is not None:
            half = (internal_state[pickup_module.HALF_KEY] if self.pickup is not None
                    else jnp.broadcast_to(jnp.asarray(narrow_module.NOMINAL_HALF), (self.num_envs, 3)))
            keep_points = [internal_state[arena_task_module.SPAWN_KEY][:, :2], internal_state[arena_task_module.GOAL_KEY][:, :2],
                           internal_state[arena_task_module.BOX_KEY][:, :2], qpos[:, self.root_pos_slice][:, :2]]
            if self.distractors is not None:
                far = jnp.full_like(internal_state[distractors_module.CENTRE_KEY][..., :2], narrow_module.FAR)
                decoys = jnp.where(internal_state[distractors_module.ACTIVE_KEY][..., None], internal_state[distractors_module.CENTRE_KEY][..., :2], far)
                keep_points.extend(decoys[:, slot] for slot in range(decoys.shape[1]))
            narrow_state = self.narrow.draw(jax.random.fold_in(command_key, 41), difficulty, arena_layout, internal_state, half,
                                            jnp.stack(keep_points, axis=1))
            internal_state.update(narrow_state)
            mjx_model, data = self.narrow.place(mjx_model, data, narrow_state)
        if self.carry_box is not None:
            if self.arena_spec is not None:
                box_goal = jnp.concatenate([internal_state[arena_task_module.GOAL_KEY], jnp.zeros((self.num_envs, 1))], axis=-1)
                box_heading = internal_state[arena_task_module.BOX_KEY][:, 2]
                box_attached = jnp.zeros((self.num_envs,), dtype=bool)
                box_ground = arena_task_module.box_ground_height(internal_state) if self.arena_floors else None
            else:
                box_goal, box_heading, box_attached = goal_position, command_state.corridor_heading, command_state.started_backward
                box_ground = None
                box_path = self._command_path(mjx_model)
                if box_path is not None:
                    box_heading = box_path.heading(goal_position[:, :2])
                    box_ground = box_path.top_landing_height()
            box_size = {}
            if self.carry_box.size_scale_range is not None:
                half = self.carry_box.draw_size(jax.random.fold_in(command_key, 9), self.num_envs)
                mjx_model = self.carry_box.write_size(mjx_model, half)
                box_size = {"half_size": half}
            box_park = {}
            if task_mix_module.FORWARD_BOX_KEY in mix:
                # Episodes without the box park it below the start platform, out of every view
                park = jnp.broadcast_to(self.env_origin.at[2].add(-carry_box_module.PARK_DEPTH), (self.num_envs, 3))
                box_park = {"parked": ~mix[task_mix_module.FORWARD_BOX_KEY], "park_position": park}
            box_entries, box_qpos = self.carry_box.reset(
                box_goal, box_heading, box_attached, qpos[:, self.root_pos_slice], qpos[:, self.root_quat_slice],
                **({} if box_ground is None else {"ground_z": box_ground}), **box_size, **box_park,
            )
            qpos = qpos.at[:, self.carry_box.qpos_address : self.carry_box.qpos_address + 7].set(box_qpos)
            qvel = qvel.at[:, self.carry_box.qvel_address : self.carry_box.qvel_address + 6].set(0.0)
            internal_state.update(box_entries)

        phase_offset, gait_freq, phase_dt = commands_module.reset_gait(
            self.gait_spec, gait_key, self.num_envs, self.is_evaluating
        )
        episode_length = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        internal_state.update(
            actions=jnp.zeros((self.num_envs, self.dim_actions)),
            prev_actions=jnp.zeros((self.num_envs, self.dim_actions)),
            joint_actions=jnp.zeros((self.num_envs, self.num_dof)),
            memory_actions=jnp.zeros((self.num_envs, self.memory_action_dim)),
            action_queue=jnp.zeros((self.num_envs, self.action_queue_length, self.num_dof)),
            **({watchdog_module.MEAN_QUEUE_KEY: jnp.zeros((self.num_envs, self.action_queue_length, self.num_dof))}
               if self._watchdog_mean_queue else {}),
            torques=jnp.zeros((self.num_envs, self.num_dof)),
            episode_length=episode_length,
            gait_freq=gait_freq,
            phase_dt=phase_dt,
            phase_offset=phase_offset,
            gait_phase=commands_module.gait_phase(
                self.gait_spec, episode_length, phase_dt, phase_offset, command_state.commands,
                force_run=self._gait_force_run(command_state.phase),
            ),
            **command_state.to_internal_state(),
        )
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=jnp.zeros((self.num_envs, self.mj_model.nu)))
        if self.moving_stones is not None:
            # The reset set the stone joints to rest, so the moving stones get their velocity again
            _, data = self.moving_stones.place(mjx_model, data, moving_stones_module.MovingStones.from_internal_state(internal_state))
        if self.observations_need_start_pose:
            internal_state[observations.START_POSE_KEY] = observations.start_pose(qpos[:, self.root_pos_slice], qpos[:, self.root_quat_slice])
        if self.odometer_self_start:
            quat = qpos[:, self.root_quat_slice]
            twist = 2.0 * jnp.arctan2(quat[:, 3], quat[:, 0])
            internal_state[observations.ODO_SELF_START_KEY] = jnp.concatenate(
                [qpos[:, self.root_pos_slice][:, :2], jnp.arctan2(jnp.sin(twist), jnp.cos(twist))[:, None]], axis=-1).astype(jnp.float32)
        if self.observations_need_own_step:
            internal_state[observations.ODO_PREV_POSE_KEY] = observations.planar_pose_wxyz(qpos[:, self.root_pos_slice], qpos[:, self.root_quat_slice])
        if self.dq_mean_steps:
            internal_state[dq_mean_module.KEY] = dq_mean_module.reset_state(
                self.dq_mean_steps, self._dq_mean_q(data.qpos[:, self.dof_qpos_addrs], internal_state))
        return mjx_model, data, internal_state

    def _pick_open(self, internal_state):
        """Return where the waiting time is over and the pick-up may begin, or None when unused."""
        if self.pickup is None or not self.pickup.params.pick_after_wait:
            return None
        command_state = commands_module.from_internal_state(internal_state)
        return (command_state.phase >= 2) | ((command_state.phase == 1) & commands_module.wait_over(self.command_spec, command_state))

    def _push_gate(self, internal_state: Dict[str, Any]) -> jax.Array | None:
        """Return where the robot is off the stepping stones and holds no box. None when unused."""
        if self.randomization_spec.push_gated_probability is None:
            return None
        if self.arena_spec is None:
            raise ValueError("push_randomizer_state.gated_probability is the arena's (its stones and box decide the gate)")
        stage = internal_state[arena_task_module.STAGE_KEY]
        on_stones = (stage == arena_task_module.CORRIDOR_OUT) | (stage == arena_task_module.CORRIDOR_BACK)
        if self.arena_spec.topology:
            out = (stage == arena_task_module.CORRIDOR_OUT) & internal_state[arena_task_module.OUT_STONES_KEY]
            back = (stage == arena_task_module.CORRIDOR_BACK) & internal_state[arena_task_module.BACK_STONES_KEY]
            on_stones = out | back
        if self.pickup is not None:
            held = internal_state[pickup_module.PICKED_KEY] & ~internal_state[pickup_module.PLACED_KEY]
        elif self.carry_box is not None:
            held = internal_state[carry_box_module.ATTACHED_KEY]
        else:
            held = jnp.zeros_like(on_stones)
        return ~on_stones & ~held

    def _pickup_snapshot(self, data, internal_state, picked_before, goal=None, heading=None):
        """Store the state at the pick-up of the box, in the frame of the pick point."""
        pk = self.pickup
        start = internal_state[pickup_module.START_KEY]
        own = ((start == pickup_module.PICK) | (start == pickup_module.RISE) | (start == pickup_module.SPAWN)
               | (start == pickup_module.SQUAT) | (start == pickup_module.SQUAT_RISE))
        new = internal_state[pickup_module.PICKED_KEY] & ~picked_before & own
        goal = internal_state[commands_module.GOAL_POSITION_KEY] if goal is None else goal
        heading = internal_state[commands_module.CORRIDOR_HEADING_KEY] if heading is None else heading
        c, s_ = jnp.cos(heading), jnp.sin(heading)

        def to_frame(v):
            return jnp.stack([c * v[:, 0] + s_ * v[:, 1], -s_ * v[:, 0] + c * v[:, 1], v[:, 2]], axis=-1)

        zero = jnp.zeros_like(heading)
        yaw_inv = jnp.stack([jnp.cos(0.5 * heading), zero, zero, -jnp.sin(0.5 * heading)], axis=-1)
        q, qd = data.qpos, data.qvel
        snap = {
            pickup_module.SNAP_Q_KEY: q[:, self.dof_qpos_addrs], pickup_module.SNAP_QD_KEY: qd[:, self.dof_qvel_addrs],
            pickup_module.SNAP_ROOT_KEY: jnp.concatenate([to_frame(q[:, self.root_pos_slice] - goal),
                                                          _quat_mul_wxyz(yaw_inv, q[:, self.root_quat_slice])], axis=-1),
            pickup_module.SNAP_ROOT_VEL_KEY: jnp.concatenate([to_frame(qd[:, self.root_lin_vel_slice]), qd[:, self.root_ang_vel_slice]], axis=-1),
            pickup_module.SNAP_BOX_KEY: jnp.concatenate([to_frame(q[:, pk.box_qpos : pk.box_qpos + 3] - goal),
                                                         _quat_mul_wxyz(yaw_inv, q[:, pk.box_qpos + 3 : pk.box_qpos + 7])], axis=-1),
            pickup_module.SNAP_BOX_VEL_KEY: jnp.concatenate([to_frame(qd[:, pk.box_qvel : pk.box_qvel + 3]),
                                                             qd[:, pk.box_qvel + 3 : pk.box_qvel + 6]], axis=-1),
            pickup_module.SNAP_HALF_KEY: internal_state[pickup_module.HALF_KEY], pickup_module.SNAP_MASS_KEY: internal_state[pickup_module.MASS_KEY],
        }
        out = {key: jnp.where(new.reshape((-1,) + (1,) * (value.ndim - 1)), value, internal_state[key]) for key, value in snap.items()}
        out[pickup_module.SNAP_VALID_KEY] = internal_state[pickup_module.SNAP_VALID_KEY] | new
        return out

    def _home_snapshot(self, data, internal_state, phase_before):
        """Store the state at the return to the start with the box, in the start's frame."""
        pk = self.pickup
        phase = internal_state[commands_module.PHASE_KEY]
        new = ((phase == 3) & (phase_before != 3) & internal_state[pickup_module.PICKED_KEY] & ~internal_state[pickup_module.PLACED_KEY]
               & (internal_state[pickup_module.START_KEY] != pickup_module.PLACE))
        n = phase.shape[0]
        home = pickup_module.home_snapshot_origin(pk.params, jnp.broadcast_to(self.env_origin, (n, 3)),
                                                  internal_state[commands_module.START_POSITION_KEY])
        heading = internal_state[commands_module.CORRIDOR_HEADING_KEY]
        c, s_ = jnp.cos(heading), jnp.sin(heading)

        def to_frame(v, origin=None):
            d = v if origin is None else v - origin
            return jnp.stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1], v[:, 2]], axis=-1)  # z absolute

        zero = jnp.zeros_like(heading)
        yaw_inv = jnp.stack([jnp.cos(0.5 * heading), zero, zero, -jnp.sin(0.5 * heading)], axis=-1)
        q, qd = data.qpos, data.qvel
        snap = {
            pickup_module.HSNAP_Q_KEY: q[:, self.dof_qpos_addrs], pickup_module.HSNAP_QD_KEY: qd[:, self.dof_qvel_addrs],
            pickup_module.HSNAP_ROOT_KEY: jnp.concatenate([to_frame(q[:, self.root_pos_slice], home),
                                                           _quat_mul_wxyz(yaw_inv, q[:, self.root_quat_slice])], axis=-1),
            pickup_module.HSNAP_ROOT_VEL_KEY: jnp.concatenate([to_frame(qd[:, self.root_lin_vel_slice]), qd[:, self.root_ang_vel_slice]], axis=-1),
            pickup_module.HSNAP_BOX_KEY: jnp.concatenate([to_frame(q[:, pk.box_qpos : pk.box_qpos + 3], home),
                                                          _quat_mul_wxyz(yaw_inv, q[:, pk.box_qpos + 3 : pk.box_qpos + 7])], axis=-1),
            pickup_module.HSNAP_BOX_VEL_KEY: jnp.concatenate([to_frame(qd[:, pk.box_qvel : pk.box_qvel + 3]),
                                                              qd[:, pk.box_qvel + 3 : pk.box_qvel + 6]], axis=-1),
            pickup_module.HSNAP_HALF_KEY: internal_state[pickup_module.HALF_KEY], pickup_module.HSNAP_MASS_KEY: internal_state[pickup_module.MASS_KEY],
        }
        out = {key: jnp.where(new.reshape((-1,) + (1,) * (value.ndim - 1)), value, internal_state[key]) for key, value in snap.items()}
        out[pickup_module.HSNAP_VALID_KEY] = internal_state[pickup_module.HSNAP_VALID_KEY] | new
        return out

    def _lift_snapshot(self, data, internal_state, v):
        """Store the state when the lift of the box is due, in the box rest frame."""
        pk = self.pickup
        rest = internal_state[pickup_module.REST_KEY][:, :2]
        support = v.bottom - v.support_gap
        heading = internal_state[commands_module.CORRIDOR_HEADING_KEY]
        c, s_ = jnp.cos(heading), jnp.sin(heading)

        def to_frame(vec, origin=True):
            d = vec[:, :2] - rest if origin else vec[:, :2]
            z = vec[:, 2] - support if origin else vec[:, 2]
            return jnp.stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1], z], axis=-1)

        zero = jnp.zeros_like(heading)
        yaw_inv = jnp.stack([jnp.cos(0.5 * heading), zero, zero, -jnp.sin(0.5 * heading)], axis=-1)
        q, qd = data.qpos, data.qvel
        now = {
            pickup_module.LSNAP_Q_KEY: q[:, self.dof_qpos_addrs], pickup_module.LSNAP_QD_KEY: qd[:, self.dof_qvel_addrs],
            pickup_module.LSNAP_ROOT_KEY: jnp.concatenate([to_frame(q[:, self.root_pos_slice]),
                                                           _quat_mul_wxyz(yaw_inv, q[:, self.root_quat_slice])], axis=-1),
            pickup_module.LSNAP_ROOT_VEL_KEY: jnp.concatenate([to_frame(qd[:, self.root_lin_vel_slice], origin=False),
                                                               qd[:, self.root_ang_vel_slice]], axis=-1),
            pickup_module.LSNAP_BOX_KEY: jnp.concatenate([to_frame(q[:, pk.box_qpos : pk.box_qpos + 3]),
                                                          _quat_mul_wxyz(yaw_inv, q[:, pk.box_qpos + 3 : pk.box_qpos + 7])], axis=-1),
            pickup_module.LSNAP_BOX_VEL_KEY: jnp.concatenate([to_frame(qd[:, pk.box_qvel : pk.box_qvel + 3], origin=False),
                                                              qd[:, pk.box_qvel + 3 : pk.box_qvel + 6]], axis=-1),
            pickup_module.LSNAP_GAP_KEY: v.support_gap,
        }
        if pk.params.setdown_snapshot_max_tilt > 0.0:
            root = q[:, self.root_quat_slice]
            norm = jnp.maximum(jnp.sum(root * root, axis=-1), 1e-12)
            cos_tilt = 1.0 - 2.0 * (root[:, 1] * root[:, 1] + root[:, 2] * root[:, 2]) / norm
            return pickup_module.lift_snapshot_update(pk.params, v, internal_state, now, pelvis_cos_tilt=cos_tilt)
        return pickup_module.lift_snapshot_update(pk.params, v, internal_state, now)

    def _arrival_snapshot(self, data, internal_state, v):
        """Store the state when the robot first reaches the box, in the box rest frame."""
        pk = self.pickup
        ready = pickup_module.arrival_snapshot_ready(pk.params, v, internal_state)
        rest = internal_state[pickup_module.REST_KEY]
        floor = rest[:, 2] - internal_state[pickup_module.HALF_KEY][:, 2]
        heading = internal_state[commands_module.CORRIDOR_HEADING_KEY]
        c, s_ = jnp.cos(heading), jnp.sin(heading)

        def to_frame(vec, origin=True):
            d = vec[:, :2] - rest[:, :2] if origin else vec[:, :2]
            z = vec[:, 2] - floor if origin else vec[:, 2]
            return jnp.stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1], z], axis=-1)

        zero = jnp.zeros_like(heading)
        yaw_inv = jnp.stack([jnp.cos(0.5 * heading), zero, zero, -jnp.sin(0.5 * heading)], axis=-1)
        q, qd = data.qpos, data.qvel
        snap = {
            pickup_module.ASNAP_Q_KEY: q[:, self.dof_qpos_addrs], pickup_module.ASNAP_QD_KEY: qd[:, self.dof_qvel_addrs],
            pickup_module.ASNAP_ROOT_KEY: jnp.concatenate([to_frame(q[:, self.root_pos_slice]),
                                                           _quat_mul_wxyz(yaw_inv, q[:, self.root_quat_slice])], axis=-1),
            pickup_module.ASNAP_ROOT_VEL_KEY: jnp.concatenate([to_frame(qd[:, self.root_lin_vel_slice], origin=False),
                                                               qd[:, self.root_ang_vel_slice]], axis=-1),
            pickup_module.ASNAP_HALF_KEY: internal_state[pickup_module.HALF_KEY], pickup_module.ASNAP_MASS_KEY: internal_state[pickup_module.MASS_KEY],
        }
        out = {key: jnp.where(ready.reshape((-1,) + (1,) * (value.ndim - 1)), value, internal_state[key]) for key, value in snap.items()}
        out[pickup_module.ASNAP_VALID_KEY] = internal_state[pickup_module.ASNAP_VALID_KEY] | ready
        out[pickup_module.ASNAP_TAKEN_KEY] = internal_state[pickup_module.ASNAP_TAKEN_KEY] | ready
        return out

    def _arena_home_snapshot(self, data, internal_state, stage_before):
        pk = self.pickup
        at = arena_task_module
        stage = internal_state[at.STAGE_KEY]
        new = ((stage == at.DONE) & (stage_before != at.DONE) & internal_state[pickup_module.PICKED_KEY]
               & ~internal_state[pickup_module.PLACED_KEY] & (internal_state[pickup_module.START_KEY] != pickup_module.PLACE))
        home = internal_state[at.SPAWN_KEY][:, :2]
        floor = (jnp.where(internal_state[at.SPAWN_UPPER_KEY], internal_state[at.FLOOR_HEIGHT_KEY][:, 0], 0.0)
                 if self.arena_floors else jnp.zeros_like(home[:, 0]))
        target = internal_state[pickup_module.TARGET_KEY][:, :2]
        heading = jnp.arctan2(target[:, 1] - home[:, 1], target[:, 0] - home[:, 0])
        c, s_ = jnp.cos(heading), jnp.sin(heading)

        def to_frame(v, origin=None):
            d = v[:, :2] if origin is None else v[:, :2] - origin
            z = v[:, 2] if origin is None else v[:, 2] - floor
            return jnp.stack([c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1], z], axis=-1)

        zero = jnp.zeros_like(heading)
        yaw_inv = jnp.stack([jnp.cos(0.5 * heading), zero, zero, -jnp.sin(0.5 * heading)], axis=-1)
        q, qd = data.qpos, data.qvel
        snap = {
            pickup_module.HSNAP_Q_KEY: q[:, self.dof_qpos_addrs], pickup_module.HSNAP_QD_KEY: qd[:, self.dof_qvel_addrs],
            pickup_module.HSNAP_ROOT_KEY: jnp.concatenate([to_frame(q[:, self.root_pos_slice], home),
                                                           _quat_mul_wxyz(yaw_inv, q[:, self.root_quat_slice])], axis=-1),
            pickup_module.HSNAP_ROOT_VEL_KEY: jnp.concatenate([to_frame(qd[:, self.root_lin_vel_slice]), qd[:, self.root_ang_vel_slice]], axis=-1),
            pickup_module.HSNAP_BOX_KEY: jnp.concatenate([to_frame(q[:, pk.box_qpos : pk.box_qpos + 3], home),
                                                          _quat_mul_wxyz(yaw_inv, q[:, pk.box_qpos + 3 : pk.box_qpos + 7])], axis=-1),
            pickup_module.HSNAP_BOX_VEL_KEY: jnp.concatenate([to_frame(qd[:, pk.box_qvel : pk.box_qvel + 3]),
                                                              qd[:, pk.box_qvel + 3 : pk.box_qvel + 6]], axis=-1),
            pickup_module.HSNAP_HALF_KEY: internal_state[pickup_module.HALF_KEY], pickup_module.HSNAP_MASS_KEY: internal_state[pickup_module.MASS_KEY],
        }
        out = {key: jnp.where(new.reshape((-1,) + (1,) * (value.ndim - 1)), value, internal_state[key]) for key, value in snap.items()}
        out[pickup_module.HSNAP_VALID_KEY] = internal_state[pickup_module.HSNAP_VALID_KEY] | new
        return out

    def _check_home_backward(self):
        if not self.command_spec.return_turn:
            raise ValueError("pickup.home_backward needs the command's return_turn (the return's turn latch, set from the reset)")
        if self.arena_spec is not None or self.multi_task is not None or self.task_mix is not None:
            raise ValueError("pickup.home_backward runs on the corridor's box line: not the arena, the multi-task union or the task mix")
        if self.realism is not None and self.realism.robot_front_room <= 0.0:
            raise ValueError("pickup.home_backward on the realism course needs the box's room in front of the start "
                             f"(terrain_config {realism_module.FRONT_ROOM_KEY})")

    def _pickup_reset(self, mjx_model, internal_state, command_key, difficulty, goal_position, command_state, qpos, qvel, dof_pos, dof_vel,
                      root_delta, mt_box=None, mt_running=None):
        """Draw the box and the start type of an episode. Updates internal_state in place."""
        pk = self.pickup
        n = self.num_envs
        level = pk.draw_level(difficulty, internal_state)
        friction = terrain_module._per_world(mjx_model.geom_friction, n)[:, pk.box_geom, 0]
        physics = pk.draw_physics(jax.random.fold_in(command_key, 41), n) if pk.params.box_physics else None
        if physics is not None:
            friction = physics[:, 0]
        half, mass = pk.draw(jax.random.fold_in(command_key, 9), level, friction, bound=internal_state.get(pickup_module.MASS_BOUND_KEY))
        lp = pk.params.start_lp and not self.is_evaluating
        fade = pickup_module.start_fade(pk.params, difficulty)
        if fade is not None and mt_box is not None:
            raise ValueError("pickup: the start fade (start_fade_level) does not combine with the multi-task floors")
        starts = pickup_module.draw_starts(pk.params, jax.random.fold_in(command_key, 10), command_state.started_backward,
                                           allowed=(not self.is_evaluating) or pk.params.starts_in_eval,
                                           shares=pickup_module.lp_shares(pk.params, internal_state) if lp else None,
                                           **({} if fade is None else {"fade": fade}))
        starts = pickup_module.set_small_starts(pk.params, starts, half)
        approach = jnp.zeros((n,), dtype=bool)
        approach_on = pk.params.approach_start_probability > 0.0 and ((not self.is_evaluating) or pk.params.starts_in_eval)
        if lp and pickup_module.lp_approach_on(pk.params):
            approach = starts == pickup_module.LP_APPROACH
            starts = jnp.where(approach, pickup_module.PICK, starts).astype(jnp.int32)
        elif approach_on:
            u_ap = jax.random.uniform(jax.random.fold_in(command_key, 81), (n,))
            approach = (starts == pickup_module.SPAWN) & ~command_state.started_backward & (u_ap < pickup_module.approach_spawn_share(pk.params))
            starts = jnp.where(approach, pickup_module.PICK, starts).astype(jnp.int32)
        if pk.params.return_needs_way_out and not pk.params.carry_any_level:
            on_return = (starts == pickup_module.CARRY) | (starts == pickup_module.WALK)
            starts = jnp.where(on_return & (difficulty > 0.0), pickup_module.SPAWN, starts).astype(jnp.int32)
        floor_mask = None if mt_box is None else (mt_running, mt_box)
        if pk.params.spawn_min_share > 0.0 and not self.is_evaluating:
            starts = pickup_module.spawn_floor(pk.params, jax.random.fold_in(command_key, 47), starts, internal_state[pickup_module.START_KEY],
                                               **({} if floor_mask is None else {"mask": floor_mask}))
        if (pk.params.lift_find_squat > 0.0 or pk.params.lift_find_pick > 0.0) and not self.is_evaluating:
            if floor_mask is not None:
                raise ValueError("pickup: the lift-finding starts (lift_find_*) do not combine with the multi-task floors")
            squat_floor, pick_floor = pickup_module.lift_find_floors(pk.params, internal_state)
            starts = pickup_module.start_floor_dyn(starts, internal_state[pickup_module.START_KEY], pickup_module.SQUAT, squat_floor)
            starts = pickup_module.start_floor_dyn(starts, internal_state[pickup_module.START_KEY], pickup_module.PICK, pick_floor)
        elif pk.params.squat_min_share > 0.0 and not self.is_evaluating and fade is not None:
            small_mask = pickup_module.set_small_floor_mask(pk.params, internal_state[pickup_module.HALF_KEY], half)
            starts = pickup_module.start_floor_faded(jax.random.fold_in(command_key, 49), starts, internal_state[pickup_module.START_KEY],
                                                     pickup_module.SQUAT, pk.params.squat_min_share, fade,
                                                     **({} if small_mask is None else {"mask": small_mask}))
        elif pk.params.squat_min_share > 0.0 and not self.is_evaluating:
            small_mask = pickup_module.set_small_floor_mask(pk.params, internal_state[pickup_module.HALF_KEY], half)
            sq_mask = floor_mask if small_mask is None else small_mask
            starts = pickup_module.start_floor(jax.random.fold_in(command_key, 49), starts, internal_state[pickup_module.START_KEY],
                                               pickup_module.SQUAT, pk.params.squat_min_share,
                                               **({} if sq_mask is None else {"mask": sq_mask}))
        if mt_box is not None:
            starts = jnp.where(mt_box, starts, pickup_module.SPAWN).astype(jnp.int32)
        approach = approach & (starts == pickup_module.PICK)
        drawn_pick = (starts == pickup_module.PICK) & ~approach
        squat = (starts == pickup_module.SQUAT) | (starts == pickup_module.SQUAT_RISE)
        frame = None
        if pk.floor_frames is not None:
            k = jax.random.randint(jax.random.fold_in(command_key, 11), (n,), 0, pk.floor_frames["joint_pos"].shape[0])
            if pk.params.squat_curriculum:
                k, stand = pickup_module.squat_frame_draw(pk, jax.random.fold_in(command_key, 25), internal_state[pickup_module.SQUAT_DMIN_KEY], n)
                starts = jnp.where(squat & stand, pickup_module.PICK, starts).astype(jnp.int32)
                squat = squat & ~stand
            frame = {name: jnp.asarray(value)[k] for name, value in pk.floor_frames.items()}
            half = jnp.where(squat[:, None], frame["box_half"], half)
            level = jnp.where(squat, 1.0, level)
        walk = starts == pickup_module.WALK
        carry_frame = None
        if pk.carry_frames is not None:
            kw = jax.random.randint(jax.random.fold_in(command_key, 14), (n,), 0, pk.carry_frames["joint_pos"].shape[0])
            carry_frame = {name: jnp.asarray(value)[kw] for name, value in pk.carry_frames.items()}
            half = jnp.where(walk[:, None], carry_frame["box_half"], half)
        own = jnp.zeros((n,), dtype=bool)
        if pk.params.carry_from_pick > 0.0:
            u_own = jax.random.uniform(jax.random.fold_in(command_key, 16), (n,))
            own = ((starts == pickup_module.CARRY) & ~command_state.started_backward & (u_own < pk.params.carry_from_pick)
                   & internal_state[pickup_module.SNAP_VALID_KEY])
            starts = jnp.where(own, pickup_module.CARRY_OWN, starts).astype(jnp.int32)
            half = jnp.where(own[:, None], internal_state[pickup_module.SNAP_HALF_KEY], half)
            mass = jnp.where(own, internal_state[pickup_module.SNAP_MASS_KEY], mass)
        sd_lift = jnp.zeros((n,), dtype=bool)
        if pk.params.setdown_from_lift > 0.0:
            u_sd = jax.random.uniform(jax.random.fold_in(command_key, 59), (n,))
            if lp:
                drawn = starts == pickup_module.SETDOWN
                sd_lift = drawn & internal_state[pickup_module.LSNAP_VALID_KEY]
                starts = jnp.where(drawn & ~sd_lift, pickup_module.PLACE, starts).astype(jnp.int32)
            else:
                sd_lift = ((starts == pickup_module.PLACE) & (u_sd < pk.params.setdown_from_lift)
                           & internal_state[pickup_module.LSNAP_VALID_KEY])
                starts = jnp.where(sd_lift, pickup_module.SETDOWN, starts).astype(jnp.int32)
            half = jnp.where(sd_lift[:, None], internal_state[pickup_module.LSNAP_HALF_KEY], half)
            mass = jnp.where(sd_lift, internal_state[pickup_module.LSNAP_MASS_KEY], mass)
        place_own = jnp.zeros((n,), dtype=bool)
        if pk.params.place_from_home > 0.0:
            u_po = jax.random.uniform(jax.random.fold_in(command_key, 48), (n,))
            place_own = (starts == pickup_module.PLACE) & (u_po < pk.params.place_from_home) & internal_state[pickup_module.HSNAP_VALID_KEY]
            half = jnp.where(place_own[:, None], internal_state[pickup_module.HSNAP_HALF_KEY], half)
            mass = jnp.where(place_own, internal_state[pickup_module.HSNAP_MASS_KEY], mass)
        pick_own = jnp.zeros((n,), dtype=bool)
        if pk.params.pick_from_arrival > 0.0 and not self.is_evaluating:
            u_pa = jax.random.uniform(jax.random.fold_in(command_key, 71), (n,))
            pick_own = drawn_pick & (u_pa < pk.params.pick_from_arrival) & internal_state[pickup_module.ASNAP_VALID_KEY]
            half = jnp.where(pick_own[:, None], internal_state[pickup_module.ASNAP_HALF_KEY], half)
            mass = jnp.where(pick_own, internal_state[pickup_module.ASNAP_MASS_KEY], mass)
        pick_walk = jnp.zeros((n,), dtype=bool)
        u_pw = jax.random.uniform(jax.random.fold_in(command_key, 72), (n, 2))
        if pk.params.pick_walk_share > 0.0:
            pick_walk = drawn_pick & ~pick_own & (u_pw[:, 0] < pk.params.pick_walk_share)
        knocked = jnp.zeros((n,), dtype=bool)
        if pk.params.knocked_pick_share > 0.0:
            u_kb = jax.random.uniform(jax.random.fold_in(command_key, 93), (n,))
            knocked = drawn_pick & ~pick_own & ~pick_walk & (u_kb < pk.params.knocked_pick_share)
        mjx_model = pk.write_box(mjx_model, half, mass, physics)
        home = pickup_module.reset_home(pk.params, jnp.broadcast_to(self.env_origin, (n, 3)), command_state.start_position)
        layout = pickup_module.reset_layout(pk, goal_position, home, command_state.corridor_heading, half)
        if pk.params.fit_mats:
            layout, goal_position, _, _ = pickup_module.fit_to_mats(
                layout, goal_position, command_state.corridor_heading, half,
                self._realism_mat(mjx_model, realism_module.FAR_MAT), self._realism_mat(mjx_model, realism_module.START_MAT),
                backward=pk.params.home_backward)
            command_state = command_state.replace(goal_position=jnp.where(
                command_state.started_backward[:, None], command_state.goal_position, goal_position))
            if FAR_GOAL_KEY in internal_state:
                internal_state[FAR_GOAL_KEY] = goal_position[:, :2]
        if pk.params.knocked_pick_share > 0.0:
            rest_kb, _ = pickup_module.knocked_rest(pk.params, jax.random.fold_in(command_key, 94), goal_position, command_state.corridor_heading,
                                                    half, layout[pickup_module.REST_KEY], knocked,
                                                    (terrain_module.FAR_PLATFORM_HALF_LENGTH, terrain_module.FAR_PLATFORM_HALF_WIDTH))
            layout = {**layout, pickup_module.REST_KEY: rest_kb}
        at_goal = (starts == pickup_module.PICK) | (starts == pickup_module.RISE)
        at_home = starts == pickup_module.PLACE
        if pk.params.setdown_from_lift > 0.0:
            at_home = at_home | sd_lift
        at_far = ((starts == pickup_module.CARRY) | own) & ~command_state.started_backward
        u_turn = jax.random.uniform(jax.random.fold_in(command_key, 12), (n, 2))
        turn_scale = 1.0
        if pk.params.carry_turn_adaptive:
            turn_scale = 1.0 - jnp.clip(internal_state.get("pickup_rate_placed_carry", jnp.zeros(())), 0.0, 1.0)
        turned_carry = at_far & ~own & (u_turn[:, 0] < pk.params.carry_start_turned * turn_scale)
        u_part = jax.random.uniform(jax.random.fold_in(command_key, 13), (n, 2))
        partial_carry = at_far & ~turned_carry & (u_part[:, 0] < pk.params.carry_start_partial * turn_scale)
        special = starts != pickup_module.SPAWN
        holding = (starts == pickup_module.CARRY) | own | at_home | (starts == pickup_module.WALK)
        spawn_root = qpos[:, self.root_pos_slice]
        goal_delta = jnp.concatenate([goal_position[:, :2] - spawn_root[:, :2], jnp.zeros((n, 1))], axis=-1)
        root_delta = jnp.where((at_goal | at_far)[:, None], goal_delta, jnp.where(at_home[:, None], 0.0, root_delta))
        along = (0.9 * u_turn[:, 1])[:, None] * jnp.concatenate([home[:, :2] - goal_position[:, :2], jnp.zeros((n, 1))], axis=-1)
        root_delta = jnp.where(turned_carry[:, None], goal_delta + along, root_delta)
        if pk.params.spawn_partial > 0.0:
            u_sp = jax.random.uniform(jax.random.fold_in(command_key, 18), (n, 2))
            partial_spawn = (starts == pickup_module.SPAWN) & (u_sp[:, 0] < pk.params.spawn_partial)
            lo, hi = pk.params.spawn_partial_range
            way = lo + (hi - lo) * u_sp[:, 1]
            root_delta = jnp.where(partial_spawn[:, None], root_delta + way[:, None] * goal_delta, root_delta)
        if pk.params.pick_walk_share > 0.0:
            lo_w, hi_w = pk.params.pick_walk_standoff
            back = lo_w + (hi_w - lo_w) * u_pw[:, 1]
            ch_w = command_state.corridor_heading
            away = jnp.stack([jnp.cos(ch_w), jnp.sin(ch_w), jnp.zeros_like(ch_w)], axis=-1)
            root_delta = jnp.where(pick_walk[:, None], root_delta - back[:, None] * away, root_delta)
        approach_d = jnp.zeros((n,))
        if approach_on:
            rest_a = layout[pickup_module.REST_KEY]
            ch_a = command_state.corridor_heading
            ahead_a = jnp.stack([jnp.cos(ch_a), jnp.sin(ch_a)], axis=-1)
            home_d = jnp.sqrt(jnp.sum((rest_a[:, :2] - spawn_root[:, :2]) ** 2, axis=-1))
            lo_a, hi_a = pickup_module.approach_range(pk.params, internal_state[pickup_module.APPROACH_DMAX_KEY], half[:, 0], home_d,
                                                      difficulty <= 0.0, terrain_module.FAR_PLATFORM_HALF_LENGTH)
            u_d = jax.random.uniform(jax.random.fold_in(command_key, 82), (n,))
            approach_d = jnp.where(approach, lo_a + (hi_a - lo_a) * u_d, 0.0)
            root_xy = rest_a[:, :2] - approach_d[:, None] * ahead_a
            root_delta = jnp.where(approach[:, None], jnp.concatenate([root_xy - spawn_root[:, :2], jnp.zeros((n, 1))], axis=-1), root_delta)
        standing = special | ((starts == pickup_module.SPAWN) & pk.params.spawn_standing)
        if mt_box is not None:
            standing = standing & mt_box
        # A standing start is 4 cm lower, so that the robot stands on the ground at once
        root_delta = root_delta.at[:, 2].add(jnp.where(standing, -0.04, 0.0))
        default = internal_state["default_dof_pos"]
        pre_l, pre_r, grip_l, grip_r = pk.start_arms(half[:, 1])
        left = jnp.where(holding[:, None], grip_l, pre_l)
        right = jnp.where(holding[:, None], grip_r, pre_r)
        if pk.params.pick_walk_share > 0.0 or approach_on:
            walking_arms = pick_walk | approach
            left = jnp.where(walking_arms[:, None], default[:, jnp.asarray(pk.left_arm_dofs)], left)
            right = jnp.where(walking_arms[:, None], default[:, jnp.asarray(pk.right_arm_dofs)], right)
        posed = default.at[:, jnp.asarray(pk.left_arm_dofs)].set(left).at[:, jnp.asarray(pk.right_arm_dofs)].set(right)
        if pk.params.setdown_start_share > 0.0:
            u_sd = jax.random.uniform(jax.random.fold_in(command_key, 24), (n, 2))
            setdown = at_home & (u_sd[:, 0] < pk.params.setdown_start_share)
            legs, drop = pickup_module.setdown_squat(default, u_sd[:, 1], tuple(self.dof_names))
            posed = jnp.where(setdown[:, None], legs.at[:, jnp.asarray(pk.left_arm_dofs)].set(left).at[:, jnp.asarray(pk.right_arm_dofs)].set(right),
                              posed)
            root_delta = root_delta.at[:, 2].add(jnp.where(setdown, drop, 0.0))
        qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(special[:, None], posed, jnp.where(standing[:, None], default, dof_pos)))
        qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(standing[:, None], 0.0, dof_vel))
        qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(standing[:, None], 0.0, qvel[:, self.root_lin_vel_slice]))
        qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(standing[:, None], 0.0, qvel[:, self.root_ang_vel_slice]))
        half_turn = pickup_module.start_half_turn(pk.params, at_home, turned_carry, partial_carry, u_part[:, 1])
        turn = jnp.stack([jnp.cos(half_turn), jnp.zeros_like(half_turn), jnp.zeros_like(half_turn), jnp.sin(half_turn)], axis=-1)
        qpos = qpos.at[:, self.root_quat_slice].set(_quat_mul_wxyz(turn, qpos[:, self.root_quat_slice]))
        changes = {"phase": jnp.where(at_home, 3, jnp.where(at_far, 2, command_state.phase)).astype(command_state.phase.dtype),
                   "goal_position": jnp.where((at_home | at_far)[:, None], command_state.start_position, command_state.goal_position),
                   "started_backward": command_state.started_backward | at_home | at_far}
        if pk.params.pick_after_wait:
            # A start at the box begins with its waiting time over, so it may pick up at once
            at_box = (at_goal & ~approach) | squat
            threshold = self.command_spec.wait_steps if command_state.wait_target is None else command_state.wait_target
            changes["phase"] = jnp.where(at_box, 1, changes["phase"]).astype(command_state.phase.dtype)
            changes["wait_steps"] = jnp.where(at_box, threshold, command_state.wait_steps).astype(command_state.wait_steps.dtype)
        if command_state.turned is not None:
            changes["turned"] = command_state.turned | at_home | turned_carry
        command_state = command_state.replace(**changes)
        if frame is not None:
            rest0 = layout[pickup_module.REST_KEY]
            heading = command_state.corridor_heading - frame["box_rel_yaw"]
            c, s_ = jnp.cos(heading), jnp.sin(heading)
            rel = frame["box_rel_pos"]
            root_xy = rest0[:, :2] - jnp.stack([c * rel[:, 0] - s_ * rel[:, 1], s_ * rel[:, 0] + c * rel[:, 1]], axis=-1)
            spawn_xy = qpos[:, self.root_pos_slice][:, :2]
            squat_delta = jnp.concatenate([root_xy - spawn_xy, (frame["root_height"] - qpos[:, self.root_pos_slice][:, 2])[:, None]], axis=-1)
            root_delta = jnp.where(squat[:, None], squat_delta, root_delta)
            roll, pitch = frame["root_roll_pitch"][:, 0], frame["root_roll_pitch"][:, 1]
            zero = jnp.zeros_like(roll)
            q_yaw = jnp.stack([jnp.cos(0.5 * heading), zero, zero, jnp.sin(0.5 * heading)], axis=-1)
            q_pitch = jnp.stack([jnp.cos(0.5 * pitch), zero, jnp.sin(0.5 * pitch), zero], axis=-1)
            q_roll = jnp.stack([jnp.cos(0.5 * roll), jnp.sin(0.5 * roll), zero, zero], axis=-1)
            q_root = _quat_mul_wxyz(q_yaw, _quat_mul_wxyz(q_pitch, q_roll))
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(squat[:, None], q_root, qpos[:, self.root_quat_slice]))
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(squat[:, None], frame["joint_pos"], qpos[:, self.dof_qpos_addrs]))
            lifted = jnp.maximum(rest0[:, 2], frame["root_height"] + rel[:, 2])
            layout = {**layout, pickup_module.REST_KEY: rest0.at[:, 2].set(jnp.where(squat, lifted, rest0[:, 2]))}
        walk_box = None
        if carry_frame is not None:
            cf = carry_frame
            heading = command_state.corridor_heading + pickup_module.home_facing_turn(pk.params)
            c, s_ = jnp.cos(heading), jnp.sin(heading)
            u_w = jax.random.uniform(jax.random.fold_in(command_key, 15), (n,))
            spawn = qpos[:, self.root_pos_slice]
            root_xy = goal_position[:, :2] + (0.9 * u_w)[:, None] * (home[:, :2] - goal_position[:, :2])
            walk_delta = jnp.concatenate([root_xy - spawn[:, :2], (cf["root_height"] - spawn[:, 2])[:, None]], axis=-1)
            root_delta = jnp.where(walk[:, None], walk_delta, root_delta)
            roll, pitch = cf["root_roll_pitch"][:, 0], cf["root_roll_pitch"][:, 1]
            zero = jnp.zeros_like(roll)
            q_yaw = jnp.stack([jnp.cos(0.5 * heading), zero, zero, jnp.sin(0.5 * heading)], axis=-1)
            q_root = _quat_mul_wxyz(q_yaw, _quat_mul_wxyz(jnp.stack([jnp.cos(0.5 * pitch), zero, jnp.sin(0.5 * pitch), zero], axis=-1),
                                                          jnp.stack([jnp.cos(0.5 * roll), jnp.sin(0.5 * roll), zero, zero], axis=-1)))
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(walk[:, None], q_root, qpos[:, self.root_quat_slice]))
            walk_joints, walk_joint_vel = cf["joint_pos"], cf["joint_vel"]
            p1_grasp = pk.params.walk_start_grasp == "p1"
            if p1_grasp:
                upper = np.zeros(len(self.dof_names), dtype=bool)
                upper[list(pk.left_arm_dofs) + list(pk.right_arm_dofs)] = True
                upper[[i for i, name in enumerate(self.dof_names) if name.startswith("waist_")]] = True
                walk_joints = jnp.where(jnp.asarray(upper)[None, :], posed, walk_joints)
                walk_joint_vel = jnp.where(jnp.asarray(upper)[None, :], 0.0, walk_joint_vel)
            v, yaw_rate, walk_joint_vel = pickup_module.walk_start_motion(pk.params, cf["root_lin_vel_yaw"], cf["root_ang_vel_yaw"][:, 2],
                                                                          walk_joint_vel)
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(walk[:, None], walk_joints, qpos[:, self.dof_qpos_addrs]))
            qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(walk[:, None], walk_joint_vel, qvel[:, self.dof_qvel_addrs]))
            v_world = jnp.stack([c * v[:, 0] - s_ * v[:, 1], s_ * v[:, 0] + c * v[:, 1], v[:, 2]], axis=-1)
            qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(walk[:, None], v_world, qvel[:, self.root_lin_vel_slice]))
            # The yaw rate stands in for the body's z rate, because the tilt is small
            w_body = jnp.stack([zero, zero, yaw_rate], axis=-1)
            qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(walk[:, None], w_body, qvel[:, self.root_ang_vel_slice]))
            rel = cf["box_rel_pos"]
            walk_root = spawn + walk_delta
            box_walk = walk_root + jnp.stack([c * rel[:, 0] - s_ * rel[:, 1], s_ * rel[:, 0] + c * rel[:, 1], rel[:, 2]], axis=-1)
            walk_box = (box_walk, _quat_mul_wxyz(q_yaw, cf["box_rel_quat"]), v_world)
            changes = {"phase": jnp.where(walk, 2, command_state.phase).astype(command_state.phase.dtype),
                       "goal_position": jnp.where(walk[:, None], command_state.start_position, command_state.goal_position),
                       "started_backward": command_state.started_backward | walk}
            if command_state.turned is not None:
                changes["turned"] = command_state.turned | walk
            command_state = command_state.replace(**changes)
        if self.command_spec.wait_on_goal and command_state.wait_target is not None:
            after_wait = at_home | at_far | walk
            command_state = command_state.replace(
                wait_target=jnp.where(after_wait, 0, command_state.wait_target).astype(command_state.wait_target.dtype))
        # Move the stored states into the frame of this episode
        own_box = None
        if pk.params.carry_from_pick > 0.0:
            ch = command_state.corridor_heading
            c_o, s_o = jnp.cos(ch), jnp.sin(ch)

            def from_frame(v):
                return jnp.stack([c_o * v[:, 0] - s_o * v[:, 1], s_o * v[:, 0] + c_o * v[:, 1], v[:, 2]], axis=-1)

            zo = jnp.zeros_like(ch)
            yaw_o = jnp.stack([jnp.cos(0.5 * ch), zo, zo, jnp.sin(0.5 * ch)], axis=-1)
            sr, srv = internal_state[pickup_module.SNAP_ROOT_KEY], internal_state[pickup_module.SNAP_ROOT_VEL_KEY]
            own_root = goal_position + from_frame(sr[:, :3])
            root_delta = jnp.where(own[:, None], own_root - qpos[:, self.root_pos_slice], root_delta)
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(own[:, None], _quat_mul_wxyz(yaw_o, sr[:, 3:7]), qpos[:, self.root_quat_slice]))
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(own[:, None], internal_state[pickup_module.SNAP_Q_KEY], qpos[:, self.dof_qpos_addrs]))
            qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(own[:, None], internal_state[pickup_module.SNAP_QD_KEY], qvel[:, self.dof_qvel_addrs]))
            qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(own[:, None], from_frame(srv[:, :3]), qvel[:, self.root_lin_vel_slice]))
            qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(own[:, None], srv[:, 3:6], qvel[:, self.root_ang_vel_slice]))
            sb, sbv = internal_state[pickup_module.SNAP_BOX_KEY], internal_state[pickup_module.SNAP_BOX_VEL_KEY]
            own_box = (goal_position + from_frame(sb[:, :3]), _quat_mul_wxyz(yaw_o, sb[:, 3:7]),
                       jnp.concatenate([from_frame(sbv[:, :3]), sbv[:, 3:6]], axis=-1))
        place_box = None
        if pk.params.place_from_home > 0.0:
            ch = command_state.corridor_heading
            c_h, s_h = jnp.cos(ch), jnp.sin(ch)

            def from_home(v, origin=None):
                xy = jnp.stack([c_h * v[:, 0] - s_h * v[:, 1], s_h * v[:, 0] + c_h * v[:, 1]], axis=-1)
                if origin is not None:
                    xy = xy + origin[:, :2]
                return jnp.concatenate([xy, v[:, 2:3]], axis=-1)

            zh = jnp.zeros_like(ch)
            yaw_h = jnp.stack([jnp.cos(0.5 * ch), zh, zh, jnp.sin(0.5 * ch)], axis=-1)
            hr, hrv = internal_state[pickup_module.HSNAP_ROOT_KEY], internal_state[pickup_module.HSNAP_ROOT_VEL_KEY]
            own_root_h = from_home(hr[:, :3], home)
            root_delta = jnp.where(place_own[:, None], own_root_h - qpos[:, self.root_pos_slice], root_delta)
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(place_own[:, None], _quat_mul_wxyz(yaw_h, hr[:, 3:7]), qpos[:, self.root_quat_slice]))
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(place_own[:, None], internal_state[pickup_module.HSNAP_Q_KEY], qpos[:, self.dof_qpos_addrs]))
            qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(place_own[:, None], internal_state[pickup_module.HSNAP_QD_KEY], qvel[:, self.dof_qvel_addrs]))
            qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(place_own[:, None], from_home(hrv[:, :3]), qvel[:, self.root_lin_vel_slice]))
            qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(place_own[:, None], hrv[:, 3:6], qvel[:, self.root_ang_vel_slice]))
            hb, hbv = internal_state[pickup_module.HSNAP_BOX_KEY], internal_state[pickup_module.HSNAP_BOX_VEL_KEY]
            place_box = (from_home(hb[:, :3], home), _quat_mul_wxyz(yaw_h, hb[:, 3:7]), jnp.concatenate([from_home(hbv[:, :3]), hbv[:, 3:6]], axis=-1))
        if pk.params.pick_from_arrival > 0.0:
            ch_a = command_state.corridor_heading
            c_a, s_a = jnp.cos(ch_a), jnp.sin(ch_a)
            rest_a = layout[pickup_module.REST_KEY]
            floor_a = rest_a[:, 2] - half[:, 2]

            def from_box(v, origin=True):
                xy = jnp.stack([c_a * v[:, 0] - s_a * v[:, 1], s_a * v[:, 0] + c_a * v[:, 1]], axis=-1)
                if not origin:
                    return jnp.concatenate([xy, v[:, 2:3]], axis=-1)
                return jnp.concatenate([xy + rest_a[:, :2], (floor_a + v[:, 2])[:, None]], axis=-1)

            za = jnp.zeros_like(ch_a)
            yaw_a = jnp.stack([jnp.cos(0.5 * ch_a), za, za, jnp.sin(0.5 * ch_a)], axis=-1)
            ar, arv = internal_state[pickup_module.ASNAP_ROOT_KEY], internal_state[pickup_module.ASNAP_ROOT_VEL_KEY]
            root_delta = jnp.where(pick_own[:, None], from_box(ar[:, :3]) - qpos[:, self.root_pos_slice], root_delta)
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(pick_own[:, None], _quat_mul_wxyz(yaw_a, ar[:, 3:7]), qpos[:, self.root_quat_slice]))
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(pick_own[:, None], internal_state[pickup_module.ASNAP_Q_KEY], qpos[:, self.dof_qpos_addrs]))
            qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(pick_own[:, None], internal_state[pickup_module.ASNAP_QD_KEY], qvel[:, self.dof_qvel_addrs]))
            qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(pick_own[:, None], from_box(arv[:, :3], origin=False), qvel[:, self.root_lin_vel_slice]))
            qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(pick_own[:, None], arv[:, 3:6], qvel[:, self.root_ang_vel_slice]))
        lift_box = None
        if pk.params.setdown_from_lift > 0.0:
            yaw = command_state.corridor_heading + pickup_module.home_facing_turn(pk.params)
            c_l, s_l = jnp.cos(yaw), jnp.sin(yaw)
            target = layout[pickup_module.TARGET_KEY]

            def over_target(v, origin=True):
                xy = jnp.stack([c_l * v[:, 0] - s_l * v[:, 1], s_l * v[:, 0] + c_l * v[:, 1]], axis=-1)
                if not origin:
                    return jnp.concatenate([xy, v[:, 2:3]], axis=-1)
                return jnp.concatenate([xy + target[:, :2], (target[:, 2] + v[:, 2])[:, None]], axis=-1)

            zl = jnp.zeros_like(yaw)
            yaw_l = jnp.stack([jnp.cos(0.5 * yaw), zl, zl, jnp.sin(0.5 * yaw)], axis=-1)
            lr, lrv = internal_state[pickup_module.LSNAP_ROOT_KEY], internal_state[pickup_module.LSNAP_ROOT_VEL_KEY]
            root_delta = jnp.where(sd_lift[:, None], over_target(lr[:, :3]) - qpos[:, self.root_pos_slice], root_delta)
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(sd_lift[:, None], _quat_mul_wxyz(yaw_l, lr[:, 3:7]), qpos[:, self.root_quat_slice]))
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(sd_lift[:, None], internal_state[pickup_module.LSNAP_Q_KEY], qpos[:, self.dof_qpos_addrs]))
            qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(sd_lift[:, None], internal_state[pickup_module.LSNAP_QD_KEY], qvel[:, self.dof_qvel_addrs]))
            qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(sd_lift[:, None], over_target(lrv[:, :3], origin=False),
                                                                     qvel[:, self.root_lin_vel_slice]))
            qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(sd_lift[:, None], lrv[:, 3:6], qvel[:, self.root_ang_vel_slice]))
            lb, lbv = internal_state[pickup_module.LSNAP_BOX_KEY], internal_state[pickup_module.LSNAP_BOX_VEL_KEY]
            lift_box = (over_target(lb[:, :3]), _quat_mul_wxyz(yaw_l, lb[:, 3:7]),
                        jnp.concatenate([over_target(lbv[:, :3], origin=False), lbv[:, 3:6]], axis=-1))
        final_root = qpos[:, self.root_pos_slice] + root_delta
        carried_pos, carried_quat = pickup_module.carried_pose(pk, final_root, qpos[:, self.root_quat_slice], self.pickup_torso_from_root, half)
        if own_box is not None:
            carried_pos = jnp.where(own[:, None], own_box[0], carried_pos)
            carried_quat = jnp.where(own[:, None], own_box[1], carried_quat)
        if place_box is not None:
            carried_pos = jnp.where(place_own[:, None], place_box[0], carried_pos)
            carried_quat = jnp.where(place_own[:, None], place_box[1], carried_quat)
        if lift_box is not None:
            carried_pos = jnp.where(sd_lift[:, None], lift_box[0], carried_pos)
            carried_quat = jnp.where(sd_lift[:, None], lift_box[1], carried_quat)
        if walk_box is not None and pk.params.walk_start_grasp == "human":
            carried_pos = jnp.where(walk[:, None], walk_box[0], carried_pos)
            carried_quat = jnp.where(walk[:, None], walk_box[1], carried_quat)
        rest = layout[pickup_module.REST_KEY]
        box_pos = jnp.where(holding[:, None], carried_pos, rest[:, :3])
        box_quat = jnp.where(holding[:, None], carried_quat, carry_box_module.yaw_quat(rest[:, 3]))
        if mt_box is not None:
            park = multi_task_module.park_position(home, command_state.corridor_heading)
            box_pos = jnp.where(mt_box[:, None], box_pos, park)
            box_quat = jnp.where(mt_box[:, None], box_quat, jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=box_quat.dtype), (n, 4)))
            internal_state[multi_task_module.PARK_KEY] = park
        ident = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=qpos.dtype), (n, 4))
        qpos = qpos.at[:, pk.box_qpos : pk.box_qpos + 3].set(box_pos).at[:, pk.box_qpos + 3 : pk.box_qpos + 7].set(box_quat)
        qvel = qvel.at[:, pk.box_qvel : pk.box_qvel + 6].set(0.0)
        if walk_box is not None:
            qvel = qvel.at[:, pk.box_qvel : pk.box_qvel + 3].set(jnp.where(walk[:, None], walk_box[2], 0.0))
        if own_box is not None:
            qvel = qvel.at[:, pk.box_qvel : pk.box_qvel + 6].set(jnp.where(own[:, None], own_box[2], qvel[:, pk.box_qvel : pk.box_qvel + 6]))
        if place_box is not None:
            qvel = qvel.at[:, pk.box_qvel : pk.box_qvel + 6].set(jnp.where(place_own[:, None], place_box[2], qvel[:, pk.box_qvel : pk.box_qvel + 6]))
        if lift_box is not None:
            qvel = qvel.at[:, pk.box_qvel : pk.box_qvel + 6].set(jnp.where(sd_lift[:, None], lift_box[2], qvel[:, pk.box_qvel : pk.box_qvel + 6]))
        internal_state.update(pk.initial_state(n))
        if pk.params.place_home_mat:
            mat_c, mat_h, mat_yaw = self._realism_mat(mjx_model, realism_module.START_MAT)
            internal_state[pickup_module.HOME_MAT_KEY] = jnp.concatenate([mat_c, mat_h, mat_yaw[:, None]], axis=-1).astype(jnp.float32)
        if pickup_module.pick_kinds(pk.params):
            kind = jnp.where(pick_walk, 1, 0)
            if pk.params.knocked_pick_share > 0.0:
                kind = jnp.where(knocked, pickup_module.PICK_KNOCKED, kind)
            internal_state[pickup_module.PICK_KIND_KEY] = jnp.where(approach, pickup_module.PICK_APPROACH, jnp.where(
                pick_own, 2, kind)).astype(jnp.int32)
        if pk.params.approach_start_probability > 0.0:
            internal_state[pickup_module.APPROACH_D_KEY] = approach_d
        internal_state.update(layout)
        internal_state.update({**({pickup_module.PHYSICS_KEY: physics} if physics is not None else {}),
                               pickup_module.HALF_KEY: half, pickup_module.MASS_KEY: mass, pickup_module.START_KEY: starts,
                               pickup_module.PICKED_KEY: holding,
                               pickup_module.RISE_TOP_KEY: jnp.where(squat, self.init_root_z - 0.04 + self.pickup_torso_from_root[2]
                                                                     + pk.params.carry_bottom + half[:, 2], carried_pos[:, 2]),
                               pickup_module.START_POSE_KEY: jnp.concatenate([final_root, (command_state.corridor_heading
                                                                               + jnp.where(at_home | turned_carry | walk,
                                                                                           pickup_module.home_facing_turn(pk.params),
                                                                                           0.0))[:, None]], axis=-1)})
        if pickup_module.pick_window_on(pk.params):
            internal_state[pickup_module.PICK_WINDOW_KEY] = pickup_module.pick_window_draw(
                pk.params, jax.random.fold_in(command_key, 197), starts, final_root[:, :2], layout[pickup_module.REST_KEY][:, :2],
                half[:, 0], float(self.dt))
        if pk.params.setdown_from_lift > 0.0:
            u_h = jax.random.uniform(jax.random.fold_in(command_key, 61), (n,))
            h_start = pk.params.setdown_h_start
            internal_state.update({
                pickup_module.LSNAP_AT_KEY: h_start + (pickup_module.setdown_frontier(pk.params, internal_state) - h_start) * u_h,
                pickup_module.SETDOWN_START_H_KEY: jnp.where(sd_lift, internal_state[pickup_module.LSNAP_GAP_KEY], 0.0)})
        return mjx_model, qpos, qvel, root_delta, command_state

    def _pickup_reset_arena(self, mjx_model, internal_state, command_key, difficulty, qpos, qvel, dof_pos, dof_vel):
        """Draw the box and the start type in the arena. Updates internal_state in place."""
        pk = self.pickup
        n = self.num_envs
        at = arena_task_module
        level = pk.draw_level(difficulty, internal_state)
        friction = terrain_module._per_world(mjx_model.geom_friction, n)[:, pk.box_geom, 0]
        physics = pk.draw_physics(jax.random.fold_in(command_key, 41), n) if pk.params.box_physics else None
        if physics is not None:
            friction = physics[:, 0]
        half, mass = pk.draw(jax.random.fold_in(command_key, 9), level, friction, bound=internal_state.get(pickup_module.MASS_BOUND_KEY))
        starts = pickup_module.draw_starts(pk.params, jax.random.fold_in(command_key, 10), jnp.zeros((n,), dtype=bool),
                                           allowed=(not self.is_evaluating) or pk.params.starts_in_eval,
                                           shares=(pickup_module.lp_shares(pk.params, internal_state)
                                                   if pk.params.start_lp and not self.is_evaluating else None))
        approach = jnp.zeros((n,), dtype=bool)
        approach_on = pk.params.approach_start_probability > 0.0 and ((not self.is_evaluating) or pk.params.starts_in_eval)
        if approach_on:
            u_ap = jax.random.uniform(jax.random.fold_in(command_key, 81), (n,))
            approach = (starts == pickup_module.SPAWN) & (u_ap < pickup_module.approach_spawn_share(pk.params))
            starts = jnp.where(approach, pickup_module.PICK, starts).astype(jnp.int32)
        if pk.params.place_max_share > 0.0 and not self.is_evaluating:
            starts = pickup_module.place_ceiling(pk.params, jax.random.fold_in(command_key, 53), starts, internal_state[pickup_module.START_KEY])
        if pk.params.spawn_min_share > 0.0 and not self.is_evaluating:
            starts = pickup_module.spawn_floor(pk.params, jax.random.fold_in(command_key, 47), starts, internal_state[pickup_module.START_KEY])
        lift_find = pk.params.lift_find_squat > 0.0 or pk.params.lift_find_pick > 0.0
        if lift_find and not self.is_evaluating:
            squat_floor, pick_floor = pickup_module.lift_find_floors(pk.params, internal_state)
            starts = pickup_module.start_floor_dyn(starts, internal_state[pickup_module.START_KEY], pickup_module.SQUAT, squat_floor)
            starts = pickup_module.start_floor_dyn(starts, internal_state[pickup_module.START_KEY], pickup_module.PICK, pick_floor)
        elif pk.params.squat_min_share > 0.0 and not self.is_evaluating:
            starts = pickup_module.start_floor(jax.random.fold_in(command_key, 49), starts, internal_state[pickup_module.START_KEY],
                                               pickup_module.SQUAT, pk.params.squat_min_share)
        approach = approach & (starts == pickup_module.PICK)
        squat = (starts == pickup_module.SQUAT) | (starts == pickup_module.SQUAT_RISE)
        frame = None
        if pk.floor_frames is not None:
            ks = jax.random.randint(jax.random.fold_in(command_key, 34), (n,), 0, pk.floor_frames["joint_pos"].shape[0])
            if pk.params.squat_curriculum:
                ks, stand = pickup_module.squat_frame_draw(pk, jax.random.fold_in(command_key, 35), internal_state[pickup_module.SQUAT_DMIN_KEY], n)
                starts = jnp.where(squat & stand, pickup_module.PICK, starts).astype(jnp.int32)
                squat = squat & ~stand
            frame = {name: jnp.asarray(value)[ks] for name, value in pk.floor_frames.items()}
            half = jnp.where(squat[:, None], frame["box_half"], half)
            level = jnp.where(squat, 1.0, level)
        walk = starts == pickup_module.WALK
        carry_frame = None
        if pk.carry_frames is not None:
            kw = jax.random.randint(jax.random.fold_in(command_key, 33), (n,), 0, pk.carry_frames["joint_pos"].shape[0])
            carry_frame = {name: jnp.asarray(value)[kw] for name, value in pk.carry_frames.items()}
            half = jnp.where(walk[:, None], carry_frame["box_half"], half)
        own = jnp.zeros((n,), dtype=bool)
        if pk.params.carry_from_pick > 0.0:
            u_own = jax.random.uniform(jax.random.fold_in(command_key, 30), (n,))
            own = (starts == pickup_module.CARRY) & (u_own < pk.params.carry_from_pick) & internal_state[pickup_module.SNAP_VALID_KEY]
            starts = jnp.where(own, pickup_module.CARRY_OWN, starts).astype(jnp.int32)
            half = jnp.where(own[:, None], internal_state[pickup_module.SNAP_HALF_KEY], half)
            mass = jnp.where(own, internal_state[pickup_module.SNAP_MASS_KEY], mass)
        place_own = jnp.zeros((n,), dtype=bool)
        if pk.params.place_from_home > 0.0:
            u_po = jax.random.uniform(jax.random.fold_in(command_key, 48), (n,))
            place_own = (starts == pickup_module.PLACE) & (u_po < pk.params.place_from_home) & internal_state[pickup_module.HSNAP_VALID_KEY]
            half = jnp.where(place_own[:, None], internal_state[pickup_module.HSNAP_HALF_KEY], half)
            mass = jnp.where(place_own, internal_state[pickup_module.HSNAP_MASS_KEY], mass)
        mjx_model = pk.write_box(mjx_model, half, mass, physics)
        box = internal_state[at.BOX_KEY]
        box_xy, heading = box[:, :2], box[:, 2]
        along = jnp.stack([jnp.cos(heading), jnp.sin(heading)], axis=-1)
        goal = box_xy - (pk.params.pick_standoff + half[:, 0])[:, None] * along
        goal_floor = at.box_ground_height(internal_state) if self.arena_floors else jnp.zeros((n,))
        spawn = internal_state[at.SPAWN_KEY]
        door1 = internal_state[at.DOORS_KEY][:, 0]
        if self.arena_spec.topology:
            door1 = internal_state[at.DOORS_BACK_KEY][:, 0]
            needed, route_via = internal_state[at.VIA_NEEDED_KEY], internal_state[at.ROUTE_VIA_KEY]
            spawn_floor = jnp.where(internal_state[at.SPAWN_UPPER_KEY], internal_state[at.FLOOR_HEIGHT_KEY][:, 0], 0.0)
            origin = jnp.where(needed[:, 0:1], route_via[:, 0, 1], door1)
            goal_via = jnp.where(needed[:, 1], 0, 2).astype(jnp.int32)
        elif self.arena_floors:
            spawn_floor = jnp.where(internal_state[at.SPAWN_UPPER_KEY], internal_state[at.FLOOR_HEIGHT_KEY][:, 0], 0.0)
            origin = jnp.where(internal_state[at.SPAWN_UPPER_KEY][:, None], internal_state[at.STAIR_ENDS_KEY][:, 0, 1], door1)
            goal_via = jnp.where(internal_state[at.GOAL_UPPER_KEY], 0, 2).astype(jnp.int32)
        else:
            spawn_floor, origin = jnp.zeros((n,)), door1
            goal_via = jnp.full((n,), 2, dtype=jnp.int32)
        arrive = spawn[:, :2] - origin
        arrive_yaw = jnp.arctan2(arrive[:, 1], arrive[:, 0])
        arrive_dir = jnp.stack([jnp.cos(arrive_yaw), jnp.sin(arrive_yaw)], axis=-1)
        place_xy = spawn[:, :2] + pk.params.place_distance * arrive_dir
        goal3 = jnp.concatenate([goal, goal_floor[:, None]], axis=-1)
        layout = {
            pickup_module.REST_KEY: jnp.concatenate([box_xy, (goal_floor + half[:, 2])[:, None], heading[:, None]], axis=-1),
            pickup_module.TARGET_KEY: jnp.concatenate([place_xy, spawn_floor[:, None]], axis=-1),
            pickup_module.SUPPORT_KEY: goal_floor,
        }
        carry = (starts == pickup_module.CARRY) | own
        on_leg = carry | walk
        at_goal = (starts == pickup_module.PICK) | (starts == pickup_module.RISE) | squat | on_leg
        at_home = starts == pickup_module.PLACE
        special = at_goal | at_home
        standing = special | ((starts == pickup_module.SPAWN) & pk.params.spawn_standing)
        holding = at_home | on_leg
        u_turn = jax.random.uniform(jax.random.fold_in(command_key, 31), (n, 3))
        turned = carry & ~own & (u_turn[:, 0] < pk.params.carry_start_turned)
        partial = carry & ~own & ~turned & (u_turn[:, 1] < pk.params.carry_start_partial)
        u_part = jax.random.uniform(jax.random.fold_in(command_key, 32), (n,))
        columns = self._path_columns(mjx_model, internal_state)
        leg_target = at.pursuit_point(self.arena_spec, internal_state, jnp.full((n,), at.TO_DOOR2, dtype=jnp.int32), goal_via, goal, columns)
        on_the_way = goal + (ARENA_LEG_START_SHARE * u_turn[:, 2])[:, None] * (leg_target - goal)
        if self.distractors is not None:
            centres = internal_state[distractors_module.CENTRE_KEY][..., :2]
            near = jnp.any(internal_state[distractors_module.ACTIVE_KEY]
                           & (jnp.linalg.norm(centres - on_the_way[:, None, :], axis=-1) < 0.9), axis=-1)
            on_the_way = jnp.where(near[:, None], goal, on_the_way)
        moved = turned | walk
        start_xy = jnp.where(moved[:, None], on_the_way, jnp.where(at_goal[:, None], goal, spawn[:, :2]))
        leg_yaw = jnp.arctan2(leg_target[:, 1] - start_xy[:, 1], leg_target[:, 0] - start_xy[:, 0])
        goal_yaw = jnp.where(moved, leg_yaw, jnp.where(partial, heading + jnp.pi * u_part, heading))
        approach_d = jnp.zeros((n,))
        if approach_on:
            leg = leg_target - goal
            leg_len = jnp.sqrt(jnp.sum(leg * leg, axis=-1))
            u_d = jax.random.uniform(jax.random.fold_in(command_key, 82), (n,))
            approach_xy = goal + (u_d * leg_len)[:, None] * leg / jnp.maximum(leg_len, 1e-6)[:, None]
            if self.distractors is not None:
                near_ap = jnp.any(internal_state[distractors_module.ACTIVE_KEY]
                                  & (jnp.linalg.norm(centres - approach_xy[:, None, :], axis=-1) < 0.9), axis=-1)
                approach_xy = jnp.where(near_ap[:, None], goal, approach_xy)
            start_xy = jnp.where(approach[:, None], approach_xy, start_xy)
            to_box = box_xy - approach_xy
            goal_yaw = jnp.where(approach, jnp.arctan2(to_box[:, 1], to_box[:, 0]), goal_yaw)
            stand = jnp.sqrt(jnp.sum((approach_xy - goal) ** 2, axis=-1))
            approach_d = jnp.where(approach, stand + pk.params.pick_standoff + half[:, 0], 0.0)
        start_yaw = jnp.where(at_goal, goal_yaw, jnp.where(at_home, arrive_yaw, spawn[:, 2]))
        start_z = self.init_root_z + jnp.where(at_goal, goal_floor, spawn_floor) - jnp.where(standing, 0.04, 0.0)
        root = jnp.concatenate([start_xy, start_z[:, None]], axis=-1)
        half_yaw = 0.5 * start_yaw
        turn = jnp.stack([jnp.cos(half_yaw), jnp.zeros_like(half_yaw), jnp.zeros_like(half_yaw), jnp.sin(half_yaw)], axis=-1)
        quat_mj = _quat_mul_wxyz(turn, jnp.broadcast_to(self.init_root_quat_mj, (n, 4)))
        qpos = qpos.at[:, self.root_pos_slice].set(jnp.where(standing[:, None], root, qpos[:, self.root_pos_slice]))
        qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(standing[:, None], quat_mj, qpos[:, self.root_quat_slice]))
        default = internal_state["default_dof_pos"]
        pre_l, pre_r, grip_l, grip_r = pk.start_arms(half[:, 1])
        left = jnp.where(holding[:, None], grip_l, pre_l)
        right = jnp.where(holding[:, None], grip_r, pre_r)
        if approach_on:
            left = jnp.where(approach[:, None], default[:, jnp.asarray(pk.left_arm_dofs)], left)
            right = jnp.where(approach[:, None], default[:, jnp.asarray(pk.right_arm_dofs)], right)
        posed = default.at[:, jnp.asarray(pk.left_arm_dofs)].set(left).at[:, jnp.asarray(pk.right_arm_dofs)].set(right)
        if pk.params.setdown_start_share > 0.0:
            u_sd = jax.random.uniform(jax.random.fold_in(command_key, 36), (n, 2))
            setdown = at_home & ~place_own & (u_sd[:, 0] < pk.params.setdown_start_share)
            legs, drop = pickup_module.setdown_squat(default, u_sd[:, 1], tuple(self.dof_names))
            posed = jnp.where(setdown[:, None], legs.at[:, jnp.asarray(pk.left_arm_dofs)].set(left).at[:, jnp.asarray(pk.right_arm_dofs)].set(right),
                              posed)
            root = root.at[:, 2].add(jnp.where(setdown, drop, 0.0))
            qpos = qpos.at[:, self.root_pos_slice].set(jnp.where(setdown[:, None], root, qpos[:, self.root_pos_slice]))
        qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(special[:, None], posed, jnp.where(standing[:, None], default, dof_pos)))
        qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(standing[:, None], 0.0, dof_vel))
        qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(standing[:, None], 0.0, qvel[:, self.root_lin_vel_slice]))
        qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(standing[:, None], 0.0, qvel[:, self.root_ang_vel_slice]))
        walk_box = None
        if carry_frame is not None:
            cf = carry_frame
            c, s_ = jnp.cos(start_yaw), jnp.sin(start_yaw)
            root = jnp.where(walk[:, None], jnp.concatenate([start_xy, (goal_floor + cf["root_height"])[:, None]], axis=-1), root)
            roll, pitch = cf["root_roll_pitch"][:, 0], cf["root_roll_pitch"][:, 1]
            zero = jnp.zeros_like(roll)
            q_yaw = jnp.stack([jnp.cos(0.5 * start_yaw), zero, zero, jnp.sin(0.5 * start_yaw)], axis=-1)
            q_root = _quat_mul_wxyz(q_yaw, _quat_mul_wxyz(jnp.stack([jnp.cos(0.5 * pitch), zero, jnp.sin(0.5 * pitch), zero], axis=-1),
                                                          jnp.stack([jnp.cos(0.5 * roll), jnp.sin(0.5 * roll), zero, zero], axis=-1)))
            qpos = qpos.at[:, self.root_pos_slice].set(jnp.where(walk[:, None], root, qpos[:, self.root_pos_slice]))
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(walk[:, None], q_root, qpos[:, self.root_quat_slice]))
            walk_joints, walk_joint_vel = cf["joint_pos"], cf["joint_vel"]
            if pk.params.walk_start_grasp == "p1":
                upper = np.zeros(len(self.dof_names), dtype=bool)
                upper[list(pk.left_arm_dofs) + list(pk.right_arm_dofs)] = True
                upper[[i for i, name in enumerate(self.dof_names) if name.startswith("waist_")]] = True
                walk_joints = jnp.where(jnp.asarray(upper)[None, :], posed, walk_joints)
                walk_joint_vel = jnp.where(jnp.asarray(upper)[None, :], 0.0, walk_joint_vel)
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(walk[:, None], walk_joints, qpos[:, self.dof_qpos_addrs]))
            qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(walk[:, None], walk_joint_vel, qvel[:, self.dof_qvel_addrs]))
            v = cf["root_lin_vel_yaw"]
            v_world = jnp.stack([c * v[:, 0] - s_ * v[:, 1], s_ * v[:, 0] + c * v[:, 1], v[:, 2]], axis=-1)
            qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(walk[:, None], v_world, qvel[:, self.root_lin_vel_slice]))
            w_body = jnp.stack([zero, zero, cf["root_ang_vel_yaw"][:, 2]], axis=-1)
            qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(walk[:, None], w_body, qvel[:, self.root_ang_vel_slice]))
            rel = cf["box_rel_pos"]
            box_walk = root + jnp.stack([c * rel[:, 0] - s_ * rel[:, 1], s_ * rel[:, 0] + c * rel[:, 1], rel[:, 2]], axis=-1)
            walk_box = (box_walk, _quat_mul_wxyz(q_yaw, cf["box_rel_quat"]), v_world)
        if frame is not None:
            rest0 = layout[pickup_module.REST_KEY]
            squat_yaw = heading - frame["box_rel_yaw"]
            c_q, s_q = jnp.cos(squat_yaw), jnp.sin(squat_yaw)
            rel_q = frame["box_rel_pos"]
            squat_xy = rest0[:, :2] - jnp.stack([c_q * rel_q[:, 0] - s_q * rel_q[:, 1], s_q * rel_q[:, 0] + c_q * rel_q[:, 1]], axis=-1)
            root = jnp.where(squat[:, None], jnp.concatenate([squat_xy, (goal_floor + frame["root_height"])[:, None]], axis=-1), root)
            roll_q, pitch_q = frame["root_roll_pitch"][:, 0], frame["root_roll_pitch"][:, 1]
            zq = jnp.zeros_like(roll_q)
            q_squat = _quat_mul_wxyz(jnp.stack([jnp.cos(0.5 * squat_yaw), zq, zq, jnp.sin(0.5 * squat_yaw)], axis=-1),
                                     _quat_mul_wxyz(jnp.stack([jnp.cos(0.5 * pitch_q), zq, jnp.sin(0.5 * pitch_q), zq], axis=-1),
                                                    jnp.stack([jnp.cos(0.5 * roll_q), jnp.sin(0.5 * roll_q), zq, zq], axis=-1)))
            qpos = qpos.at[:, self.root_pos_slice].set(jnp.where(squat[:, None], root, qpos[:, self.root_pos_slice]))
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(squat[:, None], q_squat, qpos[:, self.root_quat_slice]))
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(squat[:, None], frame["joint_pos"], qpos[:, self.dof_qpos_addrs]))
            lifted = jnp.maximum(rest0[:, 2], goal_floor + frame["root_height"] + rel_q[:, 2])
            layout = {**layout, pickup_module.REST_KEY: rest0.at[:, 2].set(jnp.where(squat, lifted, rest0[:, 2]))}
            start_xy = jnp.where(squat[:, None], squat_xy, start_xy)
            start_yaw = jnp.where(squat, squat_yaw, start_yaw)
        # Move the stored states into the frame of this episode
        own_box = None
        if pk.params.carry_from_pick > 0.0:
            c_o, s_o = jnp.cos(heading), jnp.sin(heading)

            def from_frame(v):
                return jnp.stack([c_o * v[:, 0] - s_o * v[:, 1], s_o * v[:, 0] + c_o * v[:, 1], v[:, 2]], axis=-1)

            zo = jnp.zeros_like(heading)
            yaw_o = jnp.stack([jnp.cos(0.5 * heading), zo, zo, jnp.sin(0.5 * heading)], axis=-1)
            sr, srv = internal_state[pickup_module.SNAP_ROOT_KEY], internal_state[pickup_module.SNAP_ROOT_VEL_KEY]
            own_quat = _quat_mul_wxyz(yaw_o, sr[:, 3:7])
            root = jnp.where(own[:, None], goal3 + from_frame(sr[:, :3]), root)
            qpos = qpos.at[:, self.root_pos_slice].set(jnp.where(own[:, None], root, qpos[:, self.root_pos_slice]))
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(own[:, None], own_quat, qpos[:, self.root_quat_slice]))
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(own[:, None], internal_state[pickup_module.SNAP_Q_KEY], qpos[:, self.dof_qpos_addrs]))
            qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(own[:, None], internal_state[pickup_module.SNAP_QD_KEY], qvel[:, self.dof_qvel_addrs]))
            qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(own[:, None], from_frame(srv[:, :3]), qvel[:, self.root_lin_vel_slice]))
            qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(own[:, None], srv[:, 3:6], qvel[:, self.root_ang_vel_slice]))
            sb, sbv = internal_state[pickup_module.SNAP_BOX_KEY], internal_state[pickup_module.SNAP_BOX_VEL_KEY]
            own_box = (goal3 + from_frame(sb[:, :3]), _quat_mul_wxyz(yaw_o, sb[:, 3:7]),
                       jnp.concatenate([from_frame(sbv[:, :3]), sbv[:, 3:6]], axis=-1))
            w_q, x_q, y_q, z_q = own_quat[:, 0], own_quat[:, 1], own_quat[:, 2], own_quat[:, 3]
            start_yaw = jnp.where(own, jnp.arctan2(2.0 * (w_q * z_q + x_q * y_q), 1.0 - 2.0 * (y_q * y_q + z_q * z_q)), start_yaw)
        place_box = None
        if pk.params.place_from_home > 0.0:
            c_h, s_h = jnp.cos(arrive_yaw), jnp.sin(arrive_yaw)

            def from_home(v, origin=None, floor=None):
                xy = jnp.stack([c_h * v[:, 0] - s_h * v[:, 1], s_h * v[:, 0] + c_h * v[:, 1]], axis=-1)
                z = v[:, 2]
                if origin is not None:
                    xy, z = xy + origin, z + floor
                return jnp.concatenate([xy, z[:, None]], axis=-1)

            zh = jnp.zeros_like(arrive_yaw)
            yaw_h = jnp.stack([jnp.cos(0.5 * arrive_yaw), zh, zh, jnp.sin(0.5 * arrive_yaw)], axis=-1)
            hr, hrv = internal_state[pickup_module.HSNAP_ROOT_KEY], internal_state[pickup_module.HSNAP_ROOT_VEL_KEY]
            home_quat = _quat_mul_wxyz(yaw_h, hr[:, 3:7])
            root = jnp.where(place_own[:, None], from_home(hr[:, :3], spawn[:, :2], spawn_floor), root)
            qpos = qpos.at[:, self.root_pos_slice].set(jnp.where(place_own[:, None], root, qpos[:, self.root_pos_slice]))
            qpos = qpos.at[:, self.root_quat_slice].set(jnp.where(place_own[:, None], home_quat, qpos[:, self.root_quat_slice]))
            qpos = qpos.at[:, self.dof_qpos_addrs].set(jnp.where(place_own[:, None], internal_state[pickup_module.HSNAP_Q_KEY], qpos[:, self.dof_qpos_addrs]))
            qvel = qvel.at[:, self.dof_qvel_addrs].set(jnp.where(place_own[:, None], internal_state[pickup_module.HSNAP_QD_KEY], qvel[:, self.dof_qvel_addrs]))
            qvel = qvel.at[:, self.root_lin_vel_slice].set(jnp.where(place_own[:, None], from_home(hrv[:, :3]), qvel[:, self.root_lin_vel_slice]))
            qvel = qvel.at[:, self.root_ang_vel_slice].set(jnp.where(place_own[:, None], hrv[:, 3:6], qvel[:, self.root_ang_vel_slice]))
            hb, hbv = internal_state[pickup_module.HSNAP_BOX_KEY], internal_state[pickup_module.HSNAP_BOX_VEL_KEY]
            place_box = (from_home(hb[:, :3], spawn[:, :2], spawn_floor), _quat_mul_wxyz(yaw_h, hb[:, 3:7]),
                         jnp.concatenate([from_home(hbv[:, :3]), hbv[:, 3:6]], axis=-1))
            w_h, x_h, y_h, z_h = home_quat[:, 0], home_quat[:, 1], home_quat[:, 2], home_quat[:, 3]
            start_yaw = jnp.where(place_own, jnp.arctan2(2.0 * (w_h * z_h + x_h * y_h), 1.0 - 2.0 * (y_h * y_h + z_h * z_h)), start_yaw)
        internal_state[at.GOAL_KEY] = goal
        internal_state.update(at.route_home(internal_state, goal))
        stage = jnp.where(at_home, at.DONE, jnp.where(on_leg, at.TO_DOOR2, at.TO_GOAL))
        via = jnp.where(on_leg, goal_via, 2).astype(jnp.int32)
        internal_state.update(at.restart(self.arena_spec, internal_state, special, stage, via, root, start_yaw, columns,
                                         **({"pick_gate": holding, "goal_face": box_xy} if self.arena_goal_approach else {})))
        if self.arena_spec.told_polar:
            re_told = at.told_area(self.arena_spec, jax.random.fold_in(command_key, 17), box_xy, start_xy, start_yaw)
            internal_state[at.GOAL_TOLD_KEY] = jnp.where(at_goal[:, None], re_told, internal_state[at.GOAL_TOLD_KEY])
        carried_pos, carried_quat = pickup_module.carried_pose(pk, root, qpos[:, self.root_quat_slice], self.pickup_torso_from_root, half)
        if own_box is not None:
            carried_pos = jnp.where(own[:, None], own_box[0], carried_pos)
            carried_quat = jnp.where(own[:, None], own_box[1], carried_quat)
        if walk_box is not None and pk.params.walk_start_grasp == "human":
            carried_pos = jnp.where(walk[:, None], walk_box[0], carried_pos)
            carried_quat = jnp.where(walk[:, None], walk_box[1], carried_quat)
        if place_box is not None:
            carried_pos = jnp.where(place_own[:, None], place_box[0], carried_pos)
            carried_quat = jnp.where(place_own[:, None], place_box[1], carried_quat)
        rest = layout[pickup_module.REST_KEY]
        box_pos = jnp.where(holding[:, None], carried_pos, rest[:, :3])
        box_quat = jnp.where(holding[:, None], carried_quat, carry_box_module.yaw_quat(rest[:, 3]))
        ident = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=qpos.dtype), (n, 4))
        qpos = qpos.at[:, pk.box_qpos : pk.box_qpos + 3].set(box_pos).at[:, pk.box_qpos + 3 : pk.box_qpos + 7].set(box_quat)
        qvel = qvel.at[:, pk.box_qvel : pk.box_qvel + 6].set(0.0)
        if walk_box is not None:
            qvel = qvel.at[:, pk.box_qvel : pk.box_qvel + 3].set(jnp.where(walk[:, None], walk_box[2], 0.0))
        if own_box is not None:
            qvel = qvel.at[:, pk.box_qvel : pk.box_qvel + 6].set(jnp.where(own[:, None], own_box[2], qvel[:, pk.box_qvel : pk.box_qvel + 6]))
        if place_box is not None:
            qvel = qvel.at[:, pk.box_qvel : pk.box_qvel + 6].set(jnp.where(place_own[:, None], place_box[2], qvel[:, pk.box_qvel : pk.box_qvel + 6]))
        internal_state.update(pk.initial_state(n))
        internal_state.update(layout)
        internal_state.update({**({pickup_module.PHYSICS_KEY: physics} if physics is not None else {}),
                               pickup_module.HALF_KEY: half, pickup_module.MASS_KEY: mass, pickup_module.START_KEY: starts,
                               pickup_module.PICKED_KEY: holding, pickup_module.RISE_TOP_KEY: carried_pos[:, 2],
                               pickup_module.START_POSE_KEY: jnp.concatenate([root, start_yaw[:, None]], axis=-1)})
        if pk.params.approach_start_probability > 0.0:
            internal_state[pickup_module.PICK_KIND_KEY] = jnp.where(approach, pickup_module.PICK_APPROACH, 0).astype(jnp.int32)
            internal_state[pickup_module.APPROACH_D_KEY] = approach_d
        return mjx_model, qpos, qvel

    def _realism_mat(self, mjx_model: Any, index: int) -> tuple:
        """Return the centre [N, 3], half sizes [N, 3] and yaw [N] of the mat with this index."""
        geom = int(self.realism.corridor_ids[index])
        quat = terrain_module._per_world(mjx_model.geom_quat, self.num_envs)[:, geom]
        return (terrain_module._per_world(mjx_model.geom_pos, self.num_envs)[:, geom],
                terrain_module._per_world(mjx_model.geom_size, self.num_envs)[:, geom], 2.0 * jnp.arctan2(quat[:, 3], quat[:, 0]))

    def _init_outcome_rules(self) -> None:
        terms = {t.name: t for t in self.termination_spec.terms}
        self.outcome_pick = outcome_rules_module.params_from_term(terms.get(outcome_rules_module.PICK_TERM))
        self.outcome_home = outcome_rules_module.params_from_term(terms.get(outcome_rules_module.HOME_TERM))
        self.outcome_depart = outcome_rules_module.params_from_term(terms.get(outcome_rules_module.DEPART_TERM))
        left = terms.get(outcome_rules_module.LEFT_TERM)
        if left is not None and (left.is_timeout or left.params):
            raise ValueError("left_early is a real termination (is_timeout false) with no params")
        self.outcome_left = left is not None
        spec = self.command_spec
        self.outcome_band = commands_module.band_on(spec)
        self.outcome_pay = wait_band_module.has_term(self.reward_spec)
        command_term = getattr(getattr(self.config, "command", None), "setup_terms", {}).get("locomotion_command")
        params = (command_term.params or {}) if command_term is not None else {}
        self.outcome_places = bool(params.get("end_places", False))
        self.outcome_drill = bool(self.outcome_places and self.pickup is not None and self.arena_spec is None
                              and self.pickup.params.return_needs_way_out)
        self.outcome_platform = spec.wait_zone == "platform"
        self.outcome_standing = bool(spec.wait_as_standing)
        self.outcome_on = (self.outcome_pick is not None or self.outcome_home is not None or self.outcome_depart is not None or self.outcome_left or self.outcome_band or self.outcome_pay
                       or self.outcome_places or self.outcome_platform or self.outcome_standing or spec.wait_centre_max > 0.0)
        if not self.outcome_on:
            return
        if self.realism is None or self.arena_spec is not None or self.velocity is not None or self.box_task is not None or self.multi_task is not None:
            raise ValueError("the rules of outcome_rules are the realism corridor's (its mats, commands.step's goal)")
        if self.pickup is not None and not self.pickup.params.place_home_mat:
            raise ValueError("the rules of outcome_rules on the box line need pickup.place_home_mat (the place on the home mat)")
        if (self.outcome_pick is not None or self.outcome_home is not None) and self.pickup is None:
            raise ValueError("pick_timeout and unplaced_timeout are the box line's (pickup.place_home_mat)")
        if self.outcome_pick is not None and spec.pick_radius <= 0.0:
            raise ValueError("pick_timeout needs the command's pick_radius (the pick zone)")
        if self.outcome_home is not None and spec.success_end_steps is None:
            raise ValueError("unplaced_timeout needs the success end (end_at_success_seconds)")
        if self.outcome_depart is not None and self.progress is None:
            raise ValueError("stood_far needs no_progress (the progress rule takes the return over once the robot has departed)")
        if self.outcome_left and (self.progress is None or not self.outcome_band):
            raise ValueError("left_early needs no_progress (the progress rule) and the band (wait_band_min_s / wait_band_share)")
        if self.outcome_pay and not self.outcome_band:
            raise ValueError("wait_band_pay needs the band (the locomotion command's wait_band_min_s / wait_band_share)")
        if self.outcome_places and not self.try_logs:
            raise ValueError("end_places reads the mats of the progress or return rule (no_progress or return_timeout)")
        if (self.tracking_penalty_spec is not None and self.tracking_penalty_spec.length_skips_wait
                and (not self.outcome_standing or self.tracking_penalty_spec.decide_at_arrival)):
            raise ValueError("tracking_penalty: length_skips_wait counts the told-wait stand: it needs the locomotion command's "
                             "wait_as_standing and is not built with decide_at_arrival")
        if self.outcome_standing and self.tracking_penalty_spec is not None and not self.tracking_penalty_spec.stand_free:
            raise ValueError("wait_as_standing frees the wait in the curriculum's stand-free test: it needs stand_free")

    def _outcome_wait_zone(self, mjx_model: Any, root_xy: jax.Array) -> jax.Array | None:
        """Return where the root is over the far mat, or None unless wait_zone is platform."""
        if not self.outcome_platform:
            return None
        far_c, far_h, far_yaw = self._realism_mat(mjx_model, realism_module.FAR_MAT)
        return return_window_module.on_mat(root_xy, far_c, far_h, far_yaw)

    def _on_start_mat(self, mjx_model: Any, root_xy: jax.Array) -> jax.Array:
        centre, half, yaw = self._realism_mat(mjx_model, realism_module.START_MAT)
        return return_window_module.on_mat(root_xy, centre, half, yaw)

    def _random_start_shift(self, key: jax.Array) -> jax.Array:
        depth, margin = self.start_platform_depth, self.random_start_margin
        behind_edge = jax.random.uniform(key, (self.num_envs,), minval=margin, maxval=depth - margin)
        return jnp.zeros((self.num_envs, 3)).at[:, 0].set(0.5 * depth - behind_edge)

    def _pillar_keepouts(self, internal_state: Dict[str, Any], layout: Any) -> jax.Array:
        """Return each room's keep-out disks as x, y and radius. A radius of 0 means no disk."""
        doors = internal_state[arena_task_module.DOORS_KEY]
        spawn = internal_state[arena_task_module.SPAWN_KEY][:, :2]
        n = spawn.shape[0]
        goal = internal_state[arena_task_module.GOAL_KEY]
        box = internal_state[arena_task_module.BOX_KEY][:, :2]
        door_centre = jnp.stack((layout.door_line, layout.door_y), axis=-1)  # [N, 2, 2]

        def disk(point, radius):
            return jnp.concatenate((point, jnp.broadcast_to(jnp.asarray(radius, dtype=point.dtype), (n,))[:, None]), axis=-1)

        if self.arena_floors:
            ends = internal_state[arena_task_module.STAIR_ENDS_KEY]
            two = internal_state[arena_task_module.TWO_FLOORS_KEY]
            stair = [[disk(ends[:, room, end], jnp.where(two[:, room], pillars_module.KEEP_STAIR, 0.0)) for end in (0, 1)] for room in (0, 1)]
        else:
            stair = [[disk(doors[:, room], 0.0)] * 2 for room in (0, 1)]
        room1 = [disk(spawn, pillars_module.KEEP_SPAWN), disk(doors[:, 0], pillars_module.KEEP_DOOR),
                 disk(door_centre[:, 0], pillars_module.KEEP_DOOR), *stair[0], disk(spawn, 0.0)]
        room2 = [disk(goal, pillars_module.KEEP_GOAL), disk(box, pillars_module.KEEP_BOX), disk(doors[:, 1], pillars_module.KEEP_DOOR),
                 disk(door_centre[:, 1], pillars_module.KEEP_DOOR), *stair[1]]
        if self.arena_spec.topology:
            from forget_me_not.environments.jax import arena_topology

            back = internal_state[arena_task_module.DOORS_BACK_KEY]
            route_via = internal_state[arena_task_module.ROUTE_VIA_KEY]
            kinds = internal_state[arena_task_module.PART_KIND_KEY]
            segments = layout.topology.segments  # [N, 2, 2, 2, 2]
            for room, keep in ((0, room1), (1, room2)):
                partitioned = kinds[:, room] != arena_topology.PART_NONE
                keep.append(disk(back[:, room], pillars_module.KEEP_DOOR))
                for k in (0, 1):
                    keep.append(disk(route_via[:, room, k], jnp.where(partitioned, pillars_module.KEEP_DOOR, 0.0)))
                for seg in (0, 1):
                    start, end = segments[:, room, seg, 0], segments[:, room, seg, 1]
                    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
                        keep.append(disk(start + share * (end - start), jnp.where(partitioned, 0.5, 0.0)))
        if self.inner_walls is not None:
            disks = self.inner_walls.keepout_disks(internal_state, 0.5)
            for index in range(disks.shape[1]):
                room1.append(disks[:, index])
                room2.append(disks[:, index])
        if self.distractors is not None:
            active = internal_state[distractors_module.ACTIVE_KEY]
            room = internal_state[distractors_module.ROOM_KEY]
            centre = internal_state[distractors_module.CENTRE_KEY][..., :2]
            for slot in range(self.distractors.slots):
                room1.append(disk(centre[:, slot], jnp.where(active[:, slot] & (room[:, slot] == 0), pillars_module.KEEP_BOX, 0.0)))
                room2.append(disk(centre[:, slot], jnp.where(active[:, slot] & (room[:, slot] == 1), pillars_module.KEEP_BOX, 0.0)))
        return jnp.stack((jnp.stack(room1, axis=1), jnp.stack(room2, axis=1)), axis=1)

    def _path_columns(self, mjx_model: mjx.Model, internal_state: Dict[str, Any]) -> jax.Array:
        if self.moving_stones is None:
            return self.terrain.stone_columns(mjx_model, self.num_envs)
        return self.moving_stones.path_columns(mjx_model, moving_stones_module.MovingStones.from_internal_state(internal_state), self.num_envs)

    def forward(self, state: State) -> State:
        """Recompute the kinematics and the observation after the caller changed qpos or qvel."""
        key, observation_key = jax.random.split(state.key)
        data = self._forward_physics(state.mjx_model, state.data)
        observation = self.observe(state.mjx_model, data, state.internal_state, observation_key)
        return state.replace(data=data, observation=observation, actual_next_observation=observation, key=key)

    def torques(self, data: mjx.Data, actions_after_delay: jax.Array, internal_state: Dict[str, Any],
                encoder_ring: tuple | None = None) -> jax.Array:
        torques = self.pd_demand(data, actions_after_delay, internal_state, encoder_ring)
        if self.clip_torques:
            limits = self.torque_limits
            if randomization_module.TORQUE_LIMIT_SCALE_KEY in internal_state:
                limits = limits * internal_state[randomization_module.TORQUE_LIMIT_SCALE_KEY]
            torques = jnp.clip(torques, -limits, limits)
            # The ankle torque limit applies per motor, through the linkage
            if self.ankle_linkage is not None:
                torques = ankle_linkage_module.motor_clip(self.ankle_linkage, torques, data.qpos[:, self.dof_qpos_addrs], jnp,
                                                          internal_state.get(randomization_module.TORQUE_LIMIT_SCALE_KEY))
        return torques

    def pd_demand(self, data: mjx.Data, actions_after_delay: jax.Array, internal_state: Dict[str, Any],
                  encoder_ring: tuple | None = None) -> jax.Array:
        """Return the PD torques before the clip."""
        dof_pos = data.qpos[:, self.dof_qpos_addrs]
        if sim_to_real_module.DOF_BIAS_KEY in internal_state:
            dof_pos = dof_pos + internal_state[sim_to_real_module.DOF_BIAS_KEY]
        dof_vel = data.qvel[:, self.dof_qvel_addrs]
        if encoder_ring is not None:
            dof_pos, dof_vel = dof_pos + encoder_ring[0], dof_vel + encoder_ring[1]
        scaled = actions_after_delay * self.action_scales
        return (
            internal_state["kp_scale"] * self.p_gains * (scaled + internal_state["default_dof_pos"] - dof_pos)
            - internal_state["kd_scale"] * self.d_gains * dof_vel
        )

    def _watchdog_tilt_grace(self, internal_state: Dict[str, Any]) -> jax.Array | None:
        if self.watchdog is None or not self.watchdog.has(watchdog_module.TILT_TERM) or (
                self.watchdog.tilt_grace_s <= 0.0 and self.watchdog.tilt_walk_grace_s <= 0.0):
            return None
        if pickup_module.START_KEY not in internal_state:
            raise ValueError("watchdog_tilt squat_grace_s: the try's start type comes from the pickup (pickup.START_KEY); this env has none")
        start, length = internal_state[pickup_module.START_KEY], internal_state["episode_length"]
        grace = None
        if self.watchdog.tilt_grace_s > 0.0:
            grace = watchdog_module.tilt_grace(start, length, (pickup_module.SQUAT, pickup_module.SQUAT_RISE), self.watchdog.tilt_grace_steps(self.dt))
        if self.watchdog.tilt_walk_grace_s > 0.0:
            walk = watchdog_module.tilt_grace(start, length, (pickup_module.WALK,), self.watchdog.tilt_walk_grace_steps(self.dt))
            grace = walk if grace is None else grace | walk
        return grace

    @property
    def _watchdog_mean_queue(self) -> bool:
        return self.watchdog_source == watchdog_module.SOURCE_MEAN and bool(self.randomize_ctrl_delay)

    def _joint_targets(self, action: jax.Array) -> jax.Array:
        joint_action = action[:, : self.num_dof]
        if self.synergy_dim:
            synergy = jnp.clip(action[:, self.num_dof + self.memory_action_dim :], -self.synergy_clip, self.synergy_clip)
            for k in range(self.synergy_dim):
                joint_action = joint_action + synergy[:, k : k + 1] * self.synergy_matrix[k][None, :]
        if self.clip_actions:
            return jnp.clip(joint_action, -self.action_clip_value, self.action_clip_value)
        return joint_action

    def watchdog_mean_action(self, mean: jax.Array, internal_state: Dict[str, Any]) -> tuple[jax.Array, Dict[str, Any]]:
        processed = self._joint_targets(mean)
        if not self.randomize_ctrl_delay:
            return processed, internal_state
        queue = jnp.concatenate([processed[:, None], internal_state[watchdog_module.MEAN_QUEUE_KEY][:, :-1]], axis=1)
        if getattr(self, "substep_delay_max", 0):
            delayed = self._last_substep_action(queue, internal_state)
        else:
            delayed = jnp.take_along_axis(queue, internal_state["action_delay_idx"][:, None, None], axis=1)[:, 0]
        return delayed, {**internal_state, watchdog_module.MEAN_QUEUE_KEY: queue}

    def _last_substep_action(self, queue: jax.Array, internal_state: Dict[str, Any]) -> jax.Array:
        return randomization_module.substep_delayed(queue, internal_state[randomization_module.ACTION_DELAY_SUBSTEPS_KEY],
                                                    self.decimation - 1, self.decimation)

    def process_actions(self, action: jax.Array, internal_state: Dict[str, Any]) -> tuple[jax.Array, Dict[str, Any]]:
        internal_state = dict(internal_state)
        internal_state["prev_actions"] = internal_state["actions"]
        internal_state["actions"] = action
        internal_state["joint_actions"] = action[:, : self.num_dof]
        if self.memory_action_dim:
            internal_state["memory_actions"] = action[:, self.num_dof : self.num_dof + self.memory_action_dim] / self.memory_action_scale
        processed = self._joint_targets(action)

        if self.randomize_ctrl_delay:
            # Index k of the queue holds the action from k control steps ago
            queue = jnp.concatenate([processed[:, None], internal_state["action_queue"][:, :-1]], axis=1)
            internal_state["action_queue"] = queue
            if getattr(self, "substep_delay_max", 0):
                delayed = self._last_substep_action(queue, internal_state)
            else:
                delayed = jnp.take_along_axis(queue, internal_state["action_delay_idx"][:, None, None], axis=1)[:, 0]
        else:
            delayed = processed
        return delayed, internal_state

    def _command_path(self, mjx_model: Any) -> Any:
        command_path = getattr(self.terrain, "command_path", None)
        return None if command_path is None else command_path(mjx_model, self.num_envs)

    def _root_pose(self, data: mjx.Data) -> tuple[jax.Array, jax.Array]:
        """Return (root_pos, base_quat) with the quaternion in xyzw order."""
        quat_mj = data.qpos[:, self.root_quat_slice]
        return data.qpos[:, self.root_pos_slice], quat_mj[:, jnp.array([1, 2, 3, 0])]

    def finite_state(self, internal_state: Dict[str, Any]) -> Dict[str, Any]:
        holes = cameras_module.hole_keys(self.cameras)
        if not holes:
            return _finite(internal_state)
        return {key: cameras_module.keep_holes(value) if key in holes else _finite(value) for key, value in internal_state.items()}

    def _observation_non_finite(self, observation: Dict[str, jax.Array]) -> jax.Array:
        flags = jnp.zeros((self.num_envs,), dtype=bool)
        for value in observation.values():
            if value.ndim == 2 and jnp.issubdtype(value.dtype, jnp.floating):
                flags = flags | ~jnp.all(jnp.isfinite(value), axis=1)
        return flags

    @staticmethod
    def _sanitize(observation: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
        return {
            name: jnp.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            if value.ndim == 2 and jnp.issubdtype(value.dtype, jnp.floating)
            else value
            for name, value in observation.items()
        }

    def step(self, state: State, action: jax.Array, policy_mean: jax.Array | None = None) -> State:
        """Run one control step. The torque rule of the safety watchdog reads policy_mean."""
        key, observation_key, final_observation_key, reset_key, leak_key = jax.random.split(state.key, 5)
        sm_dq_before = state.data.qvel[:, self.dof_qvel_addrs] if self.smooth is not None else None
        sm_tau_prev = state.internal_state["torques"] if self.smooth is not None else None
        # Actions
        hold = None
        if self.init_hold:
            hold = state.internal_state[randomization_module.INIT_HOLD_LEFT_KEY] > 0
            action = jnp.where(hold[:, None], jnp.zeros_like(action), action)
            if policy_mean is not None:
                policy_mean = jnp.where(hold[:, None], jnp.zeros_like(policy_mean), policy_mean)
        delayed, internal_state = self.process_actions(action, state.internal_state)
        if self.dq_mean_steps:
            internal_state[dq_mean_module.KEY] = dq_mean_module.push(
                internal_state[dq_mean_module.KEY], self._dq_mean_q(state.data.qpos[:, self.dof_qpos_addrs], state.internal_state))
        lag_queue = None
        if self.joint_lag:
            lag_queue = jnp.concatenate([delayed[:, None], internal_state[randomization_module.JOINT_LAG_QUEUE_KEY][:, :-1]], axis=1)
            internal_state[randomization_module.JOINT_LAG_QUEUE_KEY] = lag_queue
        wd_action = wd_demand = None
        if self.watchdog_source == watchdog_module.SOURCE_MEAN:
            wd_action, internal_state = self.watchdog_mean_action(action if policy_mean is None else policy_mean.astype(action.dtype),
                                                                  internal_state)
        elif self.watchdog_source == watchdog_module.SOURCE_DEMAND_MEAN:
            wd_action = delayed

        mjx_model = state.mjx_model
        data = state.data
        if self.box_task is not None:
            root_pos, base_quat = self._root_pose(data)
            data = self.box_task.apply_assist(data, root_pos, base_quat, data.qvel[:, self.root_lin_vel_slice],
                                              self.terrain.height_query(mjx_model, self.num_envs), internal_state)
        if self.pickup is not None:
            data = pickup_module.apply_helper(self.pickup, data, internal_state)
        if self.multi_task is not None:
            data = multi_task_module.pin_parked(data, internal_state, self.pickup.box_qpos, self.pickup.box_qvel)
        if (self.pickup is not None and self.pickup.params.box_push_interval_s > 0.0
                and (not self.is_evaluating or self.pickup.params.box_push_in_eval)):
            qvel, pushes = pickup_module.box_push(self.pickup.params, self.pickup.dt, self.pickup.box_qvel, data.qvel, internal_state,
                                                  jax.random.fold_in(state.key, pickup_module.BOX_PUSH_SALT))
            data = data.replace(qvel=qvel)
            internal_state = {**internal_state, **pushes}
        if (self.pickup is not None and self.pickup.params.grip_push_interval_s > 0.0
                and (not self.is_evaluating or self.pickup.params.grip_push_in_eval)):
            data, grips = pickup_module.grip_push(self.pickup, self.pickup.dt, data, internal_state,
                                                  jax.random.fold_in(state.key, pickup_module.GRIP_PUSH_SALT))
            internal_state = {**internal_state, **grips}
        torques = None
        motion = None if self.moving_stones is None else moving_stones_module.MovingStones.from_internal_state(internal_state)
        ff_sum = ff_normal = ff_peak = None
        unload_sum = None  # N, summed over the substeps
        handle_hit = None
        tnl_demand = None
        tnl_reads_demand = self.torque_near_limit is not None and self.torque_near_limit.reads_demand
        thermal_tau_sq = None
        end_stop_sum = None
        pd_state = internal_state
        if hold is not None:
            hold_gain = jnp.where(hold, float(self.randomization_spec.init_hold_gain_scale), 1.0)[:, None]
            hold_kd = jnp.where(hold, float(self.randomization_spec.init_hold_kd_gain_scale), 1.0)[:, None]
            pd_state = {**internal_state, "kp_scale": internal_state["kp_scale"] * hold_gain, "kd_scale": internal_state["kd_scale"] * hold_kd}
        ring_state = ring_torques = None
        if self.ring is not None:
            ring_state = gear_ring_module.begin_step(internal_state)
            ring_normals, ring_uniforms = gear_ring_module.step_draws(jax.random.fold_in(state.key, gear_ring_module.STEP_SALT), self.num_envs)
            ring_inputs = []
        # Physics
        for substep in range(self.decimation):
            applied = (randomization_module.substep_delayed(internal_state["action_queue"],
                                                            internal_state[randomization_module.ACTION_DELAY_SUBSTEPS_KEY], substep, self.decimation)
                       if self.substep_delay_max and substep < self.decimation - 1 else delayed)
            target = applied
            if lag_queue is not None:
                target = randomization_module.joint_lag_targets(lag_queue, randomization_module.joint_lag_index(
                    internal_state[randomization_module.JOINT_LAG_KEY], substep, self.sim_dt, self.dt, self.joint_lag_length))
            if ring_state is not None and self.ring.pd_reads_ring:
                torques = self.torques(data, target, pd_state, gear_ring_module.readout(ring_state, self.ring_legs, self.num_dof))
                if substep == self.decimation - 1:
                    ring_torques = self.torques(data, target, pd_state)
            else:
                torques = self.torques(data, target, pd_state)
            if self.motor_thermal is not None:
                thermal_tau_sq = jnp.square(torques) if thermal_tau_sq is None else thermal_tau_sq + jnp.square(torques)
            if self.end_stop is not None:
                end_stop_sum = end_stop_module.accumulate(self.end_stop, end_stop_sum, torques, data.qpos[:, self.dof_qpos_addrs])
            if wd_action is not None and substep == self.decimation - 1:
                wd_target = target if (lag_queue is not None and self.watchdog_source == watchdog_module.SOURCE_DEMAND_MEAN) else wd_action
                wd_demand = self.pd_demand(data, wd_target, pd_state)
            if tnl_reads_demand and substep == self.decimation - 1:
                tnl_demand = self.pd_demand(data, target, pd_state)
            data = data.replace(ctrl=torques)
            if motion is not None:
                data = self.moving_stones.drive(data, motion, substep)
            if self.carry_box is not None:
                data = self.carry_box.hold(data, internal_state)
            data = self._step_physics(mjx_model, data)
            if self.handle_geoms is not None:
                touch = handle_touch_module.touching(data, self.handle_geoms, self.num_envs)
                handle_hit = touch if handle_hit is None else handle_hit | touch
            if self.foot_force is not None:
                force, normal = foot_force_module.read(data, self.foot_force, self.num_envs)
                ff_sum = force if ff_sum is None else ff_sum + force
                ff_normal = normal if ff_normal is None else ff_normal + normal
                ff_peak = normal if ff_peak is None else jnp.maximum(ff_peak, normal)
            if self.unload_read is not None:
                support = foot_force_module.support_force_z(data, self.unload_read, self.num_envs)
                unload_sum = support if unload_sum is None else unload_sum + support
            if ring_state is not None:
                ring_normal = normal if self.foot_force is not None else foot_force_module.read(data, self.ring_feet, self.num_envs)[1]
                ring_in = (ring_normal, data.xpos[:, jnp.asarray(self.body_indices.feet), 2],
                           torques[:, jnp.asarray(self.ring_legs[:, gear_ring_module.KNEE])])
                if self.ring.pd_reads_ring:
                    ring_state.update(gear_ring_module.substep(self.ring, ring_state, *ring_in, ring_normals, ring_uniforms, self.sim_dt))
                else:
                    ring_inputs.append(ring_in)
        if ring_state is not None and not self.ring.pd_reads_ring:
            for ring_in in ring_inputs:
                ring_state.update(gear_ring_module.substep(self.ring, ring_state, *ring_in, ring_normals, ring_uniforms, self.sim_dt))
        reward_torques = torques
        if ring_state is not None:
            internal_state.update(gear_ring_module.pack(ring_state))
            if ring_torques is not None:
                reward_torques = ring_torques
        internal_state["torques"] = reward_torques
        if self.motor_thermal is not None:
            internal_state.update(motor_thermal_module.update(self.motor_thermal, internal_state, thermal_tau_sq / float(self.decimation),
                                                              self.dt))
        if self.heat_price is not None:
            internal_state.update(heat_price_module.update(self.heat_price, internal_state, thermal_tau_sq / float(self.decimation)))
        if self.end_stop is not None:
            internal_state.update(end_stop_module.update(self.end_stop, end_stop_sum, self.decimation))
        if hold is not None:
            hold_left = jnp.maximum(internal_state[randomization_module.INIT_HOLD_LEFT_KEY] - 1, 0)
            internal_state[randomization_module.INIT_HOLD_LEFT_KEY] = hold_left
            internal_state[randomization_module.INIT_HOLD_END_KEY] = hold & (hold_left == 0)
        tnl_torques = reward_torques
        if self.watchdog is not None:
            wd_pos = data.qpos[:, self.dof_qpos_addrs]
            if sim_to_real_module.DOF_BIAS_KEY in internal_state:
                wd_pos = wd_pos + internal_state[sim_to_real_module.DOF_BIAS_KEY]
            wd_torques = torques
            if self.watchdog_source == watchdog_module.SOURCE_MEAN:
                wd_torques = watchdog_module.mean_action_torque(wd_demand, jnp.asarray(self.watchdog.effort))
            elif self.watchdog_source == watchdog_module.SOURCE_DEMAND_MEAN:
                window_state, wd_torques = watchdog_module.demand_window(internal_state, wd_demand)
                internal_state.update(window_state)
            internal_state.update(watchdog_module.update(self.watchdog, internal_state, wd_torques, wd_pos, data.qvel[:, self.dof_qvel_addrs]))
            tnl_torques = wd_torques
        if self.torque_near_limit is not None:
            if tnl_reads_demand:
                tnl_torques = tnl_demand
            internal_state.update(torque_near_limit_module.update(self.torque_near_limit, tnl_torques, internal_state))
        if self.smooth is not None:
            # The episode length is increased below, so 0 marks the first step
            sm_first = internal_state["episode_length"] == 0
            if self.pickup is not None:
                sm_first_priced = internal_state[pickup_module.START_KEY] == pickup_module.SPAWN
            else:
                sm_first_priced = jnp.ones_like(sm_first)
            internal_state.update(smooth_module.values(
                self.smooth, self._joint_targets(internal_state["actions"]), self._joint_targets(internal_state["prev_actions"]),
                sm_dq_before, data.qvel[:, self.dof_qvel_addrs], sm_tau_prev, reward_torques, sm_first, sm_first_priced))
        if self.foot_force is not None:
            internal_state.update(foot_force_module.update(internal_state, ff_sum / self.decimation, ff_normal / self.decimation, ff_peak))
        if self.unload_read is not None:
            internal_state.update(pickup_module.unload_update(self.pickup, internal_state, unload_sum / self.decimation,
                                                              data.xfrc_applied[:, self.pickup.box_body, 2], float(self.dt)))
        if motion is not None:
            motion = {**motion, moving_stones_module.CLOCK_KEY: motion[moving_stones_module.CLOCK_KEY] + 1}
            internal_state.update(motion)
            mjx_model, data = self.moving_stones.place(mjx_model, data, motion)
        if self.pillars is not None:
            pillar_state = self.pillars.advance(pillars_module.Pillars.from_internal_state(internal_state))
            internal_state.update(pillar_state)
            mjx_model, data = self.pillars.place(mjx_model, data, pillar_state)

        # One camera frame serves both observations of this step, before and after the reset
        internal_state = self._render_cameras(internal_state, mjx_model, data)
        if hold is not None and self.init_hold_keep_memory:
            internal_state["episode_length"] = randomization_module.init_hold_episode_length(internal_state["episode_length"], hold)
        else:
            internal_state["episode_length"] = internal_state["episode_length"] + 1

        # Terminations
        terrain_height = self.terrain.height_query(mjx_model, self.num_envs)
        robot = self.view(mjx_model, data, internal_state)
        torso_pos, torso_quat = rewards_module.body_pose(data, (self.body_indices.torso,))
        turned_steps = None
        if self.termination_turned is not None:
            params = self.termination_turned.params
            turned_steps = terminations_module.turned_count(
                internal_state[terminations_module.TURNED_STEPS_KEY], torso_quat[:, 0], internal_state[commands_module.CORRIDOR_HEADING_KEY],
                internal_state[commands_module.PHASE_KEY], float(params.get("max_angle", 1.0472)), tuple(params.get("phases") or (2,)))
            if self.multi_task is not None:
                turned_steps = jnp.where(internal_state[multi_task_module.BOX_KEY], 0, turned_steps).astype(jnp.int32)
            internal_state[terminations_module.TURNED_STEPS_KEY] = turned_steps
        feet_pos, feet_quat = rewards_module.body_pose(data, self.body_indices.feet)
        touch_geometry = self._touch_geometry(data, internal_state) if self.robot_capsules is not None else None
        foot_early = overhang_steps = None
        side_measured = room = None
        if self.post_room is not None:
            side_measured = self._side_measure(mjx_model, data)
            room = post_room_module.room(self.post_room, side_measured, self.overhang.pad, self.side_margin.side_pad)
        if self.overhang is not None:
            grow = None
            if room is not None:
                lat_x = side_measured["lat_is_x"]
                grow = (side_measured["box"], jnp.where(lat_x, room["forced_lat"], room["forced_along"]),
                        jnp.where(lat_x, room["forced_along"], room["forced_lat"]))
            foot_early, overhang_measured = self._overhang_foothold(mjx_model, data, grow)
            foot_early = foot_early if self.s2r is not None else None
            max_overhang = (float(self.termination_overhang.params.get("max_overhang", 0.025))
                            if self.termination_overhang is not None else None)
            internal_state.update(sole_overhang_module.update(self.overhang, internal_state, overhang_measured, overhang_measured["contact"],
                                                              max_overhang, phase=internal_state.get(commands_module.PHASE_KEY)))
            overhang_steps = internal_state[sole_overhang_module.STEPS_KEY]
            if room is not None:
                internal_state.update({post_room_module.EDGE_ROOM_KEY: room["edge"], post_room_module.SIDE_ROOM_KEY: room["side"],
                                       post_room_module.OH_REL_KEY: overhang_measured["overhang_rel"],
                                       post_room_module.PAIR_KEY: room["pair"]})
        if self.foothold_pay is not None:
            internal_state.update(foothold_pay_module.update(self.foothold_pay, internal_state, side_measured, room))
        if self.touchdown_precision is not None:
            internal_state.update(touchdown_precision_module.update(self.touchdown_precision, internal_state, side_measured,
                                                                    internal_state.get(commands_module.PHASE_KEY)))
        if self.progress_pay is not None:
            goal_pp = internal_state[commands_module.GOAL_POSITION_KEY][:, :2]
            distance_pp = jnp.sqrt(jnp.sum(jnp.square(robot.root_pos[:, :2] - goal_pp), axis=-1))
            internal_state.update(progress_pay_module.update(self.progress_pay, internal_state, distance_pp, goal_pp,
                                                             internal_state[commands_module.PHASE_KEY], float(self.dt)))
        if self.side_margin is not None:
            internal_state.update(sole_side_module.update(side_measured if side_measured is not None else self._side_measure(mjx_model, data)))
        no_progress_now = return_over_now = run_p = None
        if self.progress is not None or self.return_window is not None:
            on_mat_now = self._on_start_mat(mjx_model, robot.root_pos[:, :2])
            far_c, far_h, far_yaw = self._realism_mat(mjx_model, realism_module.FAR_MAT)
            on_far_now = return_window_module.on_mat(robot.root_pos[:, :2], far_c, far_h, far_yaw)
        if self.progress is not None:
            phase_p = internal_state[commands_module.PHASE_KEY]
            goal_p = internal_state[commands_module.GOAL_POSITION_KEY][:, :2]
            distance_p = jnp.sqrt(jnp.sum(jnp.square(robot.root_pos[:, :2] - goal_p), axis=-1))
            home_side = on_mat_now
            if self.return_window is not None:
                home_side = home_side | (internal_state[return_window_module.STEPS_KEY] > 0)
            exempt_p = (phase_p >= 2) & home_side
            if self.command_spec.pick_radius > 0.0:
                exempt_p = exempt_p | ((phase_p <= 1) & (distance_p <= self.command_spec.pick_radius))
            if self.outcome_standing:
                exempt_p = exempt_p | internal_state[commands_module.WAIT_STANDING_KEY]
            if hold is not None and self.randomization_spec.init_hold_progress_after_hold:
                exempt_p = exempt_p | hold
            run_p = progress_rule_module.running(rewards_module._reward_commands(internal_state), exempt_p)
            progress_state, no_progress_now = progress_rule_module.update(
                self.progress, internal_state, distance_p, goal_p, phase_p, run_p, progress_rule_module.off_radius(self.command_spec, phase_p),
                self.progress.window_steps(self.dt))
            internal_state.update(progress_state)
        if self.return_window is not None:
            home_r = (internal_state[commands_module.PHASE_KEY] == 3) if self.pickup is None else jnp.zeros((self.num_envs,), dtype=bool)
            return_over_now = return_window_module.over(internal_state, self.return_window.window_steps(self.dt), home_r)
        outcome_pick_now = outcome_home_now = outcome_left_now = outcome_depart_now = None
        if self.outcome_on:
            spec_r = self.command_spec
            phase_r = internal_state[commands_module.PHASE_KEY]
            dist_r = jnp.sqrt(jnp.sum(jnp.square(robot.root_pos[:, :2] - internal_state[commands_module.GOAL_POSITION_KEY][:, :2]), axis=-1))
            zone_r = commands_module.in_wait_zone(spec_r, dist_r, self._outcome_wait_zone(mjx_model, robot.root_pos[:, :2]))
            threshold_r = commands_module.wait_threshold(spec_r, commands_module.from_internal_state(internal_state))
            if self.outcome_pick is not None:
                stand_on_r = self.outcome_pick.start == "stand"
                dist_clock_r = (jnp.where(pickup_module.pick_window_open(self.pickup.params, internal_state), dist_r, jnp.inf)
                                if self.pickup is not None and pickup_module.pick_window_on(self.pickup.params) else dist_r)
                zone_c, stand_c, clock = outcome_rules_module.pick_clocks(
                    self.outcome_pick, internal_state[outcome_rules_module.PICK_CLOCK_KEY],
                    internal_state[outcome_rules_module.PICK_STAND_CLOCK_KEY] if stand_on_r else None, phase_r, dist_clock_r, spec_r.pick_radius,
                    commands_module.stand_radius(spec_r) if stand_on_r else 0.0, self.dt)
                internal_state[outcome_rules_module.PICK_CLOCK_KEY] = zone_c
                if stand_c is not None:
                    internal_state[outcome_rules_module.PICK_STAND_CLOCK_KEY] = stand_c
                outcome_pick_now = outcome_rules_module.pick_over(clock, phase_r, threshold_r, self.outcome_pick.steps(self.dt))
            if self.outcome_home is not None:
                on_home = (phase_r >= 2) & self._on_start_mat(mjx_model, robot.root_pos[:, :2])
                clock = outcome_rules_module.tick(internal_state[outcome_rules_module.HOME_CLOCK_KEY], on_home)
                internal_state[outcome_rules_module.HOME_CLOCK_KEY] = clock
                outcome_home_now = outcome_rules_module.home_over(clock, internal_state[commands_module.HOME_STEPS_KEY], self.outcome_home.steps(self.dt))
            if self.outcome_depart is not None:
                gone = outcome_rules_module.departed(internal_state[outcome_rules_module.DEPARTED_KEY], phase_r,
                                                 internal_state.get(commands_module.TURNED_KEY), on_far_now)
                internal_state[outcome_rules_module.DEPARTED_KEY] = gone
                clock = outcome_rules_module.tick(internal_state[outcome_rules_module.DEPART_CLOCK_KEY], phase_r >= 2)
                internal_state[outcome_rules_module.DEPART_CLOCK_KEY] = clock
                outcome_depart_now = outcome_rules_module.depart_over(clock, phase_r, gone, on_mat_now, self.outcome_depart.steps(self.dt))
            if self.outcome_left:
                no_progress_now, outcome_left_now = outcome_rules_module.split_left_early(no_progress_now, phase_r, zone_r)
            if self.outcome_band:
                radius = spec_r.pick_radius if spec_r.pick_radius > 0.0 else spec_r.goal_tolerance
                off_after = jnp.sqrt(jnp.sum(jnp.square(robot.root_pos[:, :2] - internal_state[wait_band_module.CENTRE_KEY]), axis=-1)) > radius
                if self.outcome_platform:
                    off_after = off_after & ~self._outcome_wait_zone(mjx_model, robot.root_pos[:, :2])
                internal_state.update(wait_band_module.departure(
                    internal_state, phase_r, internal_state[commands_module.WAIT_STEPS_KEY], threshold_r,
                    commands_module.band_steps(spec_r, threshold_r), zone_r, off_after, internal_state["episode_length"]))
        termination_view = terminations_module.TerminationView(
            torso_pos=torso_pos[:, 0],
            torso_quat=torso_quat[:, 0],
            dof_vel=robot.dof_vel,
            root_lin_vel=robot.lin_vel_world,
            root_ang_vel=robot.ang_vel_world,
            episode_length=internal_state["episode_length"],
            feet_pos=feet_pos,
            feet_quat=feet_quat if self.terminations_need_feet_quat else None,
            command_phase=internal_state[commands_module.PHASE_KEY] if self.terminations_need_command_phase else None,
            corridor_heading=internal_state[commands_module.CORRIDOR_HEADING_KEY] if self.terminations_need_corridor_heading else None,
            box=robot.box,
            wall_touch=self._wall_touch(mjx_model, data, internal_state, touch_geometry) if self.terminations_need_wall_touch else None,
            pillar_touch=self._pillar_touch(mjx_model, data, internal_state, touch_geometry) if self.terminations_need_pillar_touch else None,
            wrong_box=self._wrong_box(internal_state, robot.root_pos) if self.terminations_need_wrong_box else None,
            box_touch=self._box_touch(internal_state, touch_geometry) if self.terminations_need_box_touch else None,
            turned_steps=turned_steps,
            overhang_steps=overhang_steps,
            home_distance=(jnp.sqrt(jnp.sum(jnp.square(robot.root_pos[:, :2] - internal_state[commands_module.GOAL_POSITION_KEY][:, :2]), axis=-1))
                           if self.terminations_need_home_distance else None),
            no_progress=no_progress_now,
            return_over=return_over_now,
            handle_touch=handle_hit,
            pick_over=outcome_pick_now,
            depart_over=outcome_depart_now,
            unplaced_over=outcome_home_now,
            left_early=outcome_left_now,
            **(dict(watchdog_torque_steps=internal_state.get(watchdog_module.STEPS_KEYS[watchdog_module.TORQUE_TERM]),
                    watchdog_limit_steps=internal_state.get(watchdog_module.STEPS_KEYS[watchdog_module.LIMIT_TERM]),
                    watchdog_speed_steps=internal_state.get(watchdog_module.STEPS_KEYS[watchdog_module.SPEED_TERM]),
                    pelvis_quat=robot.base_quat if self.watchdog.has(watchdog_module.TILT_TERM) else None,
                    tilt_grace=self._watchdog_tilt_grace(internal_state))
               if self.watchdog is not None else {}),
            motor_thermal_cut=(motor_thermal_module.cut(self.motor_thermal, internal_state) if self.motor_thermal is not None else None),
        )
        reset_flags, timeout_flags, per_term = terminations_module.check(
            self.termination_spec, termination_view, terrain_height
        )
        if self.pit_fall_endings is not None:
            internal_state[pit_fall_module.FELL_KEY] = pit_fall_module.fell(per_term, self.pit_fall_endings)
        stay_running = commands_module.staying(self.command_spec, internal_state)
        if stay_running is not None:
            timeout_flags = timeout_flags & ~stay_running
        if self.narrow is not None:
            radii = self.robot_capsules.radii
            jamb_robot, jamb_box = self.narrow.jamb_touch(touch_geometry, internal_state, radii)
            head_robot, head_box = self.narrow.header_touch(touch_geometry, internal_state, radii)
            head_top = jnp.max(jnp.maximum(touch_geometry["start"][..., 2], touch_geometry["end"][..., 2]) + jnp.asarray(radii)[None, :], axis=1)
            in_arms = self._box_in_arms(internal_state) if (self.pickup is not None or self.carry_box is not None) else jnp.zeros((self.num_envs,), dtype=bool)
            internal_state.update(self.narrow.step(internal_state, robot.root_pos[:, :2], terminations_module.get_euler_xyz(robot.base_quat)[2], head_top, in_arms,
                                                   jamb_robot | head_robot, jamb_box | head_box))
        if self.multi_task is not None and self.multi_task.nobox_max_steps is not None:
            timeout_flags = timeout_flags | (~internal_state[multi_task_module.BOX_KEY]
                                             & (internal_state["episode_length"] >= self.multi_task.nobox_max_steps))
        if self.pickup is not None and self.pickup.params.drop_repick and "pk_dropped" in per_term:
            reset_flags = terminations_module.reset_flags_except(self.termination_spec, per_term, ("pk_dropped",))
            internal_state.update(pickup_module.drop_to_pick(self.pickup.params, internal_state, per_term["pk_dropped"] & ~reset_flags, robot.box))
        success_ended = jnp.zeros_like(timeout_flags)
        if self.is_evaluating:
            internal_state[terminations_module.END_CAUSE_KEY] = terminations_module.end_cause(self.termination_spec, per_term, self.num_envs)
            if self.pickup is not None:
                internal_state[pickup_module.DROP_TESTS_KEY] = pickup_module.drop_tests(self.pickup.params, robot.box, terrain_height)
                internal_state[pickup_module.RELEASE_READ_KEY] = pickup_module.release_read(self.pickup.params, robot.box)
            if self.distractors is not None:
                reached = distractors_module.Distractors.reached(internal_state, robot.root_pos[:, :2], self.distractors.reach)
                internal_state[distractors_module.TAKEN_KEY] = jnp.where(termination_view.wrong_box, jnp.argmax(reached, axis=1), -1).astype(jnp.int32)
        if self.arena_spec is not None and self.arena_spec.end_at_success:
            arena_success = arena_task_module.success_end(self.arena_spec, internal_state)
            timeout_flags = timeout_flags | arena_success
            success_ended = success_ended | arena_success
        if self.pickup is not None and self.arena_spec is not None:
            start = internal_state[pickup_module.START_KEY]
            goal_start = ((start == pickup_module.PICK) | (start == pickup_module.RISE) | (start == pickup_module.CARRY)
                          | (start == pickup_module.CARRY_OWN) | (start == pickup_module.WALK))
            timeout_flags = timeout_flags | (goal_start & (internal_state[arena_task_module.STAGE_KEY] >= arena_task_module.CORRIDOR_BACK))
            timeout_flags = timeout_flags | (goal_start & (internal_state["episode_length"] * self.dt >= ARENA_GOAL_START_SECONDS))
        elif self.pickup is not None and self.pickup.params.return_needs_way_out:
            start = internal_state[pickup_module.START_KEY]
            at_box = ((start == pickup_module.PICK) | (start == pickup_module.RISE) | (start == pickup_module.SQUAT)
                      | (start == pickup_module.SQUAT_RISE))
            drill_now = at_box & internal_state[pickup_module.PICKED_KEY] & (internal_state[commands_module.PHASE_KEY] >= 2)
            timeout_flags = timeout_flags | drill_now
        if self.command_spec.success_end_steps is not None:
            corridor_success = internal_state[commands_module.HOME_STEPS_KEY] >= commands_module.home_target_steps(self.command_spec, internal_state)
            timeout_flags = timeout_flags | corridor_success
            success_ended = success_ended | corridor_success
            if self.termination_return is not None:
                per_term[return_window_module.TERM_NAME] = per_term[return_window_module.TERM_NAME] & ~corridor_success
        state_non_finite = terminations_module.non_finite_state(
            termination_view, robot.dof_pos, robot.root_pos, robot.base_quat
        )

        # Rewards
        feet_pos = data.xpos[:, jnp.asarray(self.body_indices.feet_height)]
        feet_ground = terrain_height(feet_pos[:, :, :2])
        feet_heights = feet_pos[:, :, 2] - feet_ground
        if self.feet_phase_support_gap is not None:
            feet_support, support_heights = rewards_module.feet_support_update(
                internal_state[rewards_module.FEET_SUPPORT_KEY], feet_pos[:, :, 2], feet_ground, self.feet_phase_support_gap)
            internal_state[rewards_module.FEET_SUPPORT_KEY] = feet_support
            internal_state[rewards_module.FEET_SUPPORT_HEIGHT_KEY] = support_heights
        if self.fast_touchdown is not None:
            ftd_heights = (internal_state[rewards_module.FEET_SUPPORT_HEIGHT_KEY] if self.feet_phase_support_gap is not None
                           else feet_heights)
            internal_state.update(fast_touchdown_module.update(
                self.fast_touchdown, internal_state, side_measured["contact"], ftd_heights, 1.0 / internal_state["gait_freq"][:, 0],
                fast_touchdown_module.clock_runs(internal_state[commands_module.COMMANDS_KEY],
                                                 self._gait_force_run(internal_state[commands_module.PHASE_KEY])), float(self.dt)))
        if self.edge_price_log:
            internal_state.update(edge_price_module.log_update(self.calm_edge, internal_state, side_measured,
                                                         internal_state[commands_module.PHASE_KEY]))
        if self.calm_pace is not None:
            internal_state.update(calm_walk_module.pace_update(self.calm_pace, internal_state, robot.lin_vel_world[:, :2],
                                                            rewards_module._reward_commands(internal_state)[:, :2], float(self.dt)))
        if self.calm_edge is not None:
            internal_state.update(calm_walk_module.edge_update(self.calm_edge, internal_state, side_measured))
        if self.calm_range is not None:
            internal_state.update(calm_walk_module.range_update(self.calm_range, self._joint_targets(internal_state["actions"]),
                                                             internal_state["default_dof_pos"]))
        if self.edge_price_approach is not None:
            box_pos, box_half, box_cos, box_sin = self._side_boxes(mjx_model)
            ids = jnp.asarray(self.body_indices.feet)
            internal_state.update(edge_price_module.approach_update(self.edge_price_approach, internal_state, self.side_margin, box_pos, box_half, box_cos,
                                                              box_sin, data.xpos[:, ids], data.xquat[:, ids], side_measured["contact"],
                                                              float(self.dt)))
        if self.pickup is not None and pickup_module.pick_stand_on(self.pickup.params):
            internal_state.update(pickup_module.pick_stand_update(
                self.pickup.params, internal_state[pickup_module.PICK_STAND_COUNT_KEY], side_measured["contact"],
                pickup_module.rush_scale(self.pickup.params, self._applied_penalty_scale(internal_state)), float(self.dt)))
        task = rewards_module.task_view(robot, data, self.body_indices, feet_heights)
        if any(term.name == "attitude_torso" for term in self.reward_spec.terms):
            task = dataclasses.replace(task, torso_quat=torso_quat[:, 0])  # xyzw
        if robot.box is not None:
            task = dataclasses.replace(task, box=robot.box)
        if self.pickup is not None and (self.pickup.params.reach_shaping or self.pickup.params.setdown_shaping):
            internal_state[pickup_module.REACH_TERMINAL_KEY] = reset_flags
        if self.pickup is not None and self.pickup.params.sb_task:
            internal_state[pickup_module.SB_TERMINAL_KEY] = reset_flags & ~timeout_flags
        walk_penalty = self.tracking_penalty_spec.walk is not None and self.pickup is not None and robot.box is not None
        if walk_penalty and self.pickup.params.sf_walk_rule == "s4n3":
            walk_penalty = False
        walking = None
        scales = None
        return_walk = (self.tracking_penalty_spec.walk is not None and not walk_penalty and self.command_spec.return_walk_radius > 0.0)
        if return_walk:
            away = jnp.sqrt(jnp.sum(jnp.square(robot.root_pos[:, :2] - internal_state[FAR_GOAL_KEY]), axis=-1)) > self.command_spec.return_walk_radius
            walking = (internal_state[commands_module.PHASE_KEY] == 2) & away
            scales = {**self._tag_scales(internal_state),
                      "penalty_curriculum": jnp.where(walking, internal_state[curriculum_module.PENALTY_WALK_SCALE_KEY],
                                                      self._applied_penalty_scale(internal_state))}
        mt_walk_home = None
        if walk_penalty:
            walking = pickup_module.walk_phase(self.pickup.params, robot.box, self.tracking_penalty_spec.walk.rise_clearance,
                                               self.tracking_penalty_spec.walk.carry_shift)
            if self.multi_task is not None:
                away_mt = (jnp.sqrt(jnp.sum(jnp.square(robot.root_pos[:, :2] - internal_state[FAR_GOAL_KEY]), axis=-1))
                           > self.command_spec.return_walk_radius)
                mt_walk_home = (internal_state[commands_module.PHASE_KEY] == 2) & away_mt
                walking = jnp.where(internal_state[multi_task_module.BOX_KEY], walking, mt_walk_home)
            scales = {**self._tag_scales(internal_state),
                      "penalty_curriculum": jnp.where(walking, internal_state[curriculum_module.PENALTY_WALK_SCALE_KEY],
                                                      self._applied_penalty_scale(internal_state))}
        walk_test = walking
        if walk_penalty and self.tracking_penalty_spec.walk.test_legs == "out":
            walk_test = walking & pickup_module.walk_out(self.pickup.params, robot.box)
        if self.pickup is not None and self.pickup.params.gait_matched_box_pay and robot.box is not None:
            walk_spec = self.tracking_penalty_spec.walk
            rise_c = walk_spec.rise_clearance if walk_spec is not None else 0.3
            shift_c = walk_spec.carry_shift if walk_spec is not None else 0.5
            walking_g = pickup_module.gait_match_mask(self.pickup.params, robot.box, rise_c, shift_c)
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            factor = pickup_module.gait_match_factor(self.pickup.params, internal_state[pickup_module.GAIT_MATCH_KEY])
            scales = {**base_scales, pickup_module.GAIT_MATCHED_TAG: jnp.where(walking_g, factor, 1.0)}
        if self.pickup is not None and self.pickup.params.approach_speed_cap > 0.0 and robot.box is not None:
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            ahead = pickup_module.approach_ahead(self.pickup.params, robot.box, internal_state)
            scales = {**base_scales, pickup_module.APPROACH_CAPPED_TAG: jnp.where(ahead, 0.0, 1.0)}
        if self.pickup is not None and self.pickup.params.arm_matched_walk_pay and robot.box is not None:
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            action_rate = None
            if self.pickup.params.walk_out_ar_tau > 0.0:
                action_rate = jnp.sum(jnp.square(internal_state["prev_actions"] - internal_state["actions"]), axis=1)
            scales = {**base_scales, pickup_module.ARM_MATCHED_TAG: pickup_module.arm_match_factor(
                self.pickup.params, robot.box, task.dof_pos, task.default_dof_pos, pickup_module.arm_dofs(), action_rate,
                pickup_module.walk_boost(self.pickup.params, internal_state))}
        if self.pickup is not None and self.pickup.params.carry_hold_sigma > 0.0 and robot.box is not None:
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            scales = {**base_scales, pickup_module.CARRY_HOLD_TAG: pickup_module.carry_hold_factor(self.pickup.params, robot.box)}
        if self.pickup is not None and robot.box is not None and self.pickup.params.arrival_factor:
            d_af = pickup_module.sb_zone_dist(self.pickup.params, robot.box)
            band_af = pickup_module.arrival_factor_band(self.pickup.params, d_af, internal_state[commands_module.PHASE_KEY] == 0,
                                            robot.box.picked).astype(jnp.float32)
            speed_af = jnp.sqrt(jnp.sum(robot.lin_vel_world[:, :2] * robot.lin_vel_world[:, :2], axis=-1))
            told_af_xy = rewards_module._reward_commands(internal_state)[:, :2]
            told_af = jnp.sqrt(jnp.sum(told_af_xy * told_af_xy, axis=-1))
            add_v, add_t = pickup_module.arrival_factor_band_sums(self.pickup.params, band_af, speed_af, told_af)
            sum_v = internal_state[pickup_module.AF_SUM_V_KEY] + add_v
            sum_t = internal_state[pickup_module.AF_SUM_T_KEY] + add_t
            count = internal_state[pickup_module.AF_COUNT_KEY] + band_af
            excess_af = (pickup_module.arrival_excess(sum_v, sum_t, count) if self.pickup.params.arrival_factor_mode == "episode"
                         else speed_af - told_af)
            factor_af = pickup_module.arrival_factor(self.pickup.params, excess_af, pickup_module.rush_scale(self.pickup.params, self._applied_penalty_scale(internal_state)))
            if self.pickup.params.arrival_factor_step_sigma2 > 0.0:
                over_s = jnp.maximum(speed_af - told_af - self.pickup.params.arrival_factor_margin, 0.0)
                g_s = pickup_module.rush_scale(self.pickup.params, self._applied_penalty_scale(internal_state))
                factor_af = (factor_af * (1.0 - g_s * (1.0 - jnp.exp(-(over_s * over_s) / self.pickup.params.arrival_factor_step_sigma2)))).astype(jnp.float32)
            if self.pickup.params.fz_sigma2 > 0.0:
                zone_z = ((internal_state[commands_module.PHASE_KEY] == 0) & ~robot.box.picked & (d_af >= 0.0)
                          & (d_af <= self.pickup.params.fz_far)).astype(jnp.float32)
                over_z = jnp.maximum(speed_af - told_af, 0.0)
                g_z = pickup_module.rush_scale(self.pickup.params, self._applied_penalty_scale(internal_state))
                f_z = 1.0 - g_z * (1.0 - jnp.exp(-(over_z * over_z) / self.pickup.params.fz_sigma2))
                factor_af = (factor_af * (zone_z * f_z + (1.0 - zone_z))).astype(jnp.float32)
            factor_af = pickup_module.arrival_factor_until_lift(self.pickup.params, factor_af, robot.box.picked)
            internal_state[pickup_module.AF_SUM_V_KEY] = sum_v.astype(jnp.float32)
            internal_state[pickup_module.AF_SUM_T_KEY] = sum_t.astype(jnp.float32)
            internal_state[pickup_module.AF_COUNT_KEY] = count.astype(jnp.float32)
            internal_state[pickup_module.AF_FACTOR_KEY] = factor_af
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            scales = {**base_scales, pickup_module.AF_TAG: factor_af}
        if self.pickup is not None and robot.box is not None and self.pickup.params.aag_sigma > 0.0:
            lo_g, hi_g = pickup_module.APPROACH_LOG_BAND
            d_g = pickup_module.sb_zone_dist(self.pickup.params, robot.box)
            band_g = ((internal_state[commands_module.PHASE_KEY] == 0) & ~robot.box.picked & (d_g >= lo_g) & (d_g <= hi_g)).astype(jnp.float32)
            d2_g = pickup_module.walk_arm_d2(self.pickup.params, robot.box, task.dof_pos, task.default_dof_pos)
            sum_g = internal_state[pickup_module.AAG_SUM_KEY] + band_g * d2_g
            count_g = internal_state[pickup_module.AAG_COUNT_KEY] + band_g
            factor_g = pickup_module.approach_arm_factor(self.pickup.params, sum_g / jnp.maximum(count_g, 1.0),
                                                         pickup_module.aag_on_scale(self.pickup.params, internal_state,
                                                                                    self._applied_penalty_scale(internal_state)))
            internal_state[pickup_module.AAG_SUM_KEY] = sum_g.astype(jnp.float32)
            internal_state[pickup_module.AAG_COUNT_KEY] = count_g.astype(jnp.float32)
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            combined = (base_scales[pickup_module.AF_TAG] * factor_g) if pickup_module.AF_TAG in base_scales else factor_g
            internal_state[pickup_module.AF_FACTOR_KEY] = combined.astype(jnp.float32)
            scales = {**base_scales, pickup_module.AF_TAG: combined}
        if self.pickup is not None and robot.box is not None and pickup_module.band_steps_on(self.pickup.params):
            contact_prev_rg = internal_state[pickup_module.SR_CONTACT_KEY]
            self._band_step_rate(internal_state, robot, feet_heights)
            if pickup_module.RG_AIR_KEY in internal_state:
                self._band_rush(internal_state, robot, feet_pos[:, :, :2], contact_prev_rg)
            if pickup_module.rush_gates_on(self.pickup.params):
                count_rg = internal_state[pickup_module.SR_TD_KEY]
                g_rg = pickup_module.rush_scale(self.pickup.params, self._applied_penalty_scale(internal_state))
                gate_rg = (pickup_module.step_length_gate(self.pickup.params, pickup_module.band_mean(internal_state[pickup_module.RG_LEN_SUM_KEY], count_rg), count_rg, g_rg)
                           * pickup_module.swing_time_gate(self.pickup.params, pickup_module.band_mean(internal_state[pickup_module.RG_SWING_SUM_KEY], count_rg), count_rg, g_rg))
                base_scales = scales if scales is not None else self._tag_scales(internal_state)
                combined = (base_scales[pickup_module.AF_TAG] * gate_rg) if pickup_module.AF_TAG in base_scales else gate_rg
                internal_state[pickup_module.AF_FACTOR_KEY] = combined.astype(jnp.float32)
                scales = {**base_scales, pickup_module.AF_TAG: combined}
            if self.pickup.params.srg_rate > 0.0:
                rate_sr = pickup_module.band_step_rate(internal_state[pickup_module.SR_TD_KEY], internal_state[pickup_module.SR_T_KEY],
                                                       self.pickup.params.srg_min_s)
                gate_sr = pickup_module.step_rate_gate(self.pickup.params, rate_sr, pickup_module.rush_scale(self.pickup.params, self._applied_penalty_scale(internal_state)))
                base_scales = scales if scales is not None else self._tag_scales(internal_state)
                combined = (base_scales[pickup_module.AF_TAG] * gate_sr) if pickup_module.AF_TAG in base_scales else gate_sr
                internal_state[pickup_module.AF_FACTOR_KEY] = combined.astype(jnp.float32)
                scales = {**base_scales, pickup_module.AF_TAG: combined}
            if self.pickup.params.cmg_sigma > 0.0:
                gate_cm = pickup_module.clock_match_gate(
                    self.pickup.params, internal_state[pickup_module.CM_NEAR_SUM_KEY], internal_state[pickup_module.CM_NEAR_N_KEY],
                    internal_state[pickup_module.CM_FAR_SUM_KEY], internal_state[pickup_module.CM_FAR_N_KEY],
                    pickup_module.rush_scale(self.pickup.params, self._applied_penalty_scale(internal_state)), float(self.dt))
                base_scales = scales if scales is not None else self._tag_scales(internal_state)
                combined = (base_scales[pickup_module.AF_TAG] * gate_cm) if pickup_module.AF_TAG in base_scales else gate_cm
                internal_state[pickup_module.AF_FACTOR_KEY] = combined.astype(jnp.float32)
                scales = {**base_scales, pickup_module.AF_TAG: combined}
            if self.pickup.params.srgr_rate > 0.0:
                rate_rs = pickup_module.band_step_rate(internal_state[pickup_module.RS_TD_KEY], internal_state[pickup_module.SR_T_KEY],
                                                       self.pickup.params.srg_min_s)
                gate_rs = pickup_module.real_rate_gate(self.pickup.params, rate_rs,
                                                       pickup_module.rush_scale(self.pickup.params, self._applied_penalty_scale(internal_state)))
                base_scales = scales if scales is not None else self._tag_scales(internal_state)
                combined = (base_scales[pickup_module.AF_TAG] * gate_rs) if pickup_module.AF_TAG in base_scales else gate_rs
                internal_state[pickup_module.AF_FACTOR_KEY] = combined.astype(jnp.float32)
                scales = {**base_scales, pickup_module.AF_TAG: combined}
            if self.pickup.params.rrg_ratio > 0.0:
                rate_rr = pickup_module.band_step_rate(internal_state[pickup_module.SR_TD_KEY], internal_state[pickup_module.SR_T_KEY],
                                                       self.pickup.params.srg_min_s)
                gate_rr = pickup_module.relative_rate_gate(self.pickup.params, rate_rr, internal_state[pickup_module.RR_TD_FAR_KEY],
                                                           internal_state[pickup_module.RR_T_FAR_KEY],
                                                           pickup_module.rush_scale(self.pickup.params, self._applied_penalty_scale(internal_state)))
                base_scales = scales if scales is not None else self._tag_scales(internal_state)
                combined = (base_scales[pickup_module.AF_TAG] * gate_rr) if pickup_module.AF_TAG in base_scales else gate_rr
                internal_state[pickup_module.AF_FACTOR_KEY] = combined.astype(jnp.float32)
                scales = {**base_scales, pickup_module.AF_TAG: combined}
        if self.pickup is not None and robot.box is not None and self.pickup.params.approach_log:
            lo, hi = pickup_module.APPROACH_LOG_BAND
            d_ring = pickup_module.sb_zone_dist(self.pickup.params, robot.box)
            band = (internal_state[commands_module.PHASE_KEY] == 0) & ~robot.box.picked & (d_ring >= lo) & (d_ring <= hi)
            count = jnp.sum(band.astype(jnp.float32))
            speed = jnp.sqrt(jnp.sum(robot.lin_vel_world[:, :2] * robot.lin_vel_world[:, :2], axis=-1))
            told_xy = rewards_module._reward_commands(internal_state)[:, :2]
            told = jnp.sqrt(jnp.sum(told_xy * told_xy, axis=-1))
            for _key, _value in zip(AL_LOG_KEYS[:2], (speed, told)):
                internal_state[_key] = jnp.where(count > 0.0, jnp.sum(jnp.where(band, _value, 0.0)) / jnp.maximum(count, 1.0), 0.0).astype(jnp.float32)
            internal_state[AL_LOG_KEYS[2]] = (count / self.num_envs).astype(jnp.float32)
            d2_al = pickup_module.walk_arm_d2(self.pickup.params, robot.box, task.dof_pos, task.default_dof_pos)
            internal_state[AL_ARM_KEY] = jnp.where(count > 0.0, jnp.sum(jnp.where(band, d2_al, 0.0)) / jnp.maximum(count, 1.0), 0.0).astype(jnp.float32)
        if self.box_view is not None and robot.box is not None:
            carried_bv = pickup_module.carried_away(robot.box, box_view_module.RISE_CLEARANCE, box_view_module.CARRY_SHIFT)
            internal_state.update(self.box_view.step_logs(internal_state[self.box_view.camera.step_key], carried_bv, mjx_model, data))
            if self.box_view.stones:
                on_ret = carried_bv & (internal_state[commands_module.PHASE_KEY] == 2)
                if commands_module.TURNED_KEY in internal_state:
                    on_ret = on_ret & internal_state[commands_module.TURNED_KEY].astype(bool)
                _ids = np.asarray(self.terrain.box_geom_ids)
                _tpos, _thalf = self.terrain.read_boxes(mjx_model, self.num_envs)
                _tq = terrain_module._per_world(mjx_model.geom_quat, self.num_envs)[:, _ids]
                internal_state.update(box_view_module.stone_logs(
                    self.box_view, internal_state[self.box_view.camera.step_key], on_ret, data, robot.box.box_pos, robot.box.box_quat,
                    robot.box.half, robot.root_pos, _tpos, _thalf, 2.0 * jnp.arctan2(_tq[..., 3], _tq[..., 0])))
        band_pfb = pickup_module.arms_band(self.pickup.params, robot.box, internal_state) if self.posture_band and robot.box is not None else None
        upright_factor_pfb = None
        if self.pickup is not None and robot.box is not None and (self.pickup.params.posture_general or self.pickup.params.upright_factor_tilt_sigma2 > 0.0
                                                                  or self.pickup.params.walk_only):
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            scales = dict(base_scales)
            if self.pickup.params.posture_general:
                scales[pickup_module.PG_TAG] = self._applied_penalty_scale(internal_state)
                if self.multi_task is not None and "penalty_curriculum" in base_scales:
                    scales[pickup_module.PG_TAG] = jnp.where(internal_state[multi_task_module.BOX_KEY], scales[pickup_module.PG_TAG],
                                                             base_scales["penalty_curriculum"])
            if self.pickup.params.upright_factor_tilt_sigma2 > 0.0:
                walk_spec_uf = self.tracking_penalty_spec.walk
                walking_uf = pickup_module.walk_phase(self.pickup.params, robot.box, walk_spec_uf.rise_clearance if walk_spec_uf is not None else 0.3,
                                                      walk_spec_uf.carry_shift if walk_spec_uf is not None else 0.5)
                if self.multi_task is not None:
                    walking_uf = walking_uf & internal_state[multi_task_module.BOX_KEY]
                band_uf = pickup_module.arms_band(self.pickup.params, robot.box, internal_state) if self.arms_band else None
                scales[pickup_module.UF_TAG] = pickup_module.upright_factor(self.pickup.params, robot.box, torso_quat[:, 0], task.dof_pos,
                                                                            task.default_dof_pos, walking_uf, task.base_quat, band_uf,
                                                                            band_pfb)
                upright_factor_pfb = scales[pickup_module.UF_TAG]
                if self.pickup.params.rf_full > 0.0:
                    rf = pickup_module.rhythm_factor(self.pickup.params, internal_state[pickup_module.RF_MATCH_KEY])
                    rf_mask = walking_uf if self.pickup.params.rf_legs == "both" else (walking_uf & pickup_module.walk_out(self.pickup.params, robot.box))
                    scales[pickup_module.UF_TAG] = scales[pickup_module.UF_TAG] * jnp.where(rf_mask, rf, 1.0)
                    n_walk = jnp.sum(rf_mask.astype(jnp.float32))
                    internal_state[RF_LOG_KEYS[0]] = jnp.where(n_walk > 0, jnp.sum(jnp.where(rf_mask, internal_state[pickup_module.RF_MATCH_KEY], 0.0)) / jnp.maximum(n_walk, 1.0), 0.0)
                    internal_state[RF_LOG_KEYS[1]] = jnp.where(n_walk > 0, jnp.sum(jnp.where(rf_mask, rf, 0.0)) / jnp.maximum(n_walk, 1.0), 0.0)
                if self.pickup.params.wo_boost > 1.0:
                    told_wob = rewards_module._reward_commands(internal_state)[:, :2]
                    zone_wob = (pickup_module.walk_out(self.pickup.params, robot.box) & (internal_state[commands_module.PHASE_KEY] == 0)
                                & (jnp.sqrt(jnp.sum(told_wob * told_wob, axis=-1)) > self.pickup.params.wo_boost_told))
                    scales[pickup_module.UF_TAG] = scales[pickup_module.UF_TAG] * jnp.where(zone_wob, self.pickup.params.wo_boost, 1.0)
            if self.pickup.params.walk_only:
                walk_spec_wo = self.tracking_penalty_spec.walk
                walking_wo = pickup_module.walk_only_phase(self.pickup.params, robot.box, walk_spec_wo.rise_clearance if walk_spec_wo is not None else 0.3,
                                                           walk_spec_wo.carry_shift if walk_spec_wo is not None else 0.5)
                if self.multi_task is not None:
                    walking_wo = walking_wo | ~internal_state[multi_task_module.BOX_KEY]
                scales[pickup_module.WO_TAG] = walking_wo.astype(jnp.float32)
        if self.pickup is not None and self.pickup.params.sf_form and robot.box is not None:
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            near_goal = None
            if self.pickup.params.sf_task:
                before, after = commands_module.slowdown_radius(self.command_spec)
                radius = jnp.where(internal_state[commands_module.PHASE_KEY] <= 1, before, after)
                near_goal = internal_state[commands_module.DISTANCE_TO_GOAL_KEY] <= radius
            stage = pickup_module.stage_factor(self.pickup.params, robot.box, near_goal)
            counting = internal_state[commands_module.DISTANCE_TO_GOAL_KEY] <= self.command_spec.pick_radius
            window = pickup_module.sf_pick_window(self.pickup.params, robot.box, counting)
            scales = {**base_scales, pickup_module.STAGE_TAG: stage, pickup_module.SF_PICK_TAG: window}
            for _key, _value in zip(SF_LOG_KEYS, (jnp.mean((stage < 1.0).astype(jnp.float32)), jnp.mean(stage), jnp.mean(window))):
                internal_state[_key] = _value
            if near_goal is not None:
                pick_stage, home_stage = pickup_module.sf_task_stages(robot.box, near_goal)
                pick_share = jnp.mean(pick_stage.astype(jnp.float32))
                progress = jnp.sum(jnp.where(pick_stage, pickup_module.sf_pick_progress(self.pickup.params, robot.box), 0.0))
                for _key, _value in zip(SF_TASK_LOG_KEYS, (pick_share, jnp.mean(home_stage.astype(jnp.float32)),
                                                           progress / jnp.maximum(jnp.sum(pick_stage.astype(jnp.float32)), 1.0))):
                    internal_state[_key] = _value
        if self.pickup is not None and (self.pickup.params.gait_quality or self.pickup.params.gait_score) and robot.box is not None:
            p = self.pickup.params
            walk_spec = self.tracking_penalty_spec.walk
            legs = pickup_module.gait_quality_legs(p, robot.box, walk_spec.rise_clearance if walk_spec is not None else 0.3,
                                                   walk_spec.carry_shift if walk_spec is not None else 0.5)
            swing_height, phase_sigma = self.gq_feet_phase
            told_xy = rewards_module._reward_commands(internal_state)[:, :2]
            told = jnp.sqrt(jnp.sum(told_xy * told_xy, axis=-1))
            speed = jnp.sqrt(jnp.sum(robot.lin_vel_world[:, :2] * robot.lin_vel_world[:, :2], axis=-1))
            rhythm = rewards_module.feet_phase(task, internal_state, swing_height=swing_height, tracking_sigma=phase_sigma,
                                               stance_half=self.gq_stance_half)
            clock = internal_state["gait_phase"]
            expected = jnp.stack([rewards_module._expected_foot_height(clock[:, 0], swing_height, self.gq_stance_half),
                                  rewards_module._expected_foot_height(clock[:, 1], swing_height, self.gq_stance_half)], axis=-1)
            parts = gait_quality_module.quality(p, speed, told, feet_heights, expected, rhythm,
                                                gait_quality_module.tilt_deg_xyzw(task.base_quat))
            walking_q = legs[:, 0] | legs[:, 1]
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            scales = dict(base_scales)
            if p.gait_quality:
                scales[gait_quality_module.GAIT_QUALITY_TAG] = jnp.where(walking_q, parts[:, 0], 1.0)
            if p.gait_score:
                q_sum, count = gait_quality_module.score_update(internal_state[gait_quality_module.GS_SUM_KEY],
                                                                internal_state[gait_quality_module.GS_COUNT_KEY], parts[:, 0], walking_q)
                internal_state[gait_quality_module.GS_SUM_KEY] = q_sum.astype(jnp.float32)
                internal_state[gait_quality_module.GS_COUNT_KEY] = count.astype(jnp.float32)
                scales[gait_quality_module.GAIT_SCORE_TAG] = pickup_module.gait_score_factor(p, internal_state)
            internal_state[gait_quality_module.GQ_PARTS_KEY] = parts.astype(jnp.float32)
            internal_state[gait_quality_module.GQ_MASK_KEY] = legs
        if self.pickup is not None and self.pickup.params.keep_clear_m > 0.0 and robot.box is not None:
            decoy_clearance = jnp.full((self.num_envs,), jnp.inf)
            if touch_geometry is not None and self.distractors is not None:
                decoy_clearance = distractors_module.capsules_clearance(touch_geometry["start"], touch_geometry["end"],
                                                                        self.robot_capsules.radii, internal_state)
            keep_clear = pickup_module.keep_clear_factor(self.pickup.params, robot.box, decoy_clearance)
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            scales = {**base_scales, pickup_module.KEEP_CLEAR_TAG: keep_clear}
            internal_state[pickup_module.KEEP_CLEAR_KEY] = keep_clear.astype(jnp.float32)
        if self.pickup is not None and self.pickup.params.alt_touchdown and robot.box is not None:
            p = self.pickup.params
            walk_spec = self.tracking_penalty_spec.walk
            told_xy = rewards_module._reward_commands(internal_state)[:, :2]
            atd_legs = pickup_module.walk_legs(p, robot.box, jnp.sqrt(jnp.sum(told_xy * told_xy, axis=-1)),
                                                    walk_spec.rise_clearance if walk_spec is not None else 0.3,
                                                    walk_spec.carry_shift if walk_spec is not None else 0.5)
            contact, air, last, pay, touch, alternated = pickup_module.alt_touchdown_step(
                feet_heights, internal_state[pickup_module.ATD_CONTACT_KEY], internal_state[pickup_module.ATD_AIR_KEY],
                internal_state[pickup_module.ATD_LAST_KEY], p.atd_contact_m, p.atd_swing_s, float(self.dt), p.atd_lift_m)
            internal_state[pickup_module.ATD_CONTACT_KEY] = contact
            internal_state[pickup_module.ATD_AIR_KEY] = air
            internal_state[pickup_module.ATD_LAST_KEY] = last
            internal_state[pickup_module.ATD_PAY_KEY] = pay
            internal_state[pickup_module.ATD_PARTS_KEY] = jnp.stack([jnp.sum(touch, axis=-1), jnp.sum(alternated, axis=-1)],
                                                                    axis=-1).astype(jnp.float32)
            internal_state[pickup_module.ATD_LEGS_KEY] = atd_legs
        if self.pickup is not None and self.pickup.params.alt_step and robot.box is not None:
            p = self.pickup.params
            walk_spec = self.tracking_penalty_spec.walk
            told_xy = rewards_module._reward_commands(internal_state)[:, :2]
            stance_prev, age_prev = internal_state[pickup_module.AS_STANCE_KEY], internal_state[pickup_module.AS_AGE_KEY]
            stance, age, changed = pickup_module.alt_step_update(feet_heights, stance_prev, age_prev, p.alt_step_contact_m, float(self.dt))
            internal_state[pickup_module.AS_LAST_D_KEY] = pickup_module.alt_cad_update(changed, stance_prev, age_prev,
                                                                                      internal_state[pickup_module.AS_LAST_D_KEY], float(self.dt))
            internal_state[pickup_module.AS_STANCE_KEY] = stance
            internal_state[pickup_module.AS_AGE_KEY] = age
            internal_state[pickup_module.AS_CHANGED_KEY] = changed
            internal_state[pickup_module.AS_LEGS_KEY] = pickup_module.walk_legs(
                p, robot.box, jnp.sqrt(jnp.sum(told_xy * told_xy, axis=-1)), walk_spec.rise_clearance if walk_spec is not None else 0.3,
                walk_spec.carry_shift if walk_spec is not None else 0.5)
        if self.pickup is not None and self.pickup.params.time_neutral and robot.box is not None:
            p = self.pickup.params
            told_xy = rewards_module._reward_commands(internal_state)[:, :2]
            told = jnp.sqrt(jnp.sum(told_xy * told_xy, axis=-1))
            speed_xy = jnp.sqrt(jnp.sum(robot.lin_vel_world[:, :2] * robot.lin_vel_world[:, :2], axis=-1))
            told_speed = p.tn_speed if p.tn_speed > 0.0 else (self.arena_spec.max_linear_velocity if self.arena_spec is not None
                                                               else self.command_spec.max_linear_velocity)
            internal_state.update(time_neutral_module.step(p, internal_state, robot.box, robot.root_pos[:, :2], speed_xy, told,
                                                           float(told_speed), float(self.dt)))
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            scales = {**base_scales, **time_neutral_module.scales(internal_state, p.tn_legs)}
            if arena_task_module.ROUTE_LENGTH_KEY in internal_state:
                paid, cap = time_neutral_module.capped_progress(
                    arena_task_module.route_progress(internal_state), internal_state[time_neutral_module.TN_ROUTE_CAP_KEY], told,
                    internal_state[arena_task_module.ROUTE_LENGTH_KEY], float(self.dt))
                internal_state[time_neutral_module.TN_ROUTE_PAID_KEY] = paid.astype(jnp.float32)
                internal_state[time_neutral_module.TN_ROUTE_CAP_KEY] = cap.astype(jnp.float32)
        if self.depart_reward:
            pay, departed = commands_module.departure_pay(
                internal_state[COUNT_END_STEP_KEY], internal_state[COUNT_END_POS_KEY], internal_state[DEPARTED_KEY],
                internal_state["episode_length"], robot.root_pos[:, :2], self.command_spec.wait_departure_radius,
                self.command_spec.wait_departure_tau, float(self.dt))
            internal_state[rewards_module.WAIT_DEPARTURE_PAY_KEY] = pay
            internal_state[DEPARTED_KEY] = departed
        if self.self_spheres is not None:
            (internal_state[self_collision_module.SELF_CONTACT_KEY],
             internal_state[self_collision_module.SELF_CONTACT_CLASS_KEY]) = self_collision_module.count_and_classes(data, self.self_spheres)
        sim_to_real_pf_mask = None
        if self.s2r is not None and self.s2r.pf_p0 > 0.0:
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            scales = {**base_scales, "penalty_curriculum": self._applied_penalty_scale(internal_state)}
            sim_to_real_walk_home = walking
            if sim_to_real_walk_home is None:
                away_pf = (jnp.sqrt(jnp.sum(jnp.square(robot.root_pos[:, :2] - internal_state[FAR_GOAL_KEY]), axis=-1))
                           > self.command_spec.return_walk_radius)
                sim_to_real_walk_home = (internal_state[commands_module.PHASE_KEY] == 2) & away_pf
            sim_to_real_pf_mask = (sim_to_real_walk_home if self.s2r.pf_legs == "home"
                           else (sim_to_real_walk_home | (internal_state[commands_module.PHASE_KEY] == 0)))
        if self.s2r is not None:
            foot_s2r = (foot_early if foot_early is not None
                        else self._sim_to_real_foothold(mjx_model, data) if self.sim_to_real_corridor
                        else self._sim_to_real_flat_foothold(data, terrain_height))
            internal_state.update(sim_to_real_module.update(self.s2r, internal_state, foot_s2r, data.xquat[:, self.body_indices.torso],
                                                    data.qpos[:, self.root_quat_slice], float(self.dt)))
            if self.torso_low is not None:
                internal_state[torso_height_module.DROP_KEY] = torso_height_module.drop(
                    data.xpos[:, self.body_indices.torso, 2], foot_s2r["sole"], internal_state[sim_to_real_module.CONTACT_KEY],
                    self.torso_low.nominal)
            if self.s2r.factor_on:
                base_scales = scales if scales is not None else self._tag_scales(internal_state)
                pen_scale = base_scales.get("penalty_curriculum", self._applied_penalty_scale(internal_state))
                factor_s2r = sim_to_real_module.factor(self.s2r, internal_state, internal_state[commands_module.PHASE_KEY], pen_scale,
                                               self._applied_penalty_scale(internal_state))
                scales = {**base_scales, sim_to_real_module.SIM_TO_REAL_TAG: factor_s2r}
                internal_state[sim_to_real_module.FACTOR_KEY] = factor_s2r
        if self.feet_on:
            feet_ids = jnp.asarray(self.body_indices.feet)
            feet_m = feet_module.measure(data.xpos[:, feet_ids], data.xquat[:, feet_ids], data.qpos[:, self.root_quat_slice],
                                         terrain_height, feet_heights)
            knee = data.qpos[:, self.dof_qpos_addrs[np.asarray(self.feet_knees, dtype=np.int64)]]
            knee_tau = self.feet.knee_tau if self.feet is not None else feet_module.KNEE_TAU
            travel = None
            if self.feet is not None and self.feet.through_sigma2 > 0.0:
                told = rewards_module._reward_commands(internal_state)[:, :2]
                moving = jnp.linalg.norm(told, axis=-1) > feet_module.OVER_TOLD_M_S
                travel = jnp.where(moving, jnp.sign(told[:, 0]), 0.0)
            feet_state, feet_events = feet_module.update(internal_state, feet_m, knee, float(self.dt), knee_tau, travel)
            internal_state.update(feet_state)
            window = None
            if self.feet_box:
                walk_out = internal_state[commands_module.PHASE_KEY] == 0
                near = internal_state[commands_module.DISTANCE_TO_GOAL_KEY] <= feet_module.LAST_M
                window = (walk_out & near, walk_out & ~near)
            internal_state[feet_module.LOG_KEY] = feet_module.pack(
                feet_module.step_quantities(feet_m, feet_events, float(self.dt), window), self.feet_log_names)
            if self.feet_win:
                internal_state[feet_module.WIN_LOG_KEY] = feet_module.pack(
                    feet_module.window_quantities(feet_events, float(self.dt), self._gait_windows(internal_state, data)),
                    self.feet_win_names)
            if self.feet is not None:
                over = None
                if self.feet.over_sigma2 > 0.0:
                    over = feet_module.over_speed(rewards_module.base_lin_vel(task)[:, :2],
                                                  rewards_module._reward_commands(internal_state)[:, :2])
                factor_feet, parts_feet = feet_module.factor(self.feet, feet_m, internal_state,
                                                             self._applied_penalty_scale(internal_state), over,
                                                             feet_events["slip"])
                internal_state[feet_module.FACTOR_KEY] = factor_feet
                internal_state.update({key: parts_feet[part] for part, key in feet_module.FACTOR_PART_KEYS.items()})
                if self.feet.factor_on:
                    base_scales = scales if scales is not None else self._tag_scales(internal_state)
                    scales = {**base_scales, feet_module.FEET_TAG: factor_feet}
        unclamped = (internal_state[commands_module.PHASE_KEY] == 2) if self.command_spec.unclamp_after_count else None
        caps = ({pickup_module.BOX_CAPPED_TAG: jnp.where(robot.box.picked, self.pickup.params.box_pay_cap * self.reward_spec.dt, jnp.inf)}
                if self.pickup is not None and self.pickup.params.box_pay_cap > 0.0 and robot.box is not None else None)
        penalty_factor = None
        if self.pickup is not None and self.pickup.params.penalty_factor_p0 > 0.0 and robot.box is not None:
            walk_spec = self.tracking_penalty_spec.walk
            walking_pf = pickup_module.walk_phase(self.pickup.params, robot.box, walk_spec.rise_clearance if walk_spec is not None else 0.3,
                                                  walk_spec.carry_shift if walk_spec is not None else 0.5)
            penalty_factor = (walking_pf, float(self.pickup.params.penalty_factor_p0))
        if sim_to_real_pf_mask is not None:
            penalty_factor = (sim_to_real_pf_mask, float(self.s2r.pf_p0))
        mp_gate_values = None
        if self.moving_pay is not None:
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            picked = robot.box.picked if self.moving_pay_legs == "out" else None
            if self.moving_pay_window is not None:
                mp_smoothed = rewards_module.moving_pay_window_update(internal_state[rewards_module.MOVING_PAY_EMA_KEY], task,
                                                                      self.moving_pay_window_alpha)
                internal_state[rewards_module.MOVING_PAY_EMA_KEY] = mp_smoothed
                mp_gate = rewards_module.walk_gate(task, internal_state, mp_smoothed, **self.moving_pay_window_params)
                mp_moving = rewards_module.moving_pay_moving(internal_state, picked, self.moving_pay_turn, self.moving_pay_min_told)
                mp_gate_values = {"tracking_lin_vel": (mp_moving, mp_gate)}
                mp_follow = (rewards_module.moving_pay_window_error(internal_state, mp_smoothed), self.moving_pay_follow)
            else:
                mp_follow = (None if self.moving_pay_follow is None
                             else (rewards_module.moving_pay_follow_error(task, internal_state), self.moving_pay_follow))
            mp_scale = rewards_module.moving_pay_scale(internal_state, self.moving_pay, picked, self.moving_pay_turn,
                                                       self.moving_pay_min_told, mp_follow)
            scales = {**base_scales, rewards_module.MOVING_PAY_TAG: mp_scale}
            if mp_follow is not None:
                mp_w = rewards_module.moving_pay_moving(internal_state, picked, self.moving_pay_turn,
                                                        self.moving_pay_min_told).astype(jnp.float32)
                internal_state[rewards_module.MOVING_PAY_FACTOR_SUM_KEY] = jnp.mean(mp_w * mp_scale).astype(jnp.float32)
                internal_state[rewards_module.MOVING_PAY_MOVING_KEY] = jnp.mean(mp_w).astype(jnp.float32)
                if mp_gate_values is not None:
                    internal_state[rewards_module.MOVING_PAY_GATE_SUM_KEY] = jnp.mean(mp_w * mp_gate).astype(jnp.float32)
        if self.pickup is not None and self.pickup.params.pick_price_scale == "lift" and robot.box is not None:
            base_scales = scales if scales is not None else self._tag_scales(internal_state)
            scales = {**base_scales, "penalty_curriculum": pickup_module.pick_price_scale(self.pickup.params, robot.box, internal_state,
                                                                                          base_scales["penalty_curriculum"])}
        if scales is None and self.tracking_penalty_spec.penalty_floor > 0.0:
            scales = self._tag_scales(internal_state)
        gf_free = (band_pfb, self.posture_band_gf) if band_pfb is not None and self.posture_band_gf else None
        reward = rewards_module.compute(self.reward_spec, task, internal_state, scales, unclamped, caps, penalty_factor,
                                        gait_factor=self.gait_factor, gf_free=gf_free, gate_values=mp_gate_values,
                                        gf_floor=self.gf_floor, gf_floors=self.gf_floors,
                                        gf_box=self.gf_box)
        if self.progress is not None and self.progress.gated:
            reward = progress_rule_module.gate_reward(self.progress, reward, internal_state[progress_rule_module.STEPS_KEY], self.dt)
        if band_pfb is not None:
            self._log_posture_band(internal_state, band_pfb, scales, reward, upright_factor_pfb)
        if self.gait_factor is not None:
            internal_state[GF_FACTOR_KEY] = jnp.mean(reward.gf_factor).astype(jnp.float32)
            internal_state[GF_RATE_KEY] = jnp.mean(reward.gf_rate).astype(jnp.float32)
        if self.gf_box is not None:
            paid = jnp.zeros((self.num_envs,), dtype=bool)
            for term in self.reward_spec.terms:
                if rewards_module.GF_BOX_TAG in term.tags:
                    paid = paid | (reward.scaled[term.name] > 0.0)
            n_paid = jnp.sum(paid.astype(jnp.float32))
            internal_state[GF_BOX_FACTOR_KEY] = jnp.where(n_paid > 0.0, jnp.sum(jnp.where(paid, reward.gf_box_factor, 0.0)) / jnp.maximum(n_paid, 1.0),
                                                          1.0).astype(jnp.float32)
        if self.pickup is not None and self.pickup.params.once_pay_s > 0.0:
            internal_state.update(pickup_module.once_update(self.reward_spec.terms, task, internal_state))
        if sim_to_real_pf_mask is not None:
            pf_out_mask = sim_to_real_pf_mask & (internal_state[commands_module.PHASE_KEY] == 0)
            pf_home_mask = sim_to_real_pf_mask & sim_to_real_walk_home
            for _key, _value, _mask, _empty in zip(sim_to_real_module.PF_LOG_KEYS, (reward.pf_factor, reward.pf_factor, reward.pf_rate, reward.pf_rate),
                                                   (pf_out_mask, pf_home_mask, pf_out_mask, pf_home_mask), (1.0, 1.0, 0.0, 0.0)):
                _count = jnp.sum(_mask.astype(jnp.float32))
                internal_state[_key] = jnp.where(_count > 0.0, jnp.sum(jnp.where(_mask, _value, 0.0)) / jnp.maximum(_count, 1.0),
                                                 _empty).astype(jnp.float32)
        if penalty_factor is not None and sim_to_real_pf_mask is None:
            pf_out = penalty_factor[0] & ~robot.box.picked & (robot.box.reach > self.pickup.params.reach_radius)
            pf_home = penalty_factor[0] & ~pf_out
            for _key, _value, _mask, _empty in zip(PF_LOG_KEYS, (reward.pf_factor, reward.pf_factor, reward.pf_rate, reward.pf_rate),
                                                   (pf_out, pf_home, pf_out, pf_home), (1.0, 1.0, 0.0, 0.0)):
                _count = jnp.sum(_mask.astype(jnp.float32))
                internal_state[_key] = jnp.where(_count > 0.0, jnp.sum(jnp.where(_mask, _value, 0.0)) / jnp.maximum(_count, 1.0),
                                                 _empty).astype(jnp.float32)
        if self.pickup is not None and self.pickup.params.gait_matched_box_pay and "feet_phase" in reward.raw:
            internal_state[pickup_module.GAIT_MATCH_KEY] = pickup_module.gait_match_update(
                self.pickup.params, internal_state[pickup_module.GAIT_MATCH_KEY], reward.raw["feet_phase"], float(self.dt))
        if self.pickup is not None and self.pickup.params.cmg_sigma > 0.0 and robot.box is not None and "feet_phase" in reward.raw:
            p_cm = self.pickup.params
            d_cm = pickup_module.sb_zone_dist(p_cm, robot.box)
            out_cm = (internal_state[commands_module.PHASE_KEY] == 0) & ~robot.box.picked
            near_cm = (out_cm & (d_cm >= pickup_module.APPROACH_LOG_BAND[0]) & (d_cm <= p_cm.arrival_factor_band_far)).astype(jnp.float32)
            far_cm = (out_cm & (d_cm > p_cm.arrival_factor_band_far) & (d_cm <= p_cm.rrg_far)).astype(jnp.float32)
            m_cm = reward.raw["feet_phase"].astype(jnp.float32)
            internal_state[pickup_module.CM_NEAR_SUM_KEY] = (internal_state[pickup_module.CM_NEAR_SUM_KEY] + near_cm * m_cm).astype(jnp.float32)
            internal_state[pickup_module.CM_NEAR_N_KEY] = (internal_state[pickup_module.CM_NEAR_N_KEY] + near_cm).astype(jnp.float32)
            internal_state[pickup_module.CM_FAR_SUM_KEY] = (internal_state[pickup_module.CM_FAR_SUM_KEY] + far_cm * m_cm).astype(jnp.float32)
            internal_state[pickup_module.CM_FAR_N_KEY] = (internal_state[pickup_module.CM_FAR_N_KEY] + far_cm).astype(jnp.float32)
            for _cm_log, _cm_mask in zip(CM_LOG_KEYS, (near_cm, far_cm)):
                _cm_count = jnp.sum(_cm_mask)
                internal_state[_cm_log] = jnp.where(_cm_count > 0.0, jnp.sum(_cm_mask * m_cm) / jnp.maximum(_cm_count, 1.0), 0.0).astype(jnp.float32)
        if self.pickup is not None and self.pickup.params.rf_full > 0.0:
            internal_state[pickup_module.RF_MATCH_KEY] = pickup_module.rhythm_match_update(
                self.pickup.params, internal_state[pickup_module.RF_MATCH_KEY], reward.raw["feet_phase"], float(self.dt))
        internal_state["reward_clamped_share"] = jnp.mean(reward.clamped.astype(jnp.float32))
        if self.try_logs:
            internal_state.update(try_logs_module.acc_step(
                reward.gf_factor, jnp.any(internal_state[sole_overhang_module.ON_STONE_KEY], axis=-1) if self.overhang is not None else None,
                internal_state[post_room_module.PAIR_KEY] if self.post_room is not None else None, run_p,
                (internal_state[progress_rule_module.STEPS_KEY].astype(jnp.float32) * self.dt) if self.progress is not None else None))
        if self.clamp_edge_logs:
            post = jnp.any(internal_state[sole_overhang_module.ON_STONE_KEY], axis=-1) if self.overhang is not None else None
            internal_state.update(gait_log_module.clamp_amount_logs(reward.clamped, reward.clamped_amount, post))
            if self.overhang is not None:
                internal_state.update(sole_overhang_module.penalty_logs(internal_state, reward.raw))
        if gait_log_module.CLAMP_LOG_KEYS_ALL[0] in internal_state:
            if self.pickup is not None:
                clamp_parts = gait_log_module.clamp_masks(internal_state[commands_module.PHASE_KEY], robot.box.picked, robot.box.placed,
                                                          robot.box.reach, float(self.pickup.params.reach_radius))
            else:
                clamp_parts = gait_log_module.clamp_masks(internal_state[commands_module.PHASE_KEY])
            internal_state.update(gait_log_module.clamp_shares(reward.clamped, clamp_parts))
        if walking is not None and not self.is_evaluating:
            internal_state.update(curriculum_module.record_walk_error(internal_state, walk_test, reward.tracking_xy_error))
            if curriculum_module.clamp_gate_on(self.tracking_penalty_spec.walk):
                if return_walk:
                    walk_out = walking
                else:
                    walk_out = ~robot.box.picked & (robot.box.reach > self.pickup.params.reach_radius)
                    if mt_walk_home is not None:
                        walk_out = jnp.where(internal_state[multi_task_module.BOX_KEY], walk_out, mt_walk_home)
                internal_state.update(curriculum_module.record_walk_clamp(internal_state, walk_out, reward.clamped))
        if self.velocity is not None:
            internal_state.update(velocity_module.accumulate(
                internal_state, internal_state[commands_module.COMMANDS_KEY], rewards_module.base_lin_vel(task)[:, :2],
                self.velocity.curriculum.max_command_velocity, rewards_module.base_ang_vel(task)[:, 2], self.velocity.curriculum.max_yaw_velocity))
        if self.box_task is not None or self.pickup is not None:
            reward = dataclasses.replace(reward, raw=_finite(reward.raw), scaled=_finite(reward.scaled))
        episode_sums = self.accumulate_episode_sums(state.episode_store, reward)

        penalty = curriculum_module.tracking_penalty_from_internal_state(internal_state)
        if not self.is_evaluating:
            xy_error = reward.tracking_xy_error
            if self.tracking_penalty_spec.stand_free:
                told_sf = internal_state.get(commands_module.WAYPOINT_COMMANDS_KEY, internal_state[commands_module.COMMANDS_KEY])
                if self.outcome_standing:
                    told_sf = jnp.where(internal_state[commands_module.WAIT_STANDING_KEY][:, None], 0.0, told_sf)
                xy_error = curriculum_module.stand_free_error(xy_error, told_sf)
            penalty = curriculum_module.record_tracking_error(penalty, xy_error)
            if self.tracking_penalty_spec.length_skips_wait:
                internal_state[curriculum_module.PENALTY_WAIT_STEPS_KEY] = (internal_state[curriculum_module.PENALTY_WAIT_STEPS_KEY]
                                                                            + internal_state[commands_module.WAIT_STANDING_KEY].astype(jnp.int32))

        # Observation before the reset, for the value bootstrap of a truncated episode
        final_observation = self.observe(mjx_model, data, internal_state, final_observation_key)
        non_finite = state_non_finite | reward.non_finite | self._observation_non_finite(final_observation)
        final_observation = self._sanitize(final_observation)

        terminated, truncated = terminations_module.aggregate(reset_flags, timeout_flags, non_finite=non_finite)
        done = terminations_module.done(terminated, truncated)
        pass_ended = (success_ended | (per_term[return_window_module.TERM_NAME] & truncated)
                      if self.termination_return is not None else success_ended)
        end_info = terminations_module.end_cause_info(
            self.termination_spec, per_term, truncated,
            internal_state.get(commands_module.PHASE_KEY, jnp.zeros((self.num_envs,), dtype=jnp.int32)),
            (None if self.pickup is None else internal_state[pickup_module.PLACED_KEY] if self.multi_task is None
             else internal_state[pickup_module.PLACED_KEY] | ~internal_state[multi_task_module.BOX_KEY]))
        try_pre = None
        if self.try_logs:
            near_steps = (self.progress.window_steps(self.dt) - int(math.ceil(1.0 / self.dt))) if self.progress is not None else None
            try_pre = dict(phase=internal_state[commands_module.PHASE_KEY], on_start=on_mat_now, on_far=on_far_now,
                           no_progress=per_term.get(progress_rule_module.TERM_NAME), handle=per_term.get(handle_touch_module.TERM_NAME),
                           return_end=(per_term[return_window_module.TERM_NAME] & truncated) if self.termination_return is not None else None,
                           near=(internal_state[progress_rule_module.MAX_KEY] >= near_steps) if self.progress is not None else None)
        outcome_info = {}
        if self.outcome_on:
            if self.outcome_places:
                return_pass = (per_term[return_window_module.TERM_NAME] & truncated if self.termination_return is not None
                               else jnp.zeros_like(truncated))
                drill_r = drill_now if self.outcome_drill else None
                code_r = outcome_rules_module.cause_code(self.termination_spec, per_term, truncated, success_ended & truncated, return_pass, drill_r)
                where_r = outcome_rules_module.place(internal_state[commands_module.PHASE_KEY], on_mat_now, on_far_now)
                end_info = outcome_rules_module.end_info(self.termination_spec, code_r, where_r, self.outcome_drill)
                if self.pickup is not None:
                    group_r = outcome_rules_module.start_group(internal_state[pickup_module.START_KEY], pickup_module.START_TYPES)
                    outcome_info.update(outcome_rules_module.start_info(self.termination_spec, code_r, where_r, group_r, self.outcome_drill))
                passed_r = pass_ended | drill_r if drill_r is not None else pass_ended
                outcome_info[outcome_rules_module.PASS_ALL_KEY] = (passed_r & truncated).astype(jnp.float32)
            if self.outcome_band:
                outcome_info.update(wait_band_module.info(internal_state))
        try_decided = try_passed = None
        stay_info = {}
        if self.command_spec.success_end_steps_max is not None:
            stay_info = commands_module.stay_info(internal_state, done, terminated, success_ended & truncated,
                                                  per_term.get("left_home"), per_term, self.termination_spec, self.dt)
        watchdog_info = {}
        if self.watchdog is not None:
            watchdog_info = watchdog_module.info(self.watchdog, internal_state, per_term, terminated)
        if self.motor_thermal is not None:
            watchdog_info = {**watchdog_info, **motor_thermal_module.info(self.motor_thermal, internal_state,
                                                                          terminated & per_term[motor_thermal_module.TERM], done)}
        funnel_info = {}
        if self.funnel_on:
            phase_f = internal_state[commands_module.PHASE_KEY]
            if commands_module.TURNED_KEY in internal_state:
                turned_f = internal_state[commands_module.TURNED_KEY]
            elif arena_task_module.TURNED_KEY in internal_state:
                turned_f = internal_state[arena_task_module.TURNED_KEY]
            else:
                turned_f = phase_f >= 2
            box_over_f = None
            if getattr(self.pickup, "box_qpos", None) is not None:
                box_z_f = data.qpos[:, self.pickup.box_qpos + 2]
                box_over_f = box_z_f - internal_state[pickup_module.HALF_KEY][:, 2] - internal_state[pickup_module.TARGET_KEY][:, 2]
            dist_f = internal_state.get(commands_module.DISTANCE_TO_GOAL_KEY)
            radius_f = commands_module.stand_radius(self.command_spec)
            if self.arena_spec is None and dist_f is not None:
                stand_f = (phase_f == 0) & (dist_f <= radius_f)
            else:
                ring_f = jnp.maximum(robot.box.reach - (self.pickup.params.pick_standoff + robot.box.half[:, 0]), 0.0)
                stand_f = (phase_f == 0) & (ring_f <= radius_f)
            reached_f = stand_f | jnp.any(pickup_module.pad_on(self.pickup.params, robot.box), axis=-1)
            funnel_state = funnel_module.update(internal_state, phase_f, internal_state[pickup_module.PICKED_KEY], turned_f,
                                                dist_f, box_over_f, reached=reached_f)
            home_f = pickup_module.home_start(internal_state) & done
            if commands_module.STARTED_BACKWARD_KEY in internal_state:
                home_f = home_f & ~internal_state[commands_module.STARTED_BACKWARD_KEY]
            dropped_f = per_term["pk_dropped"] if "pk_dropped" in per_term else jnp.zeros_like(done)
            funnel_info = funnel_module.episode_info(funnel_state[funnel_module.LATCH_KEY], internal_state[pickup_module.PLACED_KEY],
                                                     home_f, terminated, truncated, dropped_f)
            internal_state[funnel_module.LATCH_KEY] = funnel_state[funnel_module.LATCH_KEY] & ~done[:, None]
            internal_state[funnel_module.START_DIST_KEY] = jnp.where(done, 0.0, funnel_state[funnel_module.START_DIST_KEY])

        # Curricula
        # They run before the reset, so the next episode starts with the new curriculum difficulty
        if self.arena_spec is not None and not self.is_evaluating:
            internal_state.update(arena_task_module.update_rates(
                self.arena_spec, internal_state, done, internal_state["episode_length"],
                None if termination_view.wall_touch is None else termination_view.wall_touch & terminated))
        if self.narrow is not None and not self.is_evaluating:
            wall_end = (termination_view.wall_touch & terminated) if termination_view.wall_touch is not None else jnp.zeros_like(done)
            internal_state.update(self.narrow.update_rates(internal_state, done, internal_state["episode_length"],
                                                           wall_end & (internal_state[narrow_module.TOUCH_KEY] > 0), self.arena_spec.home_rate_episodes))
        if self.distractors is not None and not self.is_evaluating:
            picked = internal_state[pickup_module.PICKED_KEY] if self.pickup is not None else internal_state[carry_box_module.ATTACHED_KEY]
            internal_state.update(distractors_module.update_rates(
                internal_state, done, internal_state["episode_length"], picked,
                termination_view.wrong_box & terminated, termination_view.box_touch & terminated, self.arena_spec.home_rate_episodes))
        if not self.is_evaluating:
            command_phase = internal_state[commands_module.PHASE_KEY]
            if self.command_spec.success_end_steps_max is not None:
                command_phase = jnp.where((command_phase == 3) & ~(success_ended & truncated), 2, command_phase)
            started_backward = internal_state[commands_module.STARTED_BACKWARD_KEY]
            if self.arena_spec is not None:
                command_phase = arena_task_module.curriculum_phase(internal_state[arena_task_module.STAGE_KEY], self.arena_spec.success_at_home)
            if self.pickup is not None:
                corridor_phase, corridor_backward = command_phase, started_backward
                command_phase = pickup_module.corridor_round_trip_phase(self.pickup.params, command_phase, internal_state, fell=~truncated)
                start = internal_state[pickup_module.START_KEY]
                pk_blind = self.pickup.params.return_needs_way_out
                if self.arena_spec is not None or pk_blind:
                    started_backward = started_backward | (start != pickup_module.SPAWN)
                else:
                    started_backward = started_backward | ((start != pickup_module.SPAWN) & (start != pickup_module.PICK))
                if self.multi_task is not None:
                    mt_flag = internal_state[multi_task_module.BOX_KEY]
                    command_phase = jnp.where(mt_flag, command_phase, corridor_phase)
                    started_backward = jnp.where(mt_flag, started_backward, corridor_backward)
            if self.box_task is not None and self.box_task.params.stage_curriculum:
                command_phase = stairs_box_module.curriculum_phase(command_phase, internal_state[stairs_box_module.STAGE_DONE_KEY], truncated)
                started_backward = stairs_box_module.curriculum_excluded(self.box_task.params, started_backward)
            if self.velocity is not None:
                corridor = velocity_module.curriculum_pre_reset(
                    self.velocity.curriculum, curriculum_module.corridor_from_internal_state(internal_state), done, internal_state)
                if self.velocity.curriculum.per_type:
                    internal_state.update(velocity_module.type_levels_pre_reset(self.velocity.curriculum, done, internal_state))
            else:
                corridor = curriculum_module.corridor_pre_reset(
                    self.corridor_spec,
                    curriculum_module.corridor_from_internal_state(internal_state),
                    done=done,
                    episode_length=internal_state["episode_length"],
                    truncated=truncated,
                    command_phase=command_phase,
                    started_backward=started_backward,
                    last_push_step=internal_state[randomization_module.PUSH_STEP_KEY],
                    leak=jax.random.uniform(leak_key, (self.num_envs,)),
                    replay=internal_state.get(curriculum_module.REPLAY_KEY),
                    penalty_scale=internal_state[curriculum_module.PENALTY_SCALE_KEY],
                )
            if self.tracking_penalty_spec.shared_level != "off":
                # The shared curriculum below sets the difficulty, so restore it here
                before_corridor = curriculum_module.corridor_from_internal_state(internal_state)
                corridor = corridor.replace(difficulty=before_corridor.difficulty, levels_in_a_row=before_corridor.levels_in_a_row)
            internal_state.update(corridor.to_internal_state())
            if self.length_spec is not None:
                internal_state[curriculum_module.LENGTH_LEVEL_KEY] = curriculum_module.length_pre_reset(
                    self.length_spec,
                    internal_state[curriculum_module.LENGTH_LEVEL_KEY],
                    done=done,
                    episode_length=internal_state["episode_length"],
                    truncated=truncated,
                    command_phase=internal_state[commands_module.PHASE_KEY],
                    started_backward=internal_state[commands_module.STARTED_BACKWARD_KEY],
                    column_count=self.terrain.column_count(mjx_model, self.num_envs),
                    coin=jax.random.uniform(jax.random.fold_in(leak_key, 1), (self.num_envs,)),
                    last_push_step=internal_state[randomization_module.PUSH_STEP_KEY],
                )
            counted = None
            if self.tracking_penalty_spec.home_starts_only:
                if self.pickup is None or pickup_module.START_KEY not in internal_state:
                    raise ValueError("tracking_penalty: home_starts_only needs the pickup's start types")
                counted = pickup_module.home_start(internal_state)
                if curriculum_module.BAND_KEY in internal_state:
                    counted = counted & ~internal_state[curriculum_module.BAND_KEY]
            if self._corridor_replay and self.corridor_spec.replay_moves_none:
                frontier = ~internal_state[curriculum_module.REPLAY_KEY]
                counted = frontier if counted is None else counted & frontier
            if self.tracking_penalty_spec.shared_level != "off":
                home = ~internal_state[commands_module.STARTED_BACKWARD_KEY]
                counted = home if counted is None else counted & home
            if self._box_end_lookup is not None:
                censored = curriculum_module.far_box_failure(
                    self._box_end_lookup, terminations_module.end_cause(self.termination_spec, per_term, self.num_envs), terminated,
                    internal_state[commands_module.PHASE_KEY],
                    on_far_now if self.tracking_penalty_spec.censor_on_far_mat else None)
                counted, censor_logs = curriculum_module.censor_far_box_failures(penalty, internal_state, done, counted, censored)
                internal_state.update(censor_logs)
            penalty_before = penalty
            if self.tracking_penalty_spec.decide_at_arrival:
                if counted is None or pickup_module.SB_ARRIVED_KEY not in internal_state:
                    raise ValueError("tracking_penalty: decide_at_arrival needs home_starts_only and the simple box's arrival latch")
                decided = internal_state[pickup_module.SB_DECIDED_KEY]
                arrived = internal_state[pickup_module.SB_ARRIVED_KEY] & counted & ~decided
                ended = done & counted & ~decided & ~arrived
                internal_state.update(curriculum_module.pass_split(self.tracking_penalty_spec, penalty, internal_state,
                                                                   *curriculum_module.arrival_outcome(self.tracking_penalty_spec, penalty,
                                                                                                      arrived, ended)))
                penalty, walk_updates = curriculum_module.penalty_arrival_pre_reset(self.tracking_penalty_spec, penalty, internal_state,
                                                                                     arrived, ended, walking is not None)
                internal_state.update(walk_updates)
                internal_state[pickup_module.SB_DECIDED_KEY] = (decided | arrived) & ~done
            else:
                box_done = None
                if self.tracking_penalty_spec.box_success != "off":
                    if self.multi_task is not None:
                        raise NotImplementedError("tracking_penalty: box_success with the two-task mix is not built")
                    box_done = internal_state[pickup_module.PLACED_KEY if self.tracking_penalty_spec.box_success == "placed"
                                              else pickup_module.HOME_BOX_KEY]
                if box_done is not None:
                    internal_state.update(curriculum_module.box_success_split(self.tracking_penalty_spec, penalty, internal_state, done,
                                                                              truncated, pass_ended, counted, box_done))
                lifted = None
                if self.tracking_penalty_spec.lift_to_pass != "off":
                    lifted = pickup_module.lifted_once(internal_state)
                    if self.multi_task is not None:
                        lifted = lifted | ~internal_state[multi_task_module.BOX_KEY]
                wait_steps = internal_state.get(curriculum_module.PENALTY_WAIT_STEPS_KEY)
                try_decided, try_passed = curriculum_module.tracking_penalty_outcome(
                    self.tracking_penalty_spec, penalty, done, truncated=truncated, success_end=pass_ended, counted=counted, box_done=box_done,
                    lifted=lifted, wait_steps=wait_steps)
                internal_state.update(curriculum_module.pass_split(self.tracking_penalty_spec, penalty, internal_state, try_decided,
                                                                   try_passed))
                penalty = curriculum_module.tracking_penalty_pre_reset(self.tracking_penalty_spec, penalty, done, truncated=truncated,
                                                                       success_end=pass_ended, counted=counted, box_done=box_done,
                                                                       lifted=lifted, wait_steps=wait_steps)
                if walking is not None:
                    internal_state.update(curriculum_module.walk_penalty_pre_reset(self.tracking_penalty_spec, internal_state,
                                                                                   done if counted is None else done & counted,
                                                                                   terminated & walk_test))
            if self.tracking_penalty_spec.late_ramp_steps > 0:
                ramp_step = internal_state[curriculum_module.PENALTY_RAMP_STEP_KEY]
                penalty = curriculum_module.late_ramp(self.tracking_penalty_spec, penalty_before, penalty, ramp_step)
                internal_state[curriculum_module.PENALTY_RAMP_STEP_KEY] = ramp_step + 1
            if self.tracking_penalty_spec.shared_level != "off":
                level_key = curriculum_module.shared_level_key(self.pickup is not None)
                level_before = internal_state[level_key]
                penalty, internal_state[level_key] = curriculum_module.shared_level_step(
                    self.tracking_penalty_spec, penalty_before, penalty, internal_state[level_key])
            if self.tracking_penalty_spec.box_cap_margin is not None:
                one = self.tracking_penalty_spec.shared_level == "one"
                scale_c, level_c = curriculum_module.box_cap_step(
                    self.tracking_penalty_spec, penalty_before.scale, level_before if one else None, penalty.scale,
                    internal_state[level_key] if one else None, internal_state[pickup_module.LEVEL_KEY],
                    internal_state[multi_task_module.BOX_KEY] if self.multi_task is not None else None)
                penalty = penalty.replace(scale=scale_c)
                if one:
                    internal_state[level_key] = level_c
            if self.multi_task is not None:
                home_spawn = ((internal_state[pickup_module.START_KEY] == pickup_module.SPAWN)
                              & ~internal_state[commands_module.STARTED_BACKWARD_KEY])
                internal_state.update(multi_task_module.update_rates(
                    internal_state, done, internal_state["episode_length"], internal_state[commands_module.PHASE_KEY], home_spawn,
                    self.corridor_spec.averaging_episodes))
            if self.task_mix is not None:
                internal_state.update(task_mix_module.update_rates(
                    self.task_mix, internal_state, done, internal_state["episode_length"], internal_state[commands_module.PHASE_KEY],
                    internal_state[commands_module.STARTED_BACKWARD_KEY], self.corridor_spec.averaging_episodes))
        penalty = curriculum_module.tracking_penalty_reset(penalty, done)
        internal_state.update(penalty.to_internal_state())
        if curriculum_module.PENALTY_WAIT_STEPS_KEY in internal_state:
            internal_state[curriculum_module.PENALTY_WAIT_STEPS_KEY] = jnp.where(done, 0, internal_state[curriculum_module.PENALTY_WAIT_STEPS_KEY])
        if curriculum_module.PENALTY_WALK_STEPS_KEY in internal_state:
            internal_state.update(curriculum_module.walk_penalty_reset(internal_state, done))
        if self.box_task is not None and self.box_task.params.mass_curriculum and not self.is_evaluating:
            level, streak = stairs_box_module.mass_curriculum_update(
                self.box_task.params, internal_state[stairs_box_module.MASS_LEVEL_KEY], internal_state[stairs_box_module.MASS_STREAK_KEY],
                done, truncated, internal_state[commands_module.PHASE_KEY], internal_state[stairs_box_module.STARTED_HOLDING_KEY])
            internal_state[stairs_box_module.MASS_LEVEL_KEY] = level
            internal_state[stairs_box_module.MASS_STREAK_KEY] = streak
        if self.pickup is not None and not self.is_evaluating:
            done_box = done if self.multi_task is None else done & internal_state[multi_task_module.BOX_KEY]
            level_arrivals = {}
            if self.pickup.params.level_counts_reached:
                fail_lookup = pickup_module.level_fail_lookup(self.termination_spec.names,
                                                              tuple(term.is_timeout for term in self.termination_spec.terms))
                cause_l = terminations_module.end_cause(self.termination_spec, per_term, self.num_envs)
                level_arrivals = dict(reached=internal_state[outcome_rules_module.PICK_CLOCK_KEY] > 0,
                                      box_failed=terminated & jnp.asarray(fail_lookup, dtype=bool)[cause_l])
            done_level = done_box
            if self._corridor_replay and self.corridor_spec.replay_moves_none:
                done_level = done_box & ~internal_state[curriculum_module.REPLAY_KEY]
            internal_state.update(self.pickup.level_update(internal_state, done_level, terminated,
                                                           strength_gate=self.corridor_spec.strength_gate, **level_arrivals))
            if self.pickup.params.box_set_mass == "bound":
                cause_b = terminations_module.end_cause(self.termination_spec, per_term, self.num_envs)
                timed_out = terminated & (cause_b == self.termination_spec.names.index(pickup_module.MASS_BOUND_DOWN_TERM) + 1)
                dropped_b = jnp.zeros_like(done)
                for _name in pickup_module.MASS_BOUND_DROP_TERMS:
                    if _name in per_term:
                        dropped_b = dropped_b | per_term[_name]
                internal_state.update(pickup_module.mass_bound_update(self.pickup.params, internal_state, done_level, timed_out, dropped_b))
            dropped_end = per_term["pk_dropped"] if "pk_dropped" in per_term else jnp.zeros_like(done)
            if self.pickup.params.drop_repick:
                dropped_end = internal_state[pickup_module.DROPS_KEY] > 0
            internal_state.update(self.pickup.rate_update(internal_state, done_box, dropped_end))
            if self.pickup.params.squat_curriculum and not self.is_evaluating:
                internal_state.update(pickup_module.squat_curriculum_update(self.pickup.params, internal_state))
            if self.pickup.params.walk_out_boost_ramp and not self.is_evaluating:
                internal_state.update(pickup_module.walk_boost_ramp_update(self.pickup.params, internal_state))
            if self.pickup.params.approach_start_probability > 0.0 and not self.is_evaluating:
                internal_state.update(pickup_module.approach_curriculum_update(self.pickup.params, internal_state))
            if self.pickup.params.setdown_curriculum and not self.is_evaluating:
                internal_state.update(pickup_module.setdown_curriculum_update(self.pickup.params, internal_state))
        if self.box_task is not None and self.box_task.params.adaptive_starts and not self.is_evaluating:
            fails = stairs_box_module.adaptive_update(
                self.box_task.params, jnp.stack([internal_state[key] for key in stairs_box_module.START_FAIL_KEYS]), done, truncated,
                internal_state[commands_module.PHASE_KEY], internal_state[stairs_box_module.START_TYPE_KEY])
            internal_state.update({key: fails[k] for k, key in enumerate(stairs_box_module.START_FAIL_KEYS)})
        if self.box_task is not None and self.box_task.params.helper_fade != "none" and not self.is_evaluating:
            level, streak = stairs_box_module.helper_fade_update(
                self.box_task.params, internal_state[stairs_box_module.HELPER_LEVEL_KEY], internal_state[stairs_box_module.HELPER_STREAK_KEY],
                done, truncated, internal_state[commands_module.PHASE_KEY], internal_state[commands_module.STARTED_BACKWARD_KEY],
                internal_state[stairs_box_module.STARTED_HOLDING_KEY])
            internal_state[stairs_box_module.HELPER_LEVEL_KEY] = level
            internal_state[stairs_box_module.HELPER_STREAK_KEY] = streak

        if self.multi_task is not None and self.multi_task.split_curricula and not self.is_evaluating:
            internal_state.update(multi_task_module.bank_update(internal_state))

        # Reset
        episode_length_ended = internal_state["episode_length"]
        keep = state.replace(mjx_model=mjx_model, data=data, internal_state=internal_state)
        reset_model, reset_data, reset_internal_state = self._reset(mjx_model, data, internal_state, reset_key)
        merged = merge_done(
            done,
            keep.replace(mjx_model=reset_model, data=reset_data, internal_state=reset_internal_state),
            keep,
            self.num_envs,
        )
        mjx_model, data = merged.mjx_model, merged.data
        internal_state = dict(merged.internal_state)
        if self.box_task is not None or self.pickup is not None:
            # The reset writes qpos and qvel only, so non-finite derived fields would stay
            data = _finite(data)
            internal_state = self.finite_state(internal_state)
        internal_state["average_episode_length"] = self.track_average_episode_length(
            internal_state["average_episode_length"], episode_length_ended, done
        )

        # Commands
        root_pos, base_quat = self._root_pose(data)
        phase_before = internal_state[commands_module.PHASE_KEY]
        goal_before = internal_state[commands_module.GOAL_POSITION_KEY][:, :2] if self.outcome_band else None
        if self.arena_spec is not None:
            gates = {}
            if self.pickup is not None:
                pk_view = pickup_module.compute_view(self.pickup, data, internal_state, root_pos, data.qpos[:, self.root_quat_slice],
                                                     internal_state[commands_module.PHASE_KEY])
                picked_before = internal_state[pickup_module.PICKED_KEY]
                internal_state.update(pickup_module.advance(self.pickup, internal_state, pk_view, internal_state["episode_length"],
                                                            stand_still=self._place_stand_still(mjx_model, data),
                                                            **self._mass_bound_pelvis(mjx_model, root_pos)))
                if self.pickup.params.knock_rearm:
                    internal_state.update(pickup_module.knock_rearm_arena(self.pickup.params, internal_state))
                if self.pickup.params.carry_from_pick > 0.0:
                    goal_floor = (arena_task_module.box_ground_height(internal_state) if self.arena_floors
                                  else jnp.zeros_like(internal_state[arena_task_module.BOX_KEY][:, 2]))
                    goal3 = jnp.concatenate([internal_state[arena_task_module.GOAL_KEY], goal_floor[:, None]], axis=-1)
                    internal_state.update(self._pickup_snapshot(data, internal_state, picked_before, goal=goal3,
                                                                heading=internal_state[arena_task_module.BOX_KEY][:, 2]))
                gates = {"pick_gate": internal_state[pickup_module.PICKED_KEY], "place_gate": internal_state[pickup_module.PLACED_KEY],
                         "place_point": internal_state[pickup_module.TARGET_KEY][:, :2]}
                if self.pickup.params.stand_over_target:
                    gates["stand_point"] = pickup_module.stand_point(self.pickup.params, internal_state[pickup_module.TARGET_KEY][:, :2],
                                                                     internal_state[arena_task_module.SPAWN_KEY][:, :2],
                                                                     internal_state[pickup_module.HALF_KEY])
                if self.arena_goal_approach:
                    gates["goal_face"] = internal_state[arena_task_module.BOX_KEY][:, :2]
            stage_before = internal_state[arena_task_module.STAGE_KEY]
            internal_state.update(arena_task_module.step(
                self.arena_spec, internal_state, root_pos, base_quat, self._path_columns(mjx_model, internal_state), **gates))
            if self.narrow is not None and self.narrow.turn_command:
                in_arms_now = self._box_in_arms(internal_state) if (self.pickup is not None or self.carry_box is not None) else jnp.zeros((self.num_envs,), dtype=bool)
                internal_state.update(self.narrow.turn_commands(internal_state, root_pos[:, :2], terminations_module.get_euler_xyz(base_quat)[2],
                                                                in_arms_now, self.arena_spec.heading_gain, self.arena_spec.max_yaw_velocity))
            if self.pickup is not None and self.pickup.params.place_from_home > 0.0:
                internal_state.update(self._arena_home_snapshot(data, internal_state, stage_before))
            command_state = commands_module.from_internal_state(internal_state)
        elif self.velocity is not None:
            commands = velocity_module.resample_commands(self.velocity.command, jax.random.fold_in(leak_key, 7),
                                                         internal_state[commands_module.COMMANDS_KEY])
            if velocity_module.EVAL_COMMAND_KEY in internal_state:
                commands = internal_state[commands_module.COMMANDS_KEY]
            command_state = commands_module.from_internal_state(internal_state).replace(commands=commands, waypoint_commands=commands)
        elif self.box_task is None:
            gates = {}
            if self.pickup is not None:
                pk_view = pickup_module.compute_view(self.pickup, data, internal_state, root_pos, data.qpos[:, self.root_quat_slice],
                                                     internal_state[commands_module.PHASE_KEY], pick_open=self._pick_open(internal_state))
                picked_before = internal_state[pickup_module.PICKED_KEY]
                internal_state.update(pickup_module.advance(self.pickup, internal_state, pk_view, internal_state["episode_length"],
                                                            stand_still=self._place_stand_still(mjx_model, data),
                                                            **self._mass_bound_pelvis(mjx_model, root_pos)))
                if self.pickup.params.carry_from_pick > 0.0:
                    internal_state.update(self._pickup_snapshot(data, internal_state, picked_before))
                if self.pickup.params.setdown_from_lift > 0.0:
                    internal_state.update(self._lift_snapshot(data, internal_state, pk_view))
                if self.pickup.params.pick_from_arrival > 0.0:
                    internal_state.update(self._arrival_snapshot(data, internal_state, pk_view))
                gates = pickup_module.wait_gates(self.pickup.params, internal_state)
            if self.return_still_steps > 0:
                speed = jnp.linalg.norm(data.qvel[:, self.root_lin_vel_slice][:, :2], axis=-1)
                still = (internal_state[commands_module.PHASE_KEY] == 1) & (speed < RETURN_STILL_SPEED)
                internal_state[RETURN_STILL_KEY] = jnp.where(still, internal_state[RETURN_STILL_KEY] + 1, 0)
                still_gate = internal_state[RETURN_STILL_KEY] >= self.return_still_steps
                gates["wait_gate"] = still_gate if "wait_gate" not in gates else gates["wait_gate"] & still_gate
            if self.pickup is not None and self.pickup.params.stand_over_target:
                stand = pickup_module.stand_point(self.pickup.params, internal_state[pickup_module.TARGET_KEY][:, :2],
                                                  jnp.broadcast_to(self.env_origin, (self.num_envs, 3))[:, :2],
                                                  internal_state[pickup_module.HALF_KEY])
                start = commands_module.from_internal_state(internal_state).start_position
                gates["home_point"] = jnp.concatenate([stand, start[:, 2:3]], axis=-1)
            if self.outcome_platform:
                gates["wait_zone"] = self._outcome_wait_zone(mjx_model, root_pos[:, :2])
            command_state = commands_module.step(
                self.command_spec,
                commands_module.from_internal_state(internal_state),
                root_pos,
                base_quat,
                stone_columns=self._path_columns(mjx_model, internal_state),
                path=self._command_path(mjx_model),
                **gates,
            )
        else:
            box_view = self.box_task.view(data, root_pos, base_quat, self.terrain.height_query(mjx_model, self.num_envs))
            command_state, box_state = self.box_task.step(
                self.command_spec, internal_state, box_view, root_pos, base_quat, self.terrain.stone_columns(mjx_model, self.num_envs)
            )
            internal_state.update(box_state)
        internal_state.update(command_state.to_internal_state())
        if self.return_window is not None:
            if self.pickup is not None:
                on_r = (phase_before >= 2) & gates["home_gate"] & gates["place_gate"]
            else:
                on_r = (phase_before == 2) & self._on_start_mat(mjx_model, root_pos[:, :2])
            internal_state.update(return_window_module.count(internal_state, on_r))
        if self.outcome_band:
            internal_state.update(wait_band_module.count_end(internal_state, phase_before, internal_state[commands_module.PHASE_KEY],
                                                             internal_state["episode_length"], goal_before))
        if self.return_pitch_rad:
            ended_now = (phase_before == 1) & (internal_state[commands_module.PHASE_KEY] == 2)
            for camera in self.cameras.values():
                if camera.noise is not None and camera.noise.depth is not None:
                    rotation_key = camera.noise.prefix + "rotation"
                    internal_state[rotation_key] = camera_noise_module.turned_rotation(internal_state[rotation_key], ended_now, self.return_pitch_rad)
        if self.depart_reward:
            internal_state[COUNT_END_STEP_KEY], internal_state[COUNT_END_POS_KEY] = commands_module.departure_count_end(
                internal_state[COUNT_END_STEP_KEY], internal_state[COUNT_END_POS_KEY], phase_before,
                internal_state[commands_module.PHASE_KEY], internal_state["episode_length"], root_pos[:, :2])
        if self.pickup is not None and self.pickup.params.drop_repick and pickup_module.DOWN_KEY in internal_state:
            down = internal_state[pickup_module.DOWN_KEY][:, None]
            for command_key_name in (commands_module.COMMANDS_KEY, commands_module.WAYPOINT_COMMANDS_KEY):
                internal_state[command_key_name] = jnp.where(down, jnp.zeros_like(internal_state[command_key_name]),
                                                             internal_state[command_key_name])
        if self.pickup is not None and self.arena_spec is None and self.pickup.params.place_from_home > 0.0:
            internal_state.update(self._home_snapshot(data, internal_state, phase_before))
        if self.moving_stones is not None and self.moving_stones.redraw_at_turn and self.is_evaluating:
            turned = (internal_state[commands_module.PHASE_KEY] == 2) & (phase_before != 2)
            motion = self.moving_stones.redraw_phases(moving_stones_module.MovingStones.from_internal_state(internal_state),
                                                      jax.random.fold_in(reset_key, 11), turned)
            internal_state.update(motion)
            mjx_model, data = self.moving_stones.place(mjx_model, data, motion)
        internal_state["gait_phase"] = self._gait_phase(internal_state)
        if self.carry_box is not None:
            if task_mix_module.FORWARD_BOX_KEY not in internal_state:
                internal_state[carry_box_module.ATTACHED_KEY] = self.carry_box.advance(internal_state, root_pos, internal_state[commands_module.PHASE_KEY])
            else:
                # Use the phase before this step, because an episode without a waiting time
                # passes the pick-up phase within one step
                internal_state[carry_box_module.ATTACHED_KEY] = self.carry_box.advance(
                    internal_state, root_pos, phase_before, active=internal_state[task_mix_module.FORWARD_BOX_KEY])

        qvel, last_push_step, _ = randomization_module.push(
            self.randomization_spec,
            internal_state[randomization_module.DR_KEY],
            internal_state[randomization_module.EPISODE_INDEX_KEY],
            internal_state["episode_length"],
            data.qvel,
            self.root_lin_vel_slice.start,
            internal_state[randomization_module.PUSH_STEP_KEY],
            is_evaluating=self.is_evaluating,
            gate=self._push_gate(internal_state),
        )
        internal_state[randomization_module.PUSH_STEP_KEY] = last_push_step
        data = data.replace(qvel=qvel)

        # Observations
        observation = self.observe(mjx_model, data, internal_state, observation_key)
        if self.observations_need_own_step:
            internal_state[observations.ODO_PREV_POSE_KEY] = observations.planar_pose_wxyz(data.qpos[:, self.root_pos_slice], data.qpos[:, self.root_quat_slice])
        return merged.replace(
            mjx_model=mjx_model,
            data=data,
            observation=observation,
            actual_next_observation=final_observation,
            reward=reward.total if hold is None else jnp.where(hold, 0.0, reward.total),
            terminated=terminated,
            truncated=truncated,
            info={**self.episode_info(episode_sums), **end_info, **funnel_info, **stay_info, **watchdog_info,
                  **(try_logs_module.info(**try_pre, decided=try_decided, passed=try_passed) if try_pre is not None else {}),
                  **outcome_info},
            episode_store={name: jnp.where(done, 0.0, total) for name, total in episode_sums.items()},
            internal_state=internal_state,
            key=key,
        )

    def _mass_bound_pelvis(self, mjx_model: mjx.Model, root_pos: jax.Array) -> Dict[str, jax.Array]:
        if self.pickup is None or self.pickup.params.box_set_mass != "bound" or self.pickup.params.mass_bound_up != "carry":
            return {}
        ground = self.terrain.height_query(mjx_model, self.num_envs)(root_pos[:, :2])
        return {"pelvis_height": root_pos[:, 2] - ground}

    def _place_stand_still(self, mjx_model: mjx.Model, data: mjx.Data) -> jax.Array | None:
        if self.pickup is None or not self.pickup.params.place_stand_gate:
            return None
        feet = data.xpos[:, jnp.asarray(self.body_indices.feet_height)]
        over = feet[:, :, 2] - self.terrain.height_query(mjx_model, self.num_envs)(feet[:, :, :2])
        return pickup_module.place_stand_still(self.pickup.params, over, data.qvel[:, self.root_lin_vel_slice])

    def _touch_geometry(self, data: mjx.Data, internal_state: Dict[str, Any]) -> Dict[str, Any]:
        start, end = body_touch_module.capsule_segments(self.robot_capsules, data.geom_xpos, data.geom_xmat)
        geometry = {"start": start, "end": end, "footprint": None, "attached": None}
        if self.pickup is not None and self.arena_spec is not None:
            pk = self.pickup
            box_pos = data.qpos[:, pk.box_qpos : pk.box_qpos + 3]
            box_quat = data.qpos[:, pk.box_qpos + 3 : pk.box_qpos + 7]
            geometry["footprint"] = body_touch_module.carried_box_footprint(box_pos, box_quat, internal_state[pickup_module.HALF_KEY])
            geometry["attached"] = self._box_in_arms(internal_state)
        if self.carry_box is not None:
            box_pos, box_quat = self.carry_box.pose(data, internal_state)
            half = self.carry_box.half_size if self.carry_box.size_scale_range is None else self.carry_box.half_sizes(internal_state, self.num_envs)
            geometry["footprint"] = body_touch_module.carried_box_footprint(box_pos, box_quat, half)
            geometry["attached"] = internal_state[carry_box_module.ATTACHED_KEY]
        return geometry

    def _wall_touch(self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any], geometry: Dict[str, Any] | None = None) -> jax.Array:
        geometry = self._touch_geometry(data, internal_state) if geometry is None else geometry
        positions, half_sizes = self.terrain.read_boxes(mjx_model, self.num_envs)
        walls = slice(self.terrain.num_corridor_boxes, self.terrain.num_corridor_boxes + self.terrain.num_walls)
        yaws = arena_module.box_yaw_from_model(mjx_model, self.terrain.wall_ids, self.num_envs)
        touched = body_touch_module.capsules_touch_boxes(geometry["start"], geometry["end"], self.robot_capsules.radii,
                                                         positions[:, walls], half_sizes[:, walls], yaws)
        if geometry["footprint"] is not None:
            box_touch = jnp.any(body_touch_module.footprint_touches_boxes(geometry["footprint"], positions[:, walls], half_sizes[:, walls], yaws), axis=1)
            touched = touched | (geometry["attached"] & box_touch)
        if self.narrow is not None:
            robot, box = self.narrow.header_touch(geometry, internal_state, self.robot_capsules.radii)
            touched = touched | robot | box
        return touched

    def _pillar_touch(self, mjx_model: mjx.Model, data: mjx.Data, internal_state: Dict[str, Any], geometry: Dict[str, Any] | None = None) -> jax.Array:
        geometry = self._touch_geometry(data, internal_state) if geometry is None else geometry
        centre, radius, bottom, top = self.pillars.read(mjx_model, self.num_envs)
        active = internal_state[pillars_module.ACTIVE_KEY]
        touched = pillars_module.capsules_touch_cylinders(geometry["start"], geometry["end"], jnp.asarray(self.robot_capsules.radii),
                                                          centre, radius, bottom, top, active)
        if geometry["footprint"] is not None:
            footprint = geometry["footprint"]
            box_touch = pillars_module.box_touches_cylinders(footprint.centre, footprint.yaw, footprint.half, footprint.z_low,
                                                             footprint.z_high, centre, radius, bottom, top, active)
            touched = touched | (geometry["attached"] & box_touch)
        return touched

    def _box_in_arms(self, internal_state: Dict[str, Any]) -> jax.Array:
        if self.pickup is not None:
            return internal_state[pickup_module.PICKED_KEY] & ~internal_state[pickup_module.PLACED_KEY]
        return internal_state[carry_box_module.ATTACHED_KEY]

    def _wrong_box(self, internal_state: Dict[str, Any], root_pos: jax.Array) -> jax.Array:
        if self.distractors.touch_only:
            return jnp.zeros((self.num_envs,), dtype=bool)
        picked = internal_state[pickup_module.PICKED_KEY] if self.pickup is not None else internal_state[carry_box_module.ATTACHED_KEY]
        return distractors_module.Distractors.wrong_pick(internal_state, root_pos[:, :2], self.distractors.reach, picked,
                                                         internal_state[commands_module.PHASE_KEY])

    def _box_touch(self, internal_state: Dict[str, Any], geometry: Dict[str, Any]) -> jax.Array:
        touched = distractors_module.capsules_touch_boxes(geometry["start"], geometry["end"], self.robot_capsules.radii, internal_state)
        if geometry["footprint"] is not None:
            carried = distractors_module.footprint_touches_distractors(geometry["footprint"], internal_state)
            touched = touched | (geometry["attached"] & carried)
        return touched

    def _told_eval(self, key: jax.Array, layout: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
        """Return the goal of the task command in an evaluation and what this goal points at."""
        mode = self.arena_told_eval or "as_trained"
        if mode not in distractors_module.TOLD_EVAL_MODES:
            raise ValueError(f"arena_told_eval must be one of {distractors_module.TOLD_EVAL_MODES}, got {mode!r}")
        n = self.num_envs
        told_at = jnp.full((n,), distractors_module.TOLD_TARGET, dtype=jnp.int32)
        if mode == "as_trained" or not self.arena_spec.told_polar:
            return {distractors_module.TOLD_AT_KEY: told_at}
        spawn, yaw = internal_state[arena_task_module.SPAWN_KEY][:, :2], internal_state[arena_task_module.SPAWN_KEY][:, 2]
        told = internal_state[arena_task_module.GOAL_TOLD_KEY]
        given = told[:, 0] > 0.5
        if mode == "hidden":
            spec = self.arena_spec
            doors = internal_state[arena_task_module.DOORS_KEY]
            if spec.topology:
                place, _, _, _ = arena_task_module.sample_in_topology(
                    layout, 1, key, spec.goal_margin, doors[:, 1], spec.goal_door_distance,
                    internal_state[arena_task_module.STAIR_ENDS_KEY][:, 1], spec.goal_stair_distance, spec.goal_ledge_margin)
            elif spec.floors:
                place, _ = arena_task_module.sample_on_floors(layout, 1, key, spec.goal_margin, doors[:, 1], spec.goal_door_distance,
                                                              internal_state[arena_task_module.STAIR_ENDS_KEY][:, 1], spec.goal_stair_distance,
                                                              spec.goal_ledge_margin)
            else:
                place = arena_module.sample_in_room(layout, 1, key, spec.goal_margin, avoid=doors[:, 1], avoid_radius=spec.goal_door_distance)
            told = arena_task_module.told_area(spec, jax.random.fold_in(key, 1), place, spawn, yaw, given=given)
            told_at = jnp.where(given, distractors_module.TOLD_NOWHERE, distractors_module.TOLD_TARGET).astype(jnp.int32)
        else:
            active = internal_state[distractors_module.ACTIVE_KEY] & (internal_state[distractors_module.ROOM_KEY] == 1)
            slot = jnp.argmax(active, axis=1)
            has = jnp.any(active, axis=1) & given
            centre = jnp.take_along_axis(internal_state[distractors_module.CENTRE_KEY][..., :2], slot[:, None, None], axis=1)[:, 0]
            fake = arena_task_module.told_area(self.arena_spec, jax.random.fold_in(key, 2), centre, spawn, yaw, given=given)
            told = jnp.where(has[:, None], fake, told)
            told_at = jnp.where(has, slot, distractors_module.TOLD_TARGET).astype(jnp.int32)
        return {arena_task_module.GOAL_TOLD_KEY: told, distractors_module.TOLD_AT_KEY: told_at}

    def _gait_phase(self, internal_state: Dict[str, Any]) -> jax.Array:
        return commands_module.gait_phase(
            self.gait_spec,
            internal_state["episode_length"],
            internal_state["phase_dt"],
            internal_state["phase_offset"],
            internal_state[commands_module.COMMANDS_KEY],
            force_run=self._gait_force_run(internal_state[commands_module.PHASE_KEY]),
        )

    def _gait_force_run(self, phase: jax.Array) -> jax.Array | None:
        if self.pickup is None or not self.pickup.params.gait_runs_before_pick:
            return None
        return phase == 0


def _blindfold_log(env: Any, internal_state: Dict[str, Any]) -> Dict[str, jax.Array]:
    from forget_me_not.environments.jax import blindfold as blindfold_module

    return blindfold_module.log_terms(env.config.observation, internal_state)
