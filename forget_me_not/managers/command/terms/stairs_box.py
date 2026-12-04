from __future__ import annotations

import dataclasses
import math
from typing import Any

import mujoco

from holosoma.config_types.command import CommandTermCfg
from forget_me_not.managers.command.terms.goal_locomotion import GoalLocomotionCommand
from holosoma.utils.rotations import get_euler_xyz, quat_mul, wrap_to_pi
from holosoma.utils.safe_torch_import import torch

# Task phases, then the stages of the carry phase
APPROACH, LIFT, CARRY, DONE = 0, 1, 2, 3
WALK_BACK, TURN, WALK_FORWARD, PLACE = 0, 1, 2, 3
SAME_SURFACE = 1e-2  # m, closer heights are one surface


@dataclasses.dataclass
class BoxView:
    """Box state at one step, world frame unless the name says otherwise, xyzw quaternions."""

    box_pos: torch.Tensor
    box_quat: torch.Tensor
    box_lin_vel: torch.Tensor
    box_ang_vel: torch.Tensor
    half: torch.Tensor  # [3] the box's half extents
    rel: torch.Tensor  # [N, 3] box centre, pelvis yaw frame
    axes_rel: torch.Tensor  # [N, 6] box x and z axes, same frame
    vel_rel: torch.Tensor  # [N, 6] linear and angular velocity, same frame
    bottom: torch.Tensor  # [N] height of the lowest corner
    up: torch.Tensor  # [N] cos of the tilt
    support: torch.Tensor  # [N] terrain height under the box
    palm_local: torch.Tensor  # [N, 2, 3] palm centres, box frame
    yaw: torch.Tensor  # [N] pelvis yaw in [-pi, pi)
    pad_depth: torch.Tensor | None = None


def box_axes(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the x axis, the z axis and the world z row of the rotation of an xyzw quaternion."""
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    axis_x = torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], dim=-1)
    axis_z = torch.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], dim=-1)
    z_row = torch.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], dim=-1)
    return axis_x, axis_z, z_row


def quat_rotate_xyzw(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    xyz, w = quat[..., :3], quat[..., 3:4]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec + w * t + torch.cross(xyz, t, dim=-1)


def quat_rotate_inverse_xyzw(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    xyz, w = quat[..., :3], quat[..., 3:4]
    t = 2.0 * torch.cross(xyz, vec, dim=-1)
    return vec - w * t + torch.cross(xyz, t, dim=-1)


def yaw_of(quat: torch.Tensor) -> torch.Tensor:
    _, _, yaw = get_euler_xyz(quat, w_last=True)
    return wrap_to_pi(yaw)


def yaw_frame(vec: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([cos_yaw * vec[:, 0] + sin_yaw * vec[:, 1], -sin_yaw * vec[:, 0] + cos_yaw * vec[:, 1], vec[:, 2]], dim=-1)


PAD_CORNER_SIGNS = [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)]


def pad_depth(
    box_pos: torch.Tensor,
    box_quat: torch.Tensor,
    wrist_pos: torch.Tensor,
    wrist_quat: torch.Tensor,
    half: torch.Tensor,
    palm_offsets: torch.Tensor,
    pad_half: torch.Tensor,
) -> torch.Tensor:
    """Return the depth of each palm pad in the box's side slab in m, below 0 for a gap. [N, 2]."""
    num = wrist_pos.shape[0]
    signs = torch.tensor(PAD_CORNER_SIGNS, dtype=wrist_pos.dtype, device=wrist_pos.device)
    corners = palm_offsets[:, None, :] + signs[None, :, :] * pad_half[None, None, :]  # [2, 8, 3] in the wrist frames
    corners = corners[None].expand(num, 2, 8, 3)
    world = wrist_pos[:, :, None, :] + quat_rotate_xyzw(wrist_quat[:, :, None, :].expand(num, 2, 8, 4), corners)
    local = quat_rotate_inverse_xyzw(box_quat[:, None, None, :].expand(num, 2, 8, 4), world - box_pos[:, None, None, :])
    side = torch.tensor([1.0, -1.0], dtype=local.dtype, device=local.device)
    over = (local[..., 0].abs() <= half[0]) & (local[..., 2].abs() <= half[2]) & (local[..., 1] * side[None, :, None] > 0.0)
    depth = half[1] - local[..., 1].abs()
    return torch.where(over, depth, torch.full_like(depth, -1.0)).max(dim=-1).values


def compute_box_view(
    box_state: torch.Tensor,
    root_state: torch.Tensor,
    wrist_pos: torch.Tensor,
    wrist_quat: torch.Tensor,
    half: torch.Tensor,
    palm_offsets: torch.Tensor,
    support: torch.Tensor,
    pad_half: torch.Tensor | None = None,
) -> BoxView:
    """Build the box view. box_state, root_state: [N, 13] position, xyzw quaternion, velocities.
    wrist_pos, wrist_quat: [N, 2, 3 or 4] left then right. palm_offsets: [2, 3]. support: [N]."""
    box_pos, box_quat, lin_vel, ang_vel = box_state[:, 0:3], box_state[:, 3:7], box_state[:, 7:10], box_state[:, 10:13]
    yaw = yaw_of(root_state[:, 3:7])
    rel = yaw_frame(box_pos - root_state[:, :3], yaw)
    axis_x, axis_z, z_row = box_axes(box_quat)
    axes_rel = torch.cat([yaw_frame(axis_x, yaw), yaw_frame(axis_z, yaw)], dim=-1)
    vel_rel = torch.cat([yaw_frame(lin_vel, yaw), yaw_frame(ang_vel, yaw)], dim=-1)
    bottom = box_pos[:, 2] - (z_row[:, 0].abs() * half[0] + z_row[:, 1].abs() * half[1] + z_row[:, 2].abs() * half[2])
    offsets = palm_offsets[None].expand(wrist_pos.shape[0], 2, 3)
    palm_pos = wrist_pos + quat_rotate_xyzw(wrist_quat, offsets)
    palm_local = quat_rotate_inverse_xyzw(box_quat[:, None, :].expand(-1, 2, 4), palm_pos - box_pos[:, None, :])
    pads = None if pad_half is None else pad_depth(box_pos, box_quat, wrist_pos, wrist_quat, half, palm_offsets, pad_half)
    return BoxView(box_pos, box_quat, lin_vel, ang_vel, half, rel, axes_rel, vel_rel, bottom, z_row[:, 2], support, palm_local, yaw, pads)


def palm_clearance(view: BoxView) -> torch.Tensor:
    outside = (view.palm_local.abs() - view.half[None, None, :]).clamp(min=0.0)
    return torch.sqrt((outside * outside).sum(dim=-1))


def grasp_targets(half: torch.Tensor, grasp_x: float, palm_thickness: float) -> torch.Tensor:
    """Return the target palm centres on the side faces, box frame, left then right. [2, 3]."""
    y = half[1] + palm_thickness
    zero = torch.zeros_like(y)
    return torch.stack([torch.stack([zero + grasp_x, y, zero]), torch.stack([zero + grasp_x, -y, zero])])


class BoxViewSource:
    def __init__(self, env: Any):
        simulator = env.simulator
        grasp = simulator.simulator_config.grasp_contacts
        if grasp is None:
            raise ValueError("the box terms need simulator.config.grasp_contacts (the box and its contacts)")
        self.object = grasp.object
        root_body = simulator.scene_manager.rigid_object_root_bodies[self.object]
        model = simulator.root_model
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body)
        self.body_id = int(body_id)
        self.mass = float(model.body_mass[body_id])
        self.gravity = float(-model.opt.gravity[2])
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body_id]
        if len(geoms) != 1 or model.geom_type[geoms[0]] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError(f"the carried object '{self.object}' must be exactly one box geom; body '{root_body}' has {geoms}")
        self.half = torch.tensor(model.geom_size[geoms[0]], dtype=torch.float32, device=env.device)
        self.wrists = [simulator.find_rigid_body_indice(f"{side}_{grasp.palm_body}") for side in ("left", "right")]
        self.palm_offsets = palm_offsets(grasp).to(env.device)
        self.pad_half = torch.tensor([float(v) for v in grasp.palm_half_size], dtype=torch.float32, device=env.device) if getattr(grasp, "pad_depth", False) else None
        self.all_env_ids = torch.arange(env.num_envs, device=env.device)


def palm_offsets(grasp_cfg: Any) -> torch.Tensor:
    """Return the left and right palm centres in their wrist frames, y mirrored. Shape [2, 3]."""
    x, y, z = (float(v) for v in grasp_cfg.palm_offset)
    return torch.tensor([[x, -y, z], [x, y, z]], dtype=torch.float32)


def box_view_source(env: Any) -> BoxViewSource:
    source = getattr(env, "_box_view_source", None)
    if source is None:
        source = BoxViewSource(env)
        env._box_view_source = source
    return source


FOOTPRINT_GRID = tuple((sx, sy, -1.0) for sx in (-1.0, 0.0, 1.0) for sy in (-1.0, 0.0, 1.0))  # [9, 3] in half extents


def footprint_xy(box_pos: torch.Tensor, box_quat: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    local = torch.as_tensor(FOOTPRINT_GRID, dtype=box_pos.dtype, device=box_pos.device) * half[None, :]
    world = box_pos[:, None, :] + quat_rotate_xyzw(box_quat[:, None, :].expand(-1, local.shape[0], -1), local[None].expand(box_pos.shape[0], -1, -1))
    return world[..., :2]


def box_view(env: Any) -> BoxView:
    source = box_view_source(env)
    simulator = env.simulator
    box_state = simulator.get_actor_states([source.object], source.all_env_ids)
    terrain = env.terrain_manager.get_state("locomotion_terrain")
    command = env.command_manager.get_state("locomotion_command")
    if getattr(getattr(command, "params", None), "support_footprint", False):
        support = terrain.query_terrain_heights(footprint_xy(box_state[:, 0:3], box_state[:, 3:7], source.half)).max(dim=1).values
    else:
        support = terrain.query_terrain_heights(box_state[:, None, :2])[:, 0]
    return compute_box_view(
        box_state,
        simulator.robot_root_states,
        simulator._rigid_body_pos[:, source.wrists],
        simulator._rigid_body_rot[:, source.wrists],
        source.half,
        source.palm_offsets,
        support,
        source.pad_half,
    )


@dataclasses.dataclass(frozen=True)
class BoxTaskParams:
    # Lengths in m, speeds in m/s, angles in rad, durations in time steps

    lift_height: float = 0.03
    hold_tolerance: float = 0.15
    lift_steps: int = 5
    turn_tolerance: float = 0.3
    place_height_tolerance: float = 0.015
    place_speed: float = 0.1
    place_tilt: float = 0.26
    place_footprint: float = 0.10
    release_distance: float = 0.03
    place_steps: int = 10
    hold_start_probability: float = 0.0
    hold_start_lift: float = 0.035
    hold_start_assist_steps: int = 0
    assist_stiffness: float = 100.0
    assist_damping: float = 20.0
    assist_reach: float = 0.25
    lift_standoff: float = 0.0
    start_drop: float = 0.0
    start_default_pose: bool = False
    training_stage: int = 0  # 0 all, 1 reach, 2 lift, 3 turn, 4 down
    starts_in_eval: bool = False
    lift_start_back: float = 0.0
    lift_assist_fraction: float = 0.0  # share of the box weight, 0 = off
    lift_assist_steps: int = 0
    lift_assist_press: float = 0.0001
    hold_start_rising: bool = False
    rise_height: float = 0.05
    rise_steps: int = 50
    rise_hold_steps: int = 50
    rise_fade_steps: int = 100
    rise_stiffness: float = 300.0
    rise_damping: float = 35.0
    rise_rot_stiffness: float = 100.0
    rise_rot_damping: float = 20.0
    mass_curriculum: bool = False
    mass_min: float = 0.25
    mass_max: float = 1.0
    mass_degree: float = 0.002
    mass_eval_level: float = 1.0
    stage_curriculum: bool = False  # count a finished stage as success
    hold_start_at_turn: float = 0.0  # share of hold starts at the turn point
    hold_start_turned: bool = False
    helper_fade: str = "none"  # none, episodes, lift_rate
    helper_fade_episodes: int = 500
    helper_fade_degree: float = 0.005
    helper_eval_level: float = 1.0
    adaptive_starts: bool = False
    adaptive_floor: float = 0.1
    adaptive_averaging: int = 8000
    support_footprint: bool = False
    stage_curriculum_starts: str = "spawn"  # spawn, all

    @classmethod
    def from_params(cls, params: dict) -> BoxTaskParams:
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{name: type(getattr(cls, name))(value) for name, value in params.items() if name in fields})


def advance(
    params: BoxTaskParams,
    carry: torch.Tensor,
    view: BoxView,
    phase: torch.Tensor,
    stage: torch.Tensor,
    hold_steps: torch.Tensor,
    place_steps: torch.Tensor,
    arrived: torch.Tensor,
    lift_box: torch.Tensor,
    place_box: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run one step of the phase machine and return the new counters and the transition masks."""
    half_z = view.half[2]
    in_carry_pose = torch.linalg.vector_norm(view.rel - carry[None, :], dim=1) <= params.hold_tolerance
    lifted = (phase == LIFT) & (view.bottom - (lift_box[:, 2] - half_z) >= params.lift_height) & in_carry_pose
    hold_steps = torch.where(lifted, hold_steps + 1, torch.zeros_like(hold_steps))
    placing = (phase == CARRY) & (stage == PLACE)
    resting = (
        ((view.box_pos[:, :2] - place_box[:, :2]).abs().max(dim=1).values <= params.place_footprint)
        & ((view.bottom - (place_box[:, 2] - half_z)).abs() <= params.place_height_tolerance)
        & (torch.linalg.vector_norm(view.box_lin_vel, dim=1) <= params.place_speed)
        & (view.up >= math.cos(params.place_tilt))
    )
    released = (palm_clearance(view) >= params.release_distance).all(dim=1)
    place_steps = torch.where(placing & resting & released, place_steps + 1, torch.zeros_like(place_steps))
    facing = wrap_to_pi(torch.full_like(view.yaw, math.pi) - view.yaw).abs() <= params.turn_tolerance
    picked = (phase == LIFT) & (hold_steps >= params.lift_steps)
    # The reach stage stays in the lift phase
    if params.training_stage == 1:
        picked = torch.zeros_like(picked)
    out = {
        "hold_steps": hold_steps,
        "place_steps": place_steps,
        "at_box": (phase == APPROACH) & arrived,
        "picked": picked,
        "to_turn": (phase == CARRY) & (stage == WALK_BACK) & arrived,
        "turned": (phase == CARRY) & (stage == TURN) & facing,
        "to_place": (phase == CARRY) & (stage == WALK_FORWARD) & arrived,
        "done": placing & (place_steps >= params.place_steps),
    }
    if params.training_stage == 2:
        # The lift stage holds the box in place
        for key in ("to_turn", "turned", "to_place", "done"):
            out[key] = torch.zeros_like(out[key])
    return out


def uses_stage_latch(params: BoxTaskParams) -> bool:
    return bool(params.stage_curriculum) or params.training_stage in (3, 4)


def stage_complete(params: BoxTaskParams, out: dict[str, torch.Tensor], turn_at_bottom: bool = True) -> torch.Tensor:
    if params.training_stage == 2:
        return out["picked"]
    if params.training_stage == 3:
        return out["turned"]
    if params.training_stage == 4:
        return out["to_turn"] if turn_at_bottom else out["to_place"]
    if params.training_stage == 0:
        return out["done"]
    return torch.zeros_like(out["picked"])


def end_transitions(params: BoxTaskParams, out: dict[str, torch.Tensor], turn_at_bottom: bool = True) -> dict[str, torch.Tensor]:
    """Return the transitions with those past the end of the training stage switched off."""
    if params.training_stage == 3:
        off = ("to_place", "done")
    elif params.training_stage == 4:
        off = ("to_turn", "turned", "to_place", "done") if turn_at_bottom else ("to_place", "done")
    else:
        return out
    return {key: (torch.zeros_like(value) if key in off else value) for key, value in out.items()}


def hold_start_places(draw: torch.Tensor, hold_start: torch.Tensor, at_turn_share: float) -> torch.Tensor:
    return hold_start & (draw < at_turn_share)


def carry_box_position(root_pos: torch.Tensor, yaw: torch.Tensor, carry: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(yaw), torch.sin(yaw)
    offset = torch.stack([c * carry[0] - s * carry[1], s * carry[0] + c * carry[1], torch.full_like(yaw, float(carry[2]))], dim=-1)
    return root_pos + offset


def curriculum_phase(phase: torch.Tensor, stage_done: torch.Tensor, time_out: torch.Tensor) -> torch.Tensor:
    """Return the phase for the curriculum, done only for a complete stage at the time-out."""
    return torch.where(stage_done & time_out, torch.full_like(phase, DONE), phase.clamp(max=CARRY))


def curriculum_excluded(params: BoxTaskParams, started_backward: torch.Tensor) -> torch.Tensor:
    if params.stage_curriculum and params.stage_curriculum_starts == "all":
        return torch.zeros_like(started_backward)
    if params.stage_curriculum_starts not in ("spawn", "all"):
        raise ValueError(f"stage_curriculum_starts must be 'spawn' or 'all', got {params.stage_curriculum_starts!r}")
    return started_backward


def lift_assist(params: BoxTaskParams, mass: float, gravity: float, view: BoxView, phase: torch.Tensor, started_at_box: torch.Tensor,
                episode_length: torch.Tensor) -> torch.Tensor:
    if params.lift_assist_steps <= 0 or params.lift_assist_fraction <= 0.0 or view.pad_depth is None:
        return torch.zeros_like(view.box_pos)
    fade = (1.0 - episode_length.to(view.bottom.dtype) / float(params.lift_assist_steps)).clamp(min=0.0)
    pressing = (view.pad_depth >= params.lift_assist_press).all(dim=1)
    active = (started_at_box & ((phase == LIFT) | (phase == CARRY)) & pressing).to(view.bottom.dtype) * fade
    up = torch.stack([torch.zeros_like(fade), torch.zeros_like(fade), torch.full_like(fade, gravity * params.lift_assist_fraction)], dim=-1)
    return mass * up * active[:, None]


def rise_assist(params: BoxTaskParams, mass: float, gravity: float, view: BoxView, lift_box: torch.Tensor, phase: torch.Tensor,
                started_holding: torch.Tensor, episode_length: torch.Tensor) -> torch.Tensor:
    """Return the helper force and torque on the box of a rising start, world frame. [N, 6]."""
    t = episode_length.to(view.bottom.dtype)
    rise = (t / float(max(params.rise_steps, 1))).clamp(0.0, 1.0) * params.rise_height
    fade = (1.0 - (t - float(params.rise_steps + params.rise_hold_steps)) / float(max(params.rise_fade_steps, 1))).clamp(0.0, 1.0)
    reference = lift_box + torch.stack([torch.zeros_like(rise), torch.zeros_like(rise), rise], dim=-1)
    error = reference - view.box_pos
    near = torch.linalg.vector_norm(error, dim=1) <= params.assist_reach
    active = (started_holding & ((phase == LIFT) | (phase == CARRY)) & near).to(view.bottom.dtype) * fade
    weight = torch.stack([torch.zeros_like(fade), torch.zeros_like(fade), torch.full_like(fade, gravity)], dim=-1)
    force = mass * (weight + params.rise_stiffness * error - params.rise_damping * view.box_lin_vel)
    # Keep the box level with a rotational PD
    sign = torch.where(view.box_quat[:, 3:4] < 0.0, -1.0, 1.0)
    rotation = 2.0 * sign * view.box_quat[:, 0:3]
    half2 = view.half * view.half
    inertia = mass / 3.0 * torch.stack([half2[1] + half2[2], half2[0] + half2[2], half2[0] + half2[1]])
    torque = inertia[None, :] * (-params.rise_rot_stiffness * rotation - params.rise_rot_damping * view.box_ang_vel)
    return torch.cat([force, torque], dim=-1) * active[:, None]


def assist_force(params: BoxTaskParams, mass: float, gravity: float, view: BoxView, root_state: torch.Tensor, carry: torch.Tensor,
                 phase: torch.Tensor, started_holding: torch.Tensor, episode_length: torch.Tensor,
                 started_at_box: torch.Tensor | None = None) -> torch.Tensor:
    """Return the world helper force on the box for the next physics step. Shape [N, 3]."""
    extra = torch.zeros_like(view.box_pos) if started_at_box is None else lift_assist(params, mass, gravity, view, phase, started_at_box, episode_length)
    if params.hold_start_assist_steps <= 0 or params.hold_start_rising:
        return extra
    fade = (1.0 - episode_length.to(view.bottom.dtype) / float(params.hold_start_assist_steps)).clamp(min=0.0)
    error_rel = carry[None, :] - view.rel  # pelvis yaw frame
    cos_yaw, sin_yaw = torch.cos(view.yaw), torch.sin(view.yaw)
    error = torch.stack([cos_yaw * error_rel[:, 0] - sin_yaw * error_rel[:, 1], sin_yaw * error_rel[:, 0] + cos_yaw * error_rel[:, 1], error_rel[:, 2]], dim=-1)
    velocity = view.box_lin_vel - root_state[:, 7:10]
    pull = params.assist_stiffness * error - params.assist_damping * velocity
    lift = torch.stack([torch.zeros_like(fade), torch.zeros_like(fade), torch.full_like(fade, gravity)], dim=-1)
    near = torch.linalg.vector_norm(error_rel, dim=1) <= params.assist_reach
    active = (started_holding & (phase == CARRY) & near).to(view.bottom.dtype) * fade
    return mass * (lift + pull) * active[:, None] + extra


def count_stage_steps(stage_steps: torch.Tensor, old_phase: torch.Tensor, old_stage: torch.Tensor, phase: torch.Tensor, stage: torch.Tensor) -> torch.Tensor:
    changed = (phase != old_phase) | (stage != old_stage)
    return torch.where(changed, torch.zeros_like(stage_steps), stage_steps + 1)


def transition(out: dict[str, torch.Tensor], phase: torch.Tensor, stage: torch.Tensor, heading: torch.Tensor, goal: torch.Tensor,
               turn_points: torch.Tensor, place_points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return phase, stage, heading and goal after the transitions of advance."""
    phase = torch.where(out["at_box"], torch.full_like(phase, LIFT), phase)
    phase = torch.where(out["picked"], torch.full_like(phase, CARRY), phase)
    stage = torch.where(out["picked"], torch.full_like(stage, WALK_BACK), stage)
    goal = torch.where(out["picked"][:, None], turn_points, goal)
    stage = torch.where(out["to_turn"], torch.full_like(stage, TURN), stage)
    heading = torch.where(out["to_turn"], torch.full_like(heading, math.pi), heading)
    stage = torch.where(out["turned"], torch.full_like(stage, WALK_FORWARD), stage)
    goal = torch.where(out["turned"][:, None], place_points, goal)
    stage = torch.where(out["to_place"], torch.full_like(stage, PLACE), stage)
    phase = torch.where(out["done"], torch.full_like(phase, DONE), phase)
    return phase, stage, heading, goal


class StairsBoxCommand(GoalLocomotionCommand):
    """Command of the staircase box task: approach, lift, walk back, turn, walk forward, place."""

    def __init__(self, cfg: CommandTermCfg, env: Any):
        super().__init__(cfg, env)
        terrain_cfg = self.env.terrain_manager.cfg.terrain_term
        device = self.env.device
        num_envs = self.env.num_envs
        self.params = BoxTaskParams.from_params(dict(self.cfg.params))
        self.stage = torch.zeros((num_envs,), dtype=torch.long, device=device)
        self.hold_steps = torch.zeros((num_envs,), dtype=torch.long, device=device)
        self.place_steps = torch.zeros((num_envs,), dtype=torch.long, device=device)
        self.stage_steps = torch.zeros((num_envs,), dtype=torch.long, device=device)
        self.started_holding = torch.zeros((num_envs,), dtype=torch.bool, device=device)
        self.stage_done = torch.zeros((num_envs,), dtype=torch.bool, device=device)
        self.lift_points = torch.zeros((num_envs, 3), device=device)
        self.turn_points = torch.zeros((num_envs, 3), device=device)
        self.place_points = torch.zeros((num_envs, 3), device=device)
        self.lift_box = torch.zeros((num_envs, 3), device=device)
        self.place_box = torch.zeros((num_envs, 3), device=device)
        self.carry = torch.tensor([float(v) for v in terrain_cfg.box_carry_offset], device=device)
        self.turn = str(terrain_cfg.box_turn)
        self.lift_start_probability = float(terrain_cfg.box_lift_start_probability)

    def reset(self, env_ids: torch.Tensor | None) -> None:
        if env_ids is None:
            env_ids = self.all_env_ids
        if env_ids.numel() == 0:
            return
        source = box_view_source(self.env)
        points = self.terrain_state.task_points(env_ids)
        start = self.terrain_state.env_origins[env_ids]
        lift_box, place_box, lift_points, place_points, turn_points = task_geometry(points, start, source.half[2], self.carry, self.turn, self.params.lift_standoff)
        self.lift_box[env_ids] = lift_box
        self.place_box[env_ids] = place_box
        self.lift_points[env_ids] = lift_points
        self.place_points[env_ids] = place_points
        self.turn_points[env_ids] = turn_points
        self.start_positions[env_ids] = start
        self.goal_positions[env_ids] = lift_points
        self.corridor_heading[env_ids] = 0.0  # +x until the turn
        self.phase[env_ids] = APPROACH
        self.stage[env_ids] = WALK_BACK
        self.wait_steps[env_ids] = 0
        self.hold_steps[env_ids] = 0
        self.place_steps[env_ids] = 0
        self.stage_steps[env_ids] = 0
        self.started_backward[env_ids] = False
        self.started_holding[env_ids] = False
        self.stage_done[env_ids] = False
        box = lift_box.clone()
        starts = not self.env.is_evaluating or self.params.starts_in_eval
        if starts and (self.lift_start_probability > 0.0 or self.params.hold_start_probability > 0.0):
            # Lift and hold starts begin at the lift point
            draw = torch.rand((env_ids.numel(),), device=self.env.device)
            if self.params.helper_fade != "none":
                lift_start, hold_start = start_draws(draw, *faded_start_probabilities(self.params, self.lift_start_probability, self.params.helper_eval_level))
            else:
                lift_start, hold_start = start_draws(draw, self.lift_start_probability, self.params.hold_start_probability)
            back = None
            if self.params.lift_start_back > 0.0:
                back = lift_start_back(torch.rand((env_ids.numel(),), device=self.env.device), lift_start, self.params.lift_start_back)
            moved_mask = lift_start | hold_start
            moved = env_ids[moved_mask]
            if moved.numel() > 0:
                self.started_backward[moved] = True
                delta = self.lift_points[moved] - self.start_positions[moved]
                if self.params.start_drop != 0.0:
                    delta[:, 2] = delta[:, 2] - self.params.start_drop
                if back is not None:
                    delta[:, 0] = delta[:, 0] - back[moved_mask]
                self.env.simulator.robot_root_states[moved, :3] += delta
                self.phase[moved] = LIFT
                if self.params.start_default_pose:
                    self.env.simulator.dof_pos[moved] = self.env.default_dof_pos[moved]
                    self.env.simulator.dof_vel[moved] = 0.0
            holding = env_ids[hold_start]
            if holding.numel() > 0:
                self.started_holding[holding] = True
                if not self.params.hold_start_rising:
                    self.phase[holding] = CARRY
                    self.stage[holding] = WALK_BACK
                    self.goal_positions[holding] = self.turn_points[holding]
                arms = self._arm_dof_indices()
                self.env.simulator.dof_pos[holding[:, None], arms[None, :]] = self.env.default_dof_pos[holding[:, None], arms[None, :]]
                self.env.simulator.dof_vel[holding[:, None], arms[None, :]] = 0.0
                if not self.params.hold_start_rising:
                    box[hold_start, 2] = box[hold_start, 2] + self.params.hold_start_lift
            if self.params.hold_start_at_turn > 0.0:
                at_turn = hold_start_places(torch.rand((env_ids.numel(),), device=self.env.device), hold_start, self.params.hold_start_at_turn)
                turning = env_ids[at_turn]
                if turning.numel() > 0:
                    root = self.env.simulator.robot_root_states
                    root[turning, :3] += self.turn_points[turning] - self.lift_points[turning]
                    if self.params.hold_start_turned:
                        flip = torch.tensor([0.0, 0.0, 1.0, 0.0], device=self.env.device).expand(turning.numel(), 4)
                        root[turning, 3:7] = quat_mul(flip, root[turning, 3:7], w_last=True)
                        root[turning, 7:9] = -root[turning, 7:9]
                        root[turning, 10:12] = -root[turning, 10:12]
                        self.stage[turning] = WALK_FORWARD
                        self.corridor_heading[turning] = math.pi
                        self.goal_positions[turning] = self.place_points[turning]
                    box[at_turn] = carry_box_position(root[turning, :3], yaw_of(root[turning, 3:7]), self.carry)
        states = torch.zeros((env_ids.numel(), 13), device=self.env.device)
        states[:, 0:3] = box
        states[:, 6] = 1.0  # identity, xyzw
        self.env.simulator.set_actor_states([source.object], env_ids, states)
        self._update_commands(env_ids)

    def _arm_dof_indices(self) -> torch.Tensor:
        indices = getattr(self, "_arm_dofs", None)
        if indices is None:
            indices = torch.tensor(arm_dof_indices(self.env.robot_config), dtype=torch.long, device=self.env.device)
            self._arm_dofs = indices
        return indices

    def step(self) -> None:
        view = box_view(self.env)
        root = self.env.simulator.robot_root_states
        arrived = torch.linalg.vector_norm(self.goal_positions[:, :2] - root[:, :2], dim=1) <= self.cfg.params["goal_tolerance"]
        out = advance(self.params, self.carry, view, self.phase, self.stage, self.hold_steps, self.place_steps, arrived, self.lift_box, self.place_box)
        self.hold_steps.copy_(out["hold_steps"])
        self.place_steps.copy_(out["place_steps"])
        if uses_stage_latch(self.params):
            self.stage_done |= stage_complete(self.params, out, self.turn == "bottom")
            out = end_transitions(self.params, out, self.turn == "bottom")
        phase, stage, heading, goal = transition(out, self.phase, self.stage, self.corridor_heading, self.goal_positions, self.turn_points, self.place_points)
        self.stage_steps.copy_(count_stage_steps(self.stage_steps, self.phase, self.stage, phase, stage))
        self.phase.copy_(phase)
        self.stage.copy_(stage)
        self.corridor_heading.copy_(heading)
        self.goal_positions.copy_(goal)
        self._update_commands(None)
        self.env.log_dict.update(phase_log(self.phase, self.stage, self.started_holding, self.stage_done if uses_stage_latch(self.params) else None))
        if self.params.hold_start_assist_steps > 0 or (self.params.lift_assist_steps > 0 and self.params.lift_assist_fraction > 0.0) or self.params.hold_start_rising:
            source = box_view_source(self.env)
            view = box_view(self.env)
            force = assist_force(self.params, source.mass, source.gravity, view, self.env.simulator.robot_root_states, self.carry,
                                 self.phase, self.started_holding, self.env.episode_length_buf, self.started_backward & ~self.started_holding)
            forces = self.env.simulator.applied_forces
            forces[:, source.body_id, :] = 0.0
            forces[:, source.body_id, 0:3] = force
            if self.params.hold_start_rising:
                forces[:, source.body_id, :] += rise_assist(self.params, source.mass, source.gravity, view, self.lift_box, self.phase,
                                                            self.started_holding, self.env.episode_length_buf)

    def curriculum_phase(self, time_out: torch.Tensor) -> torch.Tensor:
        return curriculum_phase(self.phase, self.stage_done, time_out) if self.params.stage_curriculum else self.phase

    def curriculum_excluded(self) -> torch.Tensor:
        return curriculum_excluded(self.params, self.started_backward)

    def _update_commands(self, env_ids: torch.Tensor | None) -> None:
        super()._update_commands(env_ids)
        ids = self.all_env_ids if env_ids is None else env_ids
        yaw = yaw_of(self.env.simulator.robot_root_states[ids, 3:7])
        for buffer in (self.commands, self.waypoint_commands):
            if buffer is None:
                continue
            buffer[ids] = mask_commands(buffer[ids], self.phase[ids], self.stage[ids], self.corridor_heading[ids], yaw,
                                        float(self.cfg.params["heading_gain"]), float(self.cfg.params["max_yaw_velocity"]),
                                        self.params.training_stage == 2,
                                        self.stage_done[ids] if self.params.training_stage in (3, 4) else None)


def task_geometry(points: dict, start: torch.Tensor, half_z: torch.Tensor, carry: torch.Tensor, turn: str, standoff: float = 0.0):
    """Return the box centres on both pedestals and the lift, place and turn points, [N, 3] each."""
    lift_box = points["lift_box"] + torch.stack([torch.zeros_like(half_z), torch.zeros_like(half_z), half_z])
    place_box = points["place_box"] + torch.stack([torch.zeros_like(half_z), torch.zeros_like(half_z), half_z])
    lift_x = lift_box[:, 0] - carry[0]
    if standoff != 0.0:
        lift_x = lift_x - standoff
    lift_points = torch.stack([lift_x, lift_box[:, 1] - carry[1], points["landing_nosing"][:, 2]], dim=-1)
    place_points = torch.stack([place_box[:, 0] + carry[0], place_box[:, 1] + carry[1], start[:, 2]], dim=-1)
    turn_points = start if turn == "bottom" else points["top_turn"]
    return lift_box, place_box, lift_points, place_points, turn_points


def start_draws(draw: torch.Tensor, lift_probability: float, hold_probability: float) -> tuple[torch.Tensor, torch.Tensor]:
    lift_start = draw < lift_probability
    hold_start = (draw >= lift_probability) & (draw < lift_probability + hold_probability)
    return lift_start, hold_start


def faded_start_probabilities(params: BoxTaskParams, lift_probability: float, level):
    hold = params.hold_start_probability
    return lift_probability + hold * level, hold * (1.0 - level)


def lift_start_back(draw: torch.Tensor, lift_start: torch.Tensor, back: float) -> torch.Tensor:
    return torch.where(lift_start, draw * back, torch.zeros_like(draw))


def arm_dof_indices(robot_config: Any) -> list[int]:
    names = list(robot_config.dof_names)
    return [names.index(name) for name in list(robot_config.upper_left_arm_dof_names) + list(robot_config.upper_right_arm_dof_names)]


def mask_commands(values: torch.Tensor, phase: torch.Tensor, stage: torch.Tensor, heading: torch.Tensor, yaw: torch.Tensor,
                  heading_gain: float, max_yaw_velocity: float, stand_in_carry: bool = False,
                  stand: torch.Tensor | None = None) -> torch.Tensor:
    """Zero a [N, 3] command while standing and command only yaw towards heading while turning."""
    standing = (phase == LIFT) | (phase == DONE) | ((phase == CARRY) & (stage == PLACE))
    turning = (phase == CARRY) & (stage == TURN)
    if stand_in_carry:
        standing = standing | (phase == CARRY)
        turning = torch.zeros_like(turning)
    if stand is not None:
        standing = standing | stand
        turning = turning & ~stand
    yaw_command = torch.clamp(heading_gain * wrap_to_pi(heading - yaw), min=-max_yaw_velocity, max=max_yaw_velocity)
    turn_values = torch.stack([torch.zeros_like(yaw_command), torch.zeros_like(yaw_command), yaw_command], dim=-1)
    values = torch.where(standing[:, None], torch.zeros_like(values), values)
    return torch.where(turning[:, None], turn_values, values)


def phase_log(phase: torch.Tensor, stage: torch.Tensor, started_holding: torch.Tensor | None = None,
              stage_done: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    carrying = phase == CARRY
    extra = {} if started_holding is None else {"box_carry_lifted": (carrying & ~started_holding).float().mean()}
    if stage_done is not None:
        extra["box_stage_done"] = stage_done.float().mean()
    return {
        **extra,
        "box_phase_approach": (phase == APPROACH).float().mean(),
        "box_phase_lift": (phase == LIFT).float().mean(),
        "box_phase_carry": carrying.float().mean(),
        "box_phase_done": (phase == DONE).float().mean(),
        "box_stage_walk_back": (carrying & (stage == WALK_BACK)).float().mean(),
        "box_stage_turn": (carrying & (stage == TURN)).float().mean(),
        "box_stage_walk_forward": (carrying & (stage == WALK_FORWARD)).float().mean(),
        "box_stage_place": (carrying & (stage == PLACE)).float().mean(),
    }
