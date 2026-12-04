import math

import torch
from torch import nn


# Critic observations that the learned odometer predicts, in column order
ODOMETER_TERMS = ("motion_ref_pos_b", "motion_ref_ori_b")
# Estimate at the start of an episode: zero position and the 6D rotation of the identity
START = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
PLANAR_COLUMNS = (0, 2)
ROT6D_COLUMNS = (3, 9)

TARGETS = ("lt", "s_home_goal", "self_pose")
S_COLUMNS = ("home_x", "home_y", "goal_x", "goal_y", "sin_heading", "cos_heading")
S_HOME_COLUMNS, S_GOAL_COLUMNS, S_HEADING_COLUMNS = (0, 2), (2, 4), (4, 6)
# The robot's planar pose since the start of the episode, in the frame of the start
SELF_COLUMNS = ("x", "y", "sin_yaw", "cos_yaw")
SELF_START = (0.0, 0.0, 0.0, 1.0)
SELF_WIDTH = len(SELF_COLUMNS)
SELF_SUM_COLUMNS = (0, 1, 2, 3)
SELF_MIRROR_SIGNS = (1.0, -1.0, -1.0, 1.0)


def target_layout(settings) -> tuple:
    target = str(getattr(settings, "target", "lt"))
    if target not in TARGETS:
        raise ValueError(f"OdometerConfig.target is one of {TARGETS}, got {target!r}")
    if target == "lt":
        return len(START), START
    scale = float(settings.position_scale_m)
    if not scale > 0.0:
        raise ValueError(f"OdometerConfig.position_scale_m must be > 0, got {scale}")
    if target == "self_pose":
        return SELF_WIDTH, SELF_START
    return len(S_COLUMNS), (0.0, 0.0, float(settings.goal_start_m) / scale, 0.0, 0.0, 1.0)


INTEGRATIONS = ("sum", "pose")
STARTS = ("home", "pose")
POSE_WIDTH = 3  # x, y, yaw
POSE_SUM_COLUMNS = (0, 1, 4, 5)  # estimate columns of the summed loss


def integration_layout(settings) -> dict:
    integrate = str(getattr(settings, "integrate", "sum"))
    start = str(getattr(settings, "start", "home"))
    if integrate != "pose":
        raise ValueError("the summed loss re-anchors the robot's pose at the replayed segment's first row: it needs OdometerConfig.integrate 'pose'")
    if integrate not in INTEGRATIONS:
        raise ValueError(f"OdometerConfig.integrate is one of {INTEGRATIONS}, got {integrate!r}")
    if start not in STARTS:
        raise ValueError(f"OdometerConfig.start is one of {STARTS}, got {start!r}")
    width, _ = target_layout(settings)
    target = str(getattr(settings, "target", "lt"))
    if target == "self_pose" and (integrate != "pose" or start != "home"):
        raise ValueError("OdometerConfig.target 'self_pose' is the robot's own pose since the start: integrate 'pose', start 'home' (its zero pose)")
    if integrate == "sum":
        if start != "home":
            raise ValueError("OdometerConfig.start 'pose' writes the robot's pose into the odometer's state: it needs integrate 'pose'")
        return {"integrate": integrate, "start": start, "state_width": width, "increment_width": width, "bounds": None}
    if target not in ("s_home_goal", "self_pose"):
        raise ValueError("OdometerConfig.integrate 'pose' composes the robot's planar pose: it is built for targets 's_home_goal' and 'self_pose'")
    step_m, step_rad = float(settings.pose_step_max_m), float(settings.pose_step_max_rad)
    if not (step_m > 0.0 and step_rad > 0.0):
        raise ValueError(f"OdometerConfig.pose_step_max_m and pose_step_max_rad must be > 0, got {step_m}, {step_rad}")
    scale = float(settings.position_scale_m)
    return {"integrate": integrate, "start": start, "state_width": POSE_WIDTH, "increment_width": POSE_WIDTH,
            "bounds": (step_m / scale, step_m / scale, step_rad)}


LT_POSE_WIDTH = 3
LT_STEP_WIDTH = 6  # robot step, then reference step
LT_POSE_SUM_COLUMNS = (0, 1, 3, 5)  # x, y, cos yaw, sin yaw


def actor_integration(settings) -> dict:
    if str(getattr(settings, "integrate", "sum")) != "pose":
        return integration_layout(settings)
    if str(getattr(settings, "target", "lt")) != "lt":
        raise ValueError("the ODOMETER actor's pose integration is built for target 'lt'; the pose integration of target 's_home_goal' is the side odometer's")
    if str(getattr(settings, "start", "home")) != "home":
        raise ValueError("OdometerConfig.start 'pose' is the stepping stones side odometer's: every motion tracking episode starts with the robot on the reference's pose (START)")
    if str(getattr(settings, "core", "gru")) != "gru":
        raise ValueError("the ODOMETER actor's pose integration is built on the GRU odometer (core 'gru')")
    step_m, step_rad = float(settings.pose_step_max_m), float(settings.pose_step_max_rad)
    if not (step_m > 0.0 and step_rad > 0.0):
        raise ValueError(f"OdometerConfig.pose_step_max_m and pose_step_max_rad must be > 0, got {step_m}, {step_rad}")
    return {"integrate": "lt_pose", "start": "home", "state_width": LT_POSE_WIDTH, "increment_width": LT_STEP_WIDTH,
            "bounds": (step_m, step_m, step_rad, step_m, step_m, step_rad)}


def side_integration(settings) -> dict:
    if str(getattr(settings, "integrate", "sum")) == "pose" and str(getattr(settings, "target", "lt")) == "lt":
        return actor_integration(settings)
    return integration_layout(settings)


def head_mask_mode(settings) -> bool:
    mask = bool(getattr(settings, "head_mask", False)) if settings is not None else False
    if mask and not bool(getattr(settings, "policy_input", True)):
        raise ValueError("OdometerConfig.head_mask zeroes the policy head's copy of the estimate: it needs policy_input True (the columns)")
    return mask


REFERENCE_STEPS = ("learned", "reference", "none")
# Actor observation with the planar displacement of the reference per time step
REFERENCE_STEP_TERM = "motion_ref_step"
REFERENCE_STEP_WIDTH = 3


def reference_step_mode(settings) -> str:
    mode = "learned" if settings is None else str(getattr(settings, "reference_step", "learned"))
    if mode not in REFERENCE_STEPS:
        raise ValueError(f"OdometerConfig.reference_step is one of {REFERENCE_STEPS}, got {mode!r}")
    return mode


def check_reference_step(settings, layout) -> None:
    mode = reference_step_mode(settings)
    if mode == "learned":
        return
    if layout["integrate"] != "lt_pose":
        raise ValueError(f"OdometerConfig.reference_step {mode!r} replaces the reference's step of the LT pose form: it needs integrate 'pose' with target 'lt'")


def reference_step_columns(module, obs_term_dims) -> list:
    if obs_term_dims is None:
        raise ValueError(f"OdometerConfig.reference_step 'reference' reads the observation term {REFERENCE_STEP_TERM!r}, which needs the term layout (obs_term_dims)")
    columns = []
    for group_name in module.module_config_dict.input_dim:
        offset = module.input_indices_dict[group_name].start
        for term_name, term_dim in obs_term_dims[group_name].items():
            if term_name == REFERENCE_STEP_TERM:
                columns.extend(range(offset, offset + term_dim))
            offset += term_dim
    if len(columns) != REFERENCE_STEP_WIDTH:
        raise ValueError(f"OdometerConfig.reference_step 'reference' needs the observation term {REFERENCE_STEP_TERM!r} ({REFERENCE_STEP_WIDTH} columns) in the actor "
                         f"group, found {len(columns)} columns")
    if REFERENCE_STEP_TERM in (module.module_config_dict.observation_encoders or {}):
        raise ValueError(f"the observation term {REFERENCE_STEP_TERM!r} is read raw by the odometer: no observation encoder may read it")
    return columns


def with_reference_step_torch(increment, reference, started):
    if reference is None:
        return increment
    return torch.cat((increment[..., :3], started * reference.to(increment.dtype)), dim=-1)


MIRROR_STEP_SIGNS = (1.0, -1.0, -1.0, 1.0, -1.0, -1.0)


def mirror_mode(settings) -> bool:
    return False if settings is None else bool(getattr(settings, "mirror_equivariant", False))


def check_mirror(settings, layout) -> bool:
    if not mirror_mode(settings):
        return False
    self_pose = layout["integrate"] == "pose" and str(getattr(settings, "target", "lt")) == "self_pose"
    if layout["integrate"] != "lt_pose" and not self_pose:
        raise ValueError("OdometerConfig.mirror_equivariant mirrors the LT pose form's two steps or the self pose's step: it needs "
                         "integrate 'pose' with target 'lt' or 'self_pose'")
    if str(getattr(settings, "core", "gru")) != "gru":
        raise ValueError("OdometerConfig.mirror_equivariant is built on the GRU odometer (core 'gru')")
    if str(getattr(settings, "start", "home")) != "home":
        raise ValueError("OdometerConfig.mirror_equivariant starts at home")
    return True


def odometer_feature_mask(module, settings):
    """Return the mask that removes the depth features from the input of the learned odometer."""
    if settings is None or bool(getattr(settings, "camera_input", True)):
        return None
    parts = [torch.ones(int(module.unencoded_observation_indices.numel()))]
    cameras = 0
    for name in module.observation_encoders:
        width = int(module.observation_encoder_output_dims[name])
        camera = "camera" in name
        cameras += int(camera)
        parts.append(torch.zeros(width) if camera else torch.ones(width))
    mask = torch.cat(parts)
    if not cameras:
        raise ValueError("OdometerConfig.camera_input False cuts the camera encoders' features: the actor has no camera encoder")
    if mask.numel() != int(module.module_input_dim):
        raise ValueError(f"OdometerConfig.camera_input False: the feature layout is {mask.numel()} wide, the module's input {module.module_input_dim}")
    return mask


def odometer_input_positions(module, settings, obs_term_dims):
    terms = tuple(getattr(settings, "input_terms", ()) or ()) if settings is not None else ()
    if not terms:
        return None
    if len(set(terms)) != len(terms):
        raise ValueError(f"OdometerConfig.input_terms names a term twice: {list(terms)}")
    if obs_term_dims is None:
        raise ValueError("OdometerConfig.input_terms reads terms by name, which needs the observation term layout (obs_term_dims)")
    columns_of = {}
    for group_name in module.module_config_dict.input_dim:
        offset = module.input_indices_dict[group_name].start
        for term_name, term_dim in obs_term_dims[group_name].items():
            if term_name in terms:
                columns_of.setdefault(term_name, set()).update(range(offset, offset + term_dim))
            offset += term_dim
    if missing := [term for term in terms if term not in columns_of]:
        raise ValueError(f"OdometerConfig.input_terms: the actor observation has no term(s) {missing}")
    allowed = set().union(*columns_of.values())
    unencoded = module.unencoded_observation_indices.tolist()
    positions = [position for position, column in enumerate(unencoded) if column in allowed]
    featured, offset = set(unencoded), len(unencoded)
    for name in module.observation_encoders:
        width, piece = int(module.observation_encoder_output_dims[name]), module.observation_encoder_slices[name]
        encoded = set(range(int(piece.start), int(piece.stop)))
        if encoded <= allowed:
            positions.extend(range(offset, offset + width))
        elif encoded & allowed:
            raise ValueError(f"OdometerConfig.input_terms: the encoder {name!r} reads named and unnamed terms' columns together")
        featured |= encoded
        offset += width
    if offset != int(module.module_input_dim):
        raise ValueError(f"OdometerConfig.input_terms: the feature layout is {offset} wide, the module's input {module.module_input_dim}")
    if cut := [term for term in terms if not columns_of[term] & featured]:
        raise ValueError(f"OdometerConfig.input_terms: the term(s) {cut} have no feature (the odometer's composition alone reads them: "
                         "the reference step of reference_step 'reference', the step-mean gyro of yaw_from_gyro): do not name them")
    return positions


def mirror_steps_torch(increment, mirrored):
    """Make the steps mirror-equivariant. mirrored holds the steps of the mirrored input."""
    signs = torch.tensor(MIRROR_STEP_SIGNS[: increment.shape[-1]], dtype=increment.dtype, device=increment.device)
    return 0.5 * (increment + signs * mirrored)


CORRECTION_SEED = 4242


class CorrectionLinear(nn.Module):
    """Linear layer with a seeded initialization that loops over nn.Linear layers do not touch."""

    def __init__(self, in_features, out_features, gain, seed):
        super().__init__()
        weight = torch.zeros(out_features, in_features)
        if gain > 0.0:
            nn.init.orthogonal_(weight, gain=gain, generator=torch.Generator().manual_seed(int(seed)))
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias)


def wrap_near_torch(angle):
    """Wrap an angle into [-pi, pi). The angle may be at most one turn outside."""
    turn = 2.0 * math.pi
    return torch.where(angle >= math.pi, angle - turn, torch.where(angle < -math.pi, angle + turn, angle))


def se2_compose_torch(a, b):
    """Return the planar pose a o b. Poses are [..., 3] with x, y, yaw."""
    cos, sin = torch.cos(a[..., 2]), torch.sin(a[..., 2])
    return torch.stack((a[..., 0] + cos * b[..., 0] - sin * b[..., 1], a[..., 1] + sin * b[..., 0] + cos * b[..., 1], wrap_near_torch(a[..., 2] + b[..., 2])), dim=-1)


def se2_inverse_torch(pose):
    cos, sin = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    return torch.stack((-(cos * pose[..., 0] + sin * pose[..., 1]), sin * pose[..., 0] - cos * pose[..., 1], wrap_near_torch(-pose[..., 2])), dim=-1)


def lt_pose_move_torch(pose, steps):
    """Return the reference's pose in the robot's frame [..., 3] after steps [..., 6] of both."""
    return se2_compose_torch(se2_inverse_torch(steps[..., :3]), se2_compose_torch(pose, steps[..., 3:]))


def lt_pose_estimate_torch(pose):
    """Return the estimate [..., 9] of pose [..., 3]: (x, y, 0) and the 6D rotation of the yaw."""
    cos, sin = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    zero = torch.zeros_like(cos)
    return torch.stack((pose[..., 0], pose[..., 1], zero, cos, -sin, sin, cos, zero, zero), dim=-1)


def pose_step_torch(pose, step):
    """Move pose [..., 3] in the start frame by step [..., 3] in the robot's frame."""
    cos, sin = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    x = pose[..., 0] + cos * step[..., 0] - sin * step[..., 1]
    y = pose[..., 1] + sin * step[..., 0] + cos * step[..., 1]
    yaw = torch.remainder(pose[..., 2] + step[..., 2] + math.pi, 2.0 * math.pi) - math.pi
    return torch.stack((x, y, yaw), dim=-1)


def pose_estimate_torch(pose, start):
    """Return home, goal and heading (S_COLUMNS) as seen from pose [..., 3], or the pose itself."""
    cos, sin = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    if len(start) == SELF_WIDTH:
        return torch.stack((pose[..., 0], pose[..., 1], sin, cos), dim=-1)
    parts = []
    for c0 in (0, 2):
        dx, dy = start[c0] - pose[..., 0], start[c0 + 1] - pose[..., 1]
        parts += [cos * dx + sin * dy, -sin * dx + cos * dy]
    heading = math.atan2(start[4], start[5]) - pose[..., 2]
    return torch.stack((*parts, torch.sin(heading), torch.cos(heading)), dim=-1)


def bounded_step_torch(raw, bounds):
    bound = torch.tensor(bounds, dtype=raw.dtype, device=raw.device)
    return bound * torch.tanh(raw / bound)


def init_odometer_parameters(module):
    if getattr(module, "odometer_core_type", "gru") == "gru":
        std = int(module.module_config_dict.odometer.encoding_dim) ** -0.5 / 0.8796256610342398
        nn.init.trunc_normal_(module.odo_gru_input.weight, std=std, a=-2 * std, b=2 * std)
        for weight in module.odo_gru_recurrent.weight.chunk(3, dim=0):
            nn.init.orthogonal_(weight)
    else:
        module.odo_txl.init_backbone_parameters()
    nn.init.orthogonal_(module.odo_head.weight, gain=0.01)
    nn.init.zeros_(module.odo_head.bias)


GYRO_STATE_COLUMNS = 1  # carried waist term of the last step
GYRO_TERMS = ("base_ang_vel", "projected_gravity", "dof_pos")
GYRO_RATE_TERMS = ("base_ang_vel", "base_ang_vel_step_mean")


def gyro_yaw_settings(settings):
    import math

    bound = 0.0 if settings is None else float(getattr(settings, "gyro_bias_bound_deg_s", 0.0) or 0.0)
    if settings is None or not bool(getattr(settings, "yaw_from_gyro", False)):
        if bound:
            raise ValueError("OdometerConfig.gyro_bias_bound_deg_s needs yaw_from_gyro")
        return None
    if (str(getattr(settings, "reference_step", "learned")) != "reference" or not bool(getattr(settings, "mirror_equivariant", False))
            or str(getattr(settings, "integrate", "sum")) != "pose" or bound < 0.0):
        raise ValueError("OdometerConfig.yaw_from_gyro is built on the side odometer's mirror-equivariant LT pose form with reference_step "
                         "'reference', gyro_bias_bound_deg_s >= 0")
    waist = tuple(int(i) for i in settings.gyro_waist_dofs)
    if len(waist) != 3 or float(settings.gyro_dt_s) <= 0.0 or float(settings.gyro_obs_scale) <= 0.0:
        raise ValueError("OdometerConfig.yaw_from_gyro needs three gyro_waist_dofs, gyro_dt_s > 0 and gyro_obs_scale > 0")
    term = str(getattr(settings, "gyro_term", GYRO_RATE_TERMS[0]))
    if term not in GYRO_RATE_TERMS:
        raise ValueError(f"OdometerConfig.gyro_term is one of {GYRO_RATE_TERMS}, got {term!r}")
    return {"dt": float(settings.gyro_dt_s), "scale": float(settings.gyro_obs_scale), "waist": waist, "bias_bound": math.radians(bound), "term": term}


def gyro_columns(module, obs_term_dims, waist, term=GYRO_RATE_TERMS[0]) -> list:
    terms = (term, *GYRO_TERMS[1:])
    found = {}
    for group_name in module.module_config_dict.input_dim:
        offset = module.input_indices_dict[group_name].start
        for term_name, term_dim in obs_term_dims[group_name].items():
            if term_name in terms:
                found[term_name] = (offset, int(term_dim))
            offset += term_dim
    if set(found) != set(terms) or found[term][1] != 3 or found["projected_gravity"][1] != 3 or found["dof_pos"][1] <= max(waist):
        raise ValueError(f"OdometerConfig.yaw_from_gyro needs the actor terms {terms} (3, 3 and the joints wide), found {found}")
    return ([found[term][0] + i for i in range(3)] + [found["projected_gravity"][0] + i for i in range(3)]
            + [found["dof_pos"][0] + i for i in waist])


STEP_BASES = ("learned", "leg_kin")
# Actor observation with the step from the kinematics of the stance leg: x, y in m, yaw in rad
KIN_STEP_TERM = "leg_kinematics_step"
KIN_YAW_LEVER_M = 0.1  # turns a yaw step into a distance


def step_base_mode(settings) -> str:
    mode = "learned" if settings is None else str(getattr(settings, "step_base", "learned") or "learned")
    if mode not in STEP_BASES:
        raise ValueError(f"OdometerConfig.step_base is one of {STEP_BASES}, got {mode!r}")
    if mode == "leg_kin" and gyro_yaw_settings(settings) is None:
        raise ValueError("OdometerConfig.step_base 'leg_kin' is built on yaw_from_gyro (the mirror-equivariant LT pose form with reference_step 'reference')")
    return mode


def kin_step_columns(module, obs_term_dims) -> list:
    for group_name in module.module_config_dict.input_dim:
        offset = module.input_indices_dict[group_name].start
        for term_name, term_dim in obs_term_dims[group_name].items():
            if term_name == KIN_STEP_TERM:
                if int(term_dim) != 3:
                    raise ValueError(f"OdometerConfig.step_base 'leg_kin': the term {KIN_STEP_TERM} is {term_dim} wide, not 3")
                return [offset + i for i in range(3)]
            offset += term_dim
    raise ValueError(f"OdometerConfig.step_base 'leg_kin' needs the actor term {KIN_STEP_TERM}")


def kin_base_step(head_xy, kin, started, bound_xy, xp):
    """Return the robot's step in x and y: the kinematic step plus a scaled learned correction."""
    kin = kin.astype(head_xy.dtype)
    size = xp.sqrt(xp.sum(xp.square(kin[..., :2]), axis=-1, keepdims=True)) + KIN_YAW_LEVER_M * xp.abs(kin[..., 2:3])
    return started * kin[..., :2] + size * head_xy / bound_xy
