import importlib
import pkgutil
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from forget_me_not.algorithms.modules.modules import BaseModule, build_mlp_layer

MEMORY_MODULES: dict[str, type] = {}


def register_memory_module(type_name):
    def decorator(module_class):
        MEMORY_MODULES[type_name] = module_class
        return module_class

    return decorator


def load_backbones():
    """Import every memory backbone so that it registers itself, and return the registry."""
    import forget_me_not.algorithms.modules.gru  # noqa: F401
    import forget_me_not.algorithms.modules.memory_backbones as backbones

    for info in pkgutil.iter_modules(backbones.__path__):
        importlib.import_module(f"{backbones.__name__}.{info.name}")
    return MEMORY_MODULES

# Observation terms of the depth camera and the height samples, all other terms are proprioceptive
EXTEROCEPTION_TERMS = ("terrain_height_samples", "camera_depth", "camera_depth_motion")


@dataclass(frozen=True)
class AuxTerrainTarget:
    """Columns of the height samples in the privileged observations, for an auxiliary head."""

    start: int  # first column of the newest frame
    dim: int
    front: tuple[int, ...]
    behind: tuple[int, ...]


@dataclass(frozen=True)
class AuxMovingTarget:

    start: int
    dim: int


@dataclass(frozen=True)
class AuxCriticTarget:

    names: tuple[str, ...]
    starts: tuple[int, ...]
    widths: tuple[int, ...]
    mask_column: int = -1

    @property
    def dim(self) -> int:
        return int(sum(self.widths))

    @property
    def columns(self) -> tuple[int, ...]:
        return tuple(start + offset for start, width in zip(self.starts, self.widths) for offset in range(width))


@dataclass(frozen=True)
class AuxOdometryTarget:

    column: int
    scale: float  # critic_obs[:, column] / scale is m/s
    lateral_scale: float = 0.0  # scale of column + 1, 0 = forward only


@dataclass(frozen=True)
class AuxStationaryTarget:

    column: int
    scale: float
    lateral_scale: float


AUX_STATIONARY_SPEED = 0.05  # m/s, the robot stands below this speed


class MemoryModule(BaseModule):
    """Base actor network: memory encoder, memory backbone, residual encoder and action head."""

    memory_dim: int  # width of the memory readout
    supports_side_odometer = False
    odometer_side_state_dim = 0
    supports_backbone_frame_stride = False

    def __init__(self, obs_dim_dict, module_config_dict, history_length, obs_term_dims=None, obs_term_shapes=None, aux_terrain_target=None,
                 aux_moving_target=None, aux_critic_target=None):
        # Set before super().__init__, which runs _build_network_layer
        self.aux_terrain_target = aux_terrain_target
        self.aux_moving_target = aux_moving_target
        self.aux_critic_target = aux_critic_target
        super().__init__(obs_dim_dict, module_config_dict, history_length, obs_term_dims, obs_term_shapes)
        if self.backbone_frame_stride > 1:
            if not type(self).supports_backbone_frame_stride:
                raise ValueError(f"ModuleConfig.backbone_frame_stride {self.backbone_frame_stride}: {module_config_dict.type} does not support the shared stride "
                                 "(the Transformer-XL has its own txl_frame_stride)")
        self.register_buffer("hidden", torch.zeros((1, 0, self.state_dim)), persistent=False)
        self.sequence_hidden = None
        self.sequence_dones = None
        self.aux_terrain_prediction = None
        self.aux_odometry_prediction = None
        self.aux_moving_prediction = None
        self.aux_stationary_logit = None
        self.aux_critic_prediction = None

    @property
    def state_dim(self) -> int:
        raise NotImplementedError

    @property
    def backbone_frame_stride(self) -> int:
        """Return the number of time steps per step of the memory backbone."""
        return int(getattr(self.module_config_dict, "backbone_frame_stride", 1) or 1)

    @property
    def stride_state_dim(self) -> int:
        return self.memory_dim + 1 if self.backbone_frame_stride > 1 else 0

    def _build_memory_backbone(self, module_config) -> None:
        """Create the parameters of the memory backbone and set self.memory_dim."""
        raise NotImplementedError

    def _backbone_step(self, x, hidden):
        """Run one step and return (memory readout [batch, memory_dim], next hidden).
        x: [batch, obs_encoding_dim], hidden: [1, batch, state_dim]
        """
        raise NotImplementedError

    def _backbone_sequence(self, x, dones, hidden):
        """Run a segment and return (memory readouts [steps, batch, memory_dim], last hidden).
        x: [steps, batch, obs_encoding_dim], dones: [steps, batch, 1], a done zeroes the state
        """
        outputs = []
        for step in range(x.shape[0]):
            memory, hidden = self._backbone_step(x[step], hidden)
            hidden = hidden * (~dones[step]).to(hidden.dtype)[None, :, :]
            outputs.append(memory)
        return torch.stack(outputs), hidden

    def init_backbone_parameters(self) -> None:
        """Initialize the memory backbone, called after the general orthogonal initialization."""

    def _build_observation_encoders(self, obs_term_dims, obs_term_shapes):
        super()._build_observation_encoders(obs_term_dims, obs_term_shapes)
        self._cut_reference_step(obs_term_dims)
        self._cut_pose_step(obs_term_dims)
        self._find_ref_skip(obs_term_dims)
        exteroception = [False] * self.input_dim
        if obs_term_dims is not None:
            for group_name in self.module_config_dict.input_dim:
                offset = self.input_indices_dict[group_name].start
                for term_name, term_dim in obs_term_dims[group_name].items():
                    if term_name in EXTEROCEPTION_TERMS:
                        exteroception[offset:offset + term_dim] = [True] * term_dim
                    offset += term_dim
        unencoded = self.unencoded_observation_indices.tolist()

        # BaseModule returns the unencoded observations first, then the latent of each encoder
        feature_exteroception = [exteroception[index] for index in unencoded]
        uses_exteroception = self.module_config_dict.memory_input != "proprioception" or (self.module_config_dict.memory_combine_method != "core" and self.module_config_dict.residual_input != "proprioception")
        for name in list(self.observation_encoders):
            if not uses_exteroception and exteroception[self.observation_encoder_slices[name].start]:
                del self.observation_encoders[name]
                del self.observation_encoder_slices[name]
                del self.observation_encoder_output_dims[name]
            else:
                feature_exteroception.extend([exteroception[self.observation_encoder_slices[name].start]] * self.observation_encoder_output_dims[name])
        self.module_input_dim = len(feature_exteroception)
        input_indices = {
            "proprioception": [index for index, is_exteroception in enumerate(feature_exteroception) if not is_exteroception],
            "exteroception": [index for index, is_exteroception in enumerate(feature_exteroception) if is_exteroception],
            "both": list(range(len(feature_exteroception))),
        }
        self.register_buffer("memory_observation_indices", torch.tensor(input_indices[self.module_config_dict.memory_input], dtype=torch.long), persistent=False)
        self.register_buffer("residual_observation_indices", torch.tensor(input_indices[self.module_config_dict.residual_input], dtype=torch.long), persistent=False)
        self._build_backbone_input_exclude(obs_term_dims, unencoded, input_indices[self.module_config_dict.memory_input])
        self._find_odometer_input(obs_term_dims)

    def _build_backbone_input_exclude(self, obs_term_dims, unencoded, gru_indices):
        terms = tuple(getattr(self.module_config_dict, "backbone_input_exclude_terms", None) or ())
        if not terms:
            self.backbone_input_keep = None
            return
        if self.module_config_dict.memory_combine_method == "core" or self.module_config_dict.share_memory_encoder:
            raise ValueError("ModuleConfig.backbone_input_exclude_terms needs the head's own residual path (memory_combine_method not 'core', no shared encoder)")
        if obs_term_dims is None:
            raise ValueError("ModuleConfig.backbone_input_exclude_terms reads terms by name, which needs the term layout (obs_term_dims)")
        columns, found = set(), set()
        for group_name in self.module_config_dict.input_dim:
            offset = self.input_indices_dict[group_name].start
            for term_name, term_dim in obs_term_dims[group_name].items():
                if term_name in terms:
                    columns.update(range(offset, offset + term_dim))
                    found.add(term_name)
                offset += term_dim
        if missing := sorted(set(terms) - found):
            raise ValueError(f"ModuleConfig.backbone_input_exclude_terms: no observation term(s) {missing}")
        if not columns <= set(unencoded):
            raise ValueError("ModuleConfig.backbone_input_exclude_terms: only raw (unencoded) terms can be excluded")
        feature_of = {column: position for position, column in enumerate(unencoded)}
        excluded = {feature_of[column] for column in columns}
        self.register_buffer("backbone_input_keep", torch.tensor([0.0 if index in excluded else 1.0 for index in gru_indices]), persistent=False)

    def _cut_reference_step(self, obs_term_dims):
        """Remove the columns that only the learned odometer reads from the features."""
        from forget_me_not.algorithms.modules.memory_backbones.odometer import REFERENCE_STEP_WIDTH, reference_step_columns, reference_step_mode

        self.odometer_reference_step = reference_step_mode(getattr(self.module_config_dict, "odometer", None))
        if self.odometer_reference_step != "reference":
            return
        columns = reference_step_columns(self, obs_term_dims)
        unencoded = self.unencoded_observation_indices.tolist()
        if not set(columns) <= set(unencoded):
            raise ValueError("the reference step's columns must be unencoded observation columns")
        self.register_buffer("unencoded_observation_indices", torch.tensor([index for index in unencoded if index not in columns], dtype=torch.long),
                             persistent=False)
        self.module_input_dim -= REFERENCE_STEP_WIDTH
        self.register_buffer("odometer_step_indices", torch.tensor(columns, dtype=torch.long), persistent=False)
        from forget_me_not.algorithms.modules.memory_backbones.odometer import GYRO_RATE_TERMS, gyro_columns, gyro_yaw_settings

        gyro = gyro_yaw_settings(getattr(self.module_config_dict, "odometer", None))
        if gyro is not None:
            gyro_indices = gyro_columns(self, obs_term_dims, gyro["waist"], gyro["term"])
            self.register_buffer("odometer_gyro_indices", torch.tensor(gyro_indices, dtype=torch.long), persistent=False)
            if gyro["term"] != GYRO_RATE_TERMS[0]:
                cut, unencoded = set(gyro_indices[:3]), self.unencoded_observation_indices.tolist()
                if not cut <= set(unencoded):
                    raise ValueError("OdometerConfig.gyro_term: the step-mean gyro's columns must be unencoded observation columns")
                self.register_buffer("unencoded_observation_indices", torch.tensor([index for index in unencoded if index not in cut], dtype=torch.long),
                                     persistent=False)
                self.module_input_dim -= len(cut)

        from forget_me_not.algorithms.modules.memory_backbones.odometer import kin_step_columns, step_base_mode

        if step_base_mode(getattr(self.module_config_dict, "odometer", None)) == "leg_kin":
            kin_indices = kin_step_columns(self, obs_term_dims)
            cut, unencoded = set(kin_indices), self.unencoded_observation_indices.tolist()
            if not cut <= set(unencoded):
                raise ValueError("OdometerConfig.step_base: the kinematic step's columns must be unencoded observation columns")
            self.register_buffer("unencoded_observation_indices", torch.tensor([index for index in unencoded if index not in cut], dtype=torch.long),
                                 persistent=False)
            self.module_input_dim -= len(cut)
            self.register_buffer("odometer_kin_indices", torch.tensor(kin_indices, dtype=torch.long), persistent=False)

    def _find_ref_skip(self, obs_term_dims):
        terms = tuple(getattr(self.module_config_dict, "ref_skip_terms", None) or ())
        self.ref_skip_columns = ()
        if not terms:
            return
        if obs_term_dims is None:
            raise ValueError("ModuleConfig.ref_skip_terms reads actor terms by name, which needs the term layout (obs_term_dims)")
        columns, found = [], set()
        for group_name in self.module_config_dict.input_dim:
            offset = self.input_indices_dict[group_name].start
            for term_name, term_dim in obs_term_dims[group_name].items():
                if term_name in terms:
                    columns.extend(range(offset, offset + term_dim))
                    found.add(term_name)
                offset += term_dim
        missing = set(terms) - found
        if missing:
            raise ValueError(f"ModuleConfig.ref_skip_terms: no actor term(s) {sorted(missing)}")
        self.ref_skip_columns = tuple(columns)
        self.register_buffer("ref_skip_indices", torch.tensor(columns, dtype=torch.long), persistent=False)

    def _build_ref_skip(self, module_config):
        """Build a zero-initialized map from the ref_skip_terms columns to the action head."""
        self.ref_skip_norm = self.ref_skip_in = None
        if not getattr(self, "ref_skip_columns", ()):
            return
        from forget_me_not.algorithms.modules.memory_backbones.odometer import CorrectionLinear

        hidden = list(module_config.layer_config.hidden_dims or [])
        if not hidden or not isinstance(self.module[0], nn.Linear):
            raise ValueError("ModuleConfig.ref_skip_terms needs a policy head with a hidden layer")
        width = len(self.ref_skip_columns)
        self.ref_skip_norm = nn.LayerNorm(width, eps=1e-6)
        self.ref_skip_in = CorrectionLinear(width, hidden[0], 0.0, 0)

    def _head(self, features, observation):
        if getattr(self, "ref_skip_in", None) is None:
            return self.module(features)
        reference_obs = observation.index_select(-1, self.ref_skip_indices).float()
        first = self.module[0](features) + self.ref_skip_in(self.ref_skip_norm(reference_obs)).to(features.dtype)
        return self.module[1:](first)

    def _cut_pose_step(self, obs_term_dims):
        term = str(getattr(self.module_config_dict, "txl_pose_step_term", "") or "")
        if not term:
            return
        if obs_term_dims is None:
            raise ValueError(f"ModuleConfig.txl_pose_step_term reads the observation term {term!r}, which needs the term layout (obs_term_dims)")
        columns = []
        for group_name in self.module_config_dict.input_dim:
            offset = self.input_indices_dict[group_name].start
            for term_name, term_dim in obs_term_dims[group_name].items():
                if term_name == term:
                    columns.extend(range(offset, offset + term_dim))
                offset += term_dim
        unencoded = self.unencoded_observation_indices.tolist()
        if len(columns) != 3 or not set(columns) <= set(unencoded):
            raise ValueError(f"ModuleConfig.txl_pose_step_term needs the unencoded observation term {term!r} (3 columns: the true own step) in "
                             f"the module's input groups {list(self.module_config_dict.input_dim)}, found {len(columns)} columns")
        self.register_buffer("unencoded_observation_indices", torch.tensor([i for i in unencoded if i not in columns], dtype=torch.long), persistent=False)
        self.module_input_dim -= 3
        self.register_buffer("pose_step_indices", torch.tensor(columns, dtype=torch.long), persistent=False)

    def pose_step_input(self, observation):
        if getattr(self, "pose_step_indices", None) is None:
            return None
        return observation.index_select(-1, self.pose_step_indices).float()

    def set_odometer_mirror(self, index, sign) -> None:
        """Store the mirror table: mirrored[..., i] = sign[i] * observation[..., index[i]]."""
        index = torch.as_tensor(index, dtype=torch.long).reshape(-1)
        sign = torch.as_tensor(sign, dtype=torch.float32).reshape(-1)
        if index.shape != sign.shape or sorted(index.tolist()) != list(range(index.shape[0])):
            raise ValueError("the odometer's mirror table: index must be a permutation with one sign per column")
        if not torch.equal(index[index], torch.arange(index.shape[0])) or not torch.all(sign * sign[index] == 1.0):
            raise ValueError("the odometer's mirror table is not an involution")
        device = next(self.parameters()).device
        self.register_buffer("odometer_mirror_index", index.to(device), persistent=False)
        self.register_buffer("odometer_mirror_sign", sign.to(device), persistent=False)

    def _find_odometer_input(self, obs_term_dims) -> None:
        from forget_me_not.algorithms.modules.memory_backbones.odometer import odometer_input_positions

        positions = odometer_input_positions(self, getattr(self.module_config_dict, "odometer", None), obs_term_dims)
        if positions is not None:
            self.register_buffer("odometer_input_indices", torch.tensor(positions, dtype=torch.long), persistent=False)

    @property
    def odometer_input_dim(self) -> int:
        index = getattr(self, "odometer_input_indices", None)
        return int(self.module_input_dim) if index is None else int(index.numel())

    def _set_odometer_feature_mask(self, settings) -> None:
        from forget_me_not.algorithms.modules.memory_backbones.odometer import odometer_feature_mask

        mask = odometer_feature_mask(self, settings)
        self.odometer_camera_cut = mask is not None
        if mask is None:
            return
        self.register_buffer("odometer_feature_mask", mask.to(next(self.parameters()).device), persistent=False)

    def odometer_features(self, features):
        mask = getattr(self, "odometer_feature_mask", None)
        features = features if mask is None else features * mask.to(features.dtype)
        index = getattr(self, "odometer_input_indices", None)
        return features if index is None else features.index_select(-1, index)

    def mirror_observation(self, observation):
        index = getattr(self, "odometer_mirror_index", None)
        if index is None:
            raise ValueError("OdometerConfig.mirror_equivariant: the module has no mirror table (set_odometer_mirror; JaxPPOAgent.setup sets it)")
        if index.shape[0] != observation.shape[-1]:
            raise ValueError(f"the odometer's mirror table is {index.shape[0]} wide, the observation {observation.shape[-1]}")
        return observation.index_select(-1, index) * self.odometer_mirror_sign.to(observation.dtype)

    def mirrored_odometer_features(self, observation):
        with torch.no_grad():
            return self.encode_observations(self.mirror_observation(observation)).detach()

    def reference_step_input(self, observation):
        """Return the reference's step [..., 3], zeros for "none", None when it is learned."""
        mode = getattr(self, "odometer_reference_step", "learned")
        if mode == "none":
            return torch.zeros(*observation.shape[:-1], 3, dtype=torch.float32, device=observation.device)
        if mode != "reference":
            return None
        return observation.index_select(-1, self.odometer_step_indices).float()

    def _build_aux_head(self, module_config, output_dim):
        hidden_dim = module_config.aux_terrain_hidden_dim
        if hidden_dim <= 0:
            return nn.Linear(self.memory_dim, output_dim)
        return nn.Sequential(
            nn.Linear(self.memory_dim, hidden_dim),
            nn.LayerNorm(hidden_dim, eps=1e-6),
            nn.ELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def _build_side_odometer_settings(self, module_config):
        settings = getattr(module_config, "odometer", None)
        if settings is None:
            return 0
        from forget_me_not.algorithms.modules.memory_backbones.odometer import target_layout

        if not self.supports_side_odometer:
            raise ValueError(f"ModuleConfig.odometer on a memory backbone is the side odometer, built on TRANSFORMER_XL and GRU only; {module_config.type} refuses it")
        if int(settings.hidden_dim) <= 0 or int(settings.encoding_dim) <= 0 or not float(settings.increment_scale) > 0.0:
            raise ValueError(f"OdometerConfig needs hidden_dim, encoding_dim > 0 and increment_scale > 0, got {settings}")
        from forget_me_not.algorithms.modules.memory_backbones.odometer import side_integration

        self.odometer_hidden_dim = int(settings.hidden_dim)
        self.odometer_width, self.odometer_start = target_layout(settings)
        self.odometer_increment_scale = float(settings.increment_scale)
        layout = side_integration(settings)
        self.odometer_policy_input = bool(getattr(settings, "policy_input", True))
        from forget_me_not.algorithms.modules.memory_backbones.odometer import head_mask_mode

        self.odometer_head_mask = head_mask_mode(settings)
        self.odometer_integrate, self.odometer_state_width = layout["integrate"], layout["state_width"]
        self.odometer_increment_width, self.odometer_step_bounds = layout["increment_width"], layout["bounds"]
        from forget_me_not.algorithms.modules.memory_backbones.odometer import check_reference_step

        check_reference_step(settings, layout)
        from forget_me_not.algorithms.modules.memory_backbones.odometer import check_mirror

        self.odometer_mirror = check_mirror(settings, layout)
        self.odometer_side_state_dim = (2 if self.odometer_mirror else 1) * self.odometer_hidden_dim + self.odometer_state_width + 1
        from forget_me_not.algorithms.modules.memory_backbones.odometer import GYRO_STATE_COLUMNS, gyro_yaw_settings

        self.odometer_gyro = gyro_yaw_settings(settings)
        from forget_me_not.algorithms.modules.memory_backbones.odometer import step_base_mode

        self.odometer_step_base = step_base_mode(settings)  # learned, leg_kin
        if self.odometer_gyro is not None:
            self.odometer_side_state_dim += GYRO_STATE_COLUMNS
        self.odometer_increments = None
        self.odometer_estimate = None
        return self.odometer_width

    def _build_side_odometer_layers(self, module_config):
        hidden, encoding = self.odometer_hidden_dim, int(module_config.odometer.encoding_dim)
        self.odo_encoder = nn.Sequential(nn.Linear(self.odometer_input_dim, encoding), nn.LayerNorm(encoding, eps=1e-6), nn.ELU())
        self._set_odometer_feature_mask(module_config.odometer)
        self.odo_gru_input = nn.Linear(encoding, 3 * hidden)
        self.odo_gru_recurrent = nn.Linear(hidden, 3 * hidden, bias=False)
        self.odo_gru_candidate_bias = nn.Parameter(torch.zeros(hidden))
        self.odo_head = nn.Linear(hidden, self.odometer_increment_width)
        if getattr(self, "odometer_gyro", None) is not None and self.odometer_gyro["bias_bound"] > 0.0:
            # A CorrectionLinear, so that the general initialization skips this layer
            from forget_me_not.algorithms.modules.memory_backbones.odometer import CORRECTION_SEED, CorrectionLinear

            self.odo_bias_head = CorrectionLinear(hidden, 1, 0.0, CORRECTION_SEED + 7)

    def init_side_odometer(self) -> None:
        from forget_me_not.algorithms.modules.memory_backbones.odometer import init_odometer_parameters

        init_odometer_parameters(self)

    def _side_odometer_gate(self, x, h):
        input_reset, input_update, input_candidate = self.odo_gru_input(x).chunk(3, dim=-1)
        hidden_reset, hidden_update, hidden_candidate = self.odo_gru_recurrent(h).chunk(3, dim=-1)
        reset = torch.sigmoid(input_reset + hidden_reset)
        update = torch.sigmoid(input_update + hidden_update)
        return (1.0 - update) * torch.tanh(input_candidate + reset * (hidden_candidate + self.odo_gru_candidate_bias)) + update * h

    def _side_odometer_step(self, x, state, reference=None):
        """Run one step of the learned odometer and return ([increment | estimate], next state).
        x: [batch, encoding], state: [1, batch, odometer_side_state_dim]
        """
        state = state[0]
        if getattr(self, "odometer_gyro", None) is not None:
            raise NotImplementedError("OdometerConfig.yaw_from_gyro: the torch step (the export path) is not built yet, the JAX core has it")
        width, units = self.odometer_state_width, self.odometer_hidden_dim
        if getattr(self, "odometer_mirror", False):
            # State [h | h of the mirror | pose | started], x = [x | x of the mirror]
            from forget_me_not.algorithms.modules.memory_backbones.odometer import bounded_step_torch, lt_pose_estimate_torch, lt_pose_move_torch, mirror_steps_torch, with_reference_step_torch

            h, h_mirror, total, started = state[:, :units], state[:, units:2 * units], state[:, 2 * units:2 * units + width], state[:, 2 * units + width:]
            encoding = x.shape[-1] // 2
            h, h_mirror = self._side_odometer_gate(x[:, :encoding], h), self._side_odometer_gate(x[:, encoding:], h_mirror)
            increment = mirror_steps_torch(started * bounded_step_torch(self.odometer_increment_scale * self.odo_head(h), self.odometer_step_bounds),
                                           started * bounded_step_torch(self.odometer_increment_scale * self.odo_head(h_mirror), self.odometer_step_bounds))
            if self.odometer_integrate == "pose":
                from forget_me_not.algorithms.modules.memory_backbones.odometer import pose_estimate_torch, pose_step_torch

                total = pose_step_torch(total, increment)
                return torch.cat((increment, pose_estimate_torch(total, self.odometer_start)), dim=-1), torch.cat((h, h_mirror, total, torch.ones_like(started)), dim=-1)[None]
            increment = with_reference_step_torch(increment, reference, started)
            total = lt_pose_move_torch(total, increment)
            return torch.cat((increment, lt_pose_estimate_torch(total)), dim=-1), torch.cat((h, h_mirror, total, torch.ones_like(started)), dim=-1)[None]
        h, total, started = state[:, :units], state[:, units:units + width], state[:, units + width:units + width + 1]
        input_reset, input_update, input_candidate = self.odo_gru_input(x).chunk(3, dim=-1)
        hidden_reset, hidden_update, hidden_candidate = self.odo_gru_recurrent(h).chunk(3, dim=-1)
        reset = torch.sigmoid(input_reset + hidden_reset)
        update = torch.sigmoid(input_update + hidden_update)
        h = (1.0 - update) * torch.tanh(input_candidate + reset * (hidden_candidate + self.odo_gru_candidate_bias)) + update * h
        if self.odometer_integrate == "lt_pose":
            # Update the pose of the reference in the robot's yaw frame
            from forget_me_not.algorithms.modules.memory_backbones.odometer import bounded_step_torch, lt_pose_estimate_torch, lt_pose_move_torch, with_reference_step_torch

            increment = started * bounded_step_torch(self.odometer_increment_scale * self.odo_head(h), self.odometer_step_bounds)
            increment = with_reference_step_torch(increment, reference, started)
            total = lt_pose_move_torch(total, increment)
            state_out = (h, total, torch.ones_like(started))
            return torch.cat((increment, lt_pose_estimate_torch(total)), dim=-1), torch.cat(state_out, dim=-1)[None]
        if self.odometer_integrate == "pose":
            from forget_me_not.algorithms.modules.memory_backbones.odometer import bounded_step_torch, pose_estimate_torch, pose_step_torch

            increment = started * bounded_step_torch(self.odometer_increment_scale * self.odo_head(h), self.odometer_step_bounds)
            total = pose_step_torch(total, increment)
            estimate = pose_estimate_torch(total, self.odometer_start)
            return torch.cat((increment, estimate), dim=-1), torch.cat((h, total, torch.ones_like(started)), dim=-1)[None]
        increment = started * self.odometer_increment_scale * self.odo_head(h)
        total = total + increment
        estimate = total + torch.tensor(self.odometer_start, dtype=total.dtype, device=total.device)
        return torch.cat((increment, estimate), dim=-1), torch.cat((h, total, torch.ones_like(started)), dim=-1)[None]

    def _with_estimate(self, head_input, odometer_memory):
        """Append the odometer's estimate, without its gradient, to the input of the action head."""
        split = self.odometer_increment_width
        self.odometer_increments, self.odometer_estimate = odometer_memory[..., :split], odometer_memory[..., split:]
        if not getattr(self, "odometer_policy_input", True):
            return head_input
        if getattr(self, "odometer_head_mask", False):
            return torch.cat((head_input, torch.zeros_like(self.odometer_estimate, dtype=head_input.dtype)), dim=-1)
        return torch.cat((head_input, self.odometer_estimate.detach().to(head_input.dtype)), dim=-1)

    def _build_network_layer(self, module_config):
        assert self.memory_observation_indices.numel() > 0, "The selected GRU input has no observation terms."
        odometer_columns = self._build_side_odometer_settings(module_config)
        # memory_encoder: memory encoder, residual_encoder: residual encoder, module: action head
        self.memory_encoder = nn.Sequential(nn.Linear(self.memory_observation_indices.numel(), module_config.obs_encoding_dim), nn.LayerNorm(module_config.obs_encoding_dim, eps=1e-6), nn.ELU())
        if module_config.memory_combine_method == "raw":
            assert self.residual_observation_indices.numel() > 0, "The selected residual input has no observation terms."
            if module_config.share_memory_encoder:
                raise ValueError("memory_combine_method 'raw' has no residual encoder to share (share_memory_encoder)")
        elif module_config.memory_combine_method != "core":
            assert self.residual_observation_indices.numel() > 0, "The selected residual input has no observation terms."
            if module_config.share_memory_encoder:
                assert module_config.memory_input == module_config.residual_input, "Sharing the observation encoder requires matching GRU and residual inputs."
            else:
                self.residual_encoder = nn.Sequential(nn.Linear(self.residual_observation_indices.numel(), module_config.obs_encoding_dim), nn.LayerNorm(module_config.obs_encoding_dim, eps=1e-6), nn.ELU())

        self._build_memory_backbone(module_config)
        self.memory_norm = nn.LayerNorm(self.memory_dim, eps=1e-6)
        self.aux_terrain_decoder = None
        if module_config.aux_terrain_decoder:
            if self.aux_terrain_target is None:
                raise ValueError("aux_terrain_decoder needs the critic's terrain_height_samples as its target; PPO builds it from the observation manager.")
            self.aux_terrain_decoder = self._build_aux_head(module_config, self.aux_terrain_target.dim)
        if module_config.memory_combine_method == "concat":
            input_dim = module_config.obs_encoding_dim + self.memory_dim
        elif module_config.memory_combine_method == "raw":
            input_dim = self.residual_observation_indices.numel() + self.memory_dim
        elif module_config.memory_combine_method == "film":
            self.film_gamma = nn.Linear(self.memory_dim, module_config.obs_encoding_dim)
            self.film_beta = nn.Linear(self.memory_dim, module_config.obs_encoding_dim)
            input_dim = module_config.obs_encoding_dim
        else:
            input_dim = self.memory_dim
        input_dim += odometer_columns if getattr(self, "odometer_policy_input", True) else 0
        self.module = build_mlp_layer(input_dim, module_config.layer_config.hidden_dims, self.output_dim, module_config.layer_config)
        self._build_ref_skip(module_config)
        self.aux_moving_decoder = None
        if getattr(module_config, "aux_moving_decoder", False):
            if self.aux_moving_target is None or self.aux_moving_target.dim <= 0:
                raise ValueError("aux_moving_decoder needs the critic's moving_stone_state (or the term ModuleConfig.aux_moving_term names) as its target; PPO builds it from the observation manager.")
            self.aux_moving_decoder = self._build_aux_head(module_config, self.aux_moving_target.dim)
        self.aux_odometry_decoder = None
        self.aux_standing_decoder = None
        width = int(getattr(module_config, "aux_odometry_head", 0) or 0)
        if width not in (0, 1, 2):
            raise ValueError(f"aux_odometry_head is 0 (off), 1 (the forward base velocity) or 2 (forward and lateral), got {width}")
        if width:
            self.aux_odometry_decoder = nn.Linear(self.memory_dim, width)
        if getattr(module_config, "aux_standing_head", False):
            self.aux_standing_decoder = nn.Linear(self.memory_dim, 1)
        if odometer_columns:
            self._build_side_odometer_layers(module_config)
        self.aux_critic_decoder = None
        terms = tuple(getattr(module_config, "aux_critic_terms", ()) or ())
        if terms:
            target = self.aux_critic_target
            if target is None or tuple(target.names) != terms or target.dim <= 0:
                raise ValueError(f"aux_critic_terms {list(terms)} needs its target located in the critic observation (AuxCriticTarget); "
                                 "PPO builds it from the observation manager.")
            if bool(getattr(module_config, "aux_critic_mask_term", "")) != (target.mask_column >= 0):
                raise ValueError("aux_critic_mask_term and the target's mask column must come together")
            self.aux_critic_decoder = self._build_aux_head(module_config, target.dim)
        elif getattr(module_config, "aux_critic_mask_term", ""):
            raise ValueError("aux_critic_mask_term masks the critic-term head's loss; it needs aux_critic_terms")
        self.aux_touch_decoder = None
        if getattr(module_config, "aux_touch_decoder", False):
            from forget_me_not.environments.jax.tracking.touch_margins import TOUCH_GROUPS

            self.aux_touch_decoder = self._build_aux_head(module_config, len(TOUCH_GROUPS))

    def odometry_estimate_width(self) -> int:
        decoder = getattr(self, "aux_odometry_decoder", None)
        return decoder.out_features if decoder is not None else 1

    def odometry_dt(self) -> float:
        return float(self.module_config_dict.dmap_dt)

    def initial_state(self, batch_size):
        return self.hidden.new_zeros((1, batch_size, self.state_dim))

    def _encode(self, observation, features=None):
        features = self.encode_observations(observation) if features is None else features
        backbone_input = features if self.module_config_dict.memory_input == "both" else features.index_select(-1, self.memory_observation_indices)
        if getattr(self, "backbone_input_keep", None) is not None:
            backbone_input = backbone_input * self.backbone_input_keep.to(backbone_input.dtype)
        gru_features = self.memory_encoder(backbone_input)
        if self.module_config_dict.memory_combine_method == "core" or self.module_config_dict.share_memory_encoder:
            obs_features = gru_features
        elif self.module_config_dict.memory_combine_method == "raw":
            obs_features = features if self.module_config_dict.residual_input == "both" else features.index_select(-1, self.residual_observation_indices)
        else:
            obs_features = self.residual_encoder(features if self.module_config_dict.residual_input == "both" else features.index_select(-1, self.residual_observation_indices))
        return gru_features, obs_features

    def _run_backbone_step(self, x, hidden):
        if self.backbone_frame_stride > 1:
            return self._strided_backbone_step(x, hidden)
        return self._backbone_step(x, hidden)

    def _run_backbone_sequence(self, x, dones, hidden):
        if self.backbone_frame_stride > 1:
            return self._strided_backbone_sequence(x, dones, hidden)
        return self._backbone_sequence(x, dones, hidden)

    # With a stride S the memory backbone runs every S-th time step, once per camera frame.
    # The state then also holds the last memory readout and a step counter.
    def _stride_split(self, hidden):
        """Split hidden into the state of the memory backbone, the last readout and the counter."""
        backbone_dim = hidden.shape[-1] - self.memory_dim - 1
        counter = hidden[0, :, backbone_dim + self.memory_dim].round().clamp(0, self.backbone_frame_stride)
        return hidden[..., :backbone_dim], hidden[0, :, backbone_dim : backbone_dim + self.memory_dim], counter

    def _strided_backbone_step(self, x, hidden):
        backbone, held, counter = self._stride_split(hidden)
        memory, next_backbone = self._backbone_step(x, backbone)
        is_camera_frame = counter >= self.backbone_frame_stride
        memory = torch.where(is_camera_frame[:, None], memory, held.to(memory.dtype))
        next_backbone = torch.where(is_camera_frame[None, :, None], next_backbone, backbone.to(next_backbone.dtype))
        next_counter = torch.where(is_camera_frame, torch.ones_like(counter), counter + 1)
        return memory, torch.cat((next_backbone, memory[None].to(next_backbone.dtype), next_counter[None, :, None].to(next_backbone.dtype)), dim=-1)

    def _strided_backbone_sequence(self, x, dones, hidden):
        outputs = []
        for step in range(x.shape[0]):
            memory, hidden = self._strided_backbone_step(x[step], hidden)
            hidden = hidden * (~dones[step]).to(hidden.dtype)[None, :, :]
            outputs.append(memory)
        return torch.stack(outputs), hidden

    def _memory_features(self, memory):
        return F.elu(self.memory_norm(memory))

    def _combine_memory(self, memory, obs_features):
        if self.module_config_dict.memory_combine_method in ("concat", "raw"):
            return torch.cat((obs_features.to(memory.dtype) if self.module_config_dict.memory_combine_method == "raw" else obs_features, memory), dim=-1)
        if self.module_config_dict.memory_combine_method == "film":
            return obs_features * self.film_gamma(memory) + self.film_beta(memory)
        return memory

    def _head_input(self, memory, obs_features):
        memory = self._memory_features(memory)
        self.aux_terrain_prediction = None if self.aux_terrain_decoder is None else self.aux_terrain_decoder(memory)
        self.aux_moving_prediction = None if self.aux_moving_decoder is None else self.aux_moving_decoder(memory)
        decoder = getattr(self, "aux_critic_decoder", None)
        self.aux_critic_prediction = None if decoder is None else decoder(memory)
        if self.aux_odometry_decoder is not None:
            odometry = self.aux_odometry_decoder(memory)
            self.aux_odometry_prediction = odometry[..., 0] if odometry.shape[-1] == 1 else odometry
        if self.aux_standing_decoder is not None:
            self.aux_stationary_logit = self.aux_standing_decoder(memory)[..., 0]
        return self._combine_memory(memory, obs_features)

    def _side_forward(self, observation, dones, hidden):
        """Run the memory backbone and the learned odometer, a single step when dones is None."""
        features = self.encode_observations(observation)
        gru_features, obs_features = self._encode(observation, features)
        x = self.odo_encoder(self.odometer_features(features.detach()))
        if getattr(self, "odometer_mirror", False):
            x = torch.cat((x, self.odo_encoder(self.odometer_features(self.mirrored_odometer_features(observation)))), dim=-1)
        own = self.state_dim - self.odometer_side_state_dim
        backbone_hidden, odometer_hidden = hidden[..., :own], hidden[..., own:]
        reference = self.reference_step_input(observation)
        # The learned odometer runs first when the memory backbone reads its estimate (pose_code)
        pose_on = bool(getattr(self, "pose_code", ""))
        with torch.autocast(device_type=observation.device.type, enabled=False):
            if dones is None and pose_on:
                odometer_memory, next_odometer = self._side_odometer_step(x.float(), odometer_hidden.float(), reference)
                self._pose_step = odometer_memory[..., :3].detach()
                memory, next_backbone = self._run_backbone_step(gru_features.float(), backbone_hidden.float())
            elif pose_on:
                steps, batch = dones.shape[:2]
                x, next_odometer, outputs = x.float().reshape(steps, batch, -1), odometer_hidden.float(), []
                reference = None if reference is None else reference.reshape(steps, batch, -1)
                for step in range(steps):
                    output, next_odometer = self._side_odometer_step(x[step], next_odometer, None if reference is None else reference[step])
                    next_odometer = next_odometer * (~dones[step]).to(next_odometer.dtype)[None, :, :]
                    outputs.append(output)
                self._pose_steps = torch.stack(outputs)[..., :3].detach()
                odometer_memory = torch.stack(outputs).flatten(0, 1)
                memory, next_backbone = self._run_backbone_sequence(gru_features.float().reshape(steps, batch, -1), dones, backbone_hidden.float())
                memory = memory.flatten(0, 1)
            elif dones is None:
                memory, next_backbone = self._run_backbone_step(gru_features.float(), backbone_hidden.float())
                odometer_memory, next_odometer = self._side_odometer_step(x.float(), odometer_hidden.float(), reference)
            else:
                steps, batch = dones.shape[:2]
                memory, next_backbone = self._run_backbone_sequence(gru_features.float().reshape(steps, batch, -1), dones, backbone_hidden.float())
                memory = memory.flatten(0, 1)
                x, next_odometer, outputs = x.float().reshape(steps, batch, -1), odometer_hidden.float(), []
                reference = None if reference is None else reference.reshape(steps, batch, -1)
                for step in range(steps):
                    output, next_odometer = self._side_odometer_step(x[step], next_odometer, None if reference is None else reference[step])
                    next_odometer = next_odometer * (~dones[step]).to(next_odometer.dtype)[None, :, :]
                    outputs.append(output)
                odometer_memory = torch.stack(outputs).flatten(0, 1)
            features = self._with_estimate(self._head_input(memory, obs_features.float()), odometer_memory)
        return self._head(features, observation), torch.cat((next_backbone, next_odometer), dim=-1)

    def forward_step(self, observation, hidden):
        if self.odometer_side_state_dim:
            return self._side_forward(observation, None, hidden)
        gru_features, obs_features = self._encode(observation)
        if getattr(self, "pose_step_indices", None) is not None:
            self._pose_step = self.pose_step_input(observation).detach()
        with torch.autocast(device_type=observation.device.type, enabled=False):
            memory, next_hidden = self._run_backbone_step(gru_features.float(), hidden.float())
            features = self._head_input(memory, obs_features.float())
        return self._head(features, observation), next_hidden

    def forward_sequence(self, observation, dones, hidden):
        if self.odometer_side_state_dim:
            return self._side_forward(observation, dones, hidden)
        gru_features, obs_features = self._encode(observation)
        steps, batch = dones.shape[:2]
        if getattr(self, "pose_step_indices", None) is not None:
            self._pose_steps = self.pose_step_input(observation).detach().reshape(steps, batch, 3)
        with torch.autocast(device_type=observation.device.type, enabled=False):
            memory, next_hidden = self._run_backbone_sequence(gru_features.float().reshape(steps, batch, -1), dones, hidden.float())
            features = self._head_input(memory.flatten(0, 1), obs_features.float())
        return self._head(features, observation), next_hidden

    def forward(self, observation):
        if self.sequence_hidden is not None:
            return self.forward_sequence(observation, self.sequence_dones, self.sequence_hidden)[0]
        if self.hidden.shape[1] != observation.shape[0]:
            self.hidden = self.initial_state(observation.shape[0])
        actions, self.hidden = self.forward_step(observation, self.hidden)
        return actions

    def reset(self, dones=None):
        if dones is None:
            self.hidden = self.initial_state(self.hidden.shape[1])
        elif self.hidden.shape[1] > 0:
            self.hidden = self.hidden * (~dones.bool()).to(self.hidden.dtype)[None, :, None]
