from __future__ import annotations

from dataclasses import field
from typing import Any, List, Literal, Union

from pydantic.dataclasses import dataclass


@dataclass(frozen=True)
class OptimizerConfig:
    """Configuration for optimizer settings."""

    _target_: str
    """Target optimizer class (e.g., torch.optim.AdamW)."""

    weight_decay: float = 0.001
    """Weight decay parameter for the optimizer."""


@dataclass(frozen=True)
class LayerConfig:
    """Configuration for neural network layer settings."""

    hidden_dims: List[int] = field(default_factory=lambda: [512, 256, 128])
    """List of hidden layer dimensions."""

    activation: str = "ELU"
    """Activation function name."""

    dropout_prob: float = 0.0
    """Dropout probability."""

    use_layer_norm: bool = False
    """Whether to use layer normalization."""

    encoder_activation: str = "ELU"
    """Activation function name for encoder layers."""

    encoder_output_dim: int | None = None
    """Output dimension for encoder. Only used for encoder modules."""

    encoder_hidden_dims: List[int] | None = None
    """Hidden dimensions for encoder. Only used for encoder modules."""

    encoder_input_name: str = ""
    """Input name for encoder. Only used for encoder modules."""

    input_channels: int = 1
    """Number of input channels. Only used for CNN modules."""

    input_height: int = 1
    """Height of input feature maps. Only used for CNN modules."""

    input_width: int = 1
    """Width of input feature maps. Only used for CNN modules."""

    hidden_channels: tuple[int, ...] | None = None
    """Hidden channel dimensions. Only used for CNN modules."""

    kernel_size: int | tuple[int, ...] = 3
    """Kernel size for convolutions. Only used for CNN modules."""

    stride: int | tuple[int, ...] = 1
    """Stride for convolutions. Only used for CNN modules."""

    padding: str | int | tuple[str | int, ...] = "same"
    """Padding mode for convolutions. Only used for CNN modules."""

    module_input_name: tuple[str, ...] = ()
    """Input names for module. Only used for encoder modules."""


@dataclass(frozen=True)
class OdometerConfig:
    """Configuration for the learned odometer, which estimates the robot's planar motion."""

    hidden_dim: int = 256
    encoding_dim: int = 256
    increment_scale: float = 0.01
    """The output of the odometer times this value is the change per time step."""
    sum_coef: float = 10.0
    """Weight of the squared error of the summed estimate."""
    increment_coef: float = 1.0
    """Weight of the squared error of the increments, in units of increment_scale."""
    target: str = "lt"
    """Estimated pose: "lt" relative to the reference, "s_home_goal" relative to start and goal."""
    position_scale_m: float = 10.0
    goal_start_m: float = 5.0
    """Distance of the goal straight ahead in the start value of the "s_home_goal" estimate."""
    integrate: str = "sum"
    """How the estimate is built: "sum" of the increments, or "pose" composed of planar steps."""
    pose_step_max_m: float = 0.1
    pose_step_max_rad: float = 0.4
    start: str = "home"
    """Start of the estimate: "home" for the start value, "pose" for the true pose of the robot."""
    core: str = "gru"
    """Memory backbone of the actor that holds the odometer: "gru" or "transformer_xl"."""
    policy_input: bool = True
    """Feed the estimate to the action head through a stop-gradient. False makes it a target."""
    reference_step: str = "learned"
    """Source of the reference's own step in the pose form: "learned", "reference" or "none"."""
    yaw_from_gyro: bool = False
    """Compute the heading change from the gyro, the gravity direction and the waist joints."""
    gyro_dt_s: float = 0.02
    gyro_obs_scale: float = 0.25
    """Scale of the observation base_ang_vel. The odometer divides the observation by it."""
    gyro_term: str = "base_ang_vel"
    """Observation with the angular velocity: "base_ang_vel" or "base_ang_vel_step_mean"."""
    gyro_waist_dofs: List[int] = field(default_factory=lambda: [12, 13, 14])
    """Indices of the waist yaw, roll and pitch joints in the observation dof_pos."""
    gyro_bias_bound_deg_s: float = 0.0
    mirror_equivariant: bool = False
    input_terms: tuple[str, ...] = ()
    """Observation terms that the odometer reads. Empty reads all of them."""
    step_base: str = "learned"
    """Base of the robot's own step: "learned", or "leg_kin" for the term leg_kinematics_step."""
    camera_input: bool = True
    head_mask: bool = False
    """Hide the estimate from the action head. The odometer still trains on its own loss."""


@dataclass(frozen=True)
class ModuleConfig:
    """Configuration for neural network modules."""

    type: str
    """Module type (e.g., MLP)."""

    input_dim: List[str] = field(default_factory=list)
    """Input dimension specification."""

    output_dim: List[str | int] = field(default_factory=list)
    """Output dimension specification."""

    layer_config: LayerConfig = field(default_factory=LayerConfig)
    """Layer configuration settings."""

    observation_encoders: dict[str, list[int]] = field(default_factory=dict)
    """Layer widths of the encoder of each listed observation term. Other terms pass unchanged."""

    observation_encoder_type: Literal["MLP", "CNN"] = "MLP"
    """Encoder of the listed observation terms. A term with a CNN encoder must have a grid_shape."""

    observation_encoder_cnn_channels: list[int] = field(default_factory=lambda: [4, 8])

    observation_encoder_cnn_strides: list[int] | None = None

    observation_encoder_checkpoint_size: int | None = None
    """Recompute the CNN activations in chunks of this size in the backward pass to save memory."""

    obs_encoding_dim: int = 128
    """Width of the memory encoder and of the residual encoder."""

    gru_hidden_dim: int = 64

    gru_down_projection_dim: int = 0
    """Width of a linear projection of the GRU or LSTM output. 0 uses the hidden state itself."""

    gru_backend: Literal["loop", "native"] = "native"
    """GRU implementation: "native" is the CUDA GRU, "loop" is an explicit loop."""

    memory_input: Literal["proprioception", "exteroception", "both"] = "both"
    """Inputs of the memory backbone. Height samples are exteroception, all else proprioception."""

    residual_input: Literal["proprioception", "exteroception", "both"] = "both"

    memory_combine_method: Literal["concat", "film", "core", "raw"] = "concat"
    """How the action head combines the two inputs. "core" uses the memory readout alone."""

    share_memory_encoder: bool = False
    """Share the observation projection between the memory encoder and the residual encoder."""

    window_length: int = 8
    """History window: number of past observations, without the current one."""

    window_hidden_dim: int = 64

    window_offsets: list[int] | None = None
    """History window: distinct offsets in time steps. None keeps the last window_length ones."""

    window_read_sigma_scale: float = 1.0
    """Factor on the initial width of the soft reads."""

    window_soft_reads: bool = False
    """Read the history window at learned offsets with Gaussian weights. Needs window_offsets."""

    window_interp_reads: bool = False
    """Read the history window at learned offsets by linear interpolation. Needs window_offsets."""

    window_interp_max_offset: float | None = None
    """Largest learned offset in time steps. None means max(window_offsets) + 0.5."""

    mamba_d_model: int = 128

    mamba_num_layers: int = 1

    mamba_expand: int = 2

    mamba_state_dim: int = 8

    mamba_conv_kernel: int = 4

    mamba_down_projection_dim: int = 16

    mamba_head_dim: int = 64
    """Channels per head. mamba_d_model * mamba_expand must be a multiple of it."""

    mamba_dt_min: float = 1e-3

    mamba_dt_max: float = 1e-1

    deltanet_d_model: int = 128

    deltanet_num_layers: int = 2

    deltanet_nhead: int = 1

    deltanet_dim_feedforward: int = 256

    deltanet_down_projection_dim: int = 64

    deltanet_beta_scale: float = 1.0
    """Factor on the write strength. 2.0 allows negative eigenvalues."""

    dmap_dt: float = 0.02
    """Seconds per time step, used by the loss of aux_odometry_closure_coef."""

    txl_num_layers: int = 6

    txl_d_model: int = 256

    txl_nhead: int = 8

    txl_dim_feedforward: int = 1024

    txl_memory_length: int = 128
    """Number of entries in the memory of the Transformer-XL."""

    txl_down_projection_dim: int = 64
    """Width of the memory readout of the Transformer-XL."""

    txl_init_std: float | None = None
    """Standard deviation of a normal weight initialization. None keeps the orthogonal one."""

    txl_frame_stride: int = 1
    """Time steps per entry. The Transformer-XL runs once per entry and then holds its readout."""

    backbone_frame_stride: int = 1
    """The same stride for the other memory backbones (GRU, LSTM, DeltaNet, Mamba-2)."""

    txl_long_term_stride: int = 1
    """With a stride R of 2 or more, only every R-th entry that leaves the recent entries stays."""

    txl_recent_entries: int = 0
    """Number of recent entries. 0 when txl_long_term_stride is 1."""

    txl_long_term_pool: Literal["sample", "mean", "attn"] = "sample"
    """Long-term entry: "sample" is one of R entries, "mean" their mean, "attn" a learned mean."""

    txl_long_term_scales: str = ""
    """Groups of long-term entries as <count>x<stride>, nearest first, for example 80x4,80x16."""

    txl_entry_selection: str = ""
    """Selection of the long-term entries. "attention_score" is the attention-based selection of
    Forget-Me-Not, "fifo" removes the oldest entry and "learned" uses a learned score."""

    txl_replay_masks: bool = False
    """Use the removals of entries from the rollout again in the policy update (replay masks)."""

    txl_pose_code: str = ""
    """Pose tag of the entries: "logit" in the attention logits, "logit+read" also in the read."""

    txl_age_head: bool = False
    """Feed the attention-weighted mean age of the entries and its spread to the action head."""

    txl_age_head_code: str = "linear"
    """Encoding of that mean age: "linear" or "log"."""

    txl_age_code: str = "sine"
    """Age encoding of the entries: "sine", "log_far" (log of the age for the long-term entries) or
    "log_rel" (log of the age minus a learned age offset)."""

    txl_pose_tag: str = ""
    """Features of the pose tag: empty for 16 features, "long" for 24 with longer wavelengths."""

    txl_pose_step_term: str = ""
    """Observation term with the true robot displacement for the critic's pose tags."""




    txl_attention_score_half_life_entries: int | None = None
    """Half-life of the attention score in entries. None uses the size of the memory."""


    txl_gru_gate: bool = False
    """Replace the two residual additions of each block by GRU gates (GTrXL)."""

    aux_terrain_decoder: bool = False
    """Add an auxiliary head that predicts the height samples from the memory readout."""

    aux_terrain_hidden_dim: int = 0
    """Width of a hidden layer in that head. 0 keeps one linear layer."""

    aux_moving_decoder: bool = False
    """Add an auxiliary head that predicts the offset and velocity of the moving stones."""

    aux_moving_term: str = "moving_stone_state"
    """Privileged observation term that is the target of that head."""

    aux_odometry_head: int = 0
    """Auxiliary head for the linear velocity: 1 predicts forward, 2 also sideways, 0 is off."""

    aux_standing_head: bool = False

    aux_critic_terms: tuple[str, ...] = ()
    """Privileged observation terms that an auxiliary head predicts from the memory readout."""

    aux_touch_decoder: bool = False
    """Add an auxiliary head that predicts a collision within aux_touch_window_steps time steps."""

    aux_critic_mask_term: str = ""
    """Privileged term whose value above 0.5 marks the samples of the aux_critic_terms loss."""

    ref_skip_terms: list[str] | None = None
    """Observation terms that go straight to the action head through a linear map."""

    backbone_input_exclude_terms: list[str] | None = None
    """Observation terms that are set to zero in the input of the memory backbone."""

    odometer: OdometerConfig | None = None

    min_noise_std: float | None = None
    """Minimum noise standard deviation."""

    max_noise_std: float | None = None

    mean_clip: float | None = None
    """Limit on the absolute value of the action mean, also in deterministic inference."""

    min_mean_noise_std: float | None = None
    """Minimum mean noise standard deviation."""


@dataclass(frozen=True)
class PPOModuleDictConfig:
    """Configuration for PPO module dictionary."""

    actor: ModuleConfig
    """Actor module configuration."""

    critic: ModuleConfig
    """Critic module configuration."""


@dataclass(frozen=True)
class PPOConfig:
    """Configuration for PPO algorithm."""

    module_dict: PPOModuleDictConfig
    """PPO module configurations (actor, critic)."""

    backend: Literal["torch", "jax"] = "torch"

    jax_gradient_microbatches: int = 1
    """Split each minibatch into this many chunks and accumulate their gradients for one step."""

    jax_gru_unroll: int = 4

    jax_memory_fraction: float = 0.4
    """Share of the GPU memory that JAX may use when XLA_PYTHON_CLIENT_MEM_FRACTION is unset."""

    num_learning_epochs: int = 8
    """Number of learning epochs per update."""

    bf16_mixed_precision: bool = False
    """Compute the networks in bfloat16. Losses, returns and stored observations stay in float32."""

    fused_optimizer: bool = True

    cnn_channels_last: bool = False

    compile_mode: Literal["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"] | None = None
    """Mode of torch.compile for inference and losses. None keeps eager execution."""

    num_mini_batches: int = 16
    """Number of mini-batches per epoch."""

    clip_param: float = 0.1
    """PPO clipping parameter."""

    clip_param_outer: float | None = 1.0
    """Second, wider bound on the probability ratio. None removes it."""

    gamma: float = 0.99
    """Discount factor for future rewards."""

    lam: float = 0.7
    """GAE lambda parameter."""

    value_loss_coef: float = 0.5
    """Value loss coefficient."""

    entropy_coef: float = 0.004
    """Entropy coefficient for exploration."""

    actor_learning_rate: float = 4e-4
    """Starting learning rate for actor network."""

    actor_learning_rate_end: float = 1e-5
    """Actor learning rate at the end of the cosine schedule."""

    actor_optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(_target_="torch.optim.Adam", weight_decay=0.0))
    """Actor optimizer configuration."""

    critic_learning_rate: float = 4e-4
    """Starting learning rate for critic network."""

    critic_learning_rate_end: float = 1e-5
    """Critic learning rate at the end of the cosine schedule."""

    critic_optimizer: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(_target_="torch.optim.Adam", weight_decay=0.0))
    """Critic optimizer configuration."""

    max_grad_norm: float = 3.0
    """Maximum gradient norm for clipping."""

    lr_schedule_iterations: int | None = None
    """Iterations of the cosine learning-rate schedule. None uses num_learning_iterations."""

    kl_rollback_threshold: float | None = None
    """Restore the previous actor and optimizer if the mean KL divergence exceeds this."""

    kl_rollback_max_streak: int | None = None

    use_symmetry: bool = False
    """Whether to augment the minibatches with mirrored transitions."""

    symmetry_replace: float | None = None
    """Probability that a sample is replaced by its mirror. None appends the mirrored minibatch."""

    noise_std_bound: Literal["clamp", "project"] = "clamp"
    """Apply the noise bounds by "clamp" in the forward pass or by "project" after each step."""

    critic_memory: Literal["copy_actor", "copy_actor_raw"] | None = None
    """Give the critic its own memory backbone, a copy of the actor's. None keeps an MLP critic."""

    critic_memory_tag: Literal["true_step"] | None = None
    """Pose tags of the critic's memory: "true_step" uses the true robot displacements."""

    aux_terrain_coef: float = 0.0

    aux_odometry_coef: float = 0.0

    aux_odometry_closure_coef: float = 0.0
    """Weight of the loss on the summed error of the velocity head, in meters."""

    aux_moving_coef: float = 0.0

    aux_terrain_hide_from_critic: bool = False
    """Set the height samples to zero in the critic input, so they are a target only."""

    aux_moving_clip_log: str | None = None
    """Privileged one-hot term over the motion clips. With it the head error is logged per clip."""

    aux_stationary_coef: float = 0.0
    """Weight of the loss of aux_standing_head."""

    aux_critic_coef: float = 0.0
    """Weight of the loss of aux_critic_terms."""

    aux_touch_coef: float = 0.0

    aux_touch_pos_weight: float = 25.0
    """Weight of the positive samples in the cross-entropy of aux_touch_decoder."""

    aux_touch_window_steps: int = 50

    teacher_checkpoint: str | None = None
    """Frozen teacher: a local model_*.pt or wandb://entity/project/run_id/model_*.pt."""

    teacher_coef: float = 0.0
    """Weight of the squared distance between the student's action mean and the teacher's action."""

    actor_surrogate_coef: float = 1.0

    deterministic_rollout: bool = False

    store_observations_fp16: bool = True

    num_steps_per_env: int = 128
    """Number of steps per environment."""

    save_interval: int = 100
    """Interval for saving model checkpoints."""

    load_optimizer: bool = True
    """Whether to load optimizer state."""

    init_noise_std: float = 1.0
    """Initial noise standard deviation."""

    num_learning_iterations: int = 20000
    """Total number of learning iterations."""

    init_at_random_ep_len: bool = True
    """Whether to initialize at random episode length."""

    empirical_normalization: bool = False
    """Whether to apply empirical normalization to actor and critic observations."""

    eval_callbacks: Any = None
    """Evaluation callbacks configuration."""



@dataclass(frozen=True)
class FastSACConfig:
    num_learning_iterations: int = 25000
    """total timesteps of the experiments"""

    critic_learning_rate: float = 3e-4
    """the learning rate of the critic"""

    actor_learning_rate: float = 3e-4
    """the learning rate for the actor"""

    alpha_learning_rate: float = 3e-4
    """the learning rate for the alpha"""

    buffer_size: int = 1024
    """the replay memory buffer size per environment"""

    num_steps: int = 1
    """the number of steps to use for the multi-step return"""

    gamma: float = 0.97
    """the discount factor gamma"""

    tau: float = 0.125
    """target smoothing coefficient (default: 0.005)"""

    batch_size: int = 8192
    """the batch size of sample from the replay memory"""

    learning_starts: int = 10
    """timestep to start learning"""

    policy_frequency: int = 4
    """the frequency of training policy (delayed)"""

    num_updates: int = 8
    """the number of updates to perform per step"""

    target_entropy_ratio: float = 0.0
    """the ratio of the target entropy to the number of actions"""

    num_atoms: int = 101
    """the number of atoms"""

    v_min: float = -20.0
    """the minimum value of the support"""

    v_max: float = 20.0
    """the maximum value of the support"""

    critic_hidden_dim: int = 768
    """the hidden dimension of the critic network"""

    actor_hidden_dim: int = 512
    """the hidden dimension of the actor network"""

    use_symmetry: bool = False
    """whether to use symmetry"""

    alpha_init: float = 0.001
    """the initial value of the alpha"""

    use_autotune: bool = True
    """whether to use autotune for the alpha"""

    use_tanh: bool = True
    """whether to use tanh for the action"""

    log_std_max: float = 0.0
    """the maximum value of the log std"""

    log_std_min: float = -5.0
    """the minimum value of the log std"""

    compile: bool = True
    """whether to use torch.compile."""

    obs_normalization: bool = True
    """whether to enable observation normalization"""

    use_layer_norm: bool = True
    """whether to use layer normalization"""

    num_q_networks: int = 2
    """number of Q-networks to ensemble"""

    max_grad_norm: float = 0.0
    """the maximum gradient norm"""

    amp: bool = True
    """whether to use amp"""

    amp_dtype: str = "bf16"
    """the dtype of the amp"""

    weight_decay: float = 0.001
    """the weight decay of the optimizer"""

    save_interval: int = 1000
    """the interval to save the model"""

    logging_interval: int = 100
    """the interval to log the metrics"""

    encoder_obs_key: str = "perception_obs"
    """the key of the encoder observation. only valid if use_cnn_encoder is True"""

    encoder_obs_shape: tuple[int, int, int] = (1, 13, 9)
    """the shape of the encoder observation. only valid if use_cnn_encoder is True"""

    use_cnn_encoder: bool = False
    """whether to use CNN for the encoder"""

    actor_obs_keys: List[str] = field(default_factory=lambda: ["actor_obs"])
    critic_obs_keys: List[str] = field(default_factory=lambda: ["critic_obs"])

    eval_callbacks: Any = None
    """Evaluation callbacks configuration."""


@dataclass(frozen=True)
class PPOAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: PPOConfig
    """Algorithm-specific configuration."""


@dataclass(frozen=True)
class FastSACAlgoConfig:
    """Configuration for algorithm wrapper."""

    _target_: str
    """Target algorithm class."""

    _recursive_: bool
    """Whether to recursively instantiate."""

    config: FastSACConfig
    """Algorithm-specific configuration."""


AlgoInitConfig = Union[PPOConfig, FastSACConfig]

AlgoConfig = Union[PPOAlgoConfig, FastSACAlgoConfig]
