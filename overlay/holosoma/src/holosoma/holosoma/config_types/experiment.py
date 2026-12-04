from __future__ import annotations

import dataclasses
import datetime
import json
from datetime import timezone
from typing import Any

import yaml
from pydantic import model_validator
from pydantic.dataclasses import dataclass
from typing_extensions import Annotated

import holosoma.config_values.action
import holosoma.config_values.algo
import holosoma.config_values.command
import holosoma.config_values.curriculum
import holosoma.config_values.logger
import holosoma.config_values.observation
import holosoma.config_values.plugin
import holosoma.config_values.randomization
import holosoma.config_values.reward
import holosoma.config_values.robot
import holosoma.config_values.scene
import holosoma.config_values.sensor
import holosoma.config_values.simulator
import holosoma.config_values.termination
import holosoma.config_values.terrain
from holosoma.config_types.action import ActionManagerCfg
from holosoma.config_types.algo import AlgoConfig
from holosoma.config_types.command import CommandManagerCfg
from holosoma.config_types.curriculum import CurriculumManagerCfg
from holosoma.config_types.logger import LoggerConfig
from holosoma.config_types.observation import ObservationManagerCfg
from holosoma.config_types.plugin import PluginConfig
from holosoma.config_types.randomization import RandomizationManagerCfg
from holosoma.config_types.reward import RewardManagerCfg
from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.scene import SceneConfig
from holosoma.config_types.sensor import CameraSensorConfig
from holosoma.config_types.simulator import SimulatorConfig
from holosoma.config_types.termination import TerminationManagerCfg
from holosoma.config_types.terrain import TerrainManagerCfg
from holosoma.utils.config_registry import UseRegistry


def now_timestamp() -> str:
    return datetime.datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")


@dataclass(frozen=True)
class NightlyConfig:
    iterations: int
    metrics: dict[str, list[float | str]]


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for training execution and evaluation."""

    # Simulation settings
    headless: bool = True
    """Run simulation without rendering."""

    torch_deterministic: bool = False
    """Enable PyTorch deterministic mode."""

    multigpu: bool = False
    """Enable multi-GPU training."""

    # Environment settings
    num_envs: int = 4096
    """Number of parallel environments."""

    seed: int = 42
    """Random seed for reproducibility."""

    # Checkpoint settings
    checkpoint: str | None = None
    """Path to checkpoint for resuming training."""

    init_checkpoint: str | None = None
    """Checkpoint to start from: a path or wandb://entity/project/run_id/model_<it>.pt."""

    num_envs_schedule: tuple[tuple[int, int], ...] | None = None
    """Pairs (iteration, num_envs): from that iteration on, the run uses that many environments."""

    num_envs_schedule_lr: str = "constant"
    """Learning rates follow the number of environments: "constant", "sqrt" or "linear"."""

    num_envs_trigger: tuple[int, ...] | None = None
    """Increasing numbers of environments. The run takes the next one each time the rule fires."""

    num_envs_trigger_rule: str = "plateau"
    """Rule for the next step: "pace", "plateau" or "above"."""

    num_envs_trigger_metric: str = "Env/corridor_difficulty"

    num_envs_trigger_window: int = 200
    """Number of iterations over which the plateau rule measures the rise of the metric."""

    num_envs_trigger_fraction: float = 0.25
    """The plateau rule fires when the rise falls below this fraction of the largest rise."""

    num_envs_trigger_threshold: float = 0.05
    """The plateau rule waits for a rise above this value. The "above" rule fires at this value."""

    num_envs_trigger_pace: float = 0.025
    """The pace rule fires when the metric rises by less than this per reference hour."""

    num_envs_trigger_pace_window: int = 500

    num_envs_trigger_pace_level: float = 0.2
    """The pace rule is active only above this value of the metric."""

    num_envs_trigger_pace_reference_seconds: float | None = None
    """Seconds per iteration on one GPU. The pace threshold is scaled by the speed-up over it."""

    lr_drop_trigger: tuple[float, ...] | None = None
    """Decreasing learning-rate factors. The run takes the next one each time the rule fires."""

    num_envs_trigger_hour_factor: float | None = None
    """Divisor that turns the hours of this run into reference hours. None uses the device kind."""

    # Logging settings
    project: str = "default_project"
    """Project name for logging. `logger.project` takes precedence if set."""

    name: str = "run"
    """Run name for logging. `logger.name` takes precedence if set."""

    # Evaluation settings
    max_eval_steps: int | None = None
    """Maximum number of evaluation steps (None for unlimited)."""

    export_onnx: bool = True
    """Export policy as ONNX model."""


@dataclass(frozen=True)
class EvalOverridesConfig:
    headless: bool = False
    num_envs: int = 1
    disable_logger: bool = True
    max_episode_length_s: float = 100000.0
    randomize_tiles: bool = False
    """Use deterministic spawn at tile (0,0) for reproducible evaluation."""
    xy_offset_range: float = 0.0
    """Disable XY offset for deterministic spawn position."""


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration used by the Tyro CLI."""

    env_class: str = "holosoma.envs.locomotion.locomotion_manager.LeggedRobotLocomotionManager"

    training: TrainingConfig = TrainingConfig()
    algo: Annotated[AlgoConfig, UseRegistry(holosoma.config_values.algo.ALGO_REGISTRY)] = (
        holosoma.config_values.algo.ppo
    )
    simulator: Annotated[SimulatorConfig, UseRegistry(holosoma.config_values.simulator.SIMULATOR_REGISTRY)] = (
        holosoma.config_values.simulator.isaacgym
    )
    terrain: Annotated[TerrainManagerCfg, UseRegistry(holosoma.config_values.terrain.TERRAIN_REGISTRY)] = (
        holosoma.config_values.terrain.terrain_locomotion_plane
    )
    scene: Annotated[SceneConfig, UseRegistry(holosoma.config_values.scene.SCENE_REGISTRY)] = (
        holosoma.config_values.scene.empty
    )
    # Mounted cameras, declared per-key on the CLI as ``--sensor.<name>:<variant>`` (resolved from
    # CAMERA_REGISTRY), optionally with per-key field overrides (e.g. ``--sensor.<name>.width 224``).
    # The dict key becomes the sensor name. Empty by default (no cameras).
    sensor: dict[str, Annotated[CameraSensorConfig, UseRegistry(holosoma.config_values.sensor.CAMERA_REGISTRY)]] = (
        dataclasses.field(default_factory=dict)
    )
    # Plugins, declared per-key as ``plugin.<key>:<variant>`` (resolved from PLUGIN_REGISTRY),
    # optionally with per-key field overrides. Includes the camera-frame egress sinks (ROS2 publish,
    # viz window, video record) and any custom plugin. Installed in ``BaseSimulator.__init__``.
    plugin: dict[str, Annotated[PluginConfig, UseRegistry(holosoma.config_values.plugin.PLUGIN_REGISTRY)]] = (
        dataclasses.field(default_factory=dict)
    )
    observation: Annotated[
        ObservationManagerCfg | None, UseRegistry(holosoma.config_values.observation.OBSERVATION_REGISTRY)
    ] = holosoma.config_values.observation.none
    action: Annotated[ActionManagerCfg | None, UseRegistry(holosoma.config_values.action.ACTION_REGISTRY)] = (
        holosoma.config_values.action.none
    )
    reward: Annotated[RewardManagerCfg | None, UseRegistry(holosoma.config_values.reward.REWARD_REGISTRY)] = (
        holosoma.config_values.reward.none
    )
    termination: Annotated[
        TerminationManagerCfg | None, UseRegistry(holosoma.config_values.termination.TERMINATION_REGISTRY)
    ] = holosoma.config_values.termination.none
    randomization: Annotated[
        RandomizationManagerCfg | None, UseRegistry(holosoma.config_values.randomization.RANDOMIZATION_REGISTRY)
    ] = holosoma.config_values.randomization.none
    command: Annotated[CommandManagerCfg | None, UseRegistry(holosoma.config_values.command.COMMAND_REGISTRY)] = (
        holosoma.config_values.command.none
    )
    curriculum: Annotated[
        CurriculumManagerCfg | None, UseRegistry(holosoma.config_values.curriculum.CURRICULUM_REGISTRY)
    ] = holosoma.config_values.curriculum.none
    robot: Annotated[RobotConfig, UseRegistry(holosoma.config_values.robot.ROBOT_REGISTRY)] = (
        holosoma.config_values.robot.g1_29dof
    )
    logger: Annotated[LoggerConfig, UseRegistry(holosoma.config_values.logger.LOGGER_REGISTRY)] = (
        holosoma.config_values.logger.disabled
    )
    nightly: NightlyConfig | None = None

    eval_overrides: EvalOverridesConfig = EvalOverridesConfig()

    robot_profile: str | None = None
    """Name or yaml path of the robot profile that fills the '@robot:<key>' values."""

    @model_validator(mode="before")
    @classmethod
    def _robot_profile_references(cls, data: Any) -> Any:
        from holosoma import robot_profile

        return robot_profile.resolve_init_data(data)

    def __post_init__(self) -> None:
        from holosoma.config_types import legacy_stool

        legacy_stool.retire(self)

    def get_nightly_config(self) -> ExperimentConfig:
        if self.nightly is None:
            raise ValueError("nightly config is missing.")

        return dataclasses.replace(
            self,
            algo=dataclasses.replace(
                self.algo,
                config=dataclasses.replace(  # type: ignore[arg-type]
                    self.algo.config,
                    num_learning_iterations=self.nightly.iterations,
                ),
            ),
        )

    def get_eval_config(self) -> ExperimentConfig:
        # Create eval spawn config with overrides
        eval_spawn_cfg = dataclasses.replace(
            self.terrain.terrain_term.spawn,
            randomize_tiles=self.eval_overrides.randomize_tiles,
            xy_offset_range=self.eval_overrides.xy_offset_range,
        )
        algo = self.algo
        if getattr(algo.config, "teacher_coef", 0.0) > 0.0 or getattr(algo.config, "teacher_checkpoint", None) is not None:
            algo = dataclasses.replace(algo, config=dataclasses.replace(algo.config, teacher_coef=0.0, teacher_checkpoint=None))  # type: ignore[arg-type]
        if getattr(algo.config, "actor_surrogate_coef", 1.0) != 1.0 or getattr(algo.config, "deterministic_rollout", False):
            algo = dataclasses.replace(algo, config=dataclasses.replace(algo.config, actor_surrogate_coef=1.0, deterministic_rollout=False))  # type: ignore[arg-type]

        return dataclasses.replace(
            self,
            algo=algo,
            terrain=dataclasses.replace(
                self.terrain,
                terrain_term=dataclasses.replace(
                    self.terrain.terrain_term,
                    spawn=eval_spawn_cfg,
                ),
            ),
            simulator=dataclasses.replace(
                self.simulator,
                config=dataclasses.replace(
                    self.simulator.config,
                    sim=dataclasses.replace(
                        self.simulator.config.sim,
                        max_episode_length_s=self.eval_overrides.max_episode_length_s,
                    ),
                ),
            ),
            training=dataclasses.replace(
                self.training,
                headless=self.eval_overrides.headless,
                num_envs=self.eval_overrides.num_envs,
                # Training-only fields
                init_checkpoint=None,
                num_envs_schedule=None,
                num_envs_schedule_lr="constant",
                num_envs_trigger=None,
                lr_drop_trigger=None,
            ),
            logger=holosoma.config_values.logger.disabled if self.eval_overrides.disable_logger else self.logger,
        )

    def save_config(self, path: str) -> None:
        with open(path, "w") as file:
            yaml.safe_dump(self.to_serializable_dict(), file)

    def to_serializable_dict(self) -> dict:
        """Return a JSON-friendly representation of the config."""
        # Directly using yaml.safe_dump does not handle string enums properly,
        # so round-trip through JSON to coerce typing objects into primitives.
        result = json.loads(json.dumps(dataclasses.asdict(self)))
        from holosoma.config_types.omitted import omit_defaults

        omit_defaults(self, result)
        return result
