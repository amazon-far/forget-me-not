from __future__ import annotations

import copy
import dataclasses
import os
from typing import Any, Sequence

import torch
from loguru import logger


NORMALIZER_EPS = 1e-2
OWN_GROUP_PREFIX = "teacher/"


@dataclasses.dataclass(frozen=True)
class TermColumns:
    group: str
    name: str
    start: int
    stop: int
    history: int
    cfg: Any


@dataclasses.dataclass(frozen=True)
class TeacherTerm:
    name: str
    critic: tuple[int, int]  # [start, stop) columns
    teacher: tuple[int, int]  # [start, stop) columns


@dataclasses.dataclass(frozen=True)
class TeacherObservationMap:
    terms: tuple[TeacherTerm, ...]
    critic_dim: int

    @property
    def teacher_dim(self) -> int:
        return sum(term.teacher[1] - term.teacher[0] for term in self.terms)

    @property
    def indices(self) -> tuple[int, ...]:
        """Return the critic column of every teacher input, in the teacher's order."""
        return tuple(column for term in self.terms for column in range(*term.critic))

    @property
    def runs(self) -> tuple[tuple[int, int], ...]:
        """Return indices as contiguous [start, stop) slices of the critic observation."""
        runs: list[tuple[int, int]] = []
        for term in self.terms:
            start, stop = term.critic
            if runs and runs[-1][1] == start:
                runs[-1] = (runs[-1][0], stop)
            else:
                runs.append((start, stop))
        return tuple(runs)

    def describe(self) -> str:
        return ", ".join(f"{term.name} critic[{term.critic[0]}:{term.critic[1]}] "
                         f"-> teacher[{term.teacher[0]}:{term.teacher[1]}]" for term in self.terms)


@dataclasses.dataclass
class Teacher:
    source: str
    actor: Any
    observation_map: TeacherObservationMap
    normalizer: tuple[torch.Tensor, torch.Tensor] | None = None  # (mean, std + eps)
    bf16: bool = False
    config: Any = None
    run: str | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self):
        device = next(self.actor.parameters()).device
        self.index = torch.tensor(self.observation_map.indices, dtype=torch.long, device=device)

    @property
    def recurrent(self) -> bool:
        from forget_me_not.algorithms.modules.memory import MemoryModule

        return isinstance(getattr(self.actor, "actor_module", None), MemoryModule)

    def observation(self, critic_obs: torch.Tensor) -> torch.Tensor:
        observation = critic_obs.index_select(-1, self.index)
        if self.normalizer is not None:
            mean, denominator = self.normalizer
            observation = (observation - mean) / denominator
        return observation

    @torch.no_grad()
    def act(self, critic_obs: torch.Tensor) -> torch.Tensor:
        if self.recurrent:
            raise NotImplementedError("a recurrent teacher's action depends on its memory of the episode: it labels whole rollouts "
                                      "(forget_me_not.algorithms.ppo.jax_ppo.JaxPPO.teacher_actions, the JAX-environment driver), not single states")
        return self.actor.act_inference({"actor_obs": self.observation(critic_obs)})


def group_layout(manager: Any, group_names: Sequence[str]) -> dict[str, TermColumns]:
    layout: dict[str, TermColumns] = {}
    offset = 0
    for group_name in group_names:
        group = manager.cfg.groups[group_name]
        if not group.concatenate:
            raise ValueError(f"observation group {group_name} is not concatenated; the teacher reads a flat critic observation")
        # The observation manager concatenates the terms of a group in alphabetical order.
        for term_name in sorted(group.terms):
            term_cfg = group.terms[term_name]
            width = manager._compute_term(group_name, term_name, term_cfg).shape[-1] * group.history_length
            if term_name in layout:
                raise ValueError(f"observation term {term_name} is in both {layout[term_name].group} and {group_name}")
            layout[term_name] = TermColumns(group_name, term_name, offset, offset + width, group.history_length, term_cfg)
            offset += width
    return layout


def teacher_observation_map(teacher_observation: Any, teacher_actor: Any, manager: Any, critic_obs_keys: Sequence[str]) -> tuple[TeacherObservationMap, tuple[str, ...]]:
    """Find the columns of the student's critic observation that the teacher's actor reads."""
    critic = group_layout(manager, critic_obs_keys)
    critic_dim = max((columns.stop for columns in critic.values()), default=0)
    problems: list[str] = []
    notes: list[str] = []
    terms: list[TeacherTerm] = []
    if teacher_observation.clip_observations != manager.cfg.clip_observations:
        problems.append(f"clip_observations: the teacher's is {teacher_observation.clip_observations}, the student's {manager.cfg.clip_observations}")
    offset = 0
    for group_name in teacher_actor.input_dim:
        group = teacher_observation.groups.get(group_name)
        if group is None:
            problems.append(f"the teacher's actor reads group {group_name}, which its observation config does not define")
            continue
        if not group.concatenate:
            problems.append(f"the teacher's group {group_name} is not concatenated")
        if group.history_length != 1:
            problems.append(f"the teacher's group {group_name} has history_length {group.history_length}; only 1 is supported")
        for term_name in sorted(group.terms):
            term_cfg = group.terms[term_name]
            source = critic.get(term_name)
            if source is None:
                problems.append(f"{term_name}: the teacher reads it, the student's critic ({', '.join(critic_obs_keys)}) does not observe it")
                continue
            for field in ("func", "params", "scale", "clip"):
                student_value, teacher_value = getattr(source.cfg, field), getattr(term_cfg, field)
                if student_value != teacher_value:
                    problems.append(f"{term_name}.{field}: the teacher's is {teacher_value!r}, the student's critic's {student_value!r}")
            if source.history != 1:
                problems.append(f"{term_name}: the student's critic group {source.group} has history_length {source.history}; only 1 is supported")
            if group.enable_noise and term_cfg.noise > 0.0:
                notes.append(f"{term_name}: the teacher was trained with noise U(+-{term_cfg.noise}), the critic's copy is noise-free")
            width = source.stop - source.start
            terms.append(TeacherTerm(term_name, (source.start, source.stop), (offset, offset + width)))
            offset += width
    if problems:
        raise ValueError("cannot feed the teacher from the student's critic observation:\n  " + "\n  ".join(problems))
    return TeacherObservationMap(tuple(terms), critic_dim), tuple(notes)


def check_action_space(teacher_config: Any, teacher_actions: int, env: Any, num_actions: int) -> None:
    problems = []
    if teacher_actions != num_actions:
        problems.append(f"the teacher has {teacher_actions} actions, the student {num_actions}")
    if teacher_config.action != env.action_manager.cfg:
        problems.append(f"action terms: the teacher's are {teacher_config.action}, the student's {env.action_manager.cfg}")
    robot, student = teacher_config.robot, env.robot_config
    if list(robot.dof_names) != list(student.dof_names):
        problems.append("robot.dof_names differ")
    if robot.control != student.control:
        problems.append(f"robot.control: the teacher's is {robot.control}, the student's {student.control}")
    if robot.init_state.default_joint_angles != student.init_state.default_joint_angles:
        problems.append("robot.init_state.default_joint_angles differ")
    if problems:
        raise ValueError("the teacher does not act in the student's action space:\n  " + "\n  ".join(problems))


# A teacher with memory does not build these auxiliary heads.
# Each config field maps to (value that turns the head off, prefix of its parameters or None).
TEACHER_READOUT_HEADS = {
    "aux_terrain_decoder": (False, "actor_module.aux_terrain_decoder."),
    "aux_moving_decoder": (False, "actor_module.aux_moving_decoder."),
    "aux_odometry_head": (0, "actor_module.aux_odometry_decoder."),
    "aux_standing_head": (False, "actor_module.aux_standing_decoder."),
    "aux_critic_terms": ((), "actor_module.aux_critic_decoder."),
    "aux_critic_mask_term": ("", None),
}


def without_readout_heads(module_config: Any) -> Any:
    off = {name: value for name, (value, _) in TEACHER_READOUT_HEADS.items() if hasattr(module_config, name) and getattr(module_config, name) != value}
    return dataclasses.replace(module_config, **off) if off else module_config


def without_readout_weights(state_dict: dict) -> tuple[dict, tuple[str, ...]]:
    prefixes = tuple(prefix for _, prefix in TEACHER_READOUT_HEADS.values() if prefix is not None)
    kept = {name: value for name, value in state_dict.items() if not name.startswith(prefixes)}
    dropped = tuple(prefix.removeprefix("actor_module.").rstrip(".") for prefix in prefixes if any(name.startswith(prefix) for name in state_dict))
    return kept, dropped


def build_teacher_actor(teacher_actor: Any, teacher_observation: Any, manager: Any, critic_obs_keys: Sequence[str], num_actions: int, device: str, init_noise_std: float = 1.0) -> Any:
    from forget_me_not.algorithms.modules.module_utils import setup_ppo_actor_module
    from forget_me_not.algorithms.modules.recurrent_actor import MEMORY_MODULES

    if teacher_actor.type in MEMORY_MODULES:
        teacher_actor = without_readout_heads(teacher_actor)
    critic = group_layout(manager, critic_obs_keys)
    # Copy the config, because PPOActor sets its output_dim in place.
    module_config = copy.deepcopy(teacher_actor)
    obs_dim_dict, obs_term_dims, obs_term_shapes, history = {}, {}, {}, {}
    for group_name in module_config.input_dim:
        group = teacher_observation.groups[group_name]
        obs_term_dims[group_name] = {name: critic[name].stop - critic[name].start for name in sorted(group.terms)}
        obs_dim_dict[group_name] = sum(obs_term_dims[group_name].values())
        history[group_name] = group.history_length
        if module_config.observation_encoders and module_config.observation_encoder_type == "CNN":
            obs_term_shapes[group_name] = {
                name: (group.history_length * int(getattr(manager._term_instances[critic[name].group][name], "channels", 1)),
                       *manager._term_instances[critic[name].group][name].grid_shape)
                for name in module_config.observation_encoders
                if name in group.terms
            }
    return setup_ppo_actor_module(
        obs_dim_dict=obs_dim_dict,
        module_config=module_config,
        num_actions=num_actions,
        init_noise_std=init_noise_std,
        device=device,
        history_length=history,
        obs_term_dims=obs_term_dims,
        obs_term_shapes=obs_term_shapes,
    )


def set_teacher_odometer_mirror(actor: Any, teacher_actor: Any, teacher_observation: Any, env: Any, critic_obs_keys: Sequence[str], num_actions: int) -> bool:
    module = getattr(actor, "actor_module", None)
    if not bool(getattr(module, "odometer_mirror", False)):
        return False
    from forget_me_not.environments.jax import mirror as mirror_module

    manager = env.observation_manager
    critic = group_layout(manager, critic_obs_keys)
    groups = list(teacher_actor.input_dim)
    widths = {group: {name: critic[name].stop - critic[name].start for name in teacher_observation.groups[group].terms}
              for group in groups}
    instances = {group: {name: manager._term_instances.get(critic[name].group, {}).get(name) for name in teacher_observation.groups[group].terms} for group in groups}
    # Image shapes are (channels, height, width).
    shapes = {group: {name: (int(getattr(instance, "channels", 1)), *(int(n) for n in instance.grid_shape))
                      for name, instance in instances[group].items() if name == "camera_depth" and hasattr(instance, "grid_shape")}
              for group in groups}
    index, sign = mirror_module.tables(teacher_observation, {"actor_obs": groups}, widths, list(env.robot_config.dof_names), int(num_actions), shapes,
                                       mirror_module.tracked_body_names(env))["actor_obs"]
    if index.shape[0] != module.input_dim:
        raise ValueError(f"the teacher odometer's mirror table is {index.shape[0]} wide, the teacher's actor observation {module.input_dim}")
    module.set_odometer_mirror(index, sign)
    logger.info("Teacher: OdometerConfig.mirror_equivariant, its odometer also reads its mirrored actor observation ({} columns, {} flipped)",
                index.shape[0], int((sign < 0).sum()))
    return True


def teacher_normalizer(checkpoint: dict, empirical_normalization: bool, dim: int, device: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not empirical_normalization:
        return None
    state = checkpoint.get("actor_obs_normalizer_state_dict")
    if state is None:
        raise ValueError("the teacher trained with empirical_normalization, but its checkpoint carries no actor_obs_normalizer_state_dict")
    mean = torch.as_tensor(state["_mean"], dtype=torch.float32, device=device).reshape(1, -1)
    std = torch.as_tensor(state["_std"], dtype=torch.float32, device=device).reshape(1, -1)
    if mean.shape[-1] != dim or std.shape[-1] != dim:
        raise ValueError(f"the teacher's normalizer has {mean.shape[-1]} columns, its observation {dim}")
    return mean, std + NORMALIZER_EPS


def check_teacher_observation(teacher: Teacher, teacher_observation: Any, teacher_actor: Any, env: Any, critic_obs_keys: Sequence[str]) -> None:
    """Check that the columns from the critic observation equal the teacher's own observation."""
    from holosoma.config_types.observation import ObservationManagerCfg
    from holosoma.managers.observation.manager import ObservationManager

    manager = env.observation_manager
    clip = manager.cfg.clip_observations
    own_groups = {OWN_GROUP_PREFIX + name: dataclasses.replace(teacher_observation.groups[name], enable_noise=False) for name in teacher_actor.input_dim}
    own = ObservationManager(ObservationManagerCfg(groups=own_groups, clip_observations=clip), env, manager.device)
    index = teacher.index.to(manager.device)

    def sanitized(observation: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(observation.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-clip, clip)

    def compare(critic_side: Any, own_side: Any, what: str) -> None:
        critic_obs = sanitized(torch.cat([critic_side.compute_group(name, modify_history=False) for name in critic_obs_keys], dim=-1))
        expected = sanitized(torch.cat([own_side.compute_group(name, modify_history=False) for name in own_groups], dim=-1))
        if critic_obs.shape[-1] != teacher.observation_map.critic_dim or expected.shape[-1] != teacher.observation_map.teacher_dim:
            raise RuntimeError(f"teacher observation map: {what} has {critic_obs.shape[-1]} critic and {expected.shape[-1]} teacher columns, the map {teacher.observation_map.critic_dim} and {teacher.observation_map.teacher_dim}")
        built = critic_obs.index_select(-1, index)
        if not torch.equal(built, expected):
            wrong = (built != expected).any(dim=0).nonzero().flatten().tolist()
            raise RuntimeError(f"teacher observation map: the columns built from the critic observation differ from the teacher's own observation on {what}, at teacher columns {wrong[:20]}{'...' if len(wrong) > 20 else ''}")

    compare(manager, own, "the environment's current state")
    # Compare again with random values per term, because some terms are equal right after a reset.
    critic_probe = ObservationManager(ObservationManagerCfg(groups={name: manager.cfg.groups[name] for name in critic_obs_keys}, clip_observations=clip), env, manager.device)
    generator = torch.Generator().manual_seed(0)
    values: dict[str, torch.Tensor] = {}

    def probe(group_name: str, term_name: str, term_cfg: Any) -> torch.Tensor:
        if term_name not in values:
            critic_group = next(name for name in critic_obs_keys if term_name in manager.cfg.groups[name].terms)
            shape = manager._compute_term(critic_group, term_name, term_cfg).shape
            values[term_name] = torch.randn(shape, generator=generator).to(manager.device)
        return values[term_name].clone()

    critic_probe._compute_term = probe
    own._compute_term = probe
    compare(critic_probe, own, "probe values")


def load_teacher(source: str, env: Any, critic_obs_keys: Sequence[str], num_actions: int, device: str) -> Teacher:
    from forget_me_not.algorithms.modules.recurrent_actor import MEMORY_MODULES
    from forget_me_not.utils.eval_utils import CheckpointConfig, load_saved_experiment_config
    from holosoma.utils.file_cache import get_cached_file_path

    teacher_config, run = load_saved_experiment_config(CheckpointConfig(checkpoint=source))
    local = source if "://" in source else os.path.expanduser(source)
    checkpoint = torch.load(get_cached_file_path(local), map_location="cpu", weights_only=False)
    algo = teacher_config.algo.config
    actor_config, observation = algo.module_dict.actor, teacher_config.observation
    check_action_space(teacher_config, int(checkpoint["actor_model_state_dict"]["log_std"].shape[0]), env, num_actions)
    observation_map, notes = teacher_observation_map(observation, actor_config, env.observation_manager, critic_obs_keys)
    actor = build_teacher_actor(actor_config, observation, env.observation_manager, critic_obs_keys, num_actions, device, algo.init_noise_std)
    state_dict = checkpoint["actor_model_state_dict"]
    if actor_config.type in MEMORY_MODULES:
        state_dict, dropped = without_readout_weights(state_dict)
        if dropped:
            notes = (*notes, f"its readout heads {', '.join(dropped)} are not built (no action reads them)")
    actor.load_state_dict(state_dict)
    actor.eval()
    actor.requires_grad_(False)
    if actor.actor_module.input_dim != observation_map.teacher_dim:
        raise RuntimeError(f"the teacher's actor takes {actor.actor_module.input_dim} inputs, its observation map builds {observation_map.teacher_dim}")
    set_teacher_odometer_mirror(actor, actor_config, observation, env, critic_obs_keys, num_actions)
    teacher = Teacher(
        source=source,
        actor=actor,
        observation_map=observation_map,
        normalizer=teacher_normalizer(checkpoint, algo.empirical_normalization, observation_map.teacher_dim, device),
        bf16=bool(algo.bf16_mixed_precision) and str(device).startswith("cuda"),
        config=teacher_config,
        run=run,
        notes=notes,
    )
    check_teacher_observation(teacher, observation, actor_config, env, critic_obs_keys)
    memory = (f", RECURRENT (a {actor.actor_module.state_dim}-wide memory zeroed at every episode end and carried from rollout to rollout)"
              if teacher.recurrent else "")
    logger.info(
        f"Teacher {source} ({teacher_config.training.name}, run {run}, iteration {checkpoint.get('iter')}): a {actor_config.type} actor{memory} "
        f"on {observation_map.teacher_dim} of the {observation_map.critic_dim} critic columns - {observation_map.describe()}; "
        f"normalizer {'from its checkpoint' if teacher.normalizer is not None else 'none'}, {'bf16' if teacher.bf16 else 'fp32'}"
        + "".join(f"; {note}" for note in notes)
    )
    return teacher
