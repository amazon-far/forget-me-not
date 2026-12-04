from __future__ import annotations

import dataclasses
import os
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.algorithms.ppo import speed_switches
from forget_me_not.environments.jax.camera_noise import TRAIN_ITERATION_KEY
from forget_me_not.environments.jax.curriculum import DIFFICULTY_KEY
from forget_me_not.environments.jax.state import State

BOOTSTRAP_COND_SWITCH = "HOLOSOMA_BOOTSTRAP_COND"  # bootstrap only on a time step with a timeout
KV_BUFFER_SIDE_ODO_SWITCH = "HOLOSOMA_TXL_KV_BUFFER_SIDE_ODO"  # key and value buffer with the learned odometer

NORMALIZER_EPS = 1e-2  # added to the standard deviation

BATCH_KEYS = ("actor_obs", "critic_obs", "actions", "values", "actions_log_prob", "dones", "rewards")


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Normalizer:
    mean: jax.Array
    var: jax.Array
    std: jax.Array
    count: jax.Array  # float32, int32 would overflow

    @property
    def dim(self) -> int:
        return int(self.mean.shape[-1])


def init_normalizer(dim: int) -> Normalizer:
    return Normalizer(
        mean=jnp.zeros((1, dim)),
        var=jnp.ones((1, dim)),
        std=jnp.ones((1, dim)),
        count=jnp.zeros((), dtype=jnp.float32),
    )


def update_normalizer(
    state: Normalizer, x: jax.Array, until: int | None = None, axis_name: str | None = None
) -> Normalizer:
    """Update the running statistics with x, [batch, dim], over all devices of axis_name."""
    batch = jnp.asarray(x.shape[0], dtype=jnp.float32)
    batch_mean = jnp.mean(x, axis=0, keepdims=True)
    batch_var = jnp.var(x, axis=0, keepdims=True)
    if axis_name is not None:
        global_mean = jax.lax.pmean(batch_mean, axis_name)
        batch_var = jax.lax.pmean(batch_var + jnp.square(batch_mean - global_mean), axis_name)
        batch_mean = global_mean
        batch = batch * jax.lax.psum(1, axis_name)
    new_count = state.count + batch

    delta = batch_mean - state.mean
    mean = state.mean + delta * (batch / new_count)
    delta2 = batch_mean - mean
    total = state.var * state.count + batch_var * batch + jnp.square(delta2) * (state.count * batch / new_count)
    var = total / new_count
    updated = Normalizer(mean=mean, var=var, std=jnp.sqrt(var), count=new_count)
    if until is None:
        return updated
    # Freeze the statistics once count reaches until
    stop = state.count >= until
    return jax.tree.map(lambda new, old: jnp.where(stop, old, new), updated, state)


def normalize(state: Normalizer, x: jax.Array, eps: float = NORMALIZER_EPS) -> jax.Array:
    return (x - state.mean) / (state.std + eps)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RolloutCarry:
    env_state: State
    hidden: jax.Array
    previous_done: jax.Array
    actor_normalizer: Normalizer
    critic_normalizer: Normalizer
    key: jax.Array
    episode_return: jax.Array
    episode_length: jax.Array
    finished_return: jax.Array
    finished_length: jax.Array
    finished_count: jax.Array
    finished_info: Dict[str, jax.Array]
    env_log: Dict[str, jax.Array]
    finished_nonfinite: jax.Array | None = None
    buffer: Any = None  # keys and values of the actor's memory backbone
    critic_hidden: jax.Array | None = None
    critic_buffer: Any = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TrainState:
    actor: Any
    critic: Any
    previous_actor: Any
    actor_normalizer: Normalizer
    critic_normalizer: Normalizer
    env_state: State
    hidden: jax.Array
    previous_done: jax.Array  # [num_envs], resets the memory at the next time step
    learning_rates: jax.Array  # [2] actor, critic
    iteration: jax.Array
    rollback_count: jax.Array
    episode_return: jax.Array
    episode_length: jax.Array
    key: jax.Array
    teacher_hidden: jax.Array | None = None
    rollback_streak: jax.Array | None = None
    mirror_hidden: jax.Array | None = None
    critic_hidden: jax.Array | None = None
    critic_mirror_hidden: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Collected:
    carry: RolloutCarry
    batch: Dict[str, jax.Array]
    last_values: jax.Array
    initial_hidden: jax.Array
    update_key: jax.Array
    key: jax.Array
    defer_stats: Dict[str, jax.Array] = dataclasses.field(default_factory=dict)



def with_train_iteration(env_state: State, iteration: Any) -> State:
    """Return env_state with the training iteration written for the camera noise schedule."""
    if hasattr(env_state, "halves"):
        return env_state.replace(nobox=with_train_iteration(env_state.nobox, iteration), box=with_train_iteration(env_state.box, iteration))
    internal = env_state.internal_state
    if TRAIN_ITERATION_KEY not in internal:
        return env_state
    return dataclasses.replace(env_state, internal_state={**internal, TRAIN_ITERATION_KEY: jnp.asarray(iteration, dtype=jnp.int32)})


def finished_info_sums(totals: Dict[str, jax.Array], info: Mapping[str, jax.Array], done: jax.Array) -> Dict[str, jax.Array]:
    if os.environ.get("HOLOSOMA_ROLLOUT_INFO_STACK", "0") != "1":
        return {name: total + jnp.sum(jnp.where(done & jnp.isfinite(info[name]), info[name], 0)) for name, total in totals.items()}
    # One stacked sum per shape and dtype
    groups: Dict[Any, list] = {}
    for name in totals:
        value = jnp.asarray(info[name])
        groups.setdefault((value.shape, value.dtype), []).append(name)
    out = {}
    for (shape, _), names in groups.items():
        stacked = jnp.stack([jnp.asarray(info[name]) for name in names])
        mask = jnp.broadcast_to(done.reshape(done.shape + (1,) * (len(shape) - done.ndim)), shape)
        sums = jnp.sum(jnp.where(mask[None] & jnp.isfinite(stacked), stacked, 0), axis=tuple(range(1, stacked.ndim)))
        for index, name in enumerate(names):
            out[name] = totals[name] + sums[index]
    return {name: out[name] for name in totals}


def finished_info_nonfinite(names: Sequence[str], info: Mapping[str, jax.Array], done: jax.Array) -> jax.Array:
    groups: Dict[Any, list] = {}
    for index, name in enumerate(names):
        value = jnp.asarray(info[name])
        groups.setdefault((value.shape, value.dtype), []).append(index)
    order, parts = [], []
    for (shape, dtype), indices in groups.items():
        order.extend(indices)
        if not jnp.issubdtype(dtype, jnp.floating):
            parts.append(jnp.zeros((len(indices),), dtype=jnp.int32))
            continue
        stacked = jnp.stack([jnp.asarray(info[names[index]]) for index in indices])
        bad = ~jnp.isfinite(stacked)
        if bad.ndim > 2:
            bad = jnp.any(bad.reshape(bad.shape[0], bad.shape[1], -1), axis=-1)
        parts.append(jnp.sum(bad & done[None], axis=1, dtype=jnp.int32))
    if not parts:
        return jnp.zeros((0,), dtype=jnp.int32)
    counts = parts[0] if len(parts) == 1 else jnp.concatenate(parts)
    if order != sorted(order):
        counts = counts[np.argsort(np.asarray(order))]
    return counts


def finished_info_means(finished_info: Mapping[str, jax.Array], finished_count: jax.Array,
                        nonfinite: jax.Array | None = None) -> Dict[str, jax.Array]:
    finished = jnp.maximum(finished_count, 1).astype(jnp.float32)
    if nonfinite is None:
        return {name: total / finished for name, total in finished_info.items()}
    index_of = {name: index for index, name in enumerate(sorted(finished_info))}
    return {name: total / jnp.maximum(finished_count - nonfinite[index_of[name]], 1).astype(jnp.float32)
            for name, total in finished_info.items()}


# Deferred critic: the policy update replays the asymmetric critic over the rollout
DEFER_SWITCH = "HOLOSOMA_DEFER_CRITIC"  # "1" = on, "check" = compare both
STEP_REWARD_KEY, TRUNCATED_KEY, BOOT_OBS_KEY, BOOT_COUNT_KEY = "defer_step_rewards", "defer_truncated", "defer_boot_obs", "defer_boot_count"


def defer_mode() -> str:
    value = os.environ.get(DEFER_SWITCH, "0")
    return {"1": "defer", "check": "check"}.get(value, "off")


def defer_slots() -> int:
    """Return how many pre-reset critic observations one time step keeps."""
    return int(os.environ.get("HOLOSOMA_DEFER_SLOTS", "64"))


def defer_peeks() -> int:
    """Return how many timeout bootstraps one environment may have in one rollout."""
    return int(os.environ.get("HOLOSOMA_DEFER_PEEKS", "8"))


def read_memory(learner, hidden):
    """Return the critic memory in logical order with the unused entries set to zero."""
    backbone = learner.critic.backbone
    if not hasattr(backbone, "logical"):
        return hidden
    flat = backbone.logical(hidden)
    if not getattr(backbone, "ring", False) or getattr(backbone, "dilated", False):
        return flat
    cache, flags, held, counter = backbone._unpack(flat)
    packed = backbone._pack(cache * flags[:, None, :, None].astype(cache.dtype), flags, held, counter)
    return jnp.concatenate((packed, flat[:, packed.shape[1]:]), axis=-1)  # plus the columns of the learned odometer


def defer_group() -> int:
    """Return how many environments one bootstrap replay takes."""
    return int(os.environ.get("HOLOSOMA_DEFER_GROUP", "64"))


def deferred_critic(learner, critic_parameters, batch, start_hidden, start_done, final_observation, previous_done, gamma, chunks, group=None):
    """Replay the asymmetric critic over the rollout for its values, bootstraps and last values.
    Return values [T, W], rewards [T, W], last_values [W], the memory [W, state], bootstrap [T, W]
    and a dict of counts, for T time steps and W parallel environments."""
    dones = learner.replay_resets(batch).astype(bool)  # [T, W] memory reset after the time step
    truncated = batch[TRUNCATED_KEY].astype(bool)
    steps, worlds = dones.shape
    size = worlds // chunks
    obs = batch["critic_obs"]
    depth = obs.shape[-1]
    slots = batch[BOOT_OBS_KEY].shape[1]
    peeks = defer_peeks()
    group = min(defer_group() if group is None else group, worlds)
    slot = jnp.cumsum(truncated.astype(jnp.int32), axis=1) - 1  # [T, W] index among the timeouts of the time step
    before = jnp.cumsum(truncated.astype(jnp.int32), axis=0) - truncated.astype(jnp.int32)  # [T, W] timeouts before time step t
    per_world = jnp.sum(truncated.astype(jnp.int32), axis=0)
    usable = truncated & (slot < slots) & (before < peeks)

    # Values of the stored time steps
    def plain(index):
        def cut(a, axis=1):
            return jax.lax.dynamic_slice_in_dim(a, index * size, size, axis=axis)

        chunk_initial = (cut(start_hidden, 0) * (~cut(start_done, 0))[:, None]).astype(jnp.float32)
        output, hidden = learner.critic.forward(critic_parameters, learner.critic_input(cut(obs).reshape(-1, depth).astype(jnp.float32)),
                                                chunk_initial, cut(dones))
        return learner.critic_values(output).reshape(steps, size), hidden

    values, final = jax.lax.map(plain, jnp.arange(chunks))
    values = jnp.moveaxis(values, 0, 1).reshape(steps, worlds)
    final = final.reshape(worlds, -1)
    last_values = learner.critic_peek(critic_parameters, final_observation, final, previous_done)

    # Timeout bootstraps: each truncated time step gets one more position with the observation
    # before the reset, and the reset of the time step moves behind that position
    length = steps + peeks
    t_index = jnp.arange(steps)[:, None]
    columns = jnp.broadcast_to(jnp.arange(group)[None, :], (steps, group))
    has = jnp.any(usable, axis=0)
    count = jnp.sum(has.astype(jnp.int32))
    order = jnp.concatenate((jnp.argsort(~has, stable=True).astype(jnp.int32), jnp.full((group,), worlds, jnp.int32)))  # environments with a bootstrap first

    def inserted(g, bootstrap):
        index = jax.lax.dynamic_slice_in_dim(order, g * group, group)  # [G] environment index, W past the end
        valid = (g * group + jnp.arange(group)) < count
        rows = jnp.minimum(index, worlds - 1)
        c_obs, c_dones, c_before, c_slot = obs[:, rows], dones[:, rows], before[:, rows], slot[:, rows]
        c_use = usable[:, rows] & valid[None, :]
        place = t_index + jnp.minimum(c_before, peeks)  # [T, G] position in the extended sequence
        ext_obs = jnp.zeros((length, group, depth), obs.dtype).at[place, columns].set(c_obs)
        boot = batch[BOOT_OBS_KEY][jnp.broadcast_to(t_index, (steps, group)), jnp.clip(c_slot, 0, slots - 1)]
        peek_place = jnp.where(c_use, place + 1, length)  # out of range where unused
        ext_obs = ext_obs.at[peek_place, columns].set(boot, mode="drop")
        ext_dones = jnp.zeros((length, group), bool).at[place, columns].set(c_dones & ~c_use)
        ext_dones = ext_dones.at[peek_place, columns].set(True, mode="drop")
        group_initial = (start_hidden[rows] * (~start_done[rows])[:, None]).astype(jnp.float32)
        output, _ = learner.critic.forward(critic_parameters, learner.critic_input(ext_obs.reshape(-1, depth).astype(jnp.float32)),
                                           group_initial, ext_dones)
        ext_values = learner.critic_values(output).reshape(length, group)
        peeked = jnp.where(c_use, ext_values[jnp.minimum(place + 1, length - 1), columns], 0.0)
        return bootstrap.at[:, jnp.where(valid, index, worlds)].set(peeked, mode="drop")

    groups = (count + group - 1) // group
    bootstrap = jax.lax.fori_loop(0, groups, inserted, jnp.zeros((steps, worlds), jnp.float32))
    rewards = batch[STEP_REWARD_KEY] + jnp.where(truncated, gamma * bootstrap, 0.0)
    stats = {"defer_truncations": jnp.sum(truncated.astype(jnp.float32)),
             "defer_bootstrap_worlds": count.astype(jnp.float32),
             "defer_slot_overflow": jnp.sum((truncated & (slot >= slots)).astype(jnp.float32)),
             "defer_peek_overflow": jnp.sum((truncated & (before >= peeks)).astype(jnp.float32)),
             "defer_max_per_world": jnp.max(per_world).astype(jnp.float32)}
    return values, rewards, last_values, final, bootstrap, stats


class JaxRollout:
    """Collect rollouts from a JAX environment and run one PPO iteration on a TrainState."""

    def __init__(
        self,
        env: Any,
        learner: Any,
        config: Any,
        actor_obs_keys: Sequence[str],
        critic_obs_keys: Sequence[str],
        empirical_normalization: bool = True,
        normalizer_until: int | None = None,
        log_callback: Callable[[Dict[str, jax.Array]], None] | None = None,
        axis_name: str | None = None,
    ):
        self.env = env
        self.learner = learner
        self.config = config
        self.axis_name = axis_name
        self.num_envs = int(env.num_envs)
        self.num_steps = int(config.num_steps_per_env)
        self.gamma = float(config.gamma)
        self.actor_obs_keys = tuple(actor_obs_keys)
        self.critic_obs_keys = tuple(critic_obs_keys)
        self.empirical_normalization = bool(empirical_normalization)
        self.normalizer_until = normalizer_until
        self.log_callback = log_callback
        self.rebuild_chunks = int(getattr(config, "num_mini_batches", 1))
        self.observations_fp16 = bool(getattr(config, "store_observations_fp16", False))
        self.rollout_value = learner.value
        self.passes_policy_mean = bool(getattr(env, "wants_policy_mean", False))
        self.hold_resets = bool(getattr(env, "init_hold", False)) and not bool(getattr(env, "init_hold_keep_memory", False))
        if self.hold_resets:
            learner.hold_memory_resets = True
        self.recurrent_teacher = bool(getattr(learner, "teacher_recurrent", False))
        self.teacher_chunks = self.rebuild_chunks if self.rebuild_chunks > 0 and self.num_envs % self.rebuild_chunks == 0 else 1
        self.rollback_max_streak = getattr(config, "kl_rollback_max_streak", None)
        if self.rollback_max_streak is not None:
            if getattr(config, "kl_rollback_threshold", None) is None:
                raise ValueError("PPOConfig.kl_rollback_max_streak caps the KL rollbacks in a row; it needs kl_rollback_threshold")
            if int(self.rollback_max_streak) != self.rollback_max_streak or int(self.rollback_max_streak) < 1:
                raise ValueError(f"PPOConfig.kl_rollback_max_streak must be an integer >= 1, got {self.rollback_max_streak}")
            self.rollback_max_streak = int(self.rollback_max_streak)
        self.collect_phase = jax.jit(self._collect_phase)
        self.update_phase = jax.jit(self._update_phase)
        self.iteration = jax.jit(self.iteration)

    def group_observation(self, observation: Dict[str, jax.Array], keys: Sequence[str]) -> jax.Array:
        if len(keys) == 1:
            return observation[keys[0]]
        return jnp.concatenate([observation[name] for name in keys], axis=-1)

    def observe_and_update(self, state: Normalizer, observation: Dict[str, jax.Array], keys: Sequence[str]):
        raw = self.group_observation(observation, keys)
        if not self.empirical_normalization:
            return raw, state
        state = update_normalizer(state, raw, self.normalizer_until, self.axis_name)
        return normalize(state, raw), state

    def stored_precision(self, observation: jax.Array) -> jax.Array:
        """Round the observation to float16 and back when the buffer stores float16."""
        if not self.observations_fp16:
            return observation
        return observation.astype(jnp.float16).astype(jnp.float32)

    def observe_frozen(self, state: Normalizer, observation: Dict[str, jax.Array], keys: Sequence[str]) -> jax.Array:
        raw = self.group_observation(observation, keys)
        return raw if not self.empirical_normalization else normalize(state, raw)

    def single_rollout(
        self, carry: RolloutCarry, actor_parameters: Any, critic_parameters: Any
    ) -> Tuple[RolloutCarry, Dict[str, jax.Array]]:
        state = carry.env_state
        observation = state.observation
        actor_obs, actor_normalizer = self.observe_and_update(carry.actor_normalizer, observation, self.actor_obs_keys)
        critic_obs, critic_normalizer = self.observe_and_update(
            carry.critic_normalizer, observation, self.critic_obs_keys
        )
        # Act on the values that the buffer stores
        actor_obs, critic_obs = self.stored_precision(actor_obs), self.stored_precision(critic_obs)
        side_odometer = getattr(self.learner, "side_odometer", None)
        if side_odometer is not None:
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            side_target = odometer_module.side_target(side_odometer, self.env, state, self.group_observation(observation, self.critic_obs_keys)
                                                      if side_odometer["target"] == "lt" else None)

        # Start the learned odometer at the true pose when an episode starts away from home
        act_hidden, act_dones, odometer_start = carry.hidden, carry.previous_done, None
        if side_odometer is not None and side_odometer.get("start", "home") == "pose":
            start_pose, away = odometer_module.s_start_pose(self.env, state, side_odometer["position_scale_m"])
            start_pose = jnp.where(away[:, None], start_pose, 0.0)
            act_hidden, fresh = self.learner.actor.odometer_with_start(self.learner.actor.reset_state(carry.hidden, carry.previous_done), start_pose)
            act_dones = jnp.zeros_like(carry.previous_done)
            odometer_start = jnp.where(fresh[:, None], start_pose, 0.0)
        # Acting
        wants_mean = self.passes_policy_mean
        if carry.buffer is None and wants_mean:
            actions, values, log_probability, hidden, key, mean = self.learner.act_with_mean(
                actor_parameters, critic_parameters, actor_obs, critic_obs, act_hidden, act_dones, carry.key
            )
        elif carry.buffer is not None and wants_mean:
            actions, values, log_probability, hidden, key, buffer, mean = self.learner.act_with_rollout_buffer_and_mean(
                actor_parameters, critic_parameters, actor_obs, critic_obs, act_hidden, act_dones, carry.key, carry.buffer
            )
        elif carry.buffer is not None:
            actions, values, log_probability, hidden, key, buffer = self.learner.act_with_rollout_buffer(
                actor_parameters, critic_parameters, actor_obs, critic_obs, act_hidden, act_dones, carry.key, carry.buffer
            )
        else:
            actions, values, log_probability, hidden, key = self.learner.act(
                actor_parameters, critic_parameters, actor_obs, critic_obs, act_hidden, act_dones, carry.key
            )
        keep_slot = None
        if getattr(self.learner, "replay_masks", False):
            # Record the attention-based selection of entries of this time step for the replay masks
            keep_slot = self.learner.actor.backbone.selection_decision(self.learner.actor.reset_state(act_hidden, act_dones), hidden)
        # Asymmetric critic
        critic_hidden, critic_buffer = carry.critic_hidden, carry.critic_buffer
        deferred = critic_hidden is not None and defer_mode() == "defer"
        if deferred:
            values = jnp.zeros((critic_obs.shape[0],), dtype=jnp.float32)
        elif critic_hidden is not None:
            values, critic_hidden, critic_buffer = self.learner.critic_step(critic_parameters, critic_obs, critic_hidden, carry.previous_done,
                                                                            buffer=critic_buffer)

        state = self.env.step(state, actions, policy_mean=mean) if self.passes_policy_mean else self.env.step(state, actions)
        done = state.terminated | state.truncated
        step_log = self.env_log_terms(state)
        env_log = {name: total + step_log[name] for name, total in carry.env_log.items()}

        # Bootstrap a truncated time step from the observation before the reset
        key, value_key = jax.random.split(key)
        bootstrap_obs = self.stored_precision(self.observe_frozen(critic_normalizer, state.actual_next_observation, self.critic_obs_keys))
        lazy_bootstrap = critic_hidden is None and speed_switches.on(BOOTSTRAP_COND_SWITCH)
        if deferred:
            bootstrap = jnp.zeros_like(values)
        elif lazy_bootstrap:
            bootstrap = jax.lax.cond(jnp.any(state.truncated), lambda: self.rollout_value(critic_parameters, bootstrap_obs, value_key),
                                     lambda: jnp.zeros(values.shape, values.dtype))
        elif critic_hidden is not None:
            bootstrap = jax.lax.cond(jnp.any(state.truncated),
                                     lambda: self.learner.critic_peek(critic_parameters, bootstrap_obs, critic_hidden, buffer=critic_buffer),
                                     lambda: jnp.zeros_like(values))
        else:
            bootstrap = self.rollout_value(critic_parameters, bootstrap_obs, value_key)
        step_reward = state.reward
        reward = step_reward + jnp.where(state.truncated, self.gamma * bootstrap, 0.0)

        # Memory resets
        memory_reset = done
        if self.hold_resets:
            from forget_me_not.environments.jax.randomization import INIT_HOLD_END_KEY

            memory_reset = memory_reset | state.internal_state[INIT_HOLD_END_KEY]

        # Episode statistics
        episode_return = carry.episode_return + state.reward
        episode_length = carry.episode_length + 1
        finished_info = finished_info_sums(carry.finished_info, state.info, done)
        finished_nonfinite = carry.finished_nonfinite
        if finished_nonfinite is not None:
            finished_nonfinite = finished_nonfinite + finished_info_nonfinite(sorted(carry.finished_info), state.info, done)
        carry = RolloutCarry(
            env_state=state,
            hidden=hidden,
            previous_done=memory_reset,
            actor_normalizer=actor_normalizer,
            critic_normalizer=critic_normalizer,
            key=key,
            episode_return=jnp.where(done, 0.0, episode_return),
            episode_length=jnp.where(done, 0, episode_length),
            finished_return=carry.finished_return + jnp.sum(jnp.where(done, episode_return, 0.0)),
            finished_length=carry.finished_length + jnp.sum(jnp.where(done, episode_length, 0)),
            finished_count=carry.finished_count + jnp.sum(done),
            finished_info=finished_info,
            finished_nonfinite=finished_nonfinite,
            env_log=env_log,
            buffer=buffer if carry.buffer is not None else None,
            critic_hidden=critic_hidden,
            critic_buffer=critic_buffer,
        )
        defer_extras = {}
        if critic_hidden is not None and defer_mode() != "off":
            truncated_rows = jnp.nonzero(state.truncated, size=defer_slots(), fill_value=0)[0]
            defer_extras = {STEP_REWARD_KEY: step_reward, TRUNCATED_KEY: state.truncated,
                            BOOT_OBS_KEY: bootstrap_obs[truncated_rows].astype(jnp.float16) if self.observations_fp16 else bootstrap_obs[truncated_rows],
                            BOOT_COUNT_KEY: jnp.sum(state.truncated.astype(jnp.int32))}
        transition = {
            **defer_extras,
            "actor_obs": actor_obs.astype(jnp.float16) if self.observations_fp16 else actor_obs,
            "critic_obs": critic_obs.astype(jnp.float16) if self.observations_fp16 else critic_obs,
            "actions": actions,
            "values": values,
            "actions_log_prob": log_probability,
            "dones": done,
            "rewards": reward,
        }
        if side_odometer is not None:
            transition[odometer_module.ESTIMATE_KEY] = self.learner.actor.odometer_estimate(hidden)
            transition[odometer_module.TARGET_KEY] = side_target
            if odometer_start is not None:
                transition[odometer_module.START_KEY] = odometer_start  # start pose written at this time step, else 0
        if self.hold_resets:
            # The replays read these resets, GAE reads dones
            transition["memory_resets"] = memory_reset
        if getattr(self.learner, "aux_touch_on", False):
            # Target of the auxiliary head for the hand contacts
            from forget_me_not.algorithms.ppo.jax_ppo import AUX_TOUCH_FLAGS_KEY
            from forget_me_not.environments.jax.tracking.touch_margins import INFO_KEYS

            transition[AUX_TOUCH_FLAGS_KEY] = jnp.stack([state.info[key] for key in INFO_KEYS], axis=-1).astype(jnp.float32)
        if keep_slot is not None:
            from forget_me_not.algorithms.ppo.jax_memory_backbones.forget_me_not_memory import REPLAY_MASK_KEY

            transition[REPLAY_MASK_KEY] = keep_slot
        return carry, transition

    def kv_buffer_max_gib(self) -> float:
        value = os.environ.get("HOLOSOMA_TXL_KV_BUFFER_MAX_GIB")
        return 3.0 if value is None else float(value)

    def uses_kv_buffer(self) -> bool:
        """Return whether the actor uses the key and value buffer of its memory backbone."""
        backbone = getattr(getattr(self.learner, "actor", None), "backbone", None)
        if backbone is None or not getattr(backbone, "ring_buffer", False) or getattr(backbone, "frame_stride", 1) <= 1:
            return False
        size_gib = 2 * self.num_envs * backbone.num_layers * backbone.memory_length * backbone.d_model * 4 / 2**30
        if size_gib > self.kv_buffer_max_gib():
            return False
        side_kept = getattr(self.learner, "side_odometer", None) is not None and not speed_switches.on(KV_BUFFER_SIDE_ODO_SWITCH)
        return not side_kept

    def uses_critic_kv_buffer(self) -> bool:
        if not getattr(self.learner, "critic_memory", False):
            return False
        backbone = self.learner.critic.backbone
        if not getattr(backbone, "ring_buffer", False) or getattr(backbone, "frame_stride", 1) <= 1:
            return False
        size_gib = 2 * self.num_envs * backbone.num_layers * backbone.memory_length * backbone.d_model * 4 / 2**30
        return size_gib <= self.kv_buffer_max_gib()

    def start_carry(self, train_state: TrainState, key: jax.Array) -> RolloutCarry:
        return RolloutCarry(
            env_state=with_train_iteration(train_state.env_state, train_state.iteration),
            hidden=train_state.hidden,
            previous_done=train_state.previous_done,
            actor_normalizer=train_state.actor_normalizer,
            critic_normalizer=train_state.critic_normalizer,
            key=key,
            episode_return=train_state.episode_return,
            episode_length=train_state.episode_length,
            finished_return=jnp.zeros(()),
            finished_length=jnp.zeros((), dtype=jnp.int32),
            finished_count=jnp.zeros((), dtype=jnp.int32),
            finished_info={
                name: jnp.zeros(()) for name, value in train_state.env_state.info.items() if self._is_per_env(value)
            },
            finished_nonfinite=jnp.zeros((sum(1 for value in train_state.env_state.info.values() if self._is_per_env(value)),),
                                         dtype=jnp.int32),
            env_log={name: jnp.zeros(jnp.shape(value)) for name, value in self.env_log_terms(train_state.env_state).items()},
            buffer=self.learner.rollout_buffer(train_state.actor.parameters, train_state.hidden) if self.uses_kv_buffer() else None,
            critic_hidden=train_state.critic_hidden,
            critic_buffer=(self.learner.critic_rollout_buffer(train_state.critic.parameters, train_state.critic_hidden)
                           if train_state.critic_hidden is not None and self.uses_critic_kv_buffer() and defer_mode() != "defer" else None),
        )

    def _is_per_env(self, value: Any) -> bool:
        return getattr(value, "shape", None) == (self.num_envs,)

    def env_log_terms(self, state: State) -> Dict[str, jax.Array]:
        log_terms = getattr(self.env, "log_terms", None)
        if log_terms is None:
            return {}
        terms = {name: jnp.asarray(value, dtype=jnp.float32) for name, value in log_terms(state).items()}
        return terms

    def initial_hidden(self, train_state: TrainState) -> jax.Array:
        return train_state.hidden * (~train_state.previous_done[:, None])

    def collect(self, carry: RolloutCarry, actor_parameters: Any, critic_parameters: Any):
        """Scan single_rollout over the time steps of the rollout.
        Return carry, batch with leaves [num_steps, num_envs, ...] and last_values [num_envs]."""

        def body(carry: RolloutCarry, _: Any) -> Tuple[RolloutCarry, Dict[str, jax.Array]]:
            return self.single_rollout(carry, actor_parameters, critic_parameters)

        carry, batch = jax.lax.scan(body, carry, None, self.num_steps)
        # The buffers end with the rollout
        carry = dataclasses.replace(carry, buffer=None)
        last_values = self.bootstrap_last_values(carry, critic_parameters)
        if carry.critic_buffer is not None:
            carry = dataclasses.replace(carry, critic_buffer=None)
        return carry, batch, last_values

    def python_collect(self, carry: RolloutCarry, actor_parameters: Any, critic_parameters: Any):
        transitions = []
        for _ in range(self.num_steps):
            carry, transition = self.single_rollout(carry, actor_parameters, critic_parameters)
            transitions.append(transition)
        carry = dataclasses.replace(carry, buffer=None)
        batch = {name: jnp.stack([step[name] for step in transitions]) for name in transitions[0]}
        last_values = self.bootstrap_last_values(carry, critic_parameters)
        if carry.critic_buffer is not None:
            carry = dataclasses.replace(carry, critic_buffer=None)
        return carry, batch, last_values

    def bootstrap_last_values(self, carry: RolloutCarry, critic_parameters: Any) -> jax.Array:
        """Return the value of the observation that starts the next rollout, [num_envs]."""
        key, value_key = jax.random.split(carry.key)
        # The carry keeps its key
        del key
        observation = self.stored_precision(self.observe_frozen(carry.critic_normalizer, carry.env_state.observation, self.critic_obs_keys))
        if carry.critic_hidden is not None and defer_mode() == "defer":
            return jnp.zeros((observation.shape[0],), dtype=jnp.float32)  # computed in the update
        if carry.critic_hidden is not None:
            return self.learner.critic_peek(critic_parameters, observation, carry.critic_hidden, carry.previous_done, buffer=carry.critic_buffer)
        return self.rollout_value(critic_parameters, observation, value_key)

    def episode_statistics(self, carry: RolloutCarry) -> Dict[str, jax.Array]:
        totals = (carry.finished_count, carry.finished_return, carry.finished_length, carry.finished_info, carry.finished_nonfinite)
        if self.axis_name is not None:
            totals = jax.lax.psum(totals, self.axis_name)
        finished_count, finished_return, finished_length, finished_info, finished_nonfinite = totals
        finished = jnp.maximum(finished_count, 1).astype(jnp.float32)
        statistics = {
            "episode_return": finished_return / finished,
            "episode_length": finished_length.astype(jnp.float32) / finished,
            "finished_episodes": finished_count.astype(jnp.float32),
        }
        statistics.update(finished_info_means(finished_info, finished_count, finished_nonfinite))
        return statistics

    def iteration(self, train_state: TrainState, teacher_parameters: Any = None) -> TrainState:
        new_state, metrics = self._update_phase(train_state, self._collect_phase(train_state), teacher_parameters)
        if self.log_callback is not None:
            jax.debug.callback(self.log_callback, metrics)
        return new_state

    def _collect_phase(self, train_state: TrainState) -> Collected:
        key, rollout_key, update_key = jax.random.split(train_state.key, 3)
        carry = self.start_carry(train_state, rollout_key)
        initial_hidden = self.initial_hidden(train_state)
        carry, batch, last_values = self.collect(carry, train_state.actor.parameters, train_state.critic.parameters)
        defer_stats = {}
        if carry.critic_hidden is not None and defer_mode() != "off":
            carry, batch, last_values, defer_stats = self.deferred_numbers(train_state, carry, batch, last_values)
        return Collected(
            carry=carry,
            batch=batch,
            last_values=last_values,
            initial_hidden=initial_hidden,
            update_key=update_key,
            key=key,
            defer_stats=defer_stats,
        )

    def deferred_numbers(self, train_state: TrainState, carry: RolloutCarry, batch: Dict[str, jax.Array], last_values: jax.Array):
        """Apply the deferred critic to the batch, or compare it with the critic of the rollout."""
        final_observation = self.stored_precision(self.observe_frozen(carry.critic_normalizer, carry.env_state.observation, self.critic_obs_keys))
        worlds = batch["dones"].shape[1]
        chunks = self.rebuild_chunks if self.rebuild_chunks > 0 and worlds % self.rebuild_chunks == 0 else 1
        values_d, rewards_d, last_d, final_d, _, stats = deferred_critic(self.learner, train_state.critic.parameters, batch, train_state.critic_hidden,
                                                                         train_state.previous_done, final_observation, carry.previous_done, self.gamma, chunks)
        if defer_mode() == "defer":
            batch = {**batch, "values": values_d, "rewards": rewards_d}
            last_values = last_d
            carry = dataclasses.replace(carry, critic_hidden=final_d)
        else:  # check mode: log the differences
            dones = batch["dones"].astype(bool)
            after_reset = jnp.concatenate((train_state.previous_done[None], dones[:-1]), axis=0)
            value_error = jnp.abs(values_d - batch["values"])
            _, advantages = self.learner.gae(batch["rewards"], batch["values"], dones, last_values)
            _, advantages_d = self.learner.gae(rewards_d, values_d, dones, last_d)
            keep = (~carry.previous_done)[:, None]
            stats = {**stats,
                     "defer_check_values_max": jnp.max(value_error),
                     "defer_check_values_after_reset_max": jnp.max(jnp.where(after_reset, value_error, 0.0)),
                     "defer_check_after_reset_steps": jnp.sum(after_reset.astype(jnp.float32)),
                     "defer_check_values_scale": jnp.max(jnp.abs(batch["values"])),
                     "defer_check_rewards_max": jnp.max(jnp.abs(rewards_d - batch["rewards"])),
                     "defer_check_advantages_max": jnp.max(jnp.abs(advantages_d - advantages)),
                     "defer_check_advantages_scale": jnp.max(jnp.abs(advantages)),
                     "defer_check_last_max": jnp.max(jnp.abs(last_d - last_values)),
                     "defer_check_memory_max": jnp.max(jnp.abs(read_memory(self.learner, final_d) * keep - read_memory(self.learner, carry.critic_hidden) * keep))}
        batch = {k: v for k, v in batch.items() if k not in (STEP_REWARD_KEY, TRUNCATED_KEY, BOOT_OBS_KEY, BOOT_COUNT_KEY)}
        return carry, batch, last_values, stats

    def _update_phase(self, train_state: TrainState, collected: Collected, teacher_parameters: Any = None) -> Tuple[TrainState, Dict[str, jax.Array]]:
        carry = collected.carry
        snapshot = train_state.actor_normalizer
        batch, teacher_hidden = self.with_teacher_actions(train_state, collected, teacher_parameters)
        mirror_hidden, mirror_initial = train_state.mirror_hidden, None
        if getattr(self.learner, "mirrors_memory", False):
            if mirror_hidden is None:
                raise ValueError("use_symmetry on a memory backbone: the TrainState carries no mirror_hidden (build it with JaxRollout.initial_train_state)")
            from forget_me_not.algorithms.ppo.jax_ppo import MIRROR_HIDDEN_KEY

            mirror_initial = mirror_hidden * (~train_state.previous_done[:, None])
            batch = {**batch, MIRROR_HIDDEN_KEY: mirror_initial[None]}
            mirror_hidden = self.learner.mirror_rollout_hidden(train_state.actor.parameters, batch["actor_obs"], self.learner.replay_resets(batch),
                                                               mirror_initial, chunks=self.rebuild_chunks, **(self.learner._keep_argument(batch) if getattr(self.learner, "replay_masks", False) else {}))
        critic_mirror_hidden = train_state.critic_mirror_hidden
        if getattr(self.learner, "critic_memory", False):
            from forget_me_not.algorithms.ppo.jax_ppo import CRITIC_HIDDEN_KEY, CRITIC_MIRROR_HIDDEN_KEY

            if train_state.critic_hidden is None:
                raise ValueError("PPOConfig.critic_memory: the TrainState carries no critic_hidden (build it with JaxRollout.initial_train_state)")
            batch = {**batch, CRITIC_HIDDEN_KEY: (train_state.critic_hidden * (~train_state.previous_done[:, None]))[None]}
            if getattr(self.learner, "mirrors_memory", False):
                critic_mirror_initial = critic_mirror_hidden * (~train_state.previous_done[:, None])
                batch[CRITIC_MIRROR_HIDDEN_KEY] = critic_mirror_initial[None]
                critic_mirror_hidden = self.learner.critic_mirror_rollout_hidden(train_state.critic.parameters, batch["critic_obs"],
                                                                                 self.learner.replay_resets(batch), critic_mirror_initial,
                                                                                 chunks=self.rebuild_chunks)
        actor, critic, previous_actor, metrics, rollback, learning_rates, hidden = self.learner.scan_update(
            train_state.actor,
            train_state.critic,
            train_state.previous_actor,
            carry.hidden,
            batch,
            collected.initial_hidden,
            collected.last_values,
            collected.update_key,
            train_state.iteration,
            train_state.learning_rates,
            rebuild_chunks=self.rebuild_chunks,
            teacher_parameters=teacher_parameters,
            # A full rollback streak accepts any KL
            accept_kl=None if self.rollback_max_streak is None else train_state.rollback_streak >= self.rollback_max_streak,
        )
        if mirror_initial is not None and getattr(self.config, "kl_rollback_threshold", None) is not None:
            # Replay the mirrored memory through the restored parameters
            kept = mirror_hidden
            mirror_hidden = jax.lax.cond(
                rollback,
                lambda: self.learner.mirror_rollout_hidden(actor.parameters, batch["actor_obs"], self.learner.replay_resets(batch), mirror_initial,
                                                           chunks=self.rebuild_chunks, **(self.learner._keep_argument(batch) if getattr(self.learner, "replay_masks", False) else {})),
                lambda: kept,
            )
        # A rollback restores the actor normalizer
        actor_normalizer = jax.tree.map(
            lambda new, old: jnp.where(rollback, old, new), carry.actor_normalizer, snapshot
        )
        critic_normalizer = carry.critic_normalizer
        # Non-finite numbers restore the critic normalizer
        from forget_me_not.algorithms.ppo.jax_ppo import all_finite

        keep = ~all_finite(metrics) | ~all_finite(critic_normalizer)
        critic_normalizer = jax.tree.map(lambda new, old: jnp.where(keep, old, new), critic_normalizer, train_state.critic_normalizer)

        new_state = TrainState(
            actor=actor,
            critic=critic,
            previous_actor=previous_actor,
            actor_normalizer=actor_normalizer,
            critic_normalizer=critic_normalizer,
            env_state=carry.env_state,
            hidden=hidden,
            previous_done=carry.previous_done,
            learning_rates=learning_rates,
            iteration=train_state.iteration + 1,
            rollback_count=train_state.rollback_count + rollback.astype(jnp.int32),
            episode_return=carry.episode_return,
            episode_length=carry.episode_length,
            key=collected.key,
            teacher_hidden=teacher_hidden,
            rollback_streak=None if self.rollback_max_streak is None else jnp.where(rollback, train_state.rollback_streak + 1, 0).astype(jnp.int32),
            mirror_hidden=mirror_hidden,
            critic_hidden=carry.critic_hidden,
            critic_mirror_hidden=critic_mirror_hidden,
        )
        result = self.metrics(new_state, metrics, rollback, carry)
        if collected.defer_stats:
            result = {**result, **{f"Env/{name}": value.astype(jnp.float32) for name, value in collected.defer_stats.items()}}
        return new_state, result

    def with_teacher_actions(self, train_state: TrainState, collected: Collected, teacher_parameters: Any = None) -> Tuple[Dict[str, jax.Array], Any]:
        if not self.recurrent_teacher:
            return collected.batch, train_state.teacher_hidden
        if teacher_parameters is None:
            raise ValueError("this learner's teacher is a memory backbone: pass JaxPPO.teacher_parameters as `teacher_parameters`, it labels the rollout")
        if train_state.teacher_hidden is None:
            raise ValueError("this learner's teacher is a memory backbone, and the TrainState carries no teacher_hidden: build it with JaxRollout.initial_train_state")
        from forget_me_not.algorithms.ppo.jax_ppo import TEACHER_ACTION_KEY

        batch = collected.batch
        actions, teacher_hidden = self.learner.teacher_actions(
            teacher_parameters, batch["critic_obs"], batch["dones"], train_state.teacher_hidden, chunks=self.teacher_chunks
        )
        return {**batch, TEACHER_ACTION_KEY: actions}, teacher_hidden

    def metrics(self, train_state: TrainState, metrics: jax.Array, rollback: jax.Array, carry: RolloutCarry):
        result = dict(zip(self.learner.metric_names, metrics))
        result.update(self.episode_statistics(carry))
        env_log = carry.env_log
        if self.axis_name is not None:
            env_log = jax.lax.pmean(env_log, self.axis_name)
        result.update({f"Env/{name}": total / self.num_steps for name, total in env_log.items()})
        level = train_state.env_state.internal_state.get(DIFFICULTY_KEY)
        if level is not None and getattr(level, "ndim", 0) == 1:
            if self.axis_name is not None:
                level = jax.lax.all_gather(level, self.axis_name).reshape(-1)
            quantiles = jnp.quantile(level.astype(jnp.float32), jnp.array([0.1, 0.5, 0.9], dtype=jnp.float32))
            result.update({"Env/level_p10": quantiles[0], "Env/level_p50": quantiles[1], "Env/level_p90": quantiles[2]})
        result["iteration"] = train_state.iteration
        result["actor_learning_rate"] = train_state.learning_rates[0]
        result["critic_learning_rate"] = train_state.learning_rates[1]
        if getattr(self.config, "kl_rollback_threshold", None) is not None:
            result["policy_rollback"] = rollback.astype(jnp.float32)
            result["policy_rollback_count"] = train_state.rollback_count.astype(jnp.float32)
            if train_state.rollback_streak is not None:
                result["policy_rollback_streak"] = train_state.rollback_streak.astype(jnp.float32)
        return result

    def initial_train_state(self, key: jax.Array, env_state: State | None = None) -> TrainState:
        """Build a TrainState. A given env_state replaces a fresh reset of the environment."""
        key, env_key = jax.random.split(key)
        state = self.env.reset(env_key) if env_state is None else env_state
        actor_dim = self.group_observation(state.observation, self.actor_obs_keys).shape[-1]
        critic_dim = self.group_observation(state.observation, self.critic_obs_keys).shape[-1]
        return TrainState(
            actor=self.learner.actor_state,
            critic=self.learner.critic_state,
            previous_actor=self.learner.previous_actor_state,
            actor_normalizer=init_normalizer(actor_dim),
            critic_normalizer=init_normalizer(critic_dim),
            env_state=state,
            hidden=jnp.zeros((self.num_envs, self.learner.actor.state_dim)),
            previous_done=jnp.zeros((self.num_envs,), dtype=bool),
            learning_rates=jnp.array((self.config.actor_learning_rate, self.config.critic_learning_rate)),
            iteration=jnp.asarray(0),
            rollback_count=jnp.zeros((), dtype=jnp.int32),
            episode_return=jnp.zeros((self.num_envs,)),
            episode_length=jnp.zeros((self.num_envs,), dtype=jnp.int32),
            key=key,
            teacher_hidden=jnp.zeros((self.num_envs, self.learner.teacher.state_dim)) if self.recurrent_teacher else None,
            rollback_streak=None if self.rollback_max_streak is None else jnp.zeros((), dtype=jnp.int32),
            mirror_hidden=jnp.zeros((self.num_envs, self.learner.actor.state_dim)) if getattr(self.learner, "mirrors_memory", False) else None,
            critic_hidden=jnp.zeros((self.num_envs, self.learner.critic.state_dim)) if getattr(self.learner, "critic_memory", False) else None,
            critic_mirror_hidden=(jnp.zeros((self.num_envs, self.learner.critic.state_dim))
                                  if getattr(self.learner, "critic_memory", False) and getattr(self.learner, "mirrors_memory", False) else None),
        )

    def resume(self, path: str | os.PathLike, key: jax.Array, env_state: State | None = None) -> TrainState:
        return load_train_state(path, self.initial_train_state(key, env_state))


def train_state_arrays(train_state: TrainState) -> Dict[str, np.ndarray]:
    """Return every leaf of a TrainState as a numpy array, keyed by its pytree path."""
    leaves, _ = jax.tree_util.tree_flatten_with_path(train_state)
    return {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves if not jax.tree_util.keystr(path).startswith(UNWRITTEN_LEAF_PREFIXES)}


TEACHER_HIDDEN_LEAF = ".teacher_hidden"
ROLLBACK_STREAK_LEAF = ".rollback_streak"
LOGGING_STATE_LEAF_PREFIXES: Tuple[str, ...] = (".env_state.internal_state['funnel_", ".env_state.internal_state['penalty_box_fail_",
                                                ".env_state.internal_state['feet_win_", ".env_state.internal_state['pickup_log_",
                                                ".env_state.internal_state['curriculum_log_", ".env_state.internal_state['xy_copy_box_")
MIRROR_HIDDEN_LEAF = ".mirror_hidden"
CRITIC_MEMORY_LEAVES: Tuple[str, ...] = (".critic_hidden", ".critic_mirror_hidden")  # left out of the file, zero on a resume
UNWRITTEN_LEAF_PREFIXES: Tuple[str, ...] = CRITIC_MEMORY_LEAVES
# Leaves that a checkpoint may lack or have in excess. A missing leaf takes the template's value.
TRANSIENT_LEAF_PREFIXES: Tuple[str, ...] = (".env_state.info[", TEACHER_HIDDEN_LEAF, ROLLBACK_STREAK_LEAF, *LOGGING_STATE_LEAF_PREFIXES,
                                            MIRROR_HIDDEN_LEAF, *CRITIC_MEMORY_LEAVES)


def is_transient_leaf(name: str) -> bool:
    return name.startswith(TRANSIENT_LEAF_PREFIXES)


def check_leaf_names(expected: Sequence[str], names: Sequence[str]) -> Tuple[set, set]:
    """Return the (missing, extra) leaf names of a checkpoint. Raise unless all are transient."""
    missing, extra = set(expected) - set(names), set(names) - set(expected)
    strict_missing = sorted(name for name in missing if not is_transient_leaf(name))
    strict_extra = sorted(name for name in extra if not is_transient_leaf(name))
    if strict_missing or strict_extra:
        raise ValueError(f"Checkpoint does not match the train state: missing {strict_missing}, unexpected {strict_extra}")
    if TEACHER_HIDDEN_LEAF in missing or TEACHER_HIDDEN_LEAF in extra:
        from loguru import logger

        logger.warning("The train state was written without the recurrent teacher's memory: the teacher starts from zero in the running episodes"
                       if TEACHER_HIDDEN_LEAF in missing else "The train state carries a recurrent teacher's memory this arm has no teacher for: dropped")
    if any(name.startswith(CRITIC_MEMORY_LEAVES) for name in missing):
        from loguru import logger

        logger.warning("The train state holds no memory critic's memory (never written, PPOConfig.critic_memory): the critic's memory starts at zero")
    return missing, extra


def train_state_from_arrays(template: TrainState, arrays: Mapping[str, Any]) -> TrainState:
    paths, structure = jax.tree_util.tree_flatten_with_path(template)
    expected = [jax.tree_util.keystr(path) for path, _ in paths]
    missing, _ = check_leaf_names(expected, list(arrays))
    leaves = [
        leaf if name in missing else jnp.asarray(arrays[name], dtype=leaf.dtype).reshape(leaf.shape)
        for name, (_, leaf) in zip(expected, paths)
    ]
    return jax.tree_util.tree_unflatten(structure, leaves)


def save_train_state(path: str | os.PathLike, train_state: TrainState) -> None:
    write_train_state_arrays(path, train_state_arrays(train_state))


def host_train_state_arrays(train_state: TrainState) -> Dict[str, np.ndarray]:
    leaves, _ = jax.tree_util.tree_flatten_with_path(train_state)
    leaves = [(path, leaf) for path, leaf in leaves if not jax.tree_util.keystr(path).startswith(UNWRITTEN_LEAF_PREFIXES)]
    values = jax.device_get([leaf for _, leaf in leaves])
    return {jax.tree_util.keystr(path): np.asarray(value) for (path, _), value in zip(leaves, values)}


def write_train_state_arrays(path: str | os.PathLike, arrays: Mapping[str, np.ndarray]) -> None:
    with open(path, "wb") as handle:
        np.savez(handle, **arrays)


def load_train_state(path: str | os.PathLike, template: TrainState) -> TrainState:
    with np.load(path, allow_pickle=False) as archive:
        return train_state_from_arrays(template, {name: archive[name] for name in archive.files})


def train_state_iteration(path: str | os.PathLike) -> int:
    with np.load(path, allow_pickle=False) as archive:
        return int(archive[".iteration"])


def normalizer_state_dict(state: Normalizer) -> Dict[str, np.ndarray]:
    """Return a Normalizer as a dict with the buffer names of EmpiricalNormalization."""
    return {
        "_mean": np.array(state.mean, copy=True),
        "_var": np.array(state.var, copy=True),
        "_std": np.array(state.std, copy=True),
        "count": np.array(state.count, dtype=np.int64, copy=True),
    }


def normalizer_from_state_dict(mapping: Mapping[str, Any]) -> Normalizer:
    return Normalizer(
        mean=jnp.asarray(np.asarray(mapping["_mean"]), dtype=jnp.float32),
        var=jnp.asarray(np.asarray(mapping["_var"]), dtype=jnp.float32),
        std=jnp.asarray(np.asarray(mapping["_std"]), dtype=jnp.float32),
        count=jnp.asarray(np.asarray(mapping["count"]), dtype=jnp.float32),
    )
