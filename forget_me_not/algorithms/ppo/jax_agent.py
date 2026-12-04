from copy import deepcopy

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np
import optax
import torch
import torch.distributed as dist
from loguru import logger

from forget_me_not.algorithms.ppo.jax_network import JaxOptions
from forget_me_not.algorithms.ppo.jax_ppo import JaxPPO, OptimizerState
from forget_me_not.algorithms.ppo.memory_ppo import MemoryPPO
from forget_me_not.algorithms.ppo.recurrent_ppo import RecurrentPPO


def check_aux_terrain_is_computed(config, learner):
    if config.aux_terrain_coef > 0.0 and "aux_terrain" not in learner.metric_names:
        raise RuntimeError("aux_terrain_coef > 0 but the JAX learner does not compute Loss/aux_terrain: the auxiliary terrain loss is missing from JaxPPO.actor_loss")
    if getattr(config, "aux_moving_coef", 0.0) > 0.0 and "aux_moving" not in learner.metric_names:
        raise RuntimeError("aux_moving_coef > 0 but the JAX learner does not compute Loss/aux_moving: the moving-stone loss is missing from JaxPPO.actor_loss")
    if getattr(config, "aux_critic_coef", 0.0) > 0.0 and "aux_critic" not in learner.metric_names:
        raise RuntimeError("aux_critic_coef > 0 but the JAX learner does not compute Loss/aux_critic: the critic-term head's loss is missing from JaxPPO.actor_loss")


def check_teacher_is_computed(config, learner):
    if config.teacher_coef > 0.0 and ("teacher" not in learner.metric_names or getattr(learner, "teacher_parameters", None) is None):
        raise RuntimeError("teacher_coef > 0 but the JAX learner does not compute Loss/teacher: the distillation loss is missing from JaxPPO.actor_loss")


def check_aux_odometry_is_computed(config, learner):
    if getattr(config, "aux_odometry_coef", 0.0) > 0.0 and "aux_odometry" not in learner.metric_names:
        raise RuntimeError("aux_odometry_coef > 0 but the JAX learner does not compute Loss/aux_odometry: the odometry loss is missing from JaxPPO.actor_loss")
    if getattr(config, "aux_odometry_closure_coef", 0.0) > 0.0 and "aux_odometry_closure" not in learner.metric_names:
        raise RuntimeError("aux_odometry_closure_coef > 0 but the JAX learner does not compute Loss/aux_odometry_closure: the loop closure is missing from JaxPPO.actor_loss")


def check_aux_stationary_is_computed(config, learner):
    if getattr(config, "aux_stationary_coef", 0.0) > 0.0 and "aux_stationary" not in learner.metric_names:
        raise RuntimeError("aux_stationary_coef > 0 but the JAX learner does not compute Loss/aux_stationary: the stationary loss is missing from JaxPPO.actor_loss")


class JaxPPOAgent(MemoryPPO):
    axis_name = None  # jax.pmap axis, set before setup
    keeps_mirror_memory = False

    def setup(self):
        self._setup_models_and_optimizer()
        self._setup_storage()
        # Use local_devices because jax.devices() also lists the devices of other processes
        self.jax_device = jax.local_devices(backend="gpu")[torch.device(self.device).index or 0] if self.device.startswith("cuda") else jax.local_devices(backend="cpu")[0]
        symmetry = None
        if self.use_symmetry:
            symmetry = self._symmetry_tables()
        self._set_odometer_mirror()
        with jax.default_device(self.jax_device):
            from forget_me_not.algorithms.ppo import speed_switches

            gru_unroll = speed_switches.gru_unroll(self.config.jax_gru_unroll)
            self.learner = JaxPPO(self.actor, self.critic, self.config, JaxOptions(bf16=self.bf16_mixed_precision, gru_unroll=gru_unroll, gradient_microbatches=self.config.jax_gradient_microbatches), self.jax_device, symmetry, axis_name=self.axis_name, teacher=self.teacher)
            if getattr(self.learner, "mirrors_memory", False) and not self.keeps_mirror_memory:
                raise NotImplementedError("use_symmetry on a memory backbone trains in the JAX environment only (run.py --env jax)")
            check_aux_terrain_is_computed(self.config, self.learner)
            check_teacher_is_computed(self.config, self.learner)
            check_aux_odometry_is_computed(self.config, self.learner)
            check_aux_stationary_is_computed(self.config, self.learner)
            self.key = jax.device_put(jax.random.PRNGKey(torch.initial_seed() % 2**32), self.jax_device)
            self.learning_rates = jax.device_put(jnp.array((self.actor_learning_rate, self.critic_learning_rate)), self.jax_device)
            self.hidden = jax.device_put(jnp.zeros((self.env.num_envs, self.learner.actor.state_dim)), self.jax_device)
        self.previous_dones = torch.zeros(self.env.num_envs, device=self.device, dtype=torch.bool)
        self.previous_normalizer_state = None
        self.reset_hidden = jax.jit(lambda hidden, dones: hidden * (~dones[:, None]))
        logger.info(f"PPO backend: JAX on {self.jax_device}; gradient chunks={self.config.jax_gradient_microbatches}")

    def _set_odometer_mirror(self):
        module = getattr(self.actor, "actor_module", None)
        if not bool(getattr(module, "odometer_mirror", False)):
            return
        from forget_me_not.environments.jax import mirror as mirror_module

        index, sign = mirror_module.scaffold_tables(self.env, {"actor_obs": list(self.actor_obs_keys)}, int(self.num_act))["actor_obs"]
        if index.shape[0] != self._get_obs_dim(self.actor_obs_keys):
            raise ValueError(f"the odometer's mirror table is {index.shape[0]} wide, the actor observation {self._get_obs_dim(self.actor_obs_keys)}")
        module.set_odometer_mirror(index, sign)
        logger.info("OdometerConfig.mirror_equivariant: the odometer also reads the mirrored actor observation ({} columns, {} flipped)",
                    index.shape[0], int((sign < 0).sum()))

    def _symmetry_tables(self):
        symmetry = {}
        for name, keys in (("actor_obs", self.actor_obs_keys), ("critic_obs", self.critic_obs_keys), ("actions", None)):
            width = self.num_act if keys is None else self._get_obs_dim(keys)
            tags = torch.arange(1, width + 1, device=self.device, dtype=torch.float32)[None]
            mirrored = self.symmetry_utils.augment_actions(tags)[1] if keys is None else self.symmetry_utils.augment_observations(tags, self.env, keys)[1]
            indices, signs = mirrored.abs().long() - 1, mirrored.sign()
            probe = torch.randn((2, width), device=self.device)
            expected = self.symmetry_utils.augment_actions(probe)[2:] if keys is None else self.symmetry_utils.augment_observations(probe, self.env, keys)[2:]
            torch.testing.assert_close(probe[:, indices] * signs, expected)
            symmetry[name] = (self.to_jax(indices), self.to_jax(signs))
        return symmetry

    def to_jax(self, tensor):
        return jax.dlpack.from_dlpack(tensor.detach().contiguous(), copy=False)

    TRAINING_BATCH = ("actor_obs", "critic_obs", "actions", "values", "actions_log_prob", "dones", "returns", "advantages")

    def _training_batch(self):
        return {name: self.to_jax(self.storage[name] if name in ("actor_obs", "critic_obs", "actions") else self.storage[name][..., 0]) for name in self.TRAINING_BATCH}

    def _teacher_argument(self):
        return {} if self.learner.teacher_parameters is None else {"teacher_parameters": self.learner.teacher_parameters}

    def _replay_after_rollback(self, batch):
        """Rebuild the memory under the restored parameters by replaying the rollout."""
        self.key, hidden_key = jax.random.split(self.key)
        resets = self.learner.replay_resets(batch)
        initial, self.rollout_hidden = self.rollout_hidden, None
        self.hidden = self.learner.rebuild_hidden_rows(self.learner.actor_state.parameters, batch["actor_obs"], resets, hidden_key, self.rebuild_rows(),
                                                       into=self.hidden, initial=initial)
        self.hidden.block_until_ready()
        del initial

    REBUILD_CHUNK_BYTES = 256 * 2**20

    def rebuild_rows(self):
        """Return the number of parallel environments per replay chunk."""
        rows = max(1, self.env.num_envs // self.config.num_mini_batches)
        while rows > 1 and rows * self.learner.actor.state_dim * 4 > self.REBUILD_CHUNK_BYTES:
            rows //= 2
        return rows

    def learn(self):
        if getattr(self.config, "kl_rollback_max_streak", None) is not None:
            raise NotImplementedError("kl_rollback_max_streak is implemented on the JAX-environment driver only (forget_me_not.algorithms.ppo.jax_env_trainer)")
        if getattr(getattr(self, "learner", None), "teacher_recurrent", False):
            raise NotImplementedError("a recurrent (memory-core) teacher is implemented on the JAX-environment driver only (forget_me_not.algorithms.ppo.jax_env_trainer)")
        if getattr(getattr(self, "learner", None), "critic_memory", False):
            raise NotImplementedError("PPOConfig.critic_memory is implemented on the JAX-environment driver only (forget_me_not.algorithms.ppo.jax_env_trainer)")
        if getattr(getattr(self, "learner", None), "side_odometer", None) is not None:
            raise NotImplementedError("ModuleConfig.odometer is implemented on the JAX-environment driver only (forget_me_not.algorithms.ppo.jax_env_trainer)")
        self.hidden = jnp.zeros_like(self.hidden)
        self.previous_dones.zero_()
        super().learn()

    def _rollout_step(self, obs_dict):
        self.rollout_hidden = self.reset_hidden(self.hidden, self.to_jax(self.previous_dones))
        buffer = self.learner.rollout_buffer(self.learner.actor_state.parameters, self.rollout_hidden)
        with torch.inference_mode():
            for _ in range(self.config.num_steps_per_env):
                actor_obs = self._normalize_actor_obs(torch.cat([obs_dict[name] for name in self.actor_obs_keys], dim=-1))
                critic_obs = self._normalize_critic_obs(torch.cat([obs_dict[name] for name in self.critic_obs_keys], dim=-1))
                actions, values, log_prob, self.hidden, self.key, buffer = self.learner.act_with_rollout_buffer(self.learner.actor_state.parameters, self.learner.critic_state.parameters, self.to_jax(actor_obs), self.to_jax(critic_obs), self.hidden, self.to_jax(self.previous_dones), self.key, buffer)
                actions = torch.from_dlpack(actions)
                obs_dict, rewards, dones, infos = self.env.step({"actions": actions})
                final_rewards = rewards.clone()
                if infos["time_outs"].any():
                    # Evaluate the full batch so that JAX compiles a single program
                    final_obs = self._normalize_critic_obs(torch.cat([infos["final_observations"][name] for name in self.critic_obs_keys], dim=-1), update=False)
                    self.key, value_key = jax.random.split(self.key)
                    final_values = torch.from_dlpack(self.learner.value(self.learner.critic_state.parameters, self.to_jax(final_obs), value_key))
                    final_rewards[infos["time_outs"]] += self.config.gamma * final_values[infos["time_outs"]]
                self.storage.add(actor_obs=actor_obs, critic_obs=critic_obs, actions=actions, rewards=final_rewards[:, None], values=torch.from_dlpack(values)[:, None], actions_log_prob=torch.from_dlpack(log_prob)[:, None], dones=dones[:, None])
                self.previous_dones.copy_(dones)
                if self.log_dir is not None:
                    self.logging_helper.update_episode_stats(rewards, dones, infos)
            critic_obs = self._normalize_critic_obs(torch.cat([obs_dict[name] for name in self.critic_obs_keys], dim=-1), update=False)
            self.key, value_key = jax.random.split(self.key)
            last_values = self.learner.value(self.learner.critic_state.parameters, self.to_jax(critic_obs), value_key)
            returns, advantages = self.learner.gae(self.to_jax(self.storage["rewards"][..., 0]), self.to_jax(self.storage["values"][..., 0]), self.to_jax(self.storage["dones"][..., 0]), last_values)
            self.storage["returns"] = torch.from_dlpack(returns)[..., None]
            self.storage["advantages"] = torch.from_dlpack(advantages)[..., None]
        return obs_dict

    def _training_step(self):
        with jax.default_device(self.jax_device):
            batch = self._training_batch()
            normalizer_state = deepcopy(self.actor_obs_normalizer.state_dict())
            if self.previous_normalizer_state is None:
                self.previous_normalizer_state = normalizer_state
            self.key, update_key = jax.random.split(self.key)
            if self.is_multi_gpu:
                metrics, rollback = self.distributed_update(batch, update_key)
            else:
                self.learner.actor_state, self.learner.critic_state, self.learner.previous_actor_state, metrics, rollback, self.learning_rates = self.learner.update(self.learner.actor_state, self.learner.critic_state, self.learner.previous_actor_state, batch, self.rollout_hidden, update_key, jnp.asarray(self.current_learning_iteration), self.learning_rates, **self._teacher_argument())
            jax.block_until_ready((self.learner.actor_state, self.learner.critic_state, metrics, rollback))
            losses = dict(zip(self.learner.metric_names, np.asarray(metrics).tolist()))
            self.actor_learning_rate, self.critic_learning_rate = np.asarray(self.learning_rates).tolist()
            if bool(rollback):
                self.actor_obs_normalizer.load_state_dict(self.previous_normalizer_state)
                self.policy_rollback_count += 1
                logger.warning(f"Policy rollback at iteration {self.current_learning_iteration}: KL={losses['KL']:.6g}")
                if self.learner.actor.recurrent:
                    self._replay_after_rollback(batch)
            else:
                self.previous_normalizer_state = normalizer_state
            if self.config.kl_rollback_threshold is not None:
                losses["policy_rollback"] = float(rollback)
                losses["policy_rollback_count"] = float(self.policy_rollback_count)
            self.storage.clear()
            return losses

    def distributed_update(self, batch, key):
        batch, sample_count = self.learner.prepare_batch(batch)
        old_actor = self.learner.actor_state
        totals = jnp.zeros(7)
        nr_updates = self.config.num_learning_epochs * self.config.num_mini_batches
        teacher_argument = self._teacher_argument()
        for epoch in range(self.config.num_learning_epochs):
            indices = jax.random.permutation(jax.random.fold_in(key, epoch), sample_count).reshape(self.config.num_mini_batches, -1)
            for minibatch in range(self.config.num_mini_batches):
                update_index = self.current_learning_iteration * nr_updates + epoch * self.config.num_mini_batches + minibatch
                actor_gradients, critic_gradients, metrics = self.learner.gradients(self.learner.actor_state.parameters, self.learner.critic_state.parameters, batch, self.rollout_hidden, indices[minibatch], jax.random.fold_in(key, update_index + nr_updates), **teacher_argument)
                flat, unravel = ravel_pytree((actor_gradients, critic_gradients))
                # Clone before the in-place all_reduce because JAX buffers are immutable
                reduced = torch.from_dlpack(flat).clone()
                dist.all_reduce(reduced)
                reduced /= self.gpu_world_size
                actor_gradients, critic_gradients = unravel(self.to_jax(reduced))
                kl = torch.from_dlpack(metrics[3]).clone()
                dist.all_reduce(kl)
                metrics = metrics.at[3].set(self.to_jax(kl / self.gpu_world_size))
                self.learner.actor_state, self.learner.critic_state, self.learning_rates = self.learner.apply_gradients(self.learner.actor_state, self.learner.critic_state, actor_gradients, critic_gradients, jnp.asarray(update_index))
                totals += metrics
        metrics = totals / nr_updates
        rollback = False
        if self.config.kl_rollback_threshold is not None:
            rollback = not np.isfinite(float(metrics[3])) or float(metrics[3]) > self.config.kl_rollback_threshold
            if rollback:
                self.learner.actor_state = self.learner.previous_actor_state
        if not rollback:
            self.learner.previous_actor_state = old_actor
        return metrics, rollback

    def sync_torch_models(self):
        with torch.no_grad():
            for name, parameter in self.actor.actor_module.named_parameters():
                parameter.copy_(torch.from_dlpack(self.learner.actor_state.parameters["network"][name]))
            self.actor.log_std.copy_(torch.from_dlpack(self.learner.actor_state.parameters["log_std"]))
            for name, parameter in self.critic.critic_module.named_parameters():
                parameter.copy_(torch.from_dlpack(self.learner.critic_state.parameters[name]))

    def _post_epoch_logging(self, it, loss_dict):
        with torch.no_grad():
            self.actor.log_std.copy_(torch.from_dlpack(self.learner.actor_state.parameters["log_std"]))
        super()._post_epoch_logging(it, loss_dict)

    def torch_actor_state(self, state):
        return {"log_std": torch.from_numpy(np.array(state.parameters["log_std"], copy=True)), **{"actor_module." + name: torch.from_numpy(np.array(array, copy=True)) for name, array in state.parameters["network"].items()}}

    def torch_optimizer_state(self, state, model, optimizer, learning_rate):
        result = {"state": {}, "param_groups": deepcopy(optimizer.state_dict()["param_groups"])}
        result["param_groups"][0]["lr"] = learning_rate
        if isinstance(optimizer, torch.optim.SGD):
            return result
        for index, (name, _) in enumerate(model.named_parameters()):
            if name == "log_std":
                mean, variance = state.optimizer.mu["log_std"], state.optimizer.nu["log_std"]
            elif name.startswith("actor_module."):
                mean, variance = state.optimizer.mu["network"][name.removeprefix("actor_module.")], state.optimizer.nu["network"][name.removeprefix("actor_module.")]
            else:
                mean, variance = state.optimizer.mu[name.removeprefix("critic_module.")], state.optimizer.nu[name.removeprefix("critic_module.")]
            result["state"][index] = {"step": torch.tensor(float(state.optimizer.count)), "exp_avg": torch.from_numpy(np.array(mean, copy=True)), "exp_avg_sq": torch.from_numpy(np.array(variance, copy=True))}
        return result

    def save(self, path, infos=None):
        self.sync_torch_models()
        checkpoint = {
            "actor_model_state_dict": self.actor.state_dict(), "critic_model_state_dict": self.critic.state_dict(),
            "actor_optimizer_state_dict": self.torch_optimizer_state(self.learner.actor_state, self.actor, self.actor_optimizer, self.actor_learning_rate),
            "critic_optimizer_state_dict": self.torch_optimizer_state(self.learner.critic_state, self.critic, self.critic_optimizer, self.critic_learning_rate),
            "actor_obs_normalizer_state_dict": self.actor_obs_normalizer.state_dict() if self.empirical_normalization else None,
            "critic_obs_normalizer_state_dict": self.critic_obs_normalizer.state_dict() if self.empirical_normalization else None,
            "iter": self.current_learning_iteration, "infos": infos,
            "jax_rng_key": torch.from_numpy(np.array(self.key, dtype=np.int64)),
        }
        checkpoint.update(self._checkpoint_metadata(iteration=self.current_learning_iteration))
        if self.config.kl_rollback_threshold is not None:
            checkpoint["previous_policy_state"] = None if self.previous_normalizer_state is None else {"actor": self.torch_actor_state(self.learner.previous_actor_state), "optimizer": self.torch_optimizer_state(self.learner.previous_actor_state, self.actor, self.actor_optimizer, self.actor_learning_rate), "normalizer": self.previous_normalizer_state}
            checkpoint["policy_rollback_count"] = self.policy_rollback_count
        env_state = self._collect_env_state()
        if env_state:
            checkpoint["env_state"] = env_state
        self.logging_helper.save_checkpoint_artifact(checkpoint, path)

    def import_optimizer(self, parameters, model, checkpoint):
        optimizer = self.learner.adam.init(parameters)
        if not checkpoint["state"]:
            return OptimizerState(parameters, optimizer)
        mean, variance = jax.tree.map(jnp.zeros_like, parameters), jax.tree.map(jnp.zeros_like, parameters)
        steps = []
        for index, (name, _) in enumerate(model.named_parameters()):
            if index not in checkpoint["state"]:
                continue
            saved = checkpoint["state"][index]
            steps.append(int(saved["step"]))
            first, second = jnp.asarray(saved["exp_avg"].cpu().numpy()), jnp.asarray(saved["exp_avg_sq"].cpu().numpy())
            if name == "log_std":
                mean["log_std"], variance["log_std"] = first, second
            elif name.startswith("actor_module."):
                mean["network"][name.removeprefix("actor_module.")], variance["network"][name.removeprefix("actor_module.")] = first, second
            else:
                mean[name.removeprefix("critic_module.")], variance[name.removeprefix("critic_module.")] = first, second
        assert len(set(steps)) <= 1, "PPO Adam parameters must have matching update counts."
        return OptimizerState(parameters, optax.ScaleByAdamState(jnp.asarray(steps[0] if steps else 0, dtype=jnp.int32), mean, variance))

    def load(self, ckpt_path):
        if ckpt_path is None:
            return None
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.actor.load_state_dict(checkpoint["actor_model_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_model_state_dict"])
        if self.empirical_normalization:
            for name, normalizer in (("actor_obs_normalizer_state_dict", self.actor_obs_normalizer), ("critic_obs_normalizer_state_dict", self.critic_obs_normalizer)):
                if name in checkpoint and checkpoint[name] is not None:
                    normalizer.load_state_dict(checkpoint[name])
        with jax.default_device(self.jax_device):
            actor_parameters = {"network": self.learner.actor.parameters(self.actor.actor_module), "log_std": jnp.asarray(self.actor.log_std.detach().cpu().numpy())}
            critic_parameters = self.learner.critic.parameters(self.critic.critic_module)
            self.learner.actor_state = self.import_optimizer(actor_parameters, self.actor, checkpoint["actor_optimizer_state_dict"] if self.config.load_optimizer else {"state": {}})
            self.learner.critic_state = self.import_optimizer(critic_parameters, self.critic, checkpoint["critic_optimizer_state_dict"] if self.config.load_optimizer else {"state": {}})
            if self.config.load_optimizer:
                self.actor_learning_rate = checkpoint["actor_optimizer_state_dict"]["param_groups"][0]["lr"]
                self.critic_learning_rate = checkpoint["critic_optimizer_state_dict"]["param_groups"][0]["lr"]
            self.learning_rates = jax.device_put(jnp.array((self.actor_learning_rate, self.critic_learning_rate)), self.jax_device)
            self.learner.previous_actor_state = jax.tree.map(lambda array: jnp.array(array, copy=True), self.learner.actor_state)
            self.previous_normalizer_state = deepcopy(self.actor_obs_normalizer.state_dict())
            self.policy_rollback_count = 0
            if self.config.load_optimizer and self.config.kl_rollback_threshold is not None and "previous_policy_state" in checkpoint and checkpoint["previous_policy_state"] is not None:
                previous = checkpoint["previous_policy_state"]
                previous_parameters = {"network": {name.removeprefix("actor_module."): jnp.asarray(array.cpu().numpy()) for name, array in previous["actor"].items() if name.startswith("actor_module.")}, "log_std": jnp.asarray(previous["actor"]["log_std"].cpu().numpy())}
                self.learner.previous_actor_state = self.import_optimizer(previous_parameters, self.actor, previous["optimizer"])
                self.previous_normalizer_state = previous["normalizer"]
                self.policy_rollback_count = checkpoint["policy_rollback_count"]
            self.learner.actor_state, self.learner.critic_state, self.learner.previous_actor_state = jax.device_put((self.learner.actor_state, self.learner.critic_state, self.learner.previous_actor_state), self.jax_device)
            if self.config.load_optimizer and "jax_rng_key" in checkpoint:
                self.key = jax.device_put(jnp.asarray(checkpoint["jax_rng_key"].numpy(), dtype=jnp.uint32), self.jax_device)
                if self.is_multi_gpu:
                    self.key = jax.random.fold_in(self.key, self.gpu_global_rank)
        self.current_learning_iteration = checkpoint["iter"] + 1
        self._restore_env_state(checkpoint["env_state"] if "env_state" in checkpoint else None)
        logger.info(f"Loaded PPO checkpoint into JAX: {ckpt_path}")
        return checkpoint["infos"] if "infos" in checkpoint else None

    def get_inference_policy(self, device=None):
        self.sync_torch_models()
        return super().get_inference_policy(device)

    def _pre_evaluate_policy(self, reset_env=True):
        self.sync_torch_models()
        self.actor.reset()
        super()._pre_evaluate_policy(reset_env)

    def env_step(self, actor_state):
        actor_state = super().env_step(actor_state)
        self.actor.reset(actor_state["dones"])
        return actor_state

    def export(self, onnx_file_path):
        self.sync_torch_models()
        super().export(onnx_file_path)

    def _export_onnx_graph(self, onnx_file_path):
        if self.learner.actor.recurrent:
            RecurrentPPO._export_onnx_graph(self, onnx_file_path)
        else:
            super()._export_onnx_graph(onnx_file_path)
