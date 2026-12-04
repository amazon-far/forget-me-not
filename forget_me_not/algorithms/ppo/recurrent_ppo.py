from copy import deepcopy

import torch
from torch import nn

from forget_me_not.algorithms.ppo.memory_ppo import MemoryPPO


class RecurrentPPO(MemoryPPO):
    def learn(self):
        self.actor.reset()
        super().learn()

    def _rollout_step(self, obs_dict):
        if self.actor.actor_module.hidden.shape[1] != self.env.num_envs:
            self.actor.actor_module.hidden = self.actor.actor_module.initial_state(self.env.num_envs)
        self.rollout_hidden = self.actor.actor_module.hidden.detach().clone()
        return super()._rollout_step(obs_dict)

    def _mini_batch_generator(self):
        assert not self.use_symmetry, "Recurrent PPO requires no symmetry; mirrored trajectories need their own recurrent states."
        assert self.env.num_envs % self.config.num_mini_batches == 0, "Sequence minibatches must contain an equal number of complete environment trajectories."
        try:
            for _ in range(self.config.num_learning_epochs):
                indices = torch.randperm(self.env.num_envs, device=self.device)
                for env_ids in indices.chunk(self.config.num_mini_batches):
                    self.actor.actor_module.sequence_hidden = self.rollout_hidden[:, env_ids]
                    self.actor.actor_module.sequence_dones = self.storage["dones"][:, env_ids]
                    yield {name: buffer[:, env_ids].flatten(0, 1) for name, buffer in self.storage._buffers.items()}
        finally:
            self.actor.actor_module.sequence_hidden = None
            self.actor.actor_module.sequence_dones = None

    def _training_step(self):
        loss_dict = super()._training_step()
        # After a policy rollback, compute the recurrent state again with the restored weights.
        if "policy_rollback" in loss_dict and loss_dict["policy_rollback"]:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.bf16_mixed_precision):
                self.actor.actor_module.hidden = self.actor.actor_module.initial_state(self.env.num_envs)
                for env_ids in torch.arange(self.env.num_envs, device=self.device).chunk(self.config.num_mini_batches):
                    _, hidden = self.actor.actor_module.forward_sequence(self.storage["actor_obs"][:, env_ids].flatten(0, 1), self.storage["dones"][:, env_ids], self.actor.actor_module.initial_state(env_ids.numel()))
                    self.actor.actor_module.hidden[:, env_ids] = hidden
        return loss_dict

    def _pre_evaluate_policy(self, reset_env=True):
        self.actor.reset()
        super()._pre_evaluate_policy(reset_env)

    def env_step(self, actor_state):
        actor_state = super().env_step(actor_state)
        self.actor.reset(actor_state["dones"])
        return actor_state

    def _export_onnx_graph(self, onnx_file_path):
        class RecurrentExport(nn.Module):
            def __init__(self, actor, normalizer):
                super().__init__()
                self.module = deepcopy(actor.actor_module)
                self.normalizer = deepcopy(normalizer)
                self.mean_clip = actor.mean_clip

            def forward(self, observation, hidden):
                actions, next_hidden = self.module.forward_step(self.normalizer(observation), hidden)
                if self.mean_clip is not None:
                    actions = actions.clamp(-self.mean_clip, self.mean_clip)
                return actions, next_hidden

        wrapper = RecurrentExport(self.actor, self.actor_obs_normalizer).eval()
        torch.onnx.export(
            wrapper,
            (self._get_zero_input(), self.actor.actor_module.initial_state(1)),
            onnx_file_path,
            input_names=["actor_obs", "hidden"],
            output_names=["actions", "next_hidden"],
            dynamic_axes={"actor_obs": {0: "batch"}, "hidden": {1: "batch"}, "actions": {0: "batch"}, "next_hidden": {1: "batch"}},
            opset_version=17,
            dynamo=False,
        )
