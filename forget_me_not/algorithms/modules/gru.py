import torch
from torch import nn

from forget_me_not.algorithms.modules.memory import EXTEROCEPTION_TERMS, MemoryModule, register_memory_module  # noqa: F401


def _readout(module, memory):
    projection = getattr(module, "gru_down_projection", None)
    return memory if projection is None else projection(memory)


@register_memory_module("GRU")
class GRUModule(MemoryModule):
    supports_backbone_frame_stride = True
    supports_side_odometer = True

    @property
    def state_dim(self) -> int:
        return self.module_config_dict.gru_hidden_dim + self.stride_state_dim + self.odometer_side_state_dim

    @property
    def backbone_state_dim(self) -> int:
        return self.module_config_dict.gru_hidden_dim

    def _build_memory_backbone(self, module_config):
        self.memory_input = nn.Linear(module_config.obs_encoding_dim, 3 * module_config.gru_hidden_dim)
        self.gru_recurrent = nn.Linear(module_config.gru_hidden_dim, 3 * module_config.gru_hidden_dim, bias=False)
        self.gru_candidate_bias = nn.Parameter(torch.zeros(module_config.gru_hidden_dim))
        self.memory_dim = module_config.gru_hidden_dim
        width = int(getattr(module_config, "gru_down_projection_dim", 0) or 0)
        if width:
            self.gru_down_projection = nn.Linear(module_config.gru_hidden_dim, width)
            self.memory_dim = width

    def init_backbone_parameters(self):
        # Flax GRU defaults: truncated LeCun normal input weights, orthogonal recurrent weights
        std = self.module_config_dict.obs_encoding_dim**-0.5 / 0.8796256610342398
        nn.init.trunc_normal_(self.memory_input.weight, std=std, a=-2 * std, b=2 * std)
        for weight in self.gru_recurrent.weight.chunk(3, dim=0):
            nn.init.orthogonal_(weight)

    def _gate(self, memory_input, hidden):
        input_reset, input_update, input_candidate = memory_input.chunk(3, dim=-1)
        hidden_reset, hidden_update, hidden_candidate = self.gru_recurrent(hidden[0]).chunk(3, dim=-1)
        reset = torch.sigmoid(input_reset + hidden_reset)
        update = torch.sigmoid(input_update + hidden_update)
        candidate = torch.tanh(input_candidate + reset * (hidden_candidate + self.gru_candidate_bias))
        next_hidden = (1.0 - update) * candidate + update * hidden[0]
        return next_hidden, next_hidden[None]

    def _backbone_step(self, x, hidden):
        memory, hidden = self._gate(self.memory_input(x), hidden)
        return _readout(self, memory), hidden

    def _backbone_sequence(self, x, dones, hidden):
        if self.module_config_dict.gru_backend == "native" and x.is_cuda:
            memory, hidden = self._native_sequence(x, dones, hidden)
            return _readout(self, memory), hidden
        memory_input = self.memory_input(x)
        outputs = []
        for step in range(x.shape[0]):
            memory, hidden = self._gate(memory_input[step], hidden)
            hidden = hidden * (~dones[step]).to(hidden.dtype)[None, :, :]
            outputs.append(memory)
        return _readout(self, torch.stack(outputs)), hidden

    @torch.compiler.disable
    def _native_sequence(self, gru_features, dones, hidden):
        # Split the rollout at episode ends and pack the segments, so that no state crosses a reset
        steps, batch = dones.shape[:2]
        gru_features = gru_features.flatten(0, 1)
        starts = torch.cat((torch.ones((batch, 1), device=dones.device, dtype=torch.bool), dones[:-1, :, 0].T), dim=1).flatten().nonzero().flatten()
        lengths = torch.cat((starts[1:], starts.new_tensor([steps * batch]))) - starts
        lengths, order = lengths.sort(descending=True)
        starts = starts[order]
        time = torch.arange(steps, device=dones.device)[:, None]
        valid = time < lengths[None]
        indices = ((starts[None] % steps + time) * batch + starts[None] // steps)[valid]
        batch_sizes = valid.sum(dim=1).cpu()
        batch_sizes = batch_sizes[batch_sizes > 0]
        initial_hidden = hidden[:, starts // steps] * (starts % steps == 0)[None, :, None]
        # Run the cuDNN GRU with this module's own weights
        with torch.autocast(device_type="cuda", enabled=False), torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, benchmark=torch.backends.cudnn.benchmark, benchmark_limit=torch.backends.cudnn.benchmark_limit, deterministic=torch.backends.cudnn.deterministic, allow_tf32=False):
            outputs, _ = torch._VF.gru(
                gru_features[indices].float(), batch_sizes, initial_hidden.float(),
                [self.memory_input.weight, self.gru_recurrent.weight, self.memory_input.bias, torch.cat((self.gru_candidate_bias.new_zeros(2 * self.module_config_dict.gru_hidden_dim), self.gru_candidate_bias))],
                True, 1, 0.0, self.training and torch.is_grad_enabled(), False,
            )
            memory = outputs.new_empty((steps * batch, self.module_config_dict.gru_hidden_dim)).index_copy(0, indices, outputs)
        memory = memory.reshape(steps, batch, -1)
        next_hidden = memory[-1][None] * (~dones[-1]).to(memory.dtype)[None]
        return memory, next_hidden
