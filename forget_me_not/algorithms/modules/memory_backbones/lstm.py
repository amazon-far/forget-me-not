import torch
from torch import nn

from forget_me_not.algorithms.modules.memory import MemoryModule, register_memory_module


@register_memory_module("LSTM")
class LSTMModule(MemoryModule):
    """LSTM memory backbone with one layer. The state is [h, c]."""

    supports_backbone_frame_stride = True
    supports_side_odometer = True

    @property
    def state_dim(self) -> int:
        return self.backbone_state_dim + self.stride_state_dim + self.odometer_side_state_dim

    @property
    def backbone_state_dim(self) -> int:
        return 2 * self.module_config_dict.gru_hidden_dim

    def _build_memory_backbone(self, module_config):
        self.hidden_dim = module_config.gru_hidden_dim
        self.lstm_input = nn.Linear(module_config.obs_encoding_dim, 4 * self.hidden_dim, bias=False)
        self.lstm_recurrent = nn.Linear(self.hidden_dim, 4 * self.hidden_dim)
        self.memory_dim = self.hidden_dim
        width = int(getattr(module_config, "gru_down_projection_dim", 0) or 0)
        if width:
            self.lstm_down_projection = nn.Linear(self.hidden_dim, width)
            self.memory_dim = width

    def _readout(self, memory):
        projection = getattr(self, "lstm_down_projection", None)
        return memory if projection is None else projection(memory)

    def init_backbone_parameters(self):
        # Flax LSTM initialization. The constant corrects the standard deviation after truncation.
        std = self.module_config_dict.obs_encoding_dim**-0.5 / 0.8796256610342398
        nn.init.trunc_normal_(self.lstm_input.weight, std=std, a=-2 * std, b=2 * std)
        for weight in self.lstm_recurrent.weight.chunk(4, dim=0):
            nn.init.orthogonal_(weight)
        nn.init.zeros_(self.lstm_recurrent.bias)

    def _gate(self, lstm_input, hidden):
        h, c = hidden[0].chunk(2, dim=-1)
        input_gate, forget_gate, candidate, output_gate = (lstm_input + self.lstm_recurrent(h)).chunk(4, dim=-1)
        c = torch.sigmoid(forget_gate) * c + torch.sigmoid(input_gate) * torch.tanh(candidate)
        h = torch.sigmoid(output_gate) * torch.tanh(c)
        return h, torch.cat((h, c), dim=-1)[None]

    def _backbone_step(self, x, hidden):
        memory, hidden = self._gate(self.lstm_input(x), hidden)
        return self._readout(memory), hidden

    def _backbone_sequence(self, x, dones, hidden):
        lstm_input = self.lstm_input(x)
        outputs = []
        for step in range(x.shape[0]):
            memory, hidden = self._gate(lstm_input[step], hidden)
            hidden = hidden * (~dones[step]).to(hidden.dtype)[None, :, :]
            outputs.append(memory)
        return self._readout(torch.stack(outputs)), hidden
