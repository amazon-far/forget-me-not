import torch
from torch import nn
from torch.nn import functional as F

from forget_me_not.algorithms.modules.memory import MemoryModule, register_memory_module

RMS_NORM_EPS = 1e-6
NORMALIZE_EPS = 1e-12
BETA_INIT_STD = 0.02


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=RMS_NORM_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def delta_rule(state, k, q, v, beta):
    """Write v at k, then read at q. state [B, H, dh, dh], k, q, v [B, H, dh], beta [B, H]."""
    # Same as S (I - beta k k^T) + beta v k^T, written as an error correction
    read = torch.matmul(state, k.unsqueeze(-1)).squeeze(-1)
    state = state + beta[..., None, None] * (v - read).unsqueeze(-1) * k.unsqueeze(-2)
    return state, torch.matmul(state, q.unsqueeze(-1)).squeeze(-1)


class DeltaNetBlock(nn.Module):
    def __init__(self, d_model, num_heads, dim_feedforward, beta_scale=1.0):
        super().__init__()
        assert d_model % num_heads == 0, "deltanet_d_model must be divisible by deltanet_nhead"
        assert 0.0 < beta_scale <= 2.0, "deltanet_beta_scale must lie in (0, 2] (2: the negative-eigenvalue DeltaNet)"
        self.beta_scale = float(beta_scale)
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attention_norm = RMSNorm(d_model)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj = nn.Linear(d_model, num_heads)
        self.output_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.feedforward_norm = RMSNorm(d_model)
        self.feedforward_gate = nn.Linear(d_model, dim_feedforward, bias=False)
        self.feedforward_up = nn.Linear(d_model, dim_feedforward, bias=False)
        self.feedforward_out = nn.Linear(dim_feedforward, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.beta_proj.weight, std=BETA_INIT_STD)
        nn.init.zeros_(self.beta_proj.bias)
        for norm in (self.attention_norm, self.output_norm, self.feedforward_norm):
            nn.init.ones_(norm.weight)

    def projections(self, h):
        normalized = self.attention_norm(h)
        heads = normalized.shape[:-1] + (self.num_heads, self.head_dim)
        k = F.normalize(F.silu(self.k_proj(normalized)).reshape(heads), dim=-1, eps=NORMALIZE_EPS)
        q = F.normalize(F.silu(self.q_proj(normalized)).reshape(heads), dim=-1, eps=NORMALIZE_EPS)
        v = self.v_proj(normalized).reshape(heads)
        beta = torch.sigmoid(self.beta_proj(normalized))
        return k, q, v, (beta if self.beta_scale == 1.0 else self.beta_scale * beta)

    def readout(self, h, o):
        h = h + self.out_proj(self.output_norm(o.flatten(-2)))
        normalized = self.feedforward_norm(h)
        return h + self.feedforward_out(F.silu(self.feedforward_gate(normalized)) * self.feedforward_up(normalized))

    def step(self, h, state):
        k, q, v, beta = self.projections(h)
        state, o = delta_rule(state, k, q, v, beta)
        return self.readout(h, o), state

    def sequence(self, h, dones, state):
        k, q, v, beta = self.projections(h)
        keep = (~dones).to(state.dtype)[:, :, :, None, None]
        outputs = []
        for step in range(h.shape[0]):
            state, o = delta_rule(state, k[step], q[step], v[step], beta[step])
            state = state * keep[step]
            outputs.append(o)
        return self.readout(h, torch.stack(outputs)), state


@register_memory_module("DELTANET")
class DeltaNetModule(MemoryModule):
    """DeltaNet memory backbone with delta-rule linear attention."""

    supports_backbone_frame_stride = True

    supports_side_odometer = True

    @property
    def state_dim(self) -> int:
        return self.backbone_state_dim + self.stride_state_dim + self.odometer_side_state_dim

    @property
    def backbone_state_dim(self) -> int:
        config = self.module_config_dict
        return config.deltanet_num_layers * (config.deltanet_d_model * config.deltanet_d_model // config.deltanet_nhead)

    def _build_memory_backbone(self, module_config):
        self.d_model = module_config.deltanet_d_model
        self.num_heads = module_config.deltanet_nhead
        self.head_dim = self.d_model // self.num_heads
        self.layer_state_size = self.num_heads * self.head_dim * self.head_dim
        self.deltanet_encoder = nn.Linear(module_config.obs_encoding_dim, self.d_model)
        self.deltanet_layers = nn.ModuleList(
            DeltaNetBlock(self.d_model, self.num_heads, module_config.deltanet_dim_feedforward, float(getattr(module_config, "deltanet_beta_scale", 1.0)))
            for _ in range(module_config.deltanet_num_layers)
        )
        self.deltanet_final_norm = RMSNorm(self.d_model)
        self.deltanet_down_projection = nn.Linear(self.d_model, module_config.deltanet_down_projection_dim)
        self.memory_dim = module_config.deltanet_down_projection_dim

    def init_backbone_parameters(self):
        for block in self.deltanet_layers:
            block.reset_parameters()
        nn.init.ones_(self.deltanet_final_norm.weight)

    def unpack_state(self, state):
        return [
            state[:, index * self.layer_state_size : (index + 1) * self.layer_state_size].reshape(-1, self.num_heads, self.head_dim, self.head_dim)
            for index in range(len(self.deltanet_layers))
        ]

    def pack_state(self, states):
        return torch.cat([state.flatten(1) for state in states], dim=-1)

    def _backbone_step(self, x, hidden):
        h, next_states = self.deltanet_encoder(x), []
        for block, state in zip(self.deltanet_layers, self.unpack_state(hidden[0])):
            h, state = block.step(h, state)
            next_states.append(state)
        return self.deltanet_down_projection(self.deltanet_final_norm(h)), self.pack_state(next_states)[None]

    def _backbone_sequence(self, x, dones, hidden):
        h, next_states = self.deltanet_encoder(x), []
        for block, state in zip(self.deltanet_layers, self.unpack_state(hidden[0])):
            h, state = block.sequence(h, dones, state)
            next_states.append(state)
        return self.deltanet_down_projection(self.deltanet_final_norm(h)), self.pack_state(next_states)[None]
