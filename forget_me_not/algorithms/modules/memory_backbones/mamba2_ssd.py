import math

import torch
from torch import nn
from torch.nn import functional as F

from forget_me_not.algorithms.modules.memory import MemoryModule, register_memory_module

RMS_EPS = 1e-5


class Mamba2SSDBlock(nn.Module):
    def __init__(self, d_model, inner_dim, head_dim, state_dim, conv_kernel, dt_min, dt_max):
        super().__init__()
        assert inner_dim % head_dim == 0, "mamba_d_model * mamba_expand must be a multiple of mamba_head_dim"
        self.inner_dim, self.head_dim, self.state_dim = inner_dim, head_dim, state_dim
        self.num_heads = inner_dim // head_dim
        self.conv_dim = inner_dim + 2 * state_dim
        self.dt_min, self.dt_max = dt_min, dt_max
        self.norm = nn.LayerNorm(d_model, eps=1e-5)
        self.in_proj = nn.Linear(d_model, 2 * inner_dim + 2 * state_dim + self.num_heads, bias=False)
        self.conv_kernel = nn.Parameter(torch.empty(conv_kernel, self.conv_dim))
        self.conv_bias = nn.Parameter(torch.empty(self.conv_dim))
        self.dt_bias = nn.Parameter(torch.empty(self.num_heads))
        self.A_log = nn.Parameter(torch.empty(self.num_heads))
        self.D = nn.Parameter(torch.empty(self.num_heads))
        self.gate_norm_weight = nn.Parameter(torch.empty(inner_dim))
        self.out_proj = nn.Linear(inner_dim, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize the parameters as mamba_ssm's Mamba2 does."""
        bound = 1.0 / math.sqrt(self.conv_kernel.shape[0])
        nn.init.uniform_(self.conv_kernel, -bound, bound)
        nn.init.uniform_(self.conv_bias, -bound, bound)
        with torch.no_grad():
            dt = torch.exp(torch.empty(self.num_heads).uniform_(math.log(self.dt_min), math.log(self.dt_max))).clamp(min=1e-4)
            self.A_log.copy_(torch.log(torch.empty(self.num_heads).uniform_(1.0, 16.0)))
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
            self.D.fill_(1.0)
            self.gate_norm_weight.fill_(1.0)

    def split(self, projected):
        inner, n = self.inner_dim, self.state_dim
        return projected.split((inner, inner + 2 * n, self.num_heads), dim=-1)

    def gated_out(self, y, z):
        gated = y * F.silu(z)
        gated = gated * torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS) * self.gate_norm_weight
        return self.out_proj(gated)

    def step(self, h, ssm_state, conv_state):
        """Run one step. h [B, d], ssm_state [B, H, P, N], conv_state [B, K-1, inner + 2N]."""
        z, xbc, dt = self.split(self.in_proj(self.norm(h)))
        if self.conv_kernel.shape[0] > 1:
            conv_input = torch.cat((conv_state, xbc[:, None]), dim=1)
            conv_state = conv_input[:, 1:]
        else:
            conv_input = xbc[:, None]
        xbc = F.silu((conv_input * self.conv_kernel).sum(dim=1) + self.conv_bias)
        x, b, c = xbc.split((self.inner_dim, self.state_dim, self.state_dim), dim=-1)
        x = x.reshape(x.shape[0], self.num_heads, self.head_dim)
        dt = F.softplus(dt + self.dt_bias)
        decay = torch.exp(dt * -torch.exp(self.A_log))
        ssm_state = decay[..., None, None] * ssm_state + (dt[..., None] * x)[..., None] * b[:, None, None, :]
        y = torch.einsum("bhpn,bn->bhp", ssm_state, c) + self.D[:, None] * x
        return h + self.gated_out(y.reshape(y.shape[0], -1), z), ssm_state, conv_state


@register_memory_module("MAMBA2_SSD")
class Mamba2SSDModule(MemoryModule):
    """Mamba-2 memory backbone."""

    supports_backbone_frame_stride = True

    supports_side_odometer = True

    @property
    def state_dim(self) -> int:
        return self.backbone_state_dim + self.stride_state_dim + self.odometer_side_state_dim

    @property
    def backbone_state_dim(self) -> int:
        config = self.module_config_dict
        inner = config.mamba_d_model * config.mamba_expand
        conv = max(config.mamba_conv_kernel - 1, 0) * (inner + 2 * config.mamba_state_dim)
        return config.mamba_num_layers * (inner * config.mamba_state_dim + conv)

    def _build_memory_backbone(self, module_config):
        self.inner_dim = module_config.mamba_d_model * module_config.mamba_expand
        self.head_dim = int(getattr(module_config, "mamba_head_dim", 64))
        self.ssm_state_dim = module_config.mamba_state_dim
        self.num_heads = self.inner_dim // self.head_dim
        self.conv_dim = self.inner_dim + 2 * self.ssm_state_dim
        self.conv_state_len = max(module_config.mamba_conv_kernel - 1, 0)
        self.ssm_shape = (self.num_heads, self.head_dim, self.ssm_state_dim)
        self.ssm_size = math.prod(self.ssm_shape)
        self.conv_size = self.conv_state_len * self.conv_dim
        self.mamba_encoder = nn.Linear(module_config.obs_encoding_dim, module_config.mamba_d_model)
        self.mamba_encoder_norm = nn.LayerNorm(module_config.mamba_d_model, eps=1e-5)
        self.mamba_layers = nn.ModuleList(
            Mamba2SSDBlock(module_config.mamba_d_model, self.inner_dim, self.head_dim, self.ssm_state_dim, module_config.mamba_conv_kernel,
                           module_config.mamba_dt_min, module_config.mamba_dt_max)
            for _ in range(module_config.mamba_num_layers)
        )
        self.mamba_out_norm = nn.LayerNorm(module_config.mamba_d_model, eps=1e-5)
        self.mamba_down_projection = nn.Linear(module_config.mamba_d_model, module_config.mamba_down_projection_dim)
        self.memory_dim = module_config.mamba_down_projection_dim

    def init_backbone_parameters(self):
        for block in self.mamba_layers:
            block.reset_parameters()

    def unpack_state(self, state):
        states, offset = [], 0
        for _ in self.mamba_layers:
            ssm = state[:, offset:offset + self.ssm_size].reshape(state.shape[0], *self.ssm_shape)
            offset += self.ssm_size
            conv = state[:, offset:offset + self.conv_size].reshape(state.shape[0], self.conv_state_len, self.conv_dim)
            offset += self.conv_size
            states.append((ssm, conv))
        return states

    def pack_state(self, states):
        return torch.cat([part.flatten(1) for ssm, conv in states for part in (ssm, conv)], dim=-1)

    def _encode_input(self, x):
        return F.elu(self.mamba_encoder_norm(self.mamba_encoder(x)))

    def _project_output(self, h):
        return self.mamba_down_projection(F.elu(self.mamba_out_norm(h)))

    def _blocks_step(self, h, state):
        next_states = []
        for block, (ssm, conv) in zip(self.mamba_layers, self.unpack_state(state)):
            h, ssm, conv = block.step(h, ssm, conv)
            next_states.append((ssm, conv))
        return h, self.pack_state(next_states)

    def _backbone_step(self, x, hidden):
        h, state = self._blocks_step(self._encode_input(x), hidden[0])
        return self._project_output(h), state[None]

    def _backbone_sequence(self, x, dones, hidden):
        encoded = self._encode_input(x)
        outputs, state = [], hidden[0]
        for step in range(x.shape[0]):
            h, state = self._blocks_step(encoded[step], state)
            state = state * (~dones[step]).to(state.dtype)
            outputs.append(h)
        return self._project_output(torch.stack(outputs)), state[None]
