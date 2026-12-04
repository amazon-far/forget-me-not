import math

import torch
from torch import nn
from torch.nn import functional as F

from forget_me_not.algorithms.modules.memory import MemoryModule, register_memory_module

MASKED_SCORE = -1e9


def parse_long_term_scales(text, recent_length, memory_length, long_term_stride, long_term_pool):
    text = str(text or "").strip()
    if not text:
        return None
    groups = []
    for item in text.split(","):
        count, _, stride = item.strip().lower().partition("x")
        try:
            groups.append((int(count), int(stride)))
        except ValueError:
            raise ValueError(f"txl_long_term_scales: '{item}' is not COUNTxSTRIDE") from None
    if long_term_stride < 2:
        raise ValueError("txl_long_term_scales needs the dilated memory (txl_long_term_stride >= 2, txl_recent_entries >= 1)")
    if any(count < 1 or stride < 2 for count, stride in groups):
        raise ValueError("txl_long_term_scales: every group needs count >= 1 and stride >= 2")
    if sum(count for count, _ in groups) != memory_length - recent_length:
        raise ValueError("txl_long_term_scales: the counts must sum to txl_memory_length - txl_recent_entries")
    if groups[0][1] != long_term_stride:
        raise ValueError("txl_long_term_scales: the first group's stride must equal txl_long_term_stride")
    for (_, near), (_, far) in zip(groups, groups[1:]):
        if far <= near or far % near:
            raise ValueError("txl_long_term_scales: each stride must exceed and divide into the next")
    if len(groups) > 1 and long_term_pool != "sample":
        raise ValueError("txl_long_term_scales with several groups: only txl_long_term_pool 'sample'")
    return groups


def relative_encodings(count, d_model, device=None, positions=None):
    positions = torch.arange(count, device=device, dtype=torch.float32) if positions is None else positions
    inverse_frequency = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    angles = positions[:, None] * inverse_frequency[None, :]
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)


class GRUGate(nn.Module):
    """GRU gate of GTrXL that replaces a residual connection."""

    INITIAL_BIAS = 2.0
    WEIGHTS = ("w_r", "u_r", "w_z", "u_z", "w_g", "u_g")

    def __init__(self, d_model):
        super().__init__()
        for name in self.WEIGHTS:
            setattr(self, name, nn.Linear(d_model, d_model, bias=False))
        self.gate_bias = nn.Parameter(torch.full((d_model,), self.INITIAL_BIAS))

    def forward(self, x, y):
        r = torch.sigmoid(self.w_r(y) + self.u_r(x))
        z = torch.sigmoid(self.w_z(y) + self.u_z(x) - self.gate_bias)
        candidate = torch.tanh(self.w_g(y) + self.u_g(r * x))
        return (1 - z) * x + z * candidate


class TransformerXLBlock(nn.Module):
    def __init__(self, d_model, num_heads, dim_feedforward, gru_gate=False):
        super().__init__()
        assert d_model % num_heads == 0, "txl_d_model must be divisible by txl_nhead"
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.attention_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.r_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.content_bias = nn.Parameter(torch.zeros(num_heads, self.head_dim))
        self.position_bias = nn.Parameter(torch.zeros(num_heads, self.head_dim))
        self.ffn_norm = nn.LayerNorm(d_model, eps=1e-5)
        self.ffn_in = nn.Linear(d_model, dim_feedforward)
        self.ffn_out = nn.Linear(dim_feedforward, d_model)
        self.gru_gate = gru_gate
        if gru_gate:
            self.attention_gate = GRUGate(d_model)
            self.ffn_gate = GRUGate(d_model)

    def residual(self, name, h, y):
        if not self.gru_gate:
            return h + y
        return getattr(self, name)(h, F.relu(y))

    def forward(self, h, cache, relative, distances, mask):
        """h [B, N, D], cache [B, M, D], relative [M+N, D], distances [N, M+N], mask [B, N, M+N]."""
        batch, steps, d_model = h.shape
        normalized = self.attention_norm(h)
        keys_input = torch.cat((self.attention_norm(cache), normalized), dim=1)
        q = self.q_proj(normalized).view(batch, steps, self.num_heads, self.head_dim)
        k = self.k_proj(keys_input).view(batch, keys_input.shape[1], self.num_heads, self.head_dim)
        v = self.v_proj(keys_input).view(batch, keys_input.shape[1], self.num_heads, self.head_dim)
        r = self.r_proj(relative).view(-1, self.num_heads, self.head_dim)[distances]
        # Content term q^T k + u^T k and position term q^T W_R R + v^T W_R R of Transformer-XL
        content = torch.einsum("bthd,bjhd->bhtj", q + self.content_bias, k)
        position = torch.einsum("bthd,tjhd->bhtj", q + self.position_bias, r)
        scores = ((content + position) * self.head_dim**-0.5).masked_fill(~mask[:, None], MASKED_SCORE)
        probabilities = torch.softmax(scores, dim=-1)
        attended = torch.einsum("bhtj,bjhd->bthd", probabilities, v).reshape(batch, steps, d_model)
        h = self.residual("attention_gate", h, self.out_proj(attended))
        h = self.residual("ffn_gate", h, self.ffn_out(F.gelu(self.ffn_in(self.ffn_norm(h)))))
        return h, probabilities


@register_memory_module("TRANSFORMER_XL")
class TransformerXLModule(MemoryModule):
    """Transformer-XL memory backbone with relative position encodings."""

    supports_side_odometer = True

    @property
    def state_dim(self) -> int:
        return self.cache_state_dim + self.extra_state_dim + self.odometer_side_state_dim

    @property
    def backbone_state_dim(self) -> int:
        return self.cache_state_dim + self.extra_state_dim

    @property
    def cache_state_dim(self) -> int:
        return self.num_layers * self.memory_length * self.d_model + self.memory_length

    @property
    def extra_state_dim(self) -> int:
        return (0 if self.frame_stride == 1 else self.memory_dim + 1) + self.dilation_state_dim

    @property
    def dilation_state_dim(self) -> int:
        if not self.dilated:
            return 0
        if getattr(self, "multiscale", False):
            return len(self.long_term_groups)
        return 1 + (self.num_layers * self.d_model if self.long_term_pool == "mean" else 0)

    @property
    def dilated(self) -> bool:
        return self.long_term_stride > 1

    @property
    def long_term_length(self) -> int:
        return self.memory_length - self.recent_length if self.dilated else 0

    def nominal_distances(self, count):
        """Return each rank's age in camera frames, or None without long-term entries."""
        if not self.dilated:
            return None
        rank = torch.arange(count, dtype=torch.float32)
        if getattr(self, "multiscale", False):
            # Mean age of the entries that one long-term entry stands for, nearest group first
            out, first, reach = rank.clone(), self.recent_length + 1, float(self.recent_length + 1)
            for count_g, stride_g in self.long_term_groups:
                inside = (rank >= first) & (rank < first + count_g)
                out = torch.where(inside, reach + stride_g * (rank - first) + (stride_g - 1) / 2.0, out)
                first, reach = first + count_g, reach + stride_g * count_g
            return torch.where(rank >= first, reach + (rank - first), out)
        offset = (self.long_term_stride - 1) / 2.0 if self.long_term_pool == "sample" else float(self.long_term_stride - 1)
        long_term = self.recent_length + 1 + self.long_term_stride * (rank - self.recent_length - 1) + offset
        return torch.where(rank <= self.recent_length, rank, long_term)

    def _build_memory_backbone(self, module_config):
        self.num_layers = module_config.txl_num_layers
        self.d_model = module_config.txl_d_model
        self.memory_length = module_config.txl_memory_length
        self.frame_stride = int(module_config.txl_frame_stride)
        assert self.d_model % 2 == 0, "txl_d_model must be even for the sinusoidal relative encodings"
        assert self.frame_stride >= 1, "txl_frame_stride must be a positive number of control steps per camera frame"
        self.long_term_stride = int(getattr(module_config, "txl_long_term_stride", 1))
        self.recent_length = int(getattr(module_config, "txl_recent_entries", 0))
        self.long_term_pool = getattr(module_config, "txl_long_term_pool", "sample")
        self.gru_gate = bool(getattr(module_config, "txl_gru_gate", False))
        self.long_term_groups = parse_long_term_scales(getattr(module_config, "txl_long_term_scales", ""), self.recent_length, self.memory_length,
                                                 self.long_term_stride, self.long_term_pool)
        self.multiscale = self.long_term_groups is not None and len(self.long_term_groups) > 1
        if self.long_term_groups is not None and not self.multiscale:
            assert self.long_term_groups[0] == (self.memory_length - self.recent_length, self.long_term_stride), "one coarse group is the plain dilated memory"
        if self.long_term_stride > 1:
            assert 1 <= self.recent_length < self.memory_length, "txl_recent_entries must be in 1..txl_memory_length - 1 with txl_long_term_stride >= 2"
            assert self.long_term_pool in ("sample", "mean"), "txl_long_term_pool is sample or mean"
        else:
            assert self.long_term_stride == 1 and self.recent_length == 0 and self.long_term_pool == "sample", \
                "txl_recent_entries / txl_long_term_pool need txl_long_term_stride >= 2"
        self.embedding = nn.Linear(module_config.obs_encoding_dim, self.d_model)
        self.layers = nn.ModuleList([TransformerXLBlock(self.d_model, module_config.txl_nhead, module_config.txl_dim_feedforward, gru_gate=self.gru_gate)
                                     for _ in range(self.num_layers)])
        self.final_norm = nn.LayerNorm(self.d_model, eps=1e-5)
        self.down_projection = nn.Linear(self.d_model, module_config.txl_down_projection_dim)
        self.memory_dim = module_config.txl_down_projection_dim

    def init_backbone_parameters(self):
        std = self.module_config_dict.txl_init_std
        for block in self.layers:
            nn.init.normal_(block.content_bias, std=0.02)
            nn.init.normal_(block.position_bias, std=0.02)
            if std is not None:
                for layer in (block.q_proj, block.k_proj, block.v_proj, block.r_proj, block.ffn_in):
                    nn.init.normal_(layer.weight, std=std)
                for layer in (block.out_proj, block.ffn_out):
                    nn.init.normal_(layer.weight, std=std / 2)
                    nn.init.zeros_(layer.bias)
                nn.init.zeros_(block.ffn_in.bias)
                if block.gru_gate:
                    for gate in (block.attention_gate, block.ffn_gate):
                        for name in GRUGate.WEIGHTS:
                            nn.init.normal_(getattr(gate, name).weight, std=std)
        if std is not None:
            for layer in (self.embedding, self.down_projection):
                nn.init.normal_(layer.weight, std=std)
                nn.init.zeros_(layer.bias)

    def _unpack(self, hidden):
        """Split hidden into entries [B, L, M, D], flags [B, M], held readout and counter [B]."""
        state = hidden[0]
        split = self.num_layers * self.memory_length * self.d_model
        cache = state[:, :split].reshape(state.shape[0], self.num_layers, self.memory_length, self.d_model)
        flags = state[:, split : split + self.memory_length]
        if self.frame_stride == 1:
            return cache, flags, None, None
        if self.dilated:
            start = split + self.memory_length
            return cache, flags, state[:, start : start + self.memory_dim], state[:, start + self.memory_dim].round().clamp(0, self.frame_stride)
        return cache, flags, state[:, split + self.memory_length : -1], state[:, -1].round().clamp(0, self.frame_stride)

    def _unpack_dilation(self, hidden):
        """Return rho [B], how many entries left since the last kept one, and their sum or None."""
        state = hidden[0]
        column = self.cache_state_dim + (0 if self.frame_stride == 1 else self.memory_dim + 1)
        if getattr(self, "multiscale", False):
            ratios = self.long_term_ratios
            return torch.stack([state[:, column + g].round().clamp(0, ratios[g] - 1) for g in range(len(ratios))], dim=1), None
        rho = state[:, column].round().clamp(0, self.long_term_stride - 1)
        if self.long_term_pool != "mean":
            return rho, None
        return rho, state[:, column + 1 : column + 1 + self.num_layers * self.d_model].reshape(state.shape[0], self.num_layers, self.d_model)

    def _pack(self, cache, flags, held=None, counter=None):
        parts = (cache.flatten(1), flags) if held is None else (cache.flatten(1), flags, held, counter[:, None])
        return torch.cat(parts, dim=-1)[None]

    def _push(self, cache, flags, layer_inputs):
        batch, _, entries, _ = layer_inputs.shape
        cache = torch.cat((cache, layer_inputs), dim=2)[:, :, -self.memory_length :]
        flags = torch.cat((flags, flags.new_ones((batch, entries))), dim=1)[:, -self.memory_length :]
        return cache, flags

    def _distances(self, entries, device):
        entry = torch.arange(entries, device=device)
        key = torch.arange(self.memory_length + entries, device=device)
        return (self.memory_length + entry[:, None] - key[None, :]).clamp(min=0)

    def _attention_mask(self, flags, entry_episode, entry_valid):
        batch, memory_length = flags.shape
        entries = entry_episode.shape[1]
        entry = torch.arange(entries, device=flags.device)[:, None]
        key = torch.arange(memory_length + entries, device=flags.device)[None, :]
        # New entry j is at position M + j. It sees itself and the M entries before it.
        window = (key >= entry) & (key <= memory_length + entry)
        filled = (flags > 0.5)[:, None, :] & (entry_episode == 0)[:, :, None]
        same_episode = (entry_episode[:, :, None] == entry_episode[:, None, :]) & entry_valid[:, None, :]
        return window[None] & torch.cat((filled, same_episode), dim=2)

    def _attend(self, frames, cache, mask):
        """Run the layers over the N new entries [N, B, E] with the cache [B, L, M, D]."""
        entries = frames.shape[0]
        nominal = self.nominal_distances(self.memory_length + entries)
        relative = relative_encodings(self.memory_length + entries, self.d_model, frames.device, None if nominal is None else nominal.to(frames.device))
        distances = self._distances(entries, frames.device)
        h = self.embedding(frames).transpose(0, 1)
        layer_inputs, attention = [], []
        for layer, block in enumerate(self.layers):
            layer_inputs.append(h)
            h, probabilities = block(h, cache[:, layer], relative, distances, mask)
            attention.append(probabilities)
        readout = self.down_projection(self.final_norm(h)).transpose(0, 1)
        return readout, torch.stack(layer_inputs, dim=1), attention

    def _step(self, x, hidden):
        cache, flags, held, counter = self._unpack(hidden)
        cache = cache.detach()
        batch = x.shape[0]
        mask = self._attention_mask(flags, torch.zeros((batch, 1), dtype=torch.long, device=x.device), torch.ones((batch, 1), dtype=torch.bool, device=x.device))
        readout, layer_inputs, attention = self._attend(x[None], cache, mask)
        if self.dilated:
            return self._step_dilated(hidden, cache, flags, held, counter, readout[0], layer_inputs[:, :, 0], attention)
        next_cache, next_flags = self._push(cache, flags, layer_inputs)
        if held is None:
            return readout[0], self._pack(next_cache, next_flags), attention
        # Only environments at a camera frame take the new memory readout and store the new entry
        is_camera_frame = counter >= self.frame_stride
        readout = torch.where(is_camera_frame[:, None], readout[0], held)
        next_cache = torch.where(is_camera_frame[:, None, None, None], next_cache, cache)
        next_flags = torch.where(is_camera_frame[:, None], next_flags, flags)
        next_counter = torch.where(is_camera_frame, torch.ones_like(counter), counter + 1)
        return readout, self._pack(next_cache, next_flags, readout, next_counter), attention

    def _step_dilated(self, hidden, cache, flags, held, counter, readout, frame, attention):
        """Store the new entry and keep every R-th entry that leaves the recent entries."""
        if getattr(self, "multiscale", False):
            return self._step_multiscale(hidden, cache, flags, held, counter, readout, frame, attention)
        batch, long_term_length, stride = cache.shape[0], self.long_term_length, self.long_term_stride
        rho, acc = self._unpack_dilation(hidden)
        is_camera_frame = torch.ones(batch, dtype=torch.bool, device=cache.device) if held is None else counter >= self.frame_stride
        long_term, recent = cache[:, :, :long_term_length], cache[:, :, long_term_length:]
        long_term_flags, recent_flags = flags[:, :long_term_length], flags[:, long_term_length:]
        departing = recent[:, :, 0]
        leaves = is_camera_frame & (recent_flags[:, 0] > 0.5)
        completes = leaves & (rho == stride - 1)
        kept = departing if acc is None else (acc + departing) / stride
        next_recent = torch.where(is_camera_frame[:, None, None, None], torch.cat((recent[:, :, 1:], frame[:, :, None]), dim=2), recent)
        next_recent_flags = torch.where(is_camera_frame[:, None], torch.cat((recent_flags[:, 1:], recent_flags.new_ones((batch, 1))), dim=1), recent_flags)
        next_long_term = torch.where(completes[:, None, None, None], torch.cat((long_term[:, :, 1:], kept[:, :, None]), dim=2), long_term)
        next_long_term_flags = torch.where(completes[:, None], torch.cat((long_term_flags[:, 1:], long_term_flags.new_ones((batch, 1))), dim=1), long_term_flags)
        next_rho = torch.where(leaves, torch.remainder(rho + 1, stride), rho)
        parts = [torch.cat((next_long_term, next_recent), dim=2).flatten(1), torch.cat((next_long_term_flags, next_recent_flags), dim=1)]
        if held is not None:
            readout = torch.where(is_camera_frame[:, None], readout, held)
            parts += [readout, torch.where(is_camera_frame, torch.ones_like(counter), counter + 1)[:, None]]
        parts.append(next_rho[:, None])
        if acc is not None:
            next_acc = torch.where(leaves[:, None, None], torch.where(completes[:, None, None], torch.zeros_like(acc), acc + departing), acc)
            parts.append(next_acc.flatten(1))
        return readout, torch.cat(parts, dim=-1)[None], attention

    @property
    def long_term_ratios(self):
        strides = [1] + [stride for _, stride in self.long_term_groups]
        return [far // near for near, far in zip(strides, strides[1:])]

    @property
    def long_term_offsets(self):
        """Return the first position of each long-term group. The farthest group comes first."""
        counts = [count for count, _ in self.long_term_groups]
        return [sum(counts[g + 1 :]) for g in range(len(counts))]

    def _step_multiscale(self, hidden, cache, flags, held, counter, readout, frame, attention):
        batch = cache.shape[0]
        rho, _ = self._unpack_dilation(hidden)
        is_camera_frame = torch.ones(batch, dtype=torch.bool, device=cache.device) if held is None else counter >= self.frame_stride
        long_term_length = self.long_term_length
        recent, recent_flags = cache[:, :, long_term_length:], flags[:, long_term_length:]
        incoming, arrives = recent[:, :, 0], is_camera_frame & (recent_flags[:, 0] > 0.5)
        blocks, block_flags, next_rho = {}, {}, []
        for g, ((count, _), ratio, start) in enumerate(zip(self.long_term_groups, self.long_term_ratios, self.long_term_offsets)):
            block, block_flag = cache[:, :, start : start + count], flags[:, start : start + count]
            enters = arrives & (rho[:, g] == ratio - 1)
            leaving, leaves = block[:, :, 0], enters & (block_flag[:, 0] > 0.5)
            blocks[g] = torch.where(enters[:, None, None, None], torch.cat((block[:, :, 1:], incoming[:, :, None]), dim=2), block)
            block_flags[g] = torch.where(enters[:, None], torch.cat((block_flag[:, 1:], block_flag.new_ones((batch, 1))), dim=1), block_flag)
            next_rho.append(torch.where(arrives, torch.remainder(rho[:, g] + 1, ratio), rho[:, g]))
            incoming, arrives = leaving, leaves
        next_recent = torch.where(is_camera_frame[:, None, None, None], torch.cat((recent[:, :, 1:], frame[:, :, None]), dim=2), recent)
        next_recent_flags = torch.where(is_camera_frame[:, None], torch.cat((recent_flags[:, 1:], recent_flags.new_ones((batch, 1))), dim=1), recent_flags)
        order = list(range(len(self.long_term_groups)))[::-1]
        parts = [torch.cat([blocks[g] for g in order] + [next_recent], dim=2).flatten(1), torch.cat([block_flags[g] for g in order] + [next_recent_flags], dim=1)]
        if held is not None:
            readout = torch.where(is_camera_frame[:, None], readout, held)
            parts += [readout, torch.where(is_camera_frame, torch.ones_like(counter), counter + 1)[:, None]]
        parts.append(torch.stack(next_rho, dim=1).to(cache.dtype))
        return readout, torch.cat(parts, dim=-1)[None], attention

    def _sequence(self, x, dones, hidden):
        """Run T time steps: x [T, B, E], dones [T, B, 1], hidden [1, B, S]."""
        if self.dilated:
            # The memory with long-term entries runs step by step and returns no attention
            memory, next_hidden = MemoryModule._backbone_sequence(self, x, dones, hidden)
            return memory, next_hidden, None
        steps, batch = x.shape[:2]
        cache, flags, held, counter = self._unpack(hidden)
        cache = cache.detach()
        done = dones[:, :, 0]
        step = torch.arange(steps, device=x.device)[:, None]
        # Camera frames: origin[t] is the time step at which the episode of step t started
        if held is None:
            is_camera_frame = torch.ones((steps, batch), dtype=torch.bool, device=x.device)
            entries = steps
        else:
            resets = torch.cat((-counter.long()[None], torch.where(done[:-1], step[1:], -steps - 1)), dim=0)
            origin = torch.cummax(resets, dim=0).values
            relative = step - origin
            is_camera_frame = (relative >= 1) & (relative % self.frame_stride == 0)
            entries = steps // self.frame_stride + 1
        count = torch.cumsum(is_camera_frame.long(), dim=0)
        # Gather the inputs at the camera frames in time order, padded with empty places
        entry_step = torch.sort(torch.where(is_camera_frame, step.expand(steps, batch), steps), dim=0).values[:entries]
        entry_valid = entry_step < steps
        entry_index = entry_step.clamp(max=steps - 1)
        frames = x.gather(0, entry_index[:, :, None].expand(entries, batch, x.shape[-1]))
        episode = torch.cumsum(done.long(), dim=0) - done.long()  # episode ends before the step
        mask = self._attention_mask(flags, episode.gather(0, entry_index).T, entry_valid.T)
        readout, layer_inputs, attention = self._attend(frames, cache, mask)
        # Each time step reads the memory readout of its latest camera frame
        latest = (count - 1).clamp(min=0)
        memory = readout.gather(0, latest[:, :, None].expand(steps, batch, self.memory_dim))
        if held is not None:
            # Before its episode's first camera frame, a time step reads zero or the held readout
            fresh = (count > 0) & (entry_step.gather(0, latest) >= origin)
            memory = torch.where(fresh[:, :, None], memory, torch.where((origin >= 1)[:, :, None], memory.new_zeros(()), held[None]))
        # Next state: the newest M entries, without those of ended episodes
        window = count[-1][:, None] + torch.arange(self.memory_length, device=x.device)
        next_cache = torch.cat((cache, layer_inputs), dim=2).gather(2, window[:, None, :, None].expand(batch, self.num_layers, self.memory_length, self.d_model))
        next_flags = torch.cat((flags, entry_valid.T.to(flags.dtype)), dim=1).gather(1, window)
        dones_after = torch.flip(torch.cumsum(torch.flip(done.long(), (0,)), dim=0), (0,))
        keep_cache = (dones_after[0] == 0)[:, None].expand(batch, self.memory_length)
        keep_slot = (dones_after.gather(0, entry_index) == 0).T & entry_valid.T
        keep = torch.cat((keep_cache, keep_slot), dim=1).gather(1, window).to(cache.dtype)
        next_cache = next_cache * keep[:, None, :, None]
        next_flags = next_flags * keep
        if held is None:
            return memory, self._pack(next_cache, next_flags), attention
        alive = (~done[-1]).to(memory.dtype)
        next_counter = ((relative[-1] % self.frame_stride) + 1).to(counter.dtype) * alive
        return memory, self._pack(next_cache, next_flags, memory[-1] * alive[:, None], next_counter), attention

    def _backbone_step(self, x, hidden):
        memory, next_hidden, _ = self._step(x, hidden)
        return memory, next_hidden

    def _backbone_sequence(self, x, dones, hidden):
        memory, next_hidden, _ = self._sequence(x, dones, hidden)
        return memory, next_hidden

    def attention(self, x, dones, hidden):
        """Return the attention weights per layer, [B, H, N, M+N] over stored and new entries."""
        return (self._step(x[0], hidden) if dones is None else self._sequence(x, dones, hidden))[2]
