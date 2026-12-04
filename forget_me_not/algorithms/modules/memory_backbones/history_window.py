import torch
from torch import nn

from forget_me_not.algorithms.modules.memory import MemoryModule, register_memory_module

SOFT_READ_SIGMA_STEPS = 1.0 / 3.0
INTERP_READ_HEADROOM = 0.5


def initial_interp_gaps(offsets):
    return torch.diff(offsets.to(torch.float32), prepend=offsets.new_zeros(1, dtype=torch.float32))


def initial_read_log_sigma(offsets, scale=1.0):
    """Return the initial log width [K] of the soft reads, a fraction of the log-offset spacing."""
    return torch.log(scale * SOFT_READ_SIGMA_STEPS * torch.log1p(1.0 / offsets.to(torch.float64))).to(torch.float32)


@register_memory_module("HISTORY_WINDOW")
class HistoryWindowModule(MemoryModule):
    """History window. The state holds the previous observation latents, oldest first."""

    supports_side_odometer = True

    @property
    def state_dim(self) -> int:
        return self.backbone_state_dim + self.odometer_side_state_dim

    @property
    def backbone_state_dim(self) -> int:
        if self.module_config_dict.window_offsets is None:
            return self.module_config_dict.window_length * self.module_config_dict.obs_encoding_dim
        return max(self.module_config_dict.window_offsets) * (self.module_config_dict.obs_encoding_dim + 1)

    def _build_memory_backbone(self, module_config):
        self.encoding_dim = module_config.obs_encoding_dim
        self.soft_reads = self.interp_reads = False
        if module_config.window_offsets is None:
            assert not module_config.window_soft_reads, "window_soft_reads needs window_offsets: the dense window keeps no ring to read softly"
            assert not module_config.window_interp_reads, "window_interp_reads needs window_offsets: the dense window keeps no ring to read between entries"
            self.offsets = None
            self.window_length = module_config.window_length
            self.buffer_length = self.window_length
        else:
            offsets = [int(offset) for offset in module_config.window_offsets]
            assert offsets and min(offsets) >= 1 and len(set(offsets)) == len(offsets), "window_offsets must be distinct step offsets >= 1"
            self.window_length = len(offsets)  # K reads
            self.buffer_length = max(offsets)  # M latents in the ring
            self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)
            self.register_buffer("entries", self.buffer_length - self.offsets, persistent=False)
            self.soft_reads = module_config.window_soft_reads
            self.interp_reads = module_config.window_interp_reads
            assert not (self.soft_reads and self.interp_reads), "window_soft_reads and window_interp_reads are two different mechanisms for the same question: pick one"
            if self.interp_reads:
                assert offsets == sorted(offsets), "window_interp_reads needs ascending window_offsets: the learned offsets are a monotone ladder starting on them"
                self.interp_max_offset = float(self.buffer_length + INTERP_READ_HEADROOM if module_config.window_interp_max_offset is None else module_config.window_interp_max_offset)
                assert self.interp_max_offset > self.buffer_length, "window_interp_max_offset must exceed max(window_offsets): the farthest slot starts there, and a bound on it is a clamp"
                self.register_buffer("interp_initial_gaps", initial_interp_gaps(self.offsets), persistent=False)
                self.window_interp_log_gap = nn.Parameter(torch.zeros(self.window_length))
            if self.soft_reads:
                self.register_buffer("log_offsets", torch.log(torch.arange(1, self.buffer_length + 1, dtype=torch.float64)).to(torch.float32), persistent=False)
                self.read_sigma_scale = float(getattr(module_config, "window_read_sigma_scale", 1.0))
                self.window_read_mu = nn.Parameter(self.log_offsets[self.offsets - 1].clone())
                self.window_read_log_sigma = nn.Parameter(initial_read_log_sigma(self.offsets, self.read_sigma_scale))
        self.window_projection = nn.Linear(self.window_length * self.encoding_dim, module_config.window_hidden_dim)
        self.memory_dim = module_config.window_hidden_dim

    def init_backbone_parameters(self):
        if self.soft_reads:
            with torch.no_grad():
                self.window_read_mu.copy_(self.log_offsets[self.offsets - 1])
                self.window_read_log_sigma.copy_(initial_read_log_sigma(self.offsets, self.read_sigma_scale))
        if self.interp_reads:
            with torch.no_grad():
                self.window_interp_log_gap.zero_()

    def read_weights(self):
        """Return the read weights [K, M]. Column n - 1 weights the latent n steps back."""
        scaled = (self.log_offsets[None, :] - self.window_read_mu[:, None]) / torch.exp(self.window_read_log_sigma)[:, None]
        return torch.softmax(-0.5 * scaled * scaled, dim=-1)

    def learned_offsets(self):
        return self.interp_offsets() if self.interp_reads else torch.exp(self.window_read_mu)

    def interp_offsets(self):
        ladder = torch.cumsum(self.interp_initial_gaps * torch.exp(self.window_interp_log_gap), dim=0)
        edge, headroom = float(self.buffer_length), self.interp_max_offset - self.buffer_length
        # The clamp keeps the unused branch of torch.where finite, so its gradient is never NaN
        excess = (ladder - edge).clamp(min=0.0)
        # Offsets up to the ring length stay, larger ones saturate smoothly at interp_max_offset
        return torch.where(ladder > edge, edge + headroom * excess / (headroom + excess), ladder)

    def _interp_weights(self):
        mu = self.interp_offsets()
        floor = torch.floor(mu.detach())
        return floor.to(torch.long), mu - floor

    def _interp_read(self, masked_ring):
        floor, frac = self._interp_weights()
        below, above = self._ring_entries(masked_ring, floor), self._ring_entries(masked_ring, floor + 1)
        return (1.0 - frac[None, :, None]) * below + frac[None, :, None] * above

    def _ring_entries(self, masked_ring, offsets):
        index = (self.buffer_length - offsets).clamp(0, self.buffer_length - 1)
        inside = (offsets >= 1) & (offsets <= self.buffer_length)
        return masked_ring[:, index] * inside[None, :, None].to(masked_ring.dtype)

    def _unpack(self, hidden):
        """Split hidden [1, B, S] into the ring [B, M, E] and its valid flags [B, M]."""
        state, split = hidden[0], self.buffer_length * self.encoding_dim
        return state[:, :split].reshape(state.shape[0], self.buffer_length, self.encoding_dim), state[:, split:]

    def _pack(self, ring, flags):
        return torch.cat((ring.flatten(1), flags), dim=-1)[None]

    def _backbone_step(self, x, hidden):
        if self.offsets is None:
            memory = self.window_projection(hidden[0])
            return memory, torch.cat((hidden[0, :, self.encoding_dim:], x), dim=-1)[None]
        ring, flags = self._unpack(hidden)
        if self.soft_reads:
            # Ring index m is M - m steps back, so the read weights are flipped
            masked = ring * (flags > 0.5)[..., None].to(ring.dtype)
            gathered = torch.einsum("km,bme->bke", self.read_weights().flip(-1), masked)
        elif self.interp_reads:
            masked = ring * (flags > 0.5)[..., None].to(ring.dtype)
            gathered = self._interp_read(masked)
        else:
            gathered = ring[:, self.entries] * (flags[:, self.entries] > 0.5)[..., None].to(ring.dtype)
        memory = self.window_projection(gathered.flatten(1))
        next_ring = torch.cat((ring[:, 1:], x[:, None]), dim=1)
        next_flags = torch.cat((flags[:, 1:], torch.ones_like(flags[:, :1])), dim=1)
        return memory, self._pack(next_ring, next_flags)

    def _backbone_sequence(self, x, dones, hidden):
        if self.offsets is None:
            return self._dense_sequence(x, dones, hidden)
        steps, batch = x.shape[:2]
        ring, flags = self._unpack(hidden)
        timeline = torch.cat((ring, x.transpose(0, 1)), dim=1)  # [B, M+T, E]
        done = dones[:, :, 0].T
        # Episode index of each timeline position. The ring belongs to the episode of step 0.
        episode = torch.cat((torch.zeros((batch, self.buffer_length + 1), dtype=torch.long, device=x.device), done[:, :-1].long()), dim=1).cumsum(dim=1)
        valid = torch.cat((flags > 0.5, torch.ones((batch, steps), dtype=torch.bool, device=x.device)), dim=1)
        current = self.buffer_length + torch.arange(steps, device=x.device)
        if self.soft_reads:
            gathered = self._soft_gather(timeline, episode[:, current], valid)
        elif self.interp_reads:
            gathered = self._interp_gather(timeline, current, episode, valid)
        else:
            index = current[:, None] - self.offsets[None]
            mask = valid[:, index] & (episode[:, index] == episode[:, current][:, :, None])
            gathered = timeline[:, index] * mask[..., None].to(timeline.dtype)
        memory = self.window_projection(gathered.flatten(2)).transpose(0, 1)
        # Next state: the last M timeline entries, zero at and before the last episode end
        dones_after = torch.flip(torch.cumsum(torch.flip(done.long(), (1,)), dim=1), (1,))
        keep = torch.cat(((dones_after[:, :1] == 0).expand(batch, self.buffer_length), dones_after == 0), dim=1)[:, -self.buffer_length :]
        next_ring = timeline[:, -self.buffer_length :] * keep[:, :, None].to(timeline.dtype)
        next_flags = (valid[:, -self.buffer_length :] & keep).to(hidden.dtype)
        return memory, self._pack(next_ring, next_flags)

    def _interp_gather(self, timeline, current, episode, valid):
        floor, frac = self._interp_weights()
        below = self._timeline_entries(timeline, floor, current, episode, valid)
        above = self._timeline_entries(timeline, floor + 1, current, episode, valid)
        return (1.0 - frac[None, None, :, None]) * below + frac[None, None, :, None] * above

    def _timeline_entries(self, timeline, offsets, current, episode, valid):
        index = (current[:, None] - offsets[None]).clamp(0, timeline.shape[1] - 1)
        inside = ((offsets >= 1) & (offsets <= self.buffer_length))[None, None]
        mask = valid[:, index] & (episode[:, index] == episode[:, current][:, :, None]) & inside
        return timeline[:, index] * mask[..., None].to(timeline.dtype)

    def _soft_gather(self, timeline, episode_of_step, valid):
        length, steps, zero = self.buffer_length, episode_of_step.shape[1], timeline.new_zeros(())
        weights = self.read_weights()
        values = timeline * valid[..., None].to(timeline.dtype)
        step_index = torch.arange(steps, device=timeline.device)
        # Ring part: step t reads ring index m at offset M + t - m until the first episode end
        ring_offset = length + step_index[:, None] - torch.arange(length, device=timeline.device)[None, :]
        ring_kernel = torch.where(ring_offset <= length, weights[:, (ring_offset - 1).clamp(max=length - 1)], zero)
        reads = torch.einsum("ktm,bme->btke", ring_kernel, values[:, :length]) * (episode_of_step == 0)[:, :, None, None].to(timeline.dtype)
        # Sequence part: step j is t - j steps back and counts only in the same episode
        segment_offset = step_index[:, None] - step_index[None, :]
        segment_kernel = torch.where((segment_offset >= 1) & (segment_offset <= length), weights[:, (segment_offset - 1).clamp(0, length - 1)], zero)
        same_episode = (episode_of_step[:, :, None] == episode_of_step[:, None, :])[:, None].to(timeline.dtype)
        return reads + torch.einsum("bktj,bje->btke", segment_kernel * same_episode, values[:, length:])

    def _dense_sequence(self, x, dones, hidden):
        # Window t is the slice [t, t + W) of the state and x. Window T is the next state.
        steps, batch, _ = x.shape
        window = hidden[0].reshape(batch, self.window_length, self.encoding_dim)
        full = torch.cat((window.transpose(0, 1), x), dim=0)
        episode = torch.cumsum(dones[..., 0].to(torch.long), dim=0)
        episode_of_step = torch.cat((episode.new_zeros((1, batch)), episode))
        episode_of_entry = torch.cat((episode.new_zeros((self.window_length, batch)), episode_of_step[:-1]))
        windows = full.unfold(0, self.window_length, 1).permute(0, 1, 3, 2)
        valid = episode_of_entry.unfold(0, self.window_length, 1) == episode_of_step[:, :, None]
        windows = windows * valid[..., None].to(windows.dtype)
        memory = self.window_projection(windows[:-1].reshape(steps, batch, -1))
        return memory, windows[-1].reshape(1, batch, -1)
