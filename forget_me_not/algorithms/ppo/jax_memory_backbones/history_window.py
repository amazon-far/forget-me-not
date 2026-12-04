import jax
import jax.numpy as jnp

from forget_me_not.algorithms.modules.memory_backbones.history_window import HistoryWindowModule
from forget_me_not.algorithms.ppo.jax_memory import JaxMemoryBackbone, linear, register_backbone


@register_backbone(HistoryWindowModule)
class JaxHistoryWindowBackbone(JaxMemoryBackbone):
    """History window that reads a dense window or a ring at fixed, soft or interpolated offsets."""

    def __init__(self, module, options):
        super().__init__(module, options)
        self.window_length = module.window_length
        self.encoding_dim = module.encoding_dim
        self.buffer_length = module.buffer_length
        # Convert through tolist because the torch buffers may live on another device
        self.offsets = None if module.offsets is None else jnp.asarray(module.offsets.tolist())
        self.entries = None if module.offsets is None else jnp.asarray(module.entries.tolist())
        self.soft_reads = module.soft_reads
        self.log_offsets = jnp.asarray(module.log_offsets.tolist(), dtype=jnp.float32) if module.soft_reads else None
        self.interp_reads = module.interp_reads
        self.interp_initial_gaps = jnp.asarray(module.interp_initial_gaps.tolist(), dtype=jnp.float32) if module.interp_reads else None
        self.interp_max_offset = module.interp_max_offset if module.interp_reads else None

    def _read_weights(self, parameters):
        """Return the read kernels [K, M], column n - 1 holds the weight of offset n."""
        scaled = (self.log_offsets[None, :] - parameters["window_read_mu"][:, None]) / jnp.exp(parameters["window_read_log_sigma"])[:, None]
        return jax.nn.softmax(-0.5 * scaled * scaled, axis=-1)

    def _interp_weights(self, parameters):
        """Return floor(mu) [K] int32 and frac(mu) [K] of the learned offsets mu."""
        ladder = jnp.cumsum(self.interp_initial_gaps * jnp.exp(parameters["window_interp_log_gap"]))
        edge, headroom = float(self.buffer_length), self.interp_max_offset - self.buffer_length
        excess = jnp.clip(ladder - edge, min=0.0)
        mu = jnp.where(ladder > edge, edge + headroom * excess / (headroom + excess), ladder)
        floor = jax.lax.stop_gradient(jnp.floor(mu))
        return floor.astype(jnp.int32), mu - floor

    def _interp_entries(self, masked_ring, offsets):
        index = jnp.clip(self.buffer_length - offsets, 0, self.buffer_length - 1)
        inside = (offsets >= 1) & (offsets <= self.buffer_length)
        return masked_ring[:, index] * inside[None, :, None]

    def _unpack(self, hidden):
        split = self.buffer_length * self.encoding_dim
        return hidden[:, :split].reshape(hidden.shape[0], self.buffer_length, self.encoding_dim), hidden[:, split:]

    def _pack(self, ring, flags):
        return jnp.concatenate((ring.reshape(ring.shape[0], -1), flags), axis=-1)

    def step(self, parameters, x, hidden):
        if self.offsets is None:
            # The flat state is the window, oldest entry first
            return linear(parameters, "window_projection", hidden), jnp.concatenate((hidden[:, self.encoding_dim:], x), axis=-1)
        ring, flags = self._unpack(hidden)
        if self.soft_reads:
            # Ring position m holds offset M - m, so the read kernels are flipped
            masked = ring * (flags > 0.5)[..., None]
            gathered = jnp.einsum("km,bme->bke", jnp.flip(self._read_weights(parameters), axis=-1), masked)
        elif self.interp_reads:
            masked = ring * (flags > 0.5)[..., None]
            floor, frac = self._interp_weights(parameters)
            below, above = self._interp_entries(masked, floor), self._interp_entries(masked, floor + 1)
            gathered = (1.0 - frac[None, :, None]) * below + frac[None, :, None] * above
        else:
            gathered = ring[:, self.entries] * (flags[:, self.entries] > 0.5)[..., None]
        memory = linear(parameters, "window_projection", gathered.reshape(x.shape[0], -1))
        next_ring = jnp.concatenate((ring[:, 1:], x[:, None]), axis=1)
        next_flags = jnp.concatenate((flags[:, 1:], jnp.ones((x.shape[0], 1), dtype=flags.dtype)), axis=1)
        return memory, self._pack(next_ring, next_flags)

    def sequence(self, parameters, x, dones, hidden):
        if self.offsets is None:
            return self._dense_sequence(parameters, x, dones, hidden)
        steps, batch = x.shape[:2]
        ring, flags = self._unpack(hidden)
        timeline = jnp.concatenate((ring, jnp.swapaxes(x, 0, 1)), axis=1)  # [B, M+T, E]
        done = dones.T
        episode = jnp.cumsum(jnp.concatenate((jnp.zeros((batch, self.buffer_length + 1), dtype=jnp.int32), done[:, :-1].astype(jnp.int32)), axis=1), axis=1)
        valid = jnp.concatenate((flags > 0.5, jnp.ones((batch, steps), dtype=bool)), axis=1)
        current = self.buffer_length + jnp.arange(steps)
        if self.soft_reads:
            gathered = self._soft_gather(parameters, timeline, episode[:, current], valid, steps)
        elif self.interp_reads:
            gathered = self._interp_gather(parameters, timeline, current, episode, valid)
        else:
            index = current[:, None] - self.offsets[None]
            mask = valid[:, index] & (episode[:, index] == episode[:, current][:, :, None])
            gathered = timeline[:, index] * mask[..., None]
        memory = jnp.swapaxes(linear(parameters, "window_projection", gathered.reshape(batch, steps, -1)), 0, 1)
        dones_after = jnp.flip(jnp.cumsum(jnp.flip(done.astype(jnp.int32), 1), axis=1), 1)
        keep = jnp.concatenate((jnp.broadcast_to(dones_after[:, :1] == 0, (batch, self.buffer_length)), dones_after == 0), axis=1)[:, -self.buffer_length :]
        next_ring = timeline[:, -self.buffer_length :] * keep[:, :, None]
        next_flags = (valid[:, -self.buffer_length :] & keep).astype(hidden.dtype)
        return memory, self._pack(next_ring, next_flags)

    def _interp_gather(self, parameters, timeline, current, episode, valid):
        floor, frac = self._interp_weights(parameters)

        def window_values(offsets):
            index = jnp.clip(current[:, None] - offsets[None], 0, timeline.shape[1] - 1)
            inside = ((offsets >= 1) & (offsets <= self.buffer_length))[None, None]
            mask = valid[:, index] & (episode[:, index] == episode[:, current][:, :, None]) & inside
            return timeline[:, index] * mask[..., None]

        below, above = window_values(floor), window_values(floor + 1)
        return (1.0 - frac[None, None, :, None]) * below + frac[None, None, :, None] * above

    def _soft_gather(self, parameters, timeline, episode_of_step, valid, steps):
        length = self.buffer_length
        weights = self._read_weights(parameters)
        values = timeline * valid[..., None]
        step_index = jnp.arange(steps)
        # Ring term: step t reads ring position m at offset M + t - m
        ring_offset = length + step_index[:, None] - jnp.arange(length)[None, :]
        ring_kernel = jnp.where(ring_offset <= length, weights[:, jnp.clip(ring_offset - 1, max=length - 1)], 0.0)
        reads = jnp.einsum("ktm,bme->btke", ring_kernel, values[:, :length]) * (episode_of_step == 0)[:, :, None, None]
        # Segment term: step t reads step j at offset t - j
        segment_offset = step_index[:, None] - step_index[None, :]
        segment_kernel = jnp.where((segment_offset >= 1) & (segment_offset <= length), weights[:, jnp.clip(segment_offset - 1, 0, length - 1)], 0.0)
        same_episode = (episode_of_step[:, :, None] == episode_of_step[:, None, :])[:, None]
        return reads + jnp.einsum("bktj,bje->btke", segment_kernel * same_episode, values[:, length:])

    def _dense_sequence(self, parameters, x, dones, hidden):
        # Window t is the slice [t, t + W) of the stored window followed by x, masked to its episode
        steps, batch, _ = x.shape
        window = hidden.reshape(batch, self.window_length, self.encoding_dim)
        full = jnp.concatenate((window.transpose(1, 0, 2), x), axis=0)
        episode = jnp.cumsum(dones.astype(jnp.int32), axis=0)
        episode_of_step = jnp.concatenate((jnp.zeros((1, batch), jnp.int32), episode))
        episode_of_entry = jnp.concatenate((jnp.zeros((self.window_length, batch), jnp.int32), episode_of_step[:-1]))
        index = jnp.arange(steps + 1)[:, None] + jnp.arange(self.window_length)[None, :]
        windows = full[index].transpose(0, 2, 1, 3)  # [T + 1, B, W, E], last = next state
        valid = episode_of_entry[index].transpose(0, 2, 1) == episode_of_step[:, :, None]
        windows = windows * valid[..., None]
        memory = linear(parameters, "window_projection", windows[:-1].reshape(steps, batch, -1))
        return memory, windows[-1].reshape(batch, -1)
