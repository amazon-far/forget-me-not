import math
import os

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.algorithms.modules.memory_backbones.transformer_xl import MASKED_SCORE, TransformerXLModule
from forget_me_not.algorithms.ppo import speed_switches
from forget_me_not.algorithms.ppo.jax_memory_backbones import transformer_xl_value_sum_kernel
from forget_me_not.algorithms.ppo.jax_memory import JaxMemoryBackbone, linear, register_backbone

BLOCK_PARAMETERS = (
    "attention_norm.weight", "attention_norm.bias", "q_proj.weight", "k_proj.weight", "v_proj.weight", "r_proj.weight", "out_proj.weight", "out_proj.bias",
    "content_bias", "position_bias", "ffn_norm.weight", "ffn_norm.bias", "ffn_in.weight", "ffn_in.bias", "ffn_out.weight", "ffn_out.bias",
)
GATE_PARAMETERS = tuple(f"{gate}.{name}" for gate in ("attention_gate", "ffn_gate")
                        for name in ("w_r.weight", "u_r.weight", "w_z.weight", "u_z.weight", "w_g.weight", "u_g.weight", "gate_bias"))


def layer_norm(parameters, name, inputs, epsilon=1e-5):
    centered = inputs - jnp.mean(inputs, axis=-1, keepdims=True)
    normalized = centered * jax.lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + epsilon)
    return normalized * parameters[name + ".weight"] + parameters[name + ".bias"]


def relative_encodings(count, d_model, positions=None):
    positions = jnp.arange(count, dtype=jnp.float32) if positions is None else jnp.asarray(positions, dtype=jnp.float32)
    inverse_frequency = jnp.exp(jnp.arange(0, d_model, 2, dtype=jnp.float32) * (-math.log(10000.0) / d_model))
    angles = positions[:, None] * inverse_frequency[None, :]
    return jnp.concatenate((jnp.sin(angles), jnp.cos(angles)), axis=-1)


@register_backbone(TransformerXLModule)
class JaxTransformerXLBackbone(JaxMemoryBackbone):
    def __init__(self, module, options):
        super().__init__(module, options)
        self.num_layers = module.num_layers
        self.d_model = module.d_model
        self.memory_length = module.memory_length
        self.frame_stride = module.frame_stride
        self.cache_state_dim = module.cache_state_dim
        # Width of the memory backbone's own state, which comes first in the state vector
        self.own_state_dim = int(module.backbone_state_dim)
        self.num_heads = module.layers[0].num_heads
        self.head_dim = module.layers[0].head_dim
        self.long_term_stride = int(getattr(module, "long_term_stride", 1))
        self.dilated = self.long_term_stride > 1
        self.recent_length = int(getattr(module, "recent_length", 0))
        self.long_term_length = self.memory_length - self.recent_length if self.dilated else 0
        self.long_term_pool = getattr(module, "long_term_pool", "sample")
        self.multiscale = bool(getattr(module, "multiscale", False))
        if self.multiscale:
            self.long_term_groups = [tuple(group) for group in module.long_term_groups]
            self.long_term_ratios, self.long_term_offsets = list(module.long_term_ratios), list(module.long_term_offsets)
        self.ring_entries = self.recent_length if self.dilated else self.memory_length
        self.gated = bool(getattr(module, "gru_gate", False))
        self.block_parameters = BLOCK_PARAMETERS + (GATE_PARAMETERS if self.gated else ())
        if self.dilated:
            if self.frame_stride == 1:
                raise NotImplementedError("txl_long_term_stride needs the ring state: txl_frame_stride > 1")
            trailing_width = int(getattr(module, "trailing_backbone_state_dim", 0) or 0) + int(getattr(module, "odometer_side_state_dim", 0) or 0)
            if self.own_state_dim + trailing_width != int(module.state_dim):
                raise NotImplementedError("txl_long_term_stride: the state is not the core's own columns plus its trailing ones")
            self.dilation_width = int(module.dilation_state_dim)
            self.nominal = np.asarray(module.nominal_distances(self.memory_length + 1).numpy(), dtype=np.float32)

    def _layer(self, parameters, layer):
        return {name: parameters[f"layers.{layer}.{name}"] for name in self.block_parameters}

    def _stacked_layers(self, parameters):
        return {name: jnp.stack([parameters[f"layers.{layer}.{name}"] for layer in range(self.num_layers)]) for name in self.block_parameters}

    def _relative(self, count):
        if not self.dilated:
            return relative_encodings(count, self.d_model)
        assert count == self.memory_length + 1, count
        return relative_encodings(count, self.d_model, self.nominal)

    def _residual(self, p, name, h, y):
        if not self.gated:
            return h + y
        y = jax.nn.relu(y)
        r = jax.nn.sigmoid(linear(p, f"{name}.w_r", y) + linear(p, f"{name}.u_r", h))
        z = jax.nn.sigmoid(linear(p, f"{name}.w_z", y) + linear(p, f"{name}.u_z", h) - p[f"{name}.gate_bias"])
        candidate = jnp.tanh(linear(p, f"{name}.w_g", y) + linear(p, f"{name}.u_g", r * h))
        return (1 - z) * h + z * candidate

    def _last(self, hidden):
        """Return the index of the counter, the last column of the memory backbone's own state."""
        if self.dilated:
            return self.own_state_dim - 1 - self.dilation_width
        return -1 if hidden.shape[1] == self.own_state_dim else self.own_state_dim - 1

    def _unpack(self, hidden):
        """Split the state [B, S] into the stored entries [B, L, M, D], their valid flags [B, M],
        the held memory readout [B, memory_dim] and the counter [B] (both None at stride 1)."""
        batch = hidden.shape[0]
        split = self.num_layers * self.memory_length * self.d_model
        cache = jax.lax.stop_gradient(hidden[:, :split].reshape(batch, self.num_layers, self.memory_length, self.d_model))
        flags = hidden[:, split : split + self.memory_length]
        if self.frame_stride == 1:
            return cache, flags, None, None
        return cache, flags, hidden[:, split + self.memory_length : self._last(hidden)], self._counter(hidden)

    def _counter(self, hidden):
        if self.ring:
            return self._counter_head(hidden)[0]
        return jnp.clip(jnp.round(hidden[:, self._last(hidden)]), 0, self.frame_stride)

    @property
    def ring(self):
        """Return whether the stored entries form a ring buffer with a moving head."""
        return self.frame_stride > 1 and os.environ.get("HOLOSOMA_TXL_SHIFT", "0") != "1"

    def _counter_head(self, hidden, raw=None):
        """Decode the last column, counter + (S + 1) * head, into counter [B] and head [B]."""
        raw = jnp.round(hidden[:, self._last(hidden)] if raw is None else raw)
        period = float(self.frame_stride + 1)
        head = jnp.floor(jnp.maximum(raw, 0.0) / period)
        counter = jnp.clip(raw - period * head, 0, self.frame_stride)
        return counter, jnp.clip(head, 0, self.ring_entries - 1).astype(jnp.int32)

    def _encode(self, counter, head):
        return counter + float(self.frame_stride + 1) * head.astype(counter.dtype)

    def _cache_view(self, hidden):
        batch = hidden.shape[0]
        return jax.lax.stop_gradient(hidden[:, : self.num_layers * self.memory_length * self.d_model].reshape(batch, self.num_layers, self.memory_length, self.d_model))

    def _logical_rows(self, hidden, rows, head):
        entry = (head[rows][:, None] + jnp.arange(self.memory_length)[None, :]) % self.memory_length
        return self._cache_view(hidden)[rows[:, None, None], jnp.arange(self.num_layers)[None, :, None], entry[:, None, :]]

    def logical(self, hidden):
        """Return the state with the stored entries in time order, oldest first."""
        if not self.frame_stride > 1:
            return hidden
        if self.dilated:
            return self._logical_dilated(hidden)
        batch = hidden.shape[0]
        counter, head = self._counter_head(hidden)
        cache = self._logical_rows(hidden, jnp.arange(batch), head)
        parts = (cache.reshape(batch, -1), hidden[:, self.num_layers * self.memory_length * self.d_model : self._last(hidden)], counter[:, None])
        if hidden.shape[1] > self.own_state_dim:
            parts += (hidden[:, self.own_state_dim :],)
        return jnp.concatenate(parts, axis=-1)

    def reset_state(self, hidden, dones):
        """Zero the state of the done environments. With the ring, the stored entries stay."""
        if not self.ring:
            return hidden * (~dones[:, None])
        split = self.num_layers * self.memory_length * self.d_model
        batch, width = hidden.shape[0], hidden.shape[1] - split
        # Scatter zeros into the done rows so that XLA updates the state in place
        rows = jnp.where(dones, jnp.arange(batch), batch)
        return hidden.at[rows[:, None], split + jnp.arange(width)[None, :]].set(0.0, mode="drop")

    def _pack(self, cache, flags, held=None, counter=None):
        parts = (cache.reshape(cache.shape[0], -1), flags)
        if held is not None:
            parts += (held, counter[:, None])
        return jnp.concatenate(parts, axis=-1)

    def _push(self, cache, flags, layer_inputs):
        batch, _, entries, _ = layer_inputs.shape
        cache = jnp.concatenate((cache, layer_inputs), axis=2)[:, :, -self.memory_length :]
        flags = jnp.concatenate((flags, jnp.ones((batch, entries), dtype=flags.dtype)), axis=1)[:, -self.memory_length :]
        return cache, flags

    def _distances(self, entries):
        entry = jnp.arange(entries)
        key = jnp.arange(self.memory_length + entries)
        return jnp.maximum(self.memory_length + entry[:, None] - key[None, :], 0)

    def _attention_mask(self, flags, entry_episode, entry_valid):
        batch, memory_length = flags.shape
        entries = entry_episode.shape[1]
        entry = jnp.arange(entries)[:, None]
        key = jnp.arange(memory_length + entries)[None, :]
        window = (key >= entry) & (key <= memory_length + entry)
        filled = (flags > 0.5)[:, None, :] & (entry_episode == 0)[:, :, None]
        same_episode = (entry_episode[:, :, None] == entry_episode[:, None, :]) & entry_valid[:, None, :]
        return window[None] & jnp.concatenate((filled, same_episode), axis=2)

    def _step_mask(self, flags):
        batch = flags.shape[0]
        return self._attention_mask(flags, jnp.zeros((batch, 1), dtype=jnp.int32), jnp.ones((batch, 1), dtype=bool))

    @staticmethod
    def rel_shift():
        return speed_switches.on("HOLOSOMA_TXL_REL_SHIFT")

    def _shifted_position(self, query, r_by_distance, entries):
        memory_length = self.memory_length
        by_distance = jnp.einsum("bthd,khd->bhtk", query, r_by_distance[::-1])
        batch, heads = by_distance.shape[:2]
        width = memory_length + 1 + entries
        # Pad each row with N zeros and read it back one shorter, which moves row t right by t
        padded = jnp.pad(by_distance, ((0, 0), (0, 0), (0, 0), (0, entries)))
        flat = padded.reshape(batch, heads, entries * width)[..., : entries * (width - 1)]
        return flat.reshape(batch, heads, entries, width - 1)

    def _block(self, p, h, cache, relative, distances, mask):
        """Run one layer over the stored entries [B, M, D] and the new entries [B, N, D]."""
        if speed_switches.on("HOLOSOMA_TXL_BF16"):
            return self._block_bf16(p, h, cache, relative, distances, mask)
        batch, steps, _ = h.shape
        normalized = layer_norm(p, "attention_norm", h)
        keys_input = jnp.concatenate((layer_norm(p, "attention_norm", cache), normalized), axis=1)
        q = linear(p, "q_proj", normalized).reshape(batch, steps, self.num_heads, self.head_dim)
        k = linear(p, "k_proj", keys_input).reshape(batch, -1, self.num_heads, self.head_dim)
        v = linear(p, "v_proj", keys_input).reshape(batch, -1, self.num_heads, self.head_dim)
        if self.rel_shift() and cache.shape[1] == self.memory_length:
            r = linear(p, "r_proj", relative[: self.memory_length + 1]).reshape(-1, self.num_heads, self.head_dim)
            content = jnp.einsum("bthd,bjhd->bhtj", q + p["content_bias"], k)
            position = self._shifted_position(q + p["position_bias"], r, steps)
        else:
            r = linear(p, "r_proj", relative).reshape(-1, self.num_heads, self.head_dim)[distances]
            content = jnp.einsum("bthd,bjhd->bhtj", q + p["content_bias"], k)
            position = jnp.einsum("bthd,tjhd->bhtj", q + p["position_bias"], r)
        scores = jnp.where(mask[:, None], (content + position) * self.head_dim**-0.5, MASKED_SCORE)
        probabilities = jax.nn.softmax(scores, axis=-1)
        attended = jnp.einsum("bhtj,bjhd->bthd", probabilities, v).reshape(batch, steps, self.d_model)
        h = self._residual(p, "attention_gate", h, linear(p, "out_proj", attended))
        feedforward = jax.nn.gelu(linear(p, "ffn_in", layer_norm(p, "ffn_norm", h)), approximate=False)
        return self._residual(p, "ffn_gate", h, linear(p, "ffn_out", feedforward))

    def _block_bf16(self, p, h, cache, relative, distances, mask):
        batch, steps, _ = h.shape
        bf16 = jnp.bfloat16

        def lin(name, x):
            out = jnp.matmul(x.astype(bf16), p[name + ".weight"].astype(bf16).T, preferred_element_type=jnp.float32)
            return out + p[name + ".bias"] if name + ".bias" in p else out

        normalized = layer_norm(p, "attention_norm", h)
        keys_input = jnp.concatenate((layer_norm(p, "attention_norm", cache), normalized), axis=1)
        q = lin("q_proj", normalized).reshape(batch, steps, self.num_heads, self.head_dim)
        k = lin("k_proj", keys_input).reshape(batch, -1, self.num_heads, self.head_dim)
        v = lin("v_proj", keys_input).reshape(batch, -1, self.num_heads, self.head_dim)
        einsum = lambda spec, a, b: jnp.einsum(spec, a.astype(bf16), b.astype(bf16), preferred_element_type=jnp.float32)  # noqa: E731
        if self.rel_shift() and cache.shape[1] == self.memory_length:
            r = lin("r_proj", relative[: self.memory_length + 1]).reshape(-1, self.num_heads, self.head_dim)
            content = einsum("bthd,bjhd->bhtj", q + p["content_bias"], k)
            query = q + p["position_bias"]
            by_distance = einsum("bthd,khd->bhtk", query, r[::-1])
            width = self.memory_length + 1 + steps
            padded = jnp.pad(by_distance, ((0, 0), (0, 0), (0, 0), (0, steps)))
            position = padded.reshape(batch, self.num_heads, steps * width)[..., : steps * (width - 1)].reshape(batch, self.num_heads, steps, width - 1)
        else:
            r = lin("r_proj", relative).reshape(-1, self.num_heads, self.head_dim)[distances]
            content = einsum("bthd,bjhd->bhtj", q + p["content_bias"], k)
            position = einsum("bthd,tjhd->bhtj", q + p["position_bias"], r)
        scores = jnp.where(mask[:, None], (content + position) * self.head_dim**-0.5, MASKED_SCORE)
        probabilities = jax.nn.softmax(scores, axis=-1)
        attended = einsum("bhtj,bjhd->bthd", probabilities, v).reshape(batch, steps, self.d_model)
        h = self._residual(p, "attention_gate", h, lin("out_proj", attended))
        feedforward = jax.nn.gelu(lin("ffn_in", layer_norm(p, "ffn_norm", h)), approximate=False)
        return self._residual(p, "ffn_gate", h, lin("ffn_out", feedforward))

    def _attend(self, parameters, frames, cache, mask):
        """Run all layers over N new entries. Return the memory readout and the layer inputs."""
        entries = frames.shape[0]
        relative = relative_encodings(self.memory_length + entries, self.d_model)
        distances = self._distances(entries)
        h = jnp.swapaxes(linear(parameters, "embedding", frames), 0, 1)
        layer_inputs = []
        for layer in range(self.num_layers):
            layer_inputs.append(h)
            h = self._block(self._layer(parameters, layer), h, cache[:, layer], relative, distances, mask)
        readout = jnp.swapaxes(linear(parameters, "down_projection", layer_norm(parameters, "final_norm", h)), 0, 1)
        return readout, jnp.stack(layer_inputs, axis=1)

    def _step_all(self, parameters, x, cache, flags):
        readout, layer_inputs = self._attend(parameters, x[None], cache, self._step_mask(flags))
        return readout[0], layer_inputs[:, :, 0]

    def _step_all_bounded(self, parameters, x, cache, flags):
        """Run _step_all with the layers in a fori_loop, which bounds the memory use."""
        batch = x.shape[0]
        mask = self._step_mask(flags)
        relative = self._relative(self.memory_length + 1)
        distances = self._distances(1)
        stacked = self._stacked_layers(parameters)

        def body(layer, carry):
            h, frame = carry
            p = jax.tree.map(lambda stack: stack[layer], stacked)
            frame = frame.at[:, layer].set(h[:, 0])
            return self._block(p, h, jax.lax.dynamic_index_in_dim(cache, layer, axis=1, keepdims=False), relative, distances, mask), frame

        h = linear(parameters, "embedding", x)[:, None]
        h, frame = jax.lax.fori_loop(0, self.num_layers, body, (h, jnp.zeros((batch, self.num_layers, self.d_model), dtype=h.dtype)))
        return linear(parameters, "down_projection", layer_norm(parameters, "final_norm", h))[:, 0], frame

    def _capacities(self, batch):
        share = -(-batch // self.frame_stride)
        return sorted({min(batch, math.ceil(share * factor)) for factor in (1.25, 2.0, 3.0)} | {batch})

    def _dispatch(self, x, hidden, run_rows, extras=(), trailing=None):
        """Run run_rows on the rows that are at a camera frame and store their new entry.
        run_rows(x, cache, flags, *extras) returns (readout [C, m], entry [C, L, D], *extras)."""
        batch = x.shape[0]
        if self.dilated:
            if not self.ring or extras:
                raise NotImplementedError("the dilated memory steps on the ring state only (HOLOSOMA_TXL_SHIFT unset), without extra buffers")
            return self._dispatch_dilated(x, hidden, run_rows, trailing)
        if self.ring:
            return self._dispatch_ring(x, hidden, run_rows, extras, trailing)
        cache, flags, held, counter = self._unpack(hidden)
        if self.frame_stride == 1:
            memory, frame, *extras = run_rows(x, cache, flags, *extras)
            return memory, self._with_trailing(self._pack(*self._push(cache, flags, frame[:, :, None])), trailing), tuple(extras)
        is_camera_frame = counter >= self.frame_stride
        # Rows at a camera frame go to the front, and lax.switch runs a prefix of fixed size
        order = jnp.argsort(jnp.where(is_camera_frame, 0, 1))
        capacities = self._capacities(batch)
        branch = sum((jnp.sum(is_camera_frame) > capacity).astype(jnp.int32) for capacity in capacities[:-1])

        def held_rows(due, new, old):
            return jnp.where(due.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)

        def run_with(capacity):
            def run(operands):
                x, cache, flags, extras = operands
                if capacity == batch:
                    # All rows are at a camera frame. Four chunks bound the memory use
                    memory, frame, *updated = self._in_chunks(run_rows, x, cache, flags, extras, chunks=4 if batch % 4 == 0 else 1)
                    return memory, frame, tuple(held_rows(is_camera_frame, new, old) for new, old in zip(updated, extras))
                index = order[:capacity]
                memory, frame, *updated = run_rows(x[index], cache[index], flags[index], *(extra[index] for extra in extras))
                due = is_camera_frame[index]
                memory = jnp.zeros((batch, self.memory_dim), dtype=memory.dtype).at[index].set(memory)
                frame = jnp.zeros((batch, self.num_layers, self.d_model), dtype=frame.dtype).at[index].set(frame)
                return memory, frame, tuple(old.at[index].set(held_rows(due, new, old[index])) for new, old in zip(updated, extras))

            return run

        memory, frame, extras = jax.lax.switch(branch, [run_with(capacity) for capacity in capacities], (x, cache, flags, tuple(extras)))
        next_cache, next_flags = self._push(cache, flags, frame[:, :, None])
        next_cache = jnp.where(is_camera_frame[:, None, None, None], next_cache, cache)
        next_flags = jnp.where(is_camera_frame[:, None], next_flags, flags)
        memory = jnp.where(is_camera_frame[:, None], memory, held)
        return memory, self._with_trailing(self._pack(next_cache, next_flags, memory, jnp.where(is_camera_frame, 1.0, counter + 1)), trailing), extras

    @staticmethod
    def element_scatter():
        return not speed_switches.on("HOLOSOMA_TXL_WINDOW_WRITE")

    def _next_tail(self, memory, is_camera_frame, flags, held, counter, head, trailing, dtype):
        batch = flags.shape[0]
        next_flags = jnp.where(is_camera_frame[:, None], jnp.concatenate((flags[:, 1:], jnp.ones((batch, 1), dtype=flags.dtype)), axis=1), flags)
        memory = jnp.where(is_camera_frame[:, None], memory, held)
        next_counter = self._encode(jnp.where(is_camera_frame, 1.0, counter + 1), jnp.where(is_camera_frame, (head + 1) % self.memory_length, head))
        next_tail = jnp.concatenate((next_flags, memory.astype(dtype), next_counter[:, None].astype(dtype)), axis=-1)
        if trailing is not None:
            next_tail = jnp.concatenate((next_tail, trailing.astype(dtype)), axis=-1)
        return next_tail

    def _frame_windows(self, is_camera_frame, head):
        batch = is_camera_frame.shape[0]
        # A row without a new entry gets the index B, outside the state, so its write is dropped
        rows = jnp.where(is_camera_frame, jnp.arange(batch), batch)
        starts = (jnp.arange(self.num_layers) * (self.memory_length * self.d_model))[None, :] + (head * self.d_model)[:, None]
        return jnp.stack((jnp.broadcast_to(rows[:, None], starts.shape), starts), axis=-1).reshape(-1, 2)

    def _ring_write(self, hidden, frame, next_tail, windows):
        split = self.num_layers * self.memory_length * self.d_model
        numbers = jax.lax.ScatterDimensionNumbers(update_window_dims=(1,), inserted_window_dims=(0,), scatter_dims_to_operand_dims=(0, 1))
        hidden = jax.lax.scatter(hidden, windows, frame.astype(hidden.dtype).reshape(-1, self.d_model), numbers,
                                 mode=jax.lax.GatherScatterMode.FILL_OR_DROP)
        return jax.lax.dynamic_update_slice_in_dim(hidden, next_tail.astype(hidden.dtype), split, axis=1)

    def _element_write(self, hidden, is_camera_frame, head, frame, next_tail):
        batch = hidden.shape[0]
        split = self.num_layers * self.memory_length * self.d_model
        rows = jnp.where(is_camera_frame, jnp.arange(batch), batch)
        frame_columns = (jnp.arange(self.num_layers) * (self.memory_length * self.d_model))[None, :, None] + (head * self.d_model)[:, None, None] \
            + jnp.arange(self.d_model)[None, None, :]
        width = next_tail.shape[1]
        all_rows = jnp.concatenate((jnp.broadcast_to(rows[:, None, None], frame_columns.shape).reshape(-1),
                                    jnp.broadcast_to(jnp.arange(batch)[:, None], (batch, width)).reshape(-1)))
        all_columns = jnp.concatenate((frame_columns.reshape(-1), (split + jnp.broadcast_to(jnp.arange(width)[None, :], (batch, width))).reshape(-1)))
        values = jnp.concatenate((frame.astype(hidden.dtype).reshape(-1), next_tail.reshape(-1)))
        return hidden.at[all_rows, all_columns].set(values, mode="drop")

    @staticmethod
    def _with_trailing(hidden, trailing):
        return hidden if trailing is None else jnp.concatenate((hidden, trailing.astype(hidden.dtype)), axis=-1)

    def _dispatch_ring(self, x, hidden, run_rows, extras=(), trailing=None):
        batch = x.shape[0]
        split = self.num_layers * self.memory_length * self.d_model
        tail = hidden[:, split:] if self._last(hidden) == -1 else hidden[:, split : self.own_state_dim]
        flags = tail[:, : self.memory_length]
        held = tail[:, self.memory_length : -1]
        counter, head = self._counter_head(hidden, tail[:, -1])
        is_camera_frame = counter >= self.frame_stride
        order = jnp.argsort(jnp.where(is_camera_frame, 0, 1))
        capacities = self._capacities(batch)
        branch = sum((jnp.sum(is_camera_frame) > capacity).astype(jnp.int32) for capacity in capacities[:-1])

        def held_rows(due, new, old):
            return jnp.where(due.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)

        def run_with(capacity):
            def run(operands):
                x, hidden, extras = operands
                if capacity == batch:
                    chunks = 4 if batch % 4 == 0 else 1
                    rows = batch // chunks
                    shapes = jax.eval_shape(lambda *operands: run_rows(*operands), x[:rows], self._cache_view(hidden)[:rows], flags[:rows],
                                            *(extra[:rows] for extra in extras))

                    def body(index, outputs):
                        start = index * rows
                        chunk = start + jnp.arange(rows)
                        results = run_rows(jax.lax.dynamic_slice_in_dim(x, start, rows, axis=0), self._logical_rows(hidden, chunk, head),
                                           jax.lax.dynamic_slice_in_dim(flags, start, rows, axis=0),
                                           *(jax.lax.dynamic_slice_in_dim(extra, start, rows, axis=0) for extra in extras))
                        return tuple(jax.lax.dynamic_update_slice_in_dim(output, result, start, axis=0) for output, result in zip(outputs, results))

                    initial = tuple(jnp.zeros((batch,) + shape.shape[1:], shape.dtype) for shape in shapes)
                    memory, frame, *updated = (body(0, initial) if chunks == 1 else jax.lax.fori_loop(0, chunks, body, initial))
                    return memory, frame, tuple(held_rows(is_camera_frame, new, old) for new, old in zip(updated, extras))
                index = order[:capacity]
                memory, frame, *updated = run_rows(x[index], self._logical_rows(hidden, index, head), flags[index], *(extra[index] for extra in extras))
                due = is_camera_frame[index]
                memory = jnp.zeros((batch, self.memory_dim), dtype=memory.dtype).at[index].set(memory)
                frame = jnp.zeros((batch, self.num_layers, self.d_model), dtype=frame.dtype).at[index].set(frame)
                return memory, frame, tuple(old.at[index].set(held_rows(due, new, old[index])) for new, old in zip(updated, extras))

            return run

        if self.element_scatter():
            memory, frame, extras = jax.lax.switch(branch, [run_with(capacity) for capacity in capacities], (x, hidden, tuple(extras)))
            next_tail = self._next_tail(memory, is_camera_frame, flags, held, counter, head, trailing, hidden.dtype)
            hidden = self._element_write(hidden, is_camera_frame, head, frame, next_tail)
        else:
            def finished(run):
                def branch_run(operands):
                    memory, frame, extras = run(operands)
                    return frame, extras, self._next_tail(memory, is_camera_frame, flags, held, counter, head, trailing, hidden.dtype), self._frame_windows(is_camera_frame, head)

                return branch_run

            frame, extras, next_tail, windows = jax.lax.switch(branch, [finished(run_with(capacity)) for capacity in capacities], (x, hidden, tuple(extras)))
            hidden = self._ring_write(hidden, frame, next_tail, windows)
        # Read the memory readout from the written state so that XLA keeps no copy of the old state
        return hidden[:, split + self.memory_length : self._last(hidden)].astype(frame.dtype), hidden, extras

    @staticmethod
    def _in_chunks(run_rows, x, cache, flags, extras, chunks):
        if chunks == 1:
            return run_rows(x, cache, flags, *extras)
        rows = x.shape[0] // chunks
        operands = (x, cache, flags, *extras)
        shapes = jax.eval_shape(lambda *operands: run_rows(*operands), *(operand[:rows] for operand in operands))

        def body(index, outputs):
            start = index * rows
            results = run_rows(*(jax.lax.dynamic_slice_in_dim(operand, start, rows, axis=0) for operand in operands))
            return tuple(jax.lax.dynamic_update_slice_in_dim(output, result, start, axis=0) for output, result in zip(outputs, results))

        # fori_loop slices the operands in place, where lax.map would copy them
        return jax.lax.fori_loop(0, chunks, body, tuple(jnp.zeros((x.shape[0],) + shape.shape[1:], shape.dtype) for shape in shapes))

    def step(self, parameters, x, hidden, trailing=None):
        plain = self._step_all if self.frame_stride == 1 else self._step_all_bounded
        memory, hidden, _ = self._dispatch(x, hidden, lambda x, cache, flags: plain(parameters, x, cache, flags), trailing=trailing)
        return memory, hidden

    # Rollout buffer at stride 1 (k, v, head): ring position p holds the entry (p - head) mod M.
    # Keys and values stay far below the float16 range.
    cache_dtype = jnp.float16

    def rollout_buffer(self, parameters, hidden):
        """Return the projected keys and values of the stored entries for one rollout, or None."""
        if self.frame_stride == 1:
            return self._kv_ring(parameters, hidden)
        return self._kv_entries(parameters, hidden) if self.ring_buffer else None

    @property
    def ring_buffer(self):
        return self.ring and speed_switches.on("HOLOSOMA_TXL_KV_BUFFER")

    def _kv_entries(self, parameters, hidden):
        cache = self._cache_view(hidden)
        stacked = self._stacked_layers(parameters)

        def body(layer, rings):
            k, v = rings
            p = jax.tree.map(lambda stack: stack[layer], stacked)
            normalized = layer_norm(p, "attention_norm", jax.lax.dynamic_index_in_dim(cache, layer, axis=1, keepdims=False))
            return k.at[:, layer].set(linear(p, "k_proj", normalized)), v.at[:, layer].set(linear(p, "v_proj", normalized))

        empty = jnp.zeros(cache.shape, dtype=jnp.float32)
        return jax.lax.fori_loop(0, self.num_layers, body, (empty, empty))

    def _block_kv(self, p, h, k_cache, v_cache, relative, distances, mask, logical=None, vsum=None):
        """Run _block for one new entry with the keys and values of the stored entries given."""
        batch, steps, _ = h.shape
        heads = (batch, self.memory_length, self.num_heads, self.head_dim)
        normalized = layer_norm(p, "attention_norm", h)
        q = linear(p, "q_proj", normalized).reshape(batch, steps, self.num_heads, self.head_dim)
        own_k, own_v = linear(p, "k_proj", normalized), linear(p, "v_proj", normalized)
        own = (batch, steps, self.num_heads, self.head_dim)
        r = linear(p, "r_proj", relative).reshape(-1, self.num_heads, self.head_dim)[distances]
        content = jnp.concatenate((jnp.einsum("bthd,bjhd->bhtj", q + p["content_bias"], k_cache.reshape(heads)),
                                   jnp.einsum("bthd,bjhd->bhtj", q + p["content_bias"], own_k.reshape(own))), axis=-1)
        position = jnp.einsum("bthd,tjhd->bhtj", q + p["position_bias"], r)
        if logical is not None:
            # The buffer is in ring order, so permute the position terms and the mask to match
            index = logical[:, None, None, :]
            position = jnp.concatenate((jnp.take_along_axis(position[..., : self.memory_length], jnp.broadcast_to(
                index, position.shape[:-1] + (self.memory_length,)), axis=-1), position[..., self.memory_length :]), axis=-1)
            mask = jnp.concatenate((jnp.take_along_axis(mask[..., : self.memory_length], jnp.broadcast_to(
                logical[:, None, :], mask.shape[:-1] + (self.memory_length,)), axis=-1), mask[..., self.memory_length :]), axis=-1)
        scores = jnp.where(mask[:, None], (content + position) * self.head_dim**-0.5, MASKED_SCORE)
        probabilities = jax.nn.softmax(scores, axis=-1)
        if vsum is not None:
            cached = vsum(probabilities[:, :, 0, : self.memory_length])[:, None]
            attended = cached + jnp.einsum("bhtj,bjhd->bthd", probabilities[..., self.memory_length :], own_v.reshape(own))
        else:
            attended = jnp.einsum("bhtj,bjhd->bthd", probabilities[..., : self.memory_length], v_cache.reshape(heads)) \
                + jnp.einsum("bhtj,bjhd->bthd", probabilities[..., self.memory_length :], own_v.reshape(own))
        h = self._residual(p, "attention_gate", h, linear(p, "out_proj", attended.reshape(batch, steps, self.d_model)))
        feedforward = jax.nn.gelu(linear(p, "ffn_in", layer_norm(p, "ffn_norm", h)), approximate=False)
        return self._residual(p, "ffn_gate", h, linear(p, "ffn_out", feedforward)), own_k[:, 0], own_v[:, 0]

    def _step_rows_kv(self, parameters, x, k_entries, v_entries, rows, head, flags, entry=None):
        batch = x.shape[0]
        entry_order = entry is None and speed_switches.on("HOLOSOMA_TXL_SLOT_ORDER")
        vsum_kernel = entry_order and speed_switches.on("HOLOSOMA_TXL_VSUM_KERNEL") and transformer_xl_value_sum_kernel.applies(v_entries, v_entries)
        logical = (jnp.arange(self.memory_length)[None, :] - head[rows][:, None]) % self.memory_length if entry_order else None  # time order of each ring position
        if entry is None:
            entry = (head[rows][:, None] + jnp.arange(self.memory_length)[None, :]) % self.memory_length  # ring position by time order
        mask = self._step_mask(flags)
        relative = self._relative(self.memory_length + 1)
        distances = self._distances(1)
        stacked = self._stacked_layers(parameters)

        def body(layer, carry):
            h, frame, own_k, own_v = carry
            p = jax.tree.map(lambda stack: stack[layer], stacked)
            frame = frame.at[:, layer].set(h[:, 0])
            vsum = None
            if entry_order:
                k_cache, v_cache = k_entries[rows, layer], (None if vsum_kernel else v_entries[rows, layer])
                if vsum_kernel:
                    vsum = lambda probabilities, layer=layer: transformer_xl_value_sum_kernel.attended(v_entries, rows, layer, probabilities, self.num_heads, self.head_dim)  # noqa: E731
            else:
                k_cache, v_cache = k_entries[rows[:, None], layer, entry], v_entries[rows[:, None], layer, entry]
            h, layer_k, layer_v = self._block_kv(p, h, k_cache, v_cache, relative, distances, mask, logical, vsum=vsum)
            return h, frame, own_k.at[:, layer].set(layer_k), own_v.at[:, layer].set(layer_v)

        h = linear(parameters, "embedding", x)[:, None]
        empty = jnp.zeros((batch, self.num_layers, self.d_model), dtype=h.dtype)
        h, frame, own_k, own_v = jax.lax.fori_loop(0, self.num_layers, body, (h, empty, empty, empty))
        return linear(parameters, "down_projection", layer_norm(parameters, "final_norm", h))[:, 0], frame, own_k, own_v

    def _step_ring_kv(self, parameters, x, hidden, buffer, trailing=None):
        k_entries, v_entries = buffer
        batch = x.shape[0]
        split = self.num_layers * self.memory_length * self.d_model
        tail = hidden[:, split:] if self._last(hidden) == -1 else hidden[:, split : self.own_state_dim]
        flags = tail[:, : self.memory_length]
        held = tail[:, self.memory_length : -1]
        counter, head = self._counter_head(hidden, tail[:, -1])
        is_camera_frame = counter >= self.frame_stride
        order = jnp.argsort(jnp.where(is_camera_frame, 0, 1))
        capacities = self._capacities(batch)
        branch = sum((jnp.sum(is_camera_frame) > capacity).astype(jnp.int32) for capacity in capacities[:-1])

        def run_with(capacity):
            def run(x):
                if capacity == batch:
                    chunks = 4 if batch % 4 == 0 else 1
                    rows = batch // chunks

                    def body(index, outputs):
                        chunk = index * rows + jnp.arange(rows)
                        results = self._step_rows_kv(parameters, jax.lax.dynamic_slice_in_dim(x, index * rows, rows, axis=0), k_entries, v_entries, chunk, head,
                                                     jax.lax.dynamic_slice_in_dim(flags, index * rows, rows, axis=0))
                        return tuple(jax.lax.dynamic_update_slice_in_dim(output, result, index * rows, axis=0) for output, result in zip(outputs, results))

                    shapes = jax.eval_shape(lambda x: self._step_rows_kv(parameters, x[:rows], k_entries, v_entries, jnp.arange(rows), head, flags[:rows]), x)
                    initial = tuple(jnp.zeros((batch,) + shape.shape[1:], shape.dtype) for shape in shapes)
                    return body(0, initial) if chunks == 1 else jax.lax.fori_loop(0, chunks, body, initial)
                index = order[:capacity]
                results = self._step_rows_kv(parameters, x[index], k_entries, v_entries, index, head, flags[index])
                return tuple(jnp.zeros((batch,) + result.shape[1:], dtype=result.dtype).at[index].set(result) for result in results)

            return run

        if self.element_scatter():
            memory, frame, own_k, own_v = jax.lax.switch(branch, [run_with(capacity) for capacity in capacities], x)
            next_tail = self._next_tail(memory, is_camera_frame, flags, held, counter, head, trailing, hidden.dtype)
            hidden = self._element_write(hidden, is_camera_frame, head, frame, next_tail)
        else:
            def finished(run):
                def branch_run(x):
                    memory, frame, own_k, own_v = run(x)
                    return frame, own_k, own_v, self._next_tail(memory, is_camera_frame, flags, held, counter, head, trailing, hidden.dtype), self._frame_windows(is_camera_frame, head)

                return branch_run

            frame, own_k, own_v, next_tail, windows = jax.lax.switch(branch, [finished(run_with(capacity)) for capacity in capacities], x)
            hidden = self._ring_write(hidden, frame, next_tail, windows)
        rows = jnp.where(is_camera_frame, jnp.arange(batch), batch)
        layers = jnp.arange(self.num_layers)[None, :]
        k_entries = k_entries.at[rows[:, None], layers, head[:, None]].set(own_k.astype(k_entries.dtype), mode="drop")
        v_entries = v_entries.at[rows[:, None], layers, head[:, None]].set(own_v.astype(v_entries.dtype), mode="drop")
        return hidden[:, split + self.memory_length : self._last(hidden)].astype(frame.dtype), hidden, (k_entries, v_entries)

    def _kv_ring(self, parameters, hidden):
        if self.ring:
            hidden = self.logical(hidden)
        batch = hidden.shape[0]
        split = self.num_layers * self.memory_length * self.d_model
        cache = hidden[:, :split].reshape(batch, self.num_layers, self.memory_length, self.d_model)
        stacked = self._stacked_layers(parameters)

        def body(layer, rings):
            k, v = rings
            p = jax.tree.map(lambda stack: stack[layer], stacked)
            normalized = layer_norm(p, "attention_norm", jax.lax.dynamic_index_in_dim(cache, layer, axis=1, keepdims=False))
            return k.at[:, layer].set(linear(p, "k_proj", normalized).astype(k.dtype)), v.at[:, layer].set(linear(p, "v_proj", normalized).astype(v.dtype))

        empty = jnp.zeros((batch, self.num_layers, self.memory_length, self.d_model), dtype=self.cache_dtype)
        k, v = jax.lax.fori_loop(0, self.num_layers, body, (empty, empty))
        return k, v, jnp.zeros((batch,), dtype=jnp.int32)

    def _cached_block(self, p, h, k_ring, v_ring, flags_ring, distance_index, relative):
        batch = h.shape[0]
        heads = (batch, self.memory_length, self.num_heads, self.head_dim)
        normalized = layer_norm(p, "attention_norm", h)
        q = linear(p, "q_proj", normalized).reshape(batch, self.num_heads, self.head_dim)
        own_k, own_v = linear(p, "k_proj", normalized), linear(p, "v_proj", normalized)
        r = linear(p, "r_proj", relative).reshape(-1, self.num_heads, self.head_dim)
        content_ring = jnp.einsum("bhd,bjhd->bhj", (q + p["content_bias"]).astype(k_ring.dtype), k_ring.reshape(heads), preferred_element_type=jnp.float32)
        content_own = jnp.einsum("bhd,bhd->bh", q + p["content_bias"], own_k.reshape(batch, self.num_heads, self.head_dim))[:, :, None]
        by_distance = jnp.einsum("bhd,jhd->bhj", q + p["position_bias"], r)
        position_ring = jnp.take_along_axis(by_distance, jnp.broadcast_to(distance_index[:, None], (batch, self.num_heads, self.memory_length)), axis=2)
        scores_ring = jnp.where(flags_ring[:, None], (content_ring + position_ring) * self.head_dim**-0.5, MASKED_SCORE)
        scores_own = (content_own + by_distance[:, :, :1]) * self.head_dim**-0.5
        probabilities = jax.nn.softmax(jnp.concatenate((scores_ring, scores_own), axis=-1), axis=-1)
        attended = jnp.einsum("bhj,bjhd->bhd", probabilities[:, :, :-1].astype(v_ring.dtype), v_ring.reshape(heads), preferred_element_type=jnp.float32)
        attended = attended + probabilities[:, :, -1:] * own_v.reshape(batch, self.num_heads, self.head_dim)
        h = self._residual(p, "attention_gate", h, linear(p, "out_proj", attended.reshape(batch, self.d_model)))
        feedforward = jax.nn.gelu(linear(p, "ffn_in", layer_norm(p, "ffn_norm", h)), approximate=False)
        return self._residual(p, "ffn_gate", h, linear(p, "ffn_out", feedforward)), own_k, own_v

    def _step_cached(self, parameters, x, cache, flags, k, v, head):
        batch = x.shape[0]
        entry = (jnp.arange(self.memory_length)[None, :] - head[:, None]) % self.memory_length
        flags_ring = jnp.take_along_axis(flags > 0.5, entry, axis=1)
        relative = relative_encodings(self.memory_length + 1, self.d_model)
        stacked = self._stacked_layers(parameters)

        def body(layer, carry):
            h, frame, own_k, own_v = carry
            p = jax.tree.map(lambda stack: stack[layer], stacked)
            frame = frame.at[:, layer].set(h)
            h, layer_k, layer_v = self._cached_block(
                p, h, jax.lax.dynamic_index_in_dim(k, layer, axis=1, keepdims=False), jax.lax.dynamic_index_in_dim(v, layer, axis=1, keepdims=False), flags_ring, self.memory_length - entry, relative
            )
            return h, frame, own_k.at[:, layer].set(layer_k), own_v.at[:, layer].set(layer_v)

        h = linear(parameters, "embedding", x)
        empty = jnp.zeros((batch, self.num_layers, self.d_model), dtype=h.dtype)
        h, frame, own_k, own_v = jax.lax.fori_loop(0, self.num_layers, body, (h, empty, empty, empty))
        memory = linear(parameters, "down_projection", layer_norm(parameters, "final_norm", h))
        rows = jnp.arange(batch)
        return memory, frame, k.at[rows, :, head].set(own_k.astype(k.dtype)), v.at[rows, :, head].set(own_v.astype(v.dtype)), (head + 1) % self.memory_length

    def step_with_buffer(self, parameters, x, hidden, buffer, trailing=None):
        if self.dilated:
            if not (self.ring and len(buffer) == 2):
                raise NotImplementedError("the dilated memory's rollout buffer is the ring's k/v per slot (HOLOSOMA_TXL_KV_BUFFER)")
            return self._step_ring_kv_dilated(parameters, x, hidden, buffer, trailing)
        if self.frame_stride > 1 and self.ring and len(buffer) == 2:
            # A buffer of two arrays holds the keys and values of the ring with a stride above 1
            return self._step_ring_kv(parameters, x, hidden, buffer, trailing)
        memory, hidden, buffer = self._dispatch(x, hidden, lambda x, cache, flags, k, v, head: self._step_cached(parameters, x, cache, flags, k, v, head), tuple(buffer),
                                                trailing=trailing)
        return memory, hidden, buffer

    def peek(self, parameters, x, hidden, dones=None, buffer=None):
        """Return the memory readout that step would return for x, without a write to the state."""
        if not self.ring or self.frame_stride <= 1 or self.dilated:
            # The read without a write supports the plain ring layout only
            return super().peek(parameters, x, hidden, dones, buffer)
        batch = x.shape[0]
        split = self.num_layers * self.memory_length * self.d_model
        tail = hidden[:, split:] if self._last(hidden) == -1 else hidden[:, split : self.own_state_dim]
        if dones is not None:
            tail = tail * (~dones[:, None]).astype(tail.dtype)
        flags = tail[:, : self.memory_length]
        held = tail[:, self.memory_length : -1]
        counter, head = self._counter_head(hidden, tail[:, -1])
        is_camera_frame = counter >= self.frame_stride
        order = jnp.argsort(jnp.where(is_camera_frame, 0, 1))
        capacities = self._capacities(batch)
        branch = sum((jnp.sum(is_camera_frame) > capacity).astype(jnp.int32) for capacity in capacities[:-1])
        kv = buffer is not None and len(buffer) == 2

        def readout(x_rows, rows, flag_rows):
            if kv:
                return self._step_rows_kv(parameters, x_rows, buffer[0], buffer[1], rows, head, flag_rows)[0]
            return self._step_all_bounded(parameters, x_rows, self._logical_rows(hidden, rows, head), flag_rows)[0]

        def run_with(capacity):
            def run(x):
                if capacity == batch:
                    chunks = 4 if batch % 4 == 0 else 1
                    rows = batch // chunks

                    def body(index, output):
                        start = index * rows
                        result = readout(jax.lax.dynamic_slice_in_dim(x, start, rows, axis=0), start + jnp.arange(rows),
                                         jax.lax.dynamic_slice_in_dim(flags, start, rows, axis=0))
                        return jax.lax.dynamic_update_slice_in_dim(output, result, start, axis=0)

                    shape = jax.eval_shape(lambda x: readout(x[:rows], jnp.arange(rows), flags[:rows]), x)
                    initial = jnp.zeros((batch,) + shape.shape[1:], shape.dtype)
                    return body(0, initial) if chunks == 1 else jax.lax.fori_loop(0, chunks, body, initial)
                index = order[:capacity]
                result = readout(x[index], index, flags[index])
                return jnp.zeros((batch,) + result.shape[1:], dtype=result.dtype).at[index].set(result)

            return run

        memory = jax.lax.switch(branch, [run_with(capacity) for capacity in capacities], x)
        return jnp.where(is_camera_frame[:, None], memory, held.astype(memory.dtype))

    def frame_steps(self, dones, hidden):
        """Return the time steps [N, B] at which sequence reads its input, or None at stride 1.
        N = steps // stride + 1. Unused places of a row hold steps - 1."""
        if self.frame_stride == 1:
            return None
        steps = dones.shape[0]
        counter = self._counter_head(hidden)[0] if self.ring else self._counter(hidden)
        step = jnp.arange(steps)[:, None]
        resets = jnp.concatenate((-counter.astype(jnp.int32)[None], jnp.where(dones[:-1], step[1:], -steps - 1)), axis=0)
        origin = jax.lax.cummax(resets, axis=0)
        relative = step - origin
        is_camera_frame = (relative >= 1) & (relative % self.frame_stride == 0)
        entries = steps // self.frame_stride + 1
        entry_step = jnp.sort(jnp.where(is_camera_frame, step, steps), axis=0)[:entries]
        return jnp.minimum(entry_step, steps - 1)

    def sequence(self, parameters, x, dones, hidden):
        """Run the memory backbone over T time steps. Return the memory readouts and the last state.
        x: [T, B, E], dones: [T, B], hidden: [B, S], readouts: [T, B, memory_dim]."""
        if self.dilated:
            return self._sequence_dilated(parameters, x, dones, hidden)
        steps, batch = x.shape[:2]
        if self.ring:
            hidden = self.logical(hidden)
        cache, flags, held, counter = self._unpack(hidden)
        done = dones
        step = jnp.arange(steps)[:, None]
        # Camera frames of every row
        if held is None:
            is_camera_frame = jnp.ones((steps, batch), dtype=bool)
            entries = steps
        else:
            resets = jnp.concatenate((-counter.astype(jnp.int32)[None], jnp.where(done[:-1], step[1:], -steps - 1)), axis=0)
            origin = jax.lax.cummax(resets, axis=0)
            relative = step - origin
            is_camera_frame = (relative >= 1) & (relative % self.frame_stride == 0)
            entries = steps // self.frame_stride + 1
        count = jnp.cumsum(is_camera_frame.astype(jnp.int32), axis=0)
        entry_step = jnp.sort(jnp.where(is_camera_frame, step, steps), axis=0)[:entries]
        entry_valid = entry_step < steps
        entry_index = jnp.minimum(entry_step, steps - 1)
        # Attention over the new entries
        frames = jnp.take_along_axis(x, jnp.broadcast_to(entry_index[:, :, None], (entries, batch, x.shape[-1])), axis=0)
        episode = jnp.cumsum(done.astype(jnp.int32), axis=0) - done.astype(jnp.int32)
        mask = self._attention_mask(flags, jnp.take_along_axis(episode, entry_index, axis=0).T, entry_valid.T)
        readout, layer_inputs = self._attend(parameters, frames, cache, mask)
        # Each time step reads the memory readout of its latest camera frame
        latest = jnp.maximum(count - 1, 0)
        memory = jnp.take_along_axis(readout, jnp.broadcast_to(latest[:, :, None], (steps, batch, self.memory_dim)), axis=0)
        if held is not None:
            fresh = (count > 0) & (jnp.take_along_axis(entry_step, latest, axis=0) >= origin)
            memory = jnp.where(fresh[:, :, None], memory, jnp.where((origin >= 1)[:, :, None], 0.0, held[None]))
        # Next state: the newest M entries, without those of ended episodes
        window = count[-1][:, None] + jnp.arange(self.memory_length)
        timeline = jnp.concatenate((cache, layer_inputs), axis=2)
        next_cache = jnp.take_along_axis(timeline, jnp.broadcast_to(window[:, None, :, None], (batch, self.num_layers, self.memory_length, self.d_model)), axis=2)
        next_flags = jnp.take_along_axis(jnp.concatenate((flags, entry_valid.T.astype(flags.dtype)), axis=1), window, axis=1)
        dones_after = jnp.flip(jnp.cumsum(jnp.flip(done.astype(jnp.int32), 0), axis=0), 0)
        keep_cache = jnp.broadcast_to((dones_after[0] == 0)[:, None], (batch, self.memory_length))
        keep_slot = (jnp.take_along_axis(dones_after, entry_index, axis=0) == 0).T & entry_valid.T
        keep = jnp.take_along_axis(jnp.concatenate((keep_cache, keep_slot), axis=1), window, axis=1).astype(cache.dtype)
        next_cache = next_cache * keep[:, None, :, None]
        next_flags = next_flags * keep
        if held is None:
            return memory, self._pack(next_cache, next_flags)
        alive = (~done[-1]).astype(memory.dtype)
        next_counter = ((relative[-1] % self.frame_stride) + 1).astype(counter.dtype) * alive
        return memory, self._pack(next_cache, next_flags, memory[-1] * alive[:, None], next_counter)

    # Memory with long-term entries: C long-term entries, then K recent entries.
    # Every R-th entry that leaves the recent entries is kept, as itself or as its group's mean.

    def _rho_head(self, raw):
        """Decode the column rho + R * head into rho [B] in [0, R) and the long-term head [B]."""
        raw = jnp.round(raw)
        period = float(self.long_term_stride)
        head = jnp.floor(jnp.maximum(raw, 0.0) / period)
        rho = jnp.clip(raw - period * head, 0, self.long_term_stride - 1)
        return rho, jnp.clip(head, 0, self.long_term_length - 1).astype(jnp.int32)

    def _rho_heads(self, hidden, column):
        rhos, heads = [], []
        for g, ((count, _), ratio) in enumerate(zip(self.long_term_groups, self.long_term_ratios)):
            raw = jnp.round(hidden[:, column + g])
            head = jnp.floor(jnp.maximum(raw, 0.0) / float(ratio))
            rhos.append(jnp.clip(raw - float(ratio) * head, 0, ratio - 1))
            heads.append(jnp.clip(head, 0, count - 1).astype(jnp.int32))
        return jnp.stack(rhos, axis=1), jnp.stack(heads, axis=1)

    def _dilated_tail(self, hidden):
        """Split the state tail into flags [B, M], held readout, counter column [B], rho [B],
        long-term head [B] and acc [B, L * D] or None. Several groups: rho and heads are [B, G]."""
        start = self.num_layers * self.memory_length * self.d_model + self.memory_length
        column = start + self.memory_dim + 1
        if self.multiscale:
            rho, heads = self._rho_heads(hidden, column)
            return hidden[:, start - self.memory_length : start], hidden[:, start : start + self.memory_dim], hidden[:, start + self.memory_dim], rho, heads, None
        rho, long_term_head = self._rho_head(hidden[:, column])
        acc = hidden[:, column + 1 : column + 1 + self.num_layers * self.d_model] if self.long_term_pool == "mean" else None
        return hidden[:, start - self.memory_length : start], hidden[:, start : start + self.memory_dim], hidden[:, start + self.memory_dim], rho, long_term_head, acc

    def _entry_map(self, recent_head, long_term_head):
        """Return the position in the state of every entry in time order. Shape [C', M]."""
        if self.multiscale:
            blocks = []
            for g in reversed(range(len(self.long_term_groups))):
                count, start = self.long_term_groups[g][0], self.long_term_offsets[g]
                blocks.append(start + (long_term_head[:, g][:, None] + jnp.arange(count)[None, :]) % count)
            recent = self.long_term_length + (recent_head[:, None] + jnp.arange(self.recent_length)[None, :]) % self.recent_length
            return jnp.concatenate(blocks + [recent], axis=1)
        long_term = (long_term_head[:, None] + jnp.arange(self.long_term_length)[None, :]) % self.long_term_length
        recent = self.long_term_length + (recent_head[:, None] + jnp.arange(self.recent_length)[None, :]) % self.recent_length
        return jnp.concatenate((long_term, recent), axis=1)

    def _rows_by_entry(self, hidden, rows, entry):
        return self._cache_view(hidden)[rows[:, None, None], jnp.arange(self.num_layers)[None, :, None], entry[:, None, :]]

    def _logical_dilated(self, hidden):
        batch = hidden.shape[0]
        counter, head = self._counter_head(hidden)
        flags, held, _, rho, long_term_head, acc = self._dilated_tail(hidden)
        cache = self._rows_by_entry(hidden, jnp.arange(batch), self._entry_map(head, long_term_head))
        parts = (cache.reshape(batch, -1), flags, held, counter[:, None], rho if self.multiscale else rho[:, None]) + (() if acc is None else (acc,))
        if hidden.shape[1] > self.own_state_dim:
            parts += (hidden[:, self.own_state_dim :],)
        return jnp.concatenate(parts, axis=-1)

    def _dilated_push(self, hidden, memory, frame, is_camera_frame, flags, held, counter, head, rho, long_term_head, acc, trailing):
        """Write the new entry into the memory state. Return hidden, kept [B, L, D] (the vector
        that a completed group wrote), the position of the leaving entry [B] and completes [B]."""
        batch = hidden.shape[0]
        layers, entries, width, long_term_length, stride = self.num_layers, self.memory_length, self.d_model, self.long_term_length, self.long_term_stride
        split = layers * entries * width
        # The oldest recent entry leaves, and the new entry takes its place in the ring
        recent_entry = long_term_length + head
        departing = self._cache_view(hidden)[jnp.arange(batch), :, recent_entry]
        leaves = is_camera_frame & (flags[:, long_term_length] > 0.5)
        completes = leaves & (rho == stride - 1)
        kept = departing if acc is None else (acc.reshape(batch, layers, width) + departing) / stride
        one = jnp.ones((batch, 1), dtype=flags.dtype)
        next_flags = jnp.concatenate((jnp.where(completes[:, None], jnp.concatenate((flags[:, 1:long_term_length], one), axis=1), flags[:, :long_term_length]),
                                      jnp.where(is_camera_frame[:, None], jnp.concatenate((flags[:, long_term_length + 1 :], one), axis=1), flags[:, long_term_length:])), axis=1)
        memory = jnp.where(is_camera_frame[:, None], memory, held)
        next_counter = self._encode(jnp.where(is_camera_frame, 1.0, counter + 1), jnp.where(is_camera_frame, (head + 1) % self.recent_length, head))
        next_rho = jnp.where(leaves, jnp.remainder(rho + 1, stride), rho)
        next_column = next_rho + float(stride) * jnp.where(completes, (long_term_head + 1) % long_term_length, long_term_head).astype(next_rho.dtype)
        parts = [next_flags, memory.astype(hidden.dtype), next_counter[:, None].astype(hidden.dtype), next_column[:, None].astype(hidden.dtype)]
        if acc is not None:
            parts.append(jnp.where(leaves[:, None], jnp.where(completes[:, None], 0.0, acc + departing.reshape(batch, -1)), acc).astype(hidden.dtype))
        if trailing is not None:
            parts.append(trailing.astype(hidden.dtype))
        next_tail = jnp.concatenate(parts, axis=-1)
        # One scatter writes the new entry, the kept vector and the state tail
        offsets = (jnp.arange(layers) * (entries * width))[None, :, None] + jnp.arange(width)[None, None, :]
        frame_rows = jnp.where(is_camera_frame, jnp.arange(batch), batch)
        kept_rows = jnp.where(completes, jnp.arange(batch), batch)
        frame_columns = offsets + (recent_entry * width)[:, None, None]
        kept_columns = offsets + (long_term_head * width)[:, None, None]
        tail_width = next_tail.shape[1]
        rows = jnp.concatenate((jnp.broadcast_to(frame_rows[:, None, None], frame_columns.shape).reshape(-1),
                                jnp.broadcast_to(kept_rows[:, None, None], kept_columns.shape).reshape(-1),
                                jnp.broadcast_to(jnp.arange(batch)[:, None], (batch, tail_width)).reshape(-1)))
        columns = jnp.concatenate((frame_columns.reshape(-1), kept_columns.reshape(-1),
                                   (split + jnp.broadcast_to(jnp.arange(tail_width)[None, :], (batch, tail_width))).reshape(-1)))
        values = jnp.concatenate((frame.astype(hidden.dtype).reshape(-1), kept.astype(hidden.dtype).reshape(-1), next_tail.reshape(-1)))
        return hidden.at[rows, columns].set(values, mode="drop"), kept, recent_entry, completes

    def _dilated_push_ms(self, hidden, memory, frame, is_camera_frame, flags, held, counter, head, rho, long_term_head, trailing):
        """Run _dilated_push for several groups, each fed by what leaves the group before."""
        batch = hidden.shape[0]
        layers, entries, width, long_term_length = self.num_layers, self.memory_length, self.d_model, self.long_term_length
        split = layers * entries * width
        view = self._cache_view(hidden)
        recent_entry = long_term_length + head
        incoming, source, arrives = view[jnp.arange(batch), :, recent_entry], recent_entry, is_camera_frame & (flags[:, long_term_length] > 0.5)
        one = jnp.ones((batch, 1), dtype=flags.dtype)
        moves, writes, flag_blocks, columns = [], [], {}, []
        for g, ((count, _), ratio, start) in enumerate(zip(self.long_term_groups, self.long_term_ratios, self.long_term_offsets)):
            enters = arrives & (rho[:, g] == ratio - 1)
            entry = start + long_term_head[:, g]
            leaving, leaves = view[jnp.arange(batch), :, entry], enters & (flags[:, start] > 0.5)
            block = flags[:, start : start + count]
            flag_blocks[g] = jnp.where(enters[:, None], jnp.concatenate((block[:, 1:], one), axis=1), block)
            next_rho = jnp.where(arrives, jnp.remainder(rho[:, g] + 1, ratio), rho[:, g])
            columns.append(next_rho + float(ratio) * jnp.where(enters, (long_term_head[:, g] + 1) % count, long_term_head[:, g]).astype(next_rho.dtype))
            moves.append((enters, entry, source))
            writes.append((enters, entry, incoming))
            incoming, source, arrives = leaving, entry, leaves
        recent_flags = jnp.where(is_camera_frame[:, None], jnp.concatenate((flags[:, long_term_length + 1 :], one), axis=1), flags[:, long_term_length:])
        next_flags = jnp.concatenate([flag_blocks[g] for g in reversed(range(len(self.long_term_groups)))] + [recent_flags], axis=1)
        memory = jnp.where(is_camera_frame[:, None], memory, held)
        next_counter = self._encode(jnp.where(is_camera_frame, 1.0, counter + 1), jnp.where(is_camera_frame, (head + 1) % self.recent_length, head))
        parts = [next_flags, memory.astype(hidden.dtype), next_counter[:, None].astype(hidden.dtype), jnp.stack(columns, axis=1).astype(hidden.dtype)]
        if trailing is not None:
            parts.append(trailing.astype(hidden.dtype))
        next_tail = jnp.concatenate(parts, axis=-1)
        offsets = (jnp.arange(layers) * (entries * width))[None, :, None] + jnp.arange(width)[None, None, :]
        row_parts, column_parts, value_parts = [], [], []
        for due, entry, vector in [(is_camera_frame, recent_entry, frame)] + writes:
            write_rows = jnp.where(due, jnp.arange(batch), batch)
            write_columns = offsets + (entry * width)[:, None, None]
            row_parts.append(jnp.broadcast_to(write_rows[:, None, None], write_columns.shape).reshape(-1))
            column_parts.append(write_columns.reshape(-1))
            value_parts.append(vector.astype(hidden.dtype).reshape(-1))
        tail_width = next_tail.shape[1]
        row_parts.append(jnp.broadcast_to(jnp.arange(batch)[:, None], (batch, tail_width)).reshape(-1))
        column_parts.append((split + jnp.broadcast_to(jnp.arange(tail_width)[None, :], (batch, tail_width))).reshape(-1))
        value_parts.append(next_tail.reshape(-1))
        hidden = hidden.at[jnp.concatenate(row_parts), jnp.concatenate(column_parts)].set(jnp.concatenate(value_parts), mode="drop")
        return hidden, moves, recent_entry

    def _dilated_schedule(self, hidden):
        """Return the tail parts, the rows at a camera frame in order, and the position map."""
        batch = hidden.shape[0]
        flags, held, raw, rho, long_term_head, acc = self._dilated_tail(hidden)
        counter, head = self._counter_head(hidden, raw)
        is_camera_frame = counter >= self.frame_stride
        order = jnp.argsort(jnp.where(is_camera_frame, 0, 1))
        capacities = self._capacities(batch)
        branch = sum((jnp.sum(is_camera_frame) > capacity).astype(jnp.int32) for capacity in capacities[:-1])
        return flags, held, counter, head, rho, long_term_head, acc, is_camera_frame, order, capacities, branch, self._entry_map(head, long_term_head)

    def _dispatch_dilated(self, x, hidden, run_rows, trailing=None):
        batch = x.shape[0]
        split = self.num_layers * self.memory_length * self.d_model
        flags, held, counter, head, rho, long_term_head, acc, is_camera_frame, order, capacities, branch, entry = self._dilated_schedule(hidden)

        def run_with(capacity):
            def run(operands):
                x, hidden = operands
                if capacity == batch:
                    chunks = 4 if batch % 4 == 0 else 1
                    rows = batch // chunks
                    shapes = jax.eval_shape(lambda *operands: run_rows(*operands), x[:rows], self._cache_view(hidden)[:rows], flags[:rows])

                    def body(index, outputs):
                        start = index * rows
                        results = run_rows(jax.lax.dynamic_slice_in_dim(x, start, rows, axis=0),
                                           self._rows_by_entry(hidden, start + jnp.arange(rows), jax.lax.dynamic_slice_in_dim(entry, start, rows, axis=0)),
                                           jax.lax.dynamic_slice_in_dim(flags, start, rows, axis=0))
                        return tuple(jax.lax.dynamic_update_slice_in_dim(output, result, start, axis=0) for output, result in zip(outputs, results))

                    initial = tuple(jnp.zeros((batch,) + shape.shape[1:], shape.dtype) for shape in shapes)
                    return body(0, initial) if chunks == 1 else jax.lax.fori_loop(0, chunks, body, initial)
                index = order[:capacity]
                memory, frame = run_rows(x[index], self._rows_by_entry(hidden, index, entry[index]), flags[index])
                memory = jnp.zeros((batch, self.memory_dim), dtype=memory.dtype).at[index].set(memory)
                frame = jnp.zeros((batch, self.num_layers, self.d_model), dtype=frame.dtype).at[index].set(frame)
                return memory, frame

            return run

        memory, frame = jax.lax.switch(branch, [run_with(capacity) for capacity in capacities], (x, hidden))
        if self.multiscale:
            hidden, *_ = self._dilated_push_ms(hidden, memory, frame, is_camera_frame, flags, held, counter, head, rho, long_term_head, trailing)
        else:
            hidden, *_ = self._dilated_push(hidden, memory, frame, is_camera_frame, flags, held, counter, head, rho, long_term_head, acc, trailing)
        return hidden[:, split + self.memory_length : self._last(hidden)].astype(frame.dtype), hidden, ()

    def _kv_of(self, parameters, vectors):
        stacked = self._stacked_layers(parameters)
        centered = vectors - jnp.mean(vectors, axis=-1, keepdims=True)
        normalized = centered * jax.lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + 1e-5)
        normalized = normalized * stacked["attention_norm.weight"][None] + stacked["attention_norm.bias"][None]
        return (jnp.einsum("bli,loi->blo", normalized, stacked["k_proj.weight"]), jnp.einsum("bli,loi->blo", normalized, stacked["v_proj.weight"]))

    def _step_ring_kv_dilated(self, parameters, x, hidden, buffer, trailing=None):
        k_entries, v_entries = buffer
        batch = x.shape[0]
        split = self.num_layers * self.memory_length * self.d_model
        flags, held, counter, head, rho, long_term_head, acc, is_camera_frame, order, capacities, branch, entry = self._dilated_schedule(hidden)

        def run_with(capacity):
            def run(x):
                if capacity == batch:
                    chunks = 4 if batch % 4 == 0 else 1
                    rows = batch // chunks

                    def body(index, outputs):
                        start = index * rows
                        results = self._step_rows_kv(parameters, jax.lax.dynamic_slice_in_dim(x, start, rows, axis=0), k_entries, v_entries, start + jnp.arange(rows), head,
                                                     jax.lax.dynamic_slice_in_dim(flags, start, rows, axis=0), entry=jax.lax.dynamic_slice_in_dim(entry, start, rows, axis=0))
                        return tuple(jax.lax.dynamic_update_slice_in_dim(output, result, start, axis=0) for output, result in zip(outputs, results))

                    shapes = jax.eval_shape(lambda x: self._step_rows_kv(parameters, x[:rows], k_entries, v_entries, jnp.arange(rows), head, flags[:rows], entry=entry[:rows]), x)
                    initial = tuple(jnp.zeros((batch,) + shape.shape[1:], shape.dtype) for shape in shapes)
                    return body(0, initial) if chunks == 1 else jax.lax.fori_loop(0, chunks, body, initial)
                index = order[:capacity]
                results = self._step_rows_kv(parameters, x[index], k_entries, v_entries, index, head, flags[index], entry=entry[index])
                return tuple(jnp.zeros((batch,) + result.shape[1:], dtype=result.dtype).at[index].set(result) for result in results)

            return run

        memory, frame, own_k, own_v = jax.lax.switch(branch, [run_with(capacity) for capacity in capacities], x)
        if self.multiscale:
            hidden, moves, recent_entry = self._dilated_push_ms(hidden, memory, frame, is_camera_frame, flags, held, counter, head, rho, long_term_head, trailing)
            rows = jnp.concatenate([jnp.where(is_camera_frame, jnp.arange(batch), batch)] + [jnp.where(enters, jnp.arange(batch), batch) for enters, _, _ in moves])
            places = jnp.concatenate([recent_entry] + [entry for _, entry, _ in moves])
            layers = jnp.arange(self.num_layers)[None, :]
            moved_k = [k_entries[jnp.arange(batch), :, source] for _, _, source in moves]
            moved_v = [v_entries[jnp.arange(batch), :, source] for _, _, source in moves]
            k_entries = k_entries.at[rows[:, None], layers, places[:, None]].set(jnp.concatenate([own_k] + moved_k).astype(k_entries.dtype), mode="drop")
            v_entries = v_entries.at[rows[:, None], layers, places[:, None]].set(jnp.concatenate([own_v] + moved_v).astype(v_entries.dtype), mode="drop")
            return hidden[:, split + self.memory_length : self._last(hidden)].astype(frame.dtype), hidden, (k_entries, v_entries)
        hidden, kept, recent_entry, completes = self._dilated_push(hidden, memory, frame, is_camera_frame, flags, held, counter, head, rho, long_term_head, acc, trailing)
        # Without the mean, the group reuses the keys and values of the leaving entry
        if acc is None:
            kept_k, kept_v = k_entries[jnp.arange(batch), :, recent_entry], v_entries[jnp.arange(batch), :, recent_entry]
        else:
            kept_k, kept_v = self._kv_of(parameters, kept)
        rows = jnp.concatenate((jnp.where(is_camera_frame, jnp.arange(batch), batch), jnp.where(completes, jnp.arange(batch), batch)))
        places = jnp.concatenate((recent_entry, long_term_head))
        layers = jnp.arange(self.num_layers)[None, :]
        k_entries = k_entries.at[rows[:, None], layers, places[:, None]].set(jnp.concatenate((own_k, kept_k)).astype(k_entries.dtype), mode="drop")
        v_entries = v_entries.at[rows[:, None], layers, places[:, None]].set(jnp.concatenate((own_v, kept_v)).astype(v_entries.dtype), mode="drop")
        return hidden[:, split + self.memory_length : self._last(hidden)].astype(frame.dtype), hidden, (k_entries, v_entries)

    def _group_means(self, timeline, acc, first):
        """Return the mean of the group of R entries that ends at each timeline position."""
        positions = timeline.shape[1]
        total = timeline
        for shift in range(1, self.long_term_stride):
            total = total + jnp.pad(timeline, ((0, 0), (shift, 0), (0, 0)))[:, :positions]
        return (total + jnp.where(first[:, :, None], acc[:, None, :], 0.0)) / self.long_term_stride

    def _block_ranked(self, p, h, keys, relative, rank, mask):
        """Run _block over explicit keys [B, J, D] with the position rank [B, N, J] of each key."""
        batch, steps, _ = h.shape
        normalized = layer_norm(p, "attention_norm", h)
        keys_input = layer_norm(p, "attention_norm", keys)
        q = linear(p, "q_proj", normalized).reshape(batch, steps, self.num_heads, self.head_dim)
        k = linear(p, "k_proj", keys_input).reshape(batch, -1, self.num_heads, self.head_dim)
        v = linear(p, "v_proj", keys_input).reshape(batch, -1, self.num_heads, self.head_dim)
        r = linear(p, "r_proj", relative).reshape(-1, self.num_heads, self.head_dim)
        content = jnp.einsum("bthd,bjhd->bhtj", q + p["content_bias"], k)
        by_rank = jnp.einsum("bthd,khd->bhtk", q + p["position_bias"], r)
        position = jnp.take_along_axis(by_rank, jnp.broadcast_to(rank[:, None], (batch, self.num_heads) + rank.shape[1:]), axis=3)
        scores = jnp.where(mask[:, None], (content + position) * self.head_dim**-0.5, MASKED_SCORE)
        probabilities = jax.nn.softmax(scores, axis=-1)
        attended = jnp.einsum("bhtj,bjhd->bthd", probabilities, v).reshape(batch, steps, self.d_model)
        h = self._residual(p, "attention_gate", h, linear(p, "out_proj", attended))
        feedforward = jax.nn.gelu(linear(p, "ffn_in", layer_norm(p, "ffn_norm", h)), approximate=False)
        return self._residual(p, "ffn_gate", h, linear(p, "ffn_out", feedforward))

    def _sequence_dilated(self, parameters, x, dones, hidden):
        """Run sequence for the memory with long-term entries in one pass over the new entries.
        The timeline is the K recent entries of the state, then the N new entries."""
        if self.multiscale:
            return self._sequence_dilated_ms(parameters, x, dones, hidden)
        steps, batch = x.shape[:2]
        layers, entries, width = self.num_layers, self.memory_length, self.d_model
        long_term_length, recent_length, stride = self.long_term_length, self.recent_length, self.long_term_stride
        mean = self.long_term_pool == "mean"
        hidden = self.logical(hidden)
        split = layers * entries * width
        cache = jax.lax.stop_gradient(hidden[:, :split].reshape(batch, layers, entries, width))
        flags = hidden[:, split : split + entries] > 0.5
        start = split + entries
        held = hidden[:, start : start + self.memory_dim]
        counter = jnp.clip(jnp.round(hidden[:, start + self.memory_dim]), 0, self.frame_stride)
        rho0 = jnp.clip(jnp.round(hidden[:, start + self.memory_dim + 1]), 0, stride - 1).astype(jnp.int32)
        acc0 = jax.lax.stop_gradient(hidden[:, start + self.memory_dim + 2 : start + self.memory_dim + 2 + layers * width].reshape(batch, layers, width)) if mean else None
        long_term_cache, recent_cache = cache[:, :, :long_term_length], cache[:, :, long_term_length:]
        long_term_flags, recent_flags = flags[:, :long_term_length], flags[:, long_term_length:]

        # Camera frames of every row
        done = dones
        step = jnp.arange(steps)[:, None]
        resets = jnp.concatenate((-counter.astype(jnp.int32)[None], jnp.where(done[:-1], step[1:], -steps - 1)), axis=0)
        origin = jax.lax.cummax(resets, axis=0)
        relative_step = step - origin
        is_camera_frame = (relative_step >= 1) & (relative_step % self.frame_stride == 0)
        frame_count = steps // self.frame_stride + 1
        count = jnp.cumsum(is_camera_frame.astype(jnp.int32), axis=0)
        entry_step = jnp.sort(jnp.where(is_camera_frame, step, steps), axis=0)[:frame_count]
        entry_valid = entry_step < steps
        entry_index = jnp.minimum(entry_step, steps - 1)
        frames = jnp.take_along_axis(x, jnp.broadcast_to(entry_index[:, :, None], (frame_count, batch, x.shape[-1])), axis=0)
        episode = jnp.cumsum(done.astype(jnp.int32), axis=0) - done.astype(jnp.int32)
        entry_episode = jnp.take_along_axis(episode, entry_index, axis=0).T

        # Ordinal of every timeline entry. d0 counts the entries that left the recent entries so far
        full = recent_flags[:, 0]
        d0 = jnp.where(full, rho0, jnp.sum(recent_flags, axis=1).astype(jnp.int32) - recent_length)
        j = jnp.arange(frame_count)[None, :]
        changes = entry_episode != jnp.concatenate((jnp.zeros((batch, 1), dtype=entry_episode.dtype), entry_episode[:, :-1]), axis=1)
        first_entry = jax.lax.cummax(jnp.where(changes, j, -1), axis=1)
        iota_segment = jnp.where(entry_episode == 0, d0[:, None] + 1 + recent_length + j, j - first_entry + 1)
        iota = jnp.concatenate((d0[:, None] + 1 + jnp.arange(recent_length)[None, :], iota_segment), axis=1)
        timeline_episode = jnp.concatenate((jnp.zeros((batch, recent_length), dtype=entry_episode.dtype), entry_episode), axis=1)
        timeline_valid = jnp.concatenate((recent_flags, entry_valid.T), axis=1)
        positions = recent_length + frame_count
        iota_long_term = (d0 - rho0)[:, None] - stride * (long_term_length - 1 - jnp.arange(long_term_length))[None, :]

        # Keys of every query: the long-term entries of the state, the timeline, and the group means
        group = stride * jnp.floor_divide(iota_segment - recent_length - 1, stride)
        delta = iota_segment[:, :, None] - iota[:, None, :]
        usable = timeline_valid[:, None, :] & (timeline_episode[:, None, :] == entry_episode[:, :, None])
        recent_key = usable & (delta >= 0) & (delta <= recent_length)
        is_end = timeline_valid & (jnp.remainder(iota, stride) == 0)
        if mean:
            timeline_mask, timeline_rank = recent_key, delta
        else:
            rank = jnp.floor_divide(group[:, :, None] - iota[:, None, :], stride)
            long_term_key = usable & (delta >= recent_length + 1) & is_end[:, None, :] & (rank < long_term_length)
            timeline_mask, timeline_rank = recent_key | long_term_key, jnp.where(recent_key, delta, recent_length + 1 + rank)
        cache_rank = jnp.floor_divide(group[:, :, None] - iota_long_term[:, None, :], stride)
        cache_mask = long_term_flags[:, None, :] & (entry_episode == 0)[:, :, None] & (cache_rank >= 0) & (cache_rank < long_term_length)
        masks, ranks = [cache_mask, timeline_mask], [recent_length + 1 + cache_rank, timeline_rank]
        if mean:
            ends_n = -(-positions // stride)
            end_position = jnp.sort(jnp.where(is_end, jnp.arange(positions)[None, :], positions), axis=1)[:, :ends_n]
            end_valid = end_position < positions
            end_position = jnp.minimum(end_position, positions - 1)
            iota_end = jnp.take_along_axis(iota, end_position, axis=1)
            end_rank = jnp.floor_divide(group[:, :, None] - iota_end[:, None, :], stride)
            masks.append(end_valid[:, None, :] & (jnp.take_along_axis(timeline_episode, end_position, axis=1)[:, None, :] == entry_episode[:, :, None])
                         & (iota_segment[:, :, None] - iota_end[:, None, :] >= recent_length + 1) & (end_rank < long_term_length))
            ranks.append(recent_length + 1 + end_rank)
            first_group = (jnp.arange(positions)[None, :] - stride + 1 < 0) & (timeline_episode == 0)
        mask = jnp.concatenate(masks, axis=2)
        rank = jnp.clip(jnp.concatenate(ranks, axis=2), 0, entries)

        # Attention over the new entries
        relative = self._relative(entries + 1)
        h = jnp.swapaxes(linear(parameters, "embedding", frames), 0, 1)
        layer_inputs, pooled_layers = [], []
        for layer in range(layers):
            layer_inputs.append(h)
            timeline = jnp.concatenate((recent_cache[:, layer], h), axis=1)
            keys = [long_term_cache[:, layer], timeline]
            if mean:
                pooled = self._group_means(timeline, acc0[:, layer], first_group)
                pooled_layers.append(pooled)
                keys.append(jnp.take_along_axis(pooled, end_position[:, :, None], axis=1))
            h = self._block_ranked(self._layer(parameters, layer), h, jnp.concatenate(keys, axis=1), relative, rank, mask)
        readout = jnp.swapaxes(linear(parameters, "down_projection", layer_norm(parameters, "final_norm", h)), 0, 1)
        layer_inputs = jnp.stack(layer_inputs, axis=1)

        # Each time step reads the memory readout of its latest camera frame
        latest = jnp.maximum(count - 1, 0)
        memory = jnp.take_along_axis(readout, jnp.broadcast_to(latest[:, :, None], (steps, batch, self.memory_dim)), axis=0)
        fresh = (count > 0) & (jnp.take_along_axis(entry_step, latest, axis=0) >= origin)
        memory = jnp.where(fresh[:, :, None], memory, jnp.where((origin >= 1)[:, :, None], 0.0, held[None]))

        # State after the sequence, from the entries of the last episode
        timeline_all = jnp.concatenate((recent_cache, layer_inputs), axis=2)
        dones_after = jnp.flip(jnp.cumsum(jnp.flip(done.astype(jnp.int32), 0), axis=0), 0)
        no_done = dones_after[0] == 0
        keep_slot = (jnp.take_along_axis(dones_after, entry_index, axis=0) == 0).T & entry_valid.T
        kept = jnp.concatenate((recent_flags & no_done[:, None], keep_slot), axis=1)
        window = count[-1][:, None] + jnp.arange(recent_length)[None, :]
        next_recent_flags = jnp.take_along_axis(kept, window, axis=1)
        next_recent = jnp.take_along_axis(timeline_all, jnp.broadcast_to(window[:, None, :, None], (batch, layers, recent_length, width)), axis=2)
        next_recent = next_recent * next_recent_flags[:, None, :, None].astype(next_recent.dtype)
        last = count[-1] + recent_length - 1
        has = jnp.take_along_axis(kept, last[:, None], axis=1)[:, 0]
        iota_last = jnp.take_along_axis(iota, last[:, None], axis=1)[:, 0]
        group_next = stride * jnp.floor_divide(iota_last - recent_length, stride)
        target = group_next[:, None] - stride * (long_term_length - 1 - jnp.arange(long_term_length))[None, :]  # position s holds rank C - 1 - s
        target_position = last[:, None] - (iota_last[:, None] - target)
        position_clipped = jnp.clip(target_position, 0, positions - 1)
        from_timeline = has[:, None] & (target_position >= 0) & jnp.take_along_axis(kept, position_clipped, axis=1)
        cache_entry = long_term_length - 1 - jnp.floor_divide((d0 - rho0)[:, None] - target, stride)
        entry_clipped = jnp.clip(cache_entry, 0, long_term_length - 1)
        from_cache = (has & no_done)[:, None] & (target_position < 0) & (cache_entry >= 0) & jnp.take_along_axis(long_term_flags, entry_clipped, axis=1)
        source = jnp.stack(pooled_layers, axis=1) if mean else timeline_all
        next_long_term = jnp.where(from_timeline[:, None, :, None],
                                jnp.take_along_axis(source, jnp.broadcast_to(position_clipped[:, None, :, None], (batch, layers, long_term_length, width)), axis=2),
                                jnp.where(from_cache[:, None, :, None],
                                          jnp.take_along_axis(long_term_cache, jnp.broadcast_to(entry_clipped[:, None, :, None], (batch, layers, long_term_length, width)), axis=2), 0.0))
        next_long_term_flags = from_timeline | from_cache
        next_rho = jnp.where(has & (iota_last >= recent_length), jnp.remainder(iota_last - recent_length, stride), 0)
        alive = (~done[-1]).astype(memory.dtype)
        next_counter = ((relative_step[-1] % self.frame_stride) + 1).astype(memory.dtype) * alive
        parts = [jnp.concatenate((next_long_term, next_recent), axis=2).reshape(batch, -1), jnp.concatenate((next_long_term_flags, next_recent_flags), axis=1).astype(memory.dtype),
                 memory[-1] * alive[:, None], next_counter[:, None], next_rho[:, None].astype(memory.dtype)]
        if mean:
            # Sum the members of the incomplete group that left the recent entries
            members = kept & has[:, None] & (iota > group_next[:, None]) & (iota <= (iota_last - recent_length)[:, None])
            next_acc = jnp.einsum("bp,blpd->bld", members.astype(timeline_all.dtype), timeline_all)
            carried = has & no_done & full & (group_next == d0 - rho0)
            parts.append((next_acc + jnp.where(carried[:, None, None], acc0, 0.0)).reshape(batch, -1))
        return memory, jnp.concatenate(parts, axis=-1)


    def _sequence_dilated_ms(self, parameters, x, dones, hidden):
        """Run _sequence_dilated for several long-term groups."""
        steps, batch = x.shape[:2]
        layers, entries, width = self.num_layers, self.memory_length, self.d_model
        recent_length, long_term_length = self.recent_length, self.long_term_length
        groups, ratios, offsets = self.long_term_groups, self.long_term_ratios, self.long_term_offsets
        count_groups = len(groups)
        hidden = self.logical(hidden)
        split = layers * entries * width
        cache = jax.lax.stop_gradient(hidden[:, :split].reshape(batch, layers, entries, width))
        flags = hidden[:, split : split + entries] > 0.5
        start = split + entries
        held = hidden[:, start : start + self.memory_dim]
        counter = jnp.clip(jnp.round(hidden[:, start + self.memory_dim]), 0, self.frame_stride)
        rho0 = [jnp.clip(jnp.round(hidden[:, start + self.memory_dim + 1 + g]), 0, ratios[g] - 1).astype(jnp.int32) for g in range(count_groups)]
        group_cache = [cache[:, :, offsets[g] : offsets[g] + groups[g][0]] for g in range(count_groups)]
        group_flags = [flags[:, offsets[g] : offsets[g] + groups[g][0]] for g in range(count_groups)]
        recent_cache, recent_flags = cache[:, :, long_term_length:], flags[:, long_term_length:]

        # Camera frames of every row
        done = dones
        step = jnp.arange(steps)[:, None]
        resets = jnp.concatenate((-counter.astype(jnp.int32)[None], jnp.where(done[:-1], step[1:], -steps - 1)), axis=0)
        origin = jax.lax.cummax(resets, axis=0)
        relative_step = step - origin
        is_camera_frame = (relative_step >= 1) & (relative_step % self.frame_stride == 0)
        frame_count = steps // self.frame_stride + 1
        count = jnp.cumsum(is_camera_frame.astype(jnp.int32), axis=0)
        entry_step = jnp.sort(jnp.where(is_camera_frame, step, steps), axis=0)[:frame_count]
        entry_valid = entry_step < steps
        entry_index = jnp.minimum(entry_step, steps - 1)
        frames = jnp.take_along_axis(x, jnp.broadcast_to(entry_index[:, :, None], (frame_count, batch, x.shape[-1])), axis=0)
        episode = jnp.cumsum(done.astype(jnp.int32), axis=0) - done.astype(jnp.int32)
        entry_episode = jnp.take_along_axis(episode, entry_index, axis=0).T

        # Ordinal of every timeline entry. d0 counts the entries that left the recent entries so far
        entry_count = jnp.sum(group_flags[-1], axis=1).astype(jnp.int32)
        for g in reversed(range(count_groups - 1)):
            arrivals = ratios[g + 1] * entry_count + rho0[g + 1]
            entry_count = jnp.where(group_flags[g][:, 0], groups[g][0] + arrivals, jnp.sum(group_flags[g], axis=1).astype(jnp.int32))
        d0 = jnp.where(recent_flags[:, 0], ratios[0] * entry_count + rho0[0], jnp.sum(recent_flags, axis=1).astype(jnp.int32) - recent_length)
        j = jnp.arange(frame_count)[None, :]
        changes = entry_episode != jnp.concatenate((jnp.zeros((batch, 1), dtype=entry_episode.dtype), entry_episode[:, :-1]), axis=1)
        first_entry = jax.lax.cummax(jnp.where(changes, j, -1), axis=1)
        iota_segment = jnp.where(entry_episode == 0, d0[:, None] + 1 + recent_length + j, j - first_entry + 1)
        iota = jnp.concatenate((d0[:, None] + 1 + jnp.arange(recent_length)[None, :], iota_segment), axis=1)
        timeline_episode = jnp.concatenate((jnp.zeros((batch, recent_length), dtype=entry_episode.dtype), entry_episode), axis=1)
        timeline_valid = jnp.concatenate((recent_flags, entry_valid.T), axis=1)
        positions = recent_length + frame_count

        def newest_members(departed):
            out, newest = [], groups[0][1] * jnp.floor_divide(departed, groups[0][1])
            for g in range(count_groups):
                if g:
                    newest = groups[g][1] * jnp.floor_divide(out[-1] - groups[g - 1][1] * groups[g - 1][0], groups[g][1])
                out.append(newest)
            return out

        newest_state = newest_members(d0)
        newest_query = newest_members(iota_segment - recent_length - 1)
        bases = [recent_length + 1 + sum(count for count, _ in groups[:g]) for g in range(count_groups)]

        # Keys of every query: the long-term groups, the farthest first, then the timeline
        delta = iota_segment[:, :, None] - iota[:, None, :]
        usable = timeline_valid[:, None, :] & (timeline_episode[:, None, :] == entry_episode[:, :, None])
        timeline_mask = usable & (delta >= 0) & (delta <= recent_length)
        timeline_rank = delta
        for g, (count_g, stride_g) in enumerate(groups):
            gap = newest_query[g][:, :, None] - iota[:, None, :]
            key = usable & (jnp.remainder(iota, stride_g) == 0)[:, None, :] & (gap >= 0) & (jnp.floor_divide(gap, stride_g) < count_g)
            timeline_mask = timeline_mask | key
            timeline_rank = jnp.where(key, bases[g] + jnp.floor_divide(gap, stride_g), timeline_rank)
        masks, ranks = [], []
        for h in reversed(range(count_groups)):
            count_h, stride_h = groups[h]
            ordinal = newest_state[h][:, None] - stride_h * (count_h - 1 - jnp.arange(count_h))[None, :]
            mask_h = jnp.zeros((batch, frame_count, count_h), dtype=bool)
            rank_h = jnp.zeros((batch, frame_count, count_h), dtype=jnp.int32)
            for g in range(h, count_groups):
                count_g, stride_g = groups[g]
                gap = newest_query[g][:, :, None] - ordinal[:, None, :]
                key = (jnp.remainder(ordinal, stride_g) == 0)[:, None, :] & (gap >= 0) & (jnp.floor_divide(gap, stride_g) < count_g)
                mask_h = mask_h | key
                rank_h = jnp.where(key, bases[g] + jnp.floor_divide(gap, stride_g), rank_h)
            masks.append(mask_h & group_flags[h][:, None, :] & (entry_episode == 0)[:, :, None])
            ranks.append(rank_h)
        mask = jnp.concatenate(masks + [timeline_mask], axis=2)
        rank = jnp.clip(jnp.concatenate(ranks + [timeline_rank], axis=2), 0, entries)

        # Attention over the new entries
        relative = self._relative(entries + 1)
        h = jnp.swapaxes(linear(parameters, "embedding", frames), 0, 1)
        layer_inputs = []
        for layer in range(layers):
            layer_inputs.append(h)
            keys = [group_cache[g][:, layer] for g in reversed(range(count_groups))] + [jnp.concatenate((recent_cache[:, layer], h), axis=1)]
            h = self._block_ranked(self._layer(parameters, layer), h, jnp.concatenate(keys, axis=1), relative, rank, mask)
        readout = jnp.swapaxes(linear(parameters, "down_projection", layer_norm(parameters, "final_norm", h)), 0, 1)
        layer_inputs = jnp.stack(layer_inputs, axis=1)

        # Each time step reads the memory readout of its latest camera frame
        latest = jnp.maximum(count - 1, 0)
        memory = jnp.take_along_axis(readout, jnp.broadcast_to(latest[:, :, None], (steps, batch, self.memory_dim)), axis=0)
        fresh = (count > 0) & (jnp.take_along_axis(entry_step, latest, axis=0) >= origin)
        memory = jnp.where(fresh[:, :, None], memory, jnp.where((origin >= 1)[:, :, None], 0.0, held[None]))

        # State after the sequence, from the entries of the last episode
        timeline_all = jnp.concatenate((recent_cache, layer_inputs), axis=2)
        dones_after = jnp.flip(jnp.cumsum(jnp.flip(done.astype(jnp.int32), 0), axis=0), 0)
        no_done = dones_after[0] == 0
        keep_slot = (jnp.take_along_axis(dones_after, entry_index, axis=0) == 0).T & entry_valid.T
        kept = jnp.concatenate((recent_flags & no_done[:, None], keep_slot), axis=1)
        window = count[-1][:, None] + jnp.arange(recent_length)[None, :]
        next_recent_flags = jnp.take_along_axis(kept, window, axis=1)
        next_recent = jnp.take_along_axis(timeline_all, jnp.broadcast_to(window[:, None, :, None], (batch, layers, recent_length, width)), axis=2)
        next_recent = next_recent * next_recent_flags[:, None, :, None].astype(next_recent.dtype)
        last = count[-1] + recent_length - 1
        has = jnp.take_along_axis(kept, last[:, None], axis=1)[:, 0]
        iota_last = jnp.take_along_axis(iota, last[:, None], axis=1)[:, 0]
        newest_end = newest_members(iota_last - recent_length)
        next_blocks, next_block_flags = {}, {}
        for g, (count_g, stride_g) in enumerate(groups):
            target = newest_end[g][:, None] - stride_g * (count_g - 1 - jnp.arange(count_g))[None, :]
            target_position = last[:, None] - (iota_last[:, None] - target)
            position_clipped = jnp.clip(target_position, 0, positions - 1)
            flag = has[:, None] & (target_position >= 0) & jnp.take_along_axis(kept, position_clipped, axis=1)
            vector = jnp.where(flag[:, None, :, None], jnp.take_along_axis(
                timeline_all, jnp.broadcast_to(position_clipped[:, None, :, None], (batch, layers, count_g, width)), axis=2), 0.0)
            for h_index in range(g + 1):
                count_h, stride_h = groups[h_index]
                gap = newest_state[h_index][:, None] - target
                entry_h = count_h - 1 - jnp.floor_divide(gap, stride_h)
                entry_clipped = jnp.clip(entry_h, 0, count_h - 1)
                from_cache = ((has & no_done)[:, None] & (target_position < 0) & (gap >= 0) & (jnp.remainder(gap, stride_h) == 0) & (entry_h >= 0)
                              & jnp.take_along_axis(group_flags[h_index], entry_clipped, axis=1) & ~flag)
                vector = jnp.where(from_cache[:, None, :, None], jnp.take_along_axis(
                    group_cache[h_index], jnp.broadcast_to(entry_clipped[:, None, :, None], (batch, layers, count_g, width)), axis=2), vector)
                flag = flag | from_cache
            next_blocks[g], next_block_flags[g] = vector, flag
        next_rho, arrivals, started = [], iota_last - recent_length, has & (iota_last >= recent_length)
        for g, (count_g, _) in enumerate(groups):
            next_rho.append(jnp.where(started, jnp.remainder(arrivals, ratios[g]), 0))
            arrivals = jnp.floor_divide(arrivals, ratios[g]) - count_g
            started = started & next_block_flags[g][:, 0]
        alive = (~done[-1]).astype(memory.dtype)
        next_counter = ((relative_step[-1] % self.frame_stride) + 1).astype(memory.dtype) * alive
        order = list(reversed(range(count_groups)))
        parts = [jnp.concatenate([next_blocks[g] for g in order] + [next_recent], axis=2).reshape(batch, -1),
                 jnp.concatenate([next_block_flags[g] for g in order] + [next_recent_flags], axis=1).astype(memory.dtype),
                 memory[-1] * alive[:, None], next_counter[:, None], jnp.stack(next_rho, axis=1).astype(memory.dtype)]
        return memory, jnp.concatenate(parts, axis=-1)
