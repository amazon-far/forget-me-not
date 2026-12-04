import os

import jax
import jax.numpy as jnp

from forget_me_not.algorithms.modules.memory_backbones.mamba2_ssd import RMS_EPS, Mamba2SSDModule
from forget_me_not.algorithms.ppo.jax_memory import JaxMemoryBackbone, block_remat, conv_state_at_valid_end, linear, register_backbone, world_groups

SSD_CHUNK = "HOLOSOMA_MAMBA_SSD_CHUNK"  # chunk length, 0 = step-by-step scan
SSD_FUSED = "HOLOSOMA_MAMBA_SSD_FUSED"
SSD_BF16 = "HOLOSOMA_MAMBA_SSD_BF16"


def _bf16():
    return os.environ.get(SSD_BF16) == "1"


def _mm(spec, *arrays):
    if _bf16():
        return jnp.einsum(spec, *(a.astype(jnp.bfloat16) for a in arrays), preferred_element_type=jnp.float32)
    return jnp.einsum(spec, *arrays)


def _linear(parameters, name, inputs):
    if _bf16():
        out = jnp.matmul(inputs.astype(jnp.bfloat16), parameters[name + ".weight"].astype(jnp.bfloat16).T, preferred_element_type=jnp.float32)
        return out + parameters[name + ".bias"] if name + ".bias" in parameters else out
    return linear(parameters, name, inputs)


def layer_norm(parameters, name, inputs, epsilon):
    mean = jnp.mean(inputs, axis=-1, keepdims=True)
    variance = jnp.mean(jnp.square(inputs - mean), axis=-1, keepdims=True)
    return (inputs - mean) * jax.lax.rsqrt(variance + epsilon) * parameters[name + ".weight"] + parameters[name + ".bias"]


def ssd_chunks(state, x, dt, a, b, c, dones, chunk):
    """Return the final state and y [T, B, H, P] by the chunked SSD form of Mamba-2.
    state: [B, H, P, N], x: [T, B, H, P], dt: [T, B, H] after softplus, a: [H] < 0, b, c: [T, B, N]
    """
    steps = x.shape[0]
    n = steps // chunk

    def chunks(arr):
        return arr.reshape((n, chunk) + arr.shape[1:])

    lower = jnp.tril(jnp.ones((chunk, chunk), dtype=bool))

    @jax.checkpoint
    def body(s0, inputs):
        xc, dtc, bc, cc, dc = inputs
        dc = dc.astype(jnp.int32)
        episode = jnp.cumsum(dc, axis=0) - dc  # [C, B], dones before each step
        log_decay = jnp.cumsum(dtc * a, axis=0)
        # L[b, h, t, s] = exp(log_decay[t] - log_decay[s]) for s <= t of the same episode, else 0
        diff = log_decay.transpose(1, 2, 0)[..., :, None] - log_decay.transpose(1, 2, 0)[..., None, :]
        same = (episode.T[:, :, None] == episode.T[:, None, :])[:, None]
        mask = lower[None, None] & same
        decay = jnp.where(mask, jnp.exp(jnp.where(mask, diff, 0.0)), 0.0)
        scores = _mm("tbn,sbn->bts", cc, bc)[:, None] * decay
        xdt = xc * dtc[..., None]
        y = _mm("bhts,sbhp->tbhp", scores, xdt)
        # The first episode of the chunk also reads the incoming state
        first = (episode == 0)[..., None, None]
        y = y + first * jnp.exp(log_decay)[..., None] * _mm("bhpn,tbn->tbhp", s0, cc)
        # Next state: the last episode's writes decayed to the chunk end, plus s0 if no done came
        last = episode[-1]
        to_end = jnp.exp(log_decay[-1][None] - log_decay)
        weight = to_end * (episode == last[None])[..., None]
        s1 = _mm("tbh,tbhp,tbn->bhpn", weight, xdt, bc)
        s1 = s1 + ((last == 0)[:, None, None, None] * jnp.exp(log_decay[-1])[..., None, None]) * s0
        s1 = s1 * (1 - dc[-1]).astype(s1.dtype)[:, None, None, None]
        return s1, y

    state, y = jax.lax.scan(body, state, (chunks(x), chunks(dt), chunks(b), chunks(c), chunks(dones)))
    return state, y.reshape((steps,) + y.shape[2:])


@register_backbone(Mamba2SSDModule)
class JaxMamba2SSDBackbone(JaxMemoryBackbone):
    def __init__(self, module, options):
        super().__init__(module, options)
        self.inner_dim, self.head_dim, self.num_heads = module.inner_dim, module.head_dim, module.num_heads
        self.ssm_state_dim, self.conv_dim, self.conv_state_len = module.ssm_state_dim, module.conv_dim, module.conv_state_len
        self.ssm_shape, self.ssm_size, self.conv_size = module.ssm_shape, module.ssm_size, module.conv_size
        self.block_names = [f"mamba_layers.{index}" for index in range(len(module.mamba_layers))]

    def unpack_state(self, state):
        states, offset = [], 0
        for _ in self.block_names:
            ssm = state[:, offset:offset + self.ssm_size].reshape(state.shape[0], *self.ssm_shape)
            offset += self.ssm_size
            conv = state[:, offset:offset + self.conv_size].reshape(state.shape[0], self.conv_state_len, self.conv_dim)
            offset += self.conv_size
            states.append((ssm, conv))
        return states

    def pack_state(self, states):
        return jnp.concatenate([part.reshape(part.shape[0], -1) for ssm, conv in states for part in (ssm, conv)], axis=-1)

    def _split(self, projected):
        inner, n = self.inner_dim, self.ssm_state_dim
        return jnp.split(projected, (inner, 2 * inner + 2 * n), axis=-1)  # z, xBC, dt

    def _gated_out(self, parameters, name, y, z):
        gated = y * jax.nn.silu(z)
        gated = gated * jax.lax.rsqrt(jnp.mean(jnp.square(gated), axis=-1, keepdims=True) + RMS_EPS) * parameters[name + ".gate_norm_weight"]
        return _linear(parameters, name + ".out_proj", gated)

    def _encode_input(self, parameters, x):
        return jax.nn.elu(layer_norm(parameters, "mamba_encoder_norm", linear(parameters, "mamba_encoder", x), 1e-5))

    def _project_output(self, parameters, h):
        return linear(parameters, "mamba_down_projection", jax.nn.elu(layer_norm(parameters, "mamba_out_norm", h, 1e-5)))

    def _block_step(self, parameters, name, h, ssm, conv):
        z, xbc, dt = self._split(_linear(parameters, name + ".in_proj", layer_norm(parameters, name + ".norm", h, 1e-5)))
        kernel = parameters[name + ".conv_kernel"]
        if self.conv_state_len > 0:
            conv_input = jnp.concatenate((conv, xbc[:, None]), axis=1)
            conv = conv_input[:, 1:]
        else:
            conv_input = xbc[:, None]
        xbc = jax.nn.silu(jnp.sum(conv_input * kernel, axis=1) + parameters[name + ".conv_bias"])
        x, b, c = jnp.split(xbc, (self.inner_dim, self.inner_dim + self.ssm_state_dim), axis=-1)
        x = x.reshape(x.shape[0], self.num_heads, self.head_dim)
        dt = jax.nn.softplus(dt + parameters[name + ".dt_bias"])
        decay = jnp.exp(dt * -jnp.exp(parameters[name + ".A_log"]))
        ssm = decay[..., None, None] * ssm + (dt[..., None] * x)[..., None] * b[:, None, None, :]
        read = jnp.sum(ssm * c[:, None, None, :], axis=-1) if os.environ.get(SSD_FUSED) == "1" else jnp.einsum("bhpn,bn->bhp", ssm, c)
        y = read + parameters[name + ".D"][:, None] * x
        return h + self._gated_out(parameters, name, y.reshape(y.shape[0], -1), z), ssm, conv

    def step(self, parameters, x, hidden):
        h, next_states = self._encode_input(parameters, x), []
        for name, (ssm, conv) in zip(self.block_names, self.unpack_state(hidden)):
            h, ssm, conv = self._block_step(parameters, name, h, ssm, conv)
            next_states.append((ssm, conv))
        return self._project_output(parameters, h), self.pack_state(next_states)

    def _block_sequence(self, parameters, name, h, ssm, conv, dones, episode, next_episode, chunk, valid=None):
        steps = h.shape[0]
        z, xbc, dt = self._split(_linear(parameters, name + ".in_proj", layer_norm(parameters, name + ".norm", h, 1e-5)))
        kernel, length = parameters[name + ".conv_kernel"], self.conv_state_len
        # Causal convolution that reads only inputs of the same episode
        if length > 0:
            conv_inputs = jnp.concatenate((jnp.swapaxes(conv, 0, 1), xbc), axis=0)
            owners = jnp.concatenate((jnp.zeros((length,) + episode.shape[1:], dtype=episode.dtype), episode), axis=0)
            convolved = 0.0
            for k in range(length + 1):
                convolved = convolved + conv_inputs[k : k + steps] * (owners[k : k + steps] == episode)[..., None] * kernel[k]
            if valid is None:
                conv = jnp.swapaxes(conv_inputs[steps:] * (owners[steps:] == next_episode)[..., None], 0, 1)
            else:
                conv = conv_state_at_valid_end(conv_inputs, owners, next_episode, valid, length)
        else:
            convolved = xbc * kernel[0]
        xbc = jax.nn.silu(convolved + parameters[name + ".conv_bias"])
        x, b, c = jnp.split(xbc, (self.inner_dim, self.inner_dim + self.ssm_state_dim), axis=-1)
        x = x.reshape(steps, x.shape[1], self.num_heads, self.head_dim)
        dt = jax.nn.softplus(dt + parameters[name + ".dt_bias"])
        # A padded step gets dt = 0, which keeps the state
        if valid is not None:
            dt = dt * valid[..., None].astype(dt.dtype)
        a = -jnp.exp(parameters[name + ".A_log"])
        if chunk > 1 and steps % chunk == 0:
            ssm, y = ssd_chunks(ssm, x, dt, a, b, c, dones, chunk)
        else:
            keep = (~dones).astype(x.dtype)

            def scan_step(state, inputs):
                x_t, dt_t, b_t, c_t, keep_t = inputs
                state = jnp.exp(dt_t * a)[..., None, None] * state + (dt_t[..., None] * x_t)[..., None] * b_t[:, None, None, :]
                return state * keep_t[:, None, None, None], jnp.einsum("bhpn,bn->bhp", state, c_t)

            ssm, y = jax.lax.scan(scan_step, ssm, (x, dt, b, c, keep), unroll=self.options.gru_unroll)
        y = y + parameters[name + ".D"][:, None] * x
        return h + self._gated_out(parameters, name, y.reshape(steps, y.shape[1], -1), z), ssm, conv

    def sequence(self, parameters, x, dones, hidden, valid=None):
        if valid is not None:
            return world_groups(self._sequence, parameters, x, dones, hidden, valid=valid)
        return world_groups(self._sequence, parameters, x, dones, hidden)

    def segment_length(self, entries):
        """Return the segment length, rounded up to whole chunks when longer than one chunk."""
        chunk = int(os.environ.get(SSD_CHUNK, "64") or 0)
        return -(-entries // chunk) * chunk if chunk > 1 and entries > chunk else entries

    def _sequence(self, parameters, x, dones, hidden, valid=None):
        chunk = int(os.environ.get(SSD_CHUNK, "64") or 0)
        chunk = min(chunk, x.shape[0]) if chunk > 1 else 0
        h = self._encode_input(parameters, x)
        episode = jnp.concatenate((jnp.zeros((1, dones.shape[1]), dtype=jnp.int32), jnp.cumsum(dones[:-1].astype(jnp.int32), axis=0)), axis=0)
        next_episode = episode[-1] + dones[-1].astype(jnp.int32)
        next_states = []
        for name, (ssm, conv) in zip(self.block_names, self.unpack_state(hidden)):
            if valid is None:
                block = block_remat(lambda p, h_, s_, c_, d_, e_, n_, name=name: self._block_sequence(p, name, h_, s_, c_, d_, e_, n_, chunk))
                h, ssm, conv = block(parameters, h, ssm, conv, dones, episode, next_episode)
            else:
                block = block_remat(lambda p, h_, s_, c_, d_, e_, n_, v_, name=name: self._block_sequence(p, name, h_, s_, c_, d_, e_, n_, chunk, v_))
                h, ssm, conv = block(parameters, h, ssm, conv, dones, episode, next_episode, valid)
            next_states.append((ssm, conv))
        return self._project_output(parameters, h), self.pack_state(next_states)
