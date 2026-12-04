import jax
import jax.numpy as jnp

from forget_me_not.algorithms.modules.memory_backbones.deltanet import NORMALIZE_EPS, RMS_NORM_EPS, DeltaNetModule
from forget_me_not.algorithms.ppo.jax_memory import JaxMemoryBackbone, backbone_scan, linear, register_backbone


def rms_norm(parameters, name, inputs, epsilon=RMS_NORM_EPS):
    return inputs * jax.lax.rsqrt(jnp.mean(jnp.square(inputs), axis=-1, keepdims=True) + epsilon) * parameters[name + ".weight"]


def l2_normalize(inputs, epsilon=NORMALIZE_EPS):
    return inputs / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(inputs), axis=-1, keepdims=True)), epsilon)


DELTANET_CHUNKWISE = "HOLOSOMA_DELTANET_CHUNKWISE"  # chunk length, 0 = step-by-step scan


def chunkwise_delta_rule(state, k, q, v, beta, dones, chunk):
    """Return the final state and the reads o [T, B, H, dh] of the delta rule, chunk by chunk."""
    steps = k.shape[0]
    n = steps // chunk
    def heads(a):
        return jnp.moveaxis(a.reshape((n, chunk) + a.shape[1:]), 1, 3)

    kc, qc, vc = heads(k), heads(q), heads(v)
    bc = jnp.moveaxis(beta.reshape((n, chunk) + beta.shape[1:]), 1, 3)
    dc = jnp.moveaxis(dones.reshape((n, chunk) + dones.shape[1:]), 1, 2).astype(jnp.int32)
    strict = jnp.tril(jnp.ones((chunk, chunk), dtype=k.dtype), -1)
    inclusive = jnp.tril(jnp.ones((chunk, chunk), dtype=k.dtype))
    eye = jnp.eye(chunk, dtype=k.dtype)

    @jax.checkpoint
    def body(s0, inputs):
        kt, qt, vt, bt, dt = inputs  # [B, H, C, d] x 3, [B, H, C], [B, C]
        episode = jnp.cumsum(dt, axis=-1) - dt  # [B, C], dones before each step
        same = (episode[:, :, None] == episode[:, None, :]).astype(kt.dtype)[:, None]
        first = (episode == 0).astype(kt.dtype)[:, None, :, None]  # [B, 1, C, 1], steps that read s0
        s0_t = jnp.swapaxes(s0, -1, -2)
        lower = eye + bt[..., :, None] * (jnp.matmul(kt, jnp.swapaxes(kt, -1, -2)) * strict * same)
        rhs = bt[..., None] * (vt - first * jnp.matmul(kt, s0_t))
        u = jax.lax.linalg.triangular_solve(lower, rhs, left_side=True, lower=True, unit_diagonal=True)
        o = first * jnp.matmul(qt, s0_t) + jnp.matmul(jnp.matmul(qt, jnp.swapaxes(kt, -1, -2)) * inclusive * same, u)
        last = episode[:, -1]
        weight = (episode == last[:, None]).astype(kt.dtype)[:, None, :, None]  # [B, 1, C, 1], last episode's writes
        keep_last = (1 - dt[:, -1]).astype(kt.dtype)[:, None, None, None]
        s1 = ((last == 0).astype(kt.dtype)[:, None, None, None] * s0 + jnp.matmul(jnp.swapaxes(u * weight, -1, -2), kt)) * keep_last
        return s1, o

    state, oc = jax.lax.scan(body, state, (kc, qc, vc, bc, dc))
    o = jnp.moveaxis(oc, 3, 1).reshape((steps,) + oc.shape[1:3] + oc.shape[4:])
    return state, o


def delta_rule(state, k, q, v, beta):
    """Apply one delta rule step to state [B, H, dh, dh] and return it with the read [B, H, dh]."""
    read = jnp.squeeze(jnp.matmul(state, k[..., None]), -1)
    state = state + beta[..., None, None] * (v - read)[..., None] * k[..., None, :]  # S (I - beta k k^T) + beta v k^T
    return state, jnp.squeeze(jnp.matmul(state, q[..., None]), -1)


@register_backbone(DeltaNetModule)
class JaxDeltaNetBackbone(JaxMemoryBackbone):
    def __init__(self, module, options):
        super().__init__(module, options)
        self.num_heads = module.num_heads
        self.head_dim = module.head_dim
        self.layer_state_size = module.layer_state_size
        self.block_names = [f"deltanet_layers.{index}" for index in range(len(module.deltanet_layers))]
        self.beta_scale = float(module.deltanet_layers[0].beta_scale) if len(module.deltanet_layers) else 1.0

    def unpack_state(self, state):
        return [
            state[:, index * self.layer_state_size : (index + 1) * self.layer_state_size].reshape(-1, self.num_heads, self.head_dim, self.head_dim)
            for index in range(len(self.block_names))
        ]

    def pack_state(self, states):
        return jnp.concatenate([state.reshape(state.shape[0], -1) for state in states], axis=-1)

    def _projections(self, parameters, name, h):
        """Return unit k and q [..., H, dh], v [..., H, dh] and beta [..., H] from h [..., d]."""
        normalized = rms_norm(parameters, name + ".attention_norm", h)
        heads = normalized.shape[:-1] + (self.num_heads, self.head_dim)
        k = l2_normalize(jax.nn.silu(linear(parameters, name + ".k_proj", normalized)).reshape(heads))
        q = l2_normalize(jax.nn.silu(linear(parameters, name + ".q_proj", normalized)).reshape(heads))
        v = linear(parameters, name + ".v_proj", normalized).reshape(heads)
        beta = jax.nn.sigmoid(linear(parameters, name + ".beta_proj", normalized))
        return k, q, v, (beta if self.beta_scale == 1.0 else self.beta_scale * beta)

    def _readout(self, parameters, name, h, o):
        h = h + linear(parameters, name + ".out_proj", rms_norm(parameters, name + ".output_norm", o.reshape(*o.shape[:-2], -1)))
        normalized = rms_norm(parameters, name + ".feedforward_norm", h)
        gate = jax.nn.silu(linear(parameters, name + ".feedforward_gate", normalized)) * linear(parameters, name + ".feedforward_up", normalized)
        return h + linear(parameters, name + ".feedforward_out", gate)

    def _project_output(self, parameters, h):
        return linear(parameters, "deltanet_down_projection", rms_norm(parameters, "deltanet_final_norm", h))

    def segment_length(self, entries):
        """Return the segment length, rounded up to whole chunks in the chunkwise form."""
        import os

        chunk = int(os.environ.get(DELTANET_CHUNKWISE, "0") or 0)
        return -(-entries // chunk) * chunk if chunk > 1 and entries > chunk else entries

    def step(self, parameters, x, hidden):
        h, next_states = linear(parameters, "deltanet_encoder", x), []
        for name, state in zip(self.block_names, self.unpack_state(hidden)):
            k, q, v, beta = self._projections(parameters, name, h)
            state, o = delta_rule(state, k, q, v, beta)
            h = self._readout(parameters, name, h, o)
            next_states.append(state)
        return self._project_output(parameters, h), self.pack_state(next_states)

    def sequence(self, parameters, x, dones, hidden, valid=None):
        h, next_states = linear(parameters, "deltanet_encoder", x), []
        keep = (~dones)[:, :, None, None, None]

        def scan_step(carry, inputs):
            k_t, q_t, v_t, beta_t, keep_t = inputs
            carry, o_t = delta_rule(carry, k_t, q_t, v_t, beta_t)
            return carry * keep_t, o_t

        import os

        chunk = int(os.environ.get(DELTANET_CHUNKWISE, "0") or 0)
        chunkwise = chunk > 1 and x.shape[0] > chunk and x.shape[0] % chunk == 0
        for name, state in zip(self.block_names, self.unpack_state(hidden)):
            k, q, v, beta = self._projections(parameters, name, h)
            # A padded step writes nothing to the state
            if valid is not None:
                beta = beta * valid[..., None].astype(beta.dtype)
            if chunkwise:
                state, o = chunkwise_delta_rule(state, k, q, v, beta, dones, chunk)
            else:
                state, o = backbone_scan(scan_step, state, (k, q, v, beta, keep), self.options.gru_unroll)
            h = self._readout(parameters, name, h, o)
            next_states.append(state)
        return self._project_output(parameters, h), self.pack_state(next_states)
