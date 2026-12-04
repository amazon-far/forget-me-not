from __future__ import annotations

import importlib
import pkgutil

import jax
import jax.numpy as jnp

from forget_me_not.algorithms.modules.gru import GRUModule

BACKBONES: dict[type, type] = {}


def load_jax_backbones():
    import forget_me_not.algorithms.ppo.jax_memory_backbones as backbones

    for info in pkgutil.iter_modules(backbones.__path__):
        importlib.import_module(f"{backbones.__name__}.{info.name}")
    return BACKBONES


def register_backbone(module_class):
    def decorator(backbone_class):
        BACKBONES[module_class] = backbone_class
        return backbone_class

    return decorator


def build_backbone(module, options):
    load_jax_backbones()
    for module_class in type(module).__mro__:
        if module_class in BACKBONES:
            backbone = BACKBONES[module_class](module, options)
            if int(getattr(module, "backbone_frame_stride", 1) or 1) > 1:
                from forget_me_not.algorithms.ppo.jax_backbone_stride import JaxStridedBackbone

                return JaxStridedBackbone(module, options, backbone)
            return backbone
    raise TypeError(f"no JAX memory backbone registered for {type(module).__name__}")


BACKBONE_SCAN_REMAT = "HOLOSOMA_CORE_SCAN_REMAT"


def scan_body(body):
    import os

    return jax.checkpoint(body) if os.environ.get(BACKBONE_SCAN_REMAT) == "1" else body


BACKBONE_BLOCK_REMAT = "HOLOSOMA_CORE_BLOCK_REMAT"


def block_remat(function):
    """Wrap the function in jax.checkpoint when the switch is set. Its arguments must be arrays."""
    import os

    return jax.checkpoint(function) if os.environ.get(BACKBONE_BLOCK_REMAT) == "1" else function


BACKBONE_WORLD_GROUPS = "HOLOSOMA_CORE_WORLD_GROUPS"


def world_groups(sequence, parameters, x, dones, hidden, valid=None):
    import os

    if valid is not None:
        return _world_groups_valid(sequence, parameters, x, dones, hidden, valid)
    groups = int(os.environ.get(BACKBONE_WORLD_GROUPS, "0") or 0)
    worlds = dones.shape[1]
    if groups <= 1 or worlds % groups != 0 or worlds == groups and worlds == 1:
        return sequence(parameters, x, dones, hidden)
    size = worlds // groups
    xs = jnp.moveaxis(x.reshape(x.shape[0], groups, size, *x.shape[2:]), 1, 0)  # [k, T, B / k, E]
    ds = jnp.moveaxis(dones.reshape(dones.shape[0], groups, size), 1, 0)  # [k, T, B / k]
    hs = hidden.reshape(groups, size, *hidden.shape[1:])  # [k, B / k, S]

    @jax.checkpoint
    def one(inputs):
        return sequence(parameters, *inputs)

    memory, state = jax.lax.map(one, (xs, ds, hs))  # [k, T, B / k, M], [k, B / k, S]
    return jnp.moveaxis(memory, 0, 1).reshape(memory.shape[1], worlds, *memory.shape[3:]), state.reshape(worlds, *state.shape[2:])


def _world_groups_valid(sequence, parameters, x, dones, hidden, valid):
    import os

    groups = int(os.environ.get(BACKBONE_WORLD_GROUPS, "0") or 0)
    worlds = dones.shape[1]
    if groups <= 1 or worlds % groups != 0 or worlds == groups and worlds == 1:
        return sequence(parameters, x, dones, hidden, valid=valid)
    size = worlds // groups
    xs = jnp.moveaxis(x.reshape(x.shape[0], groups, size, *x.shape[2:]), 1, 0)
    ds = jnp.moveaxis(dones.reshape(dones.shape[0], groups, size), 1, 0)
    vs = jnp.moveaxis(valid.reshape(valid.shape[0], groups, size), 1, 0)
    hs = hidden.reshape(groups, size, *hidden.shape[1:])

    @jax.checkpoint
    def one(inputs):
        x_g, d_g, h_g, v_g = inputs
        return sequence(parameters, x_g, d_g, h_g, valid=v_g)

    memory, state = jax.lax.map(one, (xs, ds, hs, vs))
    return jnp.moveaxis(memory, 0, 1).reshape(memory.shape[1], worlds, *memory.shape[3:]), state.reshape(worlds, *state.shape[2:])


def hold_invalid(valid_t, new, old):
    return jnp.where(valid_t.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)


def conv_state_at_valid_end(entries, owners, next_episode, valid, length):
    """Return the convolution state [B, length, D] of a Mamba-2 block after the last valid step."""
    count = jnp.sum(valid.astype(jnp.int32), axis=0)
    index = count[None, :] + jnp.arange(length)[:, None]  # [length, B]
    picked = jnp.take_along_axis(entries, index[:, :, None], axis=0)
    owner = jnp.take_along_axis(owners, index, axis=0)
    return jnp.swapaxes(picked * (owner == next_episode[None])[..., None], 0, 1)


BACKBONE_SCAN_CHUNK = "HOLOSOMA_CORE_SCAN_CHUNK"


def backbone_scan(body, carry, xs, unroll):
    import os

    chunk = int(os.environ.get(BACKBONE_SCAN_CHUNK, "0") or 0)
    steps = jax.tree_util.tree_leaves(xs)[0].shape[0]
    if chunk > 1 and steps > chunk and steps % chunk == 0:
        chunked = jax.tree_util.tree_map(lambda a: a.reshape((steps // chunk, chunk) + a.shape[1:]), xs)

        @jax.checkpoint
        def chunk_body(state, inputs):
            return jax.lax.scan(body, state, inputs, unroll=unroll)

        carry, ys = jax.lax.scan(chunk_body, carry, chunked)
        return carry, jax.tree_util.tree_map(lambda a: a.reshape((steps,) + a.shape[2:]), ys)
    return jax.lax.scan(scan_body(body), carry, xs, unroll=unroll)


def linear(parameters, name, inputs, dtype=jnp.float32):
    output = jnp.matmul(inputs.astype(dtype), parameters[name + ".weight"].astype(dtype).T)
    if name + ".bias" in parameters:
        output = output + parameters[name + ".bias"].astype(dtype)
    return output


class JaxMemoryBackbone:
    """Base class of the memory backbones in JAX."""

    def __init__(self, module, options):
        self.options = options
        self.config = module.module_config_dict
        self.state_dim = module.state_dim
        self.memory_dim = module.memory_dim

    def step(self, parameters, x, hidden):
        """Return the memory readout [B, M] and the next state for x [B, E] and hidden [B, S]."""
        raise NotImplementedError

    def reset_state(self, hidden, dones):
        return hidden * (~dones[:, None])

    def rollout_buffer(self, parameters, hidden):
        """Return a buffer that the rollout reuses while the parameters are frozen, or None."""
        return None

    def step_with_buffer(self, parameters, x, hidden, buffer):
        memory, hidden = self.step(parameters, x, hidden)
        return memory, hidden, buffer

    def sequence(self, parameters, x, dones, hidden, valid=None):
        """Map x [T, B, E] and dones [T, B] to the memory readouts [T, B, M] and the last state."""
        if valid is not None:
            return self._sequence_valid(parameters, x, dones, hidden, valid)

        def scan_step(carry, inputs):
            x_t, done_t = inputs
            memory, carry = self.step(parameters, x_t, carry)
            return carry * (~done_t[:, None]), memory

        hidden, memory = jax.lax.scan(scan_step, hidden, (x, dones), unroll=self.options.gru_unroll)
        return memory, hidden

    def _sequence_valid(self, parameters, x, dones, hidden, valid):
        def scan_step(carry, inputs):
            x_t, done_t, valid_t = inputs
            memory, new = self.step(parameters, x_t, carry)
            return hold_invalid(valid_t, new, carry) * (~done_t[:, None]), memory

        hidden, memory = jax.lax.scan(scan_step, hidden, (x, dones, valid), unroll=self.options.gru_unroll)
        return memory, hidden

    def peek(self, parameters, x, hidden, dones=None, buffer=None):
        if dones is not None:
            hidden = self.reset_state(hidden, dones)
        if buffer is not None:
            return self.step_with_buffer(parameters, x, hidden, buffer)[0]
        return self.step(parameters, x, hidden)[0]


@register_backbone(GRUModule)
class JaxGRUBackbone(JaxMemoryBackbone):
    def _gate(self, parameters, projected, hidden):
        input_reset, input_update, input_candidate = jnp.split(projected, 3, axis=-1)
        hidden_reset, hidden_update, hidden_candidate = jnp.split(linear(parameters, "gru_recurrent", hidden), 3, axis=-1)
        reset = jax.nn.sigmoid(input_reset + hidden_reset)
        update = jax.nn.sigmoid(input_update + hidden_update)
        candidate = jnp.tanh(input_candidate + reset * (hidden_candidate + parameters["gru_candidate_bias"]))
        memory = (1 - update) * candidate + update * hidden
        return memory, memory

    @staticmethod
    def _readout(parameters, memory):
        return linear(parameters, "gru_down_projection", memory) if "gru_down_projection.weight" in parameters else memory

    def step(self, parameters, x, hidden):
        memory, hidden = self._gate(parameters, linear(parameters, "memory_input", x), hidden)
        return self._readout(parameters, memory), hidden

    def sequence(self, parameters, x, dones, hidden, valid=None):
        projected = linear(parameters, "memory_input", x)
        if valid is not None:

            def valid_step(carry, inputs):
                projected_t, done_t, valid_t = inputs
                memory, new = self._gate(parameters, projected_t, carry)
                return hold_invalid(valid_t, new, carry) * (~done_t[:, None]), memory

            hidden, memory = jax.lax.scan(valid_step, hidden, (projected, dones, valid), unroll=self.options.gru_unroll)
            return self._readout(parameters, memory), hidden

        def scan_step(carry, inputs):
            projected_t, done_t = inputs
            memory, carry = self._gate(parameters, projected_t, carry)
            return carry * (~done_t[:, None]), memory

        hidden, memory = jax.lax.scan(scan_step, hidden, (projected, dones), unroll=self.options.gru_unroll)
        return self._readout(parameters, memory), hidden
