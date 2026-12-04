import jax
import jax.numpy as jnp

from forget_me_not.algorithms.modules.memory_backbones.lstm import LSTMModule
from forget_me_not.algorithms.ppo.jax_memory import JaxMemoryBackbone, hold_invalid, linear, register_backbone


@register_backbone(LSTMModule)
class JaxLSTMBackbone(JaxMemoryBackbone):
    def _gate(self, parameters, projected, hidden):
        h, c = jnp.split(hidden, 2, axis=-1)
        input_gate, forget_gate, candidate, output_gate = jnp.split(projected + linear(parameters, "lstm_recurrent", h), 4, axis=-1)
        c = jax.nn.sigmoid(forget_gate) * c + jax.nn.sigmoid(input_gate) * jnp.tanh(candidate)
        h = jax.nn.sigmoid(output_gate) * jnp.tanh(c)
        return h, jnp.concatenate((h, c), axis=-1)

    @staticmethod
    def _readout(parameters, memory):
        return linear(parameters, "lstm_down_projection", memory) if "lstm_down_projection.weight" in parameters else memory

    def step(self, parameters, x, hidden):
        memory, hidden = self._gate(parameters, linear(parameters, "lstm_input", x), hidden)
        return self._readout(parameters, memory), hidden

    def sequence(self, parameters, x, dones, hidden, valid=None):
        projected = linear(parameters, "lstm_input", x)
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
