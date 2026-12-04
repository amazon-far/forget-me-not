import jax
import jax.numpy as jnp

from forget_me_not.algorithms.ppo import speed_switches
from forget_me_not.algorithms.ppo.jax_memory import JaxMemoryBackbone, linear

SPLIT_SCAN_SWITCH = "HOLOSOMA_ODO_SPLIT_SCAN"  # 1 = on, default off


OWN_BACKWARD_SWITCH = "HOLOSOMA_ODO_REPLAY_OWN_BACKWARD"  # 0 = off, default on


def gru_replay_own_backward(unroll, biased):
    """Return a function for the GRU states of all steps [T, rows, G] with its own backward pass.
    It takes weight [3G, G], bias [3G], candidate bias [G], projected [T, rows, 3G], keep and h0.
    """
    def gates(weight, bias, candidate_bias, projected, h):
        input_reset, input_update, input_candidate = jnp.split(projected, 3, axis=-1)
        product = jnp.matmul(h, weight.T)
        hidden_reset, hidden_update, hidden_candidate = jnp.split(product + bias if biased else product, 3, axis=-1)
        reset = jax.nn.sigmoid(input_reset + hidden_reset)
        update = jax.nn.sigmoid(input_update + hidden_update)
        candidate = jnp.tanh(input_candidate + reset * (hidden_candidate + candidate_bias))
        return (1 - update) * candidate + update * h, reset, update, candidate, hidden_candidate

    def states_of(weight, bias, candidate_bias, projected, keep, h0):
        def step(h, inputs):
            projected_t, keep_t = inputs
            h = gates(weight, bias, candidate_bias, projected_t, h)[0]
            return h * keep_t[:, None], h

        return jax.lax.scan(step, h0, (projected, keep), unroll=unroll)[1]

    @jax.custom_vjp
    def replay(weight, bias, candidate_bias, projected, keep, h0):
        return states_of(weight, bias, candidate_bias, projected, keep, h0)

    def forward(weight, bias, candidate_bias, projected, keep, h0):
        states = states_of(weight, bias, candidate_bias, projected, keep, h0)
        return states, (weight, bias, candidate_bias, projected, keep, h0, states)

    def backward(residuals, cotangent):
        weight, bias, candidate_bias, projected, keep, h0, states = residuals
        units = h0.shape[-1]
        before = jnp.concatenate((h0[None], states[:-1] * keep[:-1, :, None]), axis=0)  # [T, rows, G], state read by each step

        def step(carried, inputs):
            cotangent_t, projected_t, before_t, keep_t = inputs
            d_h = cotangent_t + carried * keep_t[:, None]
            _, reset, update, candidate, hidden_candidate = gates(weight, bias, candidate_bias, projected_t, before_t)
            d_candidate = d_h * (1 - update) * (1 - candidate * candidate)
            d_update = d_h * (before_t - candidate) * update * (1 - update)
            d_reset = d_candidate * (hidden_candidate + candidate_bias) * reset * (1 - reset)
            d_hidden_candidate = d_candidate * reset
            carried = d_h * update + jnp.matmul(jnp.concatenate((d_reset, d_update, d_hidden_candidate), axis=-1), weight)
            return carried, jnp.concatenate((d_reset, d_update, d_candidate, d_hidden_candidate), axis=-1)

        d_h0, packed = jax.lax.scan(step, jnp.zeros_like(h0), (cotangent, projected, before, keep), reverse=True, unroll=unroll)
        d_projected = packed[..., : 3 * units]
        d_hidden = jnp.concatenate((packed[..., : 2 * units], packed[..., 3 * units :]), axis=-1)
        d_weight = jnp.matmul(d_hidden.reshape(-1, 3 * units).T, before.reshape(-1, units))
        d_bias = jnp.sum(d_hidden, axis=(0, 1)) if biased else jnp.zeros_like(bias)
        return d_weight, d_bias, jnp.sum(packed[..., 3 * units :], axis=(0, 1)), d_projected, jnp.zeros_like(keep), d_h0

    replay.defvjp(forward, backward)
    return replay


class JaxOdometerCore(JaxMemoryBackbone):
    """Learned odometer: returns [increment | estimate], carries [h | sum or pose | started]."""

    def __init__(self, module, options):
        super().__init__(module, options)
        self.units = int(module.odometer_hidden_dim)
        self.width = int(module.odometer_width)
        self.increment_scale = float(module.odometer_increment_scale)
        self.start = tuple(float(value) for value in module.odometer_start)
        self.integrate = str(getattr(module, "odometer_integrate", "sum"))  # sum, pose, lt_pose
        self.state_width = int(getattr(module, "odometer_state_width", self.width))
        self.increment_width = int(getattr(module, "odometer_increment_width", self.width))
        self.step_bounds = getattr(module, "odometer_step_bounds", None)
        # With mirror_equivariant the state holds [h | h of the mirror]
        self.mirror = bool(getattr(module, "odometer_mirror", False))
        self.gru_units = self.units
        if self.mirror:
            self.units = 2 * self.gru_units
        # The yaw_from_gyro option adds one state column for the last waist term
        self.gyro = getattr(module, "odometer_gyro", None)
        if self.gyro is not None:
            assert self.mirror, "yaw_from_gyro is built on the mirror-equivariant form"
            self.units += 1
        self.kin_base = getattr(module, "odometer_step_base", "learned") == "leg_kin"
        self.txl = None
        if getattr(module, "odometer_core_type", "gru") == "transformer_xl":
            from forget_me_not.algorithms.ppo.jax_memory_backbones.transformer_xl import JaxTransformerXLBackbone

            self.txl = JaxTransformerXLBackbone(module.odo_txl, options)
            self.units = int(module.odometer_core_state)

    def _gate(self, parameters, projected, h):
        input_reset, input_update, input_candidate = jnp.split(projected, 3, axis=-1)
        hidden_reset, hidden_update, hidden_candidate = jnp.split(linear(parameters, "odo_gru_recurrent", h), 3, axis=-1)
        reset = jax.nn.sigmoid(input_reset + hidden_reset)
        update = jax.nn.sigmoid(input_update + hidden_update)
        candidate = jnp.tanh(input_candidate + reset * (hidden_candidate + parameters["odo_gru_candidate_bias"]))
        return (1 - update) * candidate + update * h

    def _project(self, parameters, x):
        """Return the GRU input projection, the mirror stacked as extra rows [..., 2 B, 3 G]."""
        if not self.mirror:
            return linear(parameters, "odo_gru_input", x)
        encoding = x.shape[-1] // 2
        return linear(parameters, "odo_gru_input", jnp.concatenate((x[..., :encoding], x[..., encoding:]), axis=-2))

    def _mirror_advance(self, parameters, projected, hidden, reference=None):
        """Advance one step with the mirror average (f(x) + M f(Mx)) / 2."""
        from forget_me_not.algorithms.modules.memory_backbones.odometer import MIRROR_STEP_SIGNS
        from forget_me_not.algorithms.ppo import odometer as odometer_module

        units, gru, width = self.units, self.gru_units, self.state_width
        h, total, started = hidden[:, :units], hidden[:, units : units + width], hidden[:, units + width : units + width + 1]
        rows = hidden.shape[0]
        both = self._gate(parameters, projected, jnp.concatenate((h[:, :gru], h[:, gru : 2 * gru]), axis=0))
        bound = jnp.asarray(self.step_bounds, dtype=total.dtype)
        steps = jnp.concatenate((started, started), axis=0) * bound * jnp.tanh(self.increment_scale * linear(parameters, "odo_head", both) / bound)
        h_own, h_mirror, own, mirrored = both[:rows], both[rows:], steps[:rows], steps[rows:]
        increment = 0.5 * (own + jnp.asarray(MIRROR_STEP_SIGNS[: own.shape[-1]], dtype=own.dtype) * mirrored)
        if self.integrate == "pose":
            total = odometer_module.pose_step(total, increment)
            return (jnp.concatenate((increment, odometer_module.pose_estimate(total, self.start)), axis=-1),
                    jnp.concatenate((h_own, h_mirror, total, jnp.ones_like(started)), axis=-1))
        if reference is not None:
            increment = jnp.concatenate((increment[:, :3], started * reference[:, :3].astype(increment.dtype)), axis=-1)
        waist = None
        if self.gyro is not None:
            # Yaw step from the gyro: pelvis twist plus the waist term's change, minus bias times dt
            waist = reference[:, 4:5].astype(increment.dtype)
            yaw = reference[:, 3:4].astype(increment.dtype) + waist - h[:, 2 * gru :].astype(increment.dtype)
            if self.gyro["bias_bound"] > 0.0:
                yaw = yaw - self.gyro["dt"] * self._gyro_bias(parameters, both, rows).astype(increment.dtype)
            increment = jnp.concatenate((increment[:, :2], started * yaw, increment[:, 3:]), axis=-1)
        if self.kin_base:
            increment = jnp.concatenate((self._kin_base(increment[:, :2], reference[:, 5:8], started), increment[:, 2:]), axis=-1)
        total = odometer_module.lt_pose_move(total, increment)
        return (jnp.concatenate((increment, odometer_module.lt_pose_estimate(total)), axis=-1),
                jnp.concatenate((h_own, h_mirror, *(() if waist is None else (waist.astype(h_own.dtype),)), total, jnp.ones_like(started)), axis=-1))

    def _kin_base(self, head_xy, kin, started):
        """Return the x, y step: the stance leg's kinematic step plus the head's correction."""
        from forget_me_not.algorithms.modules.memory_backbones.odometer import kin_base_step

        return kin_base_step(head_xy, kin, started, jnp.asarray(self.step_bounds, dtype=head_xy.dtype)[:2], jnp)

    def _gyro_bias(self, parameters, both, rows):
        """Return the bounded yaw-rate bias in rad/s, (b(h) - b(mirrored h)) / 2, [..., rows, 1]."""
        raw = self.gyro["bias_bound"] * jnp.tanh(linear(parameters, "odo_bias_head", both).astype(jnp.float32))
        return 0.5 * (raw[..., :rows, :] - raw[..., rows:, :])

    def _advance(self, parameters, projected, hidden, reference=None):
        """Advance the learned odometer one step. The last argument is the reference's true step."""
        if self.mirror:
            return self._mirror_advance(parameters, projected, hidden, reference)
        units, width = self.units, self.state_width
        h, total, started = hidden[:, :units], hidden[:, units : units + width], hidden[:, units + width : units + width + 1]
        h = self._gate(parameters, projected, h)
        if self.integrate == "lt_pose":
            # Track the pose of the reference in the robot's frame from the steps of both
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            bound = jnp.asarray(self.step_bounds, dtype=total.dtype)
            increment = started * bound * jnp.tanh(self.increment_scale * linear(parameters, "odo_head", h) / bound)
            if reference is not None:
                increment = jnp.concatenate((increment[:, :3], started * reference.astype(increment.dtype)), axis=-1)
            total = odometer_module.lt_pose_move(total, increment)
            state = (h, total, jnp.ones_like(started))
            return jnp.concatenate((increment, odometer_module.lt_pose_estimate(total)), axis=-1), jnp.concatenate(state, axis=-1)
        if self.integrate == "pose":
            # The estimate is the start position seen from the integrated pose
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            bound = jnp.asarray(self.step_bounds, dtype=total.dtype)
            increment = started * bound * jnp.tanh(self.increment_scale * linear(parameters, "odo_head", h) / bound)
            total = odometer_module.pose_step(total, increment)
            estimate = odometer_module.pose_estimate(total, self.start)
            return jnp.concatenate((increment, estimate), axis=-1), jnp.concatenate((h, total, jnp.ones_like(started)), axis=-1)
        increment = started * self.increment_scale * linear(parameters, "odo_head", h)
        total = total + increment
        estimate = total + jnp.asarray(self.start, dtype=total.dtype)
        return jnp.concatenate((increment, estimate), axis=-1), jnp.concatenate((h, total, jnp.ones_like(started)), axis=-1)

    @staticmethod
    def _txl_parameters(parameters):
        return {name[len("odo_txl."):]: value for name, value in parameters.items() if name.startswith("odo_txl.")}

    def _sum(self, raw, total, started):
        increment = started * self.increment_scale * raw
        total = total + increment
        estimate = total + jnp.asarray(self.start, dtype=total.dtype)
        return jnp.concatenate((increment, estimate), axis=-1), total, jnp.ones_like(started)

    def step(self, parameters, x, hidden, reference=None):
        if reference is not None:
            return self._advance(parameters, self._project(parameters, x), hidden, reference)
        if self.txl is not None:
            readout, txl_hidden = self.txl.step(self._txl_parameters(parameters), x, hidden[:, : self.units])
            units, width = self.units, self.width
            output, total, started = self._sum(linear(parameters, "odo_head", jnp.concatenate((readout, x), axis=-1)), hidden[:, units : units + width],
                                               hidden[:, units + width : units + width + 1])
            return output, jnp.concatenate((txl_hidden, total, started), axis=-1)
        return self._advance(parameters, self._project(parameters, x), hidden)

    def reset_state(self, hidden, dones):
        if self.txl is not None:
            units = self.units
            return jnp.concatenate((self.txl.reset_state(hidden[:, :units], dones), hidden[:, units:] * (~dones[:, None])), axis=-1)
        return super().reset_state(hidden, dones)

    def sequence(self, parameters, x, dones, hidden, start=None, reference=None):
        """Replay a segment from the pose start. The last argument is the reference's true step."""
        if reference is not None:
            assert start is None and self.txl is None, "reference_step 'reference' is the GRU odometer's LT pose form (no start pose)"
            if self.split_scan_ready():
                return self._sequence_split(parameters, x, dones, hidden, reference)
            projected = self._project(parameters, x)
            if self._own_backward_pose():
                return self._sequence_own_backward_pose(parameters, projected, dones, hidden, reference.astype(jnp.float32))

            def scan_reference_step(carry, inputs):
                projected_t, done_t, reference_t = inputs
                memory, carry = self._advance(parameters, projected_t, carry, reference_t)
                return carry * (~done_t[:, None]), memory

            hidden, memory = jax.lax.scan(scan_reference_step, hidden, (projected, dones, reference.astype(jnp.float32)), unroll=self.options.gru_unroll)
            return memory, hidden
        if self.txl is not None:
            readout, txl_hidden = self.txl.sequence(self._txl_parameters(parameters), x, dones, hidden[:, : self.units])
            raw = linear(parameters, "odo_head", jnp.concatenate((readout, x), axis=-1))

            def sum_step(carry, inputs):
                raw_t, done_t = inputs
                output, total, started = self._sum(raw_t, *carry)
                keep = (~done_t[:, None]).astype(total.dtype)
                return (total * keep, started * keep), output

            units, width = self.units, self.width
            carry = (hidden[:, units : units + width], hidden[:, units + width : units + width + 1])
            (total, started), memory = jax.lax.scan(sum_step, carry, (raw, dones))
            return memory, jnp.concatenate((txl_hidden, total, started), axis=-1)
        projected = self._project(parameters, x)
        if start is None:
            if reference is None and self._own_backward_pose():
                return self._sequence_own_backward_pose(parameters, projected, dones, hidden)

            def scan_step(carry, inputs):
                projected_t, done_t = inputs
                memory, carry = self._advance(parameters, projected_t, carry)
                return carry * (~done_t[:, None]), memory

            hidden, memory = jax.lax.scan(scan_step, hidden, (projected, dones), unroll=self.options.gru_unroll)
            return memory, hidden

        def scan_start_step(carry, inputs):
            projected_t, done_t, start_t = inputs
            memory, carry = self._advance(parameters, projected_t, self.with_start(carry, start_t))
            return carry * (~done_t[:, None]), memory

        hidden, memory = jax.lax.scan(scan_start_step, hidden, (projected, dones, start.astype(hidden.dtype)), unroll=self.options.gru_unroll)
        return memory, hidden

    def split_scan_ready(self):
        return (speed_switches.on(SPLIT_SCAN_SWITCH) and self.mirror and self.integrate == "lt_pose"
                and self.txl is None)

    def _sequence_split(self, parameters, x, dones, hidden, reference):
        """Replay a segment with the GRU alone in one scan and the head batched over all steps."""
        from forget_me_not.algorithms.modules.memory_backbones.odometer import MIRROR_STEP_SIGNS
        from forget_me_not.algorithms.ppo import odometer as odometer_module

        units, gru, width = self.units, self.gru_units, self.state_width
        steps, rows = dones.shape
        projected = self._project(parameters, x)
        h0 = hidden[:, : 2 * gru]
        total0, started0 = hidden[:, units : units + width], hidden[:, units + width : units + width + 1]
        keep = ~dones[:, :, None]

        def gate_step(h, inputs):
            projected_t, keep_t = inputs
            both = self._gate(parameters, projected_t, jnp.concatenate((h[:, :gru], h[:, gru : 2 * gru]), axis=0))
            return jnp.concatenate((both[:rows], both[rows:]), axis=-1) * keep_t, both

        h_final, boths = jax.lax.scan(gate_step, h0, (projected, keep), unroll=self.options.gru_unroll)
        later = jnp.broadcast_to(keep[:-1].astype(started0.dtype), (steps - 1, rows, 1))
        started = jnp.concatenate((started0[None], later), axis=0)
        bound = jnp.asarray(self.step_bounds, dtype=total0.dtype)
        both_started = jnp.concatenate((started, started), axis=1)
        steps_out = both_started * bound * jnp.tanh(self.increment_scale * linear(parameters, "odo_head", boths) / bound)
        own, mirrored = steps_out[:, :rows], steps_out[:, rows:]
        increment = 0.5 * (own + jnp.asarray(MIRROR_STEP_SIGNS, dtype=own.dtype) * mirrored)
        increment = jnp.concatenate((increment[..., :3], started * reference[..., :3].astype(increment.dtype)), axis=-1)
        waist_final = ()
        if self.gyro is not None:
            # The state holds the waist term before step 0
            waist = reference[..., 4:5].astype(increment.dtype)
            before = jnp.concatenate((hidden[None, :, 2 * gru : units].astype(increment.dtype), waist[:-1]), axis=0)
            yaw = reference[..., 3:4].astype(increment.dtype) + waist - before
            if self.gyro["bias_bound"] > 0.0:
                yaw = yaw - self.gyro["dt"] * self._gyro_bias(parameters, boths, rows).astype(increment.dtype)
            increment = jnp.concatenate((increment[..., :2], started * yaw, increment[..., 3:]), axis=-1)
            waist_final = ((waist[-1] * keep[-1]).astype(h_final.dtype),)
        if self.kin_base:
            increment = jnp.concatenate((self._kin_base(increment[..., :2], reference[..., 5:8], started), increment[..., 2:]), axis=-1)

        def pose_step(total, inputs):
            increment_t, keep_t = inputs
            moved = odometer_module.lt_pose_move(total, increment_t)
            return moved * keep_t, moved

        total_final, totals = jax.lax.scan(pose_step, total0, (increment, keep))
        memory = jnp.concatenate((increment, odometer_module.lt_pose_estimate(totals)), axis=-1)
        started_final = keep[-1].astype(started0.dtype) * jnp.ones_like(started0)
        return memory, jnp.concatenate((h_final, *waist_final, total_final, started_final), axis=-1)

    def _own_backward_pose(self):
        import os

        return (os.environ.get(OWN_BACKWARD_SWITCH, "1") != "0" and self.mirror and self.integrate in ("pose", "lt_pose")
                and self.txl is None
                and getattr(self, "gyro", None) is None and not getattr(self, "kin_base", False))

    def _sequence_own_backward_pose(self, parameters, projected, dones, hidden, reference=None):
        from forget_me_not.algorithms.modules.memory_backbones.odometer import MIRROR_STEP_SIGNS
        from forget_me_not.algorithms.ppo import odometer as odometer_module

        units, gru, width = self.units, self.gru_units, self.state_width
        rows = hidden.shape[0]
        total, started = hidden[:, units : units + width], hidden[:, units + width : units + width + 1]
        keep = (~dones).astype(hidden.dtype)
        kind = projected.dtype
        biased = "odo_gru_recurrent.bias" in parameters
        states = gru_replay_own_backward(self.options.gru_unroll, biased)(
            parameters["odo_gru_recurrent.weight"].astype(kind), parameters["odo_gru_recurrent.bias"].astype(kind) if biased else jnp.zeros((0,), kind),
            parameters["odo_gru_candidate_bias"], projected, jnp.concatenate((keep, keep), axis=1), jnp.concatenate((hidden[:, :gru], hidden[:, gru:units]), axis=0))
        # Every step reads a started state, except step 0 and the step after a done
        started = jnp.concatenate((started[None], keep[:-1, :, None]), axis=0)
        bound = jnp.asarray(self.step_bounds, dtype=total.dtype)
        steps = jnp.concatenate((started, started), axis=1) * bound * jnp.tanh(self.increment_scale * linear(parameters, "odo_head", states) / bound)
        own, mirrored = steps[:, :rows], steps[:, rows:]
        increment = 0.5 * (own + jnp.asarray(MIRROR_STEP_SIGNS[: own.shape[-1]], dtype=own.dtype) * mirrored)
        lt = self.integrate == "lt_pose"
        if lt and reference is not None:
            increment = jnp.concatenate((increment[..., :3], started * reference.astype(increment.dtype)), axis=-1)
        move = odometer_module.lt_pose_move if lt else odometer_module.pose_step

        def pose_scan(pose, inputs):
            increment_t, keep_t = inputs
            moved = move(pose, increment_t)
            return moved * keep_t[:, None], moved

        _, poses = jax.lax.scan(pose_scan, total, (increment, keep), unroll=max(int(self.options.gru_unroll), 16))
        estimate = odometer_module.lt_pose_estimate(poses) if lt else odometer_module.pose_estimate(poses, self.start)
        memory = jnp.concatenate((increment, estimate), axis=-1)
        last = jnp.concatenate((states[-1, :rows], states[-1, rows:], poses[-1], jnp.ones_like(hidden[:, units + width : units + width + 1])), axis=-1)
        return memory, last * (~dones[-1][:, None])

    def with_start(self, hidden, start):
        """Return hidden with start [batch, 3] as the pose of the rows at their first step."""
        units, width = self.units, self.state_width
        fresh = hidden[:, units + width :] == 0.0
        pose = jnp.where(fresh, start.astype(hidden.dtype), hidden[:, units : units + width])
        return jnp.concatenate((hidden[:, :units], pose, hidden[:, units + width :]), axis=-1)

    def estimate(self, hidden):
        if self.integrate == "lt_pose":
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            return odometer_module.lt_pose_estimate(hidden[:, self.units : self.units + self.state_width])
        if self.integrate == "pose":
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            return odometer_module.pose_estimate(hidden[:, self.units : self.units + self.state_width], self.start)
        estimate = hidden[:, self.units : self.units + self.width] + jnp.asarray(self.start, dtype=hidden.dtype)
        return estimate
