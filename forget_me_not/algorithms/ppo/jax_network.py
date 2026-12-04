import math
import os
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from torch import nn

from forget_me_not.algorithms.modules.cnn_observation_encoder import CNNObservationEncoder
from forget_me_not.algorithms.modules.memory import MemoryModule
from forget_me_not.algorithms.ppo import speed_switches
from forget_me_not.algorithms.ppo.jax_memory import build_backbone


ESTIMATE_EDIT = None  # function on the estimate [N, E], or None
ENCODER_RUN_SHARE = 0.25  # largest share of steps that start a run


def run_capacity(steps):
    share = float(os.environ.get("HOLOSOMA_ENCODER_RUNS_SHARE", ENCODER_RUN_SHARE))
    return max(1, min(int(steps), math.ceil(share * int(steps))))


FWDGRAD_MAX_CHANNELS = 16
_CONV_DIMENSIONS = ("NHWC", "OIHW", "NHWC")


@jax.custom_vjp
def conv_fwdgrad(inputs, weight):
    """Apply a stride-1 valid 3 x 3 convolution whose input gradient is a forward convolution."""
    return jax.lax.conv_general_dilated(inputs, weight, (1, 1), "VALID", dimension_numbers=_CONV_DIMENSIONS)


def _conv_fwdgrad_forward(inputs, weight):
    return conv_fwdgrad(inputs, weight), (inputs, weight)


def _conv_fwdgrad_backward(residuals, cotangent):
    inputs, weight = residuals
    weight_gradient = jax.vjp(lambda w: jax.lax.conv_general_dilated(inputs, w, (1, 1), "VALID", dimension_numbers=_CONV_DIMENSIONS), weight)[1](cotangent)[0]
    flip = jnp.array([2, 1, 0])
    transposed = jnp.take(jnp.take(weight, flip, axis=2), flip, axis=3).transpose(1, 0, 2, 3)
    input_gradient = jax.lax.conv_general_dilated(cotangent, transposed, (1, 1), ((2, 2), (2, 2)), dimension_numbers=_CONV_DIMENSIONS)
    return input_gradient.astype(inputs.dtype), weight_gradient


conv_fwdgrad.defvjp(_conv_fwdgrad_forward, _conv_fwdgrad_backward)


@dataclass(frozen=True)
class JaxOptions:
    bf16: bool = False
    gru_unroll: int = 4
    gradient_microbatches: int = 1


class JaxNetwork:
    """Run a torch actor or critic module as pure JAX functions of a parameter dictionary."""

    def __init__(self, module, options):
        self.options = options
        self.config = module.module_config_dict
        self.recurrent = isinstance(module, MemoryModule)
        self.backbone = build_backbone(module, options) if self.recurrent else None
        self.state_dim = module.state_dim if self.recurrent else 0
        self.unencoded_indices = tuple(module.unencoded_observation_indices.tolist())
        self.encoders = []
        self.sequences = {}
        self.dropout_rates = {}
        for name, sequence in module.named_modules():
            if isinstance(sequence, nn.Sequential):
                self.sequences[name] = []
                for index, layer in enumerate(sequence):
                    assert isinstance(layer, (nn.Linear, nn.LayerNorm, nn.ELU, nn.Conv2d, nn.ReLU, nn.Tanh, nn.Sigmoid, nn.SiLU, nn.GELU, nn.LeakyReLU, nn.Softplus, nn.Identity, nn.Dropout)), type(layer)
                    extra = layer.eps if isinstance(layer, nn.LayerNorm) else (tuple(layer.stride) if isinstance(layer, nn.Conv2d) else None)
                    self.sequences[name].append((f"{name}.{index}", type(layer).__name__, extra))
                    if isinstance(layer, nn.Dropout):
                        self.dropout_rates[f"{name}.{index}"] = layer.p
        for name, encoder in module.observation_encoders.items():
            self.encoders.append((f"observation_encoders.{name}", module.observation_encoder_slices[name], encoder.input_shape if isinstance(encoder, CNNObservationEncoder) else None))
        self.encoder_output_dims = {f"observation_encoders.{name}": int(module.observation_encoder_output_dims[name]) for name in module.observation_encoders}
        self.aux_moving = getattr(module, "aux_moving_decoder", None) is not None
        self.aux_critic = getattr(module, "aux_critic_decoder", None) is not None
        # Learned odometer
        side = int(getattr(module, "odometer_side_state_dim", 0) or 0)
        self.side_odometer_width = int(module.odometer_width) if side else 0
        self.odometer_core = None
        if side:
            from forget_me_not.algorithms.ppo.jax_memory_backbones.odometer import JaxOdometerCore

            self.odometer_core = JaxOdometerCore(module, options)
            self.own_state_dim = int(module.state_dim) - side
        self.side_odometer_policy_input = bool(getattr(module, "odometer_policy_input", True))
        self.reference_step_indices = (tuple(module.odometer_step_indices.tolist()) if getattr(module, "odometer_reference_step", "learned") == "reference" else ())
        self.gyro_yaw = getattr(module, "odometer_gyro", None)
        self.gyro_yaw_indices = tuple(module.odometer_gyro_indices.tolist()) if self.gyro_yaw is not None else ()
        self.kin_step_indices = (tuple(module.odometer_kin_indices.tolist()) if getattr(module, "odometer_step_base", "learned") == "leg_kin" else ())
        self.reference_step_none = getattr(module, "odometer_reference_step", "learned") == "none"
        self.pose_step_indices = (tuple(module.pose_step_indices.tolist()) if getattr(module, "pose_step_indices", None) is not None else ())
        self.side_odometer_head_mask = bool(getattr(module, "odometer_head_mask", False))
        self.ref_skip_indices = tuple(getattr(module, "ref_skip_columns", ()) or ()) if getattr(module, "ref_skip_in", None) is not None else ()
        self.backbone_takes_trailing = hasattr(self.backbone, "own_state_dim")
        mask = getattr(module, "odometer_feature_mask", None) if bool(getattr(module, "odometer_camera_cut", False)) else None
        self.odometer_feature_mask = None if mask is None else jnp.asarray(mask.detach().cpu().numpy(), dtype=jnp.float32)
        self.odometer_camera_encoders = tuple(name for name, _, _ in self.encoders if "camera" in name) if mask is not None else ()
        own = getattr(module, "odometer_input_indices", None)
        self.odometer_input_indices = None if own is None else jnp.asarray(own.detach().cpu().numpy(), dtype=jnp.int32)
        self.odometer_mirror = None
        if bool(getattr(module, "odometer_mirror", False)):
            index, sign = getattr(module, "odometer_mirror_index", None), getattr(module, "odometer_mirror_sign", None)
            if index is None or sign is None:
                raise ValueError("OdometerConfig.mirror_equivariant: the actor module has no mirror table (MemoryModule.set_odometer_mirror, "
                                 "JaxPPOAgent.setup sets it from the environment's term layout before the learner is built)")
            self.odometer_mirror = (jnp.asarray(index.detach().cpu().numpy(), dtype=jnp.int32), jnp.asarray(sign.detach().cpu().numpy(), dtype=jnp.float32))
        if self.recurrent:
            self.gru_indices = tuple(module.memory_observation_indices.tolist())
            keep = getattr(module, "backbone_input_keep", None)
            self.backbone_input_keep = None if keep is None else jnp.asarray(keep.detach().cpu().numpy(), dtype=jnp.float32)
            self.residual_indices = tuple(module.residual_observation_indices.tolist())
            self.aux_terrain = getattr(module, "aux_terrain_decoder", None) is not None
            self.aux_touch = getattr(module, "aux_touch_decoder", None) is not None
            self.aux_odometry_decoder = getattr(module, "aux_odometry_decoder", None) is not None
            self.aux_standing_decoder = getattr(module, "aux_standing_decoder", None) is not None
            self.aux_odometry = self.aux_odometry_decoder
            self.aux_moving = getattr(module, "aux_moving_decoder", None) is not None
            self.aux_stationary = self.aux_standing_decoder

    def parameters(self, module):
        return {name: jnp.array(parameter.detach().cpu().numpy(), copy=True) for name, parameter in module.named_parameters()}

    def linear(self, parameters, name, inputs, fp32=False):
        dtype = jnp.bfloat16 if self.options.bf16 and not fp32 else jnp.float32
        output = jnp.matmul(inputs.astype(dtype), parameters[name + ".weight"].astype(dtype).T)
        if name + ".bias" in parameters:
            output = output + parameters[name + ".bias"].astype(dtype)
        return output

    def normalize(self, parameters, name, inputs, epsilon):
        dtype = inputs.dtype
        inputs = inputs.astype(jnp.float32)
        centered = inputs - jnp.mean(inputs, axis=-1, keepdims=True)
        normalized = centered * jax.lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + epsilon)
        return (normalized * parameters[name + ".weight"] + parameters[name + ".bias"]).astype(dtype)

    def sequence(self, parameters, name, inputs, key=None, fp32=False, stop=None, start=0):
        for index, (layer_name, kind, extra) in enumerate(self.sequences[name]):
            if index < start:
                continue
            if stop is not None and index >= stop:
                break
            if kind == "Linear":
                inputs = self.linear(parameters, layer_name, inputs, fp32=fp32)
            elif kind == "LayerNorm":
                inputs = self.normalize(parameters, layer_name, inputs, extra)
            elif kind == "ELU":
                inputs = jax.nn.elu(inputs)
            elif kind == "ReLU":
                inputs = jax.nn.relu(inputs)
            elif kind == "Tanh":
                inputs = jnp.tanh(inputs)
            elif kind == "Sigmoid":
                inputs = jax.nn.sigmoid(inputs)
            elif kind == "SiLU":
                inputs = jax.nn.silu(inputs)
            elif kind == "GELU":
                inputs = jax.nn.gelu(inputs, approximate=False)
            elif kind == "LeakyReLU":
                inputs = jax.nn.leaky_relu(inputs, negative_slope=0.01)
            elif kind == "Softplus":
                inputs = jax.nn.softplus(inputs)
            elif kind == "Dropout":
                if key is not None and self.dropout_rates[layer_name] > 0:
                    if self.dropout_rates[layer_name] == 1:
                        inputs = jnp.zeros_like(inputs)
                    else:
                        mask = jax.random.bernoulli(jax.random.fold_in(key, index), 1 - self.dropout_rates[layer_name], inputs.shape)
                        inputs = jnp.where(mask, inputs / (1 - self.dropout_rates[layer_name]), 0)
            elif kind == "Conv2d":
                dtype = jnp.bfloat16 if self.options.bf16 else jnp.float32
                inputs = jnp.pad(inputs.astype(dtype), ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
                weight = parameters[layer_name + ".weight"].astype(dtype)
                if tuple(extra) == (1, 1) and weight.shape[1] < FWDGRAD_MAX_CHANNELS and speed_switches.on("HOLOSOMA_CONV_FWDGRAD"):
                    inputs = conv_fwdgrad(inputs, weight)
                else:
                    inputs = jax.lax.conv_general_dilated(inputs, weight, extra, "VALID", dimension_numbers=("NHWC", "OIHW", "NHWC"))
                inputs = inputs + parameters[layer_name + ".bias"].astype(dtype)
        return inputs

    def encode(self, parameters, observations, key=None, segment=None, skip=()):
        features = [observations[..., jnp.array(self.unencoded_indices, dtype=jnp.int32)].astype(jnp.float32)]
        for name, indices, shape in self.encoders:
            if name in skip:
                features.append(jnp.zeros(observations.shape[:-1] + (self.encoder_output_dims[name],), jnp.float32))
                continue
            inputs = observations[..., indices].astype(jnp.float32)
            if shape is None:
                inputs = self.sequence(parameters, name, inputs, key)
            elif segment is not None and self._encodes_runs(name, key) and segment[0] * segment[1] == observations.shape[0]:
                inputs = self._cnn_over_runs(parameters, name, inputs, shape, key, segment)
            else:
                inputs = self._cnn(parameters, name, inputs, shape, key)
            features.append(inputs.astype(jnp.float32))
        return jnp.concatenate(features, axis=-1)

    def _height_kernel(self, name, inputs, shape):
        """Return whether the convolutions of this encoder run as Pallas kernels."""
        if not speed_switches.on("HOLOSOMA_HEIGHT_CNN_KERNEL") or not self.options.bf16:
            return False
        if jax.default_backend() != "gpu" and os.environ.get("HOLOSOMA_HEIGHT_CNN_KERNEL_INTERPRET") != "1":
            return False
        from forget_me_not.algorithms.ppo import height_cnn_kernel

        if not height_cnn_kernel.applies(self.sequences[name + ".convolutions"], shape):
            return False
        return int(inputs.shape[0]) * int(shape[1] + 2) * int(shape[2] + 2) * 16 < 2**31

    def _cnn(self, parameters, name, inputs, shape, key=None):
        """Encode rows of flat images [rows, C * H * W] to [rows, features]."""
        rows = inputs.shape[0]
        if self._height_kernel(name, inputs, shape):
            # The kernels flatten in NHWC order, so reorder the weight columns of the projection
            from forget_me_not.algorithms.ppo import height_cnn_kernel

            (first, _, _), _, (second, _, _), _ = self.sequences[name + ".convolutions"]
            weights = [parameters[layer + suffix] for layer in (first, second) for suffix in (".weight", ".bias")]
            if int(weights[0].shape[0]) <= 16 and int(weights[2].shape[0]) <= 16:
                features = height_cnn_kernel.conv_stack(inputs.reshape(rows, -1), *weights, tuple(int(s) for s in shape),
                                                        jax.default_backend() != "gpu").T
                channels, height, width = int(weights[2].shape[0]), int(shape[1]), int(shape[2])
                first = self.sequences[name + ".projection"][0][0]
                order = np.arange(channels * height * width).reshape(channels, height, width).transpose(1, 2, 0).reshape(-1)
                parameters = {**parameters, first + ".weight": parameters[first + ".weight"][:, jnp.asarray(order)]}
                return self.sequence(parameters, name + ".projection", features, key)
        inputs = inputs.reshape(-1, *shape).transpose(0, 2, 3, 1)
        inputs = self.sequence(parameters, name + ".convolutions", inputs, key)
        if speed_switches.on("HOLOSOMA_CNN_NHWC_FLATTEN"):
            # Flatten in NHWC order and reorder the weight columns of the projection to match
            _, height, width, channels = inputs.shape
            first = self.sequences[name + ".projection"][0][0]
            order = np.arange(channels * height * width).reshape(channels, height, width).transpose(1, 2, 0).reshape(-1)
            parameters = {**parameters, first + ".weight": parameters[first + ".weight"][:, jnp.asarray(order)]}
            return self.sequence(parameters, name + ".projection", inputs.reshape(rows, -1), key)
        inputs = inputs.transpose(0, 3, 1, 2).reshape(rows, -1)
        return self.sequence(parameters, name + ".projection", inputs, key)

    def _encodes_runs(self, name, key):
        if not speed_switches.on("HOLOSOMA_ENCODER_RUNS") or "camera" not in name:
            return False
        active = [rate for layer, rate in self.dropout_rates.items() if layer.startswith(name + ".") and rate > 0]
        return not (active and key is not None)

    def _cnn_over_runs(self, parameters, name, inputs, shape, key, segment):
        """Encode images [steps * worlds, C * H * W] with one CNN pass per run of equal images."""
        del key
        steps, worlds = segment
        capacity = run_capacity(steps)
        images = inputs.reshape(steps, worlds, -1)
        bits = jax.lax.bitcast_convert_type(images, jnp.int32)
        cnn_parameters = {layer: value for layer, value in parameters.items() if layer.startswith(name + ".")}
        if speed_switches.on("HOLOSOMA_ENCODER_RUNS_PER_WORLD"):
            changed = jnp.concatenate((jnp.ones((1, worlds), dtype=bool), jnp.any(bits[1:] != bits[:-1], axis=2)), axis=0)  # [steps, worlds]
            starts = jax.vmap(lambda column: jnp.nonzero(column, size=capacity, fill_value=0)[0], in_axes=1, out_axes=1)(changed)  # [capacity, worlds]
            run = jnp.cumsum(changed.astype(jnp.int32), axis=0) - 1
            fits = jnp.all(jnp.sum(changed, axis=0) <= capacity)
            columns = jnp.arange(worlds)[None, :]

            def over_runs(p, images, starts, run):
                unique = self._cnn(p, name, images[starts, columns].reshape(capacity * worlds, -1), shape)
                return unique.reshape(capacity, worlds, -1)[run, columns].reshape(steps * worlds, -1)
        else:
            changed = jnp.concatenate((jnp.ones((1,), dtype=bool), jnp.any(bits[1:] != bits[:-1], axis=(1, 2))))
            starts = jnp.nonzero(changed, size=capacity, fill_value=0)[0]
            run = jnp.cumsum(changed.astype(jnp.int32)) - 1
            fits = jnp.sum(changed) <= capacity

            def over_runs(p, images, starts, run):
                unique = self._cnn(p, name, images[starts].reshape(capacity * worlds, -1), shape)
                return unique.reshape(capacity, worlds, -1)[run].reshape(steps * worlds, -1)

        def every_row(p, images, starts, run):
            del starts, run
            return self._cnn(p, name, images.reshape(steps * worlds, -1), shape)

        # The custom gradient recomputes the taken branch, so the forward pass stores no residuals
        @jax.custom_vjp
        def encoded(p, images, starts, run, fits):
            return jax.lax.cond(fits, over_runs, every_row, p, images, starts, run)

        def encoded_forward(p, images, starts, run, fits):
            return encoded(p, images, starts, run, fits), (p, images, starts, run, fits)

        def encoded_backward(residuals, cotangent):
            p, images, starts, run, fits = residuals

            def gradient_of(branch):
                def gradient(p, images, starts, run, cotangent):
                    return jax.vjp(lambda p: branch(p, images, starts, run), p)[1](cotangent)[0]

                return gradient

            gradient = jax.lax.cond(fits, gradient_of(over_runs), gradient_of(every_row), p, images, starts, run, cotangent)
            return gradient, None, None, None, None

        if speed_switches.on("HOLOSOMA_ENCODER_RUNS_SAVE"):
            # Save the forward residuals of the run branch for its backward pass
            pullback_tree = {}

            def run_leaves(p, images, starts, run):
                out, pullback = jax.vjp(lambda q: over_runs(q, images, starts, run), p)
                leaves, pullback_tree["treedef"] = jax.tree.flatten(pullback)
                return out, leaves

            def saving_forward(p, images, starts, run, fits):
                shapes = jax.eval_shape(lambda *a: run_leaves(*a)[1], p, images, starts, run)

                def row_leaves(p, images, starts, run):
                    return every_row(p, images, starts, run), [jnp.zeros(s.shape, s.dtype) for s in shapes]

                out, leaves = jax.lax.cond(fits, run_leaves, row_leaves, p, images, starts, run)
                return out, (p, images, starts, run, fits, leaves)

            def saving_backward(residuals, cotangent):
                p, images, starts, run, fits, leaves = residuals

                def from_saved(leaves, cotangent, p, images, starts, run):
                    return jax.tree.unflatten(pullback_tree["treedef"], leaves)(cotangent)[0]

                def recompute_rows(leaves, cotangent, p, images, starts, run):
                    return jax.vjp(lambda q: every_row(q, images, starts, run), p)[1](cotangent)[0]

                gradient = jax.lax.cond(fits, from_saved, recompute_rows, leaves, cotangent, p, images, starts, run)
                return gradient, None, None, None, None

            encoded.defvjp(saving_forward, saving_backward)
        else:
            encoded.defvjp(encoded_forward, encoded_backward)
        return encoded(cnn_parameters, images, starts, run, fits)

    def reset_state(self, hidden, dones):
        if self.backbone is None:
            return hidden * (~dones[:, None])
        return self.backbone.reset_state(hidden, dones)

    def forward(self, parameters, observations, hidden, dones=None, key=None, odometer_start=None):
        """Return (output, hidden) for one step, or for a time-major segment when dones is given."""
        if odometer_start is not None:
            return self._forward_all(parameters, observations, hidden, dones, key, None, odometer_start)[:2]
        return self._forward(parameters, observations, hidden, dones, key, None)[:2]

    def frame_rows_ready(self):
        if not self.recurrent or self.side_odometer_width:
            return False
        if any(rate > 0 for rate in self.dropout_rates.values()):
            return False
        return getattr(self.backbone, "frame_stride", 1) > 1 and hasattr(self.backbone, "frame_steps")

    def frame_rows_hidden(self, parameters, observations, dones, hidden, transform=None, key=None, pose_columns=None):
        """Return the state after a segment and encode only the steps the memory backbone reads."""
        steps, envs = dones.shape
        index = self.backbone.frame_steps(dones, hidden)  # [N, B]
        rows = jnp.take_along_axis(observations, index[:, :, None], axis=0)
        if transform is not None:
            rows = transform(rows)
        features = self.encode(parameters, rows.reshape(-1, rows.shape[-1]), key)
        gru_features = self.sequence(parameters, "memory_encoder", self._backbone_input(features), key).astype(jnp.float32)
        x = jnp.zeros((steps, envs, gru_features.shape[-1]), dtype=gru_features.dtype)
        x = x.at[index, jnp.arange(envs)[None, :]].set(gru_features.reshape(index.shape + gru_features.shape[-1:]))
        if self.pose_step_indices:
            # The pose tags need the robot's displacement at every time step, encoded or not
            assert (transform is None) == (pose_columns is None), "frame_rows_hidden: a transform needs the step columns' pose_columns (and only then)"
            if pose_columns is None:
                own = observations[..., jnp.array(self.pose_step_indices, dtype=jnp.int32)].astype(jnp.float32)
            else:
                own = observations[..., jnp.asarray(pose_columns[0], dtype=jnp.int32)].astype(jnp.float32) * jnp.asarray(pose_columns[1], dtype=jnp.float32)
            return self.backbone.sequence(parameters, x, dones, hidden, pose_steps=own)[1]
        return self.backbone.sequence(parameters, x, dones, hidden)[1]

    def _backbone_input(self, features):
        backbone_input = features[..., jnp.array(self.gru_indices)]
        if getattr(self, "backbone_input_keep", None) is None:
            return backbone_input
        return backbone_input * self.backbone_input_keep.astype(backbone_input.dtype)

    def peek_ready(self):
        return bool(self.recurrent and not self.side_odometer_width)

    def forward_peek(self, parameters, observations, hidden, dones=None, key=None, buffer=None):
        assert self.peek_ready(), "forward_peek: the plain memory pipeline only (JaxNetwork.peek_ready)"
        features = self.encode(parameters, observations, key)
        gru_features = self.sequence(parameters, "memory_encoder", self._backbone_input(features), key).astype(jnp.float32)
        if self.config.memory_combine_method == "core" or self.config.share_memory_encoder:
            residual = gru_features
        elif self.config.memory_combine_method == "raw":
            residual = features[..., jnp.array(self.residual_indices)].astype(jnp.float32)
        else:
            residual = self.sequence(parameters, "residual_encoder", features[..., jnp.array(self.residual_indices)], key).astype(jnp.float32)
        if self.pose_step_indices:
            memory = self.backbone.peek(parameters, gru_features, hidden, dones, buffer, **self._pose_step(observations, None))
        else:
            memory = self.backbone.peek(parameters, gru_features, hidden, dones, buffer)
        memory = jax.nn.elu(self.normalize(parameters, "memory_norm", memory, 1e-6))
        if self.config.memory_combine_method in ("concat", "raw"):
            features = jnp.concatenate((residual, memory), axis=-1)
        elif self.config.memory_combine_method == "film":
            features = residual * self.linear(parameters, "film_gamma", memory, fp32=True) + self.linear(parameters, "film_beta", memory, fp32=True)
        else:
            features = memory
        return self.sequence(parameters, "module", features, key).astype(jnp.float32)

    def forward_with_buffer(self, parameters, observations, hidden, buffer, key=None):
        return self._forward(parameters, observations, hidden, None, key, buffer)[:3]

    def forward_with_aux(self, parameters, observations, hidden, dones=None, key=None):
        output, hidden, _, prediction, *_ = self._forward(parameters, observations, hidden, dones, key, None)
        return output, hidden, prediction

    def forward_with_odometry(self, parameters, observations, hidden, dones=None, key=None):
        assert self.aux_odometry, "forward_with_odometry needs an actor built with ModuleConfig.aux_odometry_head"
        output, hidden, _, prediction, _, odometry, *_ = self._forward(parameters, observations, hidden, dones, key, None)
        return output, hidden, prediction, odometry

    def forward_with_stationary(self, parameters, observations, hidden, dones=None, key=None):
        assert self.aux_stationary, "forward_with_stationary needs an actor built with ModuleConfig.aux_standing_head"
        output, hidden, _, prediction, _, odometry, _, stationary, *_ = self._forward(parameters, observations, hidden, dones, key, None)
        return output, hidden, prediction, odometry, stationary

    def forward_with_moving(self, parameters, observations, hidden, dones=None, key=None):
        assert self.aux_moving, "forward_with_moving needs an actor built with ModuleConfig.aux_moving_decoder"
        output, hidden, _, prediction, _, odometry, _, stationary, features, moving = self._forward(parameters, observations, hidden, dones, key, None)
        return output, hidden, prediction, odometry, stationary, features, moving

    def forward_with_side_odometer(self, parameters, observations, hidden, dones=None, key=None, odometer_start=None):
        """Also return the learned odometer's step estimates and its pose estimate."""
        assert self.side_odometer_width, "forward_with_side_odometer needs ModuleConfig.odometer on a memory backbone"
        output, hidden, _, prediction, _, odometry, _, stationary, features, moving, side = self._forward_all(parameters, observations, hidden, dones, key, None,
                                                                                                                        odometer_start)[:11]
        return output, hidden, prediction, odometry, stationary, features, moving, side[0], side[1]

    def forward_with_side_touch(self, parameters, observations, hidden, dones=None, key=None, odometer_start=None):
        """Also return the collision head's logits [rows, 3] as the last value."""
        assert self.side_odometer_width and self.aux_terrain and getattr(self, "aux_touch", False), "forward_with_side_touch needs the side odometer, the height and the touch head"
        outputs = self._forward_all(parameters, observations, hidden, dones, key, None, odometer_start)
        output, hidden, _, prediction, _, odometry, _, stationary, features, moving, side = outputs[:11]
        return output, hidden, prediction, odometry, stationary, features, moving, side[0], side[1], outputs[13]

    def forward_with_critic_terms(self, parameters, observations, hidden, dones=None, key=None):
        assert self.aux_critic, "forward_with_critic_terms needs an actor built with ModuleConfig.aux_critic_terms"
        output, hidden, _, prediction, _, odometry, _, stationary, features, moving, _, critic_terms = self._forward_all(
            parameters, observations, hidden, dones, key, None)[:12]
        return output, hidden, prediction, odometry, stationary, features, moving, critic_terms

    def side_odometer_layout(self):
        """Return the state columns of the learned odometer's pose and of its started flag."""
        backbone = self.odometer_core
        pose = self.own_state_dim + backbone.units
        return pose, pose + backbone.state_width

    def odometer_with_start(self, hidden, start):
        """Write start [rows, 3] as the learned odometer's pose where its state is fresh."""
        backbone = self.odometer_core
        first = self.own_state_dim + backbone.units
        fresh = hidden[:, -1] == 0.0
        pose = jnp.where(fresh[:, None], start.astype(hidden.dtype), hidden[:, first : first + backbone.state_width])
        return hidden.at[:, first : first + backbone.state_width].set(pose), fresh

    def aux_head(self, parameters, name, memory):
        if name in self.sequences:
            return self.sequence(parameters, name, memory, fp32=True)
        return self.linear(parameters, name, memory, fp32=True)

    def rollout_buffer(self, parameters, hidden):
        return self.backbone.rollout_buffer(parameters, hidden) if self.recurrent else None

    def _reference_step(self, observations, dones):
        """Return the exact step inputs of the learned odometer from the observations, or None."""
        if self.reference_step_none:
            return jnp.zeros((tuple(observations.shape[:-1]) if dones is None else tuple(dones.shape)) + (3,), jnp.float32)
        if not self.reference_step_indices:
            return None
        reference = observations[..., jnp.array(self.reference_step_indices, dtype=jnp.int32)].astype(jnp.float32)
        if self.gyro_yaw_indices:
            from forget_me_not.algorithms.ppo import odometer as odometer_module

            raw = observations[..., jnp.array(self.gyro_yaw_indices, dtype=jnp.int32)].astype(jnp.float32)
            step, waist = odometer_module.gyro_yaw_parts(raw[..., 0:3] / self.gyro_yaw["scale"], raw[..., 3:6], raw[..., 6:9], self.gyro_yaw["dt"])
            reference = jnp.concatenate((reference, step[..., None], waist[..., None]), axis=-1)
        if getattr(self, "kin_step_indices", ()):
            reference = jnp.concatenate((reference, observations[..., jnp.array(self.kin_step_indices, dtype=jnp.int32)].astype(jnp.float32)), axis=-1)
        return reference if dones is None else reference.reshape(*dones.shape, -1)

    def _pose_step(self, observations, dones):
        step = observations[..., jnp.array(self.pose_step_indices, dtype=jnp.int32)].astype(jnp.float32)
        return {"pose_step": step} if dones is None else {"pose_steps": step.reshape(*dones.shape, 3)}

    def mirror_observations(self, observations):
        index, sign = self.odometer_mirror
        return observations[..., index] * sign.astype(observations.dtype)

    def _odometer_input(self, parameters, features, key, observations=None, segment=None):
        inputs = jax.lax.stop_gradient(features)
        zero = tuple(getattr(self, "odometer_input_zero", ()) or ())
        if zero:
            if observations is None:
                raise ValueError("odometer_input_zero: the odometer needs the observations (JaxNetwork._odometer_input)")
            observations = observations.at[..., jnp.asarray(zero, dtype=jnp.int32)].set(0.0)
            inputs = jax.lax.stop_gradient(self.encode(parameters, observations, key, segment=segment))
        mask = self.odometer_feature_mask
        if mask is not None:
            inputs = inputs * mask.astype(inputs.dtype)
        own = self.odometer_input_indices
        if own is not None:
            inputs = inputs[..., own]
        if self.odometer_mirror is None:
            return self.sequence(parameters, "odo_encoder", inputs, key).astype(jnp.float32)
        if observations is None:
            raise ValueError("OdometerConfig.mirror_equivariant: the odometer needs the observations to mirror (JaxNetwork._odometer_input)")
        mirrored = jax.lax.stop_gradient(self.encode(parameters, self.mirror_observations(observations), key, segment=segment,
                                                     skip=self.odometer_camera_encoders))
        if mask is not None:
            mirrored = mirrored * mask.astype(mirrored.dtype)
        if own is not None:
            mirrored = mirrored[..., own]
        rows = inputs.shape[0]
        both = self.sequence(parameters, "odo_encoder", jnp.concatenate((inputs, mirrored.astype(inputs.dtype)), axis=0), key).astype(jnp.float32)
        return jnp.concatenate((both[:rows], both[rows:]), axis=-1)

    def odometer_estimate(self, hidden):
        return self.odometer_core.estimate(hidden[:, self.own_state_dim :])

    def _side_odometer_run(self, parameters, odometer_x, odometer_hidden, dones, odometer_start, rows, reference=None):
        if self.reference_step_indices and reference is None:
            raise ValueError("OdometerConfig.reference_step 'reference': the side odometer needs the observation's exact reference step (JaxNetwork._reference_step)")
        if dones is not None:
            start = None if odometer_start is None else odometer_start.reshape(*dones.shape, -1)
            odometer_memory, odometer_hidden = self.odometer_core.sequence(parameters, odometer_x.reshape(*dones.shape, -1), dones, odometer_hidden,
                                                                           **({} if start is None else {"start": start}),
                                                                           **({} if reference is None else {"reference": reference}))
            return odometer_memory.reshape(rows, -1), odometer_hidden
        if reference is not None:
            return self.odometer_core.step(parameters, odometer_x, odometer_hidden, reference)
        return self.odometer_core.step(parameters, odometer_x, odometer_hidden)

    def _forward(self, parameters, observations, hidden, dones, key, buffer):
        return self._forward_all(parameters, observations, hidden, dones, key, buffer)[:10]

    def _forward_all(self, parameters, observations, hidden, dones, key, buffer, odometer_start=None):
        """Return 14 values that the callers read by position, None for a head that is not built."""
        segment = tuple(dones.shape) if dones is not None and dones.ndim == 2 else None
        features = self.encode(parameters, observations, key, segment=segment)
        if not self.recurrent and self.aux_moving:
            last = len(self.sequences["module"]) - 1
            layer_name, kind, _ = self.sequences["module"][last]
            assert kind == "Linear", kind
            last_hidden = self.sequence(parameters, "module", features, key, stop=last)
            output = self.linear(parameters, layer_name, last_hidden)
            moving = self.aux_head(parameters, "aux_moving_decoder", last_hidden.astype(jnp.float32))
            return output.astype(jnp.float32), hidden, buffer, None, None, None, None, None, features, moving, None, None, None, None
        if not self.recurrent:
            return self.sequence(parameters, "module", features, key).astype(jnp.float32), hidden, buffer, None, None, None, None, None, features, None, None, None, None, None
        # Observation latent from the memory encoder
        gru_features = self.sequence(parameters, "memory_encoder", self._backbone_input(features), key).astype(jnp.float32)
        # Residual features from the residual encoder
        if self.config.memory_combine_method == "core" or self.config.share_memory_encoder:
            residual = gru_features
        elif self.config.memory_combine_method == "raw":
            residual = features[..., jnp.array(self.residual_indices)].astype(jnp.float32)
        else:
            residual = self.sequence(parameters, "residual_encoder", features[..., jnp.array(self.residual_indices)], key).astype(jnp.float32)
        side_odometer = None
        if self.side_odometer_width:
            # The learned odometer keeps its state in the trailing columns of hidden
            odometer_x = self._odometer_input(parameters, features, key, observations, segment)
            odometer_hidden = hidden[:, self.own_state_dim :]
            odometer_memory, odometer_hidden = self._side_odometer_run(parameters, odometer_x, odometer_hidden, dones, odometer_start, observations.shape[0],
                                                                             self._reference_step(observations, dones))
            split = self.odometer_core.increment_width
            side_odometer = (odometer_memory[..., :split], odometer_memory[..., split:])
            backbone_hidden = hidden if self.backbone_takes_trailing else hidden[:, : self.own_state_dim]
            # The step estimate of the learned odometer moves the pose tags, through a stop-gradient
            with_pose = {}
            if getattr(self.backbone, "pose_code", ""):
                own_step = jax.lax.stop_gradient(side_odometer[0][..., :3].astype(jnp.float32))
                with_pose = {"pose_step": own_step} if dones is None else {"pose_steps": own_step.reshape(*dones.shape, 3)}
            if dones is not None:
                x = gru_features.reshape(*dones.shape, -1)
                memory, hidden = self.backbone.sequence(parameters, x, dones, backbone_hidden, **with_pose)
                hidden = jnp.concatenate((hidden, odometer_hidden.astype(hidden.dtype)), axis=-1)
                memory = memory.reshape(observations.shape[0], -1)
            elif buffer is None and self.backbone_takes_trailing:
                memory, hidden = self.backbone.step(parameters, gru_features, hidden, trailing=odometer_hidden, **with_pose)
            elif buffer is None:
                memory, hidden = self.backbone.step(parameters, gru_features, backbone_hidden)
                hidden = jnp.concatenate((hidden, odometer_hidden.astype(hidden.dtype)), axis=-1)
            else:
                assert self.backbone_takes_trailing, "a core with a rollout buffer writes the side odometer's columns as trailing ones"
                memory, hidden, buffer = self.backbone.step_with_buffer(parameters, gru_features, hidden, buffer, trailing=odometer_hidden)
        elif self.pose_step_indices:
            # The pose tags use the true robot displacement from the observations
            assert buffer is None, "txl_pose_step_term: the plain memory pipeline without a rollout buffer"
            if dones is not None:
                memory, hidden = self.backbone.sequence(parameters, gru_features.reshape(*dones.shape, -1), dones, hidden, **self._pose_step(observations, dones))
                memory = memory.reshape(observations.shape[0], -1)
            else:
                memory, hidden = self.backbone.step(parameters, gru_features, hidden, **self._pose_step(observations, None))
        elif dones is not None:
            x = gru_features.reshape(*dones.shape, -1)
            memory, hidden = self.backbone.sequence(parameters, x, dones, hidden)
            memory = memory.reshape(observations.shape[0], -1)
        elif buffer is None:
            memory, hidden = self.backbone.step(parameters, gru_features, hidden)
        else:
            memory, hidden, buffer = self.backbone.step_with_buffer(parameters, gru_features, hidden, buffer)
        # Memory readout and its auxiliary heads
        odometry = stationary = None
        memory = jax.nn.elu(self.normalize(parameters, "memory_norm", memory, 1e-6))
        if self.aux_odometry_decoder:
            odometry_columns = self.aux_head(parameters, "aux_odometry_decoder", memory)
            odometry = odometry_columns[..., 0] if odometry_columns.shape[-1] == 1 else odometry_columns
        if self.aux_standing_decoder:
            stationary = self.aux_head(parameters, "aux_standing_decoder", memory)[..., 0]
        prediction = self.aux_head(parameters, "aux_terrain_decoder", memory) if self.aux_terrain else None
        touch = None
        # The collision logits take the place of prediction when no height samples head is built
        if getattr(self, "aux_touch", False) and self.aux_terrain:
            touch = self.aux_head(parameters, "aux_touch_decoder", memory)
        elif getattr(self, "aux_touch", False):
            prediction = self.aux_head(parameters, "aux_touch_decoder", memory)
        moving = self.aux_head(parameters, "aux_moving_decoder", memory) if self.aux_moving else None
        critic_terms = self.aux_head(parameters, "aux_critic_decoder", memory) if self.aux_critic else None
        # The head reads the residual features and the memory readout
        if self.config.memory_combine_method in ("concat", "raw"):
            features = jnp.concatenate((residual, memory), axis=-1)
        elif self.config.memory_combine_method == "film":
            features = residual * self.linear(parameters, "film_gamma", memory, fp32=True) + self.linear(parameters, "film_beta", memory, fp32=True)
        else:
            features = memory
        if side_odometer is not None and self.side_odometer_policy_input:
            estimate = side_odometer[1].astype(jnp.float32)
            if ESTIMATE_EDIT is not None:
                estimate = ESTIMATE_EDIT(estimate)
            if self.side_odometer_head_mask:
                estimate = jnp.zeros_like(estimate)
            features = jnp.concatenate((features, jax.lax.stop_gradient(estimate)), axis=-1)
        return (self._head(parameters, features, observations, key).astype(jnp.float32), hidden, buffer, prediction, None, odometry, None, stationary, features, moving,
                side_odometer, critic_terms, memory, touch)

    def _head(self, parameters, features, observations, key=None):
        if not self.ref_skip_indices:
            return self.sequence(parameters, "module", features, key)
        first, kind, _ = self.sequences["module"][0]
        assert kind == "Linear", kind
        reference_obs = observations[..., jnp.array(self.ref_skip_indices, dtype=jnp.int32)].astype(jnp.float32)
        out = self.linear(parameters, first, features) + self.linear(parameters, "ref_skip_in", self.normalize(parameters, "ref_skip_norm", reference_obs, 1e-6))
        return self.sequence(parameters, "module", out, key, start=1)

    def forward_with_side_odometer_and_critic_terms(self, parameters, observations, hidden, dones=None, key=None, odometer_start=None):
        assert self.side_odometer_width and self.aux_critic, "forward_with_side_odometer_and_critic_terms needs the side odometer and the head"
        output, hidden, _, prediction, _, odometry, _, stationary, features, moving, side, critic_terms = self._forward_all(
            parameters, observations, hidden, dones, key, None, odometer_start)[:12]
        return output, hidden, prediction, odometry, stationary, features, moving, side[0], side[1], critic_terms
