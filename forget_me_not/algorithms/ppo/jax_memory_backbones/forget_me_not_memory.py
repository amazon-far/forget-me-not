"""The Forget-Me-Not memory in JAX, with the attention-based selection of entries."""

import contextlib
import math

import jax
import jax.numpy as jnp
import numpy as np

from forget_me_not.algorithms.modules.memory_backbones.transformer_xl import MASKED_SCORE
from forget_me_not.algorithms.modules.memory_backbones.forget_me_not_memory import AGE_HEAD_EPS, AGE_HEAD_LOG_MAX_S, AGE_REL_SLOPES, POSE_LONG_FLOOR_M, POSE_LONG_WAVELENGTHS_M, POSE_RADIUS_M, POSE_WAVELENGTHS_M, REGRESS_COEF, SCORE_BOUND, ForgetMeNotMemory
from forget_me_not.algorithms.ppo.jax_memory_backbones.transformer_xl import JaxTransformerXLBackbone, layer_norm, relative_encodings
from forget_me_not.algorithms.ppo.jax_memory import linear, register_backbone

@jax.custom_vjp
def _aux_inject(loss):
    """Return zero. The backward pass gives the loss a gradient of REGRESS_COEF."""
    return jnp.zeros((), jnp.float32)


def _aux_inject_fwd(loss):
    return jnp.zeros((), jnp.float32), None


def _aux_inject_bwd(_, cotangent):
    return (jnp.asarray(REGRESS_COEF, jnp.float32),)


_aux_inject.defvjp(_aux_inject_fwd, _aux_inject_bwd)


try:
    from forget_me_not.algorithms.ppo.jax_memory import world_groups
except ImportError:  # pragma: no cover
    world_groups = None

def pose_advance(pose, step):
    """Return the pose tags [B, 3, M] (x, y, yaw) in the robot's frame after its step [B, 3]."""
    cos, sin = jnp.cos(step[:, 2:3]), jnp.sin(step[:, 2:3])
    dx, dy = pose[:, 0] - step[:, 0:1], pose[:, 1] - step[:, 1:2]
    yaw = pose[:, 2] - step[:, 2:3]
    turn = 2.0 * math.pi
    yaw = jnp.where(yaw >= math.pi, yaw - turn, jnp.where(yaw < -math.pi, yaw + turn, yaw))
    return jnp.stack((cos * dx + sin * dy, cos * dy - sin * dx, yaw), axis=1)


def age_rel_features(age, life, seconds, recent_length):
    """Return the age encoding of the long-term entries: log(age) minus the learned age offset life.
    age: in camera frames, seconds: the time of one camera frame."""
    u = 2.0 * jnp.log(1.0 + age.astype(jnp.float32) * seconds) / math.log(1.0 + AGE_HEAD_LOG_MAX_S) - 1.0 - life.astype(jnp.float32)
    columns = [u] + [jnp.tanh(slope * u) for slope in AGE_REL_SLOPES] + [jnp.ones_like(u)]
    return jnp.stack(columns, axis=-1) * (age > recent_length).astype(jnp.float32)[..., None]


def pose_features(x, y, yaw, tag=""):
    """Return the encoding of the pose tags x, y (m) and yaw (rad). tag: "" or "long"."""
    if tag:
        radius = jnp.sqrt(POSE_LONG_FLOOR_M**2 + x * x + y * y)
        scale = jnp.log1p(radius / POSE_RADIUS_M) / radius
        wavelengths = POSE_LONG_WAVELENGTHS_M
    else:
        scale = jax.lax.rsqrt(POSE_RADIUS_M**2 + x * x + y * y)
        wavelengths = POSE_WAVELENGTHS_M
    parts = [jnp.cos(yaw), jnp.sin(yaw), x * scale, y * scale]
    for wavelength in wavelengths:
        rate = 2.0 * math.pi / wavelength
        parts += [jnp.sin(rate * x), jnp.cos(rate * x), jnp.sin(rate * y), jnp.cos(rate * y)]
    return jnp.stack(parts, axis=-1)


# Batch key of the replay masks: the index of the long-term entry replaced at each time step, or -1
REPLAY_MASK_KEY = "lret_keep_slot"


@register_backbone(ForgetMeNotMemory)
class JaxForgetMeNotMemory(JaxTransformerXLBackbone):
    def __init__(self, module, options):
        super().__init__(module, options)
        self.selection = module.selection
        self.learned = self.selection == "learned"
        self.regress = self.selection in ("regress", "regress_c")
        self.centred = self.selection == "regress_c"
        self.scored = self.learned or self.regress
        self.fifo = self.selection == "fifo"
        # The option "attention_score" is the attention-based selection of entries of Forget-Me-Not
        self.attention_score_mode = not self.scored and not self.fifo
        self.score_key = "selection_head" if self.regress else "selection_score"
        self.code_count = int(module.code_count)
        self.code_positions = np.asarray(module.code_positions().numpy(), dtype=np.float32)
        self.selection_width = int(module.selection_state_dim)
        self.span_entries = float(module.span_entries)
        self.span_floor_entries = int(module.span_floor_entries)
        self.code_bins = int(module.code_bins)
        self.attention_score_half_life_entries = float(module.attention_score_half_life_entries)
        self.gamma = float(2.0 ** (-1.0 / self.attention_score_half_life_entries))  # decay factor of the attention score
        self.replay_masks = bool(getattr(module, "replay_masks", False))
        self._replay_mask_stream = None
        self.pose_code = str(getattr(module, "pose_code", "") or "")
        self.pose_read = self.pose_code == "logit+read"
        self.age_head = bool(getattr(module, "age_head", False))
        self.age_head_scale = float(getattr(module, "age_head_scale", 0.0))
        self.age_head_code = str(getattr(module, "age_head_code", "linear"))
        self.age_head_seconds = float(getattr(module, "age_head_seconds", 0.0))  # seconds per camera frame
        self.age_far = bool(getattr(module, "age_far", False))
        if self.age_far:
            self.age_far_table = np.asarray(module.age_far_table.detach().cpu().numpy(), np.float32)
            self.age_near_rows = np.asarray(module.age_near_rows.detach().cpu().numpy(), np.float32)
        self.age_rel = bool(getattr(module, "age_rel", False))
        if self.age_rel:
            self.age_near_rows = np.asarray(module.age_near_rows.detach().cpu().numpy(), np.float32)
            self.age_rel_seconds = float(module.age_rel_seconds)  # seconds per camera frame
        self.age_none = bool(getattr(module, "age_none", False))
        if self.age_none:
            self.age_near_rows = np.asarray(module.age_near_rows.detach().cpu().numpy(), np.float32)
        self.pose_tag = str(getattr(module, "pose_tag", "") or "")
        if self.pose_tag:
            print(f"FORGET_ME_NOT pose tag '{self.pose_tag}': sinusoids of {POSE_LONG_WAVELENGTHS_M} m and the log range, "
                  f"{4 + 4 * len(POSE_LONG_WAVELENGTHS_M)} features per entry", flush=True)

    @contextlib.contextmanager
    def replay_mask_stream(self, entries):
        """Apply the replay masks [steps, envs] to every sequence traced inside the block."""
        if entries is None or not self.replay_masks:
            yield
            return
        previous, self._replay_mask_stream = self._replay_mask_stream, entries
        try:
            yield
        finally:
            self._replay_mask_stream = previous

    def selection_decision(self, before, after):
        """Return the index of the long-term entry that the step replaced, or -1. Shape [B]."""
        if self.pose_code:
            # With pose tags, a read of the old state after the write would make XLA copy the state
            return self.selection_decision_after(after)
        split, entries, long_term_length = self.num_layers * self.memory_length * self.d_model, self.memory_length, self.long_term_length
        _, tau0, _ = self._selection_columns(before)
        _, tau1, _ = self._selection_columns(after)
        changed = (jnp.round(tau0[:, :long_term_length]) != jnp.round(tau1[:, :long_term_length])) \
            | ((before[:, split : split + long_term_length] > 0.5) != (after[:, split : split + long_term_length] > 0.5))
        del entries
        return jnp.where(jnp.any(changed, axis=1), jnp.argmax(changed, axis=1), -1).astype(jnp.int32)

    def selection_decision_after(self, after):
        split, long_term_length = self.num_layers * self.memory_length * self.d_model, self.long_term_length
        n, tau, _ = self._selection_columns(after)
        counter, _ = self._counter_head(after)
        # The leaving entry was stored recent_length entries before the newest one
        hit = (after[:, split : split + long_term_length] > 0.5) & (jnp.round(tau[:, :long_term_length]) == (jnp.round(n) - self.recent_length)[:, None])
        return jnp.where((jnp.round(counter) == 1) & jnp.any(hit, axis=1), jnp.argmax(hit, axis=1), -1).astype(jnp.int32)

    def rollout_buffer(self, parameters, hidden):
        return None

    def _selection_columns(self, hidden):
        """Return the number of the newest entry [B], the number of each entry [B, M]
        and the attention score of each entry [B, M] or None."""
        start, entries = self.own_state_dim, self.memory_length
        attention_score = hidden[:, start + 1 + entries : start + 1 + 2 * entries] if self.attention_score_mode else None
        return hidden[:, start], hidden[:, start + 1 : start + 1 + entries], attention_score

    def _pose_columns(self, hidden):
        entries = self.memory_length
        start = self.own_state_dim + self.selection_width - 3 * entries
        return hidden[:, start : start + 3 * entries].reshape(hidden.shape[0], 3, entries)

    def _pose_layer(self, parameters, layer):
        return (parameters["pose_proj"][layer], parameters["pose_bias"][layer], parameters["pose_read"][layer] if self.pose_read else None)

    def _codes(self, age):
        k, stride = self.recent_length, self.long_term_stride
        bins = jnp.clip(jnp.floor_divide(age - k - 1, stride), 0, self.code_bins - 1)
        return jnp.where(age <= k, age, k + 1 + bins).astype(jnp.int32)

    def _relative_codes(self):
        relative = relative_encodings(self.code_count, self.d_model, self.code_positions)
        return relative * self.age_near_rows[:, None] if (self.age_far or self.age_rel or self.age_none) else relative

    def _rel_features(self, parameters, x0, age):
        """Return the age encoding of each entry with the learned age offset from its latent x0."""
        weight = parameters["age_offset"].astype(jnp.float32)
        life = jnp.matmul(jax.lax.stop_gradient(x0).astype(jnp.float32), weight[:-1]) / math.sqrt(self.d_model) + weight[-1]
        return age_rel_features(age, life if age.ndim == 2 else life[:, None, :], self.age_rel_seconds, self.recent_length)

    def _rel_layer(self, parameters, layer, features):
        return None if features is None else (features, parameters["age_rel_map"][layer])

    def _rel_position(self, q, position_bias, rel):
        weights = jnp.einsum("bthd,hdf->bthf", q + position_bias, rel[1].astype(q.dtype).reshape(self.num_heads, self.head_dim, -1))
        return jnp.einsum("bthf,btjf->bhtj", weights.astype(jnp.float32), rel[0])

    def _far_layer(self, parameters, layer):
        """Return one layer's age encodings of the long-term entries [code_count, D], or None."""
        if not self.age_far:
            return None
        return jnp.matmul(self.age_far_table, parameters["age_far_map"][layer].astype(jnp.float32).T)

    def _age_stats(self, probabilities, age):
        """Return the attention-weighted mean age and its spread. Shape [B, N, 2]."""
        p = probabilities.astype(jnp.float32)
        a = age.astype(jnp.float32) * self.age_head_scale
        if self.age_head_code == "log":
            a = 2.0 * jnp.log(1.0 + age.astype(jnp.float32) * self.age_head_seconds) / float(np.log(1.0 + AGE_HEAD_LOG_MAX_S)) - 1.0
        mean = jnp.sum(p * a, axis=-1, keepdims=True)
        variance = jnp.sum(p * jnp.square(a - mean), axis=-1, keepdims=True)
        return jnp.concatenate((mean, variance / jnp.sqrt(variance + AGE_HEAD_EPS)), axis=-1)

    def _age_read(self, parameters, stats):
        return jnp.matmul(stats, parameters["age_head_map"].astype(jnp.float32).T)

    def _persistence(self, parameters, x0):
        v = x0.astype(jnp.float32)
        centered = v - jnp.mean(v, axis=-1, keepdims=True)
        normalized = centered * jax.lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + 1e-5)
        z = jnp.sum(normalized * parameters[self.score_key].astype(jnp.float32), axis=-1) / math.sqrt(self.d_model)
        return SCORE_BOUND * jnp.tanh(z / SCORE_BOUND)

    def _regress_loss(self, p, attention, mask, age, valid_query):
        """Return the loss that fits the learned score p to the later attention to each entry."""
        selected = mask & (age > self.recent_length) & valid_query[:, :, None]
        visible = jnp.sum(mask, axis=-1, keepdims=True).astype(jnp.float32)
        ratio = jax.lax.stop_gradient(attention.astype(jnp.float32)) * visible
        count = jnp.sum(selected, axis=1)
        mean = jnp.sum(jnp.where(selected, ratio, 0.0), axis=1) / jnp.maximum(count, 1)
        target = jax.lax.stop_gradient(jnp.clip(jnp.log(mean + 1e-6), -SCORE_BOUND, SCORE_BOUND))
        has = count > 0
        if self.centred:
            weight = has.astype(jnp.float32)
            target = target - jnp.sum(target * weight, axis=1, keepdims=True) / jnp.maximum(jnp.sum(weight, axis=1, keepdims=True), 1.0)
        error = jnp.where(has, jnp.square(p.astype(jnp.float32) - target), 0.0)
        return jnp.sum(error) / jnp.maximum(jnp.sum(has), 1).astype(jnp.float32)

    def _decay_bias(self, p, age):
        return (1.0 - jnp.exp(-p)) * age / self.span_entries

    def _priority(self, p, tau, age):
        grid = (jnp.remainder(tau, self.long_term_stride) == 0).astype(jnp.float32)
        return (grid - 0.5) - jnp.exp(-p) * age / self.span_entries

    def _departure_phase(self, n):
        return jnp.remainder(jnp.maximum(jnp.round(n) - self.recent_length, 0), self.long_term_stride)

    def _replaced_entry(self, occupied, score, tau, age, empty_score):
        """Return the long-term entry to replace and its score. An empty place comes first."""
        old = occupied & (age >= self.span_floor_entries)
        protected = old & (jnp.sum(old, axis=1, keepdims=True) == 1)
        has_empty = jnp.any(~occupied, axis=1)
        first_empty = jnp.argmax(~occupied, axis=1)
        eligible = occupied & ~protected
        key = jnp.where(eligible, score, jnp.inf)
        lowest = jnp.min(key, axis=1)
        ties = eligible & (key == lowest[:, None])
        replaced_entry_full = jnp.argmin(jnp.where(ties, tau, jnp.inf), axis=1)
        replaced_entry = jnp.where(has_empty, first_empty, replaced_entry_full).astype(jnp.int32)
        return replaced_entry, jnp.where(has_empty, jnp.float32(empty_score), lowest)

    def _block_selection(self, p, h, keys, relative, codes, mask, bias, probabilities_out=False, pose=None, far=None, rel=None):
        """Run one layer. Return the output and the attention weights [B, N, J] (head mean) or None.
        h: [B, N, D], keys: [B, J, D], relative: [code_count, D], codes, mask, bias: [B, N, J]."""
        batch, steps, _ = h.shape
        normalized = layer_norm(p, "attention_norm", h)
        keys_input = layer_norm(p, "attention_norm", keys)
        q = linear(p, "q_proj", normalized).reshape(batch, steps, self.num_heads, self.head_dim)
        k = linear(p, "k_proj", keys_input).reshape(batch, -1, self.num_heads, self.head_dim)
        v = linear(p, "v_proj", keys_input).reshape(batch, -1, self.num_heads, self.head_dim)
        r = linear(p, "r_proj", relative)
        if far is not None:
            r = r + far.astype(r.dtype)
        r = r.reshape(-1, self.num_heads, self.head_dim)
        content = jnp.einsum("bthd,bjhd->bhtj", q + p["content_bias"], k)
        by_code = jnp.einsum("bthd,khd->bhtk", q + p["position_bias"], r)
        position = jnp.take_along_axis(by_code, jnp.broadcast_to(codes[:, None], (batch, self.num_heads) + codes.shape[1:]), axis=3)
        if rel is not None:
            position = position + self._rel_position(q, p["position_bias"], rel).astype(position.dtype)
        if pose is None:
            scores = (content + position) * self.head_dim**-0.5
        else:
            # Attention logits of the pose tags: (q + v) . (W phi)
            coefficients = jnp.einsum("bthd,hdf->bthf", q + pose[2], pose[1].reshape(self.num_heads, self.head_dim, -1))
            scores = (content + position + jnp.einsum("bthf,btjf->bhtj", coefficients, pose[0])) * self.head_dim**-0.5
        if bias is not None:
            scores = scores + bias[:, None]
        scores = jnp.where(mask[:, None], scores, MASKED_SCORE)
        probabilities = jax.nn.softmax(scores, axis=-1)
        attended = jnp.einsum("bhtj,bjhd->bthd", probabilities, v).reshape(batch, steps, self.d_model)
        if pose is None or pose[3] is None:
            h = h + linear(p, "out_proj", attended)
        else:
            mix = jnp.einsum("bhtj,btjf->bthf", probabilities, pose[0]).reshape(batch, steps, -1)
            h = h + linear(p, "out_proj", attended) + jnp.matmul(mix, pose[3].T)
        feedforward = jax.nn.gelu(linear(p, "ffn_in", layer_norm(p, "ffn_norm", h)), approximate=False)
        h = h + linear(p, "ffn_out", feedforward)
        return h, (jnp.mean(probabilities, axis=1) if probabilities_out else None)

    def _rows(self, parameters, x, cache, flags, age, pose=None):
        """Run one step for C' environments. Return the memory readout, the new entry and extra.
        extra [C', M]: the learned scores of the entries, or their first-layer attention weights."""
        rows = x.shape[0]
        features = None
        if pose is not None:
            # The new entry is the last key and has the zero pose tag
            own = jnp.concatenate((pose, jnp.zeros((rows, 3, 1), pose.dtype)), axis=2)
            features = pose_features(own[:, 0], own[:, 1], own[:, 2], self.pose_tag)[:, None]
        valid = flags > 0.5
        codes = jnp.concatenate((self._codes(age), jnp.zeros((rows, 1), jnp.int32)), axis=1)[:, None]
        mask = jnp.concatenate((valid, jnp.ones((rows, 1), bool)), axis=1)[:, None]
        relative = self._relative_codes()
        bias, extra = None, None
        if self.scored:
            extra = self._persistence(parameters, cache[:, 0])
            if self.learned:
                bias = jnp.concatenate((self._decay_bias(extra, age.astype(jnp.float32)), jnp.zeros((rows, 1), jnp.float32)), axis=1)[:, None]
        h = linear(parameters, "embedding", x)[:, None]
        frame = jnp.zeros((rows, self.num_layers, self.d_model), dtype=h.dtype).at[:, 0].set(h[:, 0])
        keys = jnp.concatenate((cache[:, 0], h), axis=1)
        rel_features = None
        if self.age_rel:
            rel_features = self._rel_features(parameters, keys, jnp.concatenate((age, jnp.zeros((rows, 1), age.dtype)), axis=1))[:, None]
        if features is None:
            h, probabilities = self._block_selection(self._layer(parameters, 0), h, keys, relative, codes, mask, bias, probabilities_out=True, far=self._far_layer(parameters, 0),
                                                rel=self._rel_layer(parameters, 0, rel_features))
        else:
            h, probabilities = self._block_selection(self._layer(parameters, 0), h, keys, relative, codes, mask, bias, probabilities_out=True,
                                                pose=(features,) + self._pose_layer(parameters, 0), far=self._far_layer(parameters, 0),
                                                rel=self._rel_layer(parameters, 0, rel_features))
        if self.attention_score_mode or self.fifo:
            extra = probabilities[:, 0, : self.memory_length]
        key_age = jnp.concatenate((age, jnp.zeros((rows, 1), age.dtype)), axis=1)[:, None] if self.age_head else None
        stacked = self._stacked_layers(parameters)

        def body(layer, carry):
            h, frame = carry[:2]
            p = jax.tree.map(lambda stack: stack[layer], stacked)
            frame = frame.at[:, layer].set(h[:, 0])
            layer_cache = jax.lax.dynamic_index_in_dim(cache, layer, axis=1, keepdims=False)
            if features is None:
                h, last = self._block_selection(p, h, jnp.concatenate((layer_cache, h), axis=1), relative, codes, mask, bias, probabilities_out=self.age_head,
                                           far=self._far_layer(parameters, layer), rel=self._rel_layer(parameters, layer, rel_features))
            else:
                h, last = self._block_selection(p, h, jnp.concatenate((layer_cache, h), axis=1), relative, codes, mask, bias,
                                           probabilities_out=self.age_head, pose=(features,) + self._pose_layer(parameters, layer), far=self._far_layer(parameters, layer),
                                           rel=self._rel_layer(parameters, layer, rel_features))
            return (h, frame, self._age_stats(last, key_age)) if self.age_head else (h, frame)

        if not self.age_head:
            h, frame = jax.lax.fori_loop(1, self.num_layers, body, (h, frame))
            return linear(parameters, "down_projection", layer_norm(parameters, "final_norm", h))[:, 0], frame, extra
        h, frame, stats = jax.lax.fori_loop(1, self.num_layers, body, (h, frame, self._age_stats(probabilities, key_age)))
        memory = linear(parameters, "down_projection", layer_norm(parameters, "final_norm", h))[:, 0]
        return memory + self._age_read(parameters, stats[:, 0]).astype(memory.dtype), frame, extra

    def step(self, parameters, x, hidden, trailing=None, pose_step=None):
        batch = x.shape[0]
        flags, held, counter, head, rho, _, _, is_camera_frame, order, capacities, branch, entry = self._dilated_schedule(hidden)
        n, tau, attention_score = self._selection_columns(hidden)
        age = jnp.maximum(jnp.round(n)[:, None] + 1.0 - jnp.round(tau), 0).astype(jnp.int32)
        pose = None
        if self.pose_code:
            # The learned odometer's step moves all pose tags into the robot's current frame
            if pose_step is None:
                raise ValueError("txl_pose_code: the step needs the side odometer's own-step estimate (JaxNetwork._forward_all passes it)")
            pose = pose_advance(self._pose_columns(hidden).astype(jnp.float32), jax.lax.stop_gradient(pose_step.astype(jnp.float32)))
            pose = pose * (flags > 0.5)[:, None, :].astype(jnp.float32)
        with_pose = (lambda take: ()) if pose is None else (lambda take: (take(pose),))

        def run_with(capacity):
            def run(operands):
                x, hidden = operands
                if capacity == batch:
                    chunks = 4 if batch % 4 == 0 else 1
                    rows = batch // chunks
                    shapes = jax.eval_shape(lambda *operands: self._rows(parameters, *operands), x[:rows], self._cache_view(hidden)[:rows], flags[:rows], age[:rows],
                                            *with_pose(lambda array: array[:rows]))

                    def body(index, outputs):
                        start = index * rows
                        results = self._rows(parameters, jax.lax.dynamic_slice_in_dim(x, start, rows, axis=0),
                                             self._rows_by_entry(hidden, start + jnp.arange(rows), jax.lax.dynamic_slice_in_dim(entry, start, rows, axis=0)),
                                             jax.lax.dynamic_slice_in_dim(flags, start, rows, axis=0), jax.lax.dynamic_slice_in_dim(age, start, rows, axis=0),
                                             *with_pose(lambda array: jax.lax.dynamic_slice_in_dim(array, start, rows, axis=0)))
                        return tuple(jax.lax.dynamic_update_slice_in_dim(output, result, start, axis=0) for output, result in zip(outputs, results))

                    initial = tuple(jnp.zeros((batch,) + shape.shape[1:], shape.dtype) for shape in shapes)
                    return body(0, initial) if chunks == 1 else jax.lax.fori_loop(0, chunks, body, initial)
                index = order[:capacity]
                results = self._rows(parameters, x[index], self._rows_by_entry(hidden, index, entry[index]), flags[index], age[index],
                                     *with_pose(lambda array: array[index]))
                return tuple(jnp.zeros((batch,) + result.shape[1:], dtype=result.dtype).at[index].set(result) for result in results)

            return run

        memory, frame, extra = jax.lax.switch(branch, [run_with(capacity) for capacity in capacities], (x, hidden))
        return self._selection_push(hidden, memory, frame, extra, is_camera_frame, flags, held, counter, head, rho, n, tau, attention_score, age, trailing, pose)

    def _selection_push(self, hidden, memory, frame, extra, is_camera_frame, flags, held, counter, head, rho, n, tau, attention_score, age, trailing, pose=None):
        batch = hidden.shape[0]
        layers, entries, width, long_term_length, recent_length, stride = self.num_layers, self.memory_length, self.d_model, self.long_term_length, self.recent_length, self.long_term_stride
        split = layers * entries * width
        # The oldest recent entry leaves, and the new entry takes its place in the ring
        recent_entry = long_term_length + head
        departing = self._cache_view(hidden)[jnp.arange(batch), :, recent_entry]
        valid = flags > 0.5
        leaves = is_camera_frame & valid[:, long_term_length]
        n_query = jnp.round(n) + 1.0
        tau_index = jnp.round(tau)
        if self.fifo:
            score, empty_score = -age.astype(jnp.float32), -jnp.inf
        elif self.scored:
            score, empty_score = self._priority(extra, tau_index, age.astype(jnp.float32)), 0.0
        else:
            # Decay the attention scores and add the new attention weights
            attention_score = jnp.where(is_camera_frame[:, None] & valid, self.gamma * attention_score + extra, attention_score)
            score, empty_score = attention_score, -jnp.inf
        replaced_entry, replaced_entry_score = self._replaced_entry(valid[:, :long_term_length], score[:, :long_term_length], tau_index[:, :long_term_length], age[:, :long_term_length], empty_score)
        # The leaving entry replaces a long-term entry only if its own score is higher
        enters = leaves & (score[:, long_term_length] > replaced_entry_score)
        chosen = enters[:, None] & (jnp.arange(long_term_length)[None, :] == replaced_entry[:, None])
        one = jnp.ones((batch, 1), dtype=flags.dtype)
        next_flags = jnp.concatenate((jnp.where(chosen, 1.0, flags[:, :long_term_length]).astype(flags.dtype),
                                      jnp.where(is_camera_frame[:, None], jnp.concatenate((flags[:, long_term_length + 1 :], one), axis=1), flags[:, long_term_length:])), axis=1)
        next_tau = jnp.concatenate((jnp.where(chosen, tau_index[:, long_term_length : long_term_length + 1], tau[:, :long_term_length]),
                                    jnp.where(is_camera_frame[:, None], jnp.concatenate((tau[:, long_term_length + 1 :], n_query[:, None]), axis=1), tau[:, long_term_length:])), axis=1)
        memory = jnp.where(is_camera_frame[:, None], memory, held)
        next_counter = self._encode(jnp.where(is_camera_frame, 1.0, counter + 1), jnp.where(is_camera_frame, (head + 1) % recent_length, head))
        next_n = jnp.where(is_camera_frame, n_query, n)
        next_rho = self._departure_phase(next_n)
        parts = [next_flags, memory.astype(hidden.dtype), next_counter[:, None].astype(hidden.dtype), next_rho[:, None].astype(hidden.dtype),
                 next_n[:, None].astype(hidden.dtype), next_tau.astype(hidden.dtype)]
        if self.attention_score_mode:
            zero = jnp.zeros((batch, 1), dtype=attention_score.dtype)
            parts.append(jnp.concatenate((jnp.where(chosen, attention_score[:, long_term_length : long_term_length + 1], attention_score[:, :long_term_length]),
                                          jnp.where(is_camera_frame[:, None], jnp.concatenate((attention_score[:, long_term_length + 1 :], zero), axis=1), attention_score[:, long_term_length:])), axis=1).astype(hidden.dtype))
        if pose is not None:
            # Each pose tag moves with its entry
            none = jnp.zeros((batch, 3, 1), dtype=pose.dtype)
            next_pose = jnp.concatenate((jnp.where(chosen[:, None, :], pose[:, :, long_term_length : long_term_length + 1], pose[:, :, :long_term_length]),
                                         jnp.where(is_camera_frame[:, None, None], jnp.concatenate((pose[:, :, long_term_length + 1 :], none), axis=2), pose[:, :, long_term_length:])), axis=2)
            parts.append((next_pose * (next_flags > 0.5)[:, None, :].astype(pose.dtype)).reshape(batch, -1).astype(hidden.dtype))
        if trailing is not None:
            parts.append(trailing.astype(hidden.dtype))
        next_tail = jnp.concatenate(parts, axis=-1)
        # One scatter writes the new entry, the leaving entry and the rest of the state.
        # A row index of batch is out of range, and mode "drop" skips that write.
        offsets = (jnp.arange(layers) * (entries * width))[None, :, None] + jnp.arange(width)[None, None, :]
        frame_rows = jnp.where(is_camera_frame, jnp.arange(batch), batch)
        kept_rows = jnp.where(enters, jnp.arange(batch), batch)
        frame_columns = offsets + (recent_entry * width)[:, None, None]
        kept_columns = offsets + (replaced_entry * width)[:, None, None]
        tail_width = next_tail.shape[1]
        rows = jnp.concatenate((jnp.broadcast_to(frame_rows[:, None, None], frame_columns.shape).reshape(-1),
                                jnp.broadcast_to(kept_rows[:, None, None], kept_columns.shape).reshape(-1),
                                jnp.broadcast_to(jnp.arange(batch)[:, None], (batch, tail_width)).reshape(-1)))
        columns = jnp.concatenate((frame_columns.reshape(-1), kept_columns.reshape(-1),
                                   (split + jnp.broadcast_to(jnp.arange(tail_width)[None, :], (batch, tail_width))).reshape(-1)))
        values = jnp.concatenate((frame.astype(hidden.dtype).reshape(-1), departing.astype(hidden.dtype).reshape(-1), next_tail.reshape(-1)))
        return memory, hidden.at[rows, columns].set(values, mode="drop")

    def peek(self, parameters, x, hidden, dones=None, buffer=None, pose_step=None):
        if pose_step is None:
            return super().peek(parameters, x, hidden, dones, buffer)
        assert buffer is None, "FORGET_ME_NOT has no rollout buffer"
        if dones is not None:
            hidden = self.reset_state(hidden, dones)
        return self.step(parameters, x, hidden, pose_step=pose_step)[0]

    def logical(self, hidden):
        base = self._logical_dilated(hidden)[:, : self.own_state_dim]
        return jnp.concatenate((base, hidden[:, self.own_state_dim :]), axis=-1)

    def sequence(self, parameters, x, dones, hidden, pose_steps=None):
        if self.pose_code:
            import os

            if pose_steps is None:
                raise ValueError("txl_pose_code: the segment needs the side odometer's own-step estimates (JaxNetwork._forward_all passes them)")
            if int(os.environ.get("HOLOSOMA_CORE_WORLD_GROUPS", "0") or 0) > 1:
                raise NotImplementedError("txl_pose_code: not with HOLOSOMA_CORE_WORLD_GROUPS (the own steps are not split by group)")
            return self._sequence_selection(parameters, x, dones, hidden, pose_steps)
        if self._replay_mask_stream is not None:
            import os

            if int(os.environ.get("HOLOSOMA_CORE_WORLD_GROUPS", "0") or 0) > 1:
                raise NotImplementedError("txl_replay_masks: not with HOLOSOMA_CORE_WORLD_GROUPS (the decisions are not split by group)")
            return self._sequence_selection(parameters, x, dones, hidden)
        if world_groups is not None:
            return world_groups(self._sequence_selection, parameters, x, dones, hidden)
        return self._sequence_selection(parameters, x, dones, hidden)

    def _sequence_selection(self, parameters, x, dones, hidden, pose_steps=None):
        steps, batch = x.shape[:2]
        layers, entries, width = self.num_layers, self.memory_length, self.d_model
        long_term_length, recent_length, stride = self.long_term_length, self.recent_length, self.long_term_stride
        n0, tau0, usage0 = self._selection_columns(hidden)
        base = self._logical_dilated(hidden)
        split = layers * entries * width
        cache = jax.lax.stop_gradient(base[:, :split].reshape(batch, layers, entries, width))
        flags = base[:, split : split + entries] > 0.5
        start = split + entries
        held = base[:, start : start + self.memory_dim]
        counter = jnp.clip(jnp.round(base[:, start + self.memory_dim]), 0, self.frame_stride)
        n0 = jnp.round(n0).astype(jnp.int32)
        tau0 = jnp.round(tau0).astype(jnp.int32)
        long_term_cache, recent_cache = cache[:, :, :long_term_length], cache[:, :, long_term_length:]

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
        valid_query = entry_valid.T
        j = jnp.arange(frame_count)[None, :]
        changes = entry_episode != jnp.concatenate((jnp.zeros((batch, 1), dtype=entry_episode.dtype), entry_episode[:, :-1]), axis=1)
        first_entry = jax.lax.cummax(jnp.where(changes, j, -1), axis=1)
        iota = jnp.where(entry_episode == 0, n0[:, None] + 1 + j, j - first_entry + 1)

        # Keys J: C long-term entries, then K recent entries, then the N new entries of the sequence
        keys_n = long_term_length + recent_length + frame_count
        key_tau = jnp.concatenate((tau0, iota), axis=1)
        key_episode = jnp.concatenate((jnp.zeros((batch, entries), dtype=entry_episode.dtype), entry_episode), axis=1)
        key_valid = jnp.concatenate((flags, valid_query), axis=1)
        delta = iota[:, :, None] - key_tau[:, None, :]
        same = key_valid[:, None, :] & (key_episode[:, None, :] == entry_episode[:, :, None])
        # Query j sees the recent entries at the positions j to K + j
        position = jnp.arange(keys_n)[None, :] - long_term_length
        recent_key = same & (position[:, None, :] >= j[:, :, None]) & (position[:, None, :] <= recent_length + j[:, :, None])
        age = jnp.maximum(delta, 0)
        codes = self._codes(age)
        relative = self._relative_codes()
        features = None
        if self.pose_code:
            # Pose tag of every key in the frame of every query, from the learned odometer's steps
            own = jax.lax.stop_gradient(pose_steps.astype(jnp.float32))
            heading = jnp.cumsum(own[:, :, 2], axis=0)
            before = jnp.concatenate((jnp.zeros((1, batch), jnp.float32), heading[:-1]), axis=0)
            chain_x = jnp.cumsum(jnp.cos(before) * own[:, :, 0] - jnp.sin(before) * own[:, :, 1], axis=0)
            chain_y = jnp.cumsum(jnp.sin(before) * own[:, :, 0] + jnp.cos(before) * own[:, :, 1], axis=0)
            frame_x, frame_y, frame_yaw = (jnp.take_along_axis(chain, entry_index, axis=0).T for chain in (chain_x, chain_y, heading))
            state_pose = self._pose_columns(hidden).astype(jnp.float32)
            key_x = jnp.concatenate((state_pose[:, 0], frame_x), axis=1)
            key_y = jnp.concatenate((state_pose[:, 1], frame_y), axis=1)
            key_yaw = jnp.concatenate((state_pose[:, 2], frame_yaw), axis=1)
            pair_x, pair_y = key_x[:, None, :] - frame_x[:, :, None], key_y[:, None, :] - frame_y[:, :, None]
            query_cos, query_sin = jnp.cos(frame_yaw)[:, :, None], jnp.sin(frame_yaw)[:, :, None]
            features = pose_features(query_cos * pair_x + query_sin * pair_y, query_cos * pair_y - query_sin * pair_x,
                                     key_yaw[:, None, :] - frame_yaw[:, :, None], self.pose_tag)
        h0 = jnp.swapaxes(linear(parameters, "embedding", frames), 0, 1)
        x0 = jnp.concatenate((cache[:, 0], h0), axis=1)
        rel_features = self._rel_features(parameters, x0, age) if self.age_rel else None
        # A stop gradient keeps the loss of the learned score out of the memory backbone
        persistence = (self._persistence(parameters, jax.lax.stop_gradient(x0) if self.regress else x0) if self.scored else None)

        # Selection of entries: one scan step per new entry, without gradient
        departs = key_valid[:, long_term_length : long_term_length + frame_count] & (key_episode[:, long_term_length : long_term_length + frame_count] == entry_episode) & valid_query
        new_episode = changes & valid_query
        key_index = jnp.arange(keys_n)[None, :]
        if self.fifo:
            scan_logits = jnp.zeros((frame_count, batch, 1, 1), jnp.float32)
        elif self.scored:
            persistence_sg = jax.lax.stop_gradient(persistence)
            scan_logits = jnp.zeros((frame_count, batch, 1, 1), jnp.float32)
        else:
            p0 = self._layer(parameters, 0)
            normalized = layer_norm(p0, "attention_norm", h0)
            keys_input = layer_norm(p0, "attention_norm", x0)
            q = linear(p0, "q_proj", normalized).reshape(batch, frame_count, self.num_heads, self.head_dim)
            k = linear(p0, "k_proj", keys_input).reshape(batch, keys_n, self.num_heads, self.head_dim)
            r_codes = linear(p0, "r_proj", relative)
            far0 = self._far_layer(parameters, 0)
            if far0 is not None:
                r_codes = r_codes + far0.astype(r_codes.dtype)
            r = r_codes.reshape(-1, self.num_heads, self.head_dim)
            content = jnp.einsum("bthd,bjhd->bhtj", q + p0["content_bias"], k)
            by_code = jnp.einsum("bthd,khd->bhtk", q + p0["position_bias"], r)
            position = jnp.take_along_axis(by_code, jnp.broadcast_to(codes[:, None], (batch, self.num_heads) + codes.shape[1:]), axis=3)
            if rel_features is not None:
                position = position + self._rel_position(q, p0["position_bias"], self._rel_layer(parameters, 0, rel_features)).astype(position.dtype)
            if features is None:
                scan_logits = jnp.moveaxis(jax.lax.stop_gradient((content + position) * self.head_dim**-0.5), 2, 0)
            else:
                pose_w, pose_v, _ = self._pose_layer(parameters, 0)
                coefficients = jnp.einsum("bthd,hdf->bthf", q + pose_v, pose_w.reshape(self.num_heads, self.head_dim, -1))
                scan_logits = jnp.moveaxis(jax.lax.stop_gradient((content + position + jnp.einsum("bthf,btjf->bhtj", coefficients, features))
                                                                 * self.head_dim**-0.5), 2, 0)

        # Carry: in_set [B, J] marks the long-term entries, entry_key [B, C] is their key index or -1
        initial_set = jnp.concatenate((flags[:, :long_term_length], jnp.zeros((batch, recent_length + frame_count), bool)), axis=1)
        initial_entries = jnp.broadcast_to(jnp.arange(long_term_length, dtype=jnp.int32)[None, :], (batch, long_term_length))
        initial_attention_score = jnp.concatenate((usage0, jnp.zeros((batch, frame_count), jnp.float32)), axis=1) if self.attention_score_mode \
            else jnp.zeros((batch, keys_n), jnp.float32)
        key_tau_f = key_tau.astype(jnp.float32)
        stream = self._replay_mask_stream
        if stream is not None:
            if tuple(stream.shape) != (steps, batch):
                raise ValueError(f"txl_replay_masks: the stored decisions are {tuple(stream.shape)}, the segment {(steps, batch)}")
            print(f"FORGET_ME_NOT keep replay: a segment of {steps} steps x {batch} worlds applies the rollout's stored decisions", flush=True)
            stored = jnp.where(entry_valid, jnp.take_along_axis(stream.astype(jnp.int32), entry_index, axis=0), -1)

        def body(carry, inputs):
            in_set, entry_key, occupied, attention_score = carry
            index, fresh, query_ok, query_iota, recent_row, depart, logits = inputs[:7]
            kept_entry = inputs[7] if stream is not None else None
            in_set = jnp.where(fresh[:, None], False, in_set)
            entry_key = jnp.where(fresh[:, None], -1, entry_key)
            occupied = jnp.where(fresh[:, None], False, occupied)
            membership = in_set
            present = recent_row | in_set
            key_age = jnp.maximum(query_iota[:, None] - key_tau, 0)
            if self.fifo:
                score, empty_score = -key_age.astype(jnp.float32), -jnp.inf
            elif self.scored:
                score, empty_score = self._priority(persistence_sg, key_tau_f, key_age.astype(jnp.float32)), 0.0
            else:
                probabilities = jnp.mean(jax.nn.softmax(jnp.where(present[:, None, :], logits, MASKED_SCORE), axis=-1), axis=1)
                cached = present & (key_index != long_term_length + recent_length + index)
                attention_score = jnp.where(query_ok[:, None] & cached, self.gamma * attention_score + probabilities, attention_score)
                score, empty_score = attention_score, -jnp.inf
            held_key = jnp.maximum(entry_key, 0)
            replaced_entry, replaced_entry_score = self._replaced_entry(occupied, jnp.take_along_axis(score, held_key, axis=1), jnp.take_along_axis(key_tau_f, held_key, axis=1),
                                                jnp.take_along_axis(key_age, held_key, axis=1), empty_score)
            departing = long_term_length + index
            enters = depart & (score[:, departing] > replaced_entry_score)
            if stream is not None:
                # The replay masks of the rollout replace the recomputed selection
                enters = depart & (kept_entry >= 0)
                replaced_entry = jnp.maximum(kept_entry, 0)
            chosen = enters[:, None] & (jnp.arange(long_term_length)[None, :] == replaced_entry[:, None])
            evicted = jnp.take_along_axis(entry_key, replaced_entry[:, None], axis=1)[:, 0]
            evicted_live = jnp.take_along_axis(occupied, replaced_entry[:, None], axis=1)[:, 0]
            in_set = jnp.where((enters & evicted_live)[:, None] & (key_index == evicted[:, None]), False, in_set)
            in_set = jnp.where(enters[:, None] & (key_index == departing), True, in_set)
            entry_key = jnp.where(chosen, departing, entry_key)
            occupied = occupied | chosen
            return (in_set, entry_key, occupied, attention_score), membership

        inputs = (jnp.arange(frame_count), new_episode.T, valid_query.T, iota.T, jnp.swapaxes(recent_key, 0, 1), departs.T, scan_logits)
        if stream is not None:
            inputs = inputs + (stored,)
        (_, final_entries, _, final_attention_score), membership = jax.lax.scan(body, (initial_set, initial_entries, flags[:, :long_term_length], initial_attention_score), inputs)
        mask = recent_key | jnp.swapaxes(membership, 0, 1)
        bias = self._decay_bias(persistence[:, None, :], age.astype(jnp.float32)) if self.learned else None

        h = h0
        layer_inputs = []
        attention0 = None
        for layer in range(layers):
            layer_inputs.append(h)
            keys = jnp.concatenate((cache[:, layer], h), axis=1)
            if features is None:
                h, probabilities = self._block_selection(self._layer(parameters, layer), h, keys, relative, codes, mask, bias,
                                                    probabilities_out=(self.regress and layer == 0) or (self.age_head and layer == layers - 1), far=self._far_layer(parameters, layer),
                                                    rel=self._rel_layer(parameters, layer, rel_features))
            else:
                h, probabilities = self._block_selection(self._layer(parameters, layer), h, keys, relative, codes, mask, bias,
                                                    probabilities_out=(self.regress and layer == 0) or (self.age_head and layer == layers - 1), pose=(features,) + self._pose_layer(parameters, layer), far=self._far_layer(parameters, layer),
                                                    rel=self._rel_layer(parameters, layer, rel_features))
            if self.regress and layer == 0:
                attention0 = probabilities
        readout = jnp.swapaxes(linear(parameters, "down_projection", layer_norm(parameters, "final_norm", h)), 0, 1)
        if self.age_head:
            readout = readout + jnp.swapaxes(self._age_read(parameters, self._age_stats(probabilities, age)), 0, 1).astype(readout.dtype)
        if self.regress:
            readout = readout + _aux_inject(self._regress_loss(persistence, attention0, mask, age, valid_query)).astype(readout.dtype)
        layer_inputs = jnp.stack(layer_inputs, axis=1)

        # Each time step reads the memory readout of its latest camera frame
        latest = jnp.maximum(count - 1, 0)
        memory = jnp.take_along_axis(readout, jnp.broadcast_to(latest[:, :, None], (steps, batch, self.memory_dim)), axis=0)
        fresh = (count > 0) & (jnp.take_along_axis(entry_step, latest, axis=0) >= origin)
        memory = jnp.where(fresh[:, :, None], memory, jnp.where((origin >= 1)[:, :, None], 0.0, held[None]))

        # State after the sequence, entries of an ended episode are zero
        final_episode = jnp.sum(done.astype(jnp.int32), axis=0)
        live_key = (key_episode == final_episode[:, None]) & jnp.concatenate((jnp.ones((batch, entries), bool), valid_query), axis=1)
        raw_flags = jnp.concatenate((base[:, split : split + entries], jnp.ones((batch, frame_count), base.dtype)), axis=1)
        raw_tau = jnp.concatenate((hidden[:, self.own_state_dim + 1 : self.own_state_dim + 1 + entries], iota.astype(hidden.dtype)), axis=1)
        written = final_entries >= long_term_length
        long_term_take = jnp.maximum(final_entries, 0)
        window = long_term_length + count[-1][:, None] + jnp.arange(recent_length)[None, :]
        take = jnp.concatenate((long_term_take, window), axis=1)
        ok = jnp.take_along_axis(live_key, take, axis=1) & jnp.concatenate((final_entries >= 0, jnp.ones((batch, recent_length), bool)), axis=1)
        timeline_all = jnp.concatenate((cache, layer_inputs), axis=2)
        next_cache = jnp.take_along_axis(timeline_all, jnp.broadcast_to(take[:, None, :, None], (batch, layers, entries, width)), axis=2) * ok[:, None, :, None].astype(timeline_all.dtype)
        written_all = jnp.concatenate((written, jnp.zeros((batch, recent_length), bool)), axis=1)
        next_flags = jnp.where(ok, jnp.where(written_all, 1.0, jnp.take_along_axis(raw_flags, take, axis=1)), 0.0).astype(memory.dtype)
        next_tau = jnp.where(ok, jnp.where(written_all, jnp.take_along_axis(key_tau_f, take, axis=1), jnp.take_along_axis(raw_tau, take, axis=1)), 0.0).astype(memory.dtype)
        no_frame = count[-1] == 0
        newest_ok = jnp.take_along_axis(live_key & key_valid, window[:, -1:], axis=1)[:, 0]
        next_n = jnp.where(no_frame & (final_episode == 0), hidden[:, self.own_state_dim],
                           jnp.where(newest_ok & ~no_frame, jnp.take_along_axis(key_tau_f, window[:, -1:], axis=1)[:, 0], 0.0)).astype(memory.dtype)
        next_n = jnp.where(no_frame & (final_episode > 0), 0.0, next_n)
        next_rho = self._departure_phase(next_n)
        alive = (~done[-1]).astype(memory.dtype)
        next_counter = ((relative_step[-1] % self.frame_stride) + 1).astype(memory.dtype) * alive
        parts = [next_cache.reshape(batch, -1), next_flags, memory[-1] * alive[:, None], next_counter[:, None], next_rho[:, None].astype(memory.dtype),
                 next_n[:, None], next_tau]
        if self.attention_score_mode:
            parts.append(jnp.where(ok, jnp.take_along_axis(final_attention_score, take, axis=1), 0.0).astype(memory.dtype))
        if self.pose_code:
            # Pose tags of the entries in the robot's frame after the last time step
            last_x, last_y, last_yaw = chain_x[-1][:, None], chain_y[-1][:, None], heading[-1][:, None]
            end_x, end_y = jnp.take_along_axis(key_x, take, axis=1) - last_x, jnp.take_along_axis(key_y, take, axis=1) - last_y
            end_yaw = jnp.remainder(jnp.take_along_axis(key_yaw, take, axis=1) - last_yaw + math.pi, 2.0 * math.pi) - math.pi
            end = jnp.stack((jnp.cos(last_yaw) * end_x + jnp.sin(last_yaw) * end_y, jnp.cos(last_yaw) * end_y - jnp.sin(last_yaw) * end_x, end_yaw), axis=1)
            parts.append((end * (next_flags > 0.5)[:, None, :].astype(end.dtype)).reshape(batch, -1).astype(memory.dtype))
        return memory, jnp.concatenate(parts, axis=-1)
