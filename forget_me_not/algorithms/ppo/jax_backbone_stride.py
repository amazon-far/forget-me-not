from __future__ import annotations

import math
import os

import jax
import jax.numpy as jnp

from forget_me_not.algorithms.ppo.jax_memory import JaxMemoryBackbone

STRIDE_ALL_WORLDS = "HOLOSOMA_CORE_STRIDE_ALL"  # 1 = step the memory backbone on all environments


class JaxStridedBackbone(JaxMemoryBackbone):
    """Run the memory backbone every backbone_frame_stride time steps and hold its readout between."""

    def __init__(self, module, options, inner):
        super().__init__(module, options)
        self.inner = inner
        self.frame_stride = int(module.backbone_frame_stride)
        assert self.frame_stride > 1, "JaxStridedBackbone is the stride > 1 form only"
        self.backbone_dim = int(module.backbone_state_dim)
        self.inner_name = type(inner).__name__

    def _split(self, hidden):
        """Split hidden [B, backbone_dim + memory_dim + 1] into state, held readout and step counter."""
        backbone = hidden[:, : self.backbone_dim]
        held = hidden[:, self.backbone_dim : self.backbone_dim + self.memory_dim]
        counter = jnp.clip(jnp.round(hidden[:, self.backbone_dim + self.memory_dim]), 0, self.frame_stride)
        return backbone, held, counter

    def _pack(self, backbone, held, counter, dtype):
        return jnp.concatenate((backbone.astype(dtype), held.astype(dtype), counter[:, None].astype(dtype)), axis=-1)

    def _capacities(self, batch):
        if os.environ.get(STRIDE_ALL_WORLDS, "0") == "1":
            return [batch]
        share = -(-batch // self.frame_stride)
        return sorted({min(batch, math.ceil(share * factor)) for factor in (1.25, 2.0, 3.0)} | {batch})

    def _due_step(self, parameters, x, backbone, is_camera_frame):
        """Step the memory backbone only on the environments that are due."""
        batch = x.shape[0]
        capacities = self._capacities(batch)
        if len(capacities) == 1:
            return self.inner.step(parameters, x, backbone)
        order = jnp.argsort(jnp.where(is_camera_frame, 0, 1))
        branch = sum((jnp.sum(is_camera_frame) > capacity).astype(jnp.int32) for capacity in capacities[:-1])

        def run_with(capacity):
            def run(operands):
                x, backbone = operands
                if capacity == batch:
                    return self.inner.step(parameters, x, backbone)
                index = order[:capacity]
                memory, next_backbone = self.inner.step(parameters, x[index], backbone[index])
                return (jnp.zeros((batch, memory.shape[-1]), dtype=memory.dtype).at[index].set(memory),
                        backbone.astype(next_backbone.dtype).at[index].set(next_backbone))

            return run

        return jax.lax.switch(branch, [run_with(capacity) for capacity in capacities], (x, backbone))

    def step(self, parameters, x, hidden):
        backbone, held, counter = self._split(hidden)
        is_camera_frame = counter >= self.frame_stride
        memory, next_backbone = self._due_step(parameters, x, backbone, is_camera_frame)
        memory = jnp.where(is_camera_frame[:, None], memory, held.astype(memory.dtype))
        next_backbone = jnp.where(is_camera_frame[:, None], next_backbone, backbone.astype(next_backbone.dtype))
        next_counter = jnp.where(is_camera_frame, 1.0, counter + 1.0)
        return memory, self._pack(next_backbone, memory, next_counter, hidden.dtype)

    def _schedule(self, dones, counter):
        """Return each episode's first step, the step in the episode, the due mask and due steps."""
        steps = dones.shape[0]
        step = jnp.arange(steps)[:, None]
        resets = jnp.concatenate((-counter.astype(jnp.int32)[None], jnp.where(dones[:-1], step[1:], -steps - 1)), axis=0)
        origin = jax.lax.cummax(resets, axis=0)
        relative = step - origin
        is_camera_frame = (relative >= 1) & (relative % self.frame_stride == 0)
        entries = steps // self.frame_stride + 1
        entry_step = jnp.sort(jnp.where(is_camera_frame, step, steps), axis=0)[:entries]
        return origin, relative, is_camera_frame, entry_step

    def frame_steps(self, dones, hidden):
        """Return the time steps at which sequence reads its input, [steps // stride + 1, B]."""
        steps = dones.shape[0]
        _, _, _, entry_step = self._schedule(dones, self._split(hidden)[2])
        return jnp.minimum(entry_step, steps - 1)

    def segment_length(self, entries):
        return int(getattr(self.inner, "segment_length", lambda n: n)(entries))

    def sequence(self, parameters, x, dones, hidden):
        steps, batch = dones.shape
        backbone, held, counter = self._split(hidden)
        origin, relative, is_camera_frame, entry_step = self._schedule(dones, counter)
        entries = entry_step.shape[0]
        length = max(self.segment_length(entries), entries)
        # Pad the backbone steps to a segment length that the memory backbone accepts
        if length > entries:
            entry_step = jnp.concatenate((entry_step, jnp.full((length - entries, batch), steps, dtype=entry_step.dtype)), axis=0)
        valid = entry_step < steps
        entry_index = jnp.minimum(entry_step, steps - 1)
        frames = jnp.take_along_axis(x, jnp.broadcast_to(entry_index[:, :, None], (length, batch, x.shape[-1])), axis=0)
        # A done between two backbone steps ends the episode of the earlier one
        before = jnp.concatenate((jnp.zeros((1, batch), dtype=jnp.int32), jnp.cumsum(dones.astype(jnp.int32), axis=0)), axis=0)
        next_step = jnp.concatenate((entry_step[1:], jnp.full((1, batch), steps, dtype=entry_step.dtype)), axis=0)
        entry_done = valid & (jnp.take_along_axis(before, next_step, axis=0) > jnp.take_along_axis(before, entry_step, axis=0))
        ended_before = jnp.take_along_axis(before, entry_step[:1], axis=0)[0] > 0
        backbone = backbone * (~ended_before)[:, None].astype(backbone.dtype)
        readout, next_backbone = self.inner.sequence(parameters, frames, entry_done, backbone, valid=valid)
        # Each time step reads the latest memory readout of its episode, else the held one or zeros
        count = jnp.cumsum(is_camera_frame.astype(jnp.int32), axis=0)
        latest = jnp.maximum(count - 1, 0)
        memory = jnp.take_along_axis(readout, jnp.broadcast_to(latest[:, :, None], (steps, batch, readout.shape[-1])), axis=0)
        fresh = (count > 0) & (jnp.take_along_axis(entry_step, latest, axis=0) >= origin)
        memory = jnp.where(fresh[:, :, None], memory, jnp.where((origin >= 1)[:, :, None], 0.0, held[None].astype(memory.dtype)))
        alive = (~dones[-1]).astype(memory.dtype)
        next_counter = ((relative[-1] % self.frame_stride) + 1).astype(memory.dtype) * alive
        return memory, self._pack(next_backbone, memory[-1] * alive[:, None], next_counter, hidden.dtype)
