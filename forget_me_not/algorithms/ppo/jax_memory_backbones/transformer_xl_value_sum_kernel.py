"""Pallas kernel for the attention-weighted sum over the stored values of the memory backbone."""

from __future__ import annotations

import jax
import jax.numpy as jnp

WARPS = 4


def _pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def _pallas(interpret):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    return pl, plgpu, ({} if interpret else {"compiler_params": plgpu.CompilerParams(num_warps=WARPS, num_stages=1)})


def _load(plgpu, ref, index, mask, interpret):
    if interpret:
        return jnp.where(mask, ref[jnp.where(mask, index, 0)], 0).astype(ref.dtype)
    return plgpu.load(ref.at[index], mask=mask, other=0)


def _store(plgpu, ref, index, value, mask, interpret):
    if interpret:
        # Masked lanes are written to the spare last element of the output
        ref[jnp.where(mask, index, ref.shape[0] - 1)] = value.astype(ref.dtype)
        return
    plgpu.store(ref.at[index], value.astype(ref.dtype), mask=mask)


def applies(v_entries, probabilities) -> bool:
    return v_entries.dtype == jnp.float32 and probabilities.dtype == jnp.float32 and v_entries.ndim == 4


def attended(v_entries: jax.Array, rows: jax.Array, layer: jax.Array, probabilities: jax.Array, heads: int, head_dim: int,
             interpret: bool | None = None) -> jax.Array:
    """Return the attention-weighted sum of the stored values per row and head. Shape [C, H, Dh].
    v_entries [B, L, M, H * Dh], rows [C], layer (), probabilities [C, H, M]."""
    if interpret is None:
        interpret = jax.default_backend() != "gpu"
    batch, layers, entries, width = v_entries.shape
    count = rows.shape[0]
    if width != heads * head_dim or probabilities.shape != (count, heads, entries):
        raise ValueError(f"txl_vsum_kernel: shapes {v_entries.shape}, {probabilities.shape} for {heads} x {head_dim}")
    sb, db = _pow2(entries), _pow2(head_dim)
    pl, plgpu, params = _pallas(interpret)
    meta = jnp.stack([jnp.asarray(layer, jnp.int32), jnp.asarray(0, jnp.int32)])

    def kernel(v_ref, p_ref, rows_ref, meta_ref, out_ref):
        c, h = pl.program_id(0), pl.program_id(1)
        two = jnp.arange(2, dtype=jnp.int32)
        # A scalar is loaded as two lanes with the second lane masked
        row = jnp.sum(_load(plgpu, rows_ref, c + two, two < 1, interpret))
        lay = jnp.sum(_load(plgpu, meta_ref, two, two < 1, interpret))
        j = jnp.arange(sb, dtype=jnp.int32)
        d = jnp.arange(db, dtype=jnp.int32)
        in_j, in_d = j < entries, d < head_dim
        p = _load(plgpu, p_ref, (c * heads + h) * entries + j, in_j, interpret)
        index = ((row * layers + lay) * entries + j[:, None]) * width + h * head_dim + d[None, :]
        v = _load(plgpu, v_ref, index, in_j[:, None] & in_d[None, :], interpret)
        total = jnp.sum(p[:, None] * v, axis=0)
        _store(plgpu, out_ref, (c * heads + h) * head_dim + d, total, in_d, interpret)

    size = count * heads * head_dim
    out = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((size + int(interpret),), jnp.float32), grid=(count, heads),
                         interpret=interpret, **params)(v_entries.reshape(-1), probabilities.reshape(-1), rows.astype(jnp.int32), meta)
    return out[:size].reshape(count, heads, head_dim)
