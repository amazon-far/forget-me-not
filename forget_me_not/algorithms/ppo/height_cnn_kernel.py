"""Pallas kernels of a two-layer 3 x 3 convolution stack with ELU, forward and backward."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

LANES = 128  # batch rows per program
POSITION_GROUPS = 8
WARPS = 4
TAPS = 16  # 9 window taps, padded to 16
# Lanes, position groups and warps per kernel
SETTINGS = {"conv1": (256, 64, 4), "conv2": (128, 64, 8), "second": (64, 64, 2), "first": (64, 64, 2)}


class _Settings:
    def __init__(self, name):
        self.lanes, self.groups, self.warps = SETTINGS.get(name, (LANES, POSITION_GROUPS, WARPS))


def _pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()


def applies(layers, shape) -> bool:
    """Return whether the kernels cover layers [(name, kind, stride), ...] at shape (C, H, W)."""
    kinds = [kind for _, kind, _ in layers]
    if kinds != ["Conv2d", "ELU", "Conv2d", "ELU"] or int(shape[0]) != 1:
        return False
    return all(tuple(layers[i][2]) == (1, 1) for i in (0, 2))


def _div(a, k):
    return jax.lax.div(a, jnp.full_like(a, k))


def _rem(a, k):
    return jax.lax.rem(a, jnp.full_like(a, k))


def _round(x):
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def _elu(z):
    return jnp.where(z > 0, z, jnp.exp(jnp.minimum(z, 0.0)) - 1.0)


def _pallas(interpret):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as plgpu

    return pl, plgpu, (lambda warps: {} if interpret else {"compiler_params": plgpu.CompilerParams(num_warps=warps, num_stages=1)})


def _load(plgpu, ref, index, mask, interpret):
    if interpret:
        return jnp.where(mask, ref[jnp.where(mask, index, 0)], 0).astype(ref.dtype)
    return plgpu.load(ref.at[index], mask=mask, other=0)


def _store(plgpu, ref, index, value, mask, interpret):
    # Interpret mode writes the masked elements to an extra last element
    if interpret:
        ref[jnp.where(mask, index, ref.shape[0] - 1)] = value.astype(ref.dtype)
        return
    plgpu.store(ref.at[index], value.astype(ref.dtype), mask=mask)


def _call(pl, kernel, size, grid, interpret, params, cfg, *operands):
    out = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((size + int(interpret),), jnp.bfloat16), grid=grid, interpret=interpret,
                         **params(cfg.warps))(*operands)
    return out[:size] if interpret else out


def _sums(pl, kernel, shapes, grid, interpret, params, cfg, *operands):
    """Run the kernel and return float32 partial sums per program, [lane blocks, groups, *shape]."""
    spec = lambda shape: pl.BlockSpec((None, None, *shape), lambda i, j: (i, j) + (0,) * len(shape))  # noqa: E731
    return pl.pallas_call(kernel, out_shape=tuple(jax.ShapeDtypeStruct((*grid, *shape), jnp.float32) for shape in shapes), grid=grid,
                          out_specs=tuple(spec(shape) for shape in shapes), interpret=interpret, **params(cfg.warps))(*operands)


class _Geometry:
    def __init__(self, rows, height, width, c1, c2):
        self.rows, self.height, self.width = int(rows), int(height), int(width)
        self.hp, self.wp = self.height + 2, self.width + 2
        self.c1, self.c2 = int(c1), int(c2)
        self.c1p = _pow2(c1)
        self.column_rows = max(16, _pow2(3 * self.c1p))  # kh * c1p + channel
        self.dz_rows = max(16, _pow2(3 * self.c2))  # kh * c2 + o


def _walk(pl, count, body, carry, cfg):
    groups = max(1, min(cfg.groups, count))
    span = -(-count // groups)
    lane = pl.program_id(0) * cfg.lanes + jnp.arange(cfg.lanes, dtype=jnp.int32)
    start = pl.program_id(1) * span

    def step(t, carry):
        return body(start + t, lane, carry)

    return jax.lax.fori_loop(0, span, step, carry), groups


def _grid(pl, rows, count, cfg):
    return (pl.cdiv(rows, cfg.lanes), max(1, min(cfg.groups, count)))


def _conv1(xp, w1m, b1, g, interpret=False):
    """Return the edge-padded first activation, bf16, [(H + 2) * (W + 2) * c1p * rows]."""
    pl, plgpu, params = _pallas(interpret)
    rows, count = g.rows, g.hp * g.wp
    cfg = _Settings("conv1")

    def kernel(x_ref, w_ref, b_ref, out_ref):
        k = jnp.arange(TAPS, dtype=jnp.int32)
        channel = jnp.arange(16, dtype=jnp.int32)
        weights, bias = w_ref[...], b_ref[...][:, None]

        def body(q, lane, carry):
            mask = (lane < rows)[None, :] & (q < count)
            r = jnp.clip(_div(q, g.wp) - 1, 0, g.height - 1)
            c = jnp.clip(_rem(q, g.wp) - 1, 0, g.width - 1)
            source = (r + _div(k, 3)) * g.wp + c + _rem(k, 3)
            x = _load(plgpu, x_ref, source[:, None] * rows + lane[None, :], (k < 9)[:, None] & mask, interpret)
            z = jnp.dot(weights, x, preferred_element_type=jnp.float32) + bias
            _store(plgpu, out_ref, (q * g.c1p + channel)[:, None] * rows + lane[None, :], _elu(_round(z)),
                   (channel < g.c1p)[:, None] & mask, interpret)
            return carry

        _walk(pl, count, body, 0, cfg)

    return _call(pl, kernel, count * g.c1p * rows, _grid(pl, rows, count, cfg), interpret, params, cfg, xp, w1m, b1)


def _rows(pl, count, body, carry, cfg):
    groups = max(1, min(cfg.groups, count))
    span = -(-count // groups)
    lane = pl.program_id(0) * cfg.lanes + jnp.arange(cfg.lanes, dtype=jnp.int32)
    start = pl.program_id(1) * span
    return jax.lax.fori_loop(0, span, lambda t, carry: body(start + t, lane, carry), carry)


def _activation_column(plgpu, a_ref, g, h, c, lane, mask, interpret):
    """Return the window column of the padded first activation at column c, [column_rows, rows]."""
    j = jnp.arange(g.column_rows, dtype=jnp.int32)
    kh, channel = _div(j, g.c1p), _rem(j, g.c1p)
    source = ((h + kh) * g.wp + c) * g.c1p + channel
    return _load(plgpu, a_ref, source[:, None] * g.rows + lane[None, :], (j < 3 * g.c1p)[:, None] & mask, interpret)


def _conv2(a1p, w2c, b2, g, interpret=False):
    """Return the second activation, bf16, [H * W * c2 * rows] with the batch row as last index."""
    pl, plgpu, params = _pallas(interpret)
    rows = g.rows
    cfg = _Settings("conv2")

    def kernel(a_ref, w_ref, b_ref, out_ref):
        o = jnp.arange(16, dtype=jnp.int32)
        weights, bias = (w_ref[0], w_ref[1], w_ref[2]), b_ref[...][:, None]

        def row(h, lane, carry):
            mask = (lane < rows)[None, :] & (h < g.height)
            column = lambda c: _activation_column(plgpu, a_ref, g, h, c, lane, mask, interpret)  # noqa: E731

            def step(w, window):
                left, middle = window
                right = column(w + 2)
                z = bias + sum(jnp.dot(weight, part, preferred_element_type=jnp.float32)
                               for weight, part in zip(weights, (left, middle, right)))
                _store(plgpu, out_ref, ((h * g.width + w) * g.c2 + o)[:, None] * rows + lane[None, :], _elu(_round(z)),
                       (o < g.c2)[:, None] & mask, interpret)
                return middle, right

            jax.lax.fori_loop(0, g.width, step, (column(0), column(1)))
            return carry

        _rows(pl, g.height, row, 0, cfg)

    return _call(pl, kernel, g.height * g.width * g.c2 * rows, _grid(pl, rows, g.height, cfg), interpret, params, cfg, a1p, w2c, b2)


def _backward_second(a1p, w2c, b2, cotangent, g, interpret=False):
    """Return dW2 [., 3, 16, column_rows], db2 [., 16] and the gradient dz2 before the last ELU."""
    pl, plgpu, params = _pallas(interpret)
    rows = g.rows
    size = g.height * g.width * g.c2 * rows
    cfg = _Settings("second")

    def kernel(a_ref, w_ref, b_ref, g_ref, dw_ref, db_ref, dz_ref):
        o = jnp.arange(16, dtype=jnp.int32)
        weights, bias = (w_ref[0], w_ref[1], w_ref[2]), b_ref[...][:, None]

        def row(h, lane, carry):
            mask = (lane < rows)[None, :] & (h < g.height)
            column = lambda c: _activation_column(plgpu, a_ref, g, h, c, lane, mask, interpret)  # noqa: E731

            def step(w, state):
                (left, middle), (dw0, dw1, dw2, db) = state
                right = column(w + 2)
                z = bias + sum(jnp.dot(weight, part, preferred_element_type=jnp.float32)
                               for weight, part in zip(weights, (left, middle, right)))
                activation = _round(_elu(_round(z)))
                index = ((h * g.width + w) * g.c2 + o)[:, None] * rows + lane[None, :]
                out_mask = (o < g.c2)[:, None] & mask
                cotangent = _load(plgpu, g_ref, index, out_mask, interpret).astype(jnp.float32)
                dz2 = _round(cotangent * jnp.where(activation > 0, 1.0, activation + 1.0)).astype(jnp.bfloat16)
                _store(plgpu, dz_ref, index, dz2, out_mask, interpret)
                dot = lambda part: jax.lax.dot_general(dz2, part, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)  # noqa: E731
                return (middle, right), (dw0 + dot(left), dw1 + dot(middle), dw2 + dot(right), db + jnp.sum(dz2.astype(jnp.float32), axis=1))

            return jax.lax.fori_loop(0, g.width, step, ((column(0), column(1)), carry))[1]

        zero = jnp.zeros((16, g.column_rows), jnp.float32)
        dw0, dw1, dw2, db = _rows(pl, g.height, row, (zero, zero, zero, jnp.zeros((16,), jnp.float32)), cfg)
        for index, value in enumerate((dw0, dw1, dw2)):
            dw_ref[index, :, :] = value
        db_ref[...] = db

    grid = _grid(pl, rows, g.height, cfg)
    spec = lambda shape: pl.BlockSpec((None, None, *shape), lambda i, j: (i, j) + (0,) * len(shape))  # noqa: E731
    shapes = ((3, 16, g.column_rows), (16,))
    out_shape = tuple(jax.ShapeDtypeStruct((*grid, *shape), jnp.float32) for shape in shapes) + (
        jax.ShapeDtypeStruct((size + int(interpret),), jnp.bfloat16),)
    dw, db, dz = pl.pallas_call(kernel, out_shape=out_shape, grid=grid, out_specs=tuple(spec(shape) for shape in shapes) + (pl.BlockSpec(),),
                                interpret=interpret, **params(cfg.warps))(a1p, w2c, b2, cotangent)
    return dw, db, (dz[:size] if interpret else dz)


def _backward_first(xp, a1p, dz2, w2t, g, interpret=False):
    """Return dW1 [., 16, TAPS] and db1 [., 16], summed over the padded activation positions."""
    pl, plgpu, params = _pallas(interpret)
    rows = g.rows
    cfg = _Settings("first")

    def kernel(x_ref, a_ref, dz_ref, w_ref, dw_ref, db_ref):
        j = jnp.arange(g.dz_rows, dtype=jnp.int32)
        kh, o = _div(j, g.c2), _rem(j, g.c2)
        k = jnp.arange(TAPS, dtype=jnp.int32)
        channel = jnp.arange(16, dtype=jnp.int32)
        weights = (w_ref[0], w_ref[1], w_ref[2])

        def row(ha, lane, carry):
            mask = (lane < rows)[None, :] & (ha < g.hp)
            nh = ha - kh
            row_valid = (j < 3 * g.c2) & (nh >= 0) & (nh < g.height)
            r = jnp.clip(ha - 1, 0, g.height - 1)

            def column(nw):
                index = ((nh * g.width + nw) * g.c2 + o)[:, None] * rows + lane[None, :]
                return _load(plgpu, dz_ref, index, row_valid[:, None] & mask & (nw >= 0) & (nw < g.width), interpret)

            def step(wa, state):
                (previous, before), (dw, db) = state
                current = column(wa)
                da1 = sum(jnp.dot(weight, part, preferred_element_type=jnp.float32)
                          for weight, part in zip(weights, (current, previous, before)))
                q = ha * g.wp + wa
                a = _load(plgpu, a_ref, (q * g.c1p + channel)[:, None] * rows + lane[None, :], (channel < g.c1p)[:, None] & mask,
                          interpret).astype(jnp.float32)
                dz1 = da1 * jnp.where(a > 0, 1.0, a + 1.0)
                c = jnp.clip(wa - 1, 0, g.width - 1)
                source = (r + _div(k, 3)) * g.wp + c + _rem(k, 3)
                x = _load(plgpu, x_ref, source[:, None] * rows + lane[None, :], (k < 9)[:, None] & mask, interpret)
                dw = dw + jax.lax.dot_general(dz1.astype(jnp.bfloat16), x, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                return (current, previous), (dw, db + jnp.sum(dz1, axis=1))

            empty = jnp.zeros((g.dz_rows, cfg.lanes), jnp.bfloat16)
            return jax.lax.fori_loop(0, g.wp, step, ((empty, empty), carry))[1]

        dw, db = _rows(pl, g.hp, row, (jnp.zeros((16, TAPS), jnp.float32), jnp.zeros((16,), jnp.float32)), cfg)
        dw_ref[...] = dw
        db_ref[...] = db

    return _sums(pl, kernel, ((16, TAPS), (16,)), _grid(pl, rows, g.hp, cfg), interpret, params, cfg, xp, a1p, dz2, w2t)


def _prepare(w1, b1, w2, b2, g):
    c1, c2 = g.c1, g.c2
    w1m = jnp.zeros((16, TAPS), jnp.float32).at[:c1, :9].set(w1[:, 0].reshape(c1, 9)).astype(jnp.bfloat16)
    b1p = jnp.zeros((16,), jnp.float32).at[:c1].set(_round(b1))
    b2p = jnp.zeros((16,), jnp.float32).at[:c2].set(_round(b2))
    # w2[o, channel, kh, kw] -> [kw, o, kh, channel] and [kw, channel, kh, o]
    w2c = jnp.zeros((3, 16, 3, g.c1p), jnp.float32).at[:, :c2, :, :c1].set(w2.transpose(3, 0, 2, 1))
    w2c = jnp.zeros((3, 16, g.column_rows), jnp.float32).at[:, :, : 3 * g.c1p].set(w2c.reshape(3, 16, 3 * g.c1p)).astype(jnp.bfloat16)
    w2t = jnp.zeros((3, 16, 3, c2), jnp.float32).at[:, :c1].set(w2.transpose(3, 1, 2, 0))
    w2t = jnp.zeros((3, 16, g.dz_rows), jnp.float32).at[:, :, : 3 * c2].set(w2t.reshape(3, 16, 3 * c2)).astype(jnp.bfloat16)
    return w1m, b1p, w2c, b2p, w2t


def _geometry(x, w1, w2, shape):
    _, height, width = (int(s) for s in shape)
    return _Geometry(x.shape[0], height, width, w1.shape[0], w2.shape[0])


def _forward(x, w1, b1, w2, b2, shape, interpret):
    g = _geometry(x, w1, w2, shape)
    w1m, b1p, w2c, b2p, w2t = _prepare(w1, b1, w2, b2, g)
    images = x.astype(jnp.bfloat16).reshape(g.rows, g.height, g.width).transpose(1, 2, 0)
    xp = jnp.pad(images, ((1, 1), (1, 1), (0, 0)), mode="edge").reshape(-1)
    a1p = _conv1(xp, w1m, b1p, g, interpret)
    h2 = _conv2(a1p, w2c, b2p, g, interpret)
    return h2.reshape(g.height * g.width * g.c2, g.rows), (xp, a1p, w2c, b2p, w2t)


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6))
def conv_stack(x, w1, b1, w2, b2, shape, interpret=False):
    """Return the second ELU activation [H * W * C2, rows], bf16, for images x [rows, H * W]."""
    return _forward(x, w1, b1, w2, b2, shape, interpret)[0]


def _conv_stack_forward(x, w1, b1, w2, b2, shape, interpret):
    out, residuals = _forward(x, w1, b1, w2, b2, shape, interpret)
    return out, (x, w1, b1, w2, b2) + residuals


def _conv_stack_backward(shape, interpret, residuals, cotangent):
    x, w1, b1, w2, b2, xp, a1p, w2c, b2p, w2t = residuals
    g = _geometry(x, w1, w2, shape)
    c1, c2, c1p = g.c1, g.c2, g.c1p
    dw2, db2, dz2 = _backward_second(a1p, w2c, b2p, cotangent.astype(jnp.bfloat16).reshape(-1), g, interpret)
    dw1, db1 = (jnp.sum(part, axis=(0, 1)) for part in _backward_first(xp, a1p, dz2, w2t, g, interpret))
    dw2, db2 = jnp.sum(dw2, axis=(0, 1)), jnp.sum(db2, axis=(0, 1))
    dw2 = dw2[:, :c2, : 3 * c1p].reshape(3, c2, 3, c1p)[..., :c1].transpose(1, 3, 2, 0)
    db2 = db2[:c2]
    dw1 = dw1[:c1, :9].reshape(w1.shape)
    db1 = db1[:c1]
    cast = lambda gradient, like: _round(gradient).astype(like.dtype)  # noqa: E731
    return jnp.zeros_like(x), cast(dw1, w1), cast(db1, b1), cast(dw2, w2), cast(db2, b2)


conv_stack.defvjp(_conv_stack_forward, _conv_stack_backward)


def reference(x, w1, b1, w2, b2, shape, dtype=jnp.float32):
    """Return the same stack from XLA convolutions for comparison, [rows, H * W * C2]."""
    rows = x.shape[0]
    _, height, width = (int(s) for s in shape)
    inputs = x.reshape(rows, 1, height, width).transpose(0, 2, 3, 1)
    for weight, bias in ((w1, b1), (w2, b2)):
        inputs = jnp.pad(inputs.astype(dtype), ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        inputs = jax.lax.conv_general_dilated(inputs, weight.astype(dtype), (1, 1), "VALID", dimension_numbers=("NHWC", "OIHW", "NHWC"))
        inputs = jax.nn.elu(inputs + bias.astype(dtype))
    return inputs.reshape(rows, -1)
