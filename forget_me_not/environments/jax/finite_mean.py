from __future__ import annotations

import jax
import jax.numpy as jnp


def finite_mean(values: jax.Array) -> jax.Array:
    values = jnp.asarray(values)
    finite = jnp.isfinite(values)
    count = jnp.sum(finite)
    safe = jnp.sum(jnp.where(finite, values, 0)) / jnp.maximum(count, 1).astype(values.dtype)
    return jnp.where(count == values.size, jnp.mean(values), safe)


def nonfinite_worlds(*values: jax.Array) -> jax.Array:
    """Return the number of environments with a non-finite value in any of the arrays."""
    bad = None
    for value in values:
        value = jnp.asarray(value)
        this = ~jnp.isfinite(value)
        if this.ndim > 1:
            this = jnp.any(this.reshape(this.shape[0], -1), axis=-1)
        bad = this if bad is None else bad | this
    if bad is None:
        return jnp.zeros((), dtype=jnp.float32)
    return jnp.sum(bad).astype(jnp.float32)
