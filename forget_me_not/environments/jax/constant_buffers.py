from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import jax
import numpy as np
from jax.extend.core import ClosedJaxpr, Jaxpr, Literal
from loguru import logger

LIFT_MIN_BYTES = 8 << 20
LIFT_MIN_BYTES_ENV = "HOLOSOMA_LIFT_MIN_BYTES"


def nbytes(value: Any) -> int:
    shape = np.shape(value)
    dtype = getattr(value, "dtype", None)
    return int(np.prod(shape, dtype=np.int64)) * (np.dtype(dtype).itemsize if dtype is not None else 8)


def _key(value: Any) -> Tuple:
    if isinstance(value, jax.Array):
        return ("jax", id(value))
    host = np.asarray(value)
    return ("host", host.__array_interface__["data"][0], host.shape, str(host.dtype))


def _subjaxprs(params: Dict[str, Any]):
    for value in params.values():
        for item in (value if isinstance(value, (list, tuple)) else (value,)):
            if isinstance(item, ClosedJaxpr):
                yield item.jaxpr, item.consts
            elif isinstance(item, Jaxpr):
                yield item, ()


def nested_big_constants(jaxpr: Jaxpr, min_bytes: int, depth: int = 0) -> List[Tuple[str, Tuple[int, ...], int]]:
    """Return (primitive, shape, bytes) of each big constant that the lifter cannot reach."""
    found = []
    for eqn in jaxpr.eqns:
        for var in eqn.invars:
            if isinstance(var, Literal) and nbytes(var.val) >= min_bytes:
                found.append((str(eqn.primitive), tuple(np.shape(var.val)), nbytes(var.val)))
        for sub, consts in _subjaxprs(eqn.params):
            for const in consts:
                if nbytes(const) >= min_bytes:
                    found.append((f"{eqn.primitive} (nested)", tuple(np.shape(const)), nbytes(const)))
            found.extend(nested_big_constants(sub, min_bytes, depth + 1))
    return found


def _abstract(tree: Any, mapped: bool) -> Any:
    def one(leaf):
        if leaf is None:
            return None
        if not hasattr(leaf, "dtype"):
            leaf = jax.numpy.asarray(leaf)
        shape = np.shape(leaf)[1:] if mapped else np.shape(leaf)
        return jax.ShapeDtypeStruct(shape, leaf.dtype, weak_type=bool(getattr(leaf, "weak_type", False)))

    return jax.tree.map(one, tree)


def _signature(tree: Any) -> Tuple:
    leaves, structure = jax.tree.flatten(tree)
    return (structure, tuple((np.shape(x), str(getattr(x, "dtype", type(x))), bool(getattr(x, "weak_type", False))) for x in leaves))


class ConstantLifter:
    """Pass the big constants of jitted or pmapped functions as shared device buffers."""

    def __init__(self, min_bytes: int | None = None, devices: Sequence[Any] | None = None, device: Any = None):
        import os

        self.min_bytes = int(min_bytes if min_bytes is not None else os.environ.get(LIFT_MIN_BYTES_ENV, LIFT_MIN_BYTES))
        self.devices = None if devices is None else list(devices)
        self.device = device
        self._copies: Dict[Tuple, Any] = {}
        # Keep the constants alive so that no key's id or buffer is reused
        self._keep: List[Any] = []
        self.report: List[Dict[str, Any]] = []

    @property
    def total_bytes(self) -> int:
        return int(sum(row["bytes"] for row in {row["key"]: row for row in self.report}.values()))

    def _copy(self, value: Any) -> Any:
        key = _key(value)
        if key not in self._copies:
            host = value if isinstance(value, jax.Array) else np.asarray(value)
            if self.devices is not None:
                self._copies[key] = jax.device_put_replicated(host, self.devices)
            else:
                self._copies[key] = jax.device_put(host, self.device) if self.device is not None else jax.device_put(host)
            self._keep.append(value)
        return self._copies[key]

    def _build(self, fn: Callable, name: str, args: Tuple, axis_name: str | None, mapped: bool, compile_fn: Callable):
        abstract = _abstract(args, mapped)
        axis_env = [(axis_name, len(self.devices))] if (mapped and axis_name is not None) else None
        closed, out_shape = jax.make_jaxpr(fn, axis_env=axis_env, return_shape=True)(*abstract)
        out_tree = jax.tree.structure(out_shape)
        consts = list(closed.consts)
        big = [k for k, c in enumerate(consts) if nbytes(c) >= self.min_bytes]
        copies = [self._copy(consts[k]) for k in big]
        for k in big:
            self.report.append({"phase": name, "key": _key(consts[k]), "shape": tuple(np.shape(consts[k])), "bytes": nbytes(consts[k])})
        left = nested_big_constants(closed.jaxpr, self.min_bytes)
        logger.info(f"[constant buffers] {name}: {len(big)} constants as device buffers ({sum(nbytes(consts[k]) for k in big) / 1e9:.3f} GB: "
                    f"{', '.join(str(tuple(np.shape(consts[k]))) for k in big[:8])}{' ...' if len(big) > 8 else ''}); "
                    f"{len(consts) - len(big)} small constants stay"
                    + (f"; NOT REACHED (still compiled in): {left[:6]}" if left else ""))
        jaxpr = closed.jaxpr
        positions = tuple(big)

        def lifted(buffers, *call_args):
            values = list(consts)
            for k, buffer in zip(positions, buffers):
                values[k] = buffer
            flat = jax.core.eval_jaxpr(jaxpr, values, *jax.tree.leaves(call_args))
            return jax.tree.unflatten(out_tree, flat)

        return compile_fn(lifted), copies

    def _wrap(self, fn: Callable, name: str, axis_name: str | None, mapped: bool, compile_fn: Callable) -> Callable:
        cache: Dict[Tuple, Tuple[Callable, List[Any]]] = {}

        def call(*args):
            signature = _signature(args)
            if signature not in cache:
                cache[signature] = self._build(fn, name, args, axis_name, mapped, compile_fn)
            compiled, copies = cache[signature]
            return compiled(copies, *args)

        call.lifter = self  # type: ignore[attr-defined]
        return call

    def pmap(self, fn: Callable, name: str, axis_name: str | None = None) -> Callable:
        if self.devices is None:
            raise ValueError("ConstantLifter.pmap needs the devices")
        kwargs = {"devices": self.devices}
        if axis_name is not None:
            kwargs["axis_name"] = axis_name
        return self._wrap(fn, name, axis_name, True, lambda f: jax.pmap(f, **kwargs))

    def jit(self, fn: Callable, name: str) -> Callable:
        return self._wrap(fn, name, None, False, jax.jit)
