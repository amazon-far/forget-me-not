"""Logs of how the episodes end and of the gait on the stones."""

from __future__ import annotations

from typing import Dict, Mapping

import jax
import jax.numpy as jnp

INFO_PREFIX = "Env/try_"
INFO_KEYS = tuple(INFO_PREFIX + k for k in ("np_start", "np_out", "np_box", "np_far", "np_back", "np_near", "ht_out", "ht_back",
                                            "ret_timeout", "pass_return", "pass_home", "decided"))
ACC = "curriculum_log_acc_try_"
ACC_KEYS = tuple(ACC + k for k in ("gf_post", "gf_post_lt01", "pair", "gf_pair", "walk", "prog_s", "prog_p95", "prog_any"))
POST_ACC = "curriculum_log_acc_post"  # share of the time steps with a foot on a stone


def blank(num_envs: int) -> Dict[str, jax.Array]:
    return {key: jnp.zeros((num_envs,), dtype=jnp.float32) for key in INFO_KEYS}


def acc_state() -> Dict[str, jax.Array]:
    return {key: jnp.zeros(()) for key in ACC_KEYS}


def info(phase: jax.Array, on_start: jax.Array, on_far: jax.Array, no_progress: jax.Array | None, handle: jax.Array | None,
         return_end: jax.Array | None, near: jax.Array | None, decided: jax.Array | None, passed: jax.Array | None) -> Dict[str, jax.Array]:
    """Return a 0/1 log entry per kind of episode ending for this time step. Shape [N] each."""
    zeros = jnp.zeros(phase.shape, dtype=bool)
    np_ = zeros if no_progress is None else no_progress
    ht = zeros if handle is None else handle
    ret = zeros if return_end is None else return_end
    before, after = phase <= 1, phase >= 2
    off_mats = ~on_start & ~on_far
    flags = {"np_start": np_ & on_start & before, "np_out": np_ & before & off_mats, "np_box": np_ & before & on_far,
             "np_far": np_ & after & on_far, "np_back": np_ & after & off_mats, "np_near": (zeros if near is None else near) & ~np_,
             "ht_out": ht & before, "ht_back": ht & after, "ret_timeout": ret,
             "pass_return": ret & (zeros if passed is None else passed), "pass_home": ~ret & (zeros if passed is None else passed),
             "decided": zeros if decided is None else decided}
    return {INFO_PREFIX + k: v.astype(jnp.float32) for k, v in flags.items()}


def acc_step(gf: jax.Array, post: jax.Array | None, pair: jax.Array | None, run: jax.Array | None, prog_s: jax.Array | None) -> Dict[str, jax.Array]:
    """gf: [N] gait factor, post: [N] a foot is on a stone, pair: [N] both feet are on one stone,
    run: [N] the progress rule runs, prog_s: [N] seconds since its checkpoint."""
    f32 = lambda x: x.astype(jnp.float32)  # noqa: E731
    out = {key: jnp.zeros(()) for key in ACC_KEYS}
    if post is not None:
        out[ACC + "gf_post"] = jnp.mean(jnp.where(post, gf, 0.0))
        out[ACC + "gf_post_lt01"] = jnp.mean(f32(post & (gf < 0.1)))
    if pair is not None:
        out[ACC + "pair"] = jnp.mean(f32(pair))
        out[ACC + "gf_pair"] = jnp.mean(jnp.where(pair, gf, 0.0))
    if run is not None:
        out[ACC + "walk"] = jnp.mean(f32(run))
        out[ACC + "prog_s"] = jnp.mean(jnp.where(run, prog_s, 0.0))
        any_run = jnp.any(run)
        p95 = jnp.nanpercentile(jnp.where(run, prog_s, jnp.nan), 95.0)
        out[ACC + "prog_p95"] = jnp.where(any_run, p95, 0.0)
        out[ACC + "prog_any"] = f32(any_run)
    return {k: v.astype(jnp.float32) for k, v in out.items()}


def shares(values: Mapping[str, float]) -> Dict[str, float] | None:
    def read(key: str) -> float | None:
        value = values.get("Env/" + key[len("curriculum_log_"):])
        return None if value is None else float(value)

    out: Dict[str, float] = {}
    post, pair, walk, run_any = read(POST_ACC), read(ACC + "pair"), read(ACC + "walk"), read(ACC + "prog_any")
    if post is not None and post > 0.0:
        for name, key in (("gf_post_mean", "gf_post"), ("gf_post_lt01", "gf_post_lt01"), ("pair_share", "pair")):
            v = read(ACC + key)
            if v is not None:
                out["try_" + name] = v / post
    if pair is not None and pair > 0.0 and read(ACC + "gf_pair") is not None:
        out["try_gf_pair_mean"] = read(ACC + "gf_pair") / pair
    if walk is not None and walk > 0.0 and read(ACC + "prog_s") is not None:
        out["try_prog_mean_s"] = read(ACC + "prog_s") / walk
    if run_any is not None and run_any > 0.0 and read(ACC + "prog_p95") is not None:
        out["try_prog_p95_s"] = read(ACC + "prog_p95") / run_any
    return out or None
