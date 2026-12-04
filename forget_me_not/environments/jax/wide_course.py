"""Generator of one line of stepping stones whose size, spacing and count vary per episode."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Mapping, Tuple

import jax
import jax.numpy as jnp

from forget_me_not.config_values import wide_course as knobs_module

EPISODE_UNIFORMS = len(knobs_module.EPISODE_KNOBS)
_E = {name: k for k, name in enumerate(knobs_module.EPISODE_KNOBS)}


@dataclasses.dataclass(frozen=True)
class WideSpec:
    # name -> (value at difficulty 0, low and high value at difficulty 1, low fast, high fast)
    knobs: Mapping[str, Tuple[float, float, float, bool, bool]]
    d_fast: float  # difficulty at which the fast ends of the ranges reach their final value
    count_min_easy: int
    count_min_hard: int
    columns: int
    straight_share: float
    jitter: float
    height_scale: float
    vertical_scale: float
    walk_amplitude: float
    walk_step_min: float
    walk_limit: float
    narrow_share: float = 0.0  # share of the episodes with narrow stones, 0 = off
    narrow_lo: float = 0.0
    narrow_hi: float = 0.0
    size_d_fast: float = 0.0  # 0 = d_fast
    knob_d_fast: Tuple[Tuple[str, float], ...] = ()
    count_max: int = 0  # largest stone count, 0 = columns
    # Two-part ramp of the lateral step range over the difficulty, walk_mid_level 0 = off
    walk_range_mid: float = 0.0
    walk_range_top: float = 0.0
    walk_mid_level: float = 0.0
    zigzag_share: float = 0.0  # share of the episodes with a zig-zag line, 0 = off
    zigzag_full_level: float = 0.0
    zigzag_step_lo: float = 0.0
    zigzag_step_hi: float = 0.0
    zigzag_size_lo: float = 0.0
    zigzag_size_hi: float = 0.0

    @classmethod
    def from_given(cls, given: Mapping[str, float], columns: int, columns_min: int | None, jitter: float, height_scale: float,
                   vertical_scale: float, walk_amplitude: float, walk_step_min: float, walk_limit: float) -> "WideSpec | None":
        if float(given.get("wide_course", 0.0)) <= 0.0:
            return None
        expected = set(knobs_module.terrain_config())
        present = {k for k in given if k.startswith("wide_")}
        optional = {knobs_module.WALK_SCALE_KEY, *knobs_module.NARROW_KEYS, knobs_module.SIZE_D_FAST_KEY,
                    *knobs_module.KNOB_D_FAST_KEYS.values(), knobs_module.COUNT_MAX_KEY, *knobs_module.WALK_RAMP_KEYS,
                    *knobs_module.ZIGZAG_KEYS}
        if present - optional != expected:
            raise ValueError(f"wide course: terrain_config missing {sorted(expected - present)}, unknown "
                             f"{sorted(present - expected - optional)}")
        narrow = {k: float(given[k]) for k in knobs_module.NARROW_KEYS if k in given}
        if narrow and len(narrow) != len(knobs_module.NARROW_KEYS):
            raise ValueError(f"wide course: the narrow share needs all of {knobs_module.NARROW_KEYS}, got {sorted(narrow)}")
        share, narrow_lo, narrow_hi = (narrow.get(k, 0.0) for k in knobs_module.NARROW_KEYS)
        if narrow and not (0.0 < share <= 1.0 and 0.0 < narrow_lo <= narrow_hi <= float(given["wide_size_easy"])):
            raise ValueError(f"wide course: the narrow share needs 0 < share <= 1 and 0 < lo <= hi <= the easy size, got {narrow}")
        size_d_fast = float(given.get(knobs_module.SIZE_D_FAST_KEY, 0.0))
        if knobs_module.SIZE_D_FAST_KEY in given and not 0.0 < size_d_fast <= 1.0:
            raise ValueError(f"wide course: {knobs_module.SIZE_D_FAST_KEY} {size_d_fast} outside (0, 1]")
        knob_d_fast = tuple((name, float(given[key])) for name, key in knobs_module.KNOB_D_FAST_KEYS.items() if key in given)
        for name, value in knob_d_fast:
            if not 0.0 < value <= 1.0:
                raise ValueError(f"wide course: {knobs_module.KNOB_D_FAST_KEYS[name]} {value} outside (0, 1]")
        if knobs_module.WALK_SCALE_KEY in given:
            scale = float(given[knobs_module.WALK_SCALE_KEY])
            if not 0.0 <= scale <= 1.0:
                raise ValueError(f"wide course: {knobs_module.WALK_SCALE_KEY} {scale} outside [0, 1]")
            walk_amplitude = float(walk_amplitude) * scale
        table = {name: (float(given[f"wide_{name}_easy"]), float(given[f"wide_{name}_lo1"]), float(given[f"wide_{name}_hi1"]),
                        float(given[f"wide_{name}_lo_fast"]) > 0.0, float(given[f"wide_{name}_hi_fast"]) > 0.0)
                 for name in knobs_module.STONE_KNOBS}
        easy = columns if columns_min is None else int(columns_min)
        hard = min(int(round(float(given["wide_count_min_hard"]))), easy)
        if not 1 <= hard <= easy <= columns:
            raise ValueError(f"wide course: need 1 <= count_min_hard ({hard}) <= the easy count ({easy}) <= columns ({columns})")
        count_max = 0
        if knobs_module.COUNT_MAX_KEY in given:
            count_max = int(round(float(given[knobs_module.COUNT_MAX_KEY])))
            if not easy <= count_max <= columns:
                raise ValueError(f"wide course: need the easy count ({easy}) <= {knobs_module.COUNT_MAX_KEY} ({count_max}) <= columns ({columns})")
        ramp = {k: float(given[k]) for k in knobs_module.WALK_RAMP_KEYS if k in given}
        if ramp and len(ramp) != len(knobs_module.WALK_RAMP_KEYS):
            raise ValueError(f"wide course: the walk's ramp needs all of {knobs_module.WALK_RAMP_KEYS}, got {sorted(ramp)}")
        range_mid, range_top, mid_level = (ramp.get(k, 0.0) for k in knobs_module.WALK_RAMP_KEYS)
        if ramp and not (0.0 < mid_level < 1.0 and 0.0 <= range_mid <= range_top):
            raise ValueError(f"wide course: the walk's ramp needs 0 < mid level < 1 and 0 <= mid range <= top range, got {ramp}")
        zigzag = {k: float(given[k]) for k in knobs_module.ZIGZAG_KEYS if k in given}
        if zigzag and len(zigzag) != len(knobs_module.ZIGZAG_KEYS):
            raise ValueError(f"wide course: the zig-zag share needs all of {knobs_module.ZIGZAG_KEYS}, got {sorted(zigzag)}")
        zz = tuple(zigzag.get(k, 0.0) for k in knobs_module.ZIGZAG_KEYS)
        if zigzag and not (0.0 < zz[0] <= 1.0 and 0.0 < zz[1] <= 1.0 and 0.0 < zz[2] <= zz[3]
                           and 0.0 < zz[4] <= zz[5] <= float(given["wide_size_easy"])):
            raise ValueError("wide course: the zig-zag share needs 0 < share <= 1, 0 < full level <= 1, 0 < step lo <= step hi and "
                             f"0 < size lo <= size hi <= the easy size, got {zigzag}")
        return cls(knobs=table, d_fast=float(given["wide_d_fast"]), count_min_easy=easy, count_min_hard=hard, columns=int(columns),
                   straight_share=float(given["wide_straight_share"]), jitter=float(jitter), height_scale=float(height_scale),
                   vertical_scale=float(vertical_scale), walk_amplitude=float(walk_amplitude), walk_step_min=float(walk_step_min),
                   walk_limit=float(walk_limit), narrow_share=share, narrow_lo=narrow_lo, narrow_hi=narrow_hi,
                   size_d_fast=size_d_fast, knob_d_fast=knob_d_fast, count_max=count_max,
                   walk_range_mid=range_mid, walk_range_top=range_top, walk_mid_level=mid_level,
                   zigzag_share=zz[0], zigzag_full_level=zz[1], zigzag_step_lo=zz[2], zigzag_step_hi=zz[3],
                   zigzag_size_lo=zz[4], zigzag_size_hi=zz[5])

    def zigzag_share_at(self, d: jax.Array) -> jax.Array:
        return self.zigzag_share * jnp.clip(d / self.zigzag_full_level, 0.0, 1.0)

    def walk_span(self, d: jax.Array) -> jax.Array:
        if self.walk_mid_level <= 0.0:
            return self.walk_amplitude * d
        m = self.walk_mid_level
        low = self.walk_range_mid * d / m
        high = self.walk_range_mid + (self.walk_range_top - self.walk_range_mid) * (d - m) / (1.0 - m)
        return jnp.where(d <= m, low, high)

    def knob(self, name: str, d: jax.Array, u: jax.Array) -> jax.Array:
        """Return the parameter name at difficulty d for the uniform draw u in [0, 1). Shape [N]."""
        easy, lo1, hi1, fast_lo, fast_hi = self.knobs[name]
        d_fast = self.size_d_fast if (name == "size" and self.size_d_fast > 0.0) else self.d_fast
        for knob_name, value in self.knob_d_fast:
            if knob_name == name:
                d_fast = value
        fast = jnp.minimum(d / d_fast, 1.0)
        lo = easy + (lo1 - easy) * (fast if fast_lo else d)
        hi = easy + (hi1 - easy) * (fast if fast_hi else d)
        return lo + u * (hi - lo)


def stone_line(spec: WideSpec, d: jax.Array, noise: jax.Array, walk_u: jax.Array, episode_u: jax.Array,
               narrow_u: jax.Array | None = None, zigzag_u: jax.Array | None = None) -> Dict[str, jax.Array]:
    """Return the stones of every environment at difficulty d as a dict of [N] and [N, P] arrays."""
    d = jnp.clip(d, 0.0, 1.0)
    n, p = noise.shape[0], noise.shape[1]
    size = spec.knob("size", d, episode_u[:, _E["size"]])
    if narrow_u is not None and spec.narrow_share > 0.0:
        narrow = narrow_u[:, 0] < spec.narrow_share
        size = jnp.where(narrow, spec.narrow_lo + narrow_u[:, 1] * (spec.narrow_hi - spec.narrow_lo), size)
    zigzag = None
    if zigzag_u is not None and spec.zigzag_share > 0.0:
        zigzag = zigzag_u[:, 0] < spec.zigzag_share_at(d)
        size = jnp.where(zigzag, spec.zigzag_size_lo + zigzag_u[:, 1] * (spec.zigzag_size_hi - spec.zigzag_size_lo), size)
    pitch =jnp.maximum(spec.knob("pitch", d, episode_u[:, _E["pitch"]]), size)
    first_gap = jnp.maximum(spec.knob("first_gap", d, episode_u[:, _E["first_gap"]]), 0.0)
    last_gap = jnp.maximum(spec.knob("last_gap", d, episode_u[:, _E["last_gap"]]), 0.0)
    common_top = spec.knob("top", d, episode_u[:, _E["top"]])
    lo = jnp.round(spec.count_min_easy + (spec.count_min_hard - spec.count_min_easy) * jnp.minimum(d / spec.d_fast, 1.0))
    most = spec.count_max if spec.count_max > 0 else spec.columns
    count = jnp.clip(jnp.floor(lo + episode_u[:, _E["count"]] * (most - lo + 1.0)), lo, most).astype(jnp.int32)
    straight = episode_u[:, _E["straight"]] < spec.straight_share

    index = jnp.arange(p, dtype=jnp.float32)[None, :]
    along = jnp.minimum(spec.jitter * d, 0.25 * (pitch - size))[:, None] * noise[:, :, 0]
    along = along.at[:, 0].set(jnp.maximum(along[:, 0], -0.5 * first_gap))
    x = first_gap[:, None] + 0.5 * size[:, None] + index * pitch[:, None] + along

    # Across the line: a clipped random walk or a straight line
    span = spec.walk_span(d)
    u = 2.0 * walk_u - 1.0
    steps = jnp.sign(u) * (spec.walk_step_min + (1.0 - spec.walk_step_min) * jnp.abs(u)) * span[:, None]
    steps = steps.at[:, 0].set(0.0)

    def advance(carry, step):
        nxt = jnp.clip(carry + jnp.clip(step, -span, span), -spec.walk_limit, spec.walk_limit)
        return nxt, nxt

    _, walk = jax.lax.scan(advance, jnp.zeros((n,)), steps.T)
    walk = jnp.where(straight[:, None], 0.0, walk.T)
    y = walk + noise[:, :, 1] * (spec.jitter * d)[:, None]
    if zigzag is not None:
        first = jnp.where(zigzag_u[:, 2] < 0.5, 1.0, -1.0)
        sign = first[:, None] * jnp.where(jnp.arange(p) % 2 == 1, 1.0, -1.0)[None, :]
        size_of_step = spec.zigzag_step_lo + zigzag_u[:, 3:3 + p] * (spec.zigzag_step_hi - spec.zigzag_step_lo)
        steps_zz = (sign * size_of_step).at[:, 0].set(0.0)
        zz_y = jnp.clip(y[:, :1] + jnp.cumsum(steps_zz, axis=1), -spec.walk_limit, spec.walk_limit)
        y = jnp.where(zigzag[:, None], zz_y, y)

    own =jnp.round(noise[:, :, 2] * (spec.height_scale * d)[:, None] / spec.vertical_scale) * spec.vertical_scale
    top = common_top[:, None] + own

    used = index < count[:, None]
    last = jnp.maximum(count - 1, 0)[:, None]
    last_x = jnp.take_along_axis(x, last, axis=1)[:, 0]
    last_y = jnp.take_along_axis(y, last, axis=1)[:, 0]
    out = {"size": size, "pitch": pitch, "first_gap": first_gap, "last_gap": last_gap, "count": count, "x": x, "y": y,
           "top": top, "used": used, "far_edge": last_x + 0.5 * size + last_gap, "last_y": last_y, "span": span}
    if zigzag is not None:
        out["zigzag"] = zigzag
    return out


def sample(key: jax.Array, num_envs: int, num_stones: int) -> Dict[str, jax.Array]:
    k_noise, k_walk, k_episode = jax.random.split(key, 3)
    return {"noise": 2.0 * jax.random.uniform(k_noise, (num_envs, num_stones, 3)) - 1.0,
            "walk_u": jax.random.uniform(k_walk, (num_envs, num_stones)),
            "episode_u": jax.random.uniform(k_episode, (num_envs, EPISODE_UNIFORMS))}


def narrow_sample(key: jax.Array, num_envs: int) -> jax.Array:
    return jax.random.uniform(key, (num_envs, 2))


def zigzag_sample(key: jax.Array, num_envs: int, num_stones: int) -> jax.Array:
    """Return [N, P + 3] uniforms: zig-zag on or off, size, first direction, one step per stone."""
    return jax.random.uniform(key, (num_envs, num_stones + 3))


def centre_sample(num_envs: int, num_stones: int) -> Dict[str, Any]:
    return {"noise": jnp.zeros((num_envs, num_stones, 3)), "walk_u": jnp.full((num_envs, num_stones), 0.5),
            "episode_u": jnp.full((num_envs, EPISODE_UNIFORMS), 0.5)}
