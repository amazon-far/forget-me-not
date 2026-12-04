from __future__ import annotations

import dataclasses
from typing import Any, Tuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from forget_me_not.environments.jax.terrain import FIRST_STONE, PIT_DEPTH, write_box_geom_xpos, write_box_model

TERM_FUNC = "TerrainCorridorClutter"
# Slot order: left wall, right wall, wall behind the second platform, wall behind the start, blocks
WALL_SLOTS = 4
BLOCK_SLOTS = 3
SLOTS = WALL_SLOTS + BLOCK_SLOTS
PARK_Z = -5.0
PARK_HALF = 0.05
DEFAULTS = {"clutter_probability": 0.7, "clutter_wall_probability": 0.75, "clutter_side_gap_min": 0.8, "clutter_side_gap_max": 3.0,
            "clutter_back_gap_min": 0.3, "clutter_back_gap_max": 4.0, "clutter_height_min": 0.5, "clutter_height_max": 2.5,
            "clutter_blocks": float(BLOCK_SLOTS), "clutter_block_half_min": 0.15, "clutter_block_half_max": 0.5,
            "clutter_block_gap_min": 0.2, "clutter_block_gap_max": 2.5, "clutter_wall_half_thickness": 0.08}
STATE_KEY = "clutter_on"


def is_cluttered(config: Any) -> bool:
    return str(config.terrain.terrain_term.func).split(":")[-1] in (TERM_FUNC, "TerrainCorridorRealism")


def params(config: Any) -> dict:
    """Return the clutter parameters, the defaults overridden by the term's terrain_config."""
    given = dict(getattr(config.terrain.terrain_term, "terrain_config", None) or {})
    unknown = sorted(k for k in given if k.startswith("clutter_") and k not in DEFAULTS)
    if unknown:
        raise ValueError(f"clutter: unknown terrain_config keys {unknown}; known: {sorted(DEFAULTS)}")
    return {k: float(given.get(k, v)) for k, v in DEFAULTS.items()}


@dataclasses.dataclass(frozen=True)
class Clutter:
    """Walls and blocks beside the corridor that the camera sees and the robot collides with."""

    geom_ids: np.ndarray
    num_stones: int
    probability: float
    wall_probability: float
    side_gap: Tuple[float, float]
    back_gap: Tuple[float, float]
    height: Tuple[float, float]
    blocks: int
    block_half: Tuple[float, float]
    block_gap: Tuple[float, float]
    wall_half_thickness: float

    @classmethod
    def from_config(cls, config: Any, mj_model: mujoco.MjModel, terrain: Any) -> "Clutter | None":
        if not is_cluttered(config):
            return None
        p = params(config)
        base = config.terrain.terrain_term.name
        first = FIRST_STONE + int(terrain.num_stones)
        ids = []
        for k in range(SLOTS):
            gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"{base}_box_{first + k}")
            if gid < 0:
                raise ValueError(f"clutter: geom {base}_box_{first + k} is not in the model (is the scaffold {TERM_FUNC}?)")
            ids.append(gid)
        blocks = int(round(p["clutter_blocks"]))
        if not 0 <= blocks <= BLOCK_SLOTS:
            raise ValueError(f"clutter_blocks {blocks}: 0 to {BLOCK_SLOTS}")
        for lo, hi in (("clutter_side_gap_min", "clutter_side_gap_max"), ("clutter_back_gap_min", "clutter_back_gap_max"),
                       ("clutter_height_min", "clutter_height_max"), ("clutter_block_half_min", "clutter_block_half_max"),
                       ("clutter_block_gap_min", "clutter_block_gap_max")):
            if not 0.0 <= p[lo] <= p[hi]:
                raise ValueError(f"clutter: need 0 <= {lo} <= {hi}, got {p[lo]}, {p[hi]}")
        if p["clutter_side_gap_min"] <= 0.0 or p["clutter_back_gap_min"] <= 0.0:
            raise ValueError("clutter: the walls must stay clear of the corridor (side and back gaps above 0)")
        return cls(geom_ids=np.asarray(ids, dtype=np.int32), num_stones=int(terrain.num_stones), probability=p["clutter_probability"],
                   wall_probability=p["clutter_wall_probability"], side_gap=(p["clutter_side_gap_min"], p["clutter_side_gap_max"]),
                   back_gap=(p["clutter_back_gap_min"], p["clutter_back_gap_max"]), height=(p["clutter_height_min"], p["clutter_height_max"]),
                   blocks=blocks, block_half=(p["clutter_block_half_min"], p["clutter_block_half_max"]),
                   block_gap=(p["clutter_block_gap_min"], p["clutter_block_gap_max"]), wall_half_thickness=p["clutter_wall_half_thickness"])

    def draw(self, key: jax.Array, positions: jax.Array, half_sizes: jax.Array,
             pit_depth: jax.Array | None = None) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Return the centres and half sizes [N, SLOTS, 3] and on [N] of the clutter of one reset.
        positions, half_sizes: [N, boxes, 3] corridor boxes. pit_depth: [N], None = PIT_DEPTH.
        """
        pit = PIT_DEPTH if pit_depth is None else pit_depth[:, None]
        n = positions.shape[0]
        k_on, k_wall, k_side, k_back, k_height, k_ext, k_count, k_bx, k_bside, k_bhalf, k_bgap, k_wide = jax.random.split(key, 12)
        start_c, start_h = positions[:, 1], half_sizes[:, 1]
        far_c, far_h = positions[:, 2], half_sizes[:, 2]
        stones_c = positions[:, FIRST_STONE:FIRST_STONE + self.num_stones]
        stones_h = half_sizes[:, FIRST_STONE:FIRST_STONE + self.num_stones]
        stone_lo = jnp.min(stones_c[..., 1] - stones_h[..., 1], axis=1)
        stone_hi = jnp.max(stones_c[..., 1] + stones_h[..., 1], axis=1)
        plat_lo = jnp.minimum(start_c[:, 1] - start_h[:, 1], far_c[:, 1] - far_h[:, 1])
        plat_hi = jnp.maximum(start_c[:, 1] + start_h[:, 1], far_c[:, 1] + far_h[:, 1])
        pit_x0 = start_c[:, 0] + start_h[:, 0]
        pit_x1 = far_c[:, 0] - far_h[:, 0]
        home_x = start_c[:, 0] - start_h[:, 0]
        end_x = far_c[:, 0] + far_h[:, 0]

        def uniform(k, shape, lo_hi):
            return jax.random.uniform(k, shape, minval=lo_hi[0], maxval=lo_hi[1])

        on = jax.random.uniform(k_on, (n,)) < self.probability
        heights = uniform(k_height, (n, SLOTS), self.height)
        # Each object stands on the pit floor and reaches heights above the platform tops
        z_half = 0.5 * (heights + pit)
        z_c = 0.5 * (heights - pit)
        t = self.wall_half_thickness

        # Side walls, left is +y
        gaps = uniform(k_side, (n, 2), self.side_gap)
        inner_left, inner_right = stone_hi + gaps[:, 0], stone_lo - gaps[:, 1]
        ext = jax.random.uniform(k_ext, (n, 2, 2), minval=0.0, maxval=1.0) * (2.0 * start_h[:, 0] + 1.0)[:, None, None]
        clear_left = inner_left > plat_hi + 0.1
        clear_right = inner_right < plat_lo - 0.1
        x0_l = pit_x0 - jnp.where(clear_left, ext[:, 0, 0], 0.0)
        x1_l = pit_x1 + jnp.where(clear_left, ext[:, 0, 1], 0.0)
        x0_r = pit_x0 - jnp.where(clear_right, ext[:, 1, 0], 0.0)
        x1_r = pit_x1 + jnp.where(clear_right, ext[:, 1, 1], 0.0)
        side_c = jnp.stack([jnp.stack([0.5 * (x0_l + x1_l), inner_left + t, z_c[:, 0]], -1),
                            jnp.stack([0.5 * (x0_r + x1_r), inner_right - t, z_c[:, 1]], -1)], 1)
        side_h = jnp.stack([jnp.stack([0.5 * (x1_l - x0_l), jnp.full((n,), t), z_half[:, 0]], -1),
                            jnp.stack([0.5 * (x1_r - x0_r), jnp.full((n,), t), z_half[:, 1]], -1)], 1)

        # Walls behind the second platform and behind the start
        back_gaps = uniform(k_back, (n, 2), self.back_gap)
        wide = jax.random.uniform(k_wide, (n, 2, 2), minval=1.0, maxval=3.0)
        y_lo, y_hi = jnp.minimum(plat_lo, stone_lo), jnp.maximum(plat_hi, stone_hi)
        back_x = end_x + back_gaps[:, 0] + t
        home_wall_x = home_x - back_gaps[:, 1] - t
        ends = []
        for slot, x in ((0, back_x), (1, home_wall_x)):
            lo, hi = y_lo - wide[:, slot, 0], y_hi + wide[:, slot, 1]
            ends.append((jnp.stack([x, 0.5 * (lo + hi), z_c[:, 2 + slot]], -1), jnp.stack([jnp.full((n,), t), 0.5 * (hi - lo), z_half[:, 2 + slot]], -1)))
        end_c = jnp.stack([e[0] for e in ends], 1)
        end_h = jnp.stack([e[1] for e in ends], 1)

        walls_present = jax.random.uniform(k_wall, (n, WALL_SLOTS)) < self.wall_probability

        # Blocks
        bx = jax.random.uniform(k_bx, (n, BLOCK_SLOTS), minval=0.0, maxval=1.0) * ((end_x + 1.0) - (home_x - 1.0))[:, None] + (home_x - 1.0)[:, None]
        bhalf = uniform(k_bhalf, (n, BLOCK_SLOTS, 2), self.block_half)
        bgap = uniform(k_bgap, (n, BLOCK_SLOTS), self.block_gap)
        left = jax.random.uniform(k_bside, (n, BLOCK_SLOTS)) < 0.5
        near_x = bx[..., None] + jnp.stack([-bhalf[..., 0], bhalf[..., 0]], -1)
        on_start = (near_x[..., 1] > home_x[:, None] - 0.05) & (near_x[..., 0] < pit_x0[:, None] + 0.05)
        on_far = (near_x[..., 1] > pit_x1[:, None] - 0.05) & (near_x[..., 0] < end_x[:, None] + 0.05)
        on_pit = (near_x[..., 1] > pit_x0[:, None]) & (near_x[..., 0] < pit_x1[:, None])
        # Find the outermost corridor edge over the block's x extent on each side
        edge_hi = jnp.full_like(bx, -1e3)
        edge_lo = jnp.full_like(bx, 1e3)
        edge_hi = jnp.where(on_start, jnp.maximum(edge_hi, (start_c[:, 1] + start_h[:, 1])[:, None]), edge_hi)
        edge_lo = jnp.where(on_start, jnp.minimum(edge_lo, (start_c[:, 1] - start_h[:, 1])[:, None]), edge_lo)
        edge_hi = jnp.where(on_far, jnp.maximum(edge_hi, (far_c[:, 1] + far_h[:, 1])[:, None]), edge_hi)
        edge_lo = jnp.where(on_far, jnp.minimum(edge_lo, (far_c[:, 1] - far_h[:, 1])[:, None]), edge_lo)
        edge_hi = jnp.where(on_pit, jnp.maximum(edge_hi, stone_hi[:, None]), edge_hi)
        edge_lo = jnp.where(on_pit, jnp.minimum(edge_lo, stone_lo[:, None]), edge_lo)
        none = ~(on_start | on_far | on_pit)
        centre = 0.5 * (start_c[:, 1] + far_c[:, 1])[:, None]
        edge_hi = jnp.where(none, centre, edge_hi)
        edge_lo = jnp.where(none, centre, edge_lo)
        by = jnp.where(left, edge_hi + bgap + bhalf[..., 1], edge_lo - bgap - bhalf[..., 1])
        block_c = jnp.stack([bx, by, z_c[:, WALL_SLOTS:]], -1)
        block_h = jnp.stack([bhalf[..., 0], bhalf[..., 1], z_half[:, WALL_SLOTS:]], -1)
        count = jax.random.randint(k_count, (n,), 0, self.blocks + 1)
        blocks_present = jnp.arange(BLOCK_SLOTS)[None, :] < count[:, None]

        centres = jnp.concatenate([side_c, end_c, block_c], 1)
        halves = jnp.concatenate([side_h, end_h, block_h], 1)
        present = jnp.concatenate([walls_present, blocks_present], 1) & on[:, None]
        centres = jnp.where(present[..., None], centres, jnp.asarray([0.0, 0.0, PARK_Z]))
        halves = jnp.where(present[..., None], halves, PARK_HALF)
        return centres, halves, on.astype(jnp.float32)

    def place(self, mjx_model: Any, data: Any, centres: jax.Array, halves: jax.Array) -> Tuple[Any, Any]:
        return write_box_model(mjx_model, self.geom_ids, centres, halves), write_box_geom_xpos(data, self.geom_ids, centres)
