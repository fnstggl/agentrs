"""Terrain, sunlight, renewable sources and deposits (INTERFACE_CONTRACTS section 2, "Terrain and processes").

All integer. Value noise: uniform lattice values in [0, 1023] at a coarse and a fine spacing, bilinearly
interpolated with integer weights and summed (coarse octave dominates). Quantile thresholds are taken by rank
(ties broken by cell index), so the requested fractions are met exactly.
"""
from __future__ import annotations

import numpy as np

from .. import rng
from ..config import WorldConfig
from ..schema import TERRAIN_FLOOR, TERRAIN_ROCK, TERRAIN_SOIL
from .draws import (PHASE_DEPOSITS, PHASE_SOIL_COARSE, PHASE_SOIL_FINE, PHASE_SOURCES, PHASE_SUN,
                    PHASE_TERRAIN_COARSE, PHASE_TERRAIN_FINE, Draws, hash_block)

TERRAIN_COND = (8, 1, 12)    # floor, rock, soil (contract section 2)
NOISE_LEVELS = 1024


def frac_count(fraction: float, n: int) -> int:
    """round(fraction * n), half up, clipped to [0, n]."""
    return max(0, min(n, int(float(fraction) * n + 0.5)))


def value_noise(H: int, W: int, seed: int, phase: int, spacing: int) -> np.ndarray:
    """Integer value noise, int64[H, W], values in [0, (NOISE_LEVELS - 1) * spacing**2]."""
    s = int(spacing)
    gh, gw = H // s + 2, W // s + 2
    lat = (hash_block(seed, rng.STREAM_GEN, phase, gh * gw) % np.uint32(NOISE_LEVELS)).astype(np.int64)
    lat = lat.reshape(gh, gw)
    y = np.arange(H)[:, None]
    x = np.arange(W)[None, :]
    cy, fy = y // s, y % s
    cx, fx = x // s, x % s
    v = (lat[cy, cx] * (s - fx) * (s - fy) + lat[cy, cx + 1] * fx * (s - fy) +
         lat[cy + 1, cx] * (s - fx) * fy + lat[cy + 1, cx + 1] * fx * fy)
    return v.astype(np.int64)


def fractal_noise(H: int, W: int, seed: int, phase_coarse: int, phase_fine: int) -> np.ndarray:
    """Two octaves on a common integer scale, coarse weighted 2 : 1 over fine."""
    coarse = max(2, min(H, W) // 4)
    fine = max(1, coarse // 2)
    a = value_noise(H, W, seed, phase_coarse, coarse) * (fine * fine) * 2
    b = value_noise(H, W, seed, phase_fine, fine) * (coarse * coarse)
    return a + b


def lowest_by_rank(values: np.ndarray, count: int) -> np.ndarray:
    """Boolean mask of the `count` smallest values (ties broken by flat index)."""
    flat = values.reshape(-1)
    order = np.lexsort((np.arange(flat.size), flat))
    mask = np.zeros(flat.size, dtype=bool)
    mask[order[:count]] = True
    return mask.reshape(values.shape)


def make_terrain(cfg: WorldConfig, seed: int) -> np.ndarray:
    """int32[H, W]: ROCK on the rock_fraction lowest-noise cells; the rest split into SOIL (upper half of a second,
    independent noise field) and FLOOR."""
    H, W = cfg.height, cfg.width
    n = H * W
    rock = lowest_by_rank(fractal_noise(H, W, seed, PHASE_TERRAIN_COARSE, PHASE_TERRAIN_FINE),
                          frac_count(cfg.rock_fraction, n))
    soil_noise = fractal_noise(H, W, seed, PHASE_SOIL_COARSE, PHASE_SOIL_FINE)
    floor = lowest_by_rank(soil_noise, n // 2)
    terrain = np.where(floor, TERRAIN_FLOOR, TERRAIN_SOIL).astype(np.int32)
    terrain[rock] = TERRAIN_ROCK
    return terrain


def make_sun(cfg: WorldConfig, seed: int) -> np.ndarray:
    """A smooth band of sunlight: orientation (horizontal, vertical or one of two diagonals) and centre line drawn;
    the sun_fraction cells closest to the centre line are lit, intensity sun_max on the line falling linearly to 1
    at the band edge. Zero elsewhere."""
    H, W = cfg.height, cfg.width
    n = H * W
    d = Draws(seed, rng.STREAM_GEN, PHASE_SUN)
    orient = d.below(4)
    y = np.arange(H, dtype=np.int64)[:, None] + np.zeros((1, W), dtype=np.int64)
    x = np.arange(W, dtype=np.int64)[None, :] + np.zeros((H, 1), dtype=np.int64)
    if orient == 0:
        coord, lo, hi = y, 0, H - 1
    elif orient == 1:
        coord, lo, hi = x, 0, W - 1
    elif orient == 2:
        coord, lo, hi = y + x, 0, H + W - 2
    else:
        coord, lo, hi = y - x + (W - 1), 0, H + W - 2
    centre = d.between(lo, hi)
    dist = np.abs(coord - centre)
    count = frac_count(cfg.sun_fraction, n)
    lit = lowest_by_rank(dist, count)
    sun = np.zeros((H, W), dtype=np.int64)
    if count > 0 and cfg.sun_max > 0:
        dmax = int(dist[lit].max())
        sun_lit = 1 + ((cfg.sun_max - 1) * (dmax - dist)) // max(dmax, 1)
        sun = np.where(lit, sun_lit, 0)
    return sun.astype(np.int32)


def make_sources(cfg: WorldConfig, seed: int, terrain: np.ndarray) -> dict[str, np.ndarray]:
    """n_sources renewable sources on distinct non-rock cells (fewer if there are fewer non-rock cells)."""
    K = cfg.chemistry.n_species
    d = Draws(seed, rng.STREAM_GEN, PHASE_SOURCES)
    cells = np.flatnonzero(terrain.reshape(-1) != TERRAIN_ROCK)
    picks = [int(cells[i]) for i in d.sample(len(cells), cfg.n_sources)]
    lo, hi = int(cfg.source_period_range[0]), int(cfg.source_period_range[1])
    sp, sy, sx, per, ph = [], [], [], [], []
    for c in picks:
        sp.append(d.below(K))
        sy.append(c // cfg.width)
        sx.append(c % cfg.width)
        p = d.between(lo, hi)
        per.append(p)
        ph.append(d.below(p))
    as32 = lambda v: np.array(v, dtype=np.int32)
    return {"src_species": as32(sp), "src_y": as32(sy), "src_x": as32(sx), "src_period": as32(per),
            "src_phase": as32(ph)}


def make_deposits(cfg: WorldConfig, seed: int, terrain: np.ndarray) -> np.ndarray:
    """int32[H, W, K]: deposit_fraction of non-rock cells hold 1..deposit_max units of one random species."""
    H, W, K = cfg.height, cfg.width, cfg.chemistry.n_species
    d = Draws(seed, rng.STREAM_GEN, PHASE_DEPOSITS)
    cells = np.flatnonzero(terrain.reshape(-1) != TERRAIN_ROCK)
    count = frac_count(cfg.deposit_fraction, len(cells))
    matter = np.zeros((H * W, K), dtype=np.int32)
    for i in d.sample(len(cells), count):
        c = int(cells[i])
        k = d.below(K)
        matter[c, k] = d.between(1, cfg.deposit_max)
    return matter.reshape(H, W, K)
