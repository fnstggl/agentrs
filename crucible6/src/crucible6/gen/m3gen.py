"""Generation of v3 worlds (INTERFACE_CONTRACTS_v3 sections 2, 3.2, 4.1, 5): profile species masks, agent profiles,
boulders (loose heavy matter that needs pooled force) and "split" placement. Every draw uses its own phase
(PHASE_M3_*), so the base (v1/v2) params and state of a v3 world equal the base world's except where a v3 option
changes them on purpose (boulders add matter; split placement moves agents).
"""
from __future__ import annotations

import numpy as np

from .. import rng
from ..schema import TERRAIN_ROCK
from . import schema3
from .draws import PHASE_M3_BOULDERS, PHASE_M3_PLACEMENT, PHASE_M3_PROFILES, Draws


def profile_species_mask(cfg, seed: int) -> np.ndarray:
    """int32[P, K]: 1 where profile p perceives species k. None -> all; tuple -> those indices; "draw" ->
    round(profile_species_frac * K) species drawn per world (sampled without replacement, per profile in order)."""
    m3 = schema3.m3_of(cfg)
    K = cfg.chemistry.n_species
    P = len(m3.profiles)
    out = np.zeros((P, K), np.int32)
    d = Draws(seed, rng.STREAM_GEN, PHASE_M3_PROFILES)
    for p, prof in enumerate(m3.profiles):
        sv = prof.species_visible
        if sv is None:
            out[p] = 1
        elif isinstance(sv, str):
            if sv != "draw":
                raise ValueError(f"species_visible must be None, a tuple or 'draw', got {sv!r}")
            n = max(0, min(K, int(float(m3.profile_species_frac) * K + 0.5)))
            out[p, d.sample(K, n)] = 1
        else:
            out[p, [int(k) for k in sv]] = 1
    return out


def generate_m3(cfg, seed: int) -> dict:
    ap = schema3.agent_profiles(cfg)
    P = schema3.n_profiles(cfg)
    if len(ap) != cfg.n_agents or any(not 0 <= p < P for p in ap):
        raise ValueError("agent_profile must give a valid profile index per agent slot")
    return {"profile_species_mask": profile_species_mask(cfg, seed),
            "agent_profile": np.asarray(ap, dtype=np.int32)}


def add_boulders(cfg, seed: int, terrain: np.ndarray, matter: np.ndarray, species_mass: np.ndarray) -> np.ndarray:
    """boulder_fraction of the non-rock cells without matter get loose heavy matter: one random species, enough units
    for a mass drawn in boulder_mass_range (solid; heavier than one agent's push_force when >= push_force)."""
    m3 = schema3.m3_of(cfg)
    if m3.boulder_fraction <= 0:
        return matter
    matter = matter.copy()
    K = cfg.chemistry.n_species
    flat = matter.reshape(-1, K)
    cells = np.flatnonzero((terrain.reshape(-1) != TERRAIN_ROCK) & (flat.sum(axis=1) == 0))
    n = max(0, min(len(cells), int(float(m3.boulder_fraction) * len(cells) + 0.5)))
    d = Draws(seed, rng.STREAM_GEN, PHASE_M3_BOULDERS)
    lo, hi = (int(x) for x in m3.boulder_mass_range)
    for idx in d.sample(len(cells), n):
        c = int(cells[idx])
        k = d.below(K)
        target = d.between(lo, hi)
        mk = max(1, int(species_mass[k]))
        flat[c, k] += -(-target // mk)                       # ceil: mass >= target
    return flat.reshape(matter.shape)


def split_placement(cfg, seed: int, free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """"split": the agents of profile p start in vertical band p of P equal bands (STREAM_INIT, own phase)."""
    H, W, A = cfg.height, cfg.width, cfg.n_agents
    P = schema3.n_profiles(cfg)
    ap = schema3.agent_profiles(cfg)
    d = Draws(seed, rng.STREAM_INIT, PHASE_M3_PLACEMENT)
    taken: set = set()
    pos = np.zeros((A, 2), np.int32)
    for i in range(A):
        band = ap[i]
        x0, x1 = band * W // P, (band + 1) * W // P
        cand = [int(c) for c in free if x0 <= int(c) % W < x1 and int(c) not in taken]
        if not cand:
            raise ValueError(f"no free cell in the band of profile {band}")
        c = cand[d.below(len(cand))]
        taken.add(c)
        pos[i] = (c // W, c % W)
    dirs = np.array([d.below(4) for _ in range(A)], dtype=np.int32)
    return pos, dirs
