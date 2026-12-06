"""World configurations, seed ranges and parallel admitted-world generation for the acceptance procedures.

Config variants (each WorldConfig is part of a world's identity; ``default`` is the L1 training config):

* ``default``  : WorldConfig() (32x32, 4 agents, NA3 M3 K6 R8).
* ``dense``    : 12x12, 8 agents, K8 R12, p_catalysed 0.6, solid_mass 60, agents start with 1500 energy just below
                 a cap of 1510: crowded cells, heavy (solid) matter cells, catalysis, long-lived agents, and REACT
                 gains that overflow the energy cap (the excess-to-heat path).
* ``ood_chem`` : the E6 out-of-distribution chemistry budget (NA5 M5 K10 R8) with agents starting at 1000 energy.
* ``large``    : 64x64, 16 agents, 24 sources, agents start with 1000 energy.
* ``ood_e6``   : WorldConfig with the E6 OOD chemistry budget and every other field at its default (E6 only).

Seed ranges are disjoint per procedure and per config (``seed_base``); worlds go through ``gen.generate_admitted``
(deterministic seed walk) and the seed actually used is recorded. Pilot runs use the 9_000_000+ range only.
"""
from __future__ import annotations

import dataclasses
import os
import time
from multiprocessing import get_context

import numpy as np

from ..config import ChemistryBudget, WorldConfig

OOD_BUDGET = dataclasses.replace(ChemistryBudget(), n_atoms=5, max_atoms_per_species=5, n_species=10)

CONFIGS = {
    "default": WorldConfig(),
    "dense": WorldConfig(height=12, width=12, n_agents=8, solid_mass=60, agent_energy_init=1500,
                         agent_energy_cap=1510,
                         chemistry=dataclasses.replace(ChemistryBudget(), n_species=8, n_reactions=12,
                                                       p_catalysed=0.6)),
    "ood_chem": WorldConfig(agent_energy_init=1000, chemistry=OOD_BUDGET),
    "large": WorldConfig(height=64, width=64, n_agents=16, n_sources=24, agent_energy_init=1000),
    "ood_e6": WorldConfig(chemistry=OOD_BUDGET),
}
CONFIG_INDEX = {name: i for i, name in enumerate(CONFIGS)}

PROC_SEED_BASE = {"E1": 4_000_000, "E2": 2_000_000, "E6": 6_000_000, "E10": 3_000_000, "E12": 5_000_000}
PILOT_OFFSET = 9_000_000          # pilot seeds: 9_000_000 + (base // 1e6) * 100_000 + 10_000 * config index


def seed_base(proc: str, config: str, pilot: bool = False) -> int:
    """First generator seed of (procedure, config): base + 100_000 * config index (+ pilot shift)."""
    b = PROC_SEED_BASE[proc] + 100_000 * CONFIG_INDEX[config]
    if pilot:
        b = PILOT_OFFSET + (PROC_SEED_BASE[proc] // 1_000_000) * 100_000 + 10_000 * CONFIG_INDEX[config]
    return b


def world_seeds(proc: str, counts: dict, pilot: bool = False) -> list[tuple[str, int]]:
    """[(config name, generator seed)] for ``counts`` = {config: n}, in config order then seed order."""
    out = []
    for name in CONFIGS:
        for i in range(int(counts.get(name, 0))):
            out.append((name, seed_base(proc, name, pilot) + i))
    return out


def generate(config: str, seed: int, max_tries: int = 64) -> dict:
    """Admitted world for (config, seed): {"params", "state0", "info"} (info: seed_used, tries, rejection reasons,
    hashes, n_reactions, n_sources, admission details needed downstream). Raises RuntimeError if none admitted."""
    from .. import gen
    from ..kernel import canon
    cfg = CONFIGS[config]
    t0 = time.perf_counter()
    params, state0, rep, used = gen.generate_admitted(cfg, seed, max_tries=max_tries)
    info = {"config": config, "seed": int(seed), "seed_used": int(used), "tries": int(rep.get("tries", 1)),
            "rejection_reasons": [r["reasons"] for r in rep.get("rejections", [])],
            "params_hash": canon.params_hash(params, cfg), "state0_hash": canon.state_hash(state0, cfg),
            "n_reactions": int(params["rx_reactants"].shape[0]), "n_sources": int(params["src_species"].shape[0]),
            "spontaneous_firings": rep["details"]["nondegenerate"]["spontaneous_firings"],
            "exothermic_obtainable_reactions": rep["details"]["intervention"]["exothermic_obtainable_reactions"],
            "observable_reactions": rep["details"]["intervention"]["observable_reactions"],
            "generate_s": round(time.perf_counter() - t0, 3)}
    return {"params": params, "state0": state0, "info": info}


def pool_map(fn, items, procs: int, method: str = "fork"):
    """Order-preserving parallel map in worker processes. ``method="fork"`` (default) is for numpy-only work and must
    not be used after JAX has been initialised in this process; ``"spawn"`` is safe then. procs <= 1 runs inline."""
    items = list(items)
    if procs <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with get_context(method).Pool(min(procs, len(items)), maxtasksperchild=8) as pool:
        return pool.map(fn, items, chunksize=1)


def np_digest(arr) -> str:
    import hashlib
    a = np.ascontiguousarray(np.asarray(arr))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


__all__ = ["CONFIGS", "OOD_BUDGET", "seed_base", "world_seeds", "generate", "pool_map", "np_digest",
           "PROC_SEED_BASE", "PILOT_OFFSET"]
