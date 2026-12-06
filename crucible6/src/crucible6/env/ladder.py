"""Learnability ladder: curriculum levels = world DISTRIBUTIONS selected by structural properties (world side only).

Every world is produced by the normal generator (`gen.generate` / `gen.initial_state`) and must pass normal admission
(`gen.admit`). A level only filters which generated worlds enter its pool; nothing is scripted, no recipe or hint
reaches the learner (learners still see only `env.observe`). The predicates read hidden params and therefore run on
the world side (pool building), never in a learner.

An *option* is a reaction r an agent can use for energy: delta_e[r] >= 4 * react_cost; every needed species (its
reactant species plus its catalyst) is present at t=0 in deposits or emitted by a source on a non-rock cell; and r is
the reaction REACT would apply when the agent carries exactly r's reactants (plus one catalyst unit), i.e. no
lower-index reaction pre-empts it. needed(r) = number of distinct needed species.

* Level 0: some option needs ONE species and that species is abundant near every agent (>= 2 cells holding it within
  Chebyshev radius 4 of each agent at t=0); config with denser deposits (deposit_fraction 0.35, deposit_max 24).
* Level 1: some option needs one species (default config, default deposit density).
* Level 2: options exist but every option needs >= 2 distinct species (default config).
* Level 3: the default distribution (every admitted world; = the L1 pools).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np

from .. import schema
from ..config import WorldConfig

LEVELS = (0, 1, 2, 3)
GAIN_FACTOR = 4
ABUNDANCE_RADIUS = 4
ABUNDANCE_CELLS = 2


def level_cfg(level: int) -> WorldConfig:
    if level == 0:
        return WorldConfig(deposit_fraction=0.35, deposit_max=24)
    return WorldConfig()


def _present(cfg, p, s0):
    K = cfg.chemistry.n_species
    present = s0["cell_matter"].reshape(-1, K).sum(0) > 0
    for i in range(p["src_species"].shape[0]):
        if s0["cell_terrain"][p["src_y"][i], p["src_x"][i]] != schema.TERRAIN_ROCK:
            present[p["src_species"][i]] = True
    return present


def _first_applicable(p, carry):
    for r in range(p["rx_reactants"].shape[0]):
        c = int(p["rx_catalyst"][r])
        if np.all(carry >= p["rx_reactants"][r]) and (c == -1 or carry[c] >= 1):
            return r
    return None


def options(cfg: WorldConfig, p: dict, s0: dict) -> list[dict]:
    present = _present(cfg, p, s0)
    out = []
    for r in range(p["rx_reactants"].shape[0]):
        if p["rx_delta_e"][r] < GAIN_FACTOR * cfg.react_cost:
            continue
        reac = p["rx_reactants"][r].astype(np.int64)
        cat = int(p["rx_catalyst"][r])
        species = set(np.flatnonzero(reac).tolist()) | ({cat} if cat >= 0 else set())
        if not all(present[k] for k in species):
            continue
        carry = reac.copy()
        if cat >= 0:
            carry[cat] = max(carry[cat], 1)
        if _first_applicable(p, carry) != r:
            continue
        out.append({"r": r, "species": sorted(species), "needed": len(species), "delta_e": int(p["rx_delta_e"][r]),
                    "units": int(carry.sum()), "catalyst": cat})
    return sorted(out, key=lambda o: (o["needed"], o["units"], -o["delta_e"]))


def _abundant_near_agents(cfg, s0, k) -> bool:
    has = s0["cell_matter"][:, :, k] > 0
    R = ABUNDANCE_RADIUS
    for i in range(cfg.n_agents):
        y, x = map(int, s0["agent_pos"][i])
        win = has[max(0, y - R): y + R + 1, max(0, x - R): x + R + 1]
        if int(win.sum()) < ABUNDANCE_CELLS:
            return False
    return True


def matches(level: int, cfg: WorldConfig, p: dict, s0: dict) -> bool:
    if level == 3:
        return True
    opts = options(cfg, p, s0)
    if not opts:
        return False
    single = [o for o in opts if o["needed"] == 1]
    if level == 0:
        return any(_abundant_near_agents(cfg, s0, o["species"][0]) for o in single)
    if level == 1:
        return bool(single)
    return not single and opts[0]["needed"] == 2


def best_option(cfg, p, s0, level: int | None = None):
    """The most accessible option (fewest needed species, fewest units, largest gain); for level 0 the abundant one."""
    opts = options(cfg, p, s0)
    if level == 0:
        opts = [o for o in opts if o["needed"] == 1 and _abundant_near_agents(cfg, s0, o["species"][0])] or opts
    return opts[0] if opts else None


# ------------------------------------------------------------------ seeds (pilot / validation only; never sealed)
def train_seeds(level: int, n: int) -> list[int]:
    """Candidate training seeds of a level (top bit clear; disjoint from the L1 training range 1_000_000..)."""
    return [3_000_000 + level * 1_000_000 + i for i in range(n)]


def validation_seeds(level: int, n: int) -> list[int]:
    out, i = [], 0
    while len(out) < n:
        h = hashlib.sha256(f"crucible6/ladder/L{level}/validation/{i}".encode()).digest()
        s = int.from_bytes(h[:4], "little") | 0x80000000
        if s not in out:
            out.append(s)
        i += 1
    return out


def select_one(args):
    """Worker: (cfg json, seed, level) -> (params, state0, summary) if the generated world matches the level and is
    admitted, else (None, None, reason)."""
    cfg_json, seed, level = args
    from .. import gen
    from .pool import _cfg_from_json
    cfg = _cfg_from_json(cfg_json)
    try:
        p = gen.generate(cfg, int(seed))
        s0 = gen.initial_state(cfg, p, int(seed))
    except ValueError as e:
        return None, None, f"generation_error: {e}"
    if not matches(level, cfg, p, s0):
        return None, None, "level_predicate"
    rep = gen.admit(cfg, p, s0)
    if not rep["admitted"]:
        return None, None, "admission: " + ";".join(rep["reasons"])
    opt = best_option(cfg, p, s0, level)
    return p, s0, {"seed_requested": int(seed), "seed_used": int(seed), "tries": 1, "rejections": [],
                   "level": level, "best_option": opt, "n_options": len(options(cfg, p, s0))}


def describe() -> dict:
    return {"levels": {0: "single-species option + abundant near agents, deposit_fraction 0.35, deposit_max 24",
                       1: "single-species option, default config", 2: "options need >= 2 distinct species",
                       3: "default distribution"},
            "gain_factor": GAIN_FACTOR, "abundance": {"radius": ABUNDANCE_RADIUS, "cells": ABUNDANCE_CELLS},
            "level0_cfg_overrides": {k: v for k, v in dataclasses.asdict(level_cfg(0)).items()
                                     if v != dataclasses.asdict(WorldConfig())[k]}}


def level_json(level: int) -> str:
    return json.dumps({"level": level, **describe()}, sort_keys=True)
