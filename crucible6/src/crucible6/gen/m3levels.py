"""M3 information-bearing ladder levels (workstream CD; for WS-EL's M3 learning pilots, style of
``scripts/m3_families.py`` m3-families/v1 on c6/el4).

**F2 "L1i"** (assay / novice family on the D6-30 v2-off base, at the family's own densities): a normally generated,
normally ADMITTED F2 world is in L1i iff, at t = 0,
  (a) some option needs ONE species (``env.ladder`` level-1 predicate); the fuel is the species of the best such
      option (``ladder.best_option``; EL's ``fuel_species``);
  (b) NO cell holding the fuel lies within the novice body's sensor radius (Chebyshev <= r_novice = 3) of the novice,
      and no fuel source sits there either (a source would put fuel in its window within a few ticks);
  (c) at least one cell holding the fuel lies within the assay body's radius (Chebyshev <= r_assay = 5) of it.
Bodies are identified from the world's own profiles (agent_profile, M3Config.profiles: the assay body and the
smallest-radius body). Selection only filters which generated worlds enter a pool: nothing is scripted and nothing
but ``env.observe`` and the declared signal reaches a learner. The predicate reads params and state (world side).

Seed streams (disjoint by construction; EL's scheme, level slot 3 = L1i, unused by EL's L0-L2):
  train       5_000_000 + 1_000_000 * family_index + 100_000 * 3 + i        (i < 100_000; top bit clear)
  validation  sha256("crucible6/m3/<family>/L1i/validation/<i>")[:4] LE | 2**31
  sealed      sha256("crucible6/<experiment>/sealed/<salt>/<i>")[:4] LE | 2**31 (salt minted after training)
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from ..config import M2Config, WorldConfig
from .families import family_config

VERSION = "m3-levels/v1"
FAMILY = "F2_assay_novice"
FAMILY_INDEX = 1                                   # EL's m3_families.FAMILIES = ("F1_scout_forager", "F2_assay_novice")
LEVEL_SLOT = 3                                     # train-stream slot of L1i (EL's L0-L2 use 0-2)
V2_OFF = M2Config(bonds=False, push=False, excitation=False, ex_chem=False, marks=False, contact_conduction=False)


def l1i_cfg(**overrides) -> WorldConfig:
    """The exact L1i world configuration: the F2 family (its own densities) on the v2-off base (D6-30), as a plain
    WorldConfig (JSON round trip, same spec hash). ``overrides`` (WorldConfig fields) are for declared variants."""
    cfg = family_config(FAMILY, m2=V2_OFF, **overrides)
    return WorldConfig.from_json(cfg.to_json())


def config_record(cfg: WorldConfig | None = None) -> dict:
    cfg = l1i_cfg() if cfg is None else cfg
    sha = hashlib.sha256(f"crucible6/world/v{cfg.schema_version}/".encode() + cfg.to_json().encode()).hexdigest()
    return {"version": VERSION, "family": FAMILY, "level": "L1i", "config_json": json.loads(cfg.to_json()),
            "config_sha256": sha, "spec_hash_seed0": cfg.spec_hash(0),
            "spec_hash_rule": "per world: WorldConfig.spec_hash(seed) = sha256('crucible6/world/v<schema>/' + config "
                              "JSON + '/seed=<seed>')"}


# ------------------------------------------------------------------ bodies and the predicate
def bodies(cfg, params) -> tuple[int, int, int, int]:
    """(assay slot, its radius, novice slot, its radius) from the world's own profiles."""
    m3 = cfg.m3
    prof = [int(p) for p in np.asarray(params["agent_profile"])]
    rad = [min(cfg.view // 2, m3.profiles[p].radius if m3.profiles[p].radius is not None else cfg.view // 2)
           for p in prof]
    assay = [i for i, p in enumerate(prof) if m3.profiles[p].assay]
    if len(assay) != 1:
        raise ValueError("L1i needs exactly one assay body")
    a = assay[0]
    others = [i for i in range(cfg.n_agents) if i != a]
    n = min(others, key=lambda i: (rad[i], i))
    return a, rad[a], n, rad[n]


def fuel_species(cfg, params, s0) -> int:
    """The species of the best single-species option at t = 0 (-1 if none)."""
    from ..env import ladder
    o = ladder.best_option(cfg, params, s0, None)
    return int(o["species"][0]) if o is not None and o["needed"] == 1 else -1


def _cheb_cells(cells: np.ndarray, y: int, x: int) -> np.ndarray:
    return np.abs(cells - np.array([y, x])).max(axis=1) if len(cells) else np.zeros(0, int)


HIDE = ("best", "all_single")


def l1i_report(cfg, params, s0, hide: str = "best") -> dict:
    """The L1i predicate with its parts (world side). ``hide="all_single"`` (declared variant L1i-s) also requires
    every species of every single-species option to be absent from the novice's radius (matter and sources)."""
    if hide not in HIDE:
        raise ValueError(f"hide must be one of {HIDE}")
    from ..env import ladder
    from ..schema import TERRAIN_ROCK
    out = {"single_option": bool(ladder.matches(1, cfg, params, s0)), "fuel": -1}
    if not out["single_option"]:
        return dict(out, ok=False, reason="no_single_species_option")
    k = fuel_species(cfg, params, s0)
    a, ra, n, rn = bodies(cfg, params)
    cells = np.argwhere(np.asarray(s0["cell_matter"])[:, :, k] > 0)
    srcs = np.array([(int(y), int(x)) for y, x, sp in zip(params["src_y"], params["src_x"], params["src_species"])
                     if int(sp) == k and s0["cell_terrain"][y, x] != TERRAIN_ROCK]).reshape(-1, 2)
    ny, nx = (int(v) for v in s0["agent_pos"][n])
    ay, ax = (int(v) for v in s0["agent_pos"][a])
    d_nov = _cheb_cells(cells, ny, nx)
    d_src = _cheb_cells(srcs, ny, nx)
    d_ass = _cheb_cells(cells, ay, ax)
    out.update({"fuel": k, "assay_slot": a, "assay_radius": ra, "novice_slot": n, "novice_radius": rn,
                "fuel_cells": int(len(cells)), "nearest_to_novice": int(d_nov.min()) if len(cells) else None,
                "nearest_to_assay": int(d_ass.min()) if len(cells) else None,
                "fuel_source_near_novice": bool((d_src <= rn).any())})
    out["hidden_from_novice"] = bool(not (d_nov <= rn).any() and not out["fuel_source_near_novice"])
    if hide == "all_single":
        for o in ladder.options(cfg, params, s0):
            if o["needed"] != 1 or o["species"][0] == k:
                continue
            j = o["species"][0]
            cj = np.argwhere(np.asarray(s0["cell_matter"])[:, :, j] > 0)
            sj = np.array([(int(y), int(x)) for y, x, sp in zip(params["src_y"], params["src_x"], params["src_species"])
                           if int(sp) == j and s0["cell_terrain"][y, x] != TERRAIN_ROCK]).reshape(-1, 2)
            if (_cheb_cells(cj, ny, nx) <= rn).any() or (_cheb_cells(sj, ny, nx) <= rn).any():
                out["hidden_from_novice"] = False
                out["other_option_near_novice"] = j
    out["seen_by_assay"] = bool((d_ass <= ra).any())
    out["ok"] = out["hidden_from_novice"] and out["seen_by_assay"]
    if not out["ok"]:
        out["reason"] = "fuel_near_novice" if not out["hidden_from_novice"] else "fuel_not_near_assay"
    return out


def l1i_matches(cfg, params, s0, hide: str = "best") -> bool:
    return l1i_report(cfg, params, s0, hide)["ok"]


# ------------------------------------------------------------------ seeds
def train_seeds(n: int) -> list[int]:
    if n > 100_000:
        raise ValueError("the L1i train stream holds 100,000 seeds")
    return [5_000_000 + 1_000_000 * FAMILY_INDEX + 100_000 * LEVEL_SLOT + i for i in range(n)]


def hashed_seeds(tag: str, n: int) -> list[int]:
    out, seen, i = [], set(), 0
    while len(out) < n:
        s = int.from_bytes(hashlib.sha256(f"{tag}/{i}".encode()).digest()[:4], "little") | 0x80000000
        if s not in seen:
            seen.add(s)
            out.append(s)
        i += 1
    return out


def validation_seeds(n: int) -> list[int]:
    return hashed_seeds(f"crucible6/m3/{FAMILY}/L1i/validation", n)


def sealed_seeds(experiment: str, salt: str, n: int) -> list[int]:
    return hashed_seeds(f"crucible6/{experiment}/sealed/{salt}", n)


# ------------------------------------------------------------------ selection
def select(cfg, seed: int, ticks: int | None = None, hide: str = "best") -> tuple[dict | None, dict | None, dict]:
    """(params, state0, info) if the generated world matches L1i and passes normal admission, else
    (None, None, info with the reason). The predicate runs first (cheap), admission second."""
    from . import admission, world
    try:
        p = world.generate(cfg, int(seed))
        s0 = world.initial_state(cfg, p, int(seed))
    except ValueError as e:
        return None, None, {"seed": int(seed), "reason": f"generation_error: {e}"}
    rep = l1i_report(cfg, p, s0, hide)
    if not rep["ok"]:
        return None, None, {"seed": int(seed), "reason": "level_predicate:" + rep["reason"], "l1i": rep}
    adm = admission.admit(cfg, p, s0) if ticks is None else admission.admit(cfg, p, s0, ticks=ticks)
    if not adm["admitted"]:
        return None, None, {"seed": int(seed), "reason": "admission:" + ";".join(adm["reasons"]), "l1i": rep}
    return p, s0, {"seed": int(seed), "l1i": rep}


def _select_job(args):
    cfg_json, seed, ticks, hide = args
    return select(WorldConfig.from_json(cfg_json), seed, ticks, hide)


def build_pool(candidates, n: int, cfg=None, ticks: int | None = None, log=None, workers: int = 1,
               hide: str = "best") -> dict:
    """The first n candidate seeds (in candidate order) whose world matches L1i and is admitted:
    {"seeds", "worlds": [(params, state0)], "infos", "tried", "rejections": {reason: count}}. ``workers`` > 1
    evaluates candidates in parallel (spawned processes; the result is the same)."""
    cfg = l1i_cfg() if cfg is None else cfg
    cands = [int(s) for s in candidates]
    seeds, worlds, infos, rej, tried = [], [], [], {}, 0
    pool = None
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(workers)
    try:
        i, chunk = 0, (4 * workers if workers > 1 else 1)
        while len(seeds) < n and i < len(cands):
            batch = cands[i:i + chunk]
            i += len(batch)
            jobs = [(cfg.to_json(), s, ticks, hide) for s in batch]
            res = pool.map(_select_job, jobs, chunksize=1) if pool is not None else [_select_job(j) for j in jobs]
            for s, (p, s0, info) in zip(batch, res):
                if len(seeds) == n:
                    break
                tried += 1
                if p is None:
                    r = info["reason"].split(";")[0]
                    rej[r] = rej.get(r, 0) + 1
                    continue
                seeds.append(s)
                worlds.append((p, s0))
                infos.append(info)
            if log is not None:
                log(f"L1i: {len(seeds)}/{n} after {tried} candidates {rej}")
    finally:
        if pool is not None:
            pool.close()
    if len(seeds) < n:
        raise RuntimeError(f"L1i: only {len(seeds)} of {n} worlds in {tried} candidates ({rej})")
    return {"seeds": seeds, "worlds": worlds, "infos": infos, "tried": tried, "rejections": rej}
