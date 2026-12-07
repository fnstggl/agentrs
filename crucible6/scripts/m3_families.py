#!/usr/bin/env python
"""M3 learning-pilot world configurations, ladder levels and seed streams (workstream EL; ruling D6-30).

Versioned config module: the L3 entry pins this file's git tree hash together with the full WorldConfig JSON and
spec hash of every family/level it uses. gen/families.py is not edited; this module only adds overrides.

* Families on the v2-OFF base (D6-30): ``gen.families.family_config(name, m2=V2_OFF, ...)`` with every v2 layer off
  (bonds, push, excitation, ex_chem, marks, contact_conduction). The same seed generates the identical world as the
  v1-base family (tests/test_m3_families.py); dynamics equal the v1 base for v1 action ids up to L14. The 14 extra v2
  action ids and the extra (always-zero) observation channels are KEPT (no action masking): declared in the entry.
* Ladder levels (style of the L1 ladder, crucible6.env.ladder; selection on generated + ADMITTED worlds by structural
  properties read on the world side; nothing reaches a learner but env.observe + the declared signal):
    L0: L1-level-0 densities (deposit_fraction 0.35, deposit_max 24) and some option needs ONE species that is
        abundant (>= 2 cells within Chebyshev radius 4) near every agent at t = 0 (ladder.matches(0, ...));
    L1: the family's own densities and some option needs one species (ladder.matches(1, ...));
    L2: the family's default distribution (every admitted world).
* Seed streams (disjoint by construction; checked at sealing):
    train      5_000_000 + 1_000_000 * family_index + 100_000 * level + i         (top bit clear)
    validation sha256("crucible6/m3/<family>/L<level>/validation/<i>")[:4] LE | 2**31
    sealed     sha256("crucible6/<experiment>/sealed/<salt>/<i>")[:4] LE | 2**31, salt minted AFTER training.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

from crucible6.config import M2Config, WorldConfig

FAMILIES = ("F1_scout_forager", "F2_assay_novice")
LEVELS = (0, 1, 2)
EXTRA_LEVELS = ("L1i", "L1i-r")         # information-bearing F2 levels in crucible6.gen.m3levels (L1i: WS-CD; L1i-r: EL, D6-51)


def norm_level(level):
    """0 / 1 / 2 (this module's ladder) or "L1i" (gen.m3levels)."""
    if isinstance(level, str) and level.strip().upper() in ("L1I", "L1I-R"):
        return "L1i" if level.strip().upper() == "L1I" else "L1i-r"
    level = int(level)
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    return level


def is_l1i(level) -> bool:
    """True for the gen.m3levels levels (L1i, L1i-r)."""
    return norm_level(level) in EXTRA_LEVELS
VERSION = "m3-families/v1"
V2_OFF = M2Config(bonds=False, push=False, excitation=False, ex_chem=False, marks=False, contact_conduction=False)
L0_DENSITY = dict(deposit_fraction=0.35, deposit_max=24)


def pilot_cfg(family: str, level: int, base: str = "v2off") -> WorldConfig:
    """The exact world configuration of a family / level. base="v1" gives the contract family without the m2
    override (for the same-world check only: jaxb runs v3 only on a v2 base)."""
    from crucible6.gen.families import family_config
    if is_l1i(level):
        from crucible6.gen import m3levels
        if family != m3levels.FAMILY or base != "v2off":
            raise ValueError("L1i / L1i-r are defined for F2_assay_novice on the v2-off base only")
        return m3levels.level_cfg(norm_level(level))
    level = norm_level(level)
    if family not in FAMILIES:
        raise ValueError(f"unknown family/level {family}/{level}")
    over = dict(L0_DENSITY) if level == 0 else {}
    if base == "v2off":
        over["m2"] = V2_OFF
    elif base != "v1":
        raise ValueError("base must be 'v2off' or 'v1'")
    cfg = family_config(family, **over)
    return WorldConfig.from_json(cfg.to_json())                 # plain WorldConfig (JSON round trip, same hash)


def cfg_record(family: str, level) -> dict:
    cfg = pilot_cfg(family, level)
    from crucible6 import schema
    cfg_sha = hashlib.sha256(f"crucible6/world/v{cfg.schema_version}/".encode() + cfg.to_json().encode()).hexdigest()
    return {"family": family, "level": level, "label": f"{family} L{level} (v2-off base)", "config_json":
            json.loads(cfg.to_json()), "config_sha256": cfg_sha, "spec_hash_seed0": cfg.spec_hash(0),
            "spec_hash_rule": "per world: WorldConfig.spec_hash(seed) = sha256('crucible6/world/v<schema>/' + "
                              "config JSON + '/seed=<seed>')", "n_actions": schema.n_actions(cfg),
            "obs_shapes": {k: list(v) for k, v in schema.obs_shapes(cfg).items()},
            "utter_bandwidth": schema.utter_bandwidth(cfg), "n_symbols": int(cfg.n_symbols)}


def matches(family: str, level: int, cfg, p, s0) -> bool:
    from crucible6.env import ladder
    if level == 2:
        return True
    return ladder.matches(0 if level == 0 else 1, cfg, p, s0)


# ------------------------------------------------------------------ seeds
def family_index(family: str) -> int:
    return FAMILIES.index(family)


def train_seeds(family: str, level, n: int) -> list[int]:
    if is_l1i(level):
        from crucible6.gen import m3levels
        return m3levels.train_seeds(n, norm_level(level))
    return [5_000_000 + 1_000_000 * family_index(family) + 100_000 * norm_level(level) + i for i in range(n)]


def hashed_seeds(tag: str, n: int) -> list[int]:
    out, seen, i = [], set(), 0
    while len(out) < n:
        h = hashlib.sha256(f"{tag}/{i}".encode()).digest()
        s = int.from_bytes(h[:4], "little") | 0x80000000
        if s not in seen:
            seen.add(s)
            out.append(s)
        i += 1
    return out


def validation_seeds(family: str, level, n: int) -> list[int]:
    if is_l1i(level):
        from crucible6.gen import m3levels
        return m3levels.validation_seeds(n, norm_level(level))
    return hashed_seeds(f"crucible6/m3/{family}/L{level}/validation", n)


def sealed_seeds(experiment: str, salt: str, n: int) -> list[int]:
    return hashed_seeds(f"crucible6/{experiment}/sealed/{salt}", n)


# ------------------------------------------------------------------ selected pools
def _select(args):
    family, level, seed = args
    from crucible6 import gen
    from crucible6.env import ladder
    cfg = pilot_cfg(family, level)
    try:
        p = gen.generate(cfg, int(seed))
        s0 = gen.initial_state(cfg, p, int(seed))
    except ValueError as e:
        return None, None, f"generation_error: {e}"
    if not matches(family, level, cfg, p, s0):
        return None, None, "level_predicate"
    rep = gen.admit(cfg, p, s0)
    if not rep["admitted"]:
        return None, None, "admission: " + ";".join(rep["reasons"])
    opt = ladder.best_option(cfg, p, s0, 0 if level == 0 else None)
    return p, s0, {"seed_requested": int(seed), "seed_used": int(seed), "tries": 1, "rejections": [],
                   "family": family, "level": level, "best_option": opt}


def build_pool(family: str, level, candidates, n: int, workers: int = 8, cache_dir=None, log=print):
    """WorldPool of the first n candidate seeds (in order) whose world matches the level and is admitted. L1i: the
    selection is crucible6.gen.m3levels.build_pool (WS-CD), wrapped in a cached WorldPool."""
    from crucible6.env.pool import WorldPool, generator_source_hash
    cfg = pilot_cfg(family, level)
    if is_l1i(level):
        return _build_l1i(cfg, candidates, n, workers, cache_dir, log, norm_level(level))
    cands = [int(s) for s in candidates]
    key = None
    if cache_dir is not None:
        h = hashlib.sha256()
        h.update(cfg.to_json().encode())
        h.update(json.dumps([VERSION, family, level, cands[0], len(cands), n]).encode())
        h.update(Path(__file__).read_bytes())
        h.update(generator_source_hash().encode())
        key = "M3" + h.hexdigest()[:22]
        hit = WorldPool._load(cfg, Path(cache_dir), key)
        if hit is not None:
            log(f"m3 pool cache hit {key} ({family} L{level}, {n} worlds)")
            return hit
    got, reasons, i, chunk = [], {}, 0, max(4 * workers, 32)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        while len(got) < n and i < len(cands):
            batch = cands[i:i + chunk]
            i += len(batch)
            for res in pool.map(_select, [(family, level, s) for s in batch], chunksize=1):
                if res[0] is None:
                    r = res[2].split(":")[0]
                    reasons[r] = reasons.get(r, 0) + 1
                else:
                    got.append(res)
            log(f"{family} L{level}: {len(got)}/{n} worlds after {i} candidates {reasons}")
    if len(got) < n:
        raise RuntimeError(f"{family} L{level}: only {len(got)} of {n} worlds in {len(cands)} candidates")
    got = got[:n]
    summaries = [g[2] for g in got]
    summaries[0] = dict(summaries[0], selection={"candidates_tried": i, "rejections": reasons})
    out = WorldPool(cfg, [s["seed_requested"] for s in summaries], [g[0] for g in got], [g[1] for g in got], summaries)
    if key is not None:
        out._save(Path(cache_dir), key)
    return out


def _build_l1i(cfg, candidates, n, workers, cache_dir, log, level="L1i"):
    from crucible6.env.pool import WorldPool, generator_source_hash
    from crucible6.gen import m3levels
    cands = [int(s) for s in candidates]
    key = None
    if cache_dir is not None:
        h = hashlib.sha256()
        h.update(cfg.to_json().encode())
        h.update(json.dumps([m3levels.VERSION, level, cands[0], len(cands), n]).encode())
        h.update(Path(m3levels.__file__).read_bytes())
        h.update(generator_source_hash().encode())
        key = ("M3L1i" if level == "L1i" else "M3L1ir") + h.hexdigest()[:19]
        hit = WorldPool._load(cfg, Path(cache_dir), key)
        if hit is not None:
            log(f"m3 pool cache hit {key} (F2 {level}, {n} worlds)")
            return hit
    res = m3levels.build_pool(cands, n, cfg=cfg, log=log, workers=workers, level=level)
    summaries = [{"seed_requested": int(s), "seed_used": int(s), "tries": 1, "rejections": [], "family":
                  "F2_assay_novice", "level": level, "l1i": info.get("l1i")} for s, info in zip(res["seeds"], res["infos"])]
    summaries[0]["selection"] = {"candidates_tried": res["tried"], "rejections": res["rejections"]}
    out = WorldPool(cfg, list(res["seeds"]), [w[0] for w in res["worlds"]], [w[1] for w in res["worlds"]], summaries)
    if key is not None:
        out._save(Path(cache_dir), key)
    return out


# ------------------------------------------------------------------ evaluator-side meanings (secondary metrics)
def fuel_species(cfg, p, s0) -> int:
    """F2 meaning (world level): the single needed species of the best option (-1 if none)."""
    from crucible6.env import ladder
    o = ladder.best_option(cfg, p, s0, None)
    return int(o["species"][0]) if o is not None and o["needed"] == 1 else -1


def fuel_direction(cfg, p, state, fuel: int, listener: int = 1) -> tuple[int, int]:
    """F1 meaning (per tick): sign of (dy, dx) from the listener to the nearest cell holding the fuel species, in the
    world frame (0 = none / same row or column); (2, 2) if no fuel cell exists."""
    if fuel < 0:
        return (2, 2)
    cells = np.argwhere(np.asarray(state["cell_matter"])[:, :, fuel] > 0)
    if cells.size == 0:
        return (2, 2)
    y, x = (int(v) for v in np.asarray(state["agent_pos"])[listener])
    d = np.abs(cells - [y, x]).max(1)
    cy, cx = cells[int(np.argmin(d))]
    return (int(np.sign(cy - y)), int(np.sign(cx - x)))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["records", "pools"])
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--levels", type=int, nargs="+", default=[0])
    ap.add_argument("--n-train", type=int, default=256)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="/workspace/crucible6-runs/m3-pilots/pools")
    a = ap.parse_args()
    for f in a.families:
        for L in a.levels:
            if a.cmd == "records":
                print(json.dumps(cfg_record(f, L), sort_keys=True))
            else:
                os.makedirs(a.cache, exist_ok=True)
                tr = build_pool(f, L, train_seeds(f, L, 40 * a.n_train), a.n_train, a.workers, a.cache)
                va = build_pool(f, L, validation_seeds(f, L, 40 * a.n_val), a.n_val, a.workers, a.cache)
                print(json.dumps({"family": f, "level": L, "train": len(tr), "val": len(va),
                                  "sel_train": tr.summaries[0].get("selection"),
                                  "sel_val": va.summaries[0].get("selection")}), flush=True)
    sys.exit(0)
