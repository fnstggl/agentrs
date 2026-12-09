"""Discovery world families (WS-FAM; DISCOVERY_DIRECTIVE Part III 13-14). EVALUATOR / GENERATOR SIDE ONLY.

    from crucible6.gen import disc
    disc.list_families()                              # catalogue (evaluator-side; never shown to a learner)
    w = disc.generate("A-thermal", seed, split="train")
    w.cfg, w.params, w.state0                         # what the simulator receives (params hold hidden laws)
    w.record                                          # hidden mechanism record (evaluator-side ground truth)
    pool, records = disc.build_pool("A-mixed", n=64, split="train")   # env.pool.WorldPool + records
    disc.dev_seeds("A-thermal", 16, "val")

Learners receive only env.observe of states (with env.public.public_params) and their declared signal. They never
receive a family name, mechanism type, record, plan, detector output or success criterion. Records and pools'
records are kept in evaluator-side files (``save_records``), apart from anything a learner process opens.

Splits: "train", "val", "test-same" (mechanism region A, the training region) and "test-novel" (region B: mechanisms
whose structural signature hashes to the other half under the development salt id ``common.PUBLIC_SALT_ID``).
Sealed variants (evaluator-held salts and seeds) are made later with the lead; nothing here reads a sealed path.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path

from . import common, family_a
from .common import SPLITS, DiscWorld, dev_seeds, disc_config

FAMILY_LETTERS = {"A": "elementary causality", "B": "multivariable mechanisms", "C": "sequential mechanisms",
                  "D": "functional artifacts", "E": "compositional mechanisms", "F": "endogenous opportunities"}


def _registry() -> dict:
    reg = {}
    for f in family_a.FAMILIES_A:
        reg[f] = {"letter": "A", "status": "built", "profile": "v1",
                  "mtypes": list(family_a.MTYPES) if f == "A-mixed" else [f.split("-", 1)[1]],
                  "generator": "crucible6.gen.disc.family_a"}
    try:
        from . import family_a2
        for f in family_a2.FAMILIES_A2:
            reg[f] = {"letter": "A", "version": "A2", "status": "built", "profile": "v1",
                      "mtypes": list(family_a2.MTYPES) if f == "A2-mixed" else [f.split("-", 1)[1]],
                      "generator": "crucible6.gen.disc.family_a2"}
    except ImportError:
        pass
    try:
        from . import family_c
        for f in family_c.FAMILIES_C:
            reg[f] = {"letter": "C", "status": "built", "profile": "v1", "mtypes": [f.split("-", 1)[1]],
                      "generator": "crucible6.gen.disc.family_c"}
        reg["C-L2"] = {"letter": "C", "status": "reference (gen.l2, M4-thermal-L2 interface)", "profile": "m4",
                       "mtypes": ["L2"], "generator": "crucible6.gen.l2"}
    except ImportError:
        pass
    try:
        from . import family_b
        for f in family_b.FAMILIES_B:
            reg[f] = {"letter": "B", "status": "built", "profile": "v1", "mtypes": [f.split("-", 1)[1]],
                      "generator": "crucible6.gen.disc.family_b"}
    except ImportError:
        pass
    try:
        from . import family_d
        for f in family_d.FAMILIES_D:
            t = f.split("-", 1)[1]
            reg[f] = {"letter": "D", "status": "built", "profile": family_d.PROFILE[t], "mtypes": [t],
                      "generator": "crucible6.gen.disc.family_d"}
    except ImportError:
        pass
    try:
        from . import family_e
        for f in family_e.FAMILIES_E_ALL:
            t, v = family_e.parse(f)
            reg[f] = {"letter": "E", "status": "built", "profile": "v1", "mtypes": [t],
                      "variant": v or "composite", "generator": "crucible6.gen.disc.family_e"}
    except ImportError:
        pass
    try:
        from . import family_f
        for f in family_f.FAMILIES_F:
            t = f.split("-", 1)[1]
            reg[f] = {"letter": "F", "status": "built", "profile": family_f.PROFILE[t], "mtypes": [t],
                      "generator": "crucible6.gen.disc.family_f"}
    except ImportError:
        pass
    for letter in "EF":
        if not any(v["letter"] == letter for v in reg.values()):
            reg[f"{letter}-design"] = {"letter": letter, "status": "design only (docs/LEARNABILITY.md)",
                                       "profile": None, "mtypes": [], "generator": None}
    return reg


def list_families() -> list[dict]:
    """Evaluator-side catalogue: [{"name", "letter", "letter_name", "status", "profile", "mtypes", "generator"}]."""
    return [{"name": k, "letter_name": FAMILY_LETTERS[v["letter"]], **v} for k, v in _registry().items()]


def family_config(family: str):
    reg = _registry()
    if family not in reg or reg[family]["profile"] is None:
        raise ValueError(f"unknown or unbuilt family {family!r}")
    if reg[family]["profile"] == "m4":
        from ..l2 import family_config_l2
        return family_config_l2("M4-thermal-L2")
    return disc_config(reg[family]["profile"])


def generate(family: str, seed: int, split: str = "train", max_tries: int | None = None) -> DiscWorld:
    """The admitted world of a family for a requested seed and split (deterministic seed walk)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; known {SPLITS}")
    reg = _registry()
    if family not in reg or reg[family]["status"] != "built":
        raise ValueError(f"family {family!r} is not a built generator family")
    cfg = family_config(family)
    kw = {} if max_tries is None else {"max_tries": max_tries}
    letter = reg[family]["letter"]
    if letter == "A" and family.startswith("A2-"):
        from . import family_a2
        return family_a2.generate(cfg, family, seed, split, **kw)
    if letter == "A":
        return family_a.generate(cfg, family, seed, split, **kw)
    if letter == "C":
        from . import family_c
        return family_c.generate(cfg, family, seed, split, **kw)
    if letter == "B":
        from . import family_b
        return family_b.generate(cfg, family, seed, split, **kw)
    if letter == "D":
        from . import family_d
        return family_d.generate(cfg, family, seed, split, **kw)
    if letter == "E":
        from . import family_e
        return family_e.generate(cfg, family, seed, split, **kw)
    if letter == "F":
        from . import family_f
        return family_f.generate(cfg, family, seed, split, **kw)
    raise ValueError(family)


def _gen_job(args):
    family, seed, split = args
    w = generate(family, seed, split)
    return w


def build_pool(family: str, n: int, split: str = "train", workers: int = 1, start: int = 0, seeds=None):
    """(env.pool.WorldPool, records): n admitted worlds of the family for the split's development seeds (or the given
    seeds), in seed order. The pool is what VecEnv serves; the records stay evaluator-side."""
    from ...env.pool import WorldPool
    seeds = list(seeds) if seeds is not None else dev_seeds(family, n, split, start=start)
    jobs = [(family, int(s), split) for s in seeds]
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as p:
            worlds = p.map(_gen_job, jobs, chunksize=1)
    else:
        worlds = [_gen_job(j) for j in jobs]
    cfg = worlds[0].cfg
    # pool summaries travel with the pool (environment side): seeds and walk counts only, never the family name,
    # mechanism type or anything else from the record
    summaries = [{"seed_requested": w.seed_requested, "seed_used": w.seed_used, "tries": int(w.summary["tries"])}
                 for w in worlds]
    pool = WorldPool(cfg, [w.seed_requested for w in worlds], [w.params for w in worlds],
                     [w.state0 for w in worlds], summaries)
    return pool, [w.record for w in worlds]


def save_records(path, records: list) -> None:
    """Evaluator-side JSON of mechanism records (keep outside any learner-readable directory)."""
    Path(path).write_text(json.dumps(records, indent=1, sort_keys=True, default=common._jsonable))


__all__ = ["list_families", "family_config", "generate", "build_pool", "dev_seeds", "save_records", "DiscWorld",
           "SPLITS", "disc_config"]
