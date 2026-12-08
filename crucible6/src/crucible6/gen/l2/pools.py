"""L2 pools: admitted L2 worlds per requested seed (deterministic seed walk), with each world's target and shuffle
programs, and a development CLI that measures admission rates and seconds per admitted world.

    pool, records = build_pool(cfg, seeds, workers=8)      # records: targets, programs, reports, seconds
    python -m crucible6.gen.l2.pools --family M4-thermal-L2 --n-train 64 --n-val 16 --workers 8 --out DIR

Development seeds only here (never sealed). Full pools are built at registration.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np


def dev_seeds_l2(name: str, n: int, tag: str = "l2-dev/v1") -> list[int]:
    """Development seeds of an L2 family (families4.dev_seeds under the L2 family's name and ``tag``)."""
    from ..families4 import dev_seeds
    return dev_seeds(name, n, tag)


def _build_one(args):
    """(params, state0, summary, programs) of the admitted L2 world for one requested seed. args = (cfg_json, seed)
    or (cfg_json, seed, development, salt_files[, max_tries[, held_out, require_shuffle]]): salt_files are evaluator
    salt stores (mechsplit.load_salts) loaded in the worker, which is a fresh spawned process; held_out is a list of
    MechSplit field dicts (D6-78)."""
    from .family import MAX_TRIES
    cfg_json, seed = args[0], args[1]
    development = bool(args[2]) if len(args) > 2 else False
    max_tries = int(args[4]) if len(args) > 4 else MAX_TRIES
    held_out = args[5] if len(args) > 5 else None
    require_shuffle = bool(args[6]) if len(args) > 6 else True
    for f in (args[3] if len(args) > 3 else ()):
        from .. import mechsplit
        mechsplit.load_salts(f)
    from ...config import WorldConfig
    from .family import generate_admitted_l2
    cfg = WorldConfig.from_json(cfg_json)
    t0 = time.process_time()
    w0 = time.time()
    params, state0, rep, used = generate_admitted_l2(cfg, int(seed), max_tries=max_tries, development=development,
                                                     held_out=held_out, require_shuffle=require_shuffle)
    programs = rep.pop("shuffle_programs")
    summary = {"seed_requested": int(seed), "seed_used": int(used), "tries": int(rep["tries"]),
               "rejection_counts": rep["rejection_counts"], "target": int(rep["l2"]["target"]),
               "l2": rep["l2"], "shuffle": rep["shuffle"], "identifiability": rep["base"]["identifiability"],
               "gen_admit_reasons": rep["base"]["gen_admit_reasons"],
               "nondegenerate_l2_reading": rep["base"]["nondegenerate_l2_reading"],
               "cpu_seconds": time.process_time() - t0, "wall_seconds": time.time() - w0}
    return params, state0, summary, programs


def build_pool(cfg, seeds, workers: int = 8, log=None, development: bool = False, salt_files=()):
    """(WorldPool, records) of admitted L2 worlds, one per requested seed (pool order). records = {"targets",
    "programs" (per world: SHUFFLE_K int32[L] arrays), "summaries"}. salt_files: evaluator salt stores the workers
    load (sealed MechSplit salts). For a resumable registration-time build see scripts/l2_pools.py."""
    from ...env.pool import WorldPool
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("world seeds in a pool must be distinct")
    jobs = [(cfg.to_json(), s, development, tuple(str(f) for f in salt_files)) for s in seeds]
    out = []
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as p:
            for i, o in enumerate(p.imap(_build_one, jobs, chunksize=1)):
                out.append(o)
                if log:
                    log(f"{i + 1}/{len(jobs)} seed {o[2]['seed_requested']} -> {o[2]['seed_used']} "
                        f"tries {o[2]['tries']} {o[2]['cpu_seconds']:.1f}s")
    else:
        out = [_build_one(j) for j in jobs]
    pool = WorldPool(cfg, seeds, [o[0] for o in out], [o[1] for o in out], [o[2] for o in out])
    rec = {"targets": [o[2]["target"] for o in out], "programs": [o[3] for o in out],
           "summaries": [o[2] for o in out]}
    return pool, rec


def save(d: Path, name: str, pool, rec) -> dict:
    """Evaluator-side development outputs: <name>.npz (params, states, shuffle programs) and <name>.json (manifest:
    config, seeds, counts, timings, source hashes; no program or species identity)."""
    from ...env.pool import generator_source_hash
    from . import l2_source_hash
    from .family import config_summary
    d.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for i, (p, s) in enumerate(zip(pool.params, pool.states)):
        arrays.update({f"p{i}/{k}": v for k, v in p.items()})
        arrays.update({f"s{i}/{k}": v for k, v in s.items()})
        for j, a in enumerate(rec["programs"][i]):
            arrays[f"alt{i}/{j}"] = np.asarray(a, np.int32)
    np.savez_compressed(d / f"{name}.npz", **arrays)
    man = {"cfg": json.loads(pool.cfg.to_json()), "seeds_requested": [int(s) for s in pool.seeds],
           "seeds_used": pool.seeds_used, "targets": rec["targets"], "summaries": rec["summaries"],
           "design": config_summary(pool.cfg), "generator_source_hash": generator_source_hash(),
           "l2_source_hash": l2_source_hash()}
    (d / f"{name}.json").write_text(json.dumps(man, indent=1, default=int))
    return man


def load(d: Path, name: str, cfg):
    """(WorldPool, records) saved by ``save``."""
    from ... import schema
    from ...env.pool import WorldPool
    man = json.loads((Path(d) / f"{name}.json").read_text())
    z = np.load(Path(d) / f"{name}.npz")
    n = len(man["seeds_requested"])
    params, states, progs = [], [], []
    for i in range(n):
        p = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"p{i}/")}
        s = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"s{i}/")}
        R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
        params.append({nm: p[nm] for nm, _, _ in schema.param_fields(cfg, R, S)})
        states.append({nm: s[nm] for nm, _, _ in schema.state_fields(cfg)})
        alts = sorted((int(k.split("/")[1]), z[k]) for k in z.files if k.startswith(f"alt{i}/"))
        progs.append([a for _, a in alts])
    pool = WorldPool(cfg, man["seeds_requested"], params, states, man["summaries"])
    return pool, {"targets": man["targets"], "programs": progs, "summaries": man["summaries"]}


def _main():
    import argparse
    from .family import family_config_l2
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="M4-thermal-L2")
    ap.add_argument("--n-train", type=int, default=64)
    ap.add_argument("--n-val", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="l2-dev/v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--development", action="store_true", help="allow unvalidated L2 families (development only)")
    a = ap.parse_args()
    cfg = family_config_l2(a.family, development=a.development)
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    seeds = dev_seeds_l2(a.family, a.n_train + a.n_val, a.tag)
    res = {}
    for split, ss in (("train", seeds[:a.n_train]), ("val", seeds[a.n_train:])):
        if not ss:
            continue
        w0, c0 = time.time(), os.times()
        pool, rec = build_pool(cfg, ss, a.workers, log=lambda m: print(f"[{split}] {m}", flush=True),
                               development=a.development)
        c1 = os.times()
        man = save(d, f"{a.family}-{split}", pool, rec)
        tries = sum(s["tries"] for s in man["summaries"])
        cpu = sum(s["cpu_seconds"] for s in man["summaries"])
        res[split] = {"worlds": len(ss), "seeds_tried": tries, "admission_rate": len(ss) / tries,
                      "cpu_seconds_per_admitted_world": cpu / len(ss), "wall_seconds": time.time() - w0,
                      "children_cpu_seconds": (c1.children_user + c1.children_system) -
                                              (c0.children_user + c0.children_system)}
        print(json.dumps({split: res[split]}), flush=True)
    (d / f"{a.family}-summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    _main()
