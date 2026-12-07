#!/usr/bin/env python
"""Build and record M3 pilot pools: per family / level a TRAINING pool (default 1,024 worlds, the L1-C count) and a
VALIDATION pool, through m3_families.build_pool (cached under /workspace/crucible6-runs/m3-pilots/pools), and write
their hash records (docs/status/EL_M3_pools.json): config sha256, seed-list sha256, pool content sha256
(evalx.l1a2_sealed.pool_bytes), selection counts, generator source hash, m3_families.py sha256.

    python crucible6/scripts/m3_pools.py --families F2_assay_novice --levels 0 1 2 [--n-train 1024] [--n-val 128]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m3_families as MF  # noqa: E402

CACHE = "/workspace/crucible6-runs/m3-pilots/pools"
RECORDS = HERE.parent / "docs/status/EL_M3_pools.json"


def pool_record(pool, family, level, role, n_candidates) -> dict:
    from crucible6.env.pool import generator_source_hash
    from crucible6.evalx import l1a2_sealed as S
    cfg = MF.pilot_cfg(family, level)
    return {"family": family, "level": level, "role": role, "n": len(pool),
            "config_sha256": MF.cfg_record(family, level)["config_sha256"],
            "candidate_rule": f"m3_families.{'train' if role == 'train' else 'validation'}_seeds({family!r}, {level}, "
                              f"{n_candidates}); the first {len(pool)} matching the level and admitted, in order",
            "seeds_sha256": S.seed_commitment(pool.seeds), "first_seed": int(pool.seeds[0]),
            "last_seed": int(pool.seeds[-1]), "pool_sha256": S.sha256_bytes(S.pool_bytes(pool)),
            "selection": pool.summaries[0].get("selection"), "generator_source_hash": generator_source_hash(),
            "families_module_sha256": hashlib.sha256((HERE / "m3_families.py").read_bytes()).hexdigest(),
            "cfg_json_sha256": hashlib.sha256(cfg.to_json().encode()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=list(MF.FAMILIES))
    ap.add_argument("--levels", type=MF.norm_level, nargs="+", default=list(MF.LEVELS))
    ap.add_argument("--n-train", type=int, default=1024)
    ap.add_argument("--n-val", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    recs = json.loads(RECORDS.read_text()) if RECORDS.exists() else {"pools": {}}
    for f in a.families:
        for L in a.levels:
            for role, n, seeds in (("train", a.n_train, MF.train_seeds(f, L, 40 * a.n_train)),
                                   ("validation", a.n_val, MF.validation_seeds(f, L, 40 * a.n_val))):
                if n <= 0:
                    continue
                pool = MF.build_pool(f, L, seeds, n, a.workers, CACHE)
                r = pool_record(pool, f, L, role, len(seeds))
                recs["pools"][f"{f}/L{L}/{role}/{n}"] = r
                RECORDS.write_text(json.dumps(recs, indent=1, sort_keys=True))
                print(json.dumps({k: r[k] for k in ("family", "level", "role", "n", "pool_sha256", "selection")}),
                      flush=True)


if __name__ == "__main__":
    main()
