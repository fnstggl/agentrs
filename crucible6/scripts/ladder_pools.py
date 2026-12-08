#!/usr/bin/env python
"""Build (and cache) the learnability-ladder pools: per level a training pool and a pilot VALIDATION pool (never a
sealed set). Level 3 reuses the L1 pools (L1 training seeds, L1 pilot validation set).

    python crucible6/scripts/ladder_pools.py [--levels 0 1 2] [--n-train 256] [--n-val 64] [--workers 12]
"""
from __future__ import annotations

import argparse
import json

import l1_common as C

from crucible6.env import ladder
from crucible6.env.pool import WorldPool

CACHE = "/workspace/crucible6-runs/pools"


def pools(level: int, n_train: int = 256, n_val: int = 64, workers: int = 12, log=print, validation: bool = True,
          cache_dir=CACHE):
    """(training pool, pilot validation pool or None). Registered (--train-only) runs pass validation=False."""
    cfg = ladder.level_cfg(level)
    if level == 3:
        return (WorldPool.build(cfg, C.train_seeds(), workers=workers, cache_dir=cache_dir, log=log),
                WorldPool.build(cfg, C.eval_seeds(pilot=True), workers=workers, cache_dir=cache_dir, log=log)
                if validation else None)
    tr = WorldPool.build_selected(cfg, ladder.train_seeds(level, 20 * n_train), n_train, level, workers, cache_dir,
                                  log)
    va = (WorldPool.build_selected(cfg, ladder.validation_seeds(level, 20 * n_val), n_val, level, workers, cache_dir,
                                   log) if validation else None)
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--n-train", type=int, default=256)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    for L in a.levels:
        tr, va = pools(L, a.n_train, a.n_val, a.workers)
        sel = {k: v.summaries[0].get("selection") for k, v in (("train", tr), ("val", va))}
        print(json.dumps({"level": L, "train": len(tr), "val": len(va), "selection": sel}), flush=True)


if __name__ == "__main__":
    main()
