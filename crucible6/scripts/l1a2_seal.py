#!/usr/bin/env python
"""L1-A2 evaluator-role sealing: mint THE fresh sealed evaluation set once and print only its public commitment.

    CUDA_VISIBLE_DEVICES="" taskset -c <cores> python crucible6/scripts/l1a2_seal.py

Run it ONLY after the lead has registered L1-A2 and after every L1-A training process has exited, from a fresh shell
that holds no *SALT* environment variable (the script refuses otherwise). It
  1. creates /root/.crucible6_sealed/l1a2/ (0700; refuses if it already holds a sealed set: never re-minted),
  2. mints a NEW salt (secrets.token_hex(32); never L1-A's, never in an environment variable),
  3. derives the 256 sealed world seeds (crucible6.evalx.l1a2_sealed.derive_seeds), generates and admits the worlds
     with no pool cache, checks disjointness (requested and walked seeds) from the 512 training seeds, the pilot
     validation and public-default sets and every pool manifest in the shared cache (read-only; counts only),
  4. writes salt, pool.npz, pool.json and receipt.json there with mode 0600,
  5. prints the public receipt: the seed-list sha256 commitment (to be recorded in the registry before scoring),
     the pool content hash and counts. No seed and no salt is ever printed or written outside that directory.
Isolation is procedural until the separate-uid evaluator (design D6-13) exists: every process here runs as root.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def shared_cache_seeds(cache_dir) -> tuple[set, int]:
    seeds, n = set(), 0
    d = Path(cache_dir)
    if d.is_dir():
        for f in sorted(d.glob("pool-*.json")):
            m = json.loads(f.read_text())
            seeds |= {int(s) for s in m.get("seeds_requested", [])} | {int(s) for s in m.get("seeds_used", [])}
            n += 1
    return seeds, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed-dir", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shared-cache", default="/workspace/crucible6-runs/pools", help="scanned read-only")
    ap.add_argument("--allow-concurrent-training", action="store_true",
                    help="NOT for the registered set (recorded in the receipt)")
    ap.add_argument("--test-small", type=int, default=0,
                    help="tests only: N worlds of a 12x12 config into --sealed-dir (never the registered set)")
    a = ap.parse_args()

    from crucible6.config import WorldConfig
    from crucible6.evalx import l1a2 as P, l1a2_sealed as S
    from crucible6.evalx.l1a2_scoring import code_commit
    import l1_common as C

    if a.test_small:
        if not a.sealed_dir or Path(a.sealed_dir).resolve() == Path(P.SEALED_DIR).resolve():
            raise SystemExit("--test-small needs an explicit --sealed-dir other than the registered one")
        cfg, n = WorldConfig(height=12, width=12, n_agents=2, n_sources=3), a.test_small
    else:
        cfg, n = P.CFG, P.N_SEALED_WORLDS
    sealed_dir = a.sealed_dir or P.SEALED_DIR
    tr0, trn = P.TRAIN_SEED_RULE
    exclude = {"l1a_training_seeds": range(tr0, tr0 + trn),
               "pilot_validation_seeds": C.eval_seeds(pilot=True),
               "public_default_salt_seeds": C.eval_seeds(salt="public-default-v1")}
    cached, nfiles = shared_cache_seeds(a.shared_cache) if a.shared_cache else (set(), 0)
    exclude[f"shared_pool_cache_{nfiles}_manifests"] = cached
    try:
        receipt = S.mint(sealed_dir, cfg, n, workers=a.workers, exclude=exclude, code_commit=code_commit(),
                         allow_concurrent_training=a.allow_concurrent_training, log=log)
    except S.SealError as e:
        raise SystemExit(f"SEALING REFUSED: {e}")
    if a.test_small:
        receipt["TEST"] = "test set of a 12x12 config; never the registered L1-A2 sealed set"
    receipt["permissions"] = S.permissions_report(sealed_dir)
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
