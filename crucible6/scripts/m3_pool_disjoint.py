#!/usr/bin/env python
"""Check that two recorded M3 pools share no seed and no world-content hash, and record the check in
docs/status/EL_M3_pools.json under "disjointness".

    m3_pool_disjoint.py --family F2_assay_novice --level L1i-r --a train/1024 --b validation/128

World-content hash: sha256 over the world's params and initial state (every field, in sorted name order, with dtype
and shape), i.e. two worlds hash equal iff they are the same world whatever their seeds."""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m3_families as MF  # noqa: E402
import m3_pilot as MP  # noqa: E402


def world_hash(p, s) -> str:
    h = hashlib.sha256()
    for tag, tree in (("p", p), ("s", s)):
        for k in sorted(tree):
            a = np.ascontiguousarray(np.asarray(tree[k]))
            h.update(f"{tag}/{k}/{a.dtype.str}/{a.shape}".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="F2_assay_novice")
    ap.add_argument("--level", required=True)
    ap.add_argument("--a", required=True, help="role/n, e.g. train/1024")
    ap.add_argument("--b", required=True, help="role/n, e.g. validation/128")
    a = ap.parse_args()
    lev = MF.norm_level(a.level)
    pools = {}
    for spec in (a.a, a.b):
        role, n = spec.split("/")
        pool = MP.recorded_pool(a.family, lev, role, int(n))
        if pool is None:
            raise SystemExit(f"recorded pool {a.family}/{lev}/{spec} not found")
        pools[spec] = pool
    pa, pb = pools[a.a], pools[a.b]
    seeds_shared = sorted(set(int(s) for s in pa.seeds) & set(int(s) for s in pb.seeds))
    ha = {world_hash(p, s) for p, s in zip(pa.params, pa.states)}
    hb = {world_hash(p, s) for p, s in zip(pb.params, pb.states)}
    content_shared = sorted(ha & hb)
    rec = {"pools": [f"{a.family}/L{lev}/{a.a}", f"{a.family}/L{lev}/{a.b}"],
           "n": [len(pa), len(pb)], "distinct_world_hashes": [len(ha), len(hb)],
           "seeds_shared": len(seeds_shared), "world_content_hashes_shared": len(content_shared),
           "passed": not seeds_shared and not content_shared,
           "world_hash_rule": "sha256 over params + initial state, every field in sorted name order with dtype and shape",
           "checked_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    p = HERE.parent / "docs/status/EL_M3_pools.json"
    recs = json.loads(p.read_text())
    recs.setdefault("disjointness", {})[f"{a.family}/L{lev}/{a.a}|{a.b}"] = rec
    p.write_text(json.dumps(recs, indent=1, sort_keys=True))
    print(json.dumps(rec))
    if not rec["passed"]:
        raise SystemExit("DISJOINTNESS CHECK FAILED")


if __name__ == "__main__":
    main()
