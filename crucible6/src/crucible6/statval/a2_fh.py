"""WS-STAT round 3, item from WS-REV's round-2 review (REV_C6SCI3_A2, nice to have; the lead's item 2): the per-type
fresh-seed confirmation FWER measured under the least-favourable frozen structure, replacing REV's analytic bound
(<= 1.5-2.3% per arm; about 13% across 6 arms). EVALUATOR-SIDE, DEVELOPMENT DATA.

Structure (FH-A_k4_E4 of round 2: the frozen control learner-like with seed heterogeneity kappa_f 4, E 4, and the
candidate at the boundary ON the frozen control, every other control far inside the alternative):
* per arm and type, K = 4 claim checkpoints share the worlds and every control table, the frozen table included
  (Phase 3 computes the initial-weights table once and reuses it at every checkpoint, draft 1.4.1); the candidate is
  redrawn per checkpoint (independent: conservative for the union of claims);
* the confirmation is a fresh draw of everything (fresh seeds, fresh worlds, fresh frozen control), as D6-106 rules;
* each evaluation applies the FULL DISC_D3 v3 rule (round 2's harness, verdict-preserving short cut) and records the
  frozen control's least-favourable reading (``frozen:lfc``) as well.
Two claim definitions are reported: the full-rule VERIFIED (what Phase 3 applies) and the frozen-LFC pass (REV's bound
uses this per-claim rate).

    python -m crucible6.statval.a2_fh run --out DIR --bank-dir DIR --v3-sha SHA [--families N] [--types ...]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from pathlib import Path

import numpy as np

FH_CELL = "FH-A_k4_E4"
K = 4
BLOCK = 50


def run(out: Path, bank_dir: Path, v3_sha: str, families: int = 1000, types=None, log=print, S: int | None = None,
        label: str = "crucible6/statval/p3/v1/fh-family") -> int:
    """S: the seed count (default: the cell's, 5); label: the RNG label prefix (round 5 passes its own)."""
    from ..discovery import levels as LV
    from . import a2_eval as AE
    from . import models as M
    dproto, dsha = AE.disc_d3_v3(v3_sha)
    proto = dict(LV.VERIFIER)
    done = 0
    for t in types or AE.TYPES:
        b = AE.A2Bank(bank_dir / f"bank_{t}.npz")
        cell = dataclasses.replace(AE.cell_by_name(t, FH_CELL), rule="full")     # the full rule on the FH draw
        if S is not None and S != cell.S:
            cell = dataclasses.replace(cell, S=S, name=f"{FH_CELL}-S{S}")
        sol, q, qv = AE.solution(out, b, cell)
        for blk in range(math.ceil(families / BLOCK)):
            dest = out / "fh_family" / t / f"block_{blk:02d}.npz"
            if dest.exists():
                continue
            t0, c0 = time.time(), time.process_time()
            rows = []
            for f in range(blk * BLOCK, min((blk + 1) * BLOCK, families)):
                rng = M.rng_for(f"{label}/{t}/{f}")
                d0 = AE.draw_a2(b, cell, sol["x"], rng, q, qv)
                for c in range(K + 1):                              # c = K: the fresh confirmation draw
                    if c == 0:
                        d = d0
                    elif c < K:
                        with AE._fixed_worlds(d0["idx"], d0["idv"]):
                            d = AE.draw_a2(b, cell, sol["x"], rng, q, qv)     # candidate redrawn; controls copied
                        for k in ("random", "frozen", "wait_only", "random_novel", "frozen_novel", "wait_novel",
                                  "random_nuis", "frozen_nuis", "wait_nuis"):
                            d["tables"][k] = d0["tables"][k]
                        d["lab"] = d0["lab"]
                    else:
                        d = AE.draw_a2(b, cell, sol["x"], M.rng_for(f"{label}/{t}/{f}/conf"), q, qv)
                    stream = f"{AE.PREFIX}/disc/{AE.VERSION}-p3fh-{t}-{f}-{c}/cand"
                    rec = AE.evaluate_one(b, cell, sol["x"], None, stream, proto, dproto, False, draw=d)
                    rec.update({"family": f, "checkpoint": c})
                    rows.append(rec)
            keys = sorted({k for r in rows for k in r})
            meta = {"type": t, "cell": cell.spec(), "x": sol["x"], "solution": sol, "scope": AE.scope(dsha, cell),
                    "cpu_s": time.process_time() - c0, "wall_s": time.time() - t0,
                    "code_commit": os.environ.get("STATVAL_CODE_COMMIT", "unrecorded"),
                    "affinity": sorted(os.sched_getaffinity(0))}
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, meta=np.asarray(json.dumps(meta, default=str)),
                                    **{k: np.asarray([r.get(k, np.nan) for r in rows], np.float64) for k in keys})
            os.replace(tmp, dest)
            done += 1
            log(f"[p3fh {t} block {blk}] x={sol['x']:.4f} cpu {meta['cpu_s']:.0f}s")
    return done


def load(out: Path, types) -> dict:
    rows = {}
    for t in types:
        fs = sorted((out / "fh_family" / t).glob("block_*.npz"))
        if fs:
            z = [np.load(x) for x in fs]
            rows[t] = {k: np.concatenate([zz[k] for zz in z]) for k in ("family", "checkpoint", "verdict",
                                                                       "frozen:lfc")}
    return rows


def outcomes(out: Path, types=None) -> dict:
    """Per arm (all types), under both claim definitions: base (any VERIFIED claim) and per-type fresh-seed
    confirmation (R9; a type's first VERIFIED checkpoint stands iff its fresh confirmation is VERIFIED); per type the
    first-VERIFIED-false rate; across 6 arms the independence upper bound (arms share blocks: positively dependent)."""
    from . import a2_eval as AE
    from .report import _rate
    types = list(types or AE.TYPES)
    rows = load(out, types)
    if len(rows) < len(types):
        return {"state": "incomplete", "types": sorted(rows)}
    nf = int(min(r["family"].max() + 1 for r in rows.values()))
    res = {"families": nf, "K": K, "cell": FH_CELL, "types": types}
    for name, claim in (("full_rule", lambda r, m: r["verdict"][m] == 2), ("frozen_lfc", lambda r, m: r["frozen:lfc"][m] == 1)):
        base, pert, first_t = [], [], {t: [] for t in types}
        per_claim = {t: [] for t in types}
        for f in range(nf):
            any_v, any_pt = False, False
            for t in types:
                r = rows[t]
                m = r["family"] == f
                cp = r["checkpoint"][m]
                v = claim(r, m)
                cl = v[np.argsort(cp)]                              # checkpoints 0..K-1, then the confirmation
                claims, conf = cl[:K], bool(cl[K])
                per_claim[t] += claims.tolist()
                fv = bool(claims.any())
                first_t[t].append(fv)
                any_v |= fv
                any_pt |= fv and conf
            base.append(any_v)
            pert.append(any_pt)
        pa = _rate(pert)
        f6 = lambda x: 1 - (1 - x) ** 6                                        # noqa: E731
        res[name] = {"per_claim": {t: _rate(per_claim[t]) for t in types},
                     "first_verified_false_per_type": {t: _rate(first_t[t]) for t in types},
                     "base_per_arm": _rate(base), "pertype_per_arm": pa,
                     "pertype_six_arms_upper": f6(pa["rate"]),
                     "pertype_six_arms_upper_ci95": [f6(pa["ci95"][0]), f6(pa["ci95"][1])]}
    return res


def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.a2_fh")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--bank-dir", required=True)
    r.add_argument("--v3-sha", required=True)
    r.add_argument("--families", type=int, default=1000)
    r.add_argument("--types", nargs="+", default=None)
    o = sub.add_parser("outcomes")
    o.add_argument("--out", required=True)
    a = ap.parse_args()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    if a.cmd == "run":
        print(run(Path(a.out), Path(a.bank_dir), a.v3_sha, a.families, a.types, log))
    else:
        print(json.dumps(outcomes(Path(a.out)), indent=1, default=str))


if __name__ == "__main__":
    main()
