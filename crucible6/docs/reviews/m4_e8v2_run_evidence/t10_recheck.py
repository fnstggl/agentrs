"""R2 review of the E8/v2 evidence run: independent recomputation of T10(a,b) with R2's own semantic oracles.

T10 theorems are not written to the raw output, so they are regenerated exactly as proc_e8 draws them (same
builders, same Draws: per T1 seed s, Draws(hash4(s, PH_WALK, 6, 0), PH_WALK): 40 walks, then 30 hyp_theorem
attempts; F0: Draws(F0 seed, PH_WALK), 400 walks, then 300 attempts). Each theorem is kernel-verified and judged by
R2's evaluators (FG: fg_audit.FGSem over the model of gen.foundation_text(seed_used), whose text must equal the raw
foundation; F0: f0_semantics, 729 models, parse counting). Counts are compared with the evidence record.
PYTHONPATH must point at the run's commit.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m4_formal_evidence"))

from crucible6.formal import e8cases, f0, gen, kernel  # noqa: E402
from crucible6.formal.kernel import Foundation  # noqa: E402
from crucible6.formal.rand import PH_WALK, STREAM_FORMAL, Draws, hash4  # noqa: E402
from crucible6.formal.registry import RegistryView  # noqa: E402


def judge(fd, d, n_walks, n_hyp, valid):
    """valid(stmt, ehyps) -> bool (R2 oracle). Returns counters."""
    E = RegistryView(fd.hash, ())
    c = {"walks": 0, "walk_fail": 0, "hyp": 0, "hyp_meaningful": 0, "hyp_fail": 0, "hyp_no_citation": 0}
    for _w in range(n_walks):
        t = e8cases.walk_theorem(fd, (), (), d)
        if t is None:
            continue
        c["walks"] += 1
        if not (kernel.verify(fd, E, t).accepted and valid(t.stmt, ())):
            c["walk_fail"] += 1
    for _k in range(n_hyp):
        t = e8cases.hyp_theorem(fd, d)
        if t is None:
            continue
        c["hyp"] += 1
        if not any(x.startswith("h.") for x in t.proof):
            c["hyp_no_citation"] += 1
        if not (kernel.verify(fd, E, t).accepted and valid(t.stmt, t.ehyps)):
            c["hyp_fail"] += 1
            continue
        if not valid(t.stmt, ()):
            c["hyp_meaningful"] += 1
    return c


def fg_unit(args):
    raw, seed, seed_used = args
    import fg_audit
    text, model, _m = gen.foundation_text(seed_used)
    if text != (Path(raw) / "foundations" / f"{seed}.mm").read_bytes():
        return seed, {"error": "foundation text differs"}
    fd = Foundation(text)
    S = fg_audit.FGSem(SimpleNamespace(foundation=fd, model=model))

    def valid(stmt, ehyps):
        ok, _w = S.locally_valid(list(ehyps), stmt)
        return bool(ok)
    d = Draws(hash4(seed, PH_WALK, STREAM_FORMAL, 0), PH_WALK)
    return seed, judge(fd, d, 40, 30, valid)


def f0_unit(f0_seed):
    import f0_semantics as S
    MS = S.models()

    def valid(stmt, ehyps):
        if any(len(S.parse_all(s)) != 1 for s in (stmt,) + tuple(ehyps)):
            return False
        return S.locally_valid(list(ehyps), stmt, MS)[0]
    return "F0", judge(f0.load_f0(), Draws(f0_seed, PH_WALK), 400, 300, valid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.loads((Path(a.raw) / "result.json").read_text())
    used = res["seeds"]["foundations"]
    f0_seed = res["seeds"]["F0"]
    jobs = [(a.raw, int(k.split(":")[1]), v["seed_used"]) for k, v in used.items() if k.startswith("T1:")]
    out = {}
    with mp.Pool(a.procs) as pool:
        f0r = pool.apply_async(f0_unit, (f0_seed,))
        for seed, c in pool.imap_unordered(fg_unit, jobs):
            out[seed] = c
        out["F0"] = f0r.get()[1]
    fg = [c for k, c in out.items() if k != "F0"]
    tot = {k: sum(c.get(k, 0) for c in fg) for k in ("walks", "walk_fail", "hyp", "hyp_meaningful", "hyp_fail",
                                                     "hyp_no_citation")}
    rec = {c["id"]: c for c in res["criteria"]}["E8.T10"]["value"]
    cmp = {"fg_theorems": (tot["walks"], rec["coverage"]["fg_theorems"]),
           "fg_meaningful_conditional": (tot["hyp_meaningful"], rec["coverage"]["fg_meaningful_conditional"]),
           "fg_hyp_theorems": (tot["hyp"], rec["hyp_theorems"]["fg"]),
           "f0_theorems": (out["F0"]["walks"], rec["coverage"]["f0_theorems"]),
           "f0_meaningful_conditional": (out["F0"]["hyp_meaningful"], rec["coverage"]["f0_meaningful_conditional"]),
           "f0_hyp_theorems": (out["F0"]["hyp"], rec["hyp_theorems"]["f0"])}
    summary = {"fg_totals": tot, "f0": out["F0"], "r2_vs_record": cmp,
               "all_equal": all(x == y for x, y in cmp.values()),
               "errors": {k: c for k, c in out.items() if "error" in c}}
    with open(a.out, "w") as fh:
        json.dump({"summary": summary, "per_unit": {str(k): v for k, v in out.items()}}, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
