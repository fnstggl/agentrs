"""Claims 2, 3 (and the REHAB-C side of claim 1): independent re-derivation of REHAB-C's C1 contrasts from the raw
per-seed result.json files (reviewer code; does not import analyze_c1 / make_report / ckit / camrehab.metrics).

Only cells with DONE.json are used; the snapshot time and the per-(task, arm) seed lists are recorded.
Per cell, last checkpoint (must be 120 learning episodes), per policy:
  nr_mean   mean over the evaluation regimes of the evaluator's per-regime norm_return (REHAB-C's definition)
  ret       mean over regimes of the raw discounted return;  succ  same for success
  nr_pool   (sum return - sum random) / (sum oracle - sum random) over regimes (pooled normalisation)
Paired contrasts over the seeds present in both cells; checks that both cells of a pair have the same sealed hash and
the same reference returns (same sealed episodes), and reports the contrast also in raw-return units divided by the
across-seed mean oracle-random gap (task-level normalisation, immune to per-seed normalisation inflation).
usage: python rederive_c1.py  -> results/cam_rehab/VERIFY-C/rederive_c1.json + printed tables
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

from vc_common import OUT_ROOT, REHABC_RESULTS, atomic_json, fmt_ci, signflip_p, t_ci  # noqa: E402

BASE = os.path.join(REHABC_RESULTS, "CAM-REHAB-C1")


def load():
    D = {}
    for f in glob.glob(os.path.join(BASE, "*", "*", "seed*", "result.json")):
        task, arm, sd = f.split(os.sep)[-4:-1]
        if not os.path.exists(os.path.join(os.path.dirname(f), "DONE.json")):
            continue
        r = json.load(open(f))
        if r.get("failed"):
            continue
        D.setdefault(task, {}).setdefault(arm, {})[int(sd[4:])] = r
    return D


def cell_metrics(r: dict) -> dict:
    ck = r["checkpoints"][-1]
    assert ck["episodes"] == (80 if r["task"] == "labworld" else 120), (r["task"], r["arm"], ck["episodes"])
    out = {}
    pols = sorted({k.split("/")[0] for k in ck["eval"]})
    for p in pols:
        ev = [v for k, v in ck["eval"].items() if k.split("/")[0] == p]
        ret = np.array([v["return"] for v in ev])
        rnd = np.array([v["ref_random_return"] for v in ev])
        orc = np.array([v["ref_oracle_return"] for v in ev])
        out[p] = {"nr_mean": float(np.mean([v["norm_return"] for v in ev])), "ret": float(ret.mean()),
                  "succ": float(np.mean([v["success"] for v in ev])),
                  "nr_pool": float((ret.sum() - rnd.sum()) / max(1e-9, orc.sum() - rnd.sum())),
                  "gap": float(orc.mean() - rnd.mean()),
                  "refs": [[v["ref_random_return"], v["ref_oracle_return"]] for v in ev],
                  "n_eps": int(sum(v["n"] for v in ev))}
    lcl = (ck.get("diag") or {}).get("lcl") or {}
    out["_alpha_end"] = lcl.get("alpha")
    out["_sealed"] = r["sealed_hash"]
    return out


def contrast(M, task, a, pa, b, pb):
    A, B = M.get(task, {}).get(a, {}), M.get(task, {}).get(b, {})
    seeds = sorted(set(A) & set(B))
    rows, bad = [], []
    for s in seeds:
        x, y = A[s].get(pa), B[s].get(pb)
        if x is None or y is None:
            continue
        if A[s]["_sealed"] != B[s]["_sealed"] or x["refs"] != y["refs"]:
            bad.append(s)
        rows.append((s, x, y))
    if not rows:
        return None
    d = {k: [x[k] - y[k] for _, x, y in rows] for k in ("nr_mean", "ret", "succ", "nr_pool")}
    gap = np.mean([x["gap"] for _, x, _ in rows])
    return {"a": f"{a}/{pa}", "b": f"{b}/{pb}", "seeds": [s for s, _, _ in rows], "pair_mismatch": bad,
            "nr_mean": t_ci(d["nr_mean"]), "nr_mean_p": signflip_p(d["nr_mean"]),
            "ret": t_ci(d["ret"]), "ret_p": signflip_p(d["ret"]), "succ": t_ci(d["succ"]),
            "nr_pool": t_ci(d["nr_pool"]),
            "ret_over_task_gap": t_ci(list(np.array(d["ret"]) / gap)),
            "identical_seeds": int(sum(1 for v in d["ret"] if v == 0.0)),
            "per_seed_nr_mean": dict(zip([s for s, _, _ in rows], d["nr_mean"]))}


CLAIM2 = [  # (task list, a, pa, b, pb, label)
    ("cam_live", "ordinary", "cam_live", "param_init", "cam_live learned params vs initial params (executed policy)"),
    ("cam_live", "learned", "cam_live", "param_init", "cam_live full-authority vs initial params"),
    ("retrieval", "ordinary", "cam_live", "ordinary", "kNN retrieval - cam_live (executed)"),
    ("cam_live", "learned", "retrieval", "ordinary", "cam_live full authority - kNN retrieval"),
    ("cam_live", "ordinary", "cam_frozen", "ordinary", "cam_live - cam_frozen (executed)"),
    ("cam_live", "learned", "cam_frozen", "learned", "cam_live - cam_frozen (full authority)"),
    ("rehab", "ordinary", "rehab", "param_init", "rehab vs initial params (executed)"),
    ("rehab", "learned", "rehab", "param_init", "rehab full authority vs initial params"),
    ("rehab", "ordinary", "retrieval", "ordinary", "rehab (executed) - retrieval"),
    ("rehab", "learned", "retrieval", "ordinary", "rehab (full authority) - retrieval"),
    ("rex", "ordinary", "rex", "param_init", "rex vs readouts reset (executed)"),
    ("rex", "learned", "rex", "param_init", "rex full authority vs readouts reset"),
    ("rex", "ordinary", "retrieval", "ordinary", "rex (executed) - retrieval"),
    ("rex", "learned", "retrieval", "ordinary", "rex (full authority) - retrieval"),
    ("cam_live", "learned", "cam_live", "ordinary", "authority withheld by the betting gate (cam_live) [claim 3]"),
    ("rehab", "learned", "rehab", "ordinary", "authority withheld (rehab)"),
    ("rex", "learned", "rex", "ordinary", "authority withheld (rex)"),
    ("mech", "ordinary", "mech", "param_init", "mech - mech_reset"),
    ("mech", "ordinary", "retrieval", "ordinary", "mech - retrieval"),
    ("mech_gated", "learned", "mech_gated", "param_init", "mech_gated (full authority) - mech_reset"),
    ("mech_gated", "learned", "retrieval", "ordinary", "mech_gated (full authority) - retrieval"),
    ("mech_gated", "ordinary", "retrieval", "ordinary", "mech_gated (executed) - retrieval"),
    ("mech_gated", "learned", "mech_gated", "ordinary", "authority withheld (mech_gated)"),
]


def main():
    D = load()
    M = {t: {a: {s: cell_metrics(r) for s, r in seeds.items()} for a, seeds in arms.items()} for t, arms in D.items()}
    out = {"snapshot_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "cells": {t: {a: sorted(s) for a, s in arms.items()} for t, arms in M.items()}, "contrasts": {},
           "alpha_end": {}, "policy_identity": {}}
    for t in ("markov", "recurring", "delayed"):
        for a, pa, b, pb, lab in CLAIM2:
            c = contrast(M, t, a, pa, b, pb)
            if c:
                c["label"] = lab
                out["contrasts"][f"{t}|{a}/{pa}-{b}/{pb}"] = c
        for arm in ("cam_live", "rehab", "rex", "mech_gated"):
            cells = M.get(t, {}).get(arm, {})
            if not cells:
                continue
            al = [c["_alpha_end"] for c in cells.values()]
            out["alpha_end"][f"{t}|{arm}"] = {"values": al, "n_full(=4)": sum(1 for v in al if v == 4.0),
                                             "n_zero": sum(1 for v in al if v == 0.0), "n": len(al)}
            out["policy_identity"][f"{t}|{arm}"] = {
                "ordinary==learned (ret)": sum(1 for c in cells.values() if c["ordinary"]["ret"] == c["learned"]["ret"]),
                "ordinary==param_init (ret)": sum(1 for c in cells.values()
                                                  if "param_init" in c and c["ordinary"]["ret"] == c["param_init"]["ret"]),
                "n": len(cells)}
    # markov dev-family split (REHAB-A dev families 0-4 vs families 5-19)
    for a, pa, b, pb, lab in CLAIM2[:4]:
        for name, keep in (("dev0-4", range(0, 5)), ("fresh5-19", range(5, 20))):
            Mk = {"markov": {k: {s: v for s, v in M["markov"][k].items() if s in keep} for k in (a, b)}}
            c = contrast(Mk, "markov", a, pa, b, pb)
            if c:
                c["label"] = f"{lab} [{name}]"
                out["contrasts"][f"markov[{name}]|{a}/{pa}-{b}/{pb}"] = c
    atomic_json(os.path.join(OUT_ROOT, "rederive_c1.json"), out)
    for k, c in out["contrasts"].items():
        print(f"{k:70s} nr {fmt_ci(c['nr_mean'])} p={c['nr_mean_p']:.4f} | ret {fmt_ci(c['ret'], 3)} | "
              f"ret/gap {fmt_ci(c['ret_over_task_gap'])} | nr_pool {fmt_ci(c['nr_pool'])} | mism {c['pair_mismatch']} "
              f"| ident {c['identical_seeds']}")
    print(json.dumps(out["alpha_end"]))
    print(json.dumps(out["policy_identity"]))


if __name__ == "__main__":
    main()
