"""CAM-REHAB-C2: does the existing learner's drift across warm starts behave like a random walk, and does the
rehabilitated variant stop it? 8 warm-started runs, 4 task families cycled (family label withheld), sparse (live-like)
and informative regimes; after every run: weight snapshot, U on sealed probe states, held-out evaluation.
usage: REHABC_CPU=<cpu> python c2_randomwalk.py"""
from __future__ import annotations

import json
import os

import ckit
from ckit import CPU, RESULTS, SMOKE, atomic_json, run_cell

from rehab_c.harness_c import LearnerHandle
from rehab_c.tasks import TaskEvaluator

EXP = "CAM-REHAB-C2"
REGIMES = {"sparse": ("sparse", 24), "informative": ("markov", 30)}
N_RUNS, EVAL_EPS, PROBE = (8, 16, 48) if not SMOKE else (3, 2, 4)
ARMS = ["cam_live", "rehab"]


def rehab_governed() -> bool:
    """Ungoverned only if C1's registered equivalence check (rehab governed vs ungoverned, markov seeds 0-4) shows
    identical evaluation results and final weight digests; otherwise governed."""
    base = os.path.join(RESULTS, "CAM-REHAB-C1", "markov")
    try:
        for s in range(5):
            a = json.load(open(os.path.join(base, "rehab", f"seed{s}", "result.json")))
            b = json.load(open(os.path.join(base, "rehab_ungov", f"seed{s}", "result.json")))
            ea = [c["eval"] for c in a["checkpoints"]]
            eb = [c["eval"] for c in b["checkpoints"]]
            if json.dumps(ea, sort_keys=True) != json.dumps(eb, sort_keys=True):
                return True
            if a["checkpoints"][-1]["diag"]["weights_sha"] != b["checkpoints"][-1]["diag"]["weights_sha"]:
                return True
        return False
    except (OSError, KeyError, ValueError):
        return True


def cell(regime: str, arm: str, seed: int):
    task, n_ep = REGIMES[regime]
    if SMOKE:
        n_ep = 2

    def fn(d: str) -> dict:
        ev = TaskEvaluator(task, 9_300_000 + 1000 * list(REGIMES).index(regime) + seed, family_offset=4 * seed,
                           n_families=4)
        kw = {"seed": seed}
        gov = None
        if arm == "rehab":
            gov = rehab_governed()
            kw["rehab_cfg"] = {"governed": gov}
        h = LearnerHandle("subprocess", arm, kw, cpu=CPU)
        probes = {f: ev.prediction_queries(f, PROBE, key="probe")[0] for f in range(4)}
        out = {"exp": EXP, "regime": regime, "arm": arm, "seed": seed, "governed": gov, "runs": [],
               "env": ev.describe()}
        os.makedirs(os.path.join(d, "weights"), exist_ok=True)
        h.call("weights_npz", os.path.join(d, "weights", "run0.npz"))          # initial parameters
        for k in range(N_RUNS):
            fam = k % 4
            h.call("begin_run", {"run_id": f"run{k + 1}", "family": ev.labels[fam]})
            tr = ev.run_block(h, fam, n_ep, stream=f"train{k + 1}")
            prom = h.call("end_run", {})
            row = {"run": k + 1, "family": fam, "train_success": sum(x["success"] for x in tr) / len(tr),
                   "decisions": sum(x["steps"] for x in tr),
                   "promotion": {kk: prom.get(kk) for kk in ("promoted", "cam_promoted", "lineage_promoted",
                                                             "had_baseline", "reasons", "rolled_back")},
                   "eval": {}, "U": {}}
            for f in range(4):
                for pol in ("ordinary", "learned"):
                    row["eval"][f"{pol}/f{f}"] = ev.heldout_eval(h, f, EVAL_EPS, key="eval", policy=pol)
                preds = h.call("predict", {"queries": probes[f]})
                row["U"][f"f{f}"] = [p["U"] for p in preds]
            row["diag"] = h.call("diagnostics", {})
            h.call("weights_npz", os.path.join(d, "weights", f"run{k + 1}.npz"))
            out["runs"].append(row)
            atomic_json(os.path.join(d, "partial.json"), out)
        out["resources"] = h.call("resources", {})
        h.close()
        return out
    return fn


if __name__ == "__main__":
    for seed in range(6):                     # >= 6 seeds (coordinator, after REHAB-VERIFY); seed 5 added
        for regime in REGIMES:
            for arm in ARMS:
                run_cell(EXP, f"{regime}/{arm}", seed, cell(regime, arm, seed))
