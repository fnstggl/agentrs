"""ADV-EMP (Round 4): WHEN does REX-C's local-vs-cumulative CUSUM spawn on a stationary, conflict-free stream?
(reviews/R3/SYN-SIMPLE/DESIGN.md §1.3 step 2 rationale "data that is new but compatible is absorbed ... (LLR ~ 0)";
P6e false-spawn control; §8.1 item 4 saw 3-4 spawns on E-B3 and 2-3 on E-B8 h1000 on dev seeds 0-2.)

The design's prototype (reviews/R3/SYN-SIMPLE/checks/rex2.py, read-only) is configured by its own budget rule at
1 MiB with the check-B hyper-parameters (as check_b_eb.py), run on E-B3 (stationary, conflict-free by construction)
on fresh dev seeds 6-11, under the calib preset and single-knob variations of the lab's generator:
  calib; blob_std 1.0 (tasks overlap more); blob_std 0.25 (more local); freq 3.0 ("rough": less representable);
  descriptor onehot; n_train 128 (twice the rows per task).
For every spawn we record the event, the task it falls in, how many events after the task boundary, and whether that
task's input REGION and descriptor COMBINATION were new at that time (E-B3 private fields, evaluator side). The
static-query cost is REX-C's final dev_anchor mean minus REX-0's (same seed). Also E-B4 calib and E-B8 h100 controls.

    PYTHONPATH=src taskset -c <cpu> env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-EMP_on_REX_falsespawn.py
Outputs reviews/R4/checks/ADV-EMP_out/fs_<fam>_<variant>_s<seed>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-SIMPLE", "checks"))
import torch  # noqa: E402

torch.set_num_threads(1)
from rex2 import from_budget  # noqa: E402
import clr.bench.calibrate as cal  # noqa: E402
from clr.bench import make  # noqa: E402

OUT = os.path.join(HERE, "ADV-EMP_out")
VARIANTS = {("E-B3", "calib"): {}, ("E-B3", "blob1.0"): {"blob_std": 1.0}, ("E-B3", "blob0.25"): {"blob_std": 0.25},
            ("E-B3", "rough"): {"freq": 3.0}, ("E-B3", "onehot"): {"descriptor": "onehot"},
            ("E-B3", "ntrain128"): {"n_train": 128}, ("E-B4", "calib"): {}, ("E-B8", "h100"): {}}
SEEDS = (6, 7, 8, 9, 10, 11)
KW = dict(lr=3e-3, steps=4, lam_phi=0.1)


def run(fam, var, seed):
    path = os.path.join(OUT, f"fs_{fam}_{var}_s{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    t0 = time.time()
    ep = make(fam, dict(VARIANTS[(fam, var)]), seed)
    dims = cal.dims_of(ep)
    kind = dims["kind"]
    out = dims["n_classes"] if kind == "classification" else dims["out_dim"]
    res = {"family": fam, "variant": var, "seed": seed}
    for mode in ("rexc", "rex0"):
        L = from_budget(ep.in_dim, out, kind, 2 ** 20, mode, seed=seed, **KW)
        run_ = cal.run_episode(ep, L, prequential=False)
        summ = cal.summarize(ep, run_)
        res[mode] = {"final_mean": summ.get("final_mean"), "forgetting_mean": summ.get("forgetting_mean"),
                     "forgetting_max": summ.get("forgetting_max"), "spawns": L.log["spawns"],
                     "reactivations": L.log["reactivations"], "evict_blocked": L.log["evict_blocked"],
                     "contexts": len(L.ctx), "K_max": L.K_max, "D": L.D, "H": L.H,
                     "switch_events": L.log["switch_events"]}
    # annotate spawns (task index, delay after boundary, new region / new combo)
    bounds = [0] + list(ep.boundaries)
    caps = [c for c in ep.capabilities if c.learned_at is not None]
    caps.sort(key=lambda c: c.learned_at)
    ann = []
    for kind_, e, k in res["rexc"]["switch_events"]:
        t = int(np.searchsorted(bounds, e, side="right") - 1)
        a = {"type": kind_, "event": int(e), "task": t, "events_after_boundary": int(e - bounds[t])}
        if fam == "E-B3" and t < len(caps):
            reg = [c.private.get("region") for c in caps]
            com = [tuple(c.private.get("combo", [])) for c in caps]
            a["new_region"] = reg[t] not in reg[:t]
            a["new_combo"] = com[t] not in com[:t]
        if fam == "E-B8" and t < len(ep.private["task_type"]):
            a["task_type"] = ep.private["task_type"][t]
        ann.append(a)
    res["switch_annotations"] = ann
    res["static_cost_rexc_minus_rex0"] = (res["rexc"]["final_mean"] - res["rex0"]["final_mean"])
    res["n_tasks"] = len(bounds)
    res["wall_s"] = time.time() - t0
    with open(path + ".tmp", "w") as fh:
        json.dump(cal._jsonable(res), fh, indent=1, default=float)
    os.replace(path + ".tmp", path)
    return res


if __name__ == "__main__":
    filt = sys.argv[1:]
    for (fam, var) in VARIANTS:
        for s in SEEDS:
            if filt and not any(f in f"{fam}_{var}" for f in filt):
                continue
            try:
                r = run(fam, var, s)
            except Exception:
                print("FAILED", fam, var, s, traceback.format_exc()[-600:], flush=True)
                continue
            sp = [a for a in r["switch_annotations"] if a["type"] == "spawn"]
            print(f"{fam} {var} s{s}: spawns={r['rexc']['spawns']} react={r['rexc']['reactivations']} "
                  f"final c/0={r['rexc']['final_mean']:.3f}/{r['rex0']['final_mean']:.3f} "
                  f"cost={r['static_cost_rexc_minus_rex0']:+.3f} spawn_at="
                  f"{[(a['task'], a['events_after_boundary'], a.get('new_region'), a.get('new_combo'), a.get('task_type')) for a in sp]} "
                  f"wall={r['wall_s']:.0f}s", flush=True)
