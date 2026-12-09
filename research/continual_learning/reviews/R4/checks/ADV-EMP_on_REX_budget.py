"""ADV-EMP (Round 4): REX's configuration rule at small budgets (reviews/R3/SYN-SIMPLE/DESIGN.md §3 "Configuration rule";
P1a, P12b) using the design's own `budget_rule` / `from_budget` (reviews/R3/SYN-SIMPLE/checks/rex2.py, read-only).

Part 1 (arithmetic, no learning): the rule's output (H, psi, skip, K_max, M) on a fine budget grid for the input /
output sizes of the lab's families; flags (a) non-monotone K_max (REX-C's library shrinking when the budget GROWS),
(b) budgets where the fallback drops the linear skip and psi, (c) non-monotone archive size M.
Part 2 (learning): E-B1 calib (exact compatible learning, late low-energy directions; P1a's guarantee rests on the
linear skip) at budgets 16, 24, 32, 48, 64 KiB, REX-0 via from_budget, dev seeds 6-8, scored by BENCH's calibration
harness (run_episode / summarize / extras); comparator: an exact min-norm linear least-squares readout on [x, 1]
(the skip alone, (d+1)^2 float64 statistics + weights; bytes reported), run by this script.

    PYTHONPATH=src taskset -c <cpu> env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-EMP_on_REX_budget.py
Output reviews/R4/checks/ADV-EMP_out/budget.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-SIMPLE", "checks"))
import torch  # noqa: E402

torch.set_num_threads(1)
from rex2 import budget_rule, from_budget  # noqa: E402
import clr.bench.calibrate as cal  # noqa: E402
from clr.bench import make  # noqa: E402
from clr.core import BaseLearner  # noqa: E402

OUT = os.path.join(HERE, "ADV-EMP_out")


class SkipLS(BaseLearner):
    """exact cumulative least squares on [x, 1] with lambda = 1e-8 (REX's skip block alone)."""
    name = "skip_ls"

    def __init__(self, d, k):
        super().__init__()
        self.A = np.zeros((d + 1, d + 1))
        self.B = np.zeros((d + 1, k))
        self.d = d

    def _z(self, x):
        x = np.asarray(x, np.float64).reshape(len(x), -1)
        return np.concatenate([x, np.ones((len(x), 1))], 1)

    def observe(self, x, y, task_id=None):
        Z = self._z(x)
        self.A += Z.T @ Z
        self.B += Z.T @ np.asarray(y, np.float64).reshape(len(Z), -1)

    def predict(self, x, task_id=None):
        W = np.linalg.solve(self.A + 1e-8 * np.eye(self.d + 1), self.B)
        return self._z(x) @ W

    def resources(self):
        D = self.d + 1
        return {"persistent_bytes": int(8 * (D * (D + 1) // 2 + 2 * D * self.B.shape[1]))}


def part1():
    out = {}
    dims = {"E-B1": None, "E-B4 (d=21,k=3)": (21, 3), "E-B8 (d=26,k=1)": (26, 1), "E-B6 (d=4,k=2)": (4, 2)}
    ep = make("E-B1", {}, 6)
    dims["E-B1"] = (ep.in_dim, ep.out_dim)   # d = 64, k = 3 (calib)
    for name, (d, k) in dims.items():
        rows = []
        for B in [2 ** 13 + 1024 * i for i in range(0, 250)]:
            r0, rc = budget_rule(d, k, B, "rex0"), budget_rule(d, k, B, "rexc")
            rows.append({"B": B, "rex0": r0, "rexc": rc})
        flags = {"rexc_Kmax_decreases_with_budget": [], "fallback_no_skip_budgets": [], "rex0_M_decreases": []}
        prev = None
        for r in rows:
            if r["rexc"] and prev and prev["rexc"] and r["rexc"]["K_max"] < prev["rexc"]["K_max"]:
                flags["rexc_Kmax_decreases_with_budget"].append((prev["B"], prev["rexc"]["K_max"], r["B"],
                                                                 r["rexc"]["K_max"]))
            if r["rex0"] and prev and prev["rex0"] and r["rex0"]["M"] < prev["rex0"]["M"]:
                flags["rex0_M_decreases"].append((prev["B"], prev["rex0"]["M"], r["B"], r["rex0"]["M"]))
            if r["rex0"] and not r["rex0"]["skip"]:
                flags["fallback_no_skip_budgets"].append(r["B"])
            prev = r
        fb = flags["fallback_no_skip_budgets"]
        excluded = [r["B"] for r in rows if r["rex0"] is None]
        out[name] = {"d": d, "k": k, "excluded_budgets_max": max(excluded) if excluded else None,
                     "fallback_no_skip_range": [min(fb), max(fb)] if fb else None,
                     "rexc_Kmax_decreases": flags["rexc_Kmax_decreases_with_budget"][:20],
                     "n_rexc_Kmax_decreases": len(flags["rexc_Kmax_decreases_with_budget"]),
                     "rex0_M_decreases": flags["rex0_M_decreases"][:20],
                     "n_rex0_M_decreases": len(flags["rex0_M_decreases"])}
        print(name, {k_: v for k_, v in out[name].items() if k_ not in ("rexc_Kmax_decreases", "rex0_M_decreases")},
              "Kmax drops e.g.", out[name]["rexc_Kmax_decreases"][:4], "M drops e.g.", out[name]["rex0_M_decreases"][:3],
              flush=True)
    return out


def part2():
    out = []
    for B in (16384, 24576, 32768, 49152, 65536):
        for seed in (6, 7, 8):
            ep = make("E-B1", {}, seed)
            L = from_budget(ep.in_dim, ep.out_dim, "regression", B, "rex0", seed=seed, lr=3e-3, steps=4, lam_phi=0.1)
            row = {"budget": B, "seed": seed}
            if L is None:
                row["rex"] = "excluded"
            else:
                t = time.time()
                run = cal.run_episode(ep, L)
                ex = cal.extras("E-B1", ep, run, {"name": "rex0"}, seed)
                row["rex"] = {"cfg": {"H": L.H, "skip": L.skip, "R": L.R, "M": L.M, "D": L.D},
                              "bytes": L.persistent_bytes(), "low_energy": ex.get("low_energy_final_mean"),
                              "span": ex.get("span_final"), "ordinary": ex.get("ordinary_final_mean"),
                              "final_mean": cal.summarize(ep, run).get("final_mean"), "wall": time.time() - t}
            S = SkipLS(ep.in_dim, ep.out_dim)
            run = cal.run_episode(ep, S)
            ex = cal.extras("E-B1", ep, run, {"name": "skip"}, seed)
            row["skip_ls"] = {"bytes": S.resources()["persistent_bytes"], "low_energy": ex.get("low_energy_final_mean"),
                              "span": ex.get("span_final"), "final_mean": cal.summarize(ep, run).get("final_mean")}
            print(row, flush=True)
            out.append(row)
    return out


if __name__ == "__main__":
    res = {"part1": part1(), "part2": part2()}
    p = os.path.join(OUT, "budget.json")
    with open(p + ".tmp", "w") as fh:
        json.dump(cal._jsonable(res), fh, indent=1, default=float)
    os.replace(p + ".tmp", p)
