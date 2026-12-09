"""RES-E-CAL — false-spawn / false-switch calibration of label-free mechanism versioning under misspecified noise,
and change-detection delay (DIRECTIVE Part 5 §15; the Round-2 failure of X3: R2-ROUTE O6, THEORY-R2 X3-T4).

Evaluator-side world (this file; the learner only receives (x, y) events): x ~ N(0, I_4), two outputs
y_j = f_j(x) + noise with f_j fixed random tanh networks (clr.bench._common.TanhNet, freq 1.5, unit RMS) — outside
every learner's model class (misspecified). Scenarios (T = 3000 rows, batches of 16):
  null_gauss   no change, Gaussian noise sd 0.05
  null_gauss_hi no change, Gaussian noise sd 0.2 (control for the heavy-tailed rows: same sd)
  null_t3      no change, Student-t(3) noise rescaled to sd 0.2 (comparable to the learners' approximation error, so
               tails matter)
  null_t2.5    no change, Student-t(2.5) noise rescaled to sd 0.2 (heavier tails)
  null_hetero  no change, heteroscedastic noise sd 0.1 (0.3 + 1.4 |x_0|)
  null_rough   no change, Gaussian sd 0.05, rougher mechanism (freq 3.0: stronger misspecification)
  noise_jump   output 0 noise sd 0.05 -> 0.5 on rows [1000, 2000) (mechanism unchanged: §15 step 1 "observation
               reliability")
  drift        output 0 drifts linearly from f_A to f_B over rows [1000, 2500) (continuous change, F1 of X3)
  abrupt       both outputs A -> B at row 1000 -> A at row 2000 (positive control: detection delay, reactivation)
Every spawn in a null scenario is a false discovery; every switch in a null scenario is spurious churn.
Usage: python experiments/RES-E-CAL/run.py <seed> [scenario ...]  (resumable: finished cells are skipped)
"""
import json
import os
import sys
import time
import traceback

import numpy as np

from clr.bench._common import TanhNet
from clr.mech import MechLearner
from clr.mech.baselines import X3Learner
from clr.mech.harness import atomic_json, mech_counts, prequential, detection_delays

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "RES-E", "CAL")
SCEN = ["null_gauss", "null_gauss_hi", "null_t3", "null_t2.5", "null_hetero", "null_rough", "noise_jump", "drift", "abrupt"]
LEARNERS = {
    "mech": lambda d, k: MechLearner(d, k),
    "mech-naive": lambda d, k: MechLearner(d, k, dof_cap=None, clip=None, reliability=False, revise=False,
                                           resplit=False, name="mech-naive"),
    "mech-bocpd": lambda d, k: MechLearner(d, k, detector="bocpd"),
    "mech-cusum": lambda d, k: MechLearner(d, k, detector="cusum"),
    "mech-ppc": lambda d, k: MechLearner(d, k, detector="ppc"),
    "x3": lambda d, k: X3Learner(d, k, parent_mode="full"),
}


def world(seed: int, scen: str, T: int = 3000, d: int = 4, k: int = 2, sd: float = 0.05, batch: int = 16):
    rng = np.random.default_rng(np.random.SeedSequence([seed, SCEN.index(scen)]))
    freq = 3.0 if scen == "null_rough" else 1.5
    fA = [TanhNet(rng, d, 1, 32, freq) for _ in range(k)]
    fB = [TanhNet(rng, d, 1, 32, freq) for _ in range(k)]
    X = rng.standard_normal((T, d))
    A = np.concatenate([f(X) for f in fA], 1)
    B = np.concatenate([f(X) for f in fB], 1)
    clean = A.copy()
    lab = np.zeros((T, k), dtype=object)
    lab[:] = "A"
    changes = []
    if scen == "drift":
        u = np.clip((np.arange(T) - 1000) / 1500.0, 0, 1)
        clean[:, 0] = (1 - u) * A[:, 0] + u * B[:, 0]
        lab[1000:2500, 0] = "drift"
        lab[2500:, 0] = "B"
    if scen == "abrupt":
        clean[1000:2000] = B[1000:2000]
        lab[1000:2000] = "B"
        changes = [(1000, 0), (1000, 1), (2000, 0), (2000, 1)]
    if scen in ("null_t3", "null_t2.5"):
        nu = 3.0 if scen == "null_t3" else 2.5
        e = rng.standard_t(nu, (T, k)) * 0.2 / np.sqrt(nu / (nu - 2))
    elif scen == "null_gauss_hi":
        e = rng.standard_normal((T, k)) * 0.2
    elif scen == "null_hetero":
        e = rng.standard_normal((T, k)) * 0.1 * (0.3 + 1.4 * np.abs(X[:, :1]))
    else:
        e = rng.standard_normal((T, k)) * sd
    if scen == "noise_jump":
        e[1000:2000, 0] *= 10.0
    Y = clean + e
    events = [{"x": X[s:s + batch], "y": Y[s:s + batch]} for s in range(0, T, batch)]
    return events, clean, lab, changes


def run_cell(seed: int, scen: str, lname: str) -> dict:
    events, clean, lab, changes = world(seed, scen)
    L = LEARNERS[lname](4, 2)
    res = prequential(events, L)
    X = np.concatenate([e["x"] for e in events])
    se_noisy = res["se"]
    # error against the clean (noise-free) target: re-predict is not possible after the fact, so use noisy SE minus
    # nothing; report prequential MSE vs noisy targets and the per-interval means
    out = {"seed": seed, "scenario": scen, "learner": lname, "wall_s": res["wall_s"], "T": len(X),
           "preq_mse": float(se_noisy.mean()), "preq_mse_by_out": se_noisy.mean(0).tolist(),
           "preq_mse_1000_2000": se_noisy[1000:2000].mean(0).tolist(),
           "preq_mse_2000_3000": se_noisy[2000:].mean(0).tolist(), "counts": mech_counts(L)}
    if changes and hasattr(L, "events"):
        out["delays"] = detection_delays(L, changes)
    if hasattr(L, "events"):
        out["events"] = [{k: v for k, v in e.items() if k != "scores"} for e in L.events]
    if hasattr(L, "library_summary"):
        out["library"] = [{"lib": l["lib"], "versions": [{k: v[k] for k in ("vid", "status", "P", "n", "root",
                                                                           "parent", "n_act", "noise_sd")}
                                                          for v in l["versions"]]} for l in L.library_summary()]
    if hasattr(L, "lib") and hasattr(L.lib, "events"):
        out["x3_events"] = [[int(e[0]), int(e[1]), e[2]] for e in L.lib.events]
    return out


def main():
    seed = int(sys.argv[1])
    scens = sys.argv[2:] or SCEN
    for scen in scens:
        for lname in LEARNERS:
            path = os.path.join(OUT, f"{scen}__{lname}__s{seed}.json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            try:
                out = run_cell(seed, scen, lname)
                atomic_json(path, out)
                print(f"done {scen} {lname} s{seed} {time.time() - t0:.1f}s spawns={out['counts'].get('spawns')}",
                      flush=True)
            except Exception:
                atomic_json(path.replace(".json", ".FAILED.json"), {"traceback": traceback.format_exc()})
                print(f"FAILED {scen} {lname} s{seed}", flush=True)


if __name__ == "__main__":
    main()
