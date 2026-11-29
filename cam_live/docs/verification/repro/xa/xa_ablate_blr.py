"""XA: would the recommended in-context change reach selection? xa_ablate.py's replay of rule calibrated_residual
with the declared unit prediction of every offered run replaced by the in-context Bayesian linear regression on z
(xa_fastblr.py: ck64 weights, z PCA 32, prior variance 1, reset per objective, updated with each executed run's
realised units; no oracle, no training). Arms: blr (the earned KL budget) and blr_kl1 (1 nat from the start); the
recorded arm and the counting arm (hist) for reference come from ablation.json.

    python xa_ablate_blr.py OUT.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import xa_ablate as AB  # noqa: E402
from xa_analyse import load, ws_labels  # noqa: E402
from xa_common import WS_RUNS, X, Oracle, load_ds, run_meta  # noqa: E402
from xa_zprobe import units_by_exp  # noqa: E402

PRED = {}


def blr_predictions(tag="ck64", k=32, prior_var=1.0, noise=4.0):
    w0 = [n for n in WS_RUNS if n.endswith("_s0")]
    Fs = np.concatenate([np.stack([f["z"].numpy()[f["chosen_index"]] for f in load(tag, n)["conds"]["full"]])
                         for n in w0])
    mu, sd = Fs.mean(0), Fs.std(0) + 1e-6
    _, _, Vt = np.linalg.svd((Fs - mu) / sd, full_matrices=False)
    P = Vt.T[:, :k]
    for n in WS_RUNS:
        units = units_by_exp(n)
        rows = {r["exp_id"]: r for r in load_ds(n)["rows"]}
        cur = None
        for f in load(tag, n)["conds"]["full"]:
            if f["objective_id"] != cur:
                cur = f["objective_id"]
                A = np.eye(k + 1) / prior_var
                A[0, 0] = 1 / 25.0
                b = np.zeros(k + 1)
                b[0] = 2.0 / 25.0
            Xf = np.c_[np.ones(f["z"].shape[0]), ((f["z"].numpy() - mu) / sd) @ P]
            pred = Xf @ np.linalg.solve(A, b)
            row = rows.get(f["exp_id"])
            if row is not None:
                for j, c in enumerate(row["candidates"]):
                    if c["operation"] == "workshop.run":
                        PRED[(n, row["decision_id"], c["action_id"])] = max(float(pred[j]), 0.0)
            if f["exp_id"] in units:
                x = Xf[f["chosen_index"]]
                A = A + np.outer(x, x) / noise
                b = b + x * units[f["exp_id"]] / noise


def main(out, source="blr"):
    if source == "blr":
        blr_predictions()
    else:                                   # an arm of xa_online.py (prequential refreshed z-head)
        import pickle
        PRED.update(pickle.load(open(X + "/online_predictions.pkl", "rb"))[source])
    print("predictions", len(PRED), flush=True)
    orig_set_mean = AB.set_mean
    state = {"run": None, "hit": 0, "miss": 0}

    # the hist branch of the replay asks hist.est(op, args, now, ...) per candidate; serve the BLR prediction of the
    # candidate being modified instead (looked up by the prediction's own decision and action ids)
    def set_mean(pd, m):
        key = (state["run"], pd.get("decision_id"), pd.get("action_id"))
        if key in PRED:
            state["hit"] += 1
            return orig_set_mean(pd, PRED[key])
        state["miss"] += 1
        return False                        # no prediction for this candidate: keep the recorded one
    AB.set_mean = set_mean
    AB.ARMS["blr"] = {}
    AB.ARMS["blr_kl1"] = {"kl0": 1.0, "kl_max": 1.0}
    res = {"per_run": {}, "pooled": {}, "worlds12": {}}
    pooled, w12 = defaultdict(list), defaultdict(list)
    for name in WS_RUNS:
        meta = run_meta(name)
        run = f"{X}/data/la/{name[3:]}"
        objdirs = sorted(glob.glob(run + "/obj*"))
        rows_ds = load_ds(name)["rows"]
        state["run"] = name
        per = {}
        ref = None
        for arm in ("rec", "blr", "blr_kl1"):
            ws = Oracle(int(meta["world_seed"]), float(meta.get("cooldown_s") or 0.0))
            AB.ARMS["blr"], AB.ARMS["blr_kl1"] = {}, {"kl0": 1.0, "kl_max": 1.0}
            # run the hist branch (it is the one that rewrites the unit predictions of offered runs)
            arm_name = {"rec": "rec", "blr": "hist", "blr_kl1": "hist_kl1"}[arm]
            rows, _ = AB.replay(objdirs, run + "/prediction_registry.jsonl", meta.get("la_config"), arm_name, ws=ws,
                                ds_rows=rows_ds)
            if arm == "rec":
                ref = rows
            per[arm] = AB.summarise(rows, ref)
            pooled[arm].append((rows, ref))
            if int(meta["world_seed"]) != 0:
                w12[arm].append((rows, ref))
            print(name, arm, {k: round(v, 4) for k, v in per[arm].items() if isinstance(v, float)
                              and k in ("q_arm", "q_prior_exec", "tv_pi0", "argmax_changed", "kl", "budget", "rho_runs")},
                  flush=True)
        res["per_run"][name] = per
    for tag, src in (("pooled", pooled), ("worlds12", w12)):
        for arm, lst in src.items():
            res[tag][arm] = AB.summarise([r for rr, _ in lst for r in rr], [r for _, ref in lst for r in ref])
    res["lookup"] = {"hit": state["hit"], "miss": state["miss"]}
    json.dump(res, open(out, "w"), indent=1, default=float)
    for tag in ("pooled", "worlds12"):
        for arm, s in res[tag].items():
            print(tag, arm, {k: round(v, 4) for k, v in s.items() if isinstance(v, float)
                             and k in ("q_arm", "q_prior_exec", "tv_pi0", "argmax_changed", "kl", "budget", "rho_runs")},
                  "dq", s.get("q_arm_minus_prior_exec"))
    print("lookup", res["lookup"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "blr")
