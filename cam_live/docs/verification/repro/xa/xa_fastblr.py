"""XA: can in-context Bayesian linear regression on CAM's own decision latents do what the fast layer is meant to do,
i.e. learn within one objective how many units each run yields? Per objective, in decision order: predict every
offered run's units as the posterior mean of a Bayesian linear model on features of its decision latent z (PCA,
standardised), then update the posterior with the executed run's realised units (as FastBeliefState does with phi).
No weights are trained; the prior variance is chosen on world-0 runs and the score reported on worlds 1-2.
Features: z (PCA 8 / 16 / 32), the consequence readout r, and as a reference the station x recipe one-hot (the
counting estimator in Bayesian form). Scored like xa_zprobe (offered runs the cooldown accepts, vs the oracle).

    python xa_fastblr.py OUT.json
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from xa_analyse import load, ws_labels  # noqa: E402
from xa_common import WS_RUNS, load_ds, rank_summary  # noqa: E402
from xa_zprobe import units_by_exp  # noqa: E402

S, R = ("S1", "S2", "S3", "S4", "S5"), ("R1", "R2", "R3", "R4")


def onehot(rows):
    out = []
    for c in rows:
        v = np.zeros(len(S) * len(R) + len(S))
        a = c["arguments"] or {}
        if c["operation"] == "workshop.run" and a.get("station") in S and a.get("recipe") in R:
            v[S.index(a["station"]) * len(R) + R.index(a["recipe"])] = 1.0
            v[len(S) * len(R) + S.index(a["station"])] = 1.0
        out.append(v)
    return np.array(out)


def run(tag, src, k, prior_var, names, labels, units, cands_of, P=None, mu=None, sd=None, noise=4.0):
    per = []
    for n in names:
        d = load(tag, n)
        cur, A, bvec = None, None, None
        for f in d["conds"]["full"]:
            lab = labels[n].get(f["exp_id"])
            if lab is None or len(lab["oracle"]) != f["z"].shape[0]:
                continue
            if f["objective_id"] != cur:                      # the fast layer resets at a new objective
                cur = f["objective_id"]
                A, bvec = None, None
            if src == "onehot":
                X = onehot(cands_of[n][f["exp_id"]])
            else:
                F = f[src].numpy()
                X = ((F - mu) / sd) @ P[:, :k]
            X = np.c_[np.ones(len(X)), X]
            if A is None:
                A = np.eye(X.shape[1]) / prior_var
                A[0, 0] = 1.0 / 25.0
                bvec = np.zeros(X.shape[1])
                bvec[0] = 2.0 / 25.0                          # prior mean of the bias ~ 2 units
            w = np.linalg.solve(A, bvec)
            pred = X @ w
            runs = [j for j, r in enumerate(lab["is_run"]) if r and lab["oracle"][j] > 0]
            if len(runs) >= 2:
                per.append(([float(pred[j]) for j in runs], [lab["oracle"][j] for j in runs]))
            if f["exp_id"] in units[n]:
                x = X[f["chosen_index"]]
                A = A + np.outer(x, x) / noise
                bvec = bvec + x * units[n][f["exp_id"]] / noise
    return rank_summary(per)


def main(out):
    names = list(WS_RUNS)
    labels = {n: ws_labels(n) for n in names}
    units = {n: units_by_exp(n) for n in names}
    cands_of = {n: {r["exp_id"]: r["candidates"] for r in load_ds(n)["rows"]} for n in names}
    w0 = [n for n in names if n.endswith("_s0")]
    w12 = [n for n in names if not n.endswith("_s0")]
    res = {}
    for tag in ("fresh", "ck64"):
        for src in ("z", "r"):
            Fs = np.concatenate([np.stack([f[src].numpy()[f["chosen_index"]] for f in load(tag, n)["conds"]["full"]])
                                 for n in w0])
            mu, sd = Fs.mean(0), Fs.std(0) + 1e-6
            _, _, Vt = np.linalg.svd((Fs - mu) / sd, full_matrices=False)
            P = Vt.T
            for k in (8, 16, 32):
                best = None
                for pv in (0.01, 0.1, 1.0):
                    r0 = run(tag, src, k, pv, w0, labels, units, cands_of, P, mu, sd)["pairwise_acc_pooled"]
                    if best is None or r0 > best[0]:
                        best = (r0, pv)
                r = run(tag, src, k, best[1], w12, labels, units, cands_of, P, mu, sd)
                key = f"{tag}:{src}:pca{k}"
                res[key] = {"prior_var": best[1], "world0_acc": best[0], "worlds12": r["pairwise_acc_pooled"],
                            "worlds12_ci95": r["pairwise_acc_by_decision"]["ci95"], "pairs": r["pairs"]}
                print(key, res[key], flush=True)
                json.dump(res, open(out, "w"), indent=1, default=float)
    for pv in (0.1, 1.0, 10.0):
        r = run("ck64", "onehot", 0, pv, w12, labels, units, cands_of)
        res[f"onehot:pv{pv}"] = {"worlds12": r["pairwise_acc_pooled"], "worlds12_ci95": r["pairwise_acc_by_decision"]["ci95"]}
        print("onehot", pv, res[f"onehot:pv{pv}"], flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1])
