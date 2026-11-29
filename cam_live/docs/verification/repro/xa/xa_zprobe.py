"""XA: is the goal-relevant consequence (units a run produces) learnable from the decision latent z that CAM already
computes? Linear Poisson read-out of z (standardised, PCA 64) trained on the realised units of the executed runs of
the world-0 workshop runs, scored on held-out runs: world 0 (same mechanics) and worlds 1-2 (other mechanics; only
the objective's history can tell), by within-decision pairwise accuracy of the predicted units among the offered
runs the cooldown would accept, against the evaluation-only oracle. Features from xa_model.py (feats/<w>__<run>.pt):
z under the full / history-free / newest-item / shuffled window, and the consequence readout r (values="kind").
Weights fresh vs trained; same budget for every arm.

    python xa_zprobe.py OUT.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from xa_analyse import load, ws_labels  # noqa: E402
from xa_common import load_ds, rank_summary  # noqa: E402
from xa_recorded import units_of  # noqa: E402

TRAIN = ("ws_runs7_B_s0", "ws_runs7_Cr2_s0", "ws_runs10_B_s0")
TEST = {"w0_heldout": ("ws_runs10_Cr2_s0",), "w1": ("ws_runs7_B_s1", "ws_runs7_Cr2_s1"),
        "w2": ("ws_runs7_B_s2", "ws_runs7_Cr2_s2")}


def units_by_exp(name):
    out = {}
    for row in load_ds(name)["rows"]:
        if row["chosen"]["operation"] == "workshop.run" and row["status"] in ("ok", "failed"):
            out[row["exp_id"]] = units_of(row) or 0.0
    return out


def fit_poisson(X, y, lam=1.0, iters=50):
    w = np.zeros(X.shape[1])
    w[0] = math.log(max(y.mean(), 1e-3))
    for _ in range(iters):
        mu = np.exp(np.clip(X @ w, -20, 5))
        g = X.T @ (mu - y) + lam * np.r_[0, w[1:]]
        H = X.T @ (X * mu[:, None]) + lam * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def feats_of(f, src):
    if src == "z":
        return f["z"].numpy()
    if src == "r":
        return f["r"].numpy()
    if src == "zr":
        return np.concatenate([f["z"].numpy(), f["r"].numpy()], -1)
    raise ValueError(src)


def run(tag, cond, src, labels, units, pca=64, train=TRAIN, test=TEST):
    Xtr, ytr, gtr = [], [], []
    for n in train:
        d = load(tag, n)
        for f in d["conds"][cond]:
            if f["exp_id"] in units[n]:
                Xtr.append(feats_of(f, src)[f["chosen_index"]])
                ytr.append(units[n][f["exp_id"]])
                gtr.append(n)
    Xtr, ytr, gtr = np.array(Xtr), np.array(ytr), np.array(gtr)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    P = Vt[:pca].T
    tr = np.c_[np.ones(len(A)), A @ P]
    # L2 by leave-one-run-out Poisson deviance on the training runs
    best, lam_b = None, 1.0
    for lam in (1.0, 10.0, 100.0, 1000.0):
        dev = 0.0
        for g in set(gtr):
            w = fit_poisson(tr[gtr != g], ytr[gtr != g], lam)
            m = np.exp(np.clip(tr[gtr == g] @ w, -20, 5))
            yy = ytr[gtr == g]
            dev += float(np.sum(m - yy * np.log(np.maximum(m, 1e-9))))
        if best is None or dev < best:
            best, lam_b = dev, lam
    w = fit_poisson(tr, ytr, lam_b)
    out = {"lam": lam_b, "n_train": int(len(ytr))}
    for gname, ns in test.items():
        per, nll = [], []
        for n in ns:
            d = load(tag, n)
            for f in d["conds"][cond]:
                lab = labels[n].get(f["exp_id"])
                if lab is None or len(lab["oracle"]) != f["z"].shape[0]:
                    continue
                Xe = np.c_[np.ones(f["z"].shape[0]), ((feats_of(f, src) - mu) / sd) @ P]
                pred = Xe @ w
                if f["exp_id"] in units[n]:
                    y = units[n][f["exp_id"]]
                    l = pred[f["chosen_index"]]
                    nll.append(math.exp(min(l, 5)) - y * l + math.lgamma(y + 1))
                runs = [j for j, r in enumerate(lab["is_run"]) if r and lab["oracle"][j] > 0]
                if len(runs) >= 2:
                    per.append(([float(pred[j]) for j in runs], [lab["oracle"][j] for j in runs]))
        rs = rank_summary(per)
        out[gname] = {"pairwise_acc": rs["pairwise_acc_pooled"], "ci95_by_decision": rs["pairwise_acc_by_decision"]["ci95"],
                      "spearman": rs["spearman"]["mean"], "pairs": rs["pairs"], "poisson_nll": float(np.mean(nll)) if nll else None}
    return out


def baselines(labels):
    out = {}
    for gname, ns in TEST.items():
        per = defaultdict(list)
        for n in ns:
            for e, lab in labels[n].items():
                runs = [j for j, r in enumerate(lab["is_run"]) if r and lab["oracle"][j] > 0]
                if len(runs) >= 2:
                    per["hist_life_cd"].append(([lab["hist_life_cd"][j] for j in runs], [lab["oracle"][j] for j in runs]))
        out[gname] = {k: rank_summary(v)["pairwise_acc_pooled"] for k, v in per.items()}
    return out


WORLDS = {0: ("ws_runs7_B_s0", "ws_runs7_Cr2_s0", "ws_runs10_B_s0", "ws_runs10_Cr2_s0"),
          1: ("ws_runs7_B_s1", "ws_runs7_Cr2_s1"), 2: ("ws_runs7_B_s2", "ws_runs7_Cr2_s2")}


def rotation(out):
    """Train on two worlds, test on the third (other mechanics): a read-out that maps an action's identity to a
    yield cannot transfer, only one that reads the objective's history can."""
    names = [n for v in WORLDS.values() for n in v]
    labels = {n: ws_labels(n) for n in names}
    units = {n: units_by_exp(n) for n in names}
    res = {"arms": {}}
    for tag in ("fresh", "ck64"):
        for cond in ("full", "free", "shuf"):
            for src in ("z", "r", "zr"):
                accs = {}
                for wt in WORLDS:
                    tr = tuple(n for w, v in WORLDS.items() if w != wt for n in v)
                    r = run(tag, cond, src, labels, units, train=tr, test={f"w{wt}": WORLDS[wt]})
                    accs[f"w{wt}"] = r[f"w{wt}"]
                k = f"{tag}:{src}:{cond}"
                res["arms"][k] = accs
                print("rot", k, {g: round(v["pairwise_acc"], 3) for g, v in accs.items()}, flush=True)
                json.dump(res, open(out, "w"), indent=1, default=float)
    base = {}
    for wt in WORLDS:
        per = []
        for n in WORLDS[wt]:
            for e, lab in labels[n].items():
                runs = [j for j, r in enumerate(lab["is_run"]) if r and lab["oracle"][j] > 0]
                if len(runs) >= 2:
                    per.append(([lab["hist_life_cd"][j] for j in runs], [lab["oracle"][j] for j in runs]))
        base[f"w{wt}"] = rank_summary(per)["pairwise_acc_pooled"]
    res["baseline_hist_life_cd"] = base
    print("rot baseline", base, flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)


def main(out):
    names = list(TRAIN) + [n for v in TEST.values() for n in v]
    labels = {n: ws_labels(n) for n in names}
    units = {n: units_by_exp(n) for n in names}
    res = {"baselines": baselines(labels), "arms": {}}
    print("baselines", res["baselines"], flush=True)
    for tag in ("fresh", "cq1o", "ck64"):
        for cond in ("full", "free", "last1", "shuf"):
            for src in ("z", "r", "zr"):
                k = f"{tag}:{src}:{cond}"
                res["arms"][k] = run(tag, cond, src, labels, units)
                print(k, {g: (round(v["pairwise_acc"], 3) if isinstance(v, dict) and v.get("pairwise_acc") is not None else v)
                          for g, v in res["arms"][k].items()}, flush=True)
                json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if len(sys.argv) > 2 and sys.argv[2] == "rotation":
        rotation(sys.argv[1])
    else:
        main(sys.argv[1])
