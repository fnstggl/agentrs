"""XA: does a goal-consequence head on z, refreshed during the run (intervention (b)), learn an unfamiliar mechanism
as fast as counting? Prequential over each workshop run in decision order: before each decision the head is the
L2-regularised Poisson GLM on z-PCA features fitted to (lifetime data) + (this run's executed runs so far, weight
`w_run`), which is the limit of many refresh steps with retention replay; it predicts the units of every offered
run; the realised units of the executed run then join the data. Scored like xa_zprobe (pairwise accuracy among the
offered runs the cooldown would accept, against the oracle), by thirds of the run.

Arms: lifetime only (frozen weights) / run only (fresh head, in-run refresh) / lifetime + run (refresh with
retention); lifetime = the runs of the OTHER worlds (new mechanics) or, for world-0 runs, also the other world-0
runs (same mechanics). Baseline: counting over the run's earlier records (hist_life_cd).

    python xa_online.py OUT.json
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from xa_analyse import load, ws_labels  # noqa: E402
from xa_common import WS_RUNS, rank_summary  # noqa: E402
from xa_zprobe import fit_poisson, units_by_exp  # noqa: E402

WORLD = {n: (0 if n.endswith("_s0") else int(n[-1])) for n in WS_RUNS}


def main(out, tag="ck64", k=32, lam=30.0, w_run=3.0):
    labels = {n: ws_labels(n) for n in WS_RUNS}
    units = {n: units_by_exp(n) for n in WS_RUNS}
    feats = {n: load(tag, n)["conds"]["full"] for n in WS_RUNS}
    from xa_common import load_ds
    rows_of = {n: {r["exp_id"]: r for r in load_ds(n)["rows"]} for n in WS_RUNS}
    Fs = np.concatenate([np.stack([f["z"].numpy()[f["chosen_index"]] for f in feats[n]]) for n in WS_RUNS])
    mu, sd = Fs.mean(0), Fs.std(0) + 1e-6
    _, _, Vt = np.linalg.svd((Fs - mu) / sd, full_matrices=False)
    P = Vt.T[:, :k]

    def X(f):
        return np.c_[np.ones(f["z"].shape[0]), ((f["z"].numpy() - mu) / sd) @ P]

    data = {n: [(X(f)[f["chosen_index"]], units[n][f["exp_id"]]) for f in feats[n] if f["exp_id"] in units[n]]
            for n in WS_RUNS}
    res = {"params": {"tag": tag, "pca": k, "lam": lam, "w_run": w_run}, "arms": {}}
    arms = ("lifetime_other_worlds", "run_only", "objective_only", "lifetime_other_worlds+run",
            "lifetime_other_worlds+run_w30", "lifetime_same_world", "lifetime_same_world+run", "counting")
    per = {a: defaultdict(list) for a in arms}
    matched = []
    global EXPORT
    EXPORT = defaultdict(dict)
    for n in WS_RUNS:
        other = [d for m in WS_RUNS if WORLD[m] != WORLD[n] for d in data[m]]
        same = [d for m in WS_RUNS if m != n and WORLD[m] == WORLD[n] for d in data[m]]
        fixed = {}
        for name, lt in (("lifetime_other_worlds", other), ("lifetime_same_world", same)):
            if lt:
                fixed[name] = fit_poisson(np.array([x for x, _ in lt]), np.array([y for _, y in lt]), lam)
        seen, seen_obj, cur = [], [], None
        fs = feats[n]
        T = len(fs)
        for t, f in enumerate(fs):
            lab = labels[n].get(f["exp_id"])
            if f["objective_id"] != cur:
                cur, seen_obj = f["objective_id"], []
            third = min(2, 3 * t // max(1, T))
            Xc = X(f)
            preds = {}
            runs = [j for j, r in enumerate(lab["is_run"]) if r and lab["oracle"][j] > 0] if lab else []
            if lab is not None and len(runs) >= 2 and len(lab["oracle"]) == Xc.shape[0]:
                ora = [lab["oracle"][j] for j in runs]
                for name in ("lifetime_other_worlds", "lifetime_same_world"):
                    if name in fixed:
                        preds[name] = Xc @ fixed[name]
                if len(seen) >= 3:
                    Xs, ys = np.array([x for x, _ in seen]), np.array([y for _, y in seen])
                    preds["run_only"] = Xc @ fit_poisson(Xs, ys, lam)
                    if len(other):
                        XX = np.r_[np.array([x for x, _ in other]), np.repeat(Xs, 30, 0)]
                        yy = np.r_[np.array([y for _, y in other]), np.repeat(ys, 30, 0)]
                        preds["lifetime_other_worlds+run_w30"] = Xc @ fit_poisson(XX, yy, lam)
                    for name, lt in (("lifetime_other_worlds+run", other), ("lifetime_same_world+run", same)):
                        if lt:
                            XX = np.r_[np.array([x for x, _ in lt]), np.repeat(Xs, int(w_run), 0)]
                            yy = np.r_[np.array([y for _, y in lt]), np.repeat(ys, int(w_run), 0)]
                            preds[name] = Xc @ fit_poisson(XX, yy, lam)
                if len(seen_obj) >= 3:
                    preds["objective_only"] = Xc @ fit_poisson(np.array([x for x, _ in seen_obj]),
                                                               np.array([y for _, y in seen_obj]), lam)
                preds["counting"] = np.array(lab["hist_life_cd"])
                for name, v in preds.items():
                    item = ([float(v[j]) for j in runs], ora)
                    per[name][f"third{third}"].append(item)
                    per[name][f"w{WORLD[n]}"].append(item)
                    per[name]["all"].append(item)
                matched.append({name: ([float(v[j]) for j in runs], ora) for name, v in preds.items()})
            if lab is not None and len(lab["oracle"]) == Xc.shape[0]:
                for name, v in list(locals().get("preds", {}).items()):
                    if name == "counting":
                        continue
                    for j, c in enumerate(rows_of[n][f["exp_id"]]["candidates"]):
                        if c["operation"] == "workshop.run":
                            EXPORT[name][(n, rows_of[n][f["exp_id"]]["decision_id"], c["action_id"])] = \
                                float(np.exp(np.clip(v[j], -20, 5)))
            if f["exp_id"] in units[n]:
                seen.append((Xc[f["chosen_index"]], units[n][f["exp_id"]]))
                seen_obj.append(seen[-1])
    for name, d in per.items():
        res["arms"][name] = {g: {"acc": rank_summary(v)["pairwise_acc_pooled"],
                                 "ci95": rank_summary(v)["pairwise_acc_by_decision"]["ci95"], "pairs": rank_summary(v)["pairs"]}
                             for g, v in d.items()}
        print(name, {g: round(v["acc"], 3) for g, v in sorted(res["arms"][name].items()) if v["acc"] is not None}, flush=True)
    # matched decisions: every arm scored on the same decisions (run_only needs 3 executed runs in the run;
    # objective_only 3 in the objective)
    for need in (("run_only",), ("run_only", "objective_only")):
        rows = [m for m in matched if all(k in m for k in need) and "lifetime_same_world" in m]
        key = "matched_" + "_".join(need)
        res[key] = {name: rank_summary([m[name] for m in rows if name in m])["pairwise_acc_pooled"]
                    for name in arms if all(name in m for m in rows)}
        res[key]["n_decisions"] = len(rows)
        print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[key].items()}, flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)
    import pickle
    pickle.dump({k: dict(v) for k, v in EXPORT.items()}, open(X_DIR + "/online_predictions.pkl", "wb"))


X_DIR = "/workspace/camlive/runs/cam_live/xa"


if __name__ == "__main__":
    main(sys.argv[1])
