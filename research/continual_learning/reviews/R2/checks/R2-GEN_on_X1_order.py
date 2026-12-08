"""R2-GEN check X1-f: G2 (order invariance / exact replica merge) and the privileged view dimension k, for AEN-1.

G2 (X1 Prop 6) assumes a FIXED ledger. AEN-1's ledger is produced by residual-AGOP discovery (an SGD-trained MLP on the
log at scheduled consolidations) and a validation gate on a reservoir filled in stream order, so the ledger -- and
with it every G1/G2 statement -- depends on the order of the data. X1's exp2.py also hands AEN-1 the TRUE hidden
dimension k = 2. This check runs X1's own AEN1 (log mode, X1 Exp2 hyper-parameters: tile families 3 levels x 4 tilings,
lam 1, schedule [3, 10, 20, 30]) on X1's own hidden-subspace stream (d = 32, k = 2; n_tasks = 40 for compute):
  same multiset of tasks in the original, reversed and a random order (k = 2)  -> G2 counterexample if predictions differ
  AEN-0 with one fixed random view in original vs reversed order               -> positive control: G2 must hold
  original order with k = 1 and k = 3                                          -> sensitivity to the privileged k
Metric: final nMSE vs noiseless target on all tasks' fresh test samples; max |prediction difference| between orders.
Run: taskset -c 50 env OMP_NUM_THREADS=1 ... /workspace/venvs/clr/bin/python reviews/R2/checks/R2-GEN_on_X1_order.py
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X1", "proto"))
import torch  # noqa: E402

torch.set_num_threads(1)
from aen import AEN, TilingFamily  # noqa: E402
from aen_growth import AEN1  # noqa: E402
from streams import stream_hidden_subspace  # noqa: E402

OUT_JSON = os.path.join(HERE, "R2-GEN_on_X1_order.json")
P = dict(widths=[1.0, 0.5, 0.25], L=4, lam=1.0, schedule=[3, 10, 20, 30])


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    S = stream_hidden_subspace(seed, n_tasks=40)
    tasks, d, U = S["tasks"], S["d"], S["U"]
    X0 = tasks[0]["Xtr"]
    Xte = np.concatenate([t["Xte"] for t in tasks]); fte = np.concatenate([t["fte"] for t in tasks])
    yvar = float(np.var(np.concatenate([t["ytr"] for t in tasks])))

    def rand_fams():
        rng = np.random.default_rng(seed * 17 + 3)
        Pj, _ = np.linalg.qr(rng.normal(size=(d, 2)))
        return [TilingFamily("rand0", Pj, np.zeros(d), (X0 @ Pj).std(0), P["widths"], P["L"], seed=seed * 31)]

    orders = {"orig": list(range(len(tasks))), "reversed": list(range(len(tasks)))[::-1],
              "perm": list(np.random.default_rng(seed + 99).permutation(len(tasks)))}
    runs, preds = {}, {}
    plan = [("AEN0_fixedview", "orig", None), ("AEN0_fixedview", "reversed", None),
            ("AEN1_log_k2", "orig", 2), ("AEN1_log_k2", "reversed", 2), ("AEN1_log_k2", "perm", 2),
            ("AEN1_log_k1", "orig", 1), ("AEN1_log_k3", "orig", 3)]
    for name, oname, k in plan:
        t0 = time.time()
        if k is None:
            L = AEN(rand_fams(), lam=P["lam"])
        else:
            L = AEN1(rand_fams(), d, k, "log", seed=seed, lam=P["lam"], widths=P["widths"], L=P["L"],
                     schedule=P["schedule"])
        for i in orders[oname]:
            L.train_task(tasks[i]["Xtr"], tasks[i]["ytr"])
        p = L.predict(Xte)
        key = f"{name}/{oname}"
        preds[key] = p
        rec = {"final_nmse": float(np.mean((p - fte) ** 2) / yvar), "sec": time.time() - t0}
        if k is not None:
            acc = [e for e in L.events if e["accepted"]]
            rec["admitted"] = [e["t"] for e in acc]
            rec["n_proposals"] = len(L.events)
            rec["n_features"] = int(L.m.n_feat)
            if hasattr(L, "last_V"):
                rec["last_view_min_cos_to_U"] = float(np.linalg.svd(U.T @ L.last_V, compute_uv=False).min()) \
                    if L.last_V.shape[1] >= 2 else float(np.linalg.norm(U.T @ L.last_V))
        runs[key] = rec
        print(key, rec, flush=True)
    diffs = {}
    for a, b in (("AEN0_fixedview/orig", "AEN0_fixedview/reversed"), ("AEN1_log_k2/orig", "AEN1_log_k2/reversed"),
                 ("AEN1_log_k2/orig", "AEN1_log_k2/perm")):
        diffs[f"{a} vs {b}"] = {"max_abs_pred_diff": float(np.max(np.abs(preds[a] - preds[b]))),
                                "rms_pred_diff_over_sd_f": float(np.sqrt(np.mean((preds[a] - preds[b]) ** 2)) / np.std(fte))}
        print(a, "vs", b, diffs[f"{a} vs {b}"], flush=True)
    out = {"seed": seed, "n_tasks": len(tasks), "hparams": P, "runs": runs, "order_diffs": diffs}
    tmp = OUT_JSON + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT_JSON)


if __name__ == "__main__":
    main()
