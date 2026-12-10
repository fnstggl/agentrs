"""Exact all-data sufficient-statistics comparators (cosine NCM over all-data class means; shared-covariance LDA) for
the CIFAR and MNIST streams, in raw-pixel space and in a random-init network's feature space. These are the lab's
established exact cumulative learners (no exemplars, joint-equivalent, restart-safe); for the CLIP tier they are
computed inside cls_lab.run_store_only. Output: res/exact/<kind>_exactstats_s<seed>.json.

    PYTHONPATH=. taskset -c 52 python dni/teams/E/exact_posthoc.py cifar 0
"""
from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cls_lab as L  # noqa: E402


def flat_tasks(tasks, fn):
    return [{**T, "X": fn(T["X"]), "Xv": fn(T["Xv"])} for T in tasks]


def main(kind: str, seed: int):
    tasks, n_train, n_out = L.load_stream(kind, seed)
    out = {"kind": kind, "seed": seed, "method": "exactstats"}
    out["raw"] = L.exact_stats(flat_tasks(tasks, lambda X: X.flatten(1)), n_train)
    torch.manual_seed(seed * 1000 + 999)
    rnet = L.Net(kind, n_out)
    out["randfeat"] = L.exact_stats(flat_tasks(tasks, L.feat_fn_of(rnet)), n_train)
    os.makedirs(os.path.join(HERE, "res", "exact"), exist_ok=True)
    if kind == "mnist":
        # domain-incremental classes are multimodal across rotations: give the statistics learner one sub-class per
        # (digit, task) and map the winning sub-class back to its digit (still exemplar-free and exact)
        sub = [{**T, "Y": T["Y"] + 10 * i} for i, T in enumerate(tasks)]
        for space, fn in (("raw", lambda X: X.flatten(1)), ("randfeat", L.feat_fn_of(rnet))):
            ft = flat_tasks(sub, fn)
            X = torch.cat([T["X"] for T in ft[:n_train]]).double()
            Y = torch.cat([T["Y"] for T in ft[:n_train]])
            cls = torch.unique(Y)
            mu = torch.stack([X[Y == c].mean(0) for c in cls])
            Xc = X - mu[torch.searchsorted(cls, Y)]
            S = Xc.T @ Xc / len(X)
            S = S + 0.1 * torch.trace(S) / S.shape[0] * torch.eye(S.shape[0], dtype=S.dtype)
            W = torch.linalg.solve(S, mu.T)
            b = -0.5 * (mu * W.T).sum(1)
            Pn = L._norm(mu.float())
            r = {"ncm_sub": [], "slda_sub": []}
            for T in ft[:n_train]:
                yq = T["Yv"] % 10
                r["ncm_sub"].append(L.acc(cls[(L._norm(T["Xv"]) @ Pn.T).argmax(1)] % 10, yq))
                r["slda_sub"].append(L.acc(cls[(T["Xv"].double() @ W + b).argmax(1)] % 10, yq))
            out[space].update(r)
    p = os.path.join(HERE, "res", "exact", f"{kind}_exactstats_s{seed}.json")
    json.dump(out, open(p, "w"))
    print(p, {s: {k: round(sum(v) / len(v), 3) for k, v in d.items()} for s, d in out.items() if isinstance(d, dict)})


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
