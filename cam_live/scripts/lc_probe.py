"""LC representation probe: does the central belief b_t (the experiential core's output, recorded per decision with
--keep-b) keep the decision-relevant facts of the history - which components the objective's own executed actions
have already installed - and how spread are the beliefs (EU's collapse measure)?

    python lc_probe.py ROOT ARM [ARM ...] [--out FILE]

Per arm: linear probes (logistic regression, L2, torch) from b to "component c was installed earlier in this
objective" for each of the 8 components, trained on the decisions of half of the worlds and scored (AUC) on the
other half, then swapped (2-fold by world); and the mean pairwise relative distance of b within each objective."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def rows_of(d: str) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in open(os.path.join(d, "decisions.jsonl")) if x.strip()]


def dataset(root: str, arm: str):
    import lc_env
    X, Y, W, O, B_obj = [], [], [], [], {}
    for d in sorted(glob.glob(os.path.join(root, arm, "w*"))):
        w = int(os.path.basename(d)[1:])
        inst: Dict[int, set] = {}
        for r in rows_of(d):
            if r.get("b") is None:
                continue
            k = r["obj"]
            have = inst.setdefault(k, set())
            X.append(r["b"])
            Y.append([1.0 if c in have else 0.0 for c in lc_env.NAMES])
            W.append(w)
            O.append(k)
            B_obj.setdefault((w, k), []).append(r["b"])
            for v in r["verified"]:
                if v.startswith("component healthy: "):
                    have.add(v[len("component healthy: "):])
    return torch.tensor(X), torch.tensor(Y), torch.tensor(W), B_obj


def auc(s: torch.Tensor, y: torch.Tensor) -> float:
    pos, neg = s[y > 0.5], s[y < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos.unsqueeze(1) > neg.unsqueeze(0)).float().mean() + 0.5 * (pos.unsqueeze(1) == neg.unsqueeze(0)).float().mean())


def probe(X, Y, W) -> Dict[str, Any]:
    ws = sorted(set(W.tolist()))
    folds = [ws[::2], ws[1::2]]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    out = []
    for tr in folds:
        te = [w for w in ws if w not in tr]
        mtr = torch.tensor([w in tr for w in W.tolist()])
        mte = ~mtr
        for j in range(Y.shape[1]):
            ytr = Y[mtr, j]
            if ytr.min() == ytr.max():
                continue
            wv = torch.zeros(X.shape[1], requires_grad=True)
            b0 = torch.zeros((), requires_grad=True)
            opt = torch.optim.LBFGS([wv, b0], max_iter=200)

            def closure():
                opt.zero_grad()
                lo = torch.nn.functional.binary_cross_entropy_with_logits(Xn[mtr] @ wv + b0, ytr) + 1e-2 * wv.pow(2).sum()
                lo.backward()
                return lo
            opt.step(closure)
            with torch.no_grad():
                a = auc(Xn[mte] @ wv + b0, Y[mte, j])
            if a == a:
                out.append(a)
    return {"probe_auc_mean": sum(out) / len(out) if out else None, "n_probes": len(out), "n": int(X.shape[0])}


def spread(B_obj) -> float:
    from cam_live.predict.lc import pairwise_rel_distance
    vals = [pairwise_rel_distance(torch.tensor(v)) for v in B_obj.values() if len(v) >= 3]
    return sum(vals) / len(vals) if vals else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    for arm in a.arms:
        X, Y, W, B = dataset(a.root, arm)
        if X.numel() == 0:
            continue
        r = probe(X, Y, W)
        r["belief_spread"] = spread(B)
        res[arm] = r
        print(arm, json.dumps(r), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
