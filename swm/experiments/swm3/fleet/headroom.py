"""Where is knowing the single problem worth something? Fixed rules only, early stopping on kept-out rows for everybody, practice problems only.

For every setting ``RULES`` rules train the same 256 networks. best_for_all: the one rule with the best mean on the OTHER problems (four folds). privileged: the best rule per
problem, chosen on one half of the judging rows and scored on the other. by_kept: the rule whose own kept-out loss at the end is lowest, which costs RULES full trainings.
headroom = best_for_all - privileged, in units of the loss at the start. python headroom.py NAME T,T,.. n_lo-n_hi,.. scale,.."""
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

from swm2.fleet import engine as F, pool as PO, records as RD
from swm2.investigation import rule as R, sources as S

LRS = (1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2, 5e-2)


def rules(count, universal, dev):
    r = S.rng("fleet headroom rules")
    Z = [R.inverse(lr=lr, wd=1e-4).numpy() for lr in LRS] + [np.array(universal)]
    Z += [np.clip(np.array(universal) + r.normal(0, s, R.D), -1.25, 1.25) for s in np.resize([0.3, 0.6, 1.0], (count - len(Z)) // 2)]
    Z += [r.uniform(-1, 1, R.D) for _ in range(count - len(Z))]
    return torch.as_tensor(np.stack(Z), dtype=torch.float32, device=dev)


@torch.no_grad()
def one(pool, Z, T, n, scale, B=256, layers=2, hidden=(12, 32), tanh=0.5):
    cfg = dict(layers=(layers,), hidden=hidden, T=(T,), scale=scale, mb=16, tanh=tanh, n=n)
    t = F.Targets(pool, [("headroom", T, *n, scale)] * len(Z), ("h",), B, "headroom", 0.25, cfg)
    half = [F.child_loss for _ in range(2)]
    P0 = t.init(1)
    q = lambda P, k: half[k](t.layout.split(P * t.wsc), t.Xq[:, k::2], t.yq[:, k::2], t.mask, t.act, t.hm)
    z0 = [q(P0, k) for k in (0, 1)]
    P, _, rec = F.drive(F.fixed(Z), t, P0, T, None, False, 1)
    A = torch.stack([F.outcome(q(P, k) / z0[k]).reshape(len(Z), B) for k in (0, 1)]).cpu().numpy()      # halves, rules, problems
    kept = torch.nan_to_num(torch.stack(rec["kept"]).min(0).values, nan=9e9).reshape(len(Z), B).cpu().numpy()
    M, b = A.mean(0), np.arange(B)
    fold = b % 4
    best = np.concatenate([[M[M[:, fold != f].mean(1).argmin(), i] for i in b[fold == f]] for f in range(4)])
    lr = np.concatenate([[M[M[:len(LRS), fold != f].mean(1).argmin(), i] for i in b[fold == f]] for f in range(4)])
    priv = (A[1, A[0].argmin(0), b] + A[0, A[1].argmin(0), b]) / 2
    k = kept.argmin(0)
    d = best - priv[np.argsort(fold, kind="stable")]
    return {"T": T, "n": list(n), "scale": scale, "best_for_all": best.mean(), "adamw": lr.mean(), "privileged": priv.mean(), "by_kept": M[k, b].mean(), "headroom": d.mean(), "se": d.std() / np.sqrt(B),
            "best_rule": int(M.mean(1).argmin()), "best_lr": LRS[int(M[:len(LRS)].mean(1).argmin())], "worst_lr_loss": float(M[:len(LRS)].mean(1).max())}


if __name__ == "__main__":
    name, Ts, ns, sc = sys.argv[1], *(a.split(",") for a in sys.argv[2:5])
    u = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "investigation", "runs", "researcher_rules.json")))["universal"]
    pool, t0, out = PO.Pool("practice"), time.time(), []
    Z = rules(64, u, "cuda")
    for T, n, s in itertools.product(Ts, ns, sc):
        o = one(pool, Z, int(T), tuple(int(x) for x in n.split("-")), float(s))
        out.append({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in o.items()})
        print(json.dumps(out[-1]), flush=True)
    RD.save(f"headroom_{name}", {"rows": out, "rules": len(Z), "pool": pool.digest, "wall_s": round(time.time() - t0, 1)})
