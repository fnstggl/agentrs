"""Strong rules that look at nothing, chosen on practice problems only: AdamW grid, the best of many random and refined rules, and the best one per depth and horizon
(both are known before training starts). Then judged on the common problems of learn.py. python opponents.py FAMILY"""
import json
import sys
import time

import numpy as np
import torch

from learn import judge
from headroom import LRS
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, sources as S

if __name__ == "__main__":
    fam, t0 = sys.argv[1], time.time()
    pool, r, sets, K = PO.Pool("practice"), S.rng("fleet opponents", sys.argv[1]), 16, 64
    score = lambda Z: np.nan_to_num(RC.evaluate(F.fixed(torch.as_tensor(np.stack(Z), dtype=torch.float32, device="cuda")), pool, ["common"] * len(Z), fam, sets, 64, name="opponents").cpu().numpy(), nan=9)
    A = [R.inverse(lr=l, wd=1e-4).numpy() for l in LRS]
    Z, M = list(A), score(A)
    for k in range(6):                                                                       # evolution with a population of 64: a quarter new, the rest around the eight best
        top = np.argsort(M.mean(1))[:8]
        new = [r.uniform(-1, 1, R.D) if i % 4 == 0 or k == 0 else np.clip(Z[top[i % 8]] + r.normal(0, (0.4, 0.4, 0.3, 0.2, 0.15, 0.1)[k], R.D), -1.25, 1.25) for i in range(K)]
        Z, M = Z + new, np.concatenate([M, score(new)])
        print(fam, k, "best", round(float(M.mean(1).min()), 4), "adamw", round(float(M[:len(A)].mean(1).min()), 4), round(time.time() - t0), "s", flush=True)
    best, lr = int(M.mean(1).argmin()), int(M[:len(A)].mean(1).argmin())
    kind = [(int(S.rng("fleet shape", fam, "opponents", i).choice(F.FAMILY[fam]["layers"])),) for i in range(sets)]
    pools = {k: PO.Pool(k) for k in ("near", "develop")}
    j = judge(F.fixed(torch.as_tensor(np.stack([Z[lr], Z[best]] + A), dtype=torch.float32, device="cuda")), 2 + len(A), pools, fam)
    out = {"adamw": LRS[lr], "universal": np.asarray(Z[best], float).tolist(), "tries": len(Z), "practice": {"adamw": float(M[lr].mean()), "universal": float(M[best].mean())},
           "judged": {k: {"adamw": np.mean(v[0]), "universal": np.mean(v[1]), "grid": {str(l): float(np.mean(x)) for l, x in zip(LRS, v[2:])}} for k, v in j.items()}, "wall_s": round(time.time() - t0)}
    print(json.dumps(out["judged"]), flush=True)
    RD.save(f"opponents_{fam}", dict(out, raw=j))
