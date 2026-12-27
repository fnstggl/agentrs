"""The strongest rules without eyes for training researchers: AdamW grid and an evolutionary search over all 12 numbers, selected on 16 sets of practice recipients and on practice problems,
then judged on the same recipients as the editors. python opponents3.py FAMILY"""
import json
import sys
import time

import numpy as np

from headroom import LRS
from prepare import Bench
from swm2.fleet import engine as F, pool as PO, records as RD
from swm2.investigation import rule as R, sources as S

if __name__ == "__main__":
    fam, t0, r = sys.argv[1], time.time(), S.rng("fleet opponents3", sys.argv[1])
    F.FAST["on"] = True
    pool = PO.Pool("practice")
    practice, dev = Bench(fam, pool, pool, salt="search"), Bench(fam, pool, PO.Pool("near"))

    def score(Z, b):
        d = b.rules(Z)
        return np.array([d["young"].mean(1), d["mature"].mean(1)]).T
    A = [R.inverse(lr=l, wd=1e-4).numpy() for l in LRS] + [np.array(RD.load(f"opponents_{fam}")["universal"])]
    A += [r.uniform(-1, 1, R.D) for _ in range(16 - len(A))]
    Z, V = list(A), score(A, practice)
    for k in range(6):
        top = np.argsort(V.mean(1))[:6]
        new = [np.clip(Z[top[i % 6]] + r.normal(0, (0.4, 0.3, 0.3, 0.2, 0.15, 0.1)[k], R.D), -1.25, 1.25) for i in range(8)]
        Z, V = Z + new, np.concatenate([V, score(new, practice)])
        print(fam, k, "best", round(float(V.mean(1).min()), 4), "adamw", round(float(V[:len(LRS)].mean(1).min()), 4), round(time.time() - t0), "s", flush=True)
    b, lr = int(V.mean(1).argmin()), int(V[:len(LRS)].mean(1).argmin())
    J = score([Z[lr], Z[b]] + A[:len(LRS)] + A[-5:], dev)
    before = [float(dev.before[:, :3].mean()), float(dev.before[:, 3].mean())]
    out = {"adamw": LRS[lr], "searched": np.asarray(Z[b], float).tolist(), "tries": len(Z), "before": before, "judged": {"adamw": J[0].tolist(), "searched": J[1].tolist(), "grid": {str(l): x.tolist() for l, x in zip(LRS, J[2:])}}, "wall_s": round(time.time() - t0)}
    print(json.dumps(out["judged"]), "before", before, flush=True)
    RD.save(f"opponents3_{fam}", out)
