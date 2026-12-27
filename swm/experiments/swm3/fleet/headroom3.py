"""Headroom one level up: 64 fixed rules train the same researchers. How much does the rule matter there, and is one step size right for young and mature recipients?
python headroom3.py WIDTH STEPS [MATURE_STEPS]"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headroom import LRS, rules  # noqa: E402
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC  # noqa: E402
from swm2.investigation import rule as R  # noqa: E402

if __name__ == "__main__":
    width, M, old = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0
    F.FAST["on"] = os.environ.get("FAST", "1") == "1"
    u = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "investigation", "runs", "researcher_rules.json")))["universal"]
    pool, dev, t0 = PO.Pool("practice"), PO.Pool("near"), time.time()
    Z, c, w = rules(64, u, "cuda"), F.Controller(width), RC.World()
    th = c.fresh("headroom3").expand(64, -1)
    if old:
        th = RC.course(F.fixed(R.inverse(lr=1e-3, wd=1e-4).cuda()), RC.Pupils(c, th, [("headroom3 old",)] * 64, w, pool, old), old)["P"]
    q = RC.Pupils(c, th, [("headroom3",)] * 64, w, pool, M)
    before = RC.evaluate(c.bind(th[:1]), dev, ["headroom3"], "short", 4, 256).mean()
    s = RC.course(F.fixed(Z), q, M)
    A = torch.cat([RC.evaluate(c.bind(s["P"][i:i + 16]), dev, ["headroom3"] * 16, "short", 4, 256) for i in range(0, 64, 16)]).cpu().numpy()
    m = np.nan_to_num(A.mean(1), nan=9)
    o = np.argsort(m)
    out = {"width": width, "steps": M, "mature": old, "before": round(float(before), 4), "adamw": {str(l): round(float(x), 4) for l, x in zip(LRS, m)}, "universal": round(float(m[len(LRS)]), 4),
           "best_other": [[int(i), round(float(m[i]), 4)] for i in o[:6]], "median_other": round(float(np.median(m[len(LRS):])), 4), "wall_s": round(time.time() - t0, 1)}
    print(json.dumps(out), flush=True)
    RD.save(f"headroom3_{width}_{M}_{old}", dict(out, all=m.tolist(), rules=Z.cpu().tolist()))
