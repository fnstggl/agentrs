"""Persistence: train a learner, pickle state_dict, terminate, rebuild in a FRESH process from config + state, compare
predictions (task-agnostic, routed) on every test set bitwise. Writes ../results/restart.json"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
OUT = os.path.join(HERE, "..", "results")


def child(path: str) -> None:
    import torch
    torch.set_num_threads(1)
    from learners import H3Learner
    d = pickle.load(open(path, "rb"))
    c = dict(d["state"]["cfg"])
    L = H3Learner(name=d["state"]["name"], **c)
    L.load_state_dict(d["state"])
    same, maxdiff = [], 0.0
    for x, ref in zip(d["xs"], d["preds"]):
        p = L.predict(x)
        same.append(bool(np.array_equal(p, ref)))
        maxdiff = max(maxdiff, float(np.abs(p - ref).max()))
    print(json.dumps({"all_bitwise": all(same), "n_sets": len(same), "max_abs_diff": maxdiff}))


def main():
    import torch
    torch.set_num_threads(1)
    from clr import streams as S
    from clr.core import BOUNDARIES, RunConfig, run_stream
    from learners import H3Learner
    res = []
    for seed in (0, 1, 2):
        st = S.gaussian_class_incremental(12, 2, 32, seed=seed)
        for kind in ("nsp-probe", "kns-ridge"):
            kw = dict(protect="exact", protect_set=10)
            if kind == "kns-ridge":
                kw.update(key_kind="binary", router="ridge")
            L = H3Learner(st.in_dim, st.out_dim, True, kind, seed=seed, **kw)
            run_stream(L, st, BOUNDARIES, RunConfig(seed=seed, epochs=10, eval_every=12, curve_points=1))
            xs = [t.x_test for t in st.tasks]
            preds = [L.predict(x) for x in xs]
            path = os.path.join(OUT, f"_restart_{kind}_{seed}.pkl")
            with open(path, "wb") as f:
                pickle.dump({"state": L.state_dict(), "xs": xs, "preds": preds}, f)
            out = subprocess.run([sys.executable, __file__, "--child", path], capture_output=True, text=True,
                                 env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            os.remove(path)
            r = json.loads(out.stdout.strip().splitlines()[-1])
            r.update(seed=seed, learner=kind, state_bytes=L.resources()["persistent_bytes"])
            res.append(r)
            print(r, flush=True)
    with open(os.path.join(OUT, "restart.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        main()
