"""ADV-EMP (Round 4) check of REX's persistence claim G5 / P11a (reviews/R3/SYN-SIMPLE/DESIGN.md §2 G5, §5 P11a) on the
design's own prototype (reviews/R3/SYN-SIMPLE/checks/rex2.py, read-only).

The prototype's `load_state_dict` raises NotImplementedError and its `state_dict()` returns only {work, dep, ctx}
(rex2.py, end of class REX2). DESIGN.md §1.1 lists the persistent state S_t as encoders + Adam moments, psi, the
readout library (A, B, W, counters, sigma^2, CUSUM state, last-used), Lambda, the archive with HT weights, the
validation slice, P, the manifest, and the RNG states. This check measures what is lost when a process restarts from
the prototype's declared state, against two references:
  ref       no restart: one process observes events 0..T1-1, then T1..T2-1
  full      process 1 pickles the WHOLE Python object at T1 (positive control: everything, incl. RNG + Adam + archive);
            a fresh process loads it and continues
  declared  a fresh process builds REX2 with the same constructor arguments and copies in exactly what
            state_dict() returned (work, dep, ctx) — the most faithful reload the prototype's declared state allows
Stream: REX-C (K_max = 4) on a two-regime switching world (regimes alternate every 60 events, no cue) so that the
current context, the CUSUM window and the archive all matter. d = 8, k = 1, b = 16, dev seed 501. 1 thread.

    PYTHONPATH=src taskset -c 50 env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-EMP_on_REX_persist.py
Output: reviews/R4/checks/ADV-EMP_out/persist.json
"""
from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-SIMPLE", "checks"))
OUT = os.path.join(HERE, "ADV-EMP_out")
TMP = os.path.join(OUT, "persist_tmp")
os.makedirs(TMP, exist_ok=True)
SEED, T1, T2, D_IN, B = 501, 250, 450, 8, 16
KW = dict(H=64, K_max=4, M=2000, lr=3e-3, steps=4, lam_phi=0.1, lam_x=1e-8, commit_every=50, seed=SEED)


def world():
    r = np.random.default_rng(SEED)
    fs = []
    for k in range(2):
        rr = np.random.default_rng(SEED + 1000 * k)
        w = rr.standard_normal(D_IN) / (2 * math.sqrt(D_IN))
        U = rr.standard_normal((8, D_IN))
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        p, a = rr.uniform(0, 2 * np.pi, 8), rr.standard_normal(8) * 0.5
        fs.append((w, U, p, a))
    ev = []
    for t in range(T2):
        X = r.standard_normal((B, D_IN))
        w, U, p, a = fs[(t // 60) % 2]
        Y = (X @ w + np.sin(2 * X @ U.T + p) @ a)[:, None] + 0.05 * r.standard_normal((B, 1))
        ev.append((X.astype(np.float32), Y.astype(np.float32)))
    probe = np.random.default_rng(SEED + 7).standard_normal((500, D_IN)).astype(np.float32)
    return ev, probe


def child(mode):
    import torch
    torch.set_num_threads(1)
    from rex2 import REX2
    ev, probe = world()
    out = {}
    if mode == "ref":
        L = REX2(D_IN, 1, "regression", **KW)
        for x, y in ev[:T1]:
            L.observe(x, y)
        out["pred_T1"] = L.predict(probe)
        with open(os.path.join(TMP, "full.pkl"), "wb") as fh:
            pickle.dump(L, fh)
        sd = L.state_dict()
        with open(os.path.join(TMP, "declared.pkl"), "wb") as fh:
            pickle.dump(sd, fh)
        out["cur_T1"] = L.cur
        out["contexts_T1"] = len(L.ctx)
        out["archive_rows_T1"] = int(L.size)
        out["declared_keys"] = sorted(sd.keys())
        out["declared_ctx_keys"] = sorted(sd["ctx"][0].keys()) if sd["ctx"] else []
        out["object_attrs_not_in_declared"] = sorted(k for k in vars(L) if k not in ("work", "dep", "ctx"))
    elif mode == "full":
        with open(os.path.join(TMP, "full.pkl"), "rb") as fh:
            L = pickle.load(fh)
        out["pred_T1"] = L.predict(probe)
    elif mode == "declared":
        with open(os.path.join(TMP, "declared.pkl"), "rb") as fh:
            sd = pickle.load(fh)
        L = REX2(D_IN, 1, "regression", **KW)
        L.work.load_state_dict({k: torch.as_tensor(v) for k, v in sd["work"].items()})
        L.dep.load_state_dict({k: torch.as_tensor(v) for k, v in sd["dep"].items()})
        L.ctx = [dict(C) for C in sd["ctx"]]
        out["pred_T1"] = L.predict(probe)
    else:
        raise ValueError(mode)
    for x, y in ev[T1:]:
        L.observe(x, y)
    out["pred_T2"] = L.predict(probe)
    out["commits"] = L.log["commits"]
    out["spawns"] = L.log["spawns"]
    out["cur_T2"] = L.cur
    out["preq_note"] = "predictions on a fixed 500-point probe"
    np.savez(os.path.join(TMP, f"{mode}.npz"), pred_T1=out.pop("pred_T1"), pred_T2=out.pop("pred_T2"))
    with open(os.path.join(TMP, f"{mode}.json"), "w") as fh:
        json.dump(out, fh, default=int)


def main():
    env = dict(os.environ)
    for mode in ("ref", "full", "declared"):
        subprocess.run([sys.executable, os.path.abspath(__file__), "--child", mode], check=True, env=env)
    res = {}
    ref = np.load(os.path.join(TMP, "ref.npz"))
    for mode in ("ref", "full", "declared"):
        z = np.load(os.path.join(TMP, f"{mode}.npz"))
        info = json.load(open(os.path.join(TMP, f"{mode}.json")))
        res[mode] = {**info,
                     "bitwise_equal_at_T1": bool(np.array_equal(z["pred_T1"], ref["pred_T1"])),
                     "max_abs_diff_at_T1": float(np.max(np.abs(z["pred_T1"] - ref["pred_T1"]))),
                     "bitwise_equal_at_T2": bool(np.array_equal(z["pred_T2"], ref["pred_T2"])),
                     "max_abs_diff_at_T2": float(np.max(np.abs(z["pred_T2"] - ref["pred_T2"]))),
                     "rms_ref_T2": float(np.sqrt(np.mean(ref["pred_T2"] ** 2)))}
    path = os.path.join(OUT, "persist.json")
    with open(path + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(path + ".tmp", path)
    for m, r in res.items():
        print(m, {k: v for k, v in r.items() if k not in ("object_attrs_not_in_declared",)})
    print("attrs outside declared state:", res["ref"]["object_attrs_not_in_declared"])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        main()
