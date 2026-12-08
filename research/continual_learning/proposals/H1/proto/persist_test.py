"""E6: persistence. state_dict -> file -> FRESH python process -> load -> predictions must be bit-identical (sha256 of
the float64 prediction bytes). Also checks resume-equivalence (train 10 tasks, save, reload in a fresh process, train 5
more; compare with uninterrupted training of 15 tasks) and batch-composition invariance of predictions.

usage: python persist_test.py              (parent: runs everything, writes results/E6_persistence.json)
       python persist_test.py child <name> <state.pkl> <probe.npy> <mode>   (internal)
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys

import common  # noqa: F401
import numpy as np

from clr.streams import compositional_nonlinear
from common import RESULTS, save_json
from hdam import (DenseExact, FDSketchRidge, HybridExact, KernelExact, RoutedBlockMemory, SparseWTAMemory)
from mlp_replay import MLPReplay

IN, OUT = 16, 2
MAKERS = {
    "dense_relu1024": lambda: DenseExact(IN, OUT, 1024, "relu", 1e-3, 0),
    "hybrid_dual_rff16384": lambda: HybridExact(IN, OUT, 16384, "rff", 1e-3, 0, force="dual"),
    "hybrid_primal_rff2048": lambda: HybridExact(IN, OUT, 2048, "rff", 1e-3, 0, force="primal"),
    "kernel_inf": lambda: KernelExact(IN, OUT, 1e-3),
    "routed_B64_b256": lambda: RoutedBlockMemory(IN, OUT, 6, 256, "relu", 1e-3, 0),
    "arrow_B16_b128_g256": lambda: RoutedBlockMemory(IN, OUT, 4, 128, "relu", 1e-3, 0, global_dim=256),
    "wta_cg_D16384_k32": lambda: SparseWTAMemory(IN, OUT, 16384, 32, 1e-2, 0, tol=1e-12),
    "fd_D2048_ell256": lambda: FDSketchRidge(IN, OUT, 2048, 256, "relu", 1e-3, 0),
    "mlp_replay": lambda: MLPReplay(IN, OUT, 128, 2, 1 << 20, iters=20, seed=0),
}


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, np.float64).tobytes()).hexdigest()


def tasks():
    return compositional_nonlinear(n_tasks=15, n_train=64, n_test=32, n_heldout=1, seed=3).tasks[:15]


def child(name, state_path, probe_path, mode):
    L = MAKERS[name]()
    with open(state_path, "rb") as f:
        L.load_state_dict(pickle.load(f))
    probe = np.load(probe_path)
    out = {"pred_sha": sha(L.predict(probe))}
    if mode == "resume":
        for t in tasks()[10:]:
            L.observe(t.x_train, t.y_train)
        out["resume_sha"] = sha(L.predict(probe))
    print(json.dumps(out))


def parent():
    tmp = os.path.join(RESULTS, "_persist_tmp")
    os.makedirs(tmp, exist_ok=True)
    ts = tasks()
    probe = np.concatenate([t.x_test for t in ts])
    probe_path = os.path.join(tmp, "probe.npy")
    np.save(probe_path, probe)
    res = []
    for name, mk in MAKERS.items():
        L = mk()
        for t in ts[:10]:
            L.observe(t.x_train, t.y_train)
        p = L.predict(probe)
        state_path = os.path.join(tmp, f"{name}.pkl")
        with open(state_path, "wb") as f:
            pickle.dump(L.state_dict(), f, protocol=5)
        file_bytes = os.path.getsize(state_path)
        # uninterrupted continuation
        for t in ts[10:]:
            L.observe(t.x_train, t.y_train)
        p_cont = L.predict(probe)
        # batch-composition: one-by-one vs full batch
        p_single = np.concatenate([L.predict(probe[i:i + 1]) for i in range(0, 64)])
        batch_bitwise = bool((p_single.view(np.int64) == p_cont[:64].view(np.int64)).all())
        env = dict(os.environ)
        cmd = [sys.executable, os.path.abspath(__file__), "child", name, state_path, probe_path, "resume"]
        o = subprocess.run(cmd, capture_output=True, text=True, env=env)
        try:
            c = json.loads(o.stdout.strip().splitlines()[-1])
        except Exception:
            c = {"error": o.stderr[-2000:]}
        rec = {"learner": name, "state_file_bytes": file_bytes,
               "resources_persistent_bytes": L.resources().get("persistent_bytes"),
               "reload_bit_identical": c.get("pred_sha") == sha(p),
               "resume_bit_identical": c.get("resume_sha") == sha(p_cont),
               "batch_composition_bit_identical": batch_bitwise,
               "max_abs_batch_diff": float(np.abs(p_single - p_cont[:64]).max()), "child": c}
        print(json.dumps({k: v for k, v in rec.items() if k != "child"}), flush=True)
        res.append(rec)
    save_json("E6_persistence.json", {"python": sys.version, "numpy": np.__version__,
                                      "threads": os.environ.get("OMP_NUM_THREADS"), "results": res})
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(*sys.argv[2:6])
    else:
        parent()
