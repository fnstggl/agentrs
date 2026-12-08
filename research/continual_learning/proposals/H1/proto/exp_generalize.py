"""E4/E5: generalisation (not memorisation) and retention vs feature dimension D, and vs a trained MLP + reservoir
replay at matched persistent memory.

Streams: comp    = compositional_nonlinear(T=100, n_heldout=20) with split_heldout (unseen combinations never trained)
         cigauss = gaussian_class_incremental(T=50, 2 classes/task, d=32)   (single head over 100 classes)
         digits  = digits_split (5 tasks, single head over 10 classes)
Hyper-parameters are chosen on stream seed 99 ("tune" group) and then frozen for evaluation seeds 0, 1, 2.

usage: python exp_generalize.py <stream> <group> [seeds]
       groups: tune | hybrid | kernel | routed | sketch | mlp
"""
from __future__ import annotations

import json
import os
import sys

import common  # noqa: F401
import numpy as np

from clr.streams import compositional_nonlinear, digits_split, gaussian_class_incremental, split_heldout
from common import RESULTS, continual_eval, save_json
from hdam import DenseExact, FDSketchRidge, HybridExact, KernelExact, RoutedBlockMemory, make_tpr
from mlp_replay import MLPReplay


def make_stream(name, seed):
    if name == "comp":
        st, held = split_heldout(compositional_nonlinear(n_tasks=100, n_train=64, n_test=128, n_heldout=20, seed=seed))
        return st, held, False
    if name == "cigauss":
        return gaussian_class_incremental(n_tasks=50, classes_per_task=2, in_dim=32, seed=seed), [], True
    if name == "digits":
        return digits_split(seed=seed), [], True
    raise ValueError(name)


def raw_bytes(st, cls):
    n = sum(len(t.x_train) for t in st.tasks)
    return 8 * n * (st.in_dim + (1 if cls else st.out_dim))


def tuned(stream):
    p = os.path.join(RESULTS, f"E4_tune_{stream}.json")
    with open(p) as f:
        return json.load(f)["best"]


def learners(stream, group, st, cls, seed):
    i, m = st.in_dim, st.out_dim
    out = []
    if group in ("hybrid", "kernel", "routed"):
        hp = tuned(stream)
        lam, sc = hp["hybrid"]["lam"], hp["hybrid"]["scale"]
    if group == "hybrid":
        for D in (256, 1024, 4096, 16384, 65536):
            out.append((f"rff-D{D}", lambda D=D: HybridExact(i, m, D, "rff", lam, seed, sc, cls)))
        if "relu" in hp:
            out.append(("relu-D4096", lambda: HybridExact(i, m, 4096, "relu", hp["relu"]["lam"], seed,
                                                           hp["relu"]["scale"], cls)))
    elif group == "kernel":
        out.append(("rbf-Dinf", lambda: KernelExact(i, m, lam, sc, cls)))
    elif group == "routed":
        for bits, b in ((4, 256), (6, 256), (8, 256)):
            out.append((f"routed-B{1 << bits}-b{b}",
                        lambda bits=bits, b=b: RoutedBlockMemory(i, m, bits, b, "rff", lam, seed, sc, cls)))
        out.append(("arrow-B64-b256-g1024",
                    lambda: RoutedBlockMemory(i, m, 6, 256, "rff", lam, seed, sc, cls, global_dim=1024)))
    elif group == "tpr":       # compositional structured features (comp stream only: u = [x (8), c (8)])
        hp = tuned(stream)["hybrid"]
        for dx in (128, 512):
            for lam_t in (hp["lam"], 1e-3):
                out.append((f"tpr-dx{dx}-lam{lam_t:g}", lambda dx=dx, lam_t=lam_t: make_tpr(i, m, 8, dx, "rff", lam_t, seed,
                                                                                      hp["scale"], cls)))
    elif group == "sketch":
        hp = tuned(stream)["hybrid"]
        out.append(("rff-D4096-exact", lambda: DenseExact(i, m, 4096, "rff", hp["lam"], seed, hp["scale"], cls)))
        for ell in (64, 256, 1024):
            out.append((f"rff-D4096-fd{ell}", lambda ell=ell: FDSketchRidge(i, m, 4096, ell, "rff", hp["lam"], seed,
                                                                         hp["scale"], cls)))
    elif group == "mlp":
        hp = tuned(stream)["mlp"]
        par_bytes = 12 * MLPReplay(i, m, hp["hidden"], 2).resources()["n_params_total"]   # fp32 params + Adam m, v
        full = raw_bytes(st, cls) // 2 + par_bytes + 1024       # fp32 buffer holding ALL training data
        tight = raw_bytes(st, cls) // 20 + par_bytes            # buffer holding 10% of the data
        for tag, bud in (("full", full), ("tight10pct", tight)):
            out.append((f"mlp-replay-{tag}", lambda bud=bud: MLPReplay(i, m, hp["hidden"], 2, bud, hp["lr"], hp["iters"],
                                                                        64, cls, seed)))
    return out


def tune(stream):
    st, held, cls = make_stream(stream, 99)
    i, m = st.in_dim, st.out_dim
    res = {"hybrid": [], "relu": [], "mlp": []}

    def score(r):
        return r["acc_final"] + (r["heldout_final"] if held else 0.0)

    grid = [("hybrid", sc, lam, 1024) for sc in (0.5, 1.0, 2.0) for lam in (1e-3, 1e-2, 1e-1, 1.0)]
    if stream != "comp":
        grid += [("relu", 1.0, lam, 4096) for lam in (1e-2, 1e-1, 1.0, 10.0)]
    for kind, sc, lam, Dt in grid:
        if True:
            if True:   # primal is the cheaper exact route at D = 1024 (identical predictions up to fp, E0)
                L = HybridExact(i, m, Dt, "rff" if kind == "hybrid" else "relu", lam, 99, sc, cls,
                                force="primal" if Dt <= 1024 else None)
                r = continual_eval(L, st.tasks, held, eval_every=len(st.tasks), diag=False)
                res[kind].append({"scale": sc, "lam": lam, "acc": r["acc_final"], "held": r["heldout_final"],
                                  "obj": score(r)})
                print(kind, sc, lam, round(r["acc_final"], 4), round(r["heldout_final"], 4), flush=True)
    for hidden in (256,):
        for lr in (1e-3, 3e-3):
            for iters in (20, 100):
                L = MLPReplay(i, m, hidden, 2, raw_bytes(st, cls) + (1 << 21), lr, iters, 64, cls, 99)
                r = continual_eval(L, st.tasks, held, eval_every=len(st.tasks), diag=False)
                res["mlp"].append({"hidden": hidden, "lr": lr, "iters": iters, "acc": r["acc_final"],
                                   "held": r["heldout_final"], "obj": score(r)})
                print("mlp", hidden, lr, iters, round(r["acc_final"], 4), round(r["heldout_final"], 4), flush=True)
    best = {k: max(v, key=lambda d: d["obj"]) for k, v in res.items() if v}
    save_json(f"E4_tune_{stream}.json", {"grid": res, "best": best, "tuning_seed": 99, "note": "rff tuned at D=1024 (normalised features: lam transfers across D); relu at D=4096"})
    print("best", best)


def main():
    stream, group = sys.argv[1], sys.argv[2]
    if group == "tune":
        return tune(stream)
    seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
    path = f"E4_{stream}_{group}.json"
    lock = os.path.join(RESULTS, path + ".lock")
    if os.path.exists(lock):
        try:
            os.kill(int(open(lock).read().strip()), 0)
            print("another process is running", path, "- exiting", flush=True)
            return
        except (OSError, ValueError):
            pass
    with open(lock, "w") as f:
        f.write(str(os.getpid()))
    out = []
    if os.path.exists(os.path.join(RESULTS, path)):          # resumable: keep finished (seed, config) entries
        with open(os.path.join(RESULTS, path)) as f:
            out = json.load(f)
    done = {(r["seed"], r["config"]) for r in out}
    for seed in seeds:
        st, held, cls = make_stream(stream, seed)
        for name, mk in learners(stream, group, st, cls, seed):
            if (seed, name) in done:
                print("skip (done)", seed, name, flush=True)
                continue
            L = mk()
            big = getattr(L, "D", 0) >= 16384 and not isinstance(L, RoutedBlockMemory)
            ev = max(1, len(st.tasks) // (4 if big else 10))
            r = continual_eval(L, st.tasks, held, eval_every=ev, diag=not big)   # big dense D: checkpoints only
            r.update({"config": name, "seed": seed, "stream": stream})
            out.append(r)
            print(f"{stream} s{seed} {name}: acc_final={r['acc_final']:.4f} min={r['acc_final_min']:.4f} "
                  f"held={r['heldout_final']:.4f} learn={r['learning_acc']:.4f} forg_max={r['forgetting_max']:.4f} "
                  f"bytes={r['resources'].get('persistent_bytes')} t={r['wall_s']:.0f}s rss={r['peak_rss_gb']:.2f}GB",
                  flush=True)
            save_json(path, out)
    os.remove(lock)


if __name__ == "__main__":
    main()
