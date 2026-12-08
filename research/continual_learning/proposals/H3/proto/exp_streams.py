"""E3/E5: H3 learners and baselines on >= 100-task streams through clr.core.run_stream.

Usage: exp_streams.py <stream> <learner> <seed>      (writes ../results/streams/<stream>__<learner>__<seed>.json)
       exp_streams.py --queue <n_workers>             (runs every missing combination, n_workers processes x 2 threads)
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))

from clr import streams as S  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap  # noqa: E402
from clr.core import BOUNDARIES, ORACLE, RunConfig, run_stream  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "streams")

STREAMS = {
    # name: (builder, run-config kwargs, lr)
    "facts": (lambda s: S.random_facts(100, 10, 64, 1, seed=s), dict(epochs=60, batch_size=32), 3e-3),
    "perm": (lambda s: S.digits_permuted(100, seed=s), dict(epochs=2, batch_size=32), 1e-3),
    "cig": (lambda s: S.gaussian_class_incremental(100, 2, 32, seed=s), dict(epochs=10, batch_size=32), 1e-3),
    "mech": (lambda s: S.mechanism_regression(100, 16, 2, 5, "onehot", seed=s), dict(epochs=15, batch_size=32), 1e-3),
    "comp": (lambda s: S.compositional_nonlinear(100, 8, 2, 8, 2, seed=s), dict(epochs=15, batch_size=32), 1e-3),
}

LEARNERS = ["ft", "fresh", "replay", "analytic", "nsp-exact", "nsp-probe", "nsp-gpm", "nsp-slot", "psp-oracle",
            "psp-ridge", "kns-ridge", "kns-oracle"]


def bases_bytes(in_dim: int, hidden=(256, 256), n_protected: int = 1000) -> int:
    dims = [in_dim] + list(hidden)
    return sum((d + 1) * min(d + 1, n_protected) * 8 for d in dims)


def build(stream_name: str, learner: str, seed: int, stream):
    from learners import H3Learner
    cls = stream.kind == "classification"
    out_dim = stream.out_dim
    lr = STREAMS[stream_name][2]
    common = dict(in_dim=stream.in_dim, out_dim=out_dim, classification=cls, seed=seed, lr=lr, hidden=(256, 256))
    setting = BOUNDARIES
    if learner == "ft":
        L = H3Learner(name="ft", **common)
    elif learner == "fresh":
        L = H3Learner(name="fresh", fresh=True, **common)
    elif learner == "replay":
        ybytes = 8 if cls else 8 * out_dim
        budget = bases_bytes(stream.in_dim) // (8 * stream.in_dim + ybytes)
        L = H3Learner(name=f"replay[{budget}]", replay_budget=budget, **common)
    elif learner == "analytic":
        L = AnalyticLearner(FeatureMap("relu", stream.in_dim, 1024, seed=seed), out_dim, lam=1.0, classification=cls,
                            name="analytic[relu1024]")
    elif learner == "nsp-exact":
        L = H3Learner(name="nsp-exact", protect="exact", protect_set="all", **common)
    elif learner == "nsp-probe":
        L = H3Learner(name="nsp-probe10", protect="exact", protect_set=10, **common)
    elif learner == "nsp-gpm":
        L = H3Learner(name="nsp-gpm.97", protect="gpm", eps_th=0.97, protect_set="all", **common)
    elif learner == "nsp-slot":
        c2 = {**common, "hidden": (512, 512)}
        L = H3Learner(name="nsp-slot[k16/512]", protect="slot", protect_set="all", kwta=16, **c2)
    elif learner in ("psp-oracle", "psp-ridge"):
        router = learner.split("-")[1]
        L = H3Learner(name=learner, key_kind="binary", router=router, **common)
        setting = ORACLE if router == "oracle" else BOUNDARIES
    elif learner in ("kns-oracle", "kns-ridge"):
        router = learner.split("-")[1]
        L = H3Learner(name=learner, key_kind="binary", router=router, protect="exact", protect_set=10, **common)
        setting = ORACLE if router == "oracle" else BOUNDARIES
    elif learner in ("kns-ridge-w1024", "nsp-probe-w1024"):
        c2 = {**common, "hidden": (1024, 1024)}
        kk = dict(key_kind="binary", router="ridge") if learner.startswith("kns") else {}
        L = H3Learner(name=learner, protect="exact", protect_set=10, **kk, **c2)
    elif learner in ("kns-ridge-m2", "nsp-probe-m2"):
        kk = dict(key_kind="binary", router="ridge") if learner.startswith("kns") else {}
        L = H3Learner(name=learner, protect="exact", protect_set=2, **kk, **common)
    elif learner == "evo-repair":
        from learners_repair import RepairLearner
        c2 = {k: v for k, v in common.items() if k != "hidden"}
        L = RepairLearner(name="evo-repair[256,1024]", hidden=(256, 1024), **c2)
    else:
        raise ValueError(learner)
    return L, setting


def run_one(stream_name: str, learner: str, seed: int) -> dict:
    import torch
    torch.set_num_threads(1)
    builder, rc, _ = STREAMS[stream_name]
    full = builder(seed)
    held = []
    if stream_name == "comp":
        full, held = S.split_heldout(full)
    L, setting = build(stream_name, learner, seed, full)
    cfg = RunConfig(seed=seed, eval_every=10, curve_points=4, max_eval=200, **rc)
    t0 = time.time()
    r = run_stream(L, full, setting, cfg)
    out = {"stream": stream_name, "learner": learner, "seed": seed, "setting": setting.label, "result": r.to_json()}
    if hasattr(L, "audit_report"):
        out["audit"] = L.audit_report()
        out["log"] = L.log
        if L.cfg["router"] == "ridge":
            out["routing_acc"] = L.routing_accuracy(full.tasks)
            if "mechanism" in full.tasks[0].meta:   # evaluator-only: a route is correct if its context saw the same mechanism
                mech = np.array([t.meta["mechanism"] for t in full.tasks])
                out["routing_acc_mechanism"] = float(np.mean([(mech[L.route(t.x_test)] == mech[i]).mean()
                                                              for i, t in enumerate(full.tasks)]))
    if held:
        sc = []
        for t in held:
            try:
                sc.append(t.score(L.predict(t.x_test)))
            except RuntimeError:
                sc.append(float("nan"))
        out["heldout_scores"] = sc
    # off-probe diagnostic: residual energy fraction of each old task's TEST activations outside the protected span
    if hasattr(L, "prot") and L.prot is not None and L.prot.mode != "slot":
        import torch as _t
        res = []
        for i, t in enumerate(full.tasks[::10]):
            ctx = (10 * i) if L.cfg["key_kind"] != "none" else None
            with _t.no_grad():
                _, ins = L.net.forward(t.x_test[:100], ctx, return_inputs=True)
            res.append([L.prot.residual_fraction(l, h) for l, h in enumerate(ins)])
        out["test_resid_frac_every10"] = res
    out["wall_s"] = time.time() - t0
    return out


def path_of(s, l, seed):
    return os.path.join(OUT, f"{s}__{l}__{seed}.json")


def queue(n_workers: int, streams=None, learners=None, seeds=(0, 1, 2)) -> None:
    os.makedirs(OUT, exist_ok=True)
    jobs = [(s, l, sd) for l in (learners or LEARNERS) for sd in seeds for s in (streams or STREAMS)
            if not os.path.exists(path_of(s, l, sd))
            and not (os.path.exists(path_of(s, l, sd) + ".log")
                     and time.time() - os.path.getmtime(path_of(s, l, sd) + ".log") < 3600)]  # in progress elsewhere
    print(len(jobs), "jobs", flush=True)
    running = []
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    while jobs or running:
        while jobs and len(running) < n_workers:
            s, l, sd = jobs.pop(0)
            lp = path_of(s, l, sd) + ".log"
            if os.path.exists(path_of(s, l, sd)) or (os.path.exists(lp) and time.time() - os.path.getmtime(lp) < 3600):
                continue                                            # done or running under another queue
            p = subprocess.Popen(["taskset", "-c", "48-55,96-103", sys.executable, __file__, s, l, str(sd)], env=env,
                                 stdout=open(path_of(s, l, sd) + ".log", "w"), stderr=subprocess.STDOUT)
            running.append((p, s, l, sd, time.time()))
        time.sleep(2)
        for item in list(running):
            p, s, l, sd, t0 = item
            if p.poll() is not None:
                running.remove(item)
                print(f"done {s} {l} {sd} rc={p.returncode} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--queue":
        n = int(sys.argv[2])
        st = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] != "all" else None
        le = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] != "all" else None
        queue(n, st, le)
    else:
        s, l, sd = sys.argv[1], sys.argv[2], int(sys.argv[3])
        os.makedirs(OUT, exist_ok=True)
        res = run_one(s, l, sd)
        with open(path_of(s, l, sd), "w") as f:
            json.dump(res, f)
        print("ok", s, l, sd, round(res["wall_s"], 1))
