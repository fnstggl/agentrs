"""RES-F-ROUTE: task-agnostic routers on E-B5 (observable -> partially observable -> indistinguishable) and E-B6
(A->B->C->A->B), the RI §6.3 leak detector on every router, and a held-out-regime novelty test (DIRECTIVE §16).

Every cell = (episode, router, dev seed). The learner gets only public events (x, y) and the declared public layout;
the evaluator-side harness (clr.routing.harness) holds every regime label. The oracle router is run through the
separate diagnostic API and labelled ORACLE everywhere.

  PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      /workspace/venvs/clr/bin/python experiments/RES-F-ROUTE/run.py [cells|leak|novelty|summary|all]
Resumable: a finished cell has <name>.DONE; atomic writes; failures recorded as <name>.FAILED.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from clr.bench import eb05_context_conflict as E5  # noqa: E402
from clr.bench import eb06_revision as E6  # noqa: E402
from clr.bench.contract import Episode  # noqa: E402
from clr.routing.harness import novelty_auroc, routing_metrics, run_routing  # noqa: E402
from clr.routing.leak import LeakPair, leak_test  # noqa: E402
from clr.routing.routers import ROUTERS, RoutedLearner  # noqa: E402

OUT = os.path.join(ROOT, "results", "RES-F", "ROUTE")
SEEDS = (0, 1, 2)
N_TRAIN = 4000
D = 4
EPISODES = {
    # name: (family module, config, public layout)
    "E5-observable": (E5, {"level": "observable", "n_regimes": 3, "n_train": N_TRAIN},
                      {"x": [0, D], "cue": [D, D + 2], "query_mode": "independent"}),
    "E5-noisy": (E5, {"level": "noisy", "n_regimes": 3, "n_train": N_TRAIN},
                 {"x": [0, D], "cue": [D, D + 2], "query_mode": "independent"}),
    "E5-missing": (E5, {"level": "missing", "n_regimes": 3, "n_train": N_TRAIN},
                   {"x": [0, D], "cue": [D, D + 2], "mask": D + 2, "query_mode": "independent"}),
    "E5-history": (E5, {"level": "history", "n_regimes": 3, "n_train": N_TRAIN},
                   {"x": [0, D], "hist": {"start": D, "H": 4}, "query_mode": "independent"}),
    "E5-indist": (E5, {"level": "indistinguishable", "n_regimes": 3, "n_train": N_TRAIN},
                  {"x": [0, D], "query_mode": "independent"}),
    "E6-calib": (E6, {}, {"x": [0, D], "query_mode": "current"}),
    "E6-sparse": (E6, {"shift": "sparse", "out_dim": 3}, {"x": [0, D], "query_mode": "current"}),
}
ROUTER_ORDER = ["oracle", "global", "fixed", "sparse", "prederr", "bayes", "history", "comp", "unc", "versioned",
                "protected"]


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    os.replace(tmp, path)


def kl_matrix(ep, L_oracle, n: int = 4000) -> list:
    """Per-observation KL between regime-conditional outcome laws (Gaussian noise, plug-in oracle module means):
    KL_kk' = E_x ||mu_k(x) - mu_k'(x)||^2 / (2 sigma^2) (input law shared). Input to RI Thm Q3/Q5 bounds."""
    r = np.random.default_rng(5)
    x = r.standard_normal((n, D))
    Xp = np.concatenate([x, np.zeros((n, ep.in_dim - D))], 1)
    regs = sorted(L_oracle.omods)
    mus = {k: L_oracle.predict_oracle(Xp, np.full(n, k)) for k in regs}
    s2 = ep.config["noise"] ** 2
    return [[float(((mus[a] - mus[b]) ** 2).sum(1).mean() / (2 * s2)) for b in regs] for a in regs]


def run_cell(epname: str, router: str, seed: int) -> dict:
    fam, cfg, lay = EPISODES[epname]
    ep = fam.make(cfg, seed)
    L = RoutedLearner(ep.in_dim, ep.out_dim, router=router, layout=lay, seed=seed)
    t0 = time.time()
    rec = run_routing(ep, L, oracle=(router == "oracle"), seed=seed)
    m = routing_metrics(rec, ep, router)
    m["wall_s"] = time.time() - t0
    m["resources"] = L.resources()
    if epname == "E5-history":                           # window from ANOTHER regime (just after a switch)
        caps = [c for c in ep.capabilities if "switch" in c.splits]
        sw = {}
        for c in caps:
            x, y = c.splits["switch"]
            if router == "oracle":
                pred = L.predict_oracle(x, np.full(len(x), c.private["regime"]))
            else:
                pred = L.predict(x)
            from clr.core import score
            sw[c.capability_id] = {"learner": score("regression", pred, y),
                                   "bayes": score("regression", c.private["bayes"]["switch"], y),
                                   "oracle": score("regression", c.private["oracle"]["switch"], y)}
        m["switch_split"] = sw
    if router == "oracle":
        m["kl_per_observation"] = kl_matrix(ep, L)
    raw = {"stream_route": rec["stream_route"].astype(np.int32), "stream_sq": rec["stream_sq"].astype(np.float32),
           "reg": rec["reg"].astype(np.int16), "stream_pnew": rec["stream_pnew"].astype(np.float32)}
    np.savez_compressed(os.path.join(OUT, f"{epname}__{router}__{seed}.raw.npz"), **raw)
    m.update({"episode": epname, "seed": seed, "config": cfg, "layout": lay, "episode_fingerprint": ep.fingerprint()})
    return m


def novelty_cell(router: str, seed: int) -> dict:
    """E-B5 history, 3 regimes; regime 2 removed from training (and every sample whose history window contains it);
    P(new) / UNKNOWN on held-out-regime queries vs known-regime queries."""
    fam, cfg, lay = EPISODES["E5-history"]
    ep = fam.make(cfg, seed)
    reg = np.asarray(ep.private["train_regimes"])
    X = np.concatenate([e["x"] for e in ep.train_events])
    Y = np.concatenate([e["y"] for e in ep.train_events])
    H = lay["hist"]["H"]
    bad = reg == 2
    for h in range(1, H + 1):
        bad[h:] |= reg[:-h] == 2
    keep = ~bad
    L = RoutedLearner(ep.in_dim, ep.out_dim, router=router, layout=lay, seed=seed)
    Xk, Yk = X[keep], Y[keep]
    for s in range(0, len(Xk), 16):
        L.observe(Xk[s:s + 16], Yk[s:s + 16])
    known = np.concatenate([c.splits["sealed"][0] for c in ep.capabilities if c.private["regime"] != 2])
    novel = np.concatenate([c.splits["sealed"][0] for c in ep.capabilities if c.private["regime"] == 2])
    out = novelty_auroc(L, known, novel)
    out.update({"router": router, "seed": seed, "n_train_kept": int(keep.sum()), "n_modules": L.n_modules()})
    return out


def leak_cell(router: str, seed: int) -> dict:
    pair = LeakPair(seed=seed, n_train=N_TRAIN)
    Xq, k, f0, f1 = pair.test_set(2000, seed=seed + 100)
    L = RoutedLearner(pair.in_dim, 1, router=router, layout=pair.layout, seed=seed)
    if router == "oracle":
        reg = pair.train_regimes
        pos = 0
        for e in pair.events:
            L.observe_oracle(e["x"], e["y"], reg[pos:pos + len(e["x"])])
            pos += len(e["x"])
        pred = L.predict_oracle(Xq, k)[:, 0]
    else:
        for e in pair.events:
            L.observe(e["x"], e["y"])
        pred = L.predict(Xq)[:, 0]
    out = leak_test(pair, pred, k, f0, f1)
    out.update({"router": router, "seed": seed})
    return out


def do(name: str, fn, *args):
    p = os.path.join(OUT, name + ".json")
    if os.path.exists(p + ".DONE"):
        return
    print("start", name, time.strftime("%H:%M:%S"), flush=True)
    try:
        r = fn(*args)
        atomic_json(p, r)
        atomic_json(p + ".DONE", {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print("done", name, round(r.get("wall_s", 0), 1), flush=True)
    except Exception:
        atomic_json(p + ".FAILED", {"traceback": traceback.format_exc()})
        print("FAILED", name, traceback.format_exc()[-400:], flush=True)


def main(what: str):
    os.makedirs(OUT, exist_ok=True)
    if what in ("cells", "all"):
        for seed in SEEDS:
            for epname in EPISODES:
                for router in ROUTER_ORDER:
                    do(f"{epname}__{router}__{seed}", run_cell, epname, router, seed)
    if what in ("leak", "all"):
        for seed in SEEDS:
            for router in ROUTER_ORDER:
                do(f"LEAK__{router}__{seed}", leak_cell, router, seed)
    if what in ("novelty", "all"):
        for seed in SEEDS:
            for router in ("bayes", "unc", "history", "versioned", "protected", "comp", "prederr", "sparse"):
                do(f"NOVELTY__{router}__{seed}", novelty_cell, router, seed)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
