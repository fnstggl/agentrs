"""RET-G: numerical illustrations of the retention theorems (theory/RETENTION_GUARANTEES.md).

E0  zero-failure sample sizes for a claimed per-query failure rate p (why 12 nines cannot come from benchmarks)
E1  ridge: incompatible tasks on the same inputs — joint-equivalent learner, task 1 necessarily forgotten
E2  ridge: compatible random facts beyond capacity — joint-equivalent learner, task 0 degrades as tasks arrive
E3  ridge: realisable shared linear map — task-0 outputs change (never bitwise retained) but the score improves
E4  ridge: disjoint feature supports — bitwise retention in floating point; one shared bias feature breaks it
E5  null-space updates in a 3-layer MLP over 200 sequential updates: dense projection (tolerance-exact, error
    accumulates), support-disjoint (bitwise), projected-gradient + Adam (not retained), projected Adam step
E6  routing: frozen expert + re-fitted nearest-centroid router vs refinement routing (retention/plasticity cost)
E7  softmax gating: when does adding an expert leave old gate values bit-identical?

Run: PYTHONPATH=src python results/retention/retention_examples.py --out results/retention/examples.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")
sys.path.insert(0, SRC)

from clr import streams  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap, ridge_joint  # noqa: E402
from clr.verify import RetentionVerifier, Tolerance, array_digest, ulp_distance  # noqa: E402


def e0_sample_sizes() -> dict:
    rows = []
    for p in (1e-3, 1e-6, 1e-7, 1e-9, 1e-12):
        for alpha in (0.05, 0.01):
            n = math.ceil(math.log(alpha) / math.log1p(-p))
            rows.append({"p": p, "confidence": 1 - alpha, "n_zero_failure_trials": n,
                         "rule_of_thumb": -math.log(alpha) / p,
                         "days_at_1e6_per_s": n / 1e6 / 86400, "days_at_1e9_per_s": n / 1e9 / 86400})
    best = [{"n_distinct_inputs": N, "best_95pct_upper_bound": 1 - 0.05 ** (1 / N),
             "nines": -math.log10(1 - 0.05 ** (1 / N))} for N in (1e3, 1e4, 1e5, 1e6)]
    deff = [{"cluster_size": m, "icc": icc, "design_effect": 1 + (m - 1) * icc,
             "n_needed_for_1e-12": math.ceil(-math.log(0.05) / 1e-12 * (1 + (m - 1) * icc))}
            for m, icc in ((10, 0.1), (100, 0.1), (100, 0.5), (1000, 0.01))]
    return {"zero_failure": rows, "finite_benchmark": best, "clustered": deff}


def r2(pred, y):
    return 1.0 - float(((pred - y) ** 2).mean()) / float(((y - y.mean(0)) ** 2).mean())


def e1_incompatible() -> dict:
    r = np.random.default_rng(0)
    x = r.uniform(1, 2, (200, 1))
    L = AnalyticLearner(FeatureMap("identity", 1, 1, bias=True), 1, lam=1e-3)
    L.observe(x, x)
    before = r2(L.predict(x), x)
    L.observe(x, -x)
    Wj = ridge_joint(L.fmap(np.vstack([x, x])), np.vstack([x, -x]), 1e-3)
    return {"task1_r2_after_task1": before, "task1_r2_after_task2": r2(L.predict(x), x),
            "max_abs_W_incremental_minus_joint": float(np.abs(L.stats.W - Wj).max()),
            "note": "same inputs, opposite targets: no function of x fits both; joint ridge averages them"}


def e2_capacity() -> dict:
    s = streams.random_facts(n_tasks=20, facts_per_task=8, in_dim=64, seed=1)
    L = AnalyticLearner(FeatureMap("identity", 64, 64, bias=True), 1, lam=1e-6)
    t0 = s.tasks[0]
    curve = []
    Zs, Ys = [], []
    for t in s.tasks:
        L.observe(t.x_train, t.y_train)
        Zs.append(t.x_train)
        Ys.append(t.y_train)
        Wj = ridge_joint(L.fmap(np.vstack(Zs)), np.vstack(Ys), 1e-6)
        curve.append({"after_task": t.task_id, "facts_seen": 8 * (t.task_id + 1),
                      "task0_r2": r2(L.predict(t0.x_test), t0.y_test),
                      "joint_task0_r2": r2(L.fmap(t0.x_test) @ Wj, t0.y_test),
                      "max_abs_pred_incremental_minus_joint": float(np.abs(L.predict(t0.x_test)
                                                                         - L.fmap(t0.x_test) @ Wj).max())})
    return {"stream": s.name, "capacity_note": "65 features (64 + bias): exact interpolation up to 65 facts",
            "curve": curve}


def e3_realisable() -> dict:
    s = streams.linear_subspaces(n_tasks=12, in_dim=32, out_dim=2, sub_dim=4, noise=0.05, seed=2)
    L = AnalyticLearner(FeatureMap("identity", 32, 32, bias=True), 2, lam=1.0)
    L.observe(s.tasks[0].x_train, s.tasks[0].y_train)
    ver = RetentionVerifier()
    ver.register("task0", L, s.tasks[0].x_test)
    rows = [{"after_task": 0, "task0_r2": r2(L.predict(s.tasks[0].x_test), s.tasks[0].y_test),
             "task0_bitwise_retained": 128}]
    for t in s.tasks[1:]:
        L.observe(t.x_train, t.y_train)
        c = ver.verify(L).check("task0")
        rows.append({"after_task": t.task_id, "task0_r2": r2(L.predict(s.tasks[0].x_test), s.tasks[0].y_test),
                     "task0_bitwise_retained": c.n_bitwise_equal, "task0_max_abs_output_change": c.max_abs})
    return {"stream": s.name, "rows": rows,
            "note": "one global linear map: outputs on task 0 move (toward the truth); score retained/improved"}


def e4_disjoint() -> dict:
    out = {}
    r = np.random.default_rng(5)
    d, k = 96, 16
    for bias in (False, True):
        L = AnalyticLearner(FeatureMap("identity", d, d, bias=bias), 3, lam=0.5)
        X1 = np.zeros((300, d))
        X1[:, :k] = r.standard_normal((300, k))
        L.observe(X1, r.standard_normal((300, 3)))
        ver = RetentionVerifier()
        ver.register("t1", L, X1[:100])
        worst = 0.0
        n_bit = []
        for j in range(1, 6):                          # five further tasks on disjoint coordinate blocks
            X2 = np.zeros((300, d))
            X2[:, j * k:(j + 1) * k] = r.standard_normal((300, k))
            L.observe(X2, r.standard_normal((300, 3)) + 3.0 * j)
            c = ver.verify(L).check("t1")
            n_bit.append(c.n_bitwise_equal)
            worst = max(worst, c.max_abs)
        out[f"bias={bias}"] = {"bitwise_retained_after_each_task_of_100": n_bit, "max_abs_change": worst}
    return out


class MLP3:
    def __init__(self, r, sizes):
        self.W = [r.standard_normal((a + 1, b)) / math.sqrt(a) for a, b in zip(sizes[:-1], sizes[1:])]
        for W in self.W[:-1]:
            W[-1] = -0.3 + 0.1 * r.standard_normal(W.shape[1])     # negative biases: some units are dead

    def acts(self, x):
        hs = []
        h = x
        for i, W in enumerate(self.W):
            ha = np.hstack([h, np.ones((len(h), 1))])
            hs.append(ha)
            h = ha @ W
            if i < len(self.W) - 1:
                h = np.maximum(0.0, h)
        return h, hs

    def predict(self, x):
        return self.acts(x)[0]

    def state_dict(self):
        return {f"W{i}": W for i, W in enumerate(self.W)}

    def grads(self, x, y):
        out, hs = self.acts(x)
        g = 2 * (out - y) / len(x)
        gs = [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            gs[i] = hs[i].T @ g
            if i:
                g = (g @ self.W[i][:-1].T) * (hs[i][:, :-1] > 0)
        return gs


def e5_nullspace(steps: int = 200) -> dict:
    res = {}
    sizes = [24, 64, 64, 4]
    for mode in ("dense_projected_displacement", "support_disjoint", "projected_gradient_then_adam",
                 "adam_then_projected_displacement", "unconstrained_sgd"):
        r = np.random.default_rng(11)
        m = MLP3(r, sizes)
        Xp = r.standard_normal((12, sizes[0]))
        if mode == "support_disjoint":
            Xp[:, 16:] = 0.0
        ver = RetentionVerifier()
        ver.register("old", m, Xp, tolerance=Tolerance(atol=1e-9))
        _, hs = m.acts(Xp)
        P = []
        masks = []
        for H in hs:
            _, s, vt = np.linalg.svd(H, full_matrices=True)
            N = vt[(s > s.max() * 1e-12).sum():].T
            P.append(N @ N.T)
            masks.append((H == 0).all(axis=0).astype(np.float64)[:, None])   # rows whose input is exactly 0
        mom = [np.zeros_like(W) for W in m.W]
        vel = [np.zeros_like(W) for W in m.W]
        Xn = r.standard_normal((64, sizes[0]))
        Yn = r.standard_normal((64, sizes[-1]))
        drift, nbit = [], []
        lr = 1e-2
        for t in range(1, steps + 1):
            gs = m.grads(Xn, Yn)
            for i, g in enumerate(gs):
                if mode == "dense_projected_displacement":
                    d = -lr * (P[i] @ g)
                elif mode == "support_disjoint":
                    d = -lr * (masks[i] * g)
                elif mode == "projected_gradient_then_adam":
                    gp = P[i] @ g
                    mom[i] = 0.9 * mom[i] + 0.1 * gp
                    vel[i] = 0.999 * vel[i] + 0.001 * gp ** 2
                    d = -lr * (mom[i] / (1 - 0.9 ** t)) / (np.sqrt(vel[i] / (1 - 0.999 ** t)) + 1e-8)
                elif mode == "adam_then_projected_displacement":
                    mom[i] = 0.9 * mom[i] + 0.1 * g
                    vel[i] = 0.999 * vel[i] + 0.001 * g ** 2
                    d = P[i] @ (-lr * (mom[i] / (1 - 0.9 ** t)) / (np.sqrt(vel[i] / (1 - 0.999 ** t)) + 1e-8))
                else:
                    d = -lr * g
                m.W[i] = m.W[i] + d
            if t in (1, 10, 50, 100, 200) or t == steps:
                c = ver.verify(m).check("old")
                drift.append({"step": t, "max_abs": c.max_abs, "max_ulp": c.max_ulp,
                              "bitwise": c.n_bitwise_equal, "status": c.status})
        loss = float(((m.predict(Xn) - Yn) ** 2).mean())
        res[mode] = {"drift": drift, "new_task_loss_after": loss,
                     "new_task_loss_before": float(((MLP3(np.random.default_rng(11), sizes).predict(Xn) - Yn) ** 2
                                                    ).mean())}
    return res


def e6_routing() -> dict:
    rows = []
    d = 8
    for sep in (0.5, 1.0, 2.0, 4.0, 8.0):
        r = np.random.default_rng(int(sep * 10))
        mu1, mu2 = np.zeros(d), np.zeros(d)
        mu2[0] = sep
        X1 = mu1 + r.standard_normal((5000, d))
        X2 = mu2 + r.standard_normal((5000, d))
        c1 = X1[:2500].mean(0)
        c2 = X2[:2500].mean(0)
        # learned router (nearest centroid re-fit with both tasks): task-1 inputs re-routed to expert 2
        rer = float((((X1 - c2) ** 2).sum(1) < ((X1 - c1) ** 2).sum(1)).mean())
        # refinement routing: old router accepts ||x - c1|| <= radius (99th percentile of task-1 training radii)
        rad = float(np.quantile(np.sqrt(((X1[:2500] - c1) ** 2).sum(1)), 0.99))
        acc1 = np.sqrt(((X1[2500:] - c1) ** 2).sum(1)) <= rad
        acc2 = np.sqrt(((X2[2500:] - c1) ** 2).sum(1)) <= rad
        rows.append({"mean_separation": sep, "learned_router_task1_rerouted": rer,
                     "refinement_task1_changed_in_accepted_region": 0.0,
                     "refinement_task1_outside_accepted_region(unprotected)": float(1 - acc1.mean()),
                     "refinement_task2_captured_by_old_region(no plasticity there)": float(acc2.mean())})
    return {"dim": d, "rows": rows,
            "note": "Thm 4: retention of a frozen expert end-to-end needs the router's decisions protected; "
                    "refinement routing guarantees it on the old acceptance region at the price of freezing it"}


def e7_softmax() -> dict:
    rows = []
    for dt in (np.float64, np.float32):
        logits = np.array([2.0, 0.5, -1.0], dt)
        g_old = np.exp(logits - logits.max())
        g_old = g_old / g_old.sum()
        for gap in (-5, -10, -20, -30, -37, -40, -60, -104, -110, -750):
            new = np.append(logits, logits.max() + dt(gap)).astype(dt)
            e = np.exp(new - new.max())
            g_new = (e / e.sum())[:3]
            rows.append({"dtype": np.dtype(dt).name, "new_logit_minus_max": gap,
                         "old_gates_bitwise_equal": bool(array_digest(g_new.astype(dt)) == array_digest(g_old)),
                         "max_ulp": int(ulp_distance(g_new.astype(dt), g_old).max())})
    return {"rows": rows, "note": "exact retention under softmax gating needs the new expert's weight to vanish "
                                  "in floating point (exp(gap) below half an ulp of the normaliser) on protected "
                                  "inputs; in exact arithmetic it is never exact"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "examples.json"))
    a = ap.parse_args()
    t0 = time.time()
    res = {"E0_sample_sizes": e0_sample_sizes(), "E1_incompatible": e1_incompatible(), "E2_capacity": e2_capacity(),
           "E3_realisable": e3_realisable(), "E4_disjoint_support": e4_disjoint(), "E5_nullspace": e5_nullspace(),
           "E6_routing": e6_routing(), "E7_softmax_gating": e7_softmax()}
    res["meta"] = {"wall_s": time.time() - t0, "numpy": np.__version__, "command": " ".join(sys.argv),
                   "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:20000])


if __name__ == "__main__":
    main()
