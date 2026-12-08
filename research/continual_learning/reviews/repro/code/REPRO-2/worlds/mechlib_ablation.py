"""REPRO-2 item 7: privileged-information ablation of the factored mechanism library (planning.MechLibLearner) on the
builder's supervised transition stream T100_V20_codes with 10 held-out variants (results/worlds/run_worlds.py
exp_supervised, agent 'mechlib-code').

What the builder's code-routed learner receives (read from src/clr/planning.py MechLibLearner):
  (P1) task BOUNDARIES: end_task() after every task; allocation decides per task block whether the block of variable
       j fits an existing module (functional novelty) -> boundaries define the units that are allocated;
  (P2) per-variable mechanism CODES in the input plus the LAYOUT (which input columns are variable j's code); at test
       variable j is routed to the module last trained under exactly the same code (nearest code, distance < 1e-6),
       i.e. a lookup by observable mechanism identity.
Variants evaluated here (same stream, same seed, held-out variants scored with clr.core.score as the builder does,
plus an independent R^2 computed here):
  code      : builder's learner, boundaries + code routing                         (= builder number)
  idwin-k   : same trained library, but held-out variant routed per variable by the lowest MSE on k labelled
              transitions of that variant (k = 5, 10, 20; taken from the held-out task's unused training set);
              no codes, no layout at test
  majority  : no routing information at all: each variable uses its module with the most training data
  chunk64   : NO task boundaries: end_task() every 64 samples of the concatenated stream (chunks straddle
              boundaries); routing by idwin-20 (codes of mixed chunks are not exact)
Also reports module counts and purity vs ground-truth mechanism ids (evaluator-only).
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "src"))
from clr import BOUNDARIES, RunConfig, run_stream  # noqa: E402
from clr import planning as P  # noqa: E402
from clr import worlds as W  # noqa: E402
from clr.core import score  # noqa: E402
from clr.streams import split_heldout  # noqa: E402


def r2_indep(pred, y):
    """Independent pooled R^2 (same definition as the builder's: 1 - MSE / pooled variance), without the -1 floor."""
    y = np.asarray(y, float).reshape(len(y), -1); p = np.asarray(pred, float).reshape(len(pred), -1)
    return float(1.0 - ((p - y) ** 2).mean() / ((y - y.mean(0)) ** 2).mean())


def route_predict(L, x, assign):
    Z = L.fm(L._sa(np.asarray(x, float)))
    return np.column_stack([L.modules[j][k].predict(Z)[:, 0] for j, k in enumerate(assign)])


def idwin_assign(L, x, y, k):
    Z = L.fm(L._sa(np.asarray(x[:k], float)))
    out = []
    for j in range(L.out_dim):
        errs = [float(((m.predict(Z)[:, 0] - y[:k, j]) ** 2).mean()) for m in L.modules[j]]
        out.append(int(np.argmin(errs)))
    return out


def majority_assign(L):
    return [int(np.argmax([m.n if hasattr(m, "n") else 0 for m in L.modules[j]])) for j in range(L.out_dim)]


def module_sizes(L):
    out = []
    for j in range(L.out_dim):
        out.append([float(m.n) for m in L.modules[j]])
    return out


def main(seed, out_path):
    t0 = time.time()
    spec = W.WorldSpec(seed=seed, n_mech=8)
    st = W.transition_stream(spec, n_tasks=100, n_variants=20, context="codes", n_train=100, n_test=200,
                             n_heldout_variants=10, seed=seed)
    train, held = split_heldout(st)
    n, c = st.out_dim, 3
    m = st.in_dim - n * (1 + c)
    res = dict(seed=seed, stream=st.name, variants={})

    # --- builder's learner (boundaries) ---
    L = P.MechLibLearner(st.in_dim, st.out_dim, d=300, seed=seed, ctx_layout=(n, m, c), name="MechLib-codeRouted")
    run_stream(L, train, BOUNDARIES, RunConfig(batch_size=32, epochs=1, eval_every=100, curve_points=1, seed=seed,
                                               eval_unseen=False))
    sizes = module_sizes(L)
    res["modules"] = L.n_modules()
    # MechLibLearner.purity() needs per-task assignments keyed by task id, which BOUNDARIES runs do not record
    # (task_id is None at train time); purity is therefore not reported for this run.
    res["purity"] = None
    res["module_sizes"] = sizes
    v = {}
    v["code"] = [(score("regression", L.predict(t.x_test), t.y_test), r2_indep(L.predict(t.x_test), t.y_test))
                 for t in held]
    for k in (5, 10, 20):
        v[f"idwin-{k}"] = []
        for t in held:
            a = idwin_assign(L, t.x_train, t.y_train, k)
            p = route_predict(L, t.x_test, a)
            v[f"idwin-{k}"].append((score("regression", p, t.y_test), r2_indep(p, t.y_test)))
    # majority: for each variable, the module that absorbed the most training samples (RidgeStats.n)
    maj = majority_assign(L)
    v["majority"] = [(score("regression", route_predict(L, t.x_test, maj), t.y_test),
                      r2_indep(route_predict(L, t.x_test, maj), t.y_test)) for t in held]
    # in-distribution check on trained variants with idwin-20 vs code routing (last occurrence of each variant)
    last = {}
    for t in train.tasks:
        last[t.meta["variant"]] = t
    v["trained_code"] = [(score("regression", L.predict(t.x_test), t.y_test), 0.0) for t in last.values()]
    v["trained_idwin-20"] = [(score("regression", route_predict(L, t.x_test, idwin_assign(L, t.x_train, t.y_train, 20)),
                                    t.y_test), 0.0) for t in last.values()]

    # --- no boundaries: chunked allocation ---
    L2 = P.MechLibLearner(st.in_dim, st.out_dim, d=300, seed=seed, ctx_layout=(n, m, c), name="MechLib-chunk64")
    X = np.concatenate([t.x_train for t in train.tasks]); Y = np.concatenate([t.y_train for t in train.tasks])
    for s0 in range(0, len(X), 64):
        L2.observe(X[s0:s0 + 64], Y[s0:s0 + 64])
        L2.end_task(task_id=s0 // 64)
    res["chunk64_modules"] = L2.n_modules()
    v["chunk64_idwin-20"] = []
    for t in held:
        p = route_predict(L2, t.x_test, idwin_assign(L2, t.x_train, t.y_train, 20))
        v["chunk64_idwin-20"].append((score("regression", p, t.y_test), r2_indep(p, t.y_test)))
    v["chunk64_code"] = [(score("regression", L2.predict(t.x_test), t.y_test), r2_indep(L2.predict(t.x_test), t.y_test))
                         for t in held]
    res["variants"] = {k: dict(score_floored=[a for a, _ in vals], r2_unfloored=[b for _, b in vals],
                               mean_score=float(np.mean([a for a, _ in vals]))) for k, vals in v.items()}
    res["true_distinct_var_mech_pairs"] = len({(j, int(t.meta["mech_ids"][j])) for t in train.tasks
                                               for j in range(st.out_dim)})
    res["wall_s"] = time.time() - t0
    with open(out_path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(out_path + ".tmp", out_path)
    print(json.dumps({k: v["mean_score"] for k, v in res["variants"].items()}), res["modules"], res["chunk64_modules"])


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
