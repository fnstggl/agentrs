"""Exactness checks for the LACE state (team X2).

1. order invariance: stream in order / reversed / random task order -> bitwise identical statistics + predictions
2. mergeability (CRDT): 4 shards learned in 4 separate OS processes, merged by addition -> identical to sequential
3. restart persistence: save, load in a FRESH python process, predictions bitwise identical
4. lazy-instantiation theorem: ridge over instantiated features only == ridge over the full dictionary
   (unvisited features get weight exactly 0); and incremental A,B == batch A,B bitwise.
5. contrast: an SGD MLP trained on the same tasks in two orders -> disagreement rate of its predictions.
6. exact retraction: learn a block, subtract it -> bitwise back to the previous state (abelian group).
"""
import json
import os
import subprocess
import sys
import tempfile
import numpy as np

from world import FactoredWorld
from lace import LACE, DictRidge
from baselines import MLP

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))


def stream(seed, T=40, n=100):
    w = FactoredWorld(d=10, K=3, A=3, n_parents=2, noise=0.1, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    tasks = [w.sample_task(rng) for _ in range(T)]
    data = [w.sample(t, n, rng)[:2] for t in tasks]
    Xq = np.vstack([w.sample(w.sample_task(rng), 200, rng)[0] for _ in range(10)])
    return w, data, Xq


def shard_worker(seed, idx, path):
    w, data, _ = stream(seed)
    m = LACE(w.card, w.d, w.K)
    for i in idx:
        m.update(*data[i])
    m.save(path)


def main(seed=0):
    out = {"seed": seed}
    w, data, Xq = stream(seed)
    T = len(data)

    def run(order):
        m = LACE(w.card, w.d, w.K)
        for i in order:
            m.update(*data[i])
        return m

    a = run(range(T)); b = run(range(T)[::-1]); c = run(np.random.default_rng(5).permutation(T))
    pa = a.predict_proba(Xq)
    out["order_invariance_counts_equal"] = bool((a.C == b.C).all() and (a.C == c.C).all())
    out["order_invariance_pred_maxabs"] = float(max(np.abs(pa - b.predict_proba(Xq)).max(),
                                                   np.abs(pa - c.predict_proba(Xq)).max()))

    # 2. merge of shards learned in separate processes
    with tempfile.TemporaryDirectory() as td:
        procs, paths = [], []
        for s in range(4):
            p = os.path.join(td, f"shard{s}.npz"); paths.append(p)
            idx = list(range(s, T, 4))
            code = (f"import sys; sys.path.insert(0, {HERE!r}); from check_exact import shard_worker; "
                    f"shard_worker({seed}, {idx}, {p!r})")
            procs.append(subprocess.Popen([PY, "-c", code]))
        for p in procs:
            assert p.wait() == 0
        merged = LACE.load(paths[0])
        for p in paths[1:]:
            merged.merge(LACE.load(p))
        out["merge_counts_equal"] = bool((merged.C == a.C).all())
        out["merge_pred_maxabs"] = float(np.abs(merged.predict_proba(Xq) - pa).max())

        # 3. restart: save, reload in a fresh interpreter, compare predictions bitwise
        sp = os.path.join(td, "state.npz"); qp = os.path.join(td, "Xq.npy"); rp = os.path.join(td, "P.npy")
        a.save(sp); np.save(qp, Xq)
        code = (f"import sys, numpy as np; sys.path.insert(0, {HERE!r}); from lace import LACE; "
                f"m = LACE.load({sp!r}); np.save({rp!r}, m.predict_proba(np.load({qp!r})))")
        assert subprocess.run([PY, "-c", code]).returncode == 0
        Pr = np.load(rp)
        out["restart_pred_bitwise_equal"] = bool((Pr == pa).all())
        out["state_file_bytes"] = os.path.getsize(sp)

    # 4. lazy instantiation == full dictionary ridge; incremental == batch statistics
    dr = DictRidge(w.card, w.d, w.K, lam=10.0)
    for X, Y in data[:10]:
        dr.update(X, Y)
    drb = DictRidge(w.card, w.d, w.K, lam=10.0)
    drb.update(np.vstack([d[0] for d in data[:10]]), np.vstack([d[1] for d in data[:10]]))
    out["ridge_incremental_vs_batch_stats_bitwise"] = bool((dr.A == drb.A).all() and (dr.B == drb.B).all())
    W_lazy = dr.solve()
    import scipy.linalg as sla
    Afull = dr.A + 10.0 * np.eye(dr.D.N)
    W_full = sla.solve(Afull, dr.B, assume_a="pos")
    act = np.diag(dr.A) > 0
    out["ridge_lazy_vs_full_maxabs"] = float(np.abs(W_lazy - W_full).max())
    out["ridge_full_weight_on_unvisited_maxabs"] = float(np.abs(W_full[~act]).max())
    out["ridge_instantiated_features"] = int(act.sum()); out["ridge_dictionary_size"] = int(dr.D.N)

    # 5. contrast: SGD MLP is path dependent
    def mlp(order):
        m = MLP(w.card, w.d, w.K, epochs=30, seed=seed)
        for i in order:
            m.update(*data[i])
        return m.predict(Xq)
    p1 = mlp(range(T)); p2 = mlp(range(T)[::-1])
    out["mlp_order_disagreement"] = float((p1 != p2).mean())

    # 6. exact retraction
    before = a.C.copy()
    X, Y = data[0]
    tmp = LACE(w.card, w.d, w.K); tmp.update(X, Y)
    a.merge(tmp); a.C -= tmp.C; a.n -= tmp.n
    out["retraction_bitwise_equal"] = bool((a.C == before).all())
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    res = [main(s) for s in (0, 1, 2)]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "check_exact.json"), "w") as f:
        json.dump(res, f, indent=1)
