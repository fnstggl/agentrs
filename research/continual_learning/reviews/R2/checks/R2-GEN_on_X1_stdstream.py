"""R2-GEN check X1-c: do X1's results on its self-designed toys transfer to the lab's standard streams?

X1 was evaluated only on its own streams (d = 4 sum-of-sines with recurring regions; d = 32 with an exactly 2-D
relevant subspace and isotropic nuisance). Here AEN-0 (X1 code: immutable hat families, lazily materialised, exact
joint ridge) runs on the lab's standard `compositional_nonlinear` stream in the IMPL-N sanity configuration
(results/baselines_sanity: n_tasks 50, in_dim 8 + 8 task descriptor, out 2, 64 train / 128 test per task, 20 held-out
combinations scored zero-shot after the stream; R2 floored at -1), against the lab's analytic random-feature ridge
(clr.analytic, ReLU d = 1024, lam 1; IMPL-N reported final 0.772, held-out 0.723 on seeds 0-2).
AEN-0 has no discovery step; AEN-1 discovery was not run (X1's AEN-1 costs ~10^3 CPU-s on 100 tasks and is told the
true view dimension, see the review). AEN variants (hat basis, widths 1, 0.5, 0.25 in units of the first task's
projected std, lam chosen on dev seed 100 from {0.1, 1, 10, 100, 1000}):
  AEN_add1D      one 1-D family per input coordinate (16 families: an additive model)
  AEN_rand2Dx16  16 families on random orthonormal 2-D views
  AEN_rand2Dx48  48 families on random 2-D views
  AEN_pair2D     one 2-D family per (x_i, c_j) pair of a state coordinate and a descriptor coordinate (64 families;
                 uses knowledge of which coordinates are the descriptor -> privileged structural prior, labelled)
Multi-output: one shared ledger and A, one b column per output (X1 §2: "a new target costs only a new b-column").
Run: taskset -c 50 env OMP_NUM_THREADS=1 ... PYTHONPATH=src /workspace/venvs/clr/bin/python \
     reviews/R2/checks/R2-GEN_on_X1_stdstream.py
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "X1", "proto"))
sys.path.insert(0, os.path.join(ROOT, "src"))
from aen import AEN, TilingFamily  # noqa: E402
from clr import streams as STR  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap  # noqa: E402

OUT_JSON = os.path.join(HERE, "R2-GEN_on_X1_stdstream.json")


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


class AENMulti:
    """X1's AEN feature ledger + content-addressed registry with exact joint ridge, solved in the DUAL (kernel) form
    K = Phi Phi^T + lam I (identical predictions to X1's primal (A + lam I)^-1 b in exact arithmetic; used because the
    primal A of many co-active families is too dense for this CPU budget -- itself an instance of X1's F4)."""

    def __init__(self, fams, lam, out_dim):
        self.m = AEN(fams, lam=lam)
        self.lam, self.out = lam, out_dim
        self.P, self.Y = [], []
        self.alpha = None

    def observe(self, X, Y):
        self.P.append(self.m.features(X, grow=True))
        self.Y.append(np.asarray(Y).reshape(len(X), -1))
        self.alpha = None

    def _fit(self):
        D = self.m.n_feat
        self.Ptr = sp.vstack([sp.csr_matrix((p.data, p.indices, p.indptr), shape=(p.shape[0], D)) for p in self.P]).tocsr()
        K = (self.Ptr @ self.Ptr.T).toarray()
        K[np.diag_indices_from(K)] += self.lam
        self.alpha = np.linalg.solve(K, np.concatenate(self.Y))

    def predict(self, X):
        if self.alpha is None:
            self._fit()
        Phi = self.m.features(X, grow=False)
        Phi = sp.csr_matrix((Phi.data, Phi.indices, Phi.indptr), shape=(Phi.shape[0], self.Ptr.shape[1]))
        return np.asarray(Phi @ (self.Ptr.T @ self.alpha))


def families(kind, X0, seed, in_dim=16, n_state=8):
    rng = np.random.default_rng(seed + 31337)
    fams = []

    def f(fid, P, sd):
        P = np.asarray(P, float).reshape(in_dim, -1)
        s = (X0 @ P).std(0) + 1e-9
        return TilingFamily(fid, P, X0.mean(0), s, [1.0, 0.5, 0.25], 1, sd, kind="hat")

    if kind == "add1D":
        for i in range(in_dim):
            fams.append(f(f"c{i}", np.eye(in_dim)[:, i], seed * 100 + i))
    elif kind.startswith("rand2Dx"):
        for j in range(int(kind[7:])):
            P, _ = np.linalg.qr(rng.normal(size=(in_dim, 2)))
            fams.append(f(f"r{j}", P, seed * 100 + j))
    elif kind == "pair2D":
        for i in range(n_state):
            for j in range(in_dim - n_state):
                P = np.zeros((in_dim, 2)); P[i, 0] = 1.0; P[n_state + j, 1] = 1.0
                fams.append(f(f"p{i}_{j}", P, seed * 1000 + i * 16 + j))
    return fams


def run(make, st, held, every_diag=5):
    L = make()
    diag = {}
    t0 = time.time()
    for ti, t in enumerate(st.tasks):
        if isinstance(L, AENMulti):
            L.observe(t.x_train, t.y_train)
        else:
            L.observe(t.x_train, t.y_train)
        if ti % every_diag == every_diag - 1 or ti == len(st.tasks) - 1:
            diag[ti] = t.score(L.predict(t.x_test))
    final = [t.score(L.predict(t.x_test)) for t in st.tasks]
    ho = [t.score(L.predict(t.x_test)) for t in held]
    res = {"final": float(np.mean(final)), "final_min": float(np.min(final)), "heldout": float(np.mean(ho)),
           "just_trained_sampled": float(np.mean(list(diag.values()))),
           "forgetting_sampled_mean": float(np.mean([diag[i] - final[i] for i in diag])), "sec": time.time() - t0}
    if isinstance(L, AENMulti):
        res["n_features"] = int(L.m.n_feat)
        a = 1 + sum(f.n_active() for f in L.m.families)
        n = sum(p.shape[0] for p in L.P)
        res["active_per_sample"] = int(a)
        # primal evidence size (X1 accounting: upper-triangular nnz(A) + D * out), bounded here without forming A
        res["evidence_floats"] = int(min(L.m.n_feat * (L.m.n_feat + 1) // 2, n * a * (a + 1) // 2) + L.m.n_feat * st.out_dim)
        res["evidence_floats_is_upper_bound"] = True
    else:
        res["evidence_floats"] = int(L.fmap.dim * (L.fmap.dim + 1) // 2 + L.fmap.dim * st.out_dim)
    return res


def stream(seed):
    return STR.split_heldout(STR.compositional_nonlinear(n_tasks=50, seed=seed))


def main():
    out = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"seeds": {}}
    kinds = ["add1D", "rand2Dx16", "rand2Dx48", "pair2D"]
    if "lam" not in out:
        st, held = stream(100)
        X0 = st.tasks[0].x_train
        sel = {}
        for kind in kinds:
            sel[kind] = {}
            for lam in (0.1, 1.0, 10.0, 100.0, 1000.0):
                r = run(lambda: AENMulti(families(kind, X0, 100), lam, st.out_dim), st, held, every_diag=10 ** 9)
                sel[kind][str(lam)] = r["final"]
            print("dev", kind, sel[kind], flush=True)
        out["dev_final_r2"] = sel
        out["lam"] = {k: float(max(v, key=v.get)) for k, v in sel.items()}
        atomic_json(out, OUT_JSON)
    for seed in (0, 1, 2):
        if str(seed) in out["seeds"]:
            continue
        st, held = stream(seed)
        X0 = st.tasks[0].x_train
        rec = {"analytic_relu1024": run(lambda: AnalyticLearner(FeatureMap("relu", st.in_dim, 1023, seed=seed),
                                                                st.out_dim, lam=1.0), st, held)}
        print(seed, "analytic_relu1024", rec["analytic_relu1024"], flush=True)
        for kind in kinds:
            rec["AEN_" + kind] = run(lambda: AENMulti(families(kind, X0, seed), out["lam"][kind], st.out_dim), st, held)
            print(seed, "AEN_" + kind, rec["AEN_" + kind], flush=True)
        out["seeds"][str(seed)] = rec
        atomic_json(out, OUT_JSON)
    names = list(out["seeds"]["0"].keys())
    agg = {n: {m: [float(np.mean([out["seeds"][s][n][m] for s in out["seeds"]])),
                   float(np.std([out["seeds"][s][n][m] for s in out["seeds"]], ddof=1)),
                   [out["seeds"][s][n][m] for s in out["seeds"]]]
               for m in ("final", "final_min", "heldout", "just_trained_sampled", "forgetting_sampled_mean",
                         "evidence_floats")} for n in names}
    out["aggregate_mean_sd_values"] = agg
    out["complete"] = True
    atomic_json(out, OUT_JSON)
    print("\ncompositional_nonlinear(T=50) R2, mean (sd) over seeds 0-2; lam:", out["lam"])
    print(f"{'method':20s} {'final':>16s} {'worst task':>16s} {'held-out':>16s} {'just-trained*':>16s} {'evidence floats':>16s}")
    for n in names:
        a = agg[n]
        print(f"{n:20s} " + " ".join(f"{a[m][0]:8.3f} ({a[m][1]:.3f})" for m in
                                     ("final", "final_min", "heldout", "just_trained_sampled"))
              + f" {a['evidence_floats'][0]:16.0f}")
    print("* just-trained sampled every 5th task")


if __name__ == "__main__":
    main()
