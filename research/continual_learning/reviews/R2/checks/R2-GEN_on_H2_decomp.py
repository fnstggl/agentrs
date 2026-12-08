"""R2-GEN check H2-a: is PSM's generalisation failure inherent to slot memory, or an artefact of (i) random addressing
and (ii) the sequential local write rule?

H2 reports (PROPOSAL §7, E3) final R2 0.21 (bitwise) / 0.43 (none) vs 0.83 (analytic random-feature ridge) on
`compositional_nonlinear`, and just-trained R2 of only 0.31 / 0.44: PSM fails to fit FRESH samples of the task it has
just trained on, i.e. a generalisation failure before any forgetting. This check decomposes that gap on the same
stream family (compositional_nonlinear, in_dim 8 + 8 descriptor, out 2, n_train 64, n_test 128, 20 held-out
combinations; T reduced to 50 for compute) with H2's own Addresser / SlotMemLearner code and H2's comp
hyper-parameters (n_sub 128 -> N = 16384 slots, heads 8, k 8, tau 1, lam 1, refit_sweeps 2):

  A  psm_none_seq_randlin     H2's learner, mode none (no protection), random linear addressing (H2 default)
  B  ridge_on_psm_randlin     EXACT JOINT RIDGE over the same slot read-out features phi(x) (N = 16384 columns,
                              64 non-zeros per row) = the best any write rule can do with this address map
  C  ridge_on_psm_randaff     as B, random AFFINE query (q = W x + b): removes the scale invariance (below)
  D  ridge_on_psm_learned_c   as B, frozen LEARNED query: hidden layers of an MLP trained only on tasks 0-9
                              (causal: data available before the bank exists), then a random projection
  E  ridge_on_psm_learned_o   as D but the MLP saw all training tasks (privileged reference, not a CL method)
  F  analytic_relu1024        clr.analytic.AnalyticLearner, ReLU random features d=1024, lam 1 (H2's baseline)
  G  mlp_causal / mlp_oracle  the MLPs that produced D / E, evaluated directly (where D/E's generalisation lives)
  H  psm_none_seq_learned_c   H2's sequential learner with D's frozen learned address map

Ridge lam for B-E is chosen on dev seed 100 (trained-task test R2) from {0.01, 0.1, 1, 10}; seeds 0-2 evaluated.
Also measured: the scale invariance of H2's default addressing. Its query is a bias-free random linear map whose two
halves are L2-normalised per head, so address(a x) == address(x) bit-for-bit for every a > 0: the function class is
constant along rays from the origin. 'dir_only_ceiling' = joint ridge on ReLU random features of x/||x|| (an estimate of
the best R2 any ray-constant predictor reaches here) vs the same on x.

Run: taskset -c 50 env OMP_NUM_THREADS=1 ... PYTHONPATH=src /workspace/venvs/clr/bin/python \
     reviews/R2/checks/R2-GEN_on_H2_decomp.py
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
sys.path.insert(0, os.path.join(ROOT, "proposals", "H2", "proto"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch  # noqa: E402

torch.set_num_threads(1)
from slotmem import Addresser, SlotBank, SlotMemLearner  # noqa: E402
from clr import streams as STR  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap  # noqa: E402
from clr.core import score  # noqa: E402

OUT_JSON = os.path.join(HERE, "R2-GEN_on_H2_decomp.json")
T = 50
HP = dict(n_sub=128, heads=8, k=8, tau=1.0, dk=32)          # H2 PSM_HP["comp"] addressing part
SEQ_HP = dict(lam=1.0, refit_sweeps=2, verify_tol=0.25, protect_budget=8)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def make_stream(seed):
    st = STR.compositional_nonlinear(n_tasks=T, in_dim=8, out_dim=2, n_mech=8, k_active=2, n_train=64, n_test=128,
                                     n_heldout=20, seed=seed)
    return STR.split_heldout(st)


# ------------------------------------------------------------------------------------------------ address maps
def random_affine_layers(in_dim, seed):
    rng = np.random.default_rng(seed * 1009)          # same W stream as Addresser's own random query
    W = rng.standard_normal((in_dim, HP["heads"] * HP["dk"])) / np.sqrt(in_dim)
    b = np.random.default_rng(seed + 424242).standard_normal(HP["heads"] * HP["dk"])
    return [(W, b)]


def train_mlp(X, Y, seed, hidden=128, steps=3000, lr=3e-3, batch=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                              torch.nn.ReLU(), torch.nn.Linear(hidden, Y.shape[1])).double()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y)
    for s in range(steps):
        idx = torch.as_tensor(rng.integers(0, len(X), size=min(batch, len(X))))
        loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def learned_layers(net, seed):
    """Frozen learned query: relu(W1 x + b1) -> relu(W2 h + b2) -> random projection to heads*dk (Addresser applies
    ReLU between layers). numpy float64; Addresser stores it under its content hash like any other map."""
    L1, L2 = net[0], net[2]
    W1 = L1.weight.detach().numpy().T.copy(); b1 = L1.bias.detach().numpy().copy()
    W2 = L2.weight.detach().numpy().T.copy(); b2 = L2.bias.detach().numpy().copy()
    R = np.random.default_rng(seed + 99).standard_normal((W2.shape[1], HP["heads"] * HP["dk"])) / np.sqrt(W2.shape[1])
    return [(W1, b1), (W2, b2), (R, np.zeros(R.shape[1]))]


def mlp_predict(net, X):
    with torch.no_grad():
        return net(torch.as_tensor(X)).numpy()


def phi(addr, X):
    idx, w, _ = addr.address(X)
    B = len(X)
    rows = np.repeat(np.arange(B), idx.shape[1] * idx.shape[2])
    return sp.csr_matrix((w.reshape(-1), (rows, idx.reshape(-1))), shape=(B, addr.N))   # duplicates are summed


# ------------------------------------------------------------------------------------------------ learners
class SeqPSM(SlotMemLearner):
    """H2's SlotMemLearner; the supplied frozen query map is used for EVERY bank (H2's code uses it for bank 0 only)."""

    def _new_bank(self):
        b = len(self.banks)
        addr = Addresser(self.in_dim, self.heads, self.n_sub, self.dk, self.k, self.tau, self.weights,
                         seed=self.seed * 1009 + 7919 * b, query_layers=self._query_layers)
        self.banks.append(SlotBank(addr, self.out_dim))


def run_seq(L, st, held, seed):
    rng = np.random.default_rng(seed)
    diag = []
    for task in st.tasks:
        for xb, yb in task.train_batches(32, rng, 1):
            L.observe(xb, yb)
        L.end_task()
        diag.append(task.score(L.predict(task.x_test)))
    final = [t.score(L.predict(t.x_test)) for t in st.tasks]
    ho = [t.score(L.predict(t.x_test)) for t in held]
    return {"final": float(np.mean(final)), "just_trained": float(np.mean(diag)), "heldout": float(np.mean(ho)),
            "banks": len(L.banks)}


def ridge_eval(Ptr, Y, Pte_list, lam):
    K = (Ptr @ Ptr.T).toarray()
    K[np.diag_indices_from(K)] += lam
    alpha = np.linalg.solve(K, Y)
    V = Ptr.T @ alpha                                   # primal slot values, N x out
    return [P @ V for P in Pte_list]


def eval_preds(st, held, preds_tr, preds_ho):
    final = [t.score(p) for t, p in zip(st.tasks, preds_tr)]
    ho = [t.score(p) for t, p in zip(held, preds_ho)]
    return float(np.mean(final)), float(np.mean(ho))


def psm_feats(addr, st, held):
    Xtr = np.concatenate([t.x_train for t in st.tasks]); Ytr = np.concatenate([t.y_train for t in st.tasks])
    return phi(addr, Xtr), Ytr, [phi(addr, t.x_test) for t in st.tasks], [phi(addr, t.x_test) for t in held]


def ridge_on_psm(feats, st, held, lam):
    Ptr, Ytr, Pte, Pho = feats
    out = ridge_eval(Ptr, Ytr, Pte + Pho, lam)
    f, h = eval_preds(st, held, out[:len(Pte)], out[len(Pte):])
    return {"final": f, "heldout": h}


def analytic(st, held, seed, transform=None):
    tf = transform or (lambda x: x)
    L = AnalyticLearner(FeatureMap("relu", st.in_dim, 1023, seed=seed), st.out_dim, lam=1.0)
    for t in st.tasks:
        L.observe(tf(t.x_train), t.y_train)
    f, h = eval_preds(st, held, [L.predict(tf(t.x_test)) for t in st.tasks], [L.predict(tf(t.x_test)) for t in held])
    return {"final": f, "heldout": h}


def addr_for(kind, st, seed, nets):
    if kind == "randlin":
        return Addresser(st.in_dim, HP["heads"], HP["n_sub"], HP["dk"], HP["k"], HP["tau"], seed=seed * 1009)
    if kind == "randaff":
        return Addresser(st.in_dim, HP["heads"], HP["n_sub"], HP["dk"], HP["k"], HP["tau"], seed=seed * 1009,
                         query_layers=random_affine_layers(st.in_dim, seed))
    return Addresser(st.in_dim, HP["heads"], HP["n_sub"], HP["dk"], HP["k"], HP["tau"], seed=seed * 1009,
                     query_layers=learned_layers(nets[kind], seed))


def scale_invariance(addr, X):
    i1, w1, _ = addr.address(X)
    res = {}
    for a in (0.5, 2.0, 10.0):
        i2, w2, _ = addr.address(a * X)
        res[f"x{a}"] = {"frac_rows_same_slots": float(np.mean((i1 == i2).all(axis=(1, 2)))),
                        "frac_rows_bit_identical_weights": float(np.mean((w1 == w2).all(axis=(1, 2))))}
    return res


def main():
    out = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"seeds": {}, "T": T}
    if "lam" not in out:
        st, held = make_stream(100)
        Xtr = np.concatenate([t.x_train for t in st.tasks]); Ytr = np.concatenate([t.y_train for t in st.tasks])
        Xc = np.concatenate([t.x_train for t in st.tasks[:10]]); Yc = np.concatenate([t.y_train for t in st.tasks[:10]])
        nets = {"learned_c": train_mlp(Xc, Yc, 100), "learned_o": train_mlp(Xtr, Ytr, 100)}
        sel = {}
        for kind in ("randlin", "randaff", "learned_c", "learned_o"):
            feats = psm_feats(addr_for(kind, st, 100, nets), st, held)
            sel[kind] = {str(l): ridge_on_psm(feats, st, held, l)["final"] for l in (0.01, 0.1, 1.0, 10.0)}
            print("dev", kind, sel[kind], flush=True)
        out["dev_selection_final_r2"] = sel
        out["lam"] = {k: float(max(v, key=v.get)) for k, v in sel.items()}
        atomic_json(out, OUT_JSON)
    for seed in (0, 1, 2):
        if str(seed) in out["seeds"]:
            continue
        t0 = time.time()
        st, held = make_stream(seed)
        rec = {}
        Xtr = np.concatenate([t.x_train for t in st.tasks]); Ytr = np.concatenate([t.y_train for t in st.tasks])
        Xc = np.concatenate([t.x_train for t in st.tasks[:10]]); Yc = np.concatenate([t.y_train for t in st.tasks[:10]])
        nets = {"learned_c": train_mlp(Xc, Yc, seed), "learned_o": train_mlp(Xtr, Ytr, seed)}
        for nm, kind in (("mlp_causal", "learned_c"), ("mlp_oracle", "learned_o")):
            f, h = eval_preds(st, held, [mlp_predict(nets[kind], t.x_test) for t in st.tasks],
                              [mlp_predict(nets[kind], t.x_test) for t in held])
            rec[nm] = {"final": f, "heldout": h}
        rec["analytic_relu1024"] = analytic(st, held, seed)
        rec["dir_only_ceiling_analytic_on_x_over_norm"] = analytic(
            st, held, seed, transform=lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))
        for kind in ("randlin", "randaff", "learned_c", "learned_o"):
            addr = addr_for(kind, st, seed, nets)
            rec[f"ridge_on_psm_{kind}"] = ridge_on_psm(psm_feats(addr, st, held), st, held, out["lam"][kind])
            rec[f"ridge_on_psm_{kind}"]["lam"] = out["lam"][kind]
            rec[f"scale_invariance_{kind}"] = scale_invariance(addr, st.tasks[0].x_test)
            print(seed, kind, rec[f"ridge_on_psm_{kind}"], rec[f"scale_invariance_{kind}"]["x2.0"], flush=True)
        common = dict(in_dim=st.in_dim, out_dim=st.out_dim, mode="none", grow=False, seed=seed, n_sub=HP["n_sub"],
                      heads=HP["heads"], k=HP["k"], tau=HP["tau"], protect_policy="verified", **SEQ_HP)
        t1 = time.time()
        rec["psm_none_seq_randlin"] = run_seq(SlotMemLearner(**common), st, held, seed)
        rec["psm_none_seq_randlin"]["sec"] = time.time() - t1
        t1 = time.time()
        rec["psm_none_seq_learned_c"] = run_seq(SeqPSM(query_layers=learned_layers(nets["learned_c"], seed), **common),
                                                st, held, seed)
        rec["psm_none_seq_learned_c"]["sec"] = time.time() - t1
        rec["sec"] = time.time() - t0
        for k, v in rec.items():
            if not k.startswith("scale"):
                print(seed, k, v, flush=True)
        out["seeds"][str(seed)] = rec
        atomic_json(out, OUT_JSON)
    rows = [k for k in out["seeds"]["0"] if not k.startswith("scale") and k != "sec"]
    agg = {}
    for r in rows:
        agg[r] = {}
        for m in ("final", "heldout", "just_trained"):
            vals = [out["seeds"][s][r].get(m) for s in out["seeds"] if out["seeds"][s][r].get(m) is not None]
            if vals:
                agg[r][m] = [float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, vals]
    out["aggregate_mean_sd_values"] = agg
    out["complete"] = sorted(out["seeds"]) == ["0", "1", "2"]
    atomic_json(out, OUT_JSON)
    print(f"\nT={T}; R2 (floored -1) mean (sd) over seeds {sorted(out['seeds'])}; lam (dev seed 100) {out['lam']}")
    print(f"{'row':42s} {'final (trained tasks)':>24s} {'held-out combos':>20s} {'just-trained':>18s}")
    for r in rows:
        a = agg[r]
        cell = lambda m: f"{a[m][0]:8.3f} ({a[m][1]:.3f})" if m in a else " " * 16
        print(f"{r:42s} {cell('final'):>24s} {cell('heldout'):>20s} {cell('just_trained'):>18s}")
    print("\nscale invariance (seed 0, task-0 test inputs):")
    for kind in ("randlin", "randaff", "learned_c", "learned_o"):
        print(kind, out["seeds"]["0"][f"scale_invariance_{kind}"])


if __name__ == "__main__":
    main()
