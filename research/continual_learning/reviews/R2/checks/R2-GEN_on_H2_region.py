"""R2-GEN check H2-b: point protection vs region protection (DIRECTIVE Part 5 §25 E-B3), and whether a frozen LEARNED
address map keeps Theorem 1 while changing generalisation.

H2's PSM-bitwise (H2 code, comp hyper-parameters: N = 16384 slots/bank, 8 heads x top-8, tau 1, lam 1, refit 2,
verify_tol 0.25, protect_budget 8, rho_seal 0.5, max_banks 16, signature gate) is trained on compositional_nonlinear
(T = 40). After each task's consolidation, for every probe the learner protected we record the output bits of
  - the probe itself (Theorem 1 says: bit-identical forever),
  - perturbed copies p + delta * sqrt(8) * u (u a random unit vector on the 8 input coordinates; the 8 task-descriptor
    coordinates are left unchanged) for delta in DELTAS (delta = 1 is a typical input-norm displacement),
  - 32 fresh test inputs of the same task,
and at the end of the stream we re-evaluate all of them: fraction bit-identical, mean |change| / sd(task targets), and
the fraction certified by H2's Corollary 1 (`SlotMemLearner.certified`). We also record, per task, R2 on its full
fresh test set right after training and at the end (old-task generalisation, §11 C), and the distance from each fresh
test input to its nearest protected probe. This measures the 'protection radius' against the distance at which real
task inputs actually lie.

Arms (argument 1):
  randlin   H2 default (random bias-free linear query, new random map per bank)
  learned   every bank uses one frozen learned query (hidden layers of an MLP trained on tasks 0-9 training data, then a
            random projection); bank 0 uses it from t = 0, so it is privileged for tasks 0-9 (labelled)
  causal    Q-H2-1 as stated by H2: bank 0 random; each NEW bank gets a frozen learned query trained (MLP, 3000 Adam
            steps) on a 512-sample reservoir of the stream seen so far (the reservoir is extra stored state: disclosed)
Run: taskset -c 50 env OMP_NUM_THREADS=1 ... PYTHONPATH=src /workspace/venvs/clr/bin/python \
     reviews/R2/checks/R2-GEN_on_H2_region.py <arm> <seed> [T (default 40)]
Output: R2-GEN_on_H2_region.json (keyed arm/seed; atomic writes) and the .out log.
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "proposals", "H2", "proto"))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
import torch  # noqa: E402

torch.set_num_threads(1)
from slotmem import Addresser, SlotBank, SlotMemLearner  # noqa: E402
from clr import streams as STR  # noqa: E402

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("decomp", os.path.join(HERE, "R2-GEN_on_H2_decomp.py"))
decomp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(decomp)

OUT_JSON = os.path.join(HERE, "R2-GEN_on_H2_region.json")
T = 40
DELTAS = [1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
HP = dict(n_sub=128, heads=8, k=8, tau=1.0, lam=1.0, refit_sweeps=2, verify_tol=0.25, protect_budget=8)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


class FixedQueryPSM(SlotMemLearner):
    def _new_bank(self):
        b = len(self.banks)
        addr = Addresser(self.in_dim, self.heads, self.n_sub, self.dk, self.k, self.tau, self.weights,
                         seed=self.seed * 1009 + 7919 * b, query_layers=self._query_layers)
        self.banks.append(SlotBank(addr, self.out_dim))


class CausalQueryPSM(SlotMemLearner):
    """bank 0: H2's random map. Bank b >= 1: frozen learned map trained on a reservoir of the stream so far."""

    def __init__(self, *a, res_size=512, **kw):
        self._res_X, self._res_Y, self._seen = None, None, 0
        self._res_size = res_size
        self._rng_res = np.random.default_rng(kw.get("seed", 0) + 555)
        self.map_events = []
        super().__init__(*a, **kw)

    def observe(self, x, y, task_id=None):
        X = np.asarray(x, np.float64); Y = self._targets(y)
        if self._res_X is None:
            self._res_X = np.zeros((self._res_size, X.shape[1])); self._res_Y = np.zeros((self._res_size, Y.shape[1]))
        for xi, yi in zip(X, Y):
            if self._seen < self._res_size:
                self._res_X[self._seen], self._res_Y[self._seen] = xi, yi
            else:
                j = self._rng_res.integers(0, self._seen + 1)
                if j < self._res_size:
                    self._res_X[j], self._res_Y[j] = xi, yi
            self._seen += 1
        super().observe(x, y, task_id)

    def _new_bank(self):
        b = len(self.banks)
        ql = None
        if b > 0 and self._res_X is not None:
            n = min(self._seen, self._res_size)
            net = decomp.train_mlp(self._res_X[:n], self._res_Y[:n], seed=self.seed * 31 + b)
            ql = decomp.learned_layers(net, self.seed * 31 + b)
            self.map_events.append({"bank": b, "n_res": int(n)})
        addr = Addresser(self.in_dim, self.heads, self.n_sub, self.dk, self.k, self.tau, self.weights,
                         seed=self.seed * 1009 + 7919 * b, query_layers=ql)
        self.banks.append(SlotBank(addr, self.out_dim))


def bits(a):
    return np.ascontiguousarray(a, np.float64).view(np.uint64)


def main():
    global T
    arm, seed = sys.argv[1], int(sys.argv[2])
    if len(sys.argv) > 3:
        T = int(sys.argv[3])
    key = f"{arm}/s{seed}" + (f"/T{T}" if T != 40 else "")
    out = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"runs": {}, "T": T, "deltas": DELTAS}
    if key in out["runs"]:
        print("done already", key); return
    t0 = time.time()
    st, held = decomp.make_stream(seed) if T == decomp.T else (None, None)
    if st is None:
        s_ = STR.compositional_nonlinear(n_tasks=T, in_dim=8, out_dim=2, n_mech=8, k_active=2, n_train=64,
                                         n_test=128, n_heldout=20, seed=seed)
        st, held = STR.split_heldout(s_)
    common = dict(in_dim=st.in_dim, out_dim=st.out_dim, mode="bitwise", grow=True, rho_seal=0.5, max_banks=16,
                  seed=seed, protect_policy="verified", **HP)
    info = {}
    if arm == "randlin":
        L = SlotMemLearner(**common)
    elif arm == "learned":
        Xc = np.concatenate([t.x_train for t in st.tasks[:10]]); Yc = np.concatenate([t.y_train for t in st.tasks[:10]])
        L = FixedQueryPSM(query_layers=decomp.learned_layers(decomp.train_mlp(Xc, Yc, seed), seed), **common)
    elif arm == "causal":
        L = CausalQueryPSM(**common)
    else:
        raise ValueError(arm)
    rng = np.random.default_rng(seed)
    prng = np.random.default_rng(seed + 2024)
    rec = []          # per task: arrays recorded at protection time
    diag = []
    for ti, task in enumerate(st.tasks):
        for xb, yb in task.train_batches(32, rng, 1):
            L.observe(xb, yb)
        L.end_task()
        diag.append(task.score(L.predict(task.x_test)))
        if L.last_protected is None or len(L.last_protected[0]) == 0:
            rec.append(None); continue
        Xp, yp = L.last_protected
        U = prng.standard_normal((len(Xp), 8)); U /= np.linalg.norm(U, axis=1, keepdims=True)
        pert = []
        for dl in DELTAS:
            Xq = Xp.copy(); Xq[:, :8] += dl * np.sqrt(8.0) * U
            pert.append(Xq)
        Xt = task.x_test[:32]
        dist = np.sqrt(((Xt[:, None, :8] - Xp[None, :, :8]) ** 2).sum(-1)).min(1) / np.sqrt(8.0)
        rec.append({"Xp": Xp, "yp_bits": bits(L.predict(Xp)), "yp_rec_bits": bits(yp),
                    "pert": pert, "pert_bits": [bits(L.predict(Xq)) for Xq in pert],
                    "pert_y": [L.predict(Xq) for Xq in pert],
                    "Xt": Xt, "yt": L.predict(Xt), "yt_bits": bits(L.predict(Xt)), "dist": dist,
                    "sd": float(task.y_test.std())})
    final = [t.score(L.predict(t.x_test)) for t in st.tasks]
    ho = [t.score(L.predict(t.x_test)) for t in held]
    # ---- re-evaluate everything recorded
    probe_same, probe_n = 0, 0
    per_delta = {str(dl): {"same": 0, "n": 0, "certified_end": 0, "absdiff_over_sd": []} for dl in DELTAS}
    test_same, test_n, test_cert, test_abs, dists = 0, 0, 0, [], []
    for r in rec:
        if r is None:
            continue
        b_now = bits(L.predict(r["Xp"]))
        probe_same += int((b_now == r["yp_bits"]).all(axis=1).sum()); probe_n += len(r["Xp"])
        for dl, Xq, b0, y0 in zip(DELTAS, r["pert"], r["pert_bits"], r["pert_y"]):
            yq = L.predict(Xq)
            d = per_delta[str(dl)]
            d["same"] += int((bits(yq) == b0).all(axis=1).sum()); d["n"] += len(Xq)
            d["certified_end"] += int(L.certified(Xq).sum())
            d["absdiff_over_sd"] += (np.abs(yq - y0).mean(1) / r["sd"]).tolist()
        ytn = L.predict(r["Xt"])
        test_same += int((bits(ytn) == r["yt_bits"]).all(axis=1).sum()); test_n += len(r["Xt"])
        test_cert += int(L.certified(r["Xt"]).sum())
        test_abs += (np.abs(ytn - r["yt"]).mean(1) / r["sd"]).tolist()
        dists += r["dist"].tolist()
    res = {
        "arm": arm, "seed": seed, "T": T, "banks": len(L.banks), "protected_probes": probe_n,
        "probe_bit_identical_frac": probe_same / max(1, probe_n),
        "final_r2_mean": float(np.mean(final)), "just_trained_r2_mean": float(np.mean(diag)),
        "forgetting_mean_r2": float(np.mean(np.array(diag) - np.array(final))),
        "forgetting_max_r2": float(np.max(np.array(diag) - np.array(final))),
        "final_r2_tasks_ge10": float(np.mean(final[10:])), "just_trained_tasks_ge10": float(np.mean(diag[10:])),
        "heldout_r2_mean": float(np.mean(ho)),
        "fresh_test_bit_identical_frac": test_same / max(1, test_n),
        "fresh_test_certified_frac_end": test_cert / max(1, test_n),
        "fresh_test_mean_absdiff_over_sd": float(np.mean(test_abs)),
        "fresh_test_dist_to_nearest_probe_rel": {"median": float(np.median(dists)), "p05": float(np.percentile(dists, 5)),
                                                 "min": float(np.min(dists))},
        "perturbed": {k: {"bit_identical_frac": v["same"] / max(1, v["n"]),
                          "certified_frac_end": v["certified_end"] / max(1, v["n"]),
                          "mean_absdiff_over_sd": float(np.mean(v["absdiff_over_sd"])),
                          "p95_absdiff_over_sd": float(np.percentile(v["absdiff_over_sd"], 95))}
                      for k, v in per_delta.items()},
        "blocked_rows": int(L.stats["rows_blocked"]), "gate_closed_rows": int(L.stats["rows_gate_closed"]),
        "grow_events": L.stats["grow_events"], "map_events": getattr(L, "map_events", None),
        "stored_samples_extra": (L._res_size if arm == "causal" else 0),
        "sec": time.time() - t0, **info,
    }
    out = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"runs": {}, "T": T, "deltas": DELTAS}
    out["runs"][key] = res
    atomic_json(out, OUT_JSON)
    print(json.dumps({k: v for k, v in res.items() if k not in ("perturbed",)}, default=float))
    print(f"{'delta':>8s} {'bit-identical':>14s} {'certified':>10s} {'mean|dy|/sd':>12s} {'p95|dy|/sd':>11s}")
    for k, v in res["perturbed"].items():
        print(f"{float(k):8.0e} {v['bit_identical_frac']:14.4f} {v['certified_frac_end']:10.4f} "
              f"{v['mean_absdiff_over_sd']:12.3e} {v['p95_absdiff_over_sd']:11.3e}")


if __name__ == "__main__":
    main()
