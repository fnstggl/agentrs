"""R2-CAP check on H1 T3(a): "capacity is rank <= D facts per output, i.e. exactly one stored real per trainable
readout parameter" -- is the fact count criterion-independent?

T3(a) is a statement about EXACT retrieval of arbitrary REAL values.  For discrete facts (a label per key) retrieved by
a decoder (sign / argmax of one-hot ridge outputs, as H1 itself does for classification streams), the number of facts
retrieved correctly is not bounded by D.  H1's DenseExact (read-only import), D = 1024 relu, lam = 1e-6, Gaussian keys
d = 64, random labels: binary (target +-1, sign decode) and 10-class (one-hot targets, argmax decode, m = 10 outputs).
N = 0.5 ... 4 D; reported: fraction and NUMBER of facts decoded correctly, the largest N with all facts correct, and
the mutual information actually recalled (bits) vs the 64 * D * m bits of the float64 readout.
Run: taskset -c 49, 1 thread, ~1-2 CPU-min.
"""
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "proposals/H1/proto"))
import numpy as np  # noqa: E402
from hdam import DenseExact  # noqa: E402

D, IN = 1024, 64
RHOS = [0.5, 0.9, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0]


def mi_bits(acc, L):
    e = 1 - acc
    if e <= 0:
        return np.log2(L)
    h = -(acc * np.log2(acc) + e * np.log2(e))
    return max(0.0, np.log2(L) - h - e * np.log2(L - 1))


def run(L, seed):
    r = np.random.default_rng(seed)
    Nmax = int(max(RHOS) * D)
    X = r.standard_normal((Nmax, IN)); lab = r.integers(0, L, size=Nmax)
    m = 1 if L == 2 else L
    T = (2.0 * lab - 1.0)[:, None] if L == 2 else np.eye(L)[lab]
    mem = DenseExact(IN, m, D, "relu", 1e-6, seed)
    stored, rows = 0, []
    for rho in RHOS:
        N = int(rho * D)
        mem.observe(X[stored:N], T[stored:N]); stored = N
        P = mem.predict(X[:N])
        dec = (P[:, 0] > 0).astype(int) if L == 2 else P.argmax(1)
        acc = float((dec == lab[:N]).mean())
        rows.append({"rho": rho, "N": N, "acc": acc, "facts_correct": int(round(acc * N)),
                     "facts_correct_over_D": acc * N / D, "bits_recalled": N * mi_bits(acc, L),
                     "bits_recalled_over_readout_bits": N * mi_bits(acc, L) / (64 * D * m)})
    allok = max([row["N"] for row in rows if row["acc"] == 1.0], default=0)
    return {"labels": L, "seed": seed, "rows": rows, "largest_N_all_correct_in_grid": allok}


def main():
    out = {"check": "R2-CAP_on_H1_label_capacity", "D": D, "runs": []}
    for L in (2, 10):
        for s in (0, 1, 2):
            res = run(L, s)
            out["runs"].append(res)
            print(f"L={L} seed {s}: all-correct up to N={res['largest_N_all_correct_in_grid']} | " +
                  " ".join(f"{row['rho']}D:{row['acc']:.3f}({row['facts_correct_over_D']:.2f}D)" for row in res["rows"]),
                  flush=True)
    base = os.path.join(HERE, "R2-CAP_on_H1_label_capacity")
    with open(base + ".json.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")


if __name__ == "__main__":
    main()
