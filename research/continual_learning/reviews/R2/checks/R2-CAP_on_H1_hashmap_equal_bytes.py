"""R2-CAP check on H1: random-fact memorisation at EQUAL persistent bytes vs a plain hash map and a 1-NN buffer
(DIRECTIVE Part 5 §19: "A neural memory system that merely stores facts less efficiently than a hash map is not a
sufficient result").  H1 computes "raw replay 0.52 kB/fact" (T3(d)) but runs no hash-map / kNN learner in E2.

Facts as in H1 E2: key x ~ N(0, I_64), value y ~ N(0, 1), m = 1.  Criterion: a fact is stored if its relative squared
retrieval error <= 1e-2 (H1's eps).  Budget: the measured persistent bytes of each H1 learner (H1's own
`resources()['persistent_bytes']`, float64, as stored); the comparators get the same bytes:
  hashmap_key   dict float64 key (512 B) + value (8 B) = 520 B/fact, exact retrieval for exact keys
  hashmap_fp    dict 64-bit key fingerprint + value = 16 B/fact (keys need not be stored for retrieval;
                collision probability ~ N^2 / 2^65, reported)
  knn1          1-NN over a buffer of float64 (key, value) = 520 B/fact; also queried with noisy keys
H1 learners (read-only import): DenseExact D = 1024 and 4096 (relu, lam 1e-6); RoutedBlockMemory D = 4096
(bits 4, b = 256, relu, lam 1e-6).  For each H1 learner we sweep N and report the largest number of facts stored at
eps = 1e-2 and the per-fact bytes; we also query with key noise x + s*g (s = 0.05, 0.2) to compare robustness of
the analytic memories (smooth interpolation) with 1-NN at equal bytes.
Run: taskset -c 49, 1 thread, ~3-5 CPU-min.
"""
import hashlib
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "proposals/H1/proto"))
import numpy as np  # noqa: E402
from hdam import DenseExact, RoutedBlockMemory  # noqa: E402

IN, EPS = 64, 1e-2


def fp64(x):
    return int.from_bytes(hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).digest(), "little")


def analytic_capacity(make, D, seed, rhos=(0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25)):
    r = np.random.default_rng(10_000 + seed)
    Nmax = int(max(rhos) * D)
    X = r.standard_normal((Nmax, IN)); Y = r.standard_normal((Nmax, 1))
    L = make()
    stored, best, rows = 0, 0, []
    for rho in rhos:
        N = int(rho * D)
        L.observe(X[stored:N], Y[stored:N]); stored = N
        e = ((L.predict(X[:N]) - Y[:N]) ** 2).ravel()
        n_ok = int((e <= EPS).sum())
        noisy = {}
        for s in (0.05, 0.2):
            Xq = X[:N] + s * r.standard_normal((N, IN))
            en = ((L.predict(Xq) - Y[:N]) ** 2).ravel()
            noisy[str(s)] = float((en <= EPS).mean())
        rows.append({"rho": rho, "N": N, "facts_le_eps": n_ok, "frac_le_eps": n_ok / N,
                     "frac_le_eps_noisy_key": noisy})
        best = max(best, n_ok)
    res = L.resources()
    return {"learner": L.name, "D": D, "persistent_bytes": int(res["persistent_bytes"]),
            "persistent_bytes_packed": int(res.get("persistent_bytes_packed", res["persistent_bytes"])),
            "max_facts_le_eps": best, "rows": rows}


def comparators(budget, seed, n_noisy=2000):
    r = np.random.default_rng(20_000 + seed)
    out = {}
    # hashmap with full float64 keys: 520 B/fact
    n_key = budget // 520
    X = r.standard_normal((n_key, IN)); Y = r.standard_normal((n_key, 1))
    d = {X[i].tobytes(): float(Y[i, 0]) for i in range(n_key)}
    ok = sum(d[X[i].tobytes()] == float(Y[i, 0]) for i in range(n_key))
    out["hashmap_key"] = {"facts_capacity": n_key, "facts_le_eps": ok, "bytes_per_fact": 520}
    # hashmap with 64-bit fingerprints: 16 B/fact (we materialise min(n, 2e6) facts to check, extrapolate count)
    n_fp = budget // 16
    m = min(n_fp, 2_000_000)
    Xf = r.standard_normal((m, IN)).astype(np.float64)
    fps = [fp64(Xf[i]) for i in range(m)]
    coll = m - len(set(fps))
    out["hashmap_fp"] = {"facts_capacity": n_fp, "materialised": m, "fingerprint_collisions_in_materialised": coll,
                         "facts_le_eps": n_fp if coll == 0 else None, "bytes_per_fact": 16,
                         "expected_collisions_at_capacity": n_fp * (n_fp - 1) / 2 / 2 ** 64}
    # 1-NN buffer: 520 B/fact, queried with exact and noisy keys
    q = r.choice(n_key, size=min(n_noisy, n_key), replace=False)
    knn = {"facts_capacity": n_key, "bytes_per_fact": 520}
    for s in (0.0, 0.05, 0.2):
        Xq = X[q] + s * r.standard_normal((len(q), IN))
        # nearest neighbour by chunks
        nn = np.empty(len(q), np.int64)
        sq = (X ** 2).sum(1)
        for c in range(0, len(q), 512):
            dist = sq[None, :] - 2 * Xq[c:c + 512] @ X.T
            nn[c:c + 512] = dist.argmin(1)
        e = (Y[nn, 0] - Y[q, 0]) ** 2
        knn[f"frac_le_eps_key_noise_{s}"] = float((e <= EPS).mean())
    out["knn1"] = knn
    return out


def main():
    t0 = time.time()
    out = {"check": "R2-CAP_on_H1_hashmap_equal_bytes", "eps": EPS, "runs": []}
    mk = {"dense1024": (1024, lambda s: DenseExact(IN, 1, 1024, "relu", 1e-6, s)),
          "dense4096": (4096, lambda s: DenseExact(IN, 1, 4096, "relu", 1e-6, s)),
          "routed4096_b256": (4096, lambda s: RoutedBlockMemory(IN, 1, 4, 256, "relu", 1e-6, s))}
    lines = []
    for name, (D, f) in mk.items():
        for seed in (0, 1, 2):
            a = analytic_capacity(lambda: f(seed), D, seed)
            c = comparators(a["persistent_bytes"], seed)
            out["runs"].append({"name": name, "seed": seed, "analytic": a, "comparators": c})
            best_row = max(a["rows"], key=lambda r: r["facts_le_eps"])
            line = (f"{name} s{seed}: bytes {a['persistent_bytes']:,} (packed {a['persistent_bytes_packed']:,}); "
                    f"analytic max facts@eps {a['max_facts_le_eps']:,} at N={best_row['N']} "
                    f"({a['persistent_bytes']/max(a['max_facts_le_eps'],1):,.0f} B/fact; noisy-key 0.05/0.2: "
                    f"{best_row['frac_le_eps_noisy_key']['0.05']:.3f}/{best_row['frac_le_eps_noisy_key']['0.2']:.3f}) | "
                    f"hashmap_key {c['hashmap_key']['facts_le_eps']:,} | hashmap_fp {c['hashmap_fp']['facts_capacity']:,} "
                    f"(collisions {c['hashmap_fp']['fingerprint_collisions_in_materialised']}) | knn1 {c['knn1']['facts_capacity']:,} "
                    f"exact-key {c['knn1']['frac_le_eps_key_noise_0.0']:.3f} noisy 0.05/0.2 "
                    f"{c['knn1']['frac_le_eps_key_noise_0.05']:.3f}/{c['knn1']['frac_le_eps_key_noise_0.2']:.3f}")
            print(line, flush=True)
            lines.append(line)
            base = os.path.join(HERE, "R2-CAP_on_H1_hashmap_equal_bytes")
            with open(base + ".json.tmp", "w") as fo:
                json.dump(out, fo, indent=1)
            os.replace(base + ".json.tmp", base + ".json")
    out["wall_s"] = time.time() - t0
    with open(os.path.join(HERE, "R2-CAP_on_H1_hashmap_equal_bytes.out"), "w") as fo:
        fo.write("\n".join(lines) + f"\n(total {out['wall_s']:.0f}s)\n")


if __name__ == "__main__":
    main()
