#!/usr/bin/env python
"""REPRO-1 builder-code rerun of H1 (proposals/H1/proto, unmodified modules) with the output redirected:
common.RESULTS is set to reviews/repro/code/REPRO-1/out/h1_builder_<tag>/ BEFORE the experiment modules save anything,
so proposals/H1/results/ is never written. Thread count forced to 1 (builder: 2; recorded deviation).

  E0 : exp_exactness.main()                      (builder seeds 0-2 + facts seed 5)
  E0n: exp_exactness.run_one with the builder's maker list on NEW seeds (10, 11)
  E3 : exp_interference.main()                   (builder seeds 0-2)
  E9 : exp_protect.part_a(seed, n_stream) / part_b(seed) for seeds 0 and 10 (n_stream reduced to 200,000: deviation)
  E2 : exp_capacity group 'dense' / 'routed' via its run() for selected configs and seeds
Usage: PYTHONPATH=src taskset -c 99 python reviews/repro/code/REPRO-1/h1/rerun_builder_h1.py E0 E0n E3 E9 ...
"""
import json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
PROTO = os.path.join(ROOT, "proposals", "H1", "proto")
sys.path.insert(0, PROTO); sys.path.insert(0, os.path.join(ROOT, "src"))
import common  # noqa: E402
OUT = os.path.join(ROOT, "reviews", "repro", "code", "REPRO-1", "out", "h1_builder")
os.makedirs(OUT, exist_ok=True)
common.RESULTS = OUT
from clr.verify import numerical_env  # noqa: E402

t0 = time.time()
for part in sys.argv[1:]:
    ts = time.time()
    if part == "E0":
        import exp_exactness as E
        E.main()
    elif part == "E0n":
        import exp_exactness as E
        from clr.streams import compositional_nonlinear
        from hdam import DenseExact, HybridExact, RoutedBlockMemory, SparseWTAMemory
        out = []
        for seed in (10, 11):
            st = compositional_nonlinear(n_tasks=12, n_train=48, n_test=32, n_heldout=2, seed=seed)
            i, m = st.in_dim, st.out_dim
            lam = 1e-2
            makers = [lambda: DenseExact(i, m, 256, "relu", lam, seed),
                      lambda: HybridExact(i, m, 300, "rff", lam, seed, force="dual"),
                      lambda: HybridExact(i, m, 300, "rff", lam, seed, force="primal"),
                      lambda: HybridExact(i, m, 300, "rff", lam, seed, force=None),
                      lambda: RoutedBlockMemory(i, m, 3, 32, "relu", lam, seed),
                      lambda: RoutedBlockMemory(i, m, 3, 32, "relu", lam, seed, global_dim=64),
                      lambda: SparseWTAMemory(i, m, 512, 16, lam, seed, exact=True),
                      lambda: SparseWTAMemory(i, m, 512, 16, lam, seed, tol=1e-12)]
            for mk in makers:
                r = E.run_one(mk, st, lam, seed); r["seed"] = seed; out.append(r)
                print(seed, r["learner"], r["max_abs_diff_vs_joint"], r["max_abs_diff_order"], flush=True)
        common.save_json("E0_exactness_newseeds.json", out)
    elif part == "E3":
        import exp_interference as I
        I.main()
    elif part == "E9":
        import exp_protect as P
        out = {"A": [P.part_a(s, n_stream=200_000) for s in (0, 10)], "B": [P.part_b(s) for s in (0, 10)],
               "note": "REPRO-1: n_stream reduced from 1,000,000 to 200,000"}
        common.save_json("E9_protect_repro.json", out)
    elif part.startswith("E2"):
        # E2:<group>:<in_dim>:<seeds>:<config-substring>
        import exp_capacity as C
        _, group, in_dim, seeds, sub = part.split(":")
        in_dim = int(in_dim); seeds = [int(s) for s in seeds.split(",")]
        res = []
        for name, D, Bb, mk in C.configs(group, in_dim):
            if sub not in name:
                continue
            for s in seeds:
                r = C.run(lambda: mk(s), D, in_dim, s, Bb); r["config"] = name; r["seed"] = s; res.append(r)
                print(name, s, flush=True)
                common.save_json(f"E2_capacity_{group}_d{in_dim}_{sub}_{'-'.join(map(str, seeds))}.json", res)
    json.dump({"part": part, "wall_s": time.time() - ts, "env": numerical_env()},
              open(os.path.join(OUT, f"env_{part.replace(':', '_')}.json"), "w"), indent=1)
    print("PART DONE", part, time.time() - ts, flush=True)
print("DONE", time.time() - t0)
