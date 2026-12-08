"""T8 check: RFF exact ridge (dual form) converges to Gaussian-kernel ridge as D grows (D up to 262,144).
Writes results/E1_rff_to_kernel.json."""
import common  # noqa: F401
import numpy as np

from common import save_json
from hdam import HybridExact, KernelExact

out = []
for seed in range(3):
    r = np.random.default_rng(seed)
    X = r.standard_normal((300, 16)); Y = r.standard_normal((300, 2)); Xt = r.standard_normal((50, 16))
    for lam in (1.0, 1e-2):
        K = KernelExact(16, 2, lam, 1.0); K.observe(X, Y); pk = K.predict(Xt)
        for D in (1024, 4096, 16384, 65536, 262144):
            H = HybridExact(16, 2, D, "rff", lam, seed, 1.0, force="dual"); H.observe(X, Y); ph = H.predict(Xt)
            g = float(np.abs(H.gram(X[:50], X[:50]) - K.k(X[:50], X[:50])).max())
            out.append({"seed": seed, "lam": lam, "D": D, "pred_rel_diff": float(np.abs(ph - pk).max() / np.abs(pk).max()),
                        "gram_max_abs_err": g})
            print(out[-1], flush=True)
save_json("E1_rff_to_kernel.json", out)
