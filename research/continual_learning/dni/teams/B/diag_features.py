"""Mechanism diagnostic: distribution of LCO's importance feature f4 = log1p(Omega / mean Omega) and of the resulting
gate / pull, per tensor, after the first task of each family (hidden 100, seed 0). Explains WHY a rule meta-learned on
permutations does or does not protect anything elsewhere."""
import json
import numpy as np
import torch
import blab

meta = json.load(open("runs/meta_es2.json"))
phi = np.array(meta["best_phi"])
L = blab.lco_unpack(phi)
out = {}
for fam in ["perm5", "rot10", "clipdil5", "clipcil10"]:
    b, d, n = blab.FAMILIES[fam]
    tasks = b(0)[:2]
    r = blab.run_stream(tasks[:1], d, n, "lco", {}, phi=phi, seed=0, hidden=100)
    # re-run to get the operator state after task 0 (consolidated Omega)
    gen = torch.Generator().manual_seed(0)
    P = blab.init_net(d, n, 100, gen)
    op = blab.Operator("lco", P, {}, phi=phi)
    rng = np.random.default_rng([0, 3])
    X, Y = tasks[0]["X"], tasks[0]["Y"]
    for s in range(100):
        idx = torch.from_numpy(rng.integers(0, len(Y), 32))
        _, G = blab.loss_grad(P, X[idx], Y[idx])
        op.step(P, G)
    op.boundary(P)
    res = {}
    for name, Om in zip(["W1", "b1", "W2", "b2"], op.Omega):
        f4 = torch.log1p(Om / (Om.mean() + 1e-30)).ravel().numpy()
        gate = 2 / (1 + np.exp(-(L["a0"] + L["a1"] * f4)))      # without the MLP residual (shown separately)
        kappa = np.minimum(0.5, np.exp(L["c0"] + L["c1"] * f4))
        q = lambda v: [float(np.quantile(v, x)) for x in (0.1, 0.5, 0.9, 0.99)]  # noqa: E731
        res[name] = {"f4_q10_50_90_99": q(f4), "frac_f4_gt_2": float((f4 > 2).mean()),
                     "gate_q": q(gate), "kappa_q": q(kappa),
                     "omega_cv": float(Om.std() / (Om.mean() + 1e-30)), "frac_zero_omega": float((Om == 0).float().mean())}
    out[fam] = res
    w = res["W1"]
    print(f"{fam:10s} W1: f4 q10/50/90/99 {np.round(w['f4_q10_50_90_99'], 2)} frac f4>2 {w['frac_f4_gt_2']:.3f} "
          f"gate q {np.round(w['gate_q'], 2)} kappa q {np.round(w['kappa_q'], 4)} CV(Omega) {w['omega_cv']:.1f} "
          f"zero {w['frac_zero_omega']:.2f}")
json.dump(out, open("runs/diag_features.json", "w"), indent=1)
