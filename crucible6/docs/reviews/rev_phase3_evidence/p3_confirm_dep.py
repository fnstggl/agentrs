"""WS-REV Phase 3 draft review: is a confirmation on a fresh world block with the SAME learner seeds independent of the
discovery verdict? (The draft's per-type confirmation bound 5 x 4 x alpha^2 assumes independence.)
Model: WS-STAT's statval M2 candidate (committed A v1 banks), S = 5, E = 4, W = 64, at the least-favourable boundary of
the binding control; the seeds' competence rates p_s (and, in FH, the frozen arm's seed rates) are properties of the
checkpoints and are SHARED by the discovery and the confirmation block; worlds, episodes and bootstrap streams are
independent. Reads the binding control's LFC pass (p < alpha, CI95 lo > margin, seed rule, world rule) on each block."""
import json, math, os, sys, time
import numpy as np
EV, SRC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
shard, nsh = (int(x) for x in sys.argv[4].split("/"))
N = int(sys.argv[5])
sys.path.insert(0, SRC)
from crucible6.statval import models as M
from crucible6.statval.rule import assemble, lfc_pass
from crucible6.discovery import levels as LV
proto = dict(LV.VERIFIER); m = LV.margin("D3"); XF = 0.05
orig_seed_rates = M._seed_rates
units = []
for t in ("intake", "catalysis", "mixing"):
    units += [(t, "K_inf", math.inf, None), (t, "K4", 4.0, None), (t, "FH5", 4.0, 4.0)]
os.makedirs(OUT, exist_ok=True)
for j, (t, name, kappa, kf) in enumerate(units):
    if j % nsh != shard:
        continue
    dest = f"{OUT}/{t}_{name}.json"
    if os.path.exists(dest):
        continue
    b = M.Bank(f"{EV}/bank_{t}.npz")
    cell = M.Cell(name, model="M2", kappa=kappa, S=5, Ec=4, W=64, target="random", rule="repro", role="lfc")
    if kf is None:
        x = M.solve(b, cell)["x"]; tgt = "random"
    else:
        x = XF + m / (b.o.mean() - b.r32.mean()); tgt = "frozen"
    c0 = time.process_time()
    res = []
    for i in range(N):
        lab = f"crucible6/rev-p3/confirm-dep/v1/{t}/{name}/{i}"
        r0 = M.rng_for(lab + "/seeds")
        ps = orig_seed_rates(r0, x, kappa, cell.S)
        pf = orig_seed_rates(r0, XF, kf, cell.S) if kf is not None else None
        out = []
        for blk in ("discovery", "confirmation"):
            rng = M.rng_for(f"{lab}/{blk}")
            M._seed_rates = lambda rng_, x_, k_, S_: ps                     # the checkpoints' own rates, shared
            try:
                d = M.draw(b, cell, x, rng)
            finally:
                M._seed_rates = orig_seed_rates
            tb = d["tables"]
            if kf is not None:                                               # the arm's own initial weights, shared rates
                idx = d["idx"]; S, W, E = cell.S, cell.W, cell.Ec
                comp = rng.random((S, W, E, 2)) < pf[:, None, None, None]
                kc = rng.integers(0, 32, (S, W, E))
                tb["frozen"] = np.where(comp, b.O[idx].astype(float)[None, :, None, :],
                                        b.R[idx[None, :, None], kc].astype(float)).mean((2, 3))
            st = f"crucible6/discovery/verify/disc/rev-p3-dep-{t}-{name}-{i}-{blk}/cand"
            ch = assemble(tb, st, t, controller=False, proto=proto, repro_only=True)["checks"]["reproducibility"]
            out.append(bool(lfc_pass(ch["tests"][tgt], proto)))
            if blk == "discovery" and not out[0]:
                out.append(None)                                             # confirmation not needed
                break
        res.append(out)
    p1 = np.mean([r[0] for r in res]); n1 = int(sum(r[0] for r in res))
    both = int(sum(1 for r in res if r[0] and r[1]))
    summ = {"type": t, "cell": name, "kappa": str(kappa), "kappa_frozen": str(kf), "x": x, "n": N, "W": 64, "S": 5,
            "p_discovery": p1, "n_discovery_pass": n1, "n_both": both,
            "p_confirm_given_discovery": (both / n1) if n1 else None,
            "independence_reference_p_discovery": p1, "cpu_s": time.process_time() - c0}
    json.dump(summ, open(dest, "w"), indent=1)
    print(json.dumps(summ), flush=True)
