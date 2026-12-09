"""WS-REV: independent recomputation of the boundary placement from the raw bank arrays (own formulas, not
statval.models.truths), plus a Monte Carlo check of realised subsample means on the real banks via statval.models.draw."""
import json, math, sys
import numpy as np
EV = sys.argv[1]
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
m = 0.05

def wmean(x, q):
    return float(np.mean(x) if q is None else np.dot(q, x))

def weights(score, how):
    n = len(score)
    if how == "uniform":
        return None
    if how in ("half_even", "half_odd"):
        q = np.zeros(n); q[(0 if how == "half_even" else 1)::2] = 1; return q / q.sum()
    f = {"tilt_up": 3.0, "tilt_down": 1 / 3}[how]
    order = sorted(range(n), key=lambda i: (-score[i], i))[: int(round(0.1 * n))]
    q = np.ones(n); q[order] = f; return q / q.sum()

worst = 0.0
nchk = 0
for t in TYPES:
    z = np.load(f"{EV}/bank_{t}.npz")
    A = {k: z[k].astype(np.float64) for k in z.files if k != "meta"}
    o, ov = A["O"].mean(-1), A["OV"].mean(-1)
    r = A["R"].mean((1, 2)); r32 = A["R"][:, :32].mean((1, 2)); rv = A["RV"].mean((1, 2))
    wt, wtv = A["WT"].mean(-1), A["WTV"].mean(-1)
    pp = A["P"].mean(-1)              # [4, N]
    psingle = 0.5 * (A["P"][1, :, 0] + A["P"][2, :, 1])
    score, score_v = np.maximum(r, wt), np.maximum(rv, wtv)
    sols = json.load(open(f"{EV}/solutions_{t}.json"))
    for name, s in sols.items():
        c, sol = s["cell"], s["solution"]
        if not sol.get("feasible"):
            continue
        x = sol["x"]; kap = math.inf if c["kappa"] == "inf" else float(c["kappa"])
        q = weights(score, c["weights"]); qv = weights(score_v, c["weights"])
        if c["target"].startswith("novel:"):
            cand = x * wmean(ov, qv) + ((1 - x) * wmean(rv, qv) if c["model"] == "M2" else 0.0)
            d = {"random": cand - wmean(rv, qv), "wait_only": cand - wmean(wtv, qv)}
        elif c["model"] in ("M1", "M2"):
            if c["model"] == "M1":
                cand = x * wmean(o, q)
                e2 = x * x + (0 if math.isinf(kap) else x * (1 - x) / (kap + 1))
                pr = [1 - 2 * x + e2, x - e2, x - e2, e2]
                rep = sum(pr[j] * wmean(pp[j], q) for j in range(4))
            else:
                cand = x * wmean(o, q) + (1 - x) * wmean(r32, q)
                rep = x * wmean(psingle, q) + (1 - x) * wmean(r, q)
            d = {"random": cand - wmean(r, q), "wait_only": cand - wmean(wt, q), "contingency_shuffled_replay": cand - rep}
        else:
            continue
        tgt = c["target"].split(":")[-1]
        val = min(d.values()) if tgt == "strongest" else d[tgt]
        err = abs(val - c["k"] * m)
        worst = max(worst, err); nchk += 1
        if err > 1e-8:
            print("BOUNDARY OFF", t, name, val, c["k"] * m)
print(f"independent boundary check: {nchk} feasible M1/M2 cells, max |excess - k m| = {worst:.2e}")

# Monte Carlo on the real banks with WS-STAT's draw(): realised mean excess of the binding control
sys.path.insert(0, sys.argv[2])
from crucible6.statval import models as M
for t, cn in (("thermal", "P5_k1"), ("intake", "P6_k1"), ("mixing", "P2_k1"), ("ignition", "G-P4_wait_only"), ("thermal", "L-P1_contingency_shuffled_replay")):
    b = M.Bank(f"{EV}/bank_{t}.npz")
    s = json.load(open(f"{EV}/solutions_{t}.json"))[cn]
    c = s["cell"]
    cell = M.Cell(cn, c["model"], kappa=(math.inf if c["kappa"] == "inf" else float(c["kappa"])), S=c["S"], Ec=c["Ec"],
                  k=c["k"], target=c["target"], rule=c["rule"])
    rng = np.random.default_rng(12345)
    tgt = c["target"].split(":")[-1]
    key = {"random": "random", "wait_only": "wait_only", "contingency_shuffled_replay": "replay", "strongest": "random"}[tgt]
    vals = []
    for _ in range(4000):
        tb = M.draw(b, cell, s["solution"]["x"], rng)["tables"]
        if c["target"].startswith("novel:"):
            vals.append(tb["cand_novel"].mean() - tb[{"random": "random_novel", "wait_only": "wait_novel"}[tgt]].mean())
        else:
            vals.append(tb["cand"].mean() - tb[key].mean())
    v = np.asarray(vals)
    print(f"MC {t} {cn}: mean excess {v.mean():.5f} +- {v.std()/np.sqrt(len(v)):.5f} (target {c['k']*m}); sd of subsample excess {v.std():.4f}")
