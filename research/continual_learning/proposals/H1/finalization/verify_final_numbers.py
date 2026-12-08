# Run from research/continual_learning:  OMP_NUM_THREADS=1 taskset -c <cpu> /workspace/venvs/clr/bin/python proposals/H1/finalization/verify_final_numbers.py proposals/H1/results src
"""H1-FIN spot checks: recompute numbers quoted in the final PROPOSAL.md / KB_ENTRIES.md from the raw JSON in
proposals/H1/results/ (no new experiments; read-only). Prints a markdown table."""
import collections
import json
import math
import os
import sys

import numpy as np
from scipy import stats

R = sys.argv[1]
sys.path.insert(0, sys.argv[2])
from clr.metrics import mean_ci  # noqa: E402

rows = []


def L(n):
    with open(os.path.join(R, n)) as f:
        return json.load(f)


def mci(v):
    m, lo, hi = mean_ci(v)
    return m, (hi - lo) / 2


def chk(text, file, key, val, ok):
    rows.append((text, file, key, val, "match" if ok else "MISMATCH"))


def r3(x, d=3):
    return round(x + 0.0, d)


# ---------------- E0
E0 = L("E0_exactness.json")
a = max(r["max_abs_diff_vs_joint"] for r in E0)
chk("<= 4.9e-11 (also '<= 5e-11') abs diff vs joint ridge", "E0_exactness.json", "max over rows of max_abs_diff_vs_joint", f"{a:.2e}", f"{a:.1e}" == "4.9e-11")
a = max(r["rel_diff_vs_joint"] for r in E0)
chk("<= 1.2e-11 relative", "E0_exactness.json", "max rel_diff_vs_joint", f"{a:.2e}", f"{a:.1e}" == "1.2e-11")
a = max(r["max_abs_diff_order"] for r in E0)
chk("order/chunk invariant to <= 1.3e-11", "E0_exactness.json", "max max_abs_diff_order", f"{a:.2e}", f"{a:.1e}" == "1.3e-11")

# ---------------- E1
M = {(r["structure"], r["D"]): r for r in L("E1_storage_measured.json")}
r = M[("dense", 4096)]
chk("dense D=4,096: 0.13 GB, 1.3 s solve", "E1_storage_measured.json", "dense/4096 persistent_GB, solve_plus_predict_s",
    f"{r['persistent_GB']:.4f} GB, {r['solve_plus_predict_s']:.3f} s", r3(r["persistent_GB"], 2) == 0.13 and r3(r["solve_plus_predict_s"], 1) == 1.3)
r = M[("dense", 16384)]
chk("dense D=16,384: 2.1 GB, 29 s solve", "E1_storage_measured.json", "dense/16384 persistent_GB, solve_plus_predict_s",
    f"{r['persistent_GB']:.4f} GB, {r['solve_plus_predict_s']:.2f} s", r3(r["persistent_GB"], 1) == 2.1 and round(r["solve_plus_predict_s"]) == 29)
a, b = M[("routed_b256", 65536)], M[("routed_b256", 262144)]
chk("routed b=256 D=65,536/262,144: 0.14/0.56 GB, 0.12/0.29 s per 1,024-sample update", "E1_storage_measured.json",
    "routed_b256 persistent_GB, update_s_per_1024",
    f"{a['persistent_GB']:.4f}/{b['persistent_GB']:.4f} GB, {a['update_s_per_1024']:.4f}/{b['update_s_per_1024']:.4f} s",
    (r3(a["persistent_GB"], 2), r3(b["persistent_GB"], 2), r3(a["update_s_per_1024"], 2), r3(b["update_s_per_1024"], 2)) == (0.14, 0.56, 0.12, 0.29))
a = M[("arrow_b256_g1024", 66560)]
chk("arrowhead D=66,560: 0.68 GB", "E1_storage_measured.json", "arrow_b256_g1024 persistent_GB", f"{a['persistent_GB']:.4f}", r3(a["persistent_GB"], 2) == 0.68)
F = {r["D"]: r for r in L("E1_storage_formulas.json")}[65536]
v = (F["dense_full_GB"], F["dense_packed_GB"], F["routed_b256_GB"], F["arrow_b256_g1024_GB"], F["fd_ell1024_GB"], F["dual_N1e5_d64_GB"])
chk("D=65,536: dense 34.4 GB (17.2 packed); routed 0.14; arrowhead 0.68; FD 0.54; dual N=1e5 0.06", "E1_storage_formulas.json",
    "D=65536: dense_full/packed, routed_b256, arrow_b256_g1024, fd_ell1024, dual_N1e5_d64 (GB)", ", ".join(f"{x:.3f}" for x in v),
    (r3(v[0], 1), r3(v[1], 1), r3(v[2], 2), r3(v[3], 2), r3(v[4], 2), r3(v[5], 2)) == (34.4, 17.2, 0.14, 0.68, 0.54, 0.06))
S = {r["features"]: r["dim_span_zzT"] for r in L("E1_span_dim.json")}
chk("E1-span D=24: dense 300/300, routed 82 <= 84, WTA 180-201", "E1_span_dim.json", "dim_span_zzT per features",
    str(S), (S["dense_relu"], S["routed_B4_b6"], S["wta_k3_binary"], S["wta_k3_valued"]) == (300, 82, 180, 201))
K = collections.defaultdict(list)
for r in L("E1_rff_to_kernel.json"):
    K[(r["lam"], r["D"])].append(r)
g = [mci([r["gram_max_abs_err"] for r in K[(1.0, D)]])[0] for D in (1024, 4096, 16384, 65536, 262144)]
chk("T8: max Gram error 0.091, 0.053, 0.024, 0.013, 0.0062", "E1_rff_to_kernel.json", "mean over 3 seeds of gram_max_abs_err, lam=1",
    ", ".join(f"{x:.4f}" for x in g), [r3(x, 3) for x in g[:4]] == [0.091, 0.053, 0.024, 0.013] and r3(g[4], 4) == 0.0062)
p1 = mci([r["pred_rel_diff"] for r in K[(1.0, 262144)]])[0]
p2 = mci([r["pred_rel_diff"] for r in K[(0.01, 262144)]])[0]
chk("T8: relative prediction gap 0.026 (lam=1) / 0.063 (lam=0.01) at D=262,144 [draft said 0.025]", "E1_rff_to_kernel.json",
    "mean pred_rel_diff, D=262144", f"{p1:.5f} / {p2:.5f}", r3(p1, 3) == 0.026 and r3(p2, 3) == 0.063)

# ---------------- E2
def E2(fn):
    by = collections.defaultdict(list)
    for r in L(fn):
        by[r["config"]].append(r)
    return by


def at(rs, rho, key, sub=None):
    out = []
    for r in rs:
        p = [q for q in r["curve"] if q["rho"] == rho][0]
        out.append(p[key][sub] if sub else p[key])
    return out


def epscap(rs):
    rhos = [p["rho"] for p in rs[0]["curve"]]
    cap = 0.0
    for k, rho in enumerate(rhos):
        if min(r["curve"][k]["frac_le"]["0.01"] for r in rs) >= 0.99:
            cap = rho
        else:
            break
    return cap


Dd = E2("E2_capacity_dense_d64.json")
rs = Dd["dense-relu-D4096-lam1e-06"]
m, h = mci(at(rs, 1.1, "mean_err"))
pred = at(rs, 1.1, "pred_dense_ls")[0]
chk("P1/C-H1-3: D=4,096 mean e at 1.1 D 0.0913 ± 0.0085 vs 0.0908 (N = 4,505) [drafts: 0.0909 = 1 - 1/1.1]", "E2_capacity_dense_d64.json", "dense-relu-D4096-lam1e-06 curve[rho=1.1].mean_err / pred_dense_ls",
    f"{m:.4f} ± {h:.4f} vs {pred:.4f}", (r3(m, 4), r3(h, 4), r3(pred, 4)) == (0.0913, 0.0085, 0.0908))
m, h = mci(at(rs, 2.0, "mean_err"))
chk("D=4,096 mean e at 2 D 0.506 ± 0.027 vs 0.500", "E2_capacity_dense_d64.json", "dense-relu-D4096-lam1e-06 curve[rho=2.0].mean_err",
    f"{m:.4f} ± {h:.4f}", (r3(m, 3), r3(h, 3)) == (0.506, 0.027))
m, h = mci(at(rs, 1.1, "frac_le", "0.01"))
chk("P2/C-H1-3: frac e<=1e-2 at 1.1 D 0.267 ± 0.017 (pred 0.260)", "E2_capacity_dense_d64.json", "dense-relu-D4096-lam1e-06 curve[rho=1.1].frac_le['0.01']",
    f"{m:.4f} ± {h:.4f}", (r3(m, 3), r3(h, 3)) == (0.267, 0.017))
f2 = [mci(at(Dd[c], 2.0, "frac_le", "0.01"))[0] for c in ("dense-relu-D1024-lam1e-06", "dense-relu-D4096-lam1e-06")]
pf2 = 2 * stats.norm.cdf(math.sqrt(0.01 * 2.0 / 1.0)) - 1
chk("P2: 0.113 vs 0.112 at 2 D", "E2_capacity_dense_d64.json", "frac_le['0.01'] at rho=2.0 (D=1024, 4096, lam=1e-6); pred P(|g|<=sqrt(0.02))",
    f"{f2[0]:.4f}, {f2[1]:.4f} vs {pf2:.4f}", r3(pf2, 3) == 0.112 and any(r3(x, 3) == 0.113 for x in f2))
mx = max(max(at(Dd[f"dense-relu-D{D}-lam1e-06"], 1.0, "max_err")) for D in (256, 1024, 4096))
mx5 = max(max(at(Dd[f"dense-relu-D{D}-lam1e-06"], 0.5, "max_err")) for D in (256, 1024, 4096))
mx9 = max(max(at(Dd[f"dense-relu-D{D}-lam1e-06"], 0.9, "max_err")) for D in (256, 1024, 4096))
chk("lam=1e-6: every fact e <= 1e-10 up to N = 0.9 D, <= 4e-4 at N = D; max e at D/2 1e-13 [drafts: 'e <= 1e-7 up to N = D']", "E2_capacity_dense_d64.json", "max max_err at rho=0.9 / 1.0 / 0.5, lam=1e-6, D=256/1k/4k",
    f"{mx9:.1e} / {mx:.1e} / {mx5:.1e}", mx9 <= 1e-10 and f"{mx:.0e}" == "4e-04" and mx5 < 2e-13)
caps = {c: epscap(rs) for c, rs in Dd.items()}
chk("eps-capacity 1.0 D (lam 1e-6), 0.9 D (1e-3), 0.5-0.9 D (0.1)", "E2_capacity_dense_d64.json", "eps-capacity per config (analyze.py rule)",
    ", ".join(f"{c.split('relu-')[1]}:{v}" for c, v in caps.items()),
    all(v == 1.0 for c, v in caps.items() if c.endswith("lam1e-06")) and all(v == 0.9 for c, v in caps.items() if c.endswith("lam0.001"))
    and sorted(v for c, v in caps.items() if c.endswith("lam0.1")) == [0.5, 0.75, 0.9])
D8 = E2("E2_capacity_dense_d8.json")
c8 = {c: epscap(rs) for c, rs in D8.items()}
chk("d=8 keys: 0.9-1.0 D at lam <= 1e-3; 0-0.25 D at lam = 0.1", "E2_capacity_dense_d8.json", "eps-capacity per config, 3 seeds each",
    ", ".join(f"{c.split('relu-')[1]}:{v}" for c, v in c8.items()),
    all(0.9 <= v <= 1.0 for c, v in c8.items() if not c.endswith("lam0.1")) and sorted(v for c, v in c8.items() if c.endswith("lam0.1")) == [0.0, 0.0, 0.25]
    and all(len(rs) == 3 for rs in D8.values()))
Rt = E2("E2_capacity_routed_d64.json")
rs = Rt["routed-D65536-b64"]
m, h = mci(at(rs, 1.0, "mean_err"))
bb = at(rs, 1.0, "pred_balls_bins")[0]
chk("routed D=65,536 b=64 mean e at N = D 0.0504 ± 0.0012 vs 0.050", "E2_capacity_routed_d64.json", "routed-D65536-b64 rho=1.0 mean_err / pred_balls_bins",
    f"{m:.4f} ± {h:.4f} vs {bb:.4f}", (r3(m, 4), r3(h, 4), r3(bb, 3)) == (0.0504, 0.0012, 0.05))
rs = Rt["routed-D65536-b256"]
m, h = mci(at(rs, 1.0, "mean_err"))
bb = at(rs, 1.0, "pred_balls_bins")[0]
chk("routed b=256 0.0251 ± 0.0024 vs 0.025", "E2_capacity_routed_d64.json", "routed-D65536-b256 rho=1.0 mean_err / pred_balls_bins",
    f"{m:.4f} ± {h:.4f} vs {bb:.4f}", (r3(m, 4), r3(h, 4), r3(bb, 3)) == (0.0251, 0.0024, 0.025))
rc = {c: epscap(rs) for c, rs in Rt.items()}
f075 = min(at(Rt["routed-D16384-b64"], 0.75, "frac_le", "0.01"))
chk("routed eps-capacity: b=64 0.75 D at D=1k/4k/65k but 0.50 D at 16k (min seed 0.986 at 0.75 D); b=256 0.90 D at 1k, 0.75 D at 4k-65k",
    "E2_capacity_routed_d64.json", "eps-capacity per config; min frac_le at rho=0.75 for D16384-b64",
    ", ".join(f"{c[7:]}:{v}" for c, v in rc.items()) + f"; min f@0.75 = {f075:.4f}",
    rc == {"routed-D1024-b64": 0.75, "routed-D1024-b256": 0.9, "routed-D4096-b64": 0.75, "routed-D4096-b256": 0.75,
           "routed-D16384-b64": 0.5, "routed-D16384-b256": 0.75, "routed-D65536-b64": 0.75, "routed-D65536-b256": 0.75}
    and r3(f075, 3) == 0.986)
m, _ = mci(at(Rt["routed-D65536-b64"], 1.1, "frac_le", "0.01"))
md, _ = mci(at(Dd["dense-relu-D1024-lam1e-06"], 1.1, "frac_le", "0.01"))
chk("at 1.1 D routed b=64 keeps 44% within 1e-2 vs 26% dense", "E2_capacity_routed_d64.json / _dense_d64.json", "frac_le at rho=1.1 (routed-D65536-b64; dense-D1024-lam1e-6)",
    f"{m:.3f} vs {md:.3f}", round(m * 100) == 44 and round(md * 100) == 26)
Ar = E2("E2_capacity_arrow_d64.json")
rs = Ar["arrow-D4096+g256-b64"]
m, h = mci(at(rs, 1.1, "mean_err"))
chk("arrowhead eps-capacity 0.9 (D+g); mean e at 1.1 0.0924 ± 0.0065 vs 0.091", "E2_capacity_arrow_d64.json", "arrow-D4096+g256-b64 eps-capacity, rho=1.1 mean_err",
    f"cap {epscap(rs)}, {epscap(Ar['arrow-D16384+g512-b256'])}; {m:.4f} ± {h:.4f}", epscap(rs) == 0.9 and (r3(m, 4), r3(h, 4)) == (0.0924, 0.0065))
W = E2("E2_capacity_wta_d64.json")
w = [mci(at(W[c], 1.0, "mean_err"))[0] for c in ("wta-D1024-k128", "wta-D1024-k32", "wta-D1024-k8", "wta-D4096-k8")]
chk("WTA mean e at N = D: 0.001 (k=128), 0.052 (k=32), 0.26-0.37 (k=8)", "E2_capacity_wta_d64.json", "mean_err at rho=1.0",
    ", ".join(f"{x:.4f}" for x in w), (r3(w[0], 3), r3(w[1], 3), r3(w[2], 2), r3(w[3], 2)) == (0.001, 0.052, 0.26, 0.36))
Ap = E2("E2_capacity_approx_d64.json")
d1, d4 = mci(at(Ap["diag-D1024"], 1.0, "mean_err"))[0], mci(at(Ap["diag-D4096"], 1.0, "mean_err"))[0]
dw = mci(at(Ap["diagwta-D1024-k32"], 1.0, "mean_err"))[0]
chk("diagonal readout mean e 26-344 x Var(y) at N = D [draft: 26-400]; WTA-Hebbian 0.94", "E2_capacity_approx_d64.json", "mean_err rho=1.0 (diag-D1024, diag-D4096, diagwta-D1024-k32)",
    f"{d1:.1f}, {d4:.1f}, {dw:.4f}", round(d1) == 26 and round(d4) == 344 and r3(dw, 2) == 0.94)
chk("FD eps-capacity = ell (ell=512 of D=1,024 -> 0.5 D; passes 0.5, fails 0.75)", "E2_capacity_approx_d64.json", "eps-capacity fd-D1024-ell512, fd-D4096-ell2048",
    f"{epscap(Ap['fd-D1024-ell512'])}, {epscap(Ap['fd-D4096-ell2048'])}", epscap(Ap["fd-D1024-ell512"]) == 0.5 and epscap(Ap["fd-D4096-ell2048"]) == 0.5)

# ---------------- E3
E3 = L("E3_interference.json")
by = collections.defaultdict(list)
for r in E3["dense"]:
    by[r["lam"]].append(r)


def med(lam, k, key):
    return float(np.median([r["curve"][k][key] for r in by[lam]]))


rho = [p["rho"] for p in by[1e-6][0]["curve"]]
k25, k99, k10 = rho.index(0.25), rho.index(0.99), rho.index(1.0)
v = [med(l, k25, "rms_delta") for l in (1e-6, 1e-3, 0.1)]
chk("rms Delta at N = D/4: 9e-10 / 9e-7 / 9e-5 for lam = 1e-6 / 1e-3 / 0.1", "E3_interference.json", "median over seeds dense.curve[rho=0.25].rms_delta",
    ", ".join(f"{x:.2e}" for x in v), [f"{x:.0e}" for x in v] == ["9e-10", "9e-07", "9e-05"])
sm = {(l, p["rho"]): max(r["curve"][i]["sm_identity_err"] for r in by[l]) for l in by for i, p in enumerate(by[l][0]["curve"])}
worst = max(sm, key=sm.get)
rest = max(v for k, v in sm.items() if k != worst)
chk("SM identity <= 6e-8 (worst: N = D, lam 1e-6); elsewhere <= 1.6e-10 [draft: <= 1e-10]", "E3_interference.json", "max sm_identity_err per (lam, rho)",
    f"worst {sm[worst]:.2e} at {worst}; rest max {rest:.2e}", worst == (1e-6, 1.0) and f"{sm[worst]:.0e}" == "6e-08" and f"{rest:.1e}" == "1.6e-10")
n1, n2 = med(1e-6, k25, "novelty"), med(1e-6, k99, "novelty")
chk("novelty 0.11 at N = D/4 -> 7.5e-4 at 0.99 D", "E3_interference.json", "median novelty rho=0.25 / 0.99", f"{n1:.3f} -> {n2:.2e}", r3(n1, 2) == 0.11 and f"{n2:.1e}" == "7.5e-04")
sp = [mci([p["curve"][i]["spearman_absdelta_abscos"] for p in by[l]])[0] for l in by for i in range(len(rho))]
sp_seed = [p["curve"][i]["spearman_absdelta_abscos"] for l in by for p in by[l] for i in range(len(rho))]
chk("Spearman(|Delta|,|cos|) 0.01-0.19 (KB: <= 0.19)", "E3_interference.json", "seed-mean range / per-seed max of spearman_absdelta_abscos",
    f"means {min(sp):.3f}-{max(sp):.3f}; per-seed max {max(sp_seed):.3f}", r3(min(sp), 2) == 0.01 and max(sp_seed) <= 0.195)
rt = [x for r in E3["routed"] for x in r["res"]]
wt = [x for r in E3["wta"] for x in r["res"]]
chk("routed: other-block facts bit-identical 24/24; WTA disjoint-support facts unchanged 0%", "E3_interference.json", "routed[].res other_block_bit_identical; wta[].res disjoint_frac_exact_zero",
    f"{sum(x['other_block_bit_identical'] for x in rt)}/{len(rt)}; {np.mean([x['disjoint_frac_exact_zero'] for x in wt]):.3f}",
    len(rt) == 24 and all(x["other_block_bit_identical"] for x in rt) and np.mean([x["disjoint_frac_exact_zero"] for x in wt]) == 0.0)

# ---------------- E4 / E5
def G(stream):
    by = collections.defaultdict(dict)
    for g in ("hybrid", "kernel", "tpr", "routed", "sketch", "mlp"):
        p = os.path.join(R, f"E4_{stream}_{g}.json")
        if os.path.exists(p):
            for r in L(f"E4_{stream}_{g}.json"):
                by[r["config"]][r["seed"]] = r
    return by


C, CI, DG = G("comp"), G("cigauss"), G("digits")


def mean(by, c, key):
    return mci([r[key] for r in by[c].values()])


def pair(by, a, b, key):
    s = sorted(set(by[a]) & set(by[b]))
    return mci([by[a][x][key] - by[b][x][key] for x in s]) + (len(s),)


hv = [mean(C, c, "heldout_final")[0] for c in ("rff-D256", "rff-D1024", "rff-D4096", "rff-D16384", "rff-D65536", "rbf-Dinf")]
chk("comp held-out 0.592 / 0.813 / 0.864 / 0.892 / 0.902 / 0.905 (D = 256..65k, inf)", "E4_comp_hybrid.json, E4_comp_kernel.json", "mean heldout_final, 3 seeds",
    ", ".join(f"{x:.4f}" for x in hv), [r3(x, 3) for x in hv] == [0.592, 0.813, 0.864, 0.892, 0.902, 0.905] and all(len(C[c]) == 3 for c in ("rff-D256", "rbf-Dinf")))
m, h, n = pair(C, "rff-D65536", "rff-D4096", "heldout_final")
m2, h2, _ = pair(C, "rbf-Dinf", "rff-D65536", "heldout_final")
chk("paired 65k - 4k = +0.037 ± 0.004; inf - 65k = +0.0036 ± 0.0028", "E4_comp_hybrid.json, E4_comp_kernel.json", "paired heldout_final diffs (same seeds)",
    f"{m:.4f} ± {h:.4f} (n={n}); {m2:.4f} ± {h2:.4f}", (r3(m, 3), r3(h, 3), r3(m2, 4), r3(h2, 4)) == (0.037, 0.004, 0.0036, 0.0028))
t = mean(C, "tpr-dx512-lam0.01", "heldout_final")[0]
m, h, _ = pair(C, "tpr-dx512-lam0.01", "rbf-Dinf", "heldout_final")
m2, h2, _ = pair(C, "tpr-dx512-lam0.01", "rff-D4096", "heldout_final")
Dt = C["tpr-dx512-lam0.01"][0]["resources"]["D"]
chk("TPR dx=512 (D = 4,609): held-out 0.918, +0.0133 ± 0.0009 vs D = inf, +0.054 ± 0.008 vs RFF 4k", "E4_comp_tpr.json", "heldout_final, paired diffs, resources.D",
    f"{t:.4f}; {m:.4f} ± {h:.4f}; {m2:.4f} ± {h2:.4f}; D={Dt}", (r3(t, 3), r3(m, 4), r3(h, 4), r3(m2, 3), r3(h2, 3), Dt) == (0.918, 0.0133, 0.0009, 0.054, 0.008, 4609))
t2 = mean(C, "tpr-dx512-lam0.001", "heldout_final")[0]
chk("TPR lam = 1e-3 variant worse: 0.875", "E4_comp_tpr.json", "tpr-dx512-lam0.001 mean heldout_final", f"{t2:.4f}", r3(t2, 3) == 0.875)
mh, mf = mean(C, "mlp-replay-full", "heldout_final")[0], mean(C, "mlp-replay-full", "acc_final")[0]
pb = C["mlp-replay-full"][0]["resources"]
chk("MLP + full replay: 0.851 held-out, 0.898 trained, 1.31 MB, 6,400 samples", "E4_comp_mlp.json", "mlp-replay-full heldout_final, acc_final, resources",
    f"{mh:.4f}, {mf:.4f}, {pb['persistent_bytes']} B, {pb['stored_samples']}", (r3(mh, 3), r3(mf, 3), r3(pb["persistent_bytes"] / 1e6, 2), pb["stored_samples"]) == (0.851, 0.898, 1.31, 6400))
a1, a2, _ = pair(C, "rbf-Dinf", "mlp-replay-full", "heldout_final")
b1, b2, _ = pair(C, "rbf-Dinf", "mlp-replay-full", "acc_final")
c1, c2, _ = pair(C, "tpr-dx512-lam0.01", "mlp-replay-full", "heldout_final")
d1_, d2_, _ = pair(C, "rff-D4096", "mlp-replay-full", "heldout_final")
chk("kernel - MLP +0.055 ± 0.029 held-out (table 0.0545), +0.020 ± 0.003 trained; TPR - MLP +0.068 ± 0.030; RFF 4k - MLP +0.014 ± 0.025",
    "E4_comp_*.json", "paired diffs",
    f"{a1:.5f} ± {a2:.4f}; {b1:.4f} ± {b2:.4f}; {c1:.4f} ± {c2:.4f}; {d1_:.4f} ± {d2_:.4f}",
    (round(a1, 3) in (0.054, 0.055), r3(a2, 3), r3(b1, 3), r3(b2, 3), r3(c1, 3), r3(c2, 3), r3(d1_, 3), r3(d2_, 3)) == (True, 0.029, 0.02, 0.003, 0.068, 0.03, 0.014, 0.025))
th = mean(C, "mlp-replay-tight10pct", "heldout_final")[0]
f1, f2_ = mean(C, "mlp-replay-full", "forgetting_max")[0], mean(C, "mlp-replay-tight10pct", "forgetting_max")[0]
chk("MLP 10% buffer: 0.826 held-out; forgetting_max 0.021 -> 0.061", "E4_comp_mlp.json", "mlp-replay-tight10pct heldout_final; forgetting_max full/tight",
    f"{th:.4f}; {f1:.4f} -> {f2_:.4f}", (r3(th, 3), r3(f1, 3), r3(f2_, 3)) == (0.826, 0.021, 0.061))
fm = {c: mean(C, c, "forgetting_max")[0] for c in ("rff-D256", "rff-D1024", "rff-D4096", "rff-D16384", "rff-D65536", "rbf-Dinf")}
chk("comp forgetting_max <= 0.02 for exact learners with D >= 1k; 0.119 at D = 256", "E4_comp_hybrid.json, E4_comp_kernel.json", "mean forgetting_max",
    ", ".join(f"{c}:{v:.3f}" for c, v in fm.items()), max(v for c, v in fm.items() if c != "rff-D256") <= 0.02 and r3(fm["rff-D256"], 3) == 0.119)
rh = [mean(C, f"routed-B{B}-b256", "heldout_final")[0] for B in (16, 64, 256)]
ns = [len(C[f"routed-B{B}-b256"]) for B in (16, 64, 256)]
chk("comp routed held-out 0.56 / 0.25 / -0.11 (B = 16/64/256, 3 seeds) [F14/P11/C-H1-10 drafts: 0.56 / 0.20 / -0.16 = seed 0]", "E4_comp_routed.json",
    "mean heldout_final routed-B*-b256; n seeds", ", ".join(f"{x:.4f}" for x in rh) + f"; n={ns}", [r3(x, 2) for x in rh] == [0.56, 0.25, -0.11] and ns == [3, 3, 3])
s0 = [C[f"routed-B{B}-b256"][0]["heldout_final"] for B in (16, 64, 256)]
chk("(provenance of the stale draft values) seed-0 routed held-out 0.56 / 0.20 / -0.16", "E4_comp_routed.json", "seed 0 heldout_final",
    ", ".join(f"{x:.4f}" for x in s0), [r3(x, 2) for x in s0] == [0.56, 0.2, -0.16])
m, h, n = pair(C, "routed-B64-b256", "rff-D16384", "heldout_final")
chk("routed B=64 - dense D=16k = -0.645 ± 0.153", "E4_comp_routed.json, E4_comp_hybrid.json", "paired heldout_final", f"{m:.4f} ± {h:.4f} (n={n})", (r3(m, 3), r3(h, 3), n) == (-0.645, 0.153, 3))
ah = mean(C, "arrow-B64-b256-g1024", "heldout_final")[0]
m, h, n = pair(C, "arrow-B64-b256-g1024", "rff-D1024", "heldout_final")
chk("arrowhead g=1,024 comp held-out 0.75 (3 seeds) [draft 0.77 = 2-seed value at 13:00]; minus dense D=1k -0.061 ± 0.027", "E4_comp_routed.json",
    "arrow-B64-b256-g1024 mean heldout_final; paired vs rff-D1024", f"{ah:.4f} (n={len(C['arrow-B64-b256-g1024'])}); {m:.4f} ± {h:.4f} (n={n})",
    r3(ah, 2) == 0.75 and len(C["arrow-B64-b256-g1024"]) == 3 and (r3(m, 3), r3(h, 3)) == (-0.061, 0.027))
ac = [mean(CI, c, "acc_final")[0] for c in ("rff-D1024", "rff-D4096", "rff-D16384", "rff-D65536", "relu-D4096", "rbf-Dinf", "rff-D4096-exact")]
fc = [mean(CI, c, "forgetting_max")[0] for c in ("rff-D1024", "rff-D4096", "rff-D16384", "rff-D65536", "relu-D4096", "rbf-Dinf", "rff-D4096-exact")]
chk("cigauss exact D >= 1k: 0.996-0.999, forgetting_max <= 0.03; D = 256: 0.940", "E4_cigauss_hybrid.json, _kernel, _sketch", "mean acc_final / forgetting_max",
    f"acc {min(ac):.4f}-{max(ac):.4f}; fmax {max(fc):.4f}; D256 {mean(CI, 'rff-D256', 'acc_final')[0]:.4f}",
    r3(min(ac), 3) == 0.996 and r3(max(ac), 3) == 0.999 and max(fc) <= 0.0305 and r3(mean(CI, "rff-D256", "acc_final")[0], 3) == 0.94)
v = [mean(CI, c, k)[0] for c, k in (("mlp-replay-full", "acc_final"), ("mlp-replay-full", "forgetting_max"), ("mlp-replay-tight10pct", "acc_final"), ("mlp-replay-tight10pct", "forgetting_max"))]
chk("cigauss MLP full 0.948 (fmax 0.17); 10% buffer 0.54 (fmax 0.81)", "E4_cigauss_mlp.json", "mean acc_final, forgetting_max", ", ".join(f"{x:.4f}" for x in v),
    (r3(v[0], 3), r3(v[1], 2), r3(v[2], 2), r3(v[3], 2)) == (0.948, 0.17, 0.54, 0.81))
rc_ = [mean(CI, f"routed-B{B}-b256", "acc_final")[0] for B in (16, 64, 256)]
aci = mean(CI, "arrow-B64-b256-g1024", "acc_final")[0]
ref = mean(CI, "rff-D4096-exact", "acc_final")[0]
chk("cigauss routed 0.51-0.78 (3 seeds) [header draft 0.51-0.77]; loss vs dense exact 22-49 pts [draft 23-49]; arrowhead 0.74 (3 seeds) [drafts: 0.73 at seed 0]",
    "E4_cigauss_routed.json, E4_cigauss_sketch.json", "mean acc_final routed-B*, arrow; rff-D4096-exact",
    f"{', '.join(f'{x:.4f}' for x in rc_)}; arrow {aci:.4f} (n={len(CI['arrow-B64-b256-g1024'])}); ref {ref:.4f}; loss {100*(ref-max(rc_)):.1f}-{100*(ref-min(rc_)):.1f}",
    (r3(min(rc_), 2), r3(max(rc_), 2), r3(aci, 2), round(100 * (ref - max(rc_))), round(100 * (ref - min(rc_)))) == (0.51, 0.78, 0.74, 22, 49)
    and all(len(CI[f"routed-B{B}-b256"]) == 3 for B in (16, 64, 256)) and len(CI["arrow-B64-b256-g1024"]) == 3)
dd = [mean(DG, c, "acc_final")[0] for c in ("rff-D1024", "rff-D4096", "rff-D16384", "rff-D65536", "relu-D4096", "rbf-Dinf", "rff-D4096-exact")]
v = [mean(DG, c, k)[0] for c, k in (("mlp-replay-full", "acc_final"), ("mlp-replay-full", "forgetting_max"), ("mlp-replay-tight10pct", "acc_final"))]
chk("digits exact D >= 1k 0.989-0.991; MLP full 0.930 (fmax 0.145); 10% buffer 0.868", "E4_digits_*.json", "mean acc_final / forgetting_max",
    f"{min(dd):.4f}-{max(dd):.4f}; {', '.join(f'{x:.4f}' for x in v)}", (r3(min(dd), 3), r3(max(dd), 3), r3(v[0], 3), r3(v[1], 3), r3(v[2], 3)) == (0.989, 0.991, 0.93, 0.145, 0.868))
rd = [mean(DG, f"routed-B{B}-b256", "acc_final")[0] for B in (16, 64, 256)]
ad = mean(DG, "arrow-B64-b256-g1024", "acc_final")[0]
refd = mean(DG, "rff-D4096-exact", "acc_final")[0]
chk("digits routed 0.92-0.96, loses 3-7 pts vs dense exact [drafts: 3-8]; arrowhead 0.971 vs 0.991", "E4_digits_routed.json, E4_digits_sketch.json", "mean acc_final",
    f"{', '.join(f'{x:.4f}' for x in rd)}; arrow {ad:.4f}; ref {refd:.4f}; loss {100*(refd-max(rd)):.1f}-{100*(refd-min(rd)):.1f}",
    (r3(min(rd), 2), r3(max(rd), 2), r3(ad, 3), r3(refd, 3), round(100 * (refd - max(rd))), round(100 * (refd - min(rd)))) == (0.92, 0.96, 0.971, 0.991, 3, 7))
e7 = (mean(DG, "rff-D4096-fd1024", "acc_final")[0], mean(CI, "rff-D4096-fd1024", "acc_final")[0], mean(C, "rff-D4096-fd1024", "heldout_final")[0],
      mean(DG, "rff-D4096-exact", "acc_final")[0], mean(CI, "rff-D4096-exact", "acc_final")[0], mean(C, "rff-D4096-exact", "heldout_final")[0])
chk("E7: fd1024 vs exact: digits 0.991/0.991, Gaussian 0.998/0.999, comp held-out 0.862/0.867", "E4_*_sketch.json", "mean acc_final / heldout_final",
    ", ".join(f"{x:.4f}" for x in e7), [r3(x, 3) for x in e7] == [0.991, 0.998, 0.862, 0.991, 0.999, 0.867])
l256 = (e7[3] - mean(DG, "rff-D4096-fd256", "acc_final")[0], e7[4] - mean(CI, "rff-D4096-fd256", "acc_final")[0], e7[5] - mean(C, "rff-D4096-fd256", "heldout_final")[0])
l64 = (e7[3] - mean(DG, "rff-D4096-fd64", "acc_final")[0], e7[4] - mean(CI, "rff-D4096-fd64", "acc_final")[0], mean(C, "rff-D4096-fd64", "heldout_final")[0])
chk("E7: ell=256 costs 0.003 / 0.019 / 0.027; ell=64 costs 0.019 / 0.124, comp held-out 0.28 [draft: 0.002 / 0.020 / 0.027 and 0.019 / 0.125 = differences of rounded table means]", "E4_*_sketch.json", "exact minus fd (raw means)",
    ", ".join(f"{x:.5f}" for x in l256) + " | " + ", ".join(f"{x:.5f}" for x in l64),
    [r3(x, 3) for x in l256] == [0.003, 0.019, 0.027] and (r3(l64[0], 3), r3(l64[1], 3), r3(l64[2], 2)) == (0.019, 0.124, 0.28))
sz = {nm: [by_[c][0]["resources"]["persistent_bytes"] / 1e6 for c in ("rff-D4096-fd1024", "rff-D4096-exact", "rff-D4096-fd256")] for by_, nm in ((C, "comp"), (CI, "cigauss"), (DG, "digits"))}
lo_ = [min(v[i] for v in sz.values()) for i in range(3)]; hi_ = [max(v[i] for v in sz.values()) for i in range(3)]
chk("E7 sizes: ell=1,024 34-37 MB, exact primal 134-137 MB, ell=256 8.5-11.7 MB (stream-dependent m) [draft: 34 / 134 / 8.7 MB]", "E4_*_sketch.json", "resources.persistent_bytes per stream",
    "; ".join(f"{k}: " + "/".join(f"{x:.2f}" for x in v) for k, v in sz.items()),
    (round(lo_[0]), round(hi_[0]), round(lo_[1]), round(hi_[1]), r3(lo_[2], 1), r3(hi_[2], 1)) == (34, 37, 134, 137, 8.5, 11.7))
SW = {(r["stream"], r["B"], r["lam"]): r for r in L("E4_routed_lam_sweep.json")}
best16 = max((v["held"], l) for (s, B, l), v in SW.items() if s == "comp" and B == 16)
best64 = max((v["held"], l) for (s, B, l), v in SW.items() if s == "comp" and B == 64)
used = L("E4_tune_comp.json")["best"]["hybrid"]["lam"]
chk("comp lam sweep: best held-out lam is the one used (0.01)", "E4_routed_lam_sweep.json, E4_tune_comp.json", "argmax held per B vs best.hybrid.lam",
    f"B16 best {best16}, B64 best {best64}, used {used}", best16[1] == used and abs(SW[('comp', 64, used)]['held'] - best64[0]) < 5e-4)


# P1 at every checkpoint >= 1.0 D (lam = 1e-6)
okp = []
for D in (256, 1024, 4096):
    rs = Dd[f"dense-relu-D{D}-lam1e-06"]
    for k, p in enumerate(rs[0]["curve"]):
        if p["rho"] >= 1.0:
            m_, lo_, hi_ = mean_ci([r["curve"][k]["mean_err"] for r in rs])
            okp.append(lo_ - 1e-12 <= p["pred_dense_ls"] <= hi_ + 1e-12)
chk("P1: (1 - D/N)_+ inside the 3-seed CI at every checkpoint rho >= 1, D = 256-4,096, lam = 1e-6", "E2_capacity_dense_d64.json", "mean_ci(mean_err) vs pred_dense_ls, 15 checkpoints",
    f"{sum(okp)}/{len(okp)} inside", all(okp) and len(okp) == 15)
f256 = (mean(C, "rff-D256", "forgetting_max")[0], mean(CI, "rff-D256", "forgetting_max")[0], mean(DG, "rff-D256", "forgetting_max")[0])
fbig = max(mean(by_, c, "forgetting_max")[0] for by_ in (C, CI, DG) for c in ("rff-D1024", "rff-D4096", "rff-D16384", "rff-D65536", "rbf-Dinf"))
chk("H1.f: forgetting_max at D = 256 0.12 / 0.16 / 0.015 (comp / Gaussian CI / digits); <= 0.03 for every exact RFF/kernel learner with D >= 1k", "E4_{comp,cigauss,digits}_{hybrid,kernel}.json", "mean forgetting_max",
    ", ".join(f"{x:.4f}" for x in f256) + f"; max D>=1k {fbig:.4f}", (r3(f256[0], 2), r3(f256[1], 2), r3(f256[2], 3)) == (0.12, 0.16, 0.015) and fbig <= 0.0305)
na = [all(r["learning_acc"] is None or (isinstance(r["learning_acc"], float) and math.isnan(r["learning_acc"])) for r in by_[c].values())
      for by_ in (C, CI, DG) for c in ("rff-D16384", "rff-D65536")]
chk("§9/H1.f: D >= 16,384 runs use checkpoint evaluation only (learning_acc n/a) on all three streams [draft §9: 'comp-stream dense runs at D = 65,536']", "E4_*_hybrid.json", "learning_acc for rff-D16384/65536",
    f"{sum(na)}/{len(na)} configs n/a", all(na))
for by_, nm in ((C, "comp"), (CI, "cigauss"), (DG, "digits")):
    pass
ns_all = {nm: sorted({len(v) for v in by_.values()}) for by_, nm in ((C, "comp"), (CI, "cigauss"), (DG, "digits"))}
chk("§4 protocol: seeds 0, 1, 2 for every E4/E5 row (no n < 3 left after the 13:02 run)", "E4_*.json", "number of seeds per config", str(ns_all), all(v == [3] for v in ns_all.values()))

# ---------------- E6
E6 = L("E6_persistence.json")
bd = {r["learner"]: r["max_abs_batch_diff"] for r in E6["results"]}
f64 = {k: v for k, v in bd.items() if k != "mlp_replay"}
chk("E6: 9 learners reload + resume bit-identical; batch vs single up to 8.2e-12 float64 (kernel; others <= 2.3e-14), 6.0e-7 fp32 MLP [drafts: 'up to 2e-14 (float64)']",
    "E6_persistence.json", "results[].reload/resume_bit_identical, max_abs_batch_diff",
    f"n={len(E6['results'])}; all True={all(r['reload_bit_identical'] and r['resume_bit_identical'] for r in E6['results'])}; kernel {bd['kernel_inf']:.1e}; max other f64 {max(v for k, v in f64.items() if k != 'kernel_inf'):.1e}; mlp {bd['mlp_replay']:.1e}",
    len(E6["results"]) == 9 and all(r["reload_bit_identical"] and r["resume_bit_identical"] for r in E6["results"])
    and f"{bd['kernel_inf']:.1e}" == "8.2e-12" and f"{max(v for k, v in f64.items() if k != 'kernel_inf'):.1e}" == "2.3e-14" and f"{bd['mlp_replay']:.0e}" == "6e-07")

# ---------------- E8
E8 = {(r["D"], r["k"], r["N"]): r for r in L("E8_wta_nnz.json")}
a, b, c = E8[(16384, 16, 100000)], E8[(16384, 64, 30000)], E8[(65536, 32, 30000)]
chk("E8: 0.035 vs 0.091 (D=16k,k=16,N=1e5); 0.128 vs 0.367 (k=64,N=3e4); 0.25 GB vs 34 GB (D=65k,k=32,N=3e4)", "E8_wta_nnz.json", "frac_of_dense, uniform_pred_frac, sparse/dense_bytes_GB",
    f"{a['frac_of_dense']:.4f}/{a['uniform_pred_frac']:.4f}; {b['frac_of_dense']:.4f}/{b['uniform_pred_frac']:.4f}; {c['sparse_bytes_GB']:.3f}/{c['dense_bytes_GB']:.2f}",
    (r3(a["frac_of_dense"], 3), r3(a["uniform_pred_frac"], 3), r3(b["frac_of_dense"], 3), r3(b["uniform_pred_frac"], 3), r3(c["sparse_bytes_GB"], 2), round(c["dense_bytes_GB"])) == (0.035, 0.091, 0.128, 0.367, 0.25, 34))

# ---------------- E9
E9 = L("E9_protect.json")
n = sum(r["bit_checks"] for r in E9["A"])
mm = sum(r["bit_mismatches"] + r["checksum_mismatches"] for r in E9["A"])
rej = np.mean([r["rejected_samples"] / r["n_stream"] for r in E9["A"]])
nf = [r["n_protected_facts"] for r in E9["A"]]
chk("E9 A: 0 mismatches in 760,900 comparisons; 3 x 10^6 facts; 12.5% rejected; ~2.5k protected facts in 32 blocks; 3/n = 3.9e-6", "E9_protect.json",
    "A[].bit_checks, bit_mismatches, checksum_mismatches, n_stream, rejected_samples, n_protected_facts",
    f"n={n}, mismatches={mm}, streamed={sum(r['n_stream'] for r in E9['A'])}, rejected {rej:.4f}, facts {nf}, 3/n={3/n:.2e}",
    n == 760900 and mm == 0 and sum(r["n_stream"] for r in E9["A"]) == 3_000_000 and r3(rej, 3) == 0.125 and 2500 <= np.mean(nf) < 2550 and f"{3/n:.1e}" == "3.9e-06"
    and all(r["n_protected_blocks"] == 32 for r in E9["A"]))
fu = [r["frac_old_facts_in_untouched_cells"] for r in E9["B"]]
ch = [r["touched_rms_change"] for r in E9["B"]]
chk("E9 B: ~75% of old facts in untouched cells, all bit-identical; touched cells change ~2e-4 rms", "E9_protect.json", "B[].frac_old_facts_in_untouched_cells, untouched_all_bit_identical, touched_rms_change",
    f"{', '.join(f'{x:.3f}' for x in fu)}; {all(r['untouched_all_bit_identical'] for r in E9['B'])}; {', '.join(f'{x:.2e}' for x in ch)}",
    all(0.74 <= x <= 0.76 for x in fu) and all(r["untouched_all_bit_identical"] for r in E9["B"]) and all(1.5e-4 <= x <= 2.5e-4 for x in ch))

# arithmetic checks (storage efficiency, T3(d))
dense = 8 * (4096 * 4097 / 2 + 4096) / 4096
routed_p = 8 * ((256 + 1) / 2 + 1) / 0.86
routed_s = 8 * (256 + 1) / 0.86
chk("T3(d)/§8: 16.4 kB/fact dense D=4,096 packed; routed b=256 ~1.2 kB packed / 2.4 kB as stored at 0.86 D; raw 0.52 kB (m = 1, d = 64)",
    "(arithmetic; formulas of §7)", "8(D(D+1)/2+D)/D; 8((b+1)/2+1)/0.86; 8(b+1)/0.86; 8(d+m)",
    f"{dense/1e3:.2f} kB; {routed_p/1e3:.2f} kB; {routed_s/1e3:.2f} kB; {8*65/1e3:.2f} kB",
    (r3(dense / 1e3, 1), r3(routed_p / 1e3, 1), r3(routed_s / 1e3, 1), 8 * 65) == (16.4, 1.2, 2.4, 520))

print("| # | number(s) in final text | file | key / computation | raw value | result |")
print("|---|---|---|---|---|---|")
for i, (t, f, k, v, ok) in enumerate(rows, 1):
    print(f"| {i} | {t} | `{f}` | {k} | {v} | {ok} |")
print(f"\nTOTAL {len(rows)} checks, mismatches {sum(r[4] != 'match' for r in rows)}")
