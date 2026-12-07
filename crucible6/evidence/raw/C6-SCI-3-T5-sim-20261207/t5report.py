import json, numpy as np
from scipy.stats import beta
D = "/tmp/claude-0/-workspace/041b8c6f-3695-4bfb-8274-cb7d9bd54777/scratchpad/diag4/"
V = json.load(open(D + "t5val.json")); P = json.load(open(D + "t5pow.json"))
def nb(c): return c["L"] in (12, 24) and c["share"] in ("ln1", 0.3, 0.6) and c["r"] in (8, 32, 128) and c["tau"] in (0.5, 1.0)
print(f"VALIDATION (seed 2002): {len(V)} cells x {V[0]['R']} reps; size counts INCONCLUSIVE as non-rejection")
for m in ("T5c", "T0", "T4"):
    s = np.array([c[f"size_{m}"] for c in V]); w = int(s.argmax())
    over = [c for c in V if c[f"size_{m}"] > 0.015]
    print(f"  {m}: worst cell {s.max():.4f} at {[V[w][k] for k in ('L', 'share', 'r', 'tau', 'p0')]}; cells > 1.5%: {len(over)} of {len(V)}; mean {s.mean():.4f}")
over = [c for c in V if c["size_T5c"] > 0.015]
for c in over[:10]:
    k = round(c["size_T5c"] * c["R"]); lo, hi = beta.ppf([0.025, 0.975], k, c["R"] - k + 1)[0], beta.ppf(0.975, k + 1, c["R"] - k)
    print("    T5c over bar:", {k_: c[k_] for k_ in ("L", "share", "r", "tau", "p0", "size_T5c", "abstain")}, f"95% CI {lo:.4f}-{hi:.4f}")
for L in (2, 3, 4, 6, 8, 12, 24, 48):
    cs = [c for c in V if c["L"] == L]
    print(f"  L {L:2d}: T5c abstention under null mean {np.mean([c['abstain'] for c in cs]):.3f}; worst size T5c {max(c['size_T5c'] for c in cs):.4f}, T0 {max(c['size_T0'] for c in cs):.3f}, T4 {max(c['size_T4'] for c in cs):.3f}")
nbv = [c for c in V if nb(c)]
print(f"  natural-bank-like cells (L 12/24, imbalance ln1/0.3/0.6, r 8-128, tau 0.5/1): {len(nbv)}; T5c abstention mean {np.mean([c['abstain'] for c in nbv]):.3f} (min {min(c['abstain'] for c in nbv):.3f}, max {max(c['abstain'] for c in nbv):.3f}); worst size T5c {max(c['size_T5c'] for c in nbv):.4f}, T0 {max(c['size_T0'] for c in nbv):.3f}, T4 {max(c['size_T4'] for c in nbv):.3f}")
for tau in (0.5, 1.0):
    for r in (8, 32, 128):
        cs = [c for c in nbv if c["tau"] == tau and c["r"] == r]
        print(f"     tau {tau} r {r:3d}: abstain {np.mean([c['abstain'] for c in cs]):.3f}")
print(f"POWER (seed 3003): {len(P)} cells x {P[0]['R']} reps (tau 0.5 / 1)")
for kind, q in sorted({(c["kind"], c["q"]) for c in P}):
    cs = [c for c in P if c["kind"] == kind and c["q"] == q]; ns = [c for c in cs if nb(c)]
    f = lambda xs, k: np.mean([c[k] for c in xs])
    print(f"  {kind:5s} q {q}: target {cs[0]['target']}: all cells T5c {f(cs, 'power_T5c'):.3f} (abstain {f(cs, 'abstain_T5c'):.3f}) T0 {f(cs, 'power_T0'):.3f} T4 {f(cs, 'power_T4'):.3f} | natural-bank-like T5c {f(ns, 'power_T5c'):.3f} (abstain {f(ns, 'abstain_T5c'):.3f}) T0 {f(ns, 'power_T0'):.3f} T4 {f(ns, 'power_T4'):.3f}")
    for L in (12, 24, 48):
        cl = [c for c in cs if c["L"] == L and c["r"] in (1, 8) and c["share"] == "ln0.5" and c["tau"] == 0.5]
        if cl: print(f"        L {L} balanced r<=8 tau .5: T5c {f(cl, 'power_T5c'):.3f} (abstain {f(cl, 'abstain_T5c'):.3f}) T0 {f(cl, 'power_T0'):.3f} T4 {f(cl, 'power_T4'):.3f}")
