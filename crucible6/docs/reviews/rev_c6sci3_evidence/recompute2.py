import json, sys
import numpy as np
from scipy.stats import beta
EV = sys.argv[1]
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
r = json.load(open(f"{EV}/results.json"))
def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi
Z = {t: np.load(f"{EV}/records_{t}.npz") for t in TYPES}
def col(t, c, k):
    return Z[t][f"{c}|{k}"]
# null cells
mx, mxhi = 0, 0
for t in TYPES:
    for c, v in r["types"][t]["cells"].items():
        if v["cell"]["k"] == 0 and v["cell"]["role"] == "primary" and "primary" in v:
            mx = max(mx, v["primary"]["rate"]); mxhi = max(mxhi, v["primary"]["ci95"][1])
print(f"null max rate {100*mx:.3f}% max hi {100*mxhi:.3f}%")
# bootstrap-only of binding control at k=1 (primary full cells)
b = []
for t in TYPES:
    for c, v in r["types"][t]["cells"].items():
        s = v["cell"]
        if s["rule"] == "full" and s["k"] == 1 and v.get("binding_control"):
            bc = v["binding_control"]
            q = col(t, c, f"{bc}:boot") == 1
            b.append((100 * q.mean(), t, c, bc, s["role"], 100 * (col(t, c, f"{bc}:lfc") == 1).mean()))
b.sort(reverse=True)
print("binding control boot-only (top 8):", [(round(x[0], 2), x[1], x[2], x[3], x[4], "lfc", round(x[5], 2)) for x in b[:8]])
print("binding controls:", sorted({(x[1], x[2], x[3]) for x in b if x[3] != "random"}))
# P5/P6 binding random LFC per type
for t in TYPES:
    print(t, {c: round(100 * (col(t, c, "random:lfc") == 1).mean(), 2) for c in ("P1_k1", "P2_k1", "P3_k1", "P4_k1", "P5_k1", "P6_k1")})
# half-bank gaps
gaps = []
for t in TYPES:
    for p in ("P1", "P4"):
        a = r["types"][t]["cells"][f"H1_{p}"]["primary"]["rate"]; bb = r["types"][t]["cells"][f"H2_{p}"]["primary"]["rate"]
        gaps.append((abs(a - bb) * 100, t, p, a * 100, bb * 100))
print("half-bank largest gap", max(gaps))
# power
for p in ("P1", "P2", "P3", "P4", "P5", "P6"):
    for k in (2, 4):
        vals = [r["types"][t]["cells"].get(f"{p}_k{k}", {}).get("primary", {}).get("rate") for t in TYPES]
        vals = [v for v in vals if v is not None]
        if vals:
            inc = [r["types"][t]["cells"][f"{p}_k{k}"]["inconclusive"]["k"] for t in TYPES]
            print(f"power {p} k{k}: {100*min(vals):.1f}-{100*max(vals):.1f}  inconclusive counts {inc}")
# FWER
print("FWER:", {k: (round(100 * v["rate"], 2), [round(100 * x, 2) for x in v["ci95"]], v["n"]) for k, v in r["fwer_across_types_at_joint_boundary"].items()})
for c in ("P2_k1", "P4_k1", "P5_k1", "P6_k1"):
    anyv = np.zeros(2000, bool)
    prod = 1.0
    for t in TYPES:
        v = col(t, c, "verdict") == 2
        assert np.array_equal(col(t, c, "i"), np.arange(2000))
        anyv |= v; prod *= 1 - v.mean()
    print(f"  {c}: recomputed {100*anyv.mean():.2f}%  independence 1-prod(1-p) {100*(1-prod):.2f}%")
# vanish labelling P6_k2 thermal/ignition
for t in ("thermal", "ignition"):
    rep = col(t, "P6_k2", "rep"); abl = col(t, "P6_k2", "abl"); ko = col(t, "P6_k2", "ko")
    m = rep == 2
    print(f"vanish {t} P6_k2: rep PASS {m.sum()}, abl FAIL among them {(abl[m] == 0).sum()}, abl INCONC {(abl[m]==1).sum()}, ko FAIL {(ko[m]==0).sum()}")
    for c in ("P5_k1", "P5_k2", "P4_k2", "P6_k1"):
        rep = col(t, c, "rep"); abl = col(t, c, "abl"); full = col(t, c, "i") < 500
        m = (rep == 2) & full
        print(f"     {c}: rep PASS (i<500) {m.sum()}, abl FAIL {(abl[m]==0).sum()}; abl PASS rate overall (i<500) {100*(abl[full]==2).mean():.1f}%")
# exact rule vs statistical rule
d = 0
for t in TYPES:
    for c, v in r["types"][t]["cells"].items():
        if v["cell"]["rule"] == "full" and f"{c}|verdict_exact" in Z[t].files:
            d += int((col(t, c, "verdict") != col(t, c, "verdict_exact")).sum())
print("verdict vs verdict_exact differences:", d)
# ignition T-up binding and boot
for t in TYPES:
    for c in ("T-up_P1", "T-up_P4", "T-down_P1", "T-down_P4"):
        v = r["types"][t]["cells"][c]
        print(t, c, v.get("binding_control"), "rate", round(100 * v["primary"]["rate"], 2), "boot", round(100 * v["binding_bootstrap_only"]["rate"], 2), "lfc", round(100*v["binding_lfc"]["rate"],2))
