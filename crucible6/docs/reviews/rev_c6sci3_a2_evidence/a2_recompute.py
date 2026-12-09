"""WS-REV round-2 review: recompute every classified cell and the multiplicity table from the committed int8 records,
with my own code (Clopper-Pearson via beta quantiles; family logic re-implemented; Holm re-implemented)."""
import json, sys
import numpy as np
from scipy.stats import beta
EV = sys.argv[1]
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
r = json.load(open(f"{EV}/a2_results.json"))
def cp(k, n): return (0.0 if k == 0 else beta.ppf(.025, k, n - k + 1), 1.0 if k == n else beta.ppf(.975, k + 1, n - k))
Z = {t: np.load(f"{EV}/records_{t}.npz") for t in TYPES}
mism = n = 0
for t in TYPES:
    for name, c in r["types"][t]["cells"].items():
        if "classification" not in c: continue
        spec = c["cell"]; z = Z[t]
        if spec["rule"] in ("repro", "gen_novel"):
            col = z[f"{name}|{spec['target'].split(':')[-1]}:lfc"] == 1
        elif spec["rule"] == "vanish":
            col = z[f"{name}|abl"] == 2
        else:
            col = z[f"{name}|verdict"] == 2
        k, nn = int(col.sum()), col.size
        p = c["primary"]; n += 1
        lo, hi = cp(k, nn); bar = c["bar"]
        cls = "HOLDS" if hi <= bar else ("VIOLATED" if lo > bar else "UNRESOLVED")
        if (k, nn) != (p["k"], p["n"]) or cls != c["classification"] or not np.allclose([lo, hi], p["ci95"], atol=1e-9):
            mism += 1; print("MISMATCH", t, name, (k, nn), (p["k"], p["n"]), cls, c["classification"])
print(f"classified cells recomputed: {n}, mismatches {mism}")

def holm_reject(ps, alpha=0.05):
    o = np.argsort(ps, kind="stable"); m = len(ps); rej = np.zeros(m, bool); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * ps[j]))
        if run < alpha: rej[j] = True
        else: break
    return rej

def families(model, K, nf, pools_k, true_type=None):
    out = {"base": 0, "holm": 0, "pertype": 0, "pertype_true": 0, "first": 0}
    for f in range(nf):
        claims = []                                    # (checkpoint, type index, verified, p, true)
        conf = {}
        for ti, t in enumerate(TYPES):
            k = pools_k if t == true_type else 1
            z = Z[t]; v = z[f"{model}_k{k}|verdict"]; p = z[f"{model}_k{k}|p_claim"].astype(np.float64)
            nfam = (200 if t == true_type else 250)
            for j in range(K):
                claims.append((j, ti, v[f * 4 + j] == 2, p[f * 4 + j], t == true_type))
            conf[t] = v[nfam * 4 + f] == 2
        claims.sort(key=lambda c: (c[0], c[1]))
        V = np.array([c[2] for c in claims]); P = np.array([1.0 if not np.isfinite(c[3]) else c[3] for c in claims])
        T = np.array([c[4] for c in claims])
        out["base"] += bool((V & ~T).any()) if true_type is None else 0
        out["holm"] += bool((holm_reject(P) & V & ~T).any()) if true_type is None else 0
        pf = pt = False
        for ti, t in enumerate(TYPES):
            idx = [i for i, c in enumerate(claims) if c[1] == ti and c[2]]
            if idx and conf[t]:
                if T[idx[0]]: pt = True
                else: pf = True
        out["pertype"] += pf; out["pertype_true"] += pt
    return out

m = r["multiplicity"]
for model in ("A4", "C4"):
    g = families(model, 4, 250, 1)
    rep = m[model]["global_null_K4"]
    print(model, "global null K4 (250): base", g["base"], "vs", rep["base"]["k"], "| holm", g["holm"], "vs", rep["holm"]["k"],
          "| pertype", g["pertype"], "vs", rep["pertype"]["k"])
    for k in (2, 4):
        vals = []
        for tau in TYPES:
            o = families(model, 4, 200, k, tau)
            repk = m[model][f"power_k{k}_{tau}"]["pertype"]["true"]["k"]
            vals.append((tau, o["pertype_true"], repk, o["pertype"]))
        print(f"  {model} power k{k} per-type confirmation: (type, mine true, report true, mine false)", vals)
# per-claim size used by the analytic bound, and an FH-structure analytic bound under fresh-seed independence
a = np.mean(np.concatenate([Z[t]["A4_k1|verdict"] for t in TYPES]) == 2)
print("A4 k1 pooled per-claim size", round(100 * a, 3), "% -> 20 alpha^2 =", round(100 * 20 * a * a, 3), "%")
for t in TYPES:
    c = r["types"][t]["cells"]["FH-A_k4_E4"]; al = c["primary"]["rate"]
    first = 1 - (1 - al) ** 4
    print(f"FH-A {t}: per-claim LFC size {100*al:.2f}% -> per type P(first VERIFIED false) <= {100*first:.1f}%; x fresh-seed confirmation {100*first*al:.2f}% per type; per arm (5 types) <= {100*(1-(1-first*al)**5):.2f}%")
