import json, sys
import numpy as np
EV = sys.argv[1]
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
for t in TYPES:
    z = np.load(f"{EV}/bank_{t}.npz")
    R = z["R"].astype(float); r = R.mean((1, 2)); n = len(r)
    top = np.argsort(-r, kind="stable")[: round(0.1 * n)]
    wt = z["WT"].astype(float).mean(-1)
    o = z["O"].astype(float).mean(-1)
    P = z["P"].astype(float).mean((1, 2))
    s = f"{t:9s} N={n} R{R.shape} random {r.mean():.4f} zero {np.mean(r==0):.2f} top10 {r[top].sum()/r.sum():.2f} WAIT {wt.mean():.4f} WAITany {np.mean(wt>0):.3f} obs {o.mean():.3f} " \
        f"obsA {z['OA'].mean():.3f} obsK {z['OK'].mean():.3f} obsV {z['OV'].mean():.3f} obsU {z['OU'].mean():.3f} RA {z['RA'].mean():.4f} RK {z['RK'].mean():.4f} RV {z['RV'].mean():.4f} RU {z['RU'].mean():.4f} WTV {z['WTV'].mean():.4f} WTU {z['WTU'].mean():.4f} replay00/10/01/11 {np.round(P,4)} LAB {z['LAB'].mean(0)} r32-r {r.mean()-R[:, :32].mean():+.5f}"
    if "SI" in z.files:
        s += f" sitter {z['SI'].mean():.3f} sitA {z['SIA'].mean():.3f} PS {z['PS'].mean((1,2))}"
    print(s)
    meta = json.loads(str(z["meta"]))
    print("    sets:", {k: (v.get("n_worlds"), str(v.get("seeds", [None]))[:30], v.get("content_sha256", "")[:12]) for k, v in meta["sets"].items() if isinstance(v, dict) and "n_worlds" in v}, "T,E,A", meta["sets"].get("T"), meta["sets"].get("E"), meta["sets"].get("A"))
    print("    declarations", {k: v[:12] for k, v in meta["declarations"].items()}, "checks", meta["checks"])
