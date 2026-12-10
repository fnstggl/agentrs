"""Tables for the RD report: per arm/head mean seen-task accuracy by row, probes, transport fractions, diagnostics."""
import glob, json, os, sys
import numpy as np
from rdlib import HERE

rows = {}
for f in sorted(glob.glob(os.path.join(HERE, "runs", "e1_*.json"))):
    o = json.load(open(f))
    key = os.path.basename(f)[3:-5]
    print(f"\n## {key}  cpu {o.get('cpu_s', 0):.0f}s  arch {o.get('arch')}")
    print("row  " + " ".join(f"{h:>7}" for h in o["acc"]) + "   probe  p10  famprobe")
    for r in range(1, len(o["probe"])):
        m = {h: np.nanmean([x for x in o["acc"][h][r] if x is not None]) if any(x is not None for x in o["acc"][h][r]) else np.nan for h in o["acc"]}
        fp = o.get("family_probe", [None]*9)[r]
        print(f"{r:>3}  " + " ".join(f"{m[h]:7.3f}" for h in o["acc"]) +
              f"   {o['probe'][r]:.3f} {o['probe10'][r]:.3f} {fp if fp is None else round(fp,3)}")
    print(f"  r0 probe {o['probe'][0]:.3f} p10 {o['probe10'][0]:.3f}")
    if "stale" in o["acc"] and "oracle" in o["acc"]:
        fr = []
        for r in range(2, len(o["probe"])):
            g = lambda h: np.mean([x for x in o["acc"][h][r][:r - 1]])     # OLD tasks only (exclude current)
            den = g("oracle") - g("stale")
            fr.append((r, round(g("stale"), 3), round(g("linN"), 3), round(g("oracle"), 3),
                       round((g("linN") - g("stale")) / den, 3) if abs(den) > 1e-9 else None))
        print("  old-task (stale, linN, oracle, frac closed):", fr)
    for i in o["info"]:
        ks = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in i.items() if "relerr" in k or "resid" in k}
        if ks:
            print("  ", i["t"], ks)
