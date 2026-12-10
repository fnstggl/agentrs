"""Print a comparison table of finished runs: python dni/teams/A/summ.py <glob-prefix>  (e.g. mnist_mix_T50_s0)"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
pre = sys.argv[1]
fr = os.path.join(HERE, "runs", pre + "_fresh_diag.json")
fresh = np.array(json.load(open(fr))["fresh"]) if os.path.exists(fr) else None
print(f"{'run':28s} {'final':>6s} {'forg':>6s} {'worst':>6s} {'acq':>6s} {'plast':>6s} | per kind: final/acq/forg/fwt | params tot/act")
for fn in sorted(glob.glob(os.path.join(HERE, "runs", pre + "_*.json"))):
    if fn.endswith("_diag.json"):
        continue
    r = json.load(open(fn)); A = np.array(r["A"], float); T = A.shape[0]
    acq = np.diag(A); fin = A[-1]
    forg = np.array([np.nanmax(A[t:T - 1, t]) - fin[t] if t < T - 1 else np.nan for t in range(T)])
    kinds = r["scorecard"].get("by_kind", {})
    raw = [None] * T
    s = ""
    try:
        from dni.lab import streams
    except Exception:
        streams = None
    pl = np.nanmean(acq / fresh) if fresh is not None and len(fresh) == T else float("nan")
    arch = r["architecture"]
    name = os.path.basename(fn)[len(pre) + 1:-5]
    line = f"{name:28s} {np.nanmean(fin):6.3f} {np.nanmean(forg):6.3f} {np.nanmax(forg):6.3f} {np.nanmean(acq):6.3f} {pl:6.3f} |"
    kd = r["config"].get("kind", "split")
    if "kinds" in r.get("extra", {}):
        pass
    print(line, " ".join(f"{k}:{v['final']:.3f}/{v['acquisition']:.3f}" for k, v in kinds.items()),
          f"| {arch.get('total_params', 0)/1e6:.2f}M/{(arch.get('active_params') or 0)/1e6:.2f}M")
