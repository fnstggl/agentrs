import json, collections
from crucible.research.v5.distribution import build_registry
reg = build_registry()
fams = [f for f in reg.families() if True] if hasattr(reg, "families") else None
out = {}
try:
    out["tiers"] = reg.tiers(); out["unavailable"] = reg.unavailable
except Exception as e:
    out["train_counts_err"] = repr(e)
ws = reg.worlds(tier=1) if hasattr(reg, "worlds") else []
c = collections.Counter((w.get("family_partition"), w.get("objective")) for w in ws)
out["tier1"] = {f"{k[0]}|{k[1]}": v for k, v in c.items()}
print("RESULT " + json.dumps(out, default=str))
