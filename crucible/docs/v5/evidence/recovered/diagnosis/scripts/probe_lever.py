import json
from crucible.research.v5.distribution import build_registry
from crucible.research.v5.episodes import lever_entries
reg = build_registry()
print("RESULT " + json.dumps({"train": lever_entries(reg, "train"), "all": len(lever_entries(reg))}))
