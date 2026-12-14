"""Print the write tools' argument schemas of a development scenario (names, types, enum sizes; no task text)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from swm2.envs.slb import SLBDev, slb_is_read
dev = SLBDev(sys.argv[1] if len(sys.argv) > 1 else "banking_l1")
env, task = dev.fresh(dev.serving_refs(0)[0])
for s in env.tool_schemas():
    f = s["function"]
    if not slb_is_read(f["name"]):
        props = (f.get("parameters") or {}).get("properties") or {}
        print(f["name"], {a: (("enum", len(p["enum"])) if p.get("enum") else p.get("type")) for a, p in props.items()})
print("windows", dev.n_windows, [len(dev.serving_refs(w)) for w in range(dev.n_windows)], [len(dev.test_refs(w)) for w in range(dev.n_windows)])
