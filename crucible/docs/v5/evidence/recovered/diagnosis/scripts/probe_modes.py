"""C6-REC-3 probe: create the all-modules world of tests/test_v5_substrate_modes.py (no time advance)."""
import crucible
from crucible.core.kernel import World, WorldSpec
from crucible.substrate import facts
crucible.load_all_modules()
first = ["identity", "bank", "admin", "artifacts", "cols", "code", "search", "forum", "cloud", "net", "appdb",
         "popsites", "pop", "popweb"]
excl = {"calendar", "crowd", "feed"}
names = first + [m for m in facts.shipped_modules() if m not in excl and m not in first]
mods = facts._with_deps(names)
print("modules", len(mods), "devs" in mods, "devpop" in mods)
try:
    w = World.create(WorldSpec("allmods", 7, [{"name": m, "config": {}} for m in mods], {"cost_model": "deterministic"}),
                     world_id="allmods")
    print("RESULT created", len(w.modules))
except Exception as e:
    print("RESULT error", type(e).__name__, e)
