"""The planning task's tool descriptors as an environment builds them (staging PlanComputer, localhost only), with
and without the reach of the live run's task resources; dumped as JSON for the offline prompt test."""
import json, os, sys, tempfile, yaml
from cam_live.eval import competence as C
from cam_live.validation import OffsetClock
from cam_live.agent import tool_reach
live_task = yaml.safe_load(open(sys.argv[1]))
out = sys.argv[2]
clock = OffsetClock()
root = tempfile.mkdtemp(dir=os.environ.get("CAM_LIVE_HOME"))
comp = C.Computers(root, clock, ports=C.fixed_ports(17300))
env, policy, verifier, task = comp.open("PLANDOC", "staging", 0, "reach-0", max_decisions=4, run_dir=os.path.join(root, "o"))
tools = list(env.discover_tools())
rows = []
for t in tools:
    rows.append({"name": t.name, "modality": t.modality, "side_effects": t.side_effects, "description": t.description,
                 "arg_schema": t.arg_schema, "auth_scope": t.auth_scope, "reach": tool_reach(t, live_task.get("resources") or {}), "available": t.available, "why": t.unavailable_reason})
json.dump(rows, open(out, "w"), indent=1)
for r in rows:
    if r["reach"] or r["name"].startswith(("browser.navigate", "sandbox.python")):
        print(r["name"], "|", r["description"][:120], "||", r["reach"])
comp.close()
