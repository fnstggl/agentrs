"""Development check, no model call: mine and compile thick skills from the captured traces of an EARLIER live
serving run (read only, copied into memory) and take them through the admission ladder on fresh copies of served
tasks. Prints specs (operation names, documentation section names, guards) and ladder outcomes; no task text.

    scripts/vm/run.sh -e SWM_VM_VENV -- python results/swm3/slb/p3x_slb_thick_dev/offline_check.py <traces.jsonl> [n]
"""
import json
import sys
import tempfile
import time
from pathlib import Path

from swm2.core import SWMConfig, SWMv2
from swm2.core.fakes import ScriptedL2
from swm2.envs.slb import SLBDev
from swm2.skills import compile as C
from swm2.skills.capture import Trace
from swm2.skills.component import bind_system
from swm2.slb.fakes import SkillAwareSLBExecutor

src = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
dev = SLBDev("banking_l1")
root = Path(tempfile.mkdtemp(prefix="thick_offline_")) / "sys"
cfg = SWMConfig(engine="E2", l3_every=0, l2_variant="swm3", skills_auto=True, skills_thick=True, use_wm_plugin=False,
                wm_predict_tool=False)
swm = SWMv2(root, cfg, executor_llm=dev.executor(SkillAwareSLBExecutor()), learner_llm=ScriptedL2(), skills="auto")
bind_system(swm, dev, run_id="p3x_slb_thick_offline", fake=True)
comp = swm.skills
lines = [x for x in src.read_text().splitlines() if x.strip()]
for line in (lines[:n] if n else lines):
    comp.traces.add(Trace.from_dict(json.loads(line)))
comp.kit._units = None
trs = comp.traces.all()
print("traces", len(trs), "successful", sum(1 for t in trs if t.success))
t0 = time.time()
for g in C.mine_gather(trs, comp.adapter):
    s = g["spec"]
    print("GATHER", s["name"], "root", s["root"]["op"], "instances", len(g["instances"]), "exact", len(g["exact"]))
    for r in s["reads"]:
        print("  flow", r["op"], {k: (a.get("from"), a.get("field")) for k, a in r["args"].items()}, "->", r["slot"])
    for c in s["consts"]:
        print("  const", c["slot"], "guard", c["guard"])
    print("  support", list(g["support"].values()))
for a in C.mine_act(comp.kit.units(), comp.traces.traces, comp.adapter):
    print("ACT", a["spec"]["name"], "instances", a["n_instances"], "enums", a["enums"], "reader", a["spec"]["reader"])
print("mining seconds", round(time.time() - t0, 2))
rep = {"synthesized": [], "admitted": [], "parked": [], "deferred": [], "lifted": [], "cost_usd": 0.0}
t0 = time.time()
comp.auto._compile(rep)
print("ladder seconds", round(time.time() - t0, 1))
print("admitted", rep["admitted"])
print("parked", [(p["key"], p["code"], p.get("rung"), p["message"][:300]) for p in rep["parked"]])
for r in comp.library.records():
    l2 = [(e.verdict, (e.detail.get("equivalence") or {}).get("replay")) for e in r.evidence if e.level == "L2"]
    print(r.record_id, r.status, r.route_default, "L2", l2[:10], "holds", r.holds[:2])
task = dev.make(dev.serving_refs(0)[0])[1]
p = comp.plugin(task)
brief = p.brief(task)
tools = p.tools(task)
print("surface", p.surface)
print(brief)
for t in tools:
    print(t.name, "|", t.description, "|", json.dumps(t.parameters))
swm.close()
