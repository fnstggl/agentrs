"""Development inspection of a learning system root (read only): the admitted compiled skills' specs, the versions
of each, the skills events of refusals, and what the gather miner would compile now. No task text.

    scripts/vm/run.sh -e SWM_VM_VENV -- python results/swm3/slb/p3x_slb_thick_dev/inspect_system.py <system root>
"""
import json
import sys
from pathlib import Path

from swm2.envs.slb import SLBDev
from swm2.knowledge import Repository
from swm2.skills import compile as C
from swm2.skills.capture import Trace
from swm2.skills.library import SkillLibrary
from swm2.skills.llmlog import LLMCallLog
from swm2.slb.skillenv import SLBSkillEnv

root = Path(sys.argv[1])
lib = SkillLibrary(Repository.open(root / "knowledge"), LLMCallLog(root / "skills" / "llm_calls.jsonl"),
                   allow_fake=False)
for r in lib.records():
    spec = (r.meta.get("compiled") or {}).get("spec") or {}
    l3 = [e.verdict for e in r.evidence if e.level == "L3"]
    print(r.record_id, r.status, r.route_default, "uses_ok", r.uses_ok, "L3", {v: l3.count(v) for v in set(l3)},
          "streak", r.meta.get("inconclusive_streak"), "errors", lib.status_errors(r)[:1] if r.status != "retired" else "")
    if spec.get("kind") == "gather":
        print("   reads", [x["op"] for x in spec["reads"]], "consts", [(c["slot"], c["guard"]) for c in spec["consts"]])
    elif spec:
        print("   enums", (r.meta.get("act") or {}).get("enums"),
              "ParamIn", [x["pred"].get("values") for x in r.contract.get("pre") or [] if x["pred"]["pred"] == "ParamIn"])
for line in (root / "skills" / "events.jsonl").read_text().splitlines():
    e = json.loads(line)
    if e["kind"] == "settle" and (e.get("not_applicable") or e.get("unverified")):
        print("NOT APPLIED", e["episode"], [(u.get("skill"), u.get("code"), str(u.get("reason"))[:160], u.get("args"))
                                            for u in e.get("not_applicable") or []])
    if e["kind"] in ("auto_parked", "auto_error", "auto_mining_error"):
        print(e["kind"], {k: str(v)[:300] for k, v in e.items() if k not in ("ts",)})
dev = SLBDev("banking_l1")
ad = SLBSkillEnv(dev)
trs = [Trace.from_dict(json.loads(x)) for x in (root / "skills" / "traces.jsonl").read_text().splitlines() if x.strip()]
for g in C.mine_gather(trs, ad):
    s = g["spec"]
    print("WOULD COMPILE", s["name"], "exact", len(g["exact"]), "reads", [x["op"] for x in s["reads"]],
          "consts", [(c["slot"], c["guard"]) for c in s["consts"]], "support", list(g["support"].values()))
own_docs = {}
n = 0
for t in trs:
    if not any(str(s.source).startswith("skill:gather") for s in t.steps):
        continue
    n += 1
    for s in t.steps:
        if s.action == "read_docs" and not str(s.source).startswith(("skill:", "probe")):
            k = f"{s.args.get('doc')}/{s.args.get('section')}"
            own_docs[k] = own_docs.get(k, 0) + 1
print("own doc reads in the", n, "episodes that used the gather skill:", own_docs)
