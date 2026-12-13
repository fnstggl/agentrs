"""Team J offline experiment E2: drive CUAWright Skill Factory's admission / replay / regression
machinery on a toy *API* environment (no browser, no LLM: distillation replies are stubbed).

Purpose: check which guarantees hold, environment-agnostically, and probe the edge cases seen
in the source (verify=off overwrite, 12-example replay cap, gold-gate exact match, shape-mode
regression, skip-verdict on an existing template, memorised-answer filter).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
from pathlib import Path

import cuawright.webwright.skill_factory.update as U
from cuawright.webwright.skill_factory.library import Library, Skill
from cuawright.webwright.skill_factory.gate import gate
from cuawright.webwright.skill_factory.execute import run_skill
from cuawright.webwright.skill_factory.route import route

OUT = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


# ---------------------------------------------------------------- toy API environment
WORK = Path(tempfile.mkdtemp(prefix="j_toyapi_", dir=os.environ.get("TMPDIR")))
DB = {
    "orders": [
        {"id": 1, "customer": "alice", "month": "2026-01", "amount": 30},
        {"id": 2, "customer": "alice", "month": "2026-01", "amount": 12},
        {"id": 3, "customer": "alice", "month": "2026-02", "amount": 5},
        {"id": 4, "customer": "bob", "month": "2026-01", "amount": 7},
        {"id": 5, "customer": "bob", "month": "2026-02", "amount": 40},
        {"id": 6, "customer": "carol", "month": "2026-02", "amount": 9},
        {"id": 7, "customer": "carol", "month": "2026-03", "amount": 11},
    ]
}
(WORK / "db.json").write_text(json.dumps(DB))
(WORK / "toyapi.py").write_text(textwrap.dedent('''
    import json, os
    _DB = json.load(open(os.environ["TOYAPI_DB"]))
    def list_orders(customer):
        return [o for o in _DB["orders"] if o["customer"] == customer]
'''))
os.environ["TOYAPI_DB"] = str(WORK / "db.json")
os.environ["PYTHONPATH"] = str(WORK) + os.pathsep + os.environ.get("PYTHONPATH", "")
sys.path.insert(0, str(WORK))


def truth(customer, month):
    return [sum(o["amount"] for o in DB["orders"] if o["customer"] == customer and o["month"] == month)]


TEMPLATE = "What is the total amount of {{customer}}'s orders in {{month}}?"
SCHEMA = {"type": "array", "items": {"type": "number"}}

# the "recorded solves": what an agent's final_script would look like (instance values hardcoded)
SOLVE = textwrap.dedent('''
    import json, os, toyapi
    rows = toyapi.list_orders("{c}")
    tot = sum(r["amount"] for r in rows if r["month"] == "{m}")
    json.dump({{"retrieved_data": [tot]}}, open(os.path.join(os.environ.get("WORKSPACE_DIR","."), "agent_response.json"), "w"))
''')
# a solve that "recognised" its answer (all answer fields verbatim in code)
LOOKUP = textwrap.dedent('''
    import json
    ANSWER = ["alice", 42]
    json.dump({"retrieved_data": ANSWER}, open("agent_response.json", "w"))
''')

# distilled candidates the stubbed LLM will return
GOOD = textwrap.dedent('''
    import json, os, sys, toyapi
    spec = json.load(open(sys.argv[1]))
    p = spec["params"]
    def fetch(customer):            # primitive
        return toyapi.list_orders(customer)
    def total(rows, month):         # primitive
        return sum(r["amount"] for r in rows if r["month"] == month)
    ans = [total(fetch(p["customer"]), p["month"])]
    assert isinstance(ans, list) and len(ans) == 1           # LLM-written postcondition
    json.dump({"retrieved_data": ans}, open(os.path.join(os.environ.get("WORKSPACE_DIR","."), "agent_response.json"), "w"))
''')
# a widened candidate that silently breaks old coverage (ignores month; sums everything)
BREAKS_OLD = GOOD.replace('ans = [total(fetch(p["customer"]), p["month"])]', 'ans = [total(fetch(p["customer"]), "2026-02")]  # overfit to the NEW instance')
# a candidate that crashes
CRASH = "raise RuntimeError('distillation bug')\n"
# a well-shaped but wrong candidate (always returns [0])
WRONG_SHAPED = textwrap.dedent('''
    import json, os
    json.dump({"retrieved_data": [0]}, open(os.path.join(os.environ.get("WORKSPACE_DIR","."), "agent_response.json"), "w"))
''')


def fence(code):
    return f"```python\n{code}```"


def stub(*replies):
    it = iter(replies)
    calls = []

    def _llm(system, user, **kw):
        calls.append((system, user))
        return fence(next(it))
    U.llm = _llm
    return calls


def trace(c, m, *, verdict="skip", correct=True, code=None, answer=None):
    return U.Trace(TEMPLATE, code or SOLVE.format(c=c, m=m),
                   answer=answer if answer is not None else truth(c, m),
                   verdict=verdict, correct=correct,
                   meta={"params": {"customer": c, "month": m}, "site": "toyapi",
                         "start_url": "", "output_schema": SCHEMA})


lib_root = WORK / "library"
lib = Library(lib_root)
sid = U._slug(TEMPLATE)

# ---------------------------------------------------------------- S1 add: gate + strict replay
log("== S1: add a skill from 3 admitted solves + 1 gate-rejected + 1 memorised-answer solve")
calls = stub(GOOD)
batch = [trace("alice", "2026-01"), trace("bob", "2026-02"), trace("carol", "2026-03"),
         trace("bob", "2026-01", correct=False),                      # gold gate said no
         trace("alice", "2026-01", code=LOOKUP, answer=["alice", 42])]  # memorised lookup
cl = U.evolve(batch, lib, verify="strict", rounds=2, draws=2, on_fail="reject")
log("changelog:", json.dumps(cl))
m = lib.get(sid).meta
log("meta.grade/verified/n_solves/revisions/params:", m["grade"], m["verified"], m["n_solves"], m["revisions"], m["signature"]["params"])
log("LLM calls:", len(calls), "| prompt mentions 'CURRENT library skill':", "CURRENT library skill" in calls[0][1])
log("replays.json entries:", len(json.loads((lib_root / sid / "replays.json").read_text())))
log("distillation system prompt head:", calls[0][0][:160].replace("\n", " "))

# ---------------------------------------------------------------- S2 regression: refine that breaks old coverage
log("\n== S2: incremental refine (verdict=adapt) whose candidate breaks OLD coverage, strict")
calls = stub(BREAKS_OLD, BREAKS_OLD)
cl = U.evolve([trace("alice", "2026-02", verdict="adapt")], lib, verify="strict", rounds=2, draws=1, on_fail="reference")
log("changelog:", json.dumps(cl))
log("skill unchanged (still GOOD)?", "overfit" not in lib.get(sid).code, "| revisions:", lib.get(sid).meta["revisions"])
log("failing instances fed back to the repair round (old ones broken by the overfit candidate):",
    calls[1][1].count("instance ") if len(calls) > 1 else "n/a")
log("incremental prompt carries CURRENT skill:", "CURRENT library skill" in calls[0][1])

# ---------------------------------------------------------------- S3 regression: good widening lands
log("\n== S3: incremental refine with a candidate that passes old+new -> lands")
calls = stub(GOOD)
cl = U.evolve([trace("alice", "2026-02", verdict="adapt")], lib, verify="strict", rounds=1, draws=1)
log("changelog:", json.dumps(cl), "| revisions:", lib.get(sid).meta["revisions"],
    "| n_solves:", lib.get(sid).meta["n_solves"], "| replays:", len(json.loads((lib_root / sid / "replays.json").read_text())))

# ---------------------------------------------------------------- S4 shape-mode regression is weak
log("\n== S4: same refine under verify=shape with a WRONG-but-well-shaped candidate")
snap = (lib_root / sid / "skill.py").read_text()
calls = stub(WRONG_SHAPED)
cl = U.evolve([trace("bob", "2026-01", verdict="adapt")], lib, verify="shape", rounds=1, draws=1)
log("changelog:", json.dumps(cl), "| grade now:", lib.get(sid).meta["grade"],
    "| code now returns constant [0]:", '"retrieved_data": [0]' in lib.get(sid).code)
(lib_root / sid / "skill.py").write_text(snap)  # restore GOOD
meta = lib.get(sid).meta; meta["grade"] = "executable"; meta["verified"] = True
(lib_root / sid / "meta.json").write_text(json.dumps(meta, indent=2))

# ---------------------------------------------------------------- S5 verify=off overwrites a verified skill
log("\n== S5: incremental refine with verify=off (the `update` CLI default) and a CRASHING candidate")
calls = stub(CRASH)
cl = U.evolve([trace("carol", "2026-02", verdict="adapt")], lib, verify="off")
mm = lib.get(sid).meta
log("changelog:", json.dumps(cl), "| grade now:", mm["grade"], "| verified:", mm["verified"],
    "| verified skill overwritten by crashing code:", "distillation bug" in lib.get(sid).code)
(lib_root / sid / "skill.py").write_text(snap)
meta = lib.get(sid).meta; meta["grade"] = "executable"; meta["verified"] = True
(lib_root / sid / "meta.json").write_text(json.dumps(meta, indent=2))

# ---------------------------------------------------------------- S6 skip-verdict on existing template
log("\n== S6: new correct solves of an EXISTING template with verdict=skip (manual-mode default)")
calls = stub(GOOD)
cl = U.evolve([trace("carol", "2026-02", verdict="skip")], lib, verify="strict")
log("changelog:", json.dumps(cl), "| LLM calls:", len(calls), "(0 => solve not folded in)")

# ---------------------------------------------------------------- S7 replays.json cap
log("\n== S7: replays.json retention cap")
many = [trace("alice", f"2026-{i:02d}") for i in range(1, 16)]
(lib_root / ("capdemo_" + sid)).mkdir(parents=True, exist_ok=True)
U._save_examples(lib, "capdemo_" + sid, many, [])
kept = json.loads((lib_root / ("capdemo_" + sid) / "replays.json").read_text())
log("saved 15 examples, kept:", len(kept), "| oldest kept month:", kept[0]["params"]["month"])

# ---------------------------------------------------------------- S8 gate details
log("\n== S8: gates")
log("gold gate [42] vs gold ['42']:", gate([42], gold=["42"], method="gold"))
log("gold gate ['AS26'] vs gold ['AS 26']:", gate(["AS26"], gold=["AS 26"], method="gold"))
log("replay _norm equality for the same pairs:", U._norm([42]) == U._norm(["42"]), U._norm(["AS26"]) == U._norm(["AS 26"]))
log("self_verify ['x'] status=SUCCESS:", gate(["x"], output_schema=SCHEMA, method="self_verify", status="SUCCESS"))
log("self_verify [] :", gate([], output_schema=SCHEMA, method="self_verify"))
log("self_verify ['wrong'] vs number schema (items not checked):", gate(["wrong"], output_schema=SCHEMA, method="self_verify"))

# ---------------------------------------------------------------- S9 direct execution + route on the API skill
log("\n== S9: model-free execution of the admitted API skill, and route() with a stubbed recommend")
r = run_skill(str(lib.path(sid)), {"customer": "bob", "month": "2026-02"}, output_schema=SCHEMA)
log("run_skill(bob, 2026-02):", r, "| truth:", truth("bob", "2026-02"))
rec = {"verdict": "run", "skill_id": sid, "source_path": str(lib.path(sid)),
       "params": {"customer": "carol", "month": "2026-03"}, "output_schema": SCHEMA}
out = route("total of carol's orders in 2026-03", str(lib_root), recommend_fn=lambda t, l: rec)
log("route ->", out)
rec_bad = dict(rec, params={"customer": "carol"})  # missing slot -> skill raises KeyError
out = route("x", str(lib_root), recommend_fn=lambda t, l: rec_bad)
log("route with missing param ->", {k: out[k] for k in ("action", "fell_back", "reason") if k in out})

Path(sys.argv[1]).write_text("\n".join(OUT) + "\n")
