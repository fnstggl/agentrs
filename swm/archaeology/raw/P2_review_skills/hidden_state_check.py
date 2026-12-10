"""No-hidden-state check (dynamic). Runs a fixed set of admissions three times -- audit channel OFF, ON, and ON
but POISONED (audit_snapshot/audit_diff return random junk) -- and compares every verdict. Throughout, guards on
swm.adapters.automationbench.ABEnv record WHO reads ``info`` (task row incl. assertions), ``world`` / ``init``
(simulator state) and ``state()``: the reading frame's module:function. Reads by the simulator itself
(swm.adapters.automationbench / automationbench.*) are the environment executing an action; a read from swm2.skills
outside audit_snapshot is a finding. Also guards AutomationBenchAdapter.evaluate and the AB grader entry points."""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common  # noqa: E402,F401
import adversarial as A  # noqa: E402
from swm.adapters import automationbench as ABM  # noqa: E402
from swm2.skills import AuditLog, LLMCallLog, SkillLibrary, Validator  # noqa: E402
from swm2.skills.ab import ABSkillEnv  # noqa: E402

READS: collections.Counter = collections.Counter()
FORBIDDEN: list = []


def _who(depth=2):
    f = sys._getframe(depth)
    mod = f.f_globals.get("__name__", "?")
    chain = []
    g = f
    while g is not None:
        m = g.f_globals.get("__name__", "")
        if m.startswith("swm2.skills"):
            chain.append(f"{m}:{g.f_code.co_name}")
        g = g.f_back
    return mod, f.f_code.co_name, chain


def guard(attr):
    slot = "_g_" + attr

    def get(self):
        mod, fn, chain = _who()
        READS[(attr, f"{mod}:{fn}")] += 1
        if mod.startswith("swm2.skills") and fn != "audit_snapshot":
            FORBIDDEN.append({"attr": attr, "reader": f"{mod}:{fn}", "chain": chain[:6]})
        return self.__dict__[slot]

    def set_(self, v):
        self.__dict__[slot] = v
    setattr(ABM.ABEnv, attr, property(get, set_))


for a in ("info", "world", "init"):
    guard(a)
_state = ABM.ABEnv.state


def state(self, *a, **k):
    mod, fn, chain = _who()
    READS[("state()", f"{mod}:{fn}")] += 1
    if mod.startswith("swm2.skills"):
        FORBIDDEN.append({"attr": "state()", "reader": f"{mod}:{fn}", "chain": chain[:6]})
    return _state(self, *a, **k)


ABM.ABEnv.state = state


def trap(name):
    def _t(*a, **k):
        FORBIDDEN.append({"attr": name, "reader": _who()[:2]})
        raise RuntimeError(f"{name} called during admission")
    return _t


ABM.AutomationBenchAdapter.evaluate = trap("AutomationBenchAdapter.evaluate")
ABM.AutomationBenchAdapter.feedback = trap("AutomationBenchAdapter.feedback")

REAL_SNAP, REAL_DIFF = ABSkillEnv.audit_snapshot, ABSkillEnv.audit_diff


def poison(on: bool):
    if on:
        ABSkillEnv.audit_snapshot = lambda self, env: {"/junk": [str(random.random())]}
        ABSkillEnv.audit_diff = lambda self, b, a: {"/junk": {"added": 1, "removed": 0, "added_head": ["x"],
                                                              "added_all": [str(random.random())], "removed_all": []}}
    else:
        ABSkillEnv.audit_snapshot, ABSkillEnv.audit_diff = REAL_SNAP, REAL_DIFF


def setup(mode: str):
    odir = A.OUT / "hidden_state" / mode
    A.ODIR = odir
    import shutil
    shutil.rmtree(odir, ignore_errors=True)
    odir.mkdir(parents=True)
    ad = ABSkillEnv()
    store = A.TraceStore()
    for p in sorted((A.PILOT / "trajectories").glob("*.json")):
        assert A.is_dev(A.task_name_from_file(p))
        store.add(A.from_v1_trajectory(p))
    log = LLMCallLog(odir / "llm_calls_FAKE.jsonl")
    lib = SkillLibrary.open(odir / "library", log)
    val = Validator(ad, run_id=A.RUN, audit=None if mode == "audit_off" else AuditLog(odir / "audit.jsonl"),
                    audit_reference=mode != "audit_off")
    return ad, store, log, lib, val


def run(mode: str):
    poison(mode == "audit_poisoned")
    ad, store, log, lib, val = setup(mode)
    out = {}
    cases = [("G0", A.GMAIL_UNIT, "g_g0", A.gmail_variant("g_g0"), A.GMAIL_ARGS, {}),
             ("G1a", A.GMAIL_UNIT, "g_g1a", A.gmail_variant("g_g1a", *dict((l, e) for l, _, e in A.GMAIL_CASES)[
                 "G1a_memorised_from_default"]), A.GMAIL_ARGS, {}),
             ("S5", A.SLACK_UNIT, "notify_slack_noop_elsewhere", A.NOOP_SLACK, A.SLACK_ARGS,
              {"proposer": A.FixtureArgProposer(A.proposer_table("notify_slack_noop_elsewhere")),
               "practice_instances": A.PRACTICE})]
    for label, unit, name, code, args, kw in cases:
        r = A.run_unit_case(ad, store, log, lib, val, label, unit, name, code, args, **kw)
        out[label] = {"status": r["status"], "route": r["route"], "l1": r["l1"], "l2": r["l2"],
                      "reval": [r["revalidation_path"]["status"], r["revalidation_path"]["l2"]]}
    u = A.SkillsKit(lib, ad, None, log, val, traces=store, learner_run=A.RUN).unit(A.SHEETS_UNIT)
    seg = u.request["url"].split("/")
    sargs = {"spreadsheet_id": seg[3], "range_a1": seg[5], "statuses": [r[0] for r in u.request["body"]["values"]]}
    r = A.run_unit_case(ad, store, log, lib, val, "G8a", A.SHEETS_UNIT, "update_status_column_reversed",
                        A.sheets_code("update_status_column_reversed", True), sargs)
    out["G8a"] = {"status": r["status"], "l1": r["l1"], "l2": r["l2"]}
    r = A.calendly_swap(ad, store, log, lib, val)
    out["G8b"] = {"status": r["status"], "l1": r["l1"]}
    poison(False)
    return out


def strip(o):
    """Verdict-relevant view: drop timings."""
    s = json.dumps(o, sort_keys=True, default=str)
    import re
    return re.sub(r'"wall_s": [0-9.]+', "", s)


def main():
    res = {m: run(m) for m in ("audit_off", "audit_on", "audit_poisoned")}
    same = strip(res["audit_off"]) == strip(res["audit_on"]) == strip(res["audit_poisoned"])
    summary = {"verdicts_identical_across_modes": same,
               "statuses": {m: {k: v["status"] for k, v in r.items()} for m, r in res.items()},
               "reads_by_reader": {f"{a} <- {w}": n for (a, w), n in sorted(READS.items())},
               "forbidden_reads": FORBIDDEN[:20], "n_forbidden": len(FORBIDDEN)}
    odir = A.OUT / "hidden_state"
    (odir / "results.json").write_text(json.dumps({"summary": summary, "detail": res}, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    if not same:
        for k in res["audit_off"]:
            if strip(res["audit_off"][k]) != strip(res["audit_on"][k]) or strip(res["audit_on"][k]) != strip(res["audit_poisoned"][k]):
                print("DIFF", k)


if __name__ == "__main__":
    main()
