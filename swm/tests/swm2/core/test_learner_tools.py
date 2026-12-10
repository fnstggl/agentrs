"""Learner tools: provenance discipline, refusals, write budget, world-model gate, L1 trigger."""
import json

import pytest

from swm2.core import SWMConfig, SWMv2
from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor
from swm2.envs.toy import ToyShopDev
from swm2.learner.engine import LearnBudget, LearnSession
from swm2.learner.tools import LearnContext, hypothesis_from_spec, learner_tools


@pytest.fixture(scope="module")
def system(tmp_path_factory):
    root = tmp_path_factory.mktemp("sys")
    dev = ToyShopDev(n_tasks=6, seed=0)
    swm = SWMv2(root, SWMConfig(engine="E4", l3_every=0), executor_llm=ScriptedToyExecutor(),
                learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    swm.run_stream(dev, dev.task_refs()[:6])
    return swm


def session(swm, max_writes=None):
    lc = LearnContext(repo=swm.repo, wm=swm.wm, resolve=swm.resolve, level="L2", t=99, episode="toyshop:ep0001",
                      scope="shop/refunds", session_id="test", max_writes=max_writes)
    return lc, LearnSession("L2", "material", learner_tools(lc), LearnBudget(max_tool_calls=50))


def test_unknown_evidence_refused_nothing_written(system):
    lc, s = session(system)
    head = system.repo.head
    r = s.call_tool("kn_add", {"kind": "fact", "brief": "made up", "evidence": ["toyshop:ep9999:0"]})
    assert not r.ok and "unknown evidence" in r.observation
    r = s.call_tool("kn_add", {"kind": "fact", "brief": "no evidence"})
    assert not r.ok and "evidence" in r.observation
    assert system.repo.head == head and not lc.commits


def test_write_has_provenance_and_author(system):
    lc, s = session(system)
    r = s.call_tool("kn_add", {"kind": "example", "brief": "a worked example", "evidence": ["toyshop:ep0001:0",
                                                                                            "toyshop:ep0001:feedback"]})
    assert r.ok, r.observation
    c = lc.commits[-1]
    e = system.repo.view.peek(c["changed"][0])
    assert {"toyshop:ep0001:0", "toyshop:ep0001:feedback", "toyshop:ep0001"} <= set(e.derived_from)
    j = system.repo.journal(limit=1)[-1]
    assert j["author"] == "learner/L2" and any(op.get("provenance", {}).get("session") == "test" for op in j["ops"])


def test_write_budget_enforced(system):
    lc, s = session(system, max_writes=1)
    ok = s.call_tool("kn_add", {"kind": "example", "brief": "first", "evidence": ["toyshop:ep0002:feedback"]})
    no = s.call_tool("kn_add", {"kind": "example", "brief": "second", "evidence": ["toyshop:ep0002:feedback"]})
    assert ok.ok and not no.ok and "write budget" in no.observation and len(lc.commits) == 1


def _sandbox_ok() -> bool:
    from swm2.wm import ProgramSandbox
    box = ProgramSandbox()
    try:
        r = box.evaluate({"p": "def applies(s,a,g):\n    return True\ndef predict(s,a,g):\n    return 1\n"},
                         [(["p"], {"pre": {}, "action": "x", "args": {}, "t": 0})], fresh=True)
        return r == [{"p": ("v", 1)}]
    finally:
        box.close()


PROG = "def applies(state, action, args):\n    return action == 'refund'\ndef predict(state, action, args):\n" \
       "    return {}\n"


def test_program_hypotheses_built_and_validated():
    """Program hypotheses are accepted as specs (swm2.wm.program), checked against the WM dialect without running."""
    with pytest.raises(ValueError, match="program"):
        hypothesis_from_spec({"target": "status", "program": "import os\ndef applies(s, a, g):\n    return True"})
    h = hypothesis_from_spec({"target": "status", "program": PROG.format("'ok'"), "actions": ["refund"],
                              "why": "refunds succeed"})
    assert h.kind == "program" and h.scope_actions == ("refund",) and h.proposer == "learner"
    h = hypothesis_from_spec({"target": "status", "when": [["eq", "action", "refund"]], "then": "ok"})
    assert h.target == "status" and h.kind != "program"


def test_program_hypotheses_go_through_the_sandboxed_gate(system):
    if not _sandbox_ok():
        pytest.skip("swm2.sandbox cannot start here (programs are refused, never run in-process)")
    lc, s = session(system)
    n0 = len(system.wm.hyps)
    crash = s.call_tool("wm_add_hypotheses", {"hypotheses": [{"target": "status", "program": PROG.format("1 / 0"),
                                                              "actions": ["refund"]}]})
    out = json.loads(crash.observation)
    assert not crash.ok and not out["accepted"] and out["rejected"]  # a program that errs is refused by admission
    assert len(system.wm.hyps) == n0 or all(system.wm.hyps[h].kind != "program" or system.wm.hyps[h].status ==
                                           "rejected" for h in system.wm.hyps)
    t = s.call_tool("wm_test_hypothesis", {"target": "status", "program": PROG.format("'ok'"), "actions": ["refund"]})
    assert t.ok, t.observation
    system.wm.close()


def test_wm_add_goes_through_gate(system):
    lc, s = session(system)
    live0 = {h for h, x in system.wm.hyps.items() if x.status in ("live", "supported")}
    bad = s.call_tool("wm_add_hypotheses", {"hypotheses": [{"target": "status", "when": [["eq", "action", "get_order"]],
                                                              "then": "err:Error: nonsense"}]})
    out = json.loads(bad.observation)
    assert not bad.ok and not out["accepted"] and out["rejected"]
    assert {h for h, x in system.wm.hyps.items() if x.status in ("live", "supported")} == live0


def test_mechanism_needs_existing_hypothesis(system):
    lc, s = session(system)
    r = s.call_tool("kn_add", {"kind": "mechanism", "brief": "x", "evidence": ["toyshop:ep0001:0"],
                               "hypothesis_id": "H-nope"})
    assert not r.ok


def test_l1_trigger_on_repeated_error():
    from swm2.learner.levels import InTaskLearner

    class Rep:
        def __init__(self):
            self.events = []
            self.transition_id = "x:1:0"
    l1 = InTaskLearner(ScriptedL1(), threshold_bits=99.0, max_calls=2)
    l1.reset_task("T")
    assert l1.trigger("T", Rep(), "post_x", "err:Error: 404") is None
    trig = l1.trigger("T", Rep(), "post_x", "err:Error: 404")
    assert trig and trig["why"] == "repeated_error"


def test_l1_trigger_on_error_streak():
    from swm2.learner.levels import InTaskLearner

    class Rep:
        events = []
    l1 = InTaskLearner(ScriptedL1(), threshold_bits=99.0, max_calls=2, streak=3)
    l1.reset_task("T")
    assert l1.trigger("T", Rep(), "get_a", "err:A") is None
    assert l1.trigger("T", Rep(), "get_b", "err:B") is None
    trig = l1.trigger("T", Rep(), "get_c", "err:C")
    assert trig and trig["why"] == "error_streak"


def test_supersession_counted_by_audit_and_crit_F(system, monkeypatch, tmp_path):
    """A real supersession (learner tool kn_supersede -> Transaction.supersede) is found by swm2.core.audit and by
    the acceptance harness's criterion-F counter (which used to look for an op 'supersede' and always found 0)."""
    import importlib.util
    import sys
    from pathlib import Path

    from swm2.core import audit
    lc, s = session(system)
    r = s.call_tool("kn_add", {"kind": "fact", "brief": "refund limit is 200", "evidence": ["toyshop:ep0003:0"]})
    assert r.ok, r.observation
    old = lc.commits[-1]["changed"][0]
    n0 = audit.op_counts(system.repo)["supersession"]
    r = s.call_tool("kn_supersede", {"old_id": old, "brief": "refund limit is 100 since the policy change",
                                     "evidence": ["toyshop:ep0004:0"], "note": "drift"})
    assert r.ok, r.observation
    ops = [op["op"] for op in system.repo.journal(limit=1)[-1]["ops"]]
    assert "supersede_new" in ops and "supersede_old" in ops and "supersede" not in ops
    sup = [x for x in audit.supersessions(system.repo) if x["old"] == old]
    assert len(sup) == 1 and sup[0]["author"] == "learner/L2"
    new = sup[0]["new"]
    assert audit.op_counts(system.repo)["supersession"] == n0 + 1
    assert audit.authors_by_entry(system.repo)[new] == "learner/L2"
    monkeypatch.setenv("SWM_COST_LEDGER", str(tmp_path / "ledger.jsonl"))  # the harness pins it on import
    path = Path(__file__).resolve().parents[3] / "experiments" / "p2" / "acceptance.py"
    spec = importlib.util.spec_from_file_location("p2_acceptance_for_test", path)
    acc = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = acc  # dataclasses need the module registered
    try:
        spec.loader.exec_module(acc)
    finally:
        sys.modules.pop(spec.name, None)
    recs = [x for x in acc.supersession_records(system.repo, system.repo.view) if x["old"] == old]
    assert len(recs) == 1 and recs[0]["new"] == new and recs[0]["old_kept"] and recs[0]["link"]
    assert recs[0]["old_status"] == "retired"
    # a journal written with the legacy op name is still read
    legacy = [{"author": "x", "ops": [{"op": "supersede", "id": "f-a", "new": "f-b"}]}]
    assert audit.supersessions(legacy)[0]["old"] == "f-a" and audit.op_counts(legacy)["supersession"] == 1
